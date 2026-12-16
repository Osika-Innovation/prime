"""Unit and integration tests for PROJECT VIVA 3.0 Living Computational Vocal Organ."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from prime.viva.full_duplex_ws import LivePresenceHub
from prime.viva.runtime import VivaLivingVoiceRuntime
from prime.viva.vocal_organ import (
    FRAME_16K_SAMPLES,
    PRESENCE_HZ,
    TICK_MS,
    AffectiveHeartState,
    ContinuousPresenceOrganism,
    CoupledVocalTractResonator,
    MoshiMlxAdapterSpec,
    RespiratoryHeartOscillator,
    benchmark_vocal_organ,
)


def test_respiratory_heart_oscillator_continuity_and_bounds() -> None:
    osc = RespiratoryHeartOscillator(tick_hz=PRESENCE_HZ)
    speeds = []
    breaths = []
    for tick in range(80):
        user_speaking = 12 <= tick <= 36
        st = osc.step(
            user_energy=0.1 if user_speaking else 0.0,
            user_speaking=user_speaking,
            prime_speaking=(42 <= tick <= 60),
            surprise=0.2 if tick == 20 else 0.0,
            pending_insight=(tick >= 50),
        )
        assert 0.0 <= st.breath_phase_rad < 2.0 * np.pi + 1e-9
        assert 0.0 <= st.warmth <= 1.0
        assert 0.0 <= st.arousal <= 1.0
        assert 0.0 <= st.curiosity <= 1.0
        assert 0.8 <= st.speaking_speed <= 1.3
        speeds.append(st.speaking_speed)
        breaths.append(st.breath_amplitude)
    assert max(breaths) > min(breaths)
    assert max(speeds) > min(speeds)


def test_coupled_vocal_tract_formants_and_synthesis() -> None:
    res = CoupledVocalTractResonator(sample_rate=16000)
    calm = AffectiveHeartState(warmth=0.9, arousal=0.15, pitch_warmth_hz=180.0, speaking_speed=0.95)
    exc = AffectiveHeartState(warmth=0.55, arousal=0.9, pitch_warmth_hz=215.0, speaking_speed=1.15)

    f_calm = res.compute_affective_formants("a", calm)
    f_exc = res.compute_affective_formants("a", exc)
    f_cons = res.compute_affective_formants("a", calm, consonant="p")

    assert f_calm[0] < f_calm[1] < f_calm[2]
    assert f_exc[1] > f_calm[1]
    assert f_cons[0] < f_calm[0]  # consonant bilabial closure constricts F1

    frame = res.synthesize_frame(calm, vowel="o", n_samples=FRAME_16K_SAMPLES, seed=7)
    assert frame.shape == (FRAME_16K_SAMPLES,)
    assert np.all(np.isfinite(frame))
    assert float(np.max(np.abs(frame))) <= 1.0
    assert float(np.sqrt(np.mean(frame * frame))) > 0.01


def test_diva_efference_copy_cancels_self_echo_and_detects_interruption() -> None:
    rng = np.random.default_rng(1234)
    res = CoupledVocalTractResonator(sample_rate=16000)
    aff = AffectiveHeartState(warmth=0.72, arousal=0.4, pitch_warmth_hz=190.0)
    spk = res.synthesize_frame(aff, vowel="a", seed=44)
    t = np.arange(FRAME_16K_SAMPLES, dtype=np.float64) / 16000.0

    # Nonlinear room + speaker echo + mild thermal floor
    echo = 0.6 * np.roll(spk, 2) + 0.25 * np.roll(spk, 5) + 0.9 * (np.roll(spk, 3) ** 3)
    echo[:5] = 0.0
    noise = rng.normal(0.0, 0.002, size=FRAME_16K_SAMPLES)

    d_echo = res.analyze_diva_efference_copy(echo + noise, spk, is_speaking=True)
    usr_int = 0.16 * np.sin(2.0 * np.pi * 320.0 * t) + 0.09 * np.sin(2.0 * np.pi * 710.0 * t)
    d_int = res.analyze_diva_efference_copy(echo + usr_int + noise, spk, is_speaking=True)

    assert d_echo["echo_suppression_db"] > 12.0
    assert d_echo["classification"] == "self_echo_or_silence"
    assert d_int["classification"] == "user_interruption"
    assert d_int["exafference_rms"] > 3.0 * d_echo["exafference_rms"]


def test_continuous_presence_backchannel_yield_and_breath_gating() -> None:
    org = ContinuousPresenceOrganism()
    res = CoupledVocalTractResonator(sample_rate=16000)
    t = np.arange(FRAME_16K_SAMPLES, dtype=np.float64) / 16000.0

    # 1. User monologue followed by short pause -> triggers backchannel
    actions = []
    for tick in range(55):
        usr = 10 <= tick <= 40
        out = org.step_tick(user_active_flag=usr)
        if out["action"] != "NONE":
            actions.append(out["action"])
    assert "MICRO_BACKCHANNEL" in actions

    # 2. Polite yield on strong user interruption while PRIME is speaking
    org.is_speaking = True
    spk = res.synthesize_frame(AffectiveHeartState(), vowel="e", seed=5)
    usr_int = 0.22 * np.sin(2.0 * np.pi * 290.0 * t)
    yield_out = org.step_tick(mic_frame=spk * 0.5 + usr_int, efference_ref_frame=spk)
    assert yield_out["action"] == "YIELD_SOFTLY"
    assert yield_out["is_speaking"] is False
    assert org.soft_yield_count == 1

    # 3. Proactive insight waits while user is speaking and fires on calm breath pause
    org.queue_proactive_insight("Found an algebraic identity inside the workspace.")
    while_speaking = org.step_tick(user_active_flag=True)
    assert while_speaking["action"] != "PROACTIVE_SPEAK"

    proactive_fired = False
    for _ in range(40):
        out = org.step_tick(user_active_flag=False)
        if out["action"] == "PROACTIVE_SPEAK":
            proactive_fired = True
            assert "algebraic identity" in out["action_payload"]
            break
    assert proactive_fired


def test_benchmark_vocal_organ_determinism_and_metrics() -> None:
    r1 = benchmark_vocal_organ(seed=63401)
    r2 = benchmark_vocal_organ(seed=63401)
    cp1 = r1["continuous_presence_200ticks"]
    assert cp1["ticks"] == 200
    assert cp1["ms_per_tick"] < TICK_MS
    assert cp1["micro_backchannels_triggered"] >= 1
    assert cp1["proactive_speaks_triggered"] >= 1
    assert cp1["proactive_overlapped_user_speech"] == 0

    diva = r1["diva_efference_copy_duplex"]
    assert diva["mean_echo_suppression_db"] > 10.0
    assert diva["interruption_vs_echo_auroc"] > 0.95
    assert diva["interruption_vs_backchannel_auroc"] > 0.95

    # Exact deterministic equality aside from wall-clock timings
    for k in ("diva_efference_copy_duplex", "affect_formant_coupling", "moshi_adapter_spec"):
        assert r1[k] == r2[k]
    assert r1["continuous_presence_200ticks"]["actions"] == r2["continuous_presence_200ticks"]["actions"]
    assert MoshiMlxAdapterSpec().frame_rate_hz == PRESENCE_HZ


def test_runtime_and_live_presence_hub_loopback_and_events(tmp_path) -> None:
    rt = VivaLivingVoiceRuntime(state_dir=tmp_path, use_real_neural=False)
    assert rt.vocal_organ.is_speaking is False

    events = list(rt.stream_chat_turn("Status check.", speak=True, enable_skydive=False))
    assert any(ev == "done" for ev, _ in events)
    assert rt.is_speaking is False
    assert rt.vocal_organ.is_speaking is False

    rt.vocal_organ.is_speaking = True
    bi = rt.barge_in(via="test_ws")
    assert bi["ok"] is True
    assert rt.vocal_organ.is_speaking is False

    with pytest.raises(ValueError, match="loopback-only"):
        LivePresenceHub(rt, host="0.0.0.0", port=8773)

    hub = LivePresenceHub(rt, host="127.0.0.1", port=8773)
    hub.warm_backchannel_cache()
    assert len(hub._backchannel_cache) >= 1

    # Simulated Skydive completion enqueues a proactive spoken insight
    hub._on_skydive_event(
        {"status": "DONE", "tool": "search_workspace", "arg": "vocal_organ", "summary": "verified 3 modules"}
    )
    assert len(rt.vocal_organ.pending_insights) == 1
    assert "verified 3 modules" in rt.vocal_organ.pending_insights[-1]

    # Exercise synchronous WS chat turn fanout path cleanly against mock asyncio client
    sent_payloads = []

    class _FakeWS:
        async def send(self, raw: str) -> None:
            sent_payloads.append(json.loads(raw))

    async def _run_turn() -> None:
        loop = asyncio.get_running_loop()
        hub._clients.add(_FakeWS())
        hub._run_chat_stream_sync("Say hello briefly.", voice=None, loop=loop, enable_skydive=False)
        await asyncio.sleep(0.05)

    asyncio.run(_run_turn())
    types = {p.get("type") for p in sent_payloads}
    assert "done" in types
    assert rt.vocal_organ.is_speaking is False
