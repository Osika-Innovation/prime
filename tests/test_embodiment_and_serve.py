"""Tests for standalone PRIME Live Eye embodiment and :8770 loopback HTTP daemon."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from prime.embodiment.live_eye import LiveEyeEngine, SensoryAction
from prime.serve.daemon import create_prime_server


def test_live_eye_thought_economics_chiral_echo_and_privacy() -> None:
    eye = LiveEyeEngine()
    calm_frame = np.full((32, 32, 3), 120.0, dtype=np.float64)

    # Warm up on static calm scene -> surprise drops and frontier tokens hit 0
    for _ in range(18):
        res = eye.observe(calm_frame)
    assert res.surprise < 0.08
    assert res.frontier_tokens_spent == 0
    assert abs(res.latent_norm - 1.0) < 1e-6

    # Chiral self-echo suppression: speaker echo alone is rejected while external speech triggers barge-in
    t = np.arange(512, dtype=np.float64)
    speaker_ref = 0.6 * np.sin(2.0 * math.pi * 0.07 * t)
    # Delayed & phase-shifted self-echo only (no human speech)
    mic_echo_only = 0.45 * speaker_ref + 0.15 * np.roll(speaker_ref, 1)
    res_echo = eye.observe(
        calm_frame, mic_pcm=mic_echo_only, speaker_ref_pcm=speaker_ref, is_speaking=True
    )
    assert res_echo.self_echo_suppression_db >= 18.0
    assert res_echo.action != SensoryAction.BARGE_IN_INTERRUPT

    # Now add external human voice while speaking -> immediate barge-in interrupt
    human_voice = 0.35 * np.sin(2.0 * math.pi * 0.19 * t + 0.4)
    res_barge = eye.observe(
        calm_frame,
        mic_pcm=mic_echo_only + human_voice,
        speaker_ref_pcm=speaker_ref,
        is_speaking=True,
    )
    assert res_barge.action == SensoryAction.BARGE_IN_INTERRUPT
    assert eye.speaking is False

    # Sharp visual novelty triggers higher attention / escalation
    rng = np.random.default_rng(123)
    novel_frame = rng.uniform(0.0, 255.0, size=(32, 32, 3))
    novel_frame[:16, :16, :] = 0.0
    novel_frame[16:, 16:, :] = 255.0
    res_novel = eye.observe(novel_frame)
    assert res_novel.surprise > 0.20

    # Privacy-by-construction buffer purge
    eye.purge_ephemeral_buffers()
    assert eye.status_snapshot()["ephemeral_buffers_active"] is False

    # Export certified Bank-1 sensory gene
    gene = eye.export_bank1_sensory_gene()
    assert gene.verify_integrity() is True


def test_prime_daemon_loopback_auth_and_endpoints(tmp_path: Path) -> None:
    # Refuses non-loopback host binding
    with pytest.raises(ValueError, match="loopback-only"):
        create_prime_server(host="0.0.0.0", port=0, state_dir=tmp_path)

    srv, ctx = create_prime_server(host="127.0.0.1", port=0, state_dir=tmp_path)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. Unauthenticated health check succeeds
        with urllib.request.urlopen(f"{base}/prime/health", timeout=3) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["p_vs_np_claim"] == "NONE"
        assert health["bank1_gene_count"] >= 1

        # 2. Protected endpoint rejects missing Bearer token with 401
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/prime/observatory/feed", timeout=3)
        assert exc_info.value.code == 401
        exc_info.value.close()

        auth_headers = {
            "Authorization": f"Bearer {ctx.auth_token}",
            "Content-Type": "application/json",
        }

        # 3. Authenticated kernel step (SSM mode)
        req_ssm = urllib.request.Request(
            f"{base}/prime/kernel/step",
            data=json.dumps({"u": [0.5, 0.2, 1.0, 0.8]}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with urllib.request.urlopen(req_ssm, timeout=3) as resp:
            step_out = json.loads(resp.read().decode("utf-8"))
        assert step_out["ok"] is True
        assert step_out["mode"] == "dual_torus_ssm"

        # 4. Authenticated kernel step (Live Eye mode with frame)
        frame_8x8 = [[100.0] * 8 for _ in range(8)]
        req_eye = urllib.request.Request(
            f"{base}/prime/kernel/step",
            data=json.dumps({"frame": frame_8x8}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with urllib.request.urlopen(req_eye, timeout=3) as resp:
            eye_out = json.loads(resp.read().decode("utf-8"))
        assert eye_out["ok"] is True
        assert eye_out["mode"] == "live_eye"

        # 5. Authenticated foundry spawn mounts Bank-1 inherited genes automatically
        req_spawn = urllib.request.Request(
            f"{base}/prime/foundry/spawn",
            data=json.dumps({"name": "daemon-worker", "kondo_budget": 15.0}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with urllib.request.urlopen(req_spawn, timeout=3) as resp:
            spawn_out = json.loads(resp.read().decode("utf-8"))
        assert spawn_out["ok"] is True
        assert spawn_out["mounted_gene_count"] >= 1

        # 6. Observatory feed reflects Bank-1 genes, Live Eye state, and sibling count
        req_feed = urllib.request.Request(
            f"{base}/prime/observatory/feed", headers=auth_headers, method="GET"
        )
        with urllib.request.urlopen(req_feed, timeout=3) as resp:
            feed = json.loads(resp.read().decode("utf-8"))
        assert feed["ok"] is True
        assert feed["sibling_count"] == 2  # prime-root + spawned daemon-worker
        assert feed["live_eye"]["step_count"] == 1
        assert feed["live_eye"]["ephemeral_buffers_active"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)
