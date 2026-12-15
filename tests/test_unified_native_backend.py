"""Standalone tests for `prime.native.unified_backend` & `prime.native.sensory_cortex`."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from prime.native import (
    CIC2KConfig,
    EventDetectionAudit,
    NervousCellConfig,
    PersistentSensoryCortex,
    SensoryCortexConfig,
    UnifiedNativeBackend,
)


def test_01_metal_kernel_bundle_emission_valid_and_deterministic() -> None:
    backend = UnifiedNativeBackend()
    b1 = backend.emit_metal_kernel_bundle(n_modes=16, substeps=16)
    b2 = backend.emit_metal_kernel_bundle(n_modes=16, substeps=16)
    assert b1["dual_torus_sha256"] == b2["dual_torus_sha256"]
    assert b1["eqprop_sha256"] == b2["eqprop_sha256"]
    assert "prime_dual_torus_fused_settle" in b1["dual_torus_msl"]
    assert "prime_bipartite_eqprop_step" in b1["eqprop_msl"]
    assert "threadgroup float co_r[16];" in b1["dual_torus_msl"]


def test_02_cic2k_config_defaults_match_2048_simd32() -> None:
    c = CIC2KConfig.cic2k()
    assert c.population_k == 2048
    assert c.population_k % c.tile_size == 0
    assert c.k_nl == pytest.approx(0.015)


def test_03_piecewise_theorem_x_exactness_with_common_mode_spans() -> None:
    backend = UnifiedNativeBackend()
    # 1024-step stream mixing common-mode spans (certifiable!) and active differential bursts
    T = 1024
    di = np.zeros(T, dtype=np.float64)
    dq = np.zeros(T, dtype=np.float64)
    # Block of common-mode constant drive
    di[64:256] = 0.25
    dq[64:256] = 0.25
    # Active chiral burst
    tt = np.arange(96, dtype=np.float64)
    di[384:480] = 0.35 * np.cos(0.45 * tt)
    dq[384:480] = 0.35 * np.sin(0.45 * tt)
    # Trailing common-mode coast
    di[512:] = 0.10
    dq[512:] = 0.10

    cfg = NervousCellConfig(**{**NervousCellConfig.adaptive_nervous(state_dim=8).__dict__, "use_coherence_gate": False})
    res = backend.execute_temporal_stream(di, dq, cfg=cfg, block_size=32, mode="piecewise_theorem_x", verify_exact_vs_sequential=True)
    assert res["theorem_x_certified"] is True
    assert res["blocks_fast_forwarded"] >= 20
    assert res["blocks_sequential"] >= 3
    assert res["active_tick_fraction"] < 0.30
    assert res["max_abs_err_vs_sequential"] < 1e-11
    assert res["total_us"] == pytest.approx(res["routing_us"] + res["compute_us"], abs=1e-2)


def test_04_piecewise_temporal_refuses_gated_or_tanh_skip_honestly() -> None:
    backend = UnifiedNativeBackend()
    di = np.zeros(128, dtype=np.float64)
    dq = np.zeros(128, dtype=np.float64)
    esn_res = backend.execute_temporal_stream(di, dq, cfg=NervousCellConfig.esn(), block_size=32)
    assert esn_res["theorem_x_certified"] is False
    assert esn_res["blocks_fast_forwarded"] == 0
    assert esn_res["blocks_sequential"] == 4


def test_05_spatial_coherent_block_compaction_beats_dense_and_tracks_routing() -> None:
    backend = UnifiedNativeBackend()
    N = 16384
    scores = np.zeros(N, dtype=np.float64)
    scores[: 64 * 32] = 5.0  # 12.5% active tiles (64 of 512 tiles)
    dr = 0.2 * np.cos(np.arange(N, dtype=np.float64) * 0.01)
    di = 0.2 * np.sin(np.arange(N, dtype=np.float64) * 0.01)

    d_res = backend.execute_spatial_population(scores, dr, di, mode="dense", substeps=16)
    c_res = backend.execute_spatial_population(
        scores, dr, di, mode="coherent_block", substeps=16, active_fraction=0.125, verify_active_vs_dense=True
    )
    assert c_res["effective_simd_lanes"] == 64 * 32 * 16
    assert d_res["effective_simd_lanes"] == N * 16
    assert c_res["max_abs_err_active_tiles"] < 1e-12
    assert c_res["total_us"] < d_res["total_us"]
    assert c_res["routing_overhead_pct"] > 0.0


def test_06_spatial_scattered_sparse_pays_more_lanes_than_coherent_block() -> None:
    backend = UnifiedNativeBackend()
    N = 4096
    scores = np.ones(N, dtype=np.float64)
    dr = np.zeros(N, dtype=np.float64)
    di = np.zeros(N, dtype=np.float64)
    # 1 scattered active cell in every tile -> all 128 tiles touched!
    scattered = np.arange(0, N, 32, dtype=np.int64)
    s_res = backend.execute_spatial_population(scores, dr, di, mode="scattered", scattered_idx=scattered, substeps=8)
    c_res = backend.execute_spatial_population(scores, dr, di, mode="coherent_block", active_fraction=0.125, substeps=8)
    assert s_res["effective_simd_lanes"] > 4 * c_res["effective_simd_lanes"]


def test_07_router_includes_overhead_and_pluggable_metal_executor() -> None:
    called = []

    def fake_metal(k: int, di: np.ndarray, dq: np.ndarray) -> dict:
        called.append((k, int(di.shape[0])))
        return {"host_us": 120.5, "gpu_us": 30.0}

    backend = UnifiedNativeBackend(metal_executor=fake_metal)
    sel = backend.select_and_report(population_k=4096)
    assert sel["selected"] == "GPU_METAL_SRAM"
    assert sel["router_overhead_us"] >= 0.0

    res = backend.execute_spatial_population(
        np.ones(2048), np.zeros(2048), np.zeros(2048), mode="metal_cic2k"
    )
    assert called == [(2048, 128)]
    assert res["metal_gpu_us"] == 30.0


def test_08_sensory_cortex_audio_blocked_without_explicit_authorization() -> None:
    cortex = PersistentSensoryCortex()
    assert cortex.cfg.audio_authorized is False
    with pytest.raises(PermissionError):
        cortex.ingest_scalar(0.1, modality="acoustic_open_loop")


def test_09_sensory_cortex_amp_guard_enforced() -> None:
    with pytest.raises(ValueError):
        SensoryCortexConfig(max_audio_amplitude=0.09)


def test_10_independent_event_audit_tracks_tp_fp_tn_fn() -> None:
    aud = EventDetectionAudit()
    aud.record(predicted_event=True, ground_truth_event=True)
    aud.record(predicted_event=False, ground_truth_event=True)  # FN missed event
    aud.record(predicted_event=True, ground_truth_event=False)  # FP false prediction
    aud.record(predicted_event=False, ground_truth_event=False)
    s = aud.summary()
    assert s["tp"] == 1 and s["fn"] == 1 and s["fp"] == 1 and s["tn"] == 1
    assert s["miss_rate"] == pytest.approx(0.5)
    assert s["false_prediction_rate"] == pytest.approx(0.5)


def test_11_persistent_cortex_predicts_oscillatory_stream_and_catches_injected_anomalies() -> None:
    tt = np.arange(120, dtype=np.float64)
    sig = 0.5 * np.sin(0.25 * tt) + 0.2 * np.cos(0.50 * tt)
    labels = [False] * len(sig)
    for idx in (45, 82, 106):
        sig[idx] += 1.8
        labels[idx] = True

    rng = np.random.default_rng(587)
    trng = rng.uniform(-0.5, 0.5, size=96)
    res = PersistentSensoryCortex.run_persistent_audit(sig, labels, trng)
    sig_aud = res["signal_audit"]
    ev = sig_aud["event_detection_audit"]
    assert ev["tp"] >= 2
    assert ev["fn"] <= 1
    assert ev["false_prediction_rate"] <= 0.10
    assert res["trng_null_audit"]["no_leak_passed"] is True


def test_12_trng_negative_control_stays_unpredictable() -> None:
    trng = [(int.from_bytes(os.urandom(4), "little") / float(2 ** 32)) - 0.5 for _ in range(96)]
    tt = np.arange(96, dtype=np.float64)
    sig = np.sin(0.22 * tt)
    res = PersistentSensoryCortex.run_persistent_audit(sig, [False] * len(sig), trng)
    assert res["signal_audit"]["prequential_skill"] > 0.70
    assert res["trng_null_audit"]["prequential_skill"] <= 0.05
    assert res["trng_null_audit"]["no_leak_passed"] is True


def test_13_sensory_cortex_epistemic_locks_and_snapshot_atomic_write(tmp_path: Path) -> None:
    cortex = PersistentSensoryCortex()
    for k in range(30):
        step = cortex.ingest_scalar(math.sin(0.3 * k))
        assert step["sensory_predictability_is_not_general_reasoning"] is True
        assert step["coherence_equals_truth"] is False
    out = cortex.write_snapshot(tmp_path / "snap.json")
    assert out.exists()
    txt = out.read_text(encoding="utf-8")
    assert '"sensory_predictability_is_not_general_reasoning": true' in txt
    assert '"p_vs_np_claim": "NONE"' in txt
    assert '"raw_media_saved_to_disk": false' in txt


def test_14_quiet_coast_skips_stationary_ticks() -> None:
    cortex = PersistentSensoryCortex()
    for _ in range(40):
        cortex.ingest_scalar(0.42)
    snap = cortex.snapshot()
    assert snap["quiet_skipped_steps"] >= 10
    assert snap["steps_seen"] == 40
