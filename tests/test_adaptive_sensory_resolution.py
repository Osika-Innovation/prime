"""Standalone tests for `prime.native.adaptive_resolution` under `-W error`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from prime.native import (
    AdaptiveResolutionController,
    ModalityResolutionSpec,
    ModalityUncertaintyCalibrator,
    ResolutionTier,
    SemanticGravityMemory,
    embed_window_s15,
)


def _make_specs() -> list[ModalityResolutionSpec]:
    return [
        ModalityResolutionSpec(
            name="native_telemetry",
            modality="os_telemetry",
            energy_uj_by_tier={"low": 6.0, "med": 12.0, "high": 24.0},
            sample_budget_by_tier={"low": 4, "med": 16, "high": 64},
            always_on_baseline=True,
            max_detection_latency_ticks=1,
            max_high_res_refresh_ticks=12,
            uncertainty_budget=0.22,
            low_res_abs_floor=0.14,
        ),
        ModalityResolutionSpec(
            name="rf_corewlan",
            modality="rf_rssi",
            energy_uj_by_tier={"low": 8.0, "med": 16.0, "high": 32.0},
            sample_budget_by_tier={"low": 4, "med": 16, "high": 64},
            always_on_baseline=True,
            max_detection_latency_ticks=1,
            max_high_res_refresh_ticks=12,
            uncertainty_budget=0.22,
            low_res_abs_floor=0.14,
        ),
        ModalityResolutionSpec(
            name="optical_webcam",
            modality="optical_luma",
            energy_uj_by_tier={"low": 18.0, "med": 220.0, "high": 4200.0},
            sample_budget_by_tier={"low": 144, "med": 14400, "high": 2073600},
            always_on_baseline=False,
            max_detection_latency_ticks=1,
            max_high_res_refresh_ticks=12,
            uncertainty_budget=0.20,
            low_res_abs_floor=0.12,
        ),
    ]


def test_01_three_arm_isolated_optical_event_control() -> None:
    specs = _make_specs()
    T = 120
    t_s = [0.25 + 0.02 * math.sin(0.20 * i) for i in range(T)]
    r_s = [0.40 + 0.02 * math.cos(0.18 * i) for i in range(T)]
    o_low = [0.50 + 0.03 * math.sin(0.24 * i) for i in range(T)]
    o_hi = list(o_low)

    # Isolated optical-only shocks strictly between heartbeats (37 and 91); OS & RF stay flat!
    for k in (37, 91):
        o_low[k] += 0.95
        o_hi[k] += 1.25
    labels = [i in (37, 91) for i in range(T)]

    def _run_policy(policy: str) -> dict:
        ctrl = AdaptiveResolutionController(specs, policy=policy, heartbeat_every=8)
        for i in range(T):
            readers = {
                "native_telemetry": t_s[i],
                "rf_corewlan": r_s[i],
                "optical_webcam": (lambda tier, idx=i: o_low[idx] if tier == "low" else o_hi[idx]),
            }
            ctrl.step_tick(readers, ground_truth_event=labels[i])
        return ctrl.summary()

    s_all = _run_policy("always_high_res")
    s_naive = _run_policy("naive_polling_skip")
    s_adap = _run_policy("adaptive_resolution")

    assert s_all["event_detection_audit"]["fn"] == 0
    # Naive polling skips optical between heartbeats and misses isolated optical shocks
    assert s_naive["event_detection_audit"]["fn"] >= 1
    assert s_adap["event_detection_audit"]["fn"] == 0
    assert s_adap["event_detection_audit"]["recall"] == 1.0
    assert s_adap["bounded_latency"]["max_detection_latency_ticks"] <= 1
    assert s_adap["bounded_latency"]["latency_sla_satisfied"] is True
    assert s_adap["tier_counts"]["optical_webcam"]["high"] < s_all["tier_counts"]["optical_webcam"]["high"] * 0.35
    assert s_adap["sensor_energy_mj"] < s_all["sensor_energy_mj"] * 0.45
    assert s_adap["predicted_quietness_is_not_certified_absence"] is True


def test_02_conformal_calibrator_coverage_and_uncertainty_escalation() -> None:
    cal = ModalityUncertaintyCalibrator(window_size=36, target_alpha=0.10, warmup_samples=8)
    rng = np.random.default_rng(7711)
    for step in range(90):
        err = abs(float(rng.normal(0.0, 0.04)))
        gt = False
        if step == 45:
            err = 0.95
            gt = True
        cal.score_and_update(err, ground_truth_event=gt, freeze_on_shock=True)
    rep = cal.summary()
    assert rep["empirical_coverage"] >= 0.80
    assert rep["scored_coverage_count"] >= 70
    assert rep["expected_calibration_error"] <= 0.25

    # High-noise regime should trigger uncertainty_exceedance escalations automatically
    specs = _make_specs()
    ctrl = AdaptiveResolutionController(specs, policy="adaptive_resolution")
    for idx in range(72):
        noisy = 0.50 + float(rng.normal(0.0, 0.26)) if idx >= 18 else 0.50
        ctrl.step_tick(
            {
                "native_telemetry": 0.25,
                "rf_corewlan": 0.40,
                "optical_webcam": noisy,
            },
            ground_truth_event=False,
        )
    s = ctrl.summary()
    assert s["escalation_reasons"]["uncertainty_exceedance"] >= 1
    assert s["bounded_latency"]["max_high_res_staleness_ticks"]["optical_webcam"] <= 12


def test_03_semantic_gravity_selective_commitment_and_trng_refusal() -> None:
    mem = SemanticGravityMemory(min_recurrence_windows=18, cluster_cos_min=0.90, min_commit_skill=0.45)

    # 1. Recurring predictable cosine/sine rhythm -> compresses into verified operator + ExecutableGene
    stream = [0.45 * math.sin(0.25 * k) + 0.15 * math.cos(0.50 * k) for k in range(60)]
    committed = []
    for t in range(12, len(stream)):
        res = mem.observe_and_maybe_commit(
            window=stream[t - 12 : t],
            next_value=stream[t],
            modality="optical_luma",
            modality_idx=2,
            is_event=False,
        )
        if res["committed_operator_id"]:
            committed.append(res["committed_operator_id"])
    assert len(committed) >= 1
    op_id = committed[0]
    gene = mem.exported_genes[op_id]
    assert gene.verify_integrity() is True
    assert mem.genome.genes[op_id].status == "VERIFIED"
    assert mem.operators[op_id].compression_ratio > 2.0

    # 2. Unfamiliar regime (shifted mean & amplitude) stays in unfamiliar_learning_buffer
    mem_ood = mem.observe_and_maybe_commit(
        window=[2.2 + 0.1 * math.sin(1.4 * k) for k in range(12)],
        next_value=2.18,
        modality="optical_luma",
        modality_idx=2,
        is_event=False,
    )
    assert mem_ood["in_verified_basin"] is False
    assert mem.summary()["unfamiliar_learning_buffer_count"] >= 1

    # 3. TRNG white noise -> must commit ZERO operators
    mem_trng = SemanticGravityMemory(min_recurrence_windows=16)
    rng = np.random.default_rng(9991)
    noise = [float(x) for x in rng.uniform(-0.8, 0.8, size=80)]
    for t in range(12, len(noise)):
        mem_trng.observe_and_maybe_commit(
            window=noise[t - 12 : t],
            next_value=noise[t],
            modality="trng_control",
            modality_idx=0,
            is_event=False,
        )
    assert mem_trng.summary()["committed_operator_count"] == 0

    # 4. Regime drift inside matching centroid invalidates only that operator's assumption
    op = mem.operators[op_id]
    op_window = stream[40:52]
    z = embed_window_s15(op_window, modality_idx=2)
    assert float(np.dot(z, op.centroid_s15)) >= op.validity_cos_min
    for _ in range(3):
        mem.observe_and_maybe_commit(
            window=op_window,
            next_value=op.predict_next(op_window) + 0.65,
            modality="optical_luma",
            modality_idx=2,
            is_event=False,
        )
    assert mem.operators[op_id].active is False
    assert mem.genome.genes[op_id].status == "NEEDS_REPAIR"


def test_04_public_hygiene_no_holo_or_users_paths() -> None:
    src_path = Path(__file__).resolve().parents[1] / "prime" / "native" / "adaptive_resolution.py"
    txt = src_path.read_text(encoding="utf-8")
    assert "holo." not in txt
    assert "/Users/" not in txt
    assert ResolutionTier.LOW.value == "low"
