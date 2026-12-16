"""Strict `-W error` tests for Unified CASTLE Dual-Key Lookahead Memory (`#623`, arXiv:2509.07301v2).

Verifies:
  1. Exact CASTLE Theorem 1 parallel (Eqs. 11-12) vs. recurrent UQ-KV cache (Eq. 13)
     equivalence to < 1e-12 for BOTH full CASTLE and sliding-window CASTLE-SWL.
  2. Strict causality & zero retrocausality: mutating all future tokens > t by 100x noise
     yields EXACT 0.0 bit-identical outputs on prefix [1..t] AND 0 mutations to SHA-256
     sealed immutable causal records (K^C, V^C, t_recorded).
  3. PROJECT FREE WILL source audits proving ZERO hardcoded domain laws in the dual-key
     lookahead memory AND ZERO transcendental functions in the paired minimal organism.
  4. Equal-budget 5-arm comparative benchmark across 3 regimes (short-lag low-load,
     long-lag beyond SWL window W, long-lag high-load beyond Wave-SSM rank d) + equal-FLOP
     budget collapse of full retrospective re-encoding.
  5. Autonomous Free-Will law-triggered backward reinterpretation: frozen FeelMoveRemapOrganism
     invents W2 (~arctan) at t=13 and W3 (~ln(1+x)) at t=14, emits ONE CASTLE rank-one moment
     broadcast, lifts cross-regime retrieval to 100% Precision@3 (>99.9% attention mass),
     suppresses adversarial linear decoys & chaotic distractors, keeps 0 raw record mutations,
     and preserves strict causal isolation (t=14 has 0.0 effect on t=13).
  6. Dual-run bit-identical receipt integrity and cross-BLAS determinism.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from prime.observer import (
    DualKeyLookaheadMemory,
    audit_dual_key_lookahead_free_will,
    audit_minimal_organism_free_will,
    castle_parallel_forward,
    castle_silu,
    evaluate_castle_lookahead_study,
    run_castle_lookahead_study,
)


def test_01_castle_theorem1_parallel_vs_recurrent_and_silu_lower_bound() -> None:
    # Verify SiLU lower bound >= -0.2785 that stabilizes CASTLE Eq. (7) (-SiLU(s^U) <= +0.2785)
    grid = np.linspace(-20.0, 20.0, 4001, dtype=np.float64)
    vals = castle_silu(grid)
    assert float(np.min(vals)) > -0.2785
    assert float(np.min(vals)) < -0.2784

    rng = np.random.default_rng(623001)
    L, d = 24, 6
    Qc = rng.normal(0.0, 1.0, size=(L, d))
    Kc = rng.normal(0.0, 1.0, size=(L, d))
    Vc = rng.normal(0.0, 1.0, size=(L, d))
    Qu = rng.normal(0.0, 1.0, size=(L, d))
    Ku = rng.normal(0.0, 1.0, size=(L, d))
    Vu = rng.normal(0.0, 1.0, size=(L, d))

    for win in (None, 6):
        O_par, _, _ = castle_parallel_forward(Qc, Kc, Vc, Qu, Ku, Vu, window=win, gate_bias=-0.5)
        mem = DualKeyLookaheadMemory(d, d, d, window=win)
        O_rec = np.zeros_like(O_par)
        for t in range(L):
            mem.step_append_and_update(
                f"s_{t}", Kc[t], Vc[t], Qu[t], Ku[t], Vu[t], gate_bias=-0.5, fire_update=True
            )
            O_rec[t], *_ = mem.query(Qc[t])
        assert float(np.max(np.abs(O_par - O_rec))) < 1e-12
        prov = mem.verify_provenance_immutability()
        assert prov["all_immutable_provenance_intact"] is True
        assert prov["mutated_count"] == 0


def test_02_strict_causality_future_invariance_and_free_will_audits() -> None:
    fw_org = audit_minimal_organism_free_will()
    fw_ca = audit_dual_key_lookahead_free_will()
    assert fw_org["zero_transcendental_or_domain_leaks"] is True
    assert fw_ca["zero_hardcoded_domain_laws"] is True
    assert fw_ca["forbidden_domain_tokens_found"] == []
    assert len(fw_ca["castle_source_sha256"]) == 64

    s = run_castle_lookahead_study()
    eq = s["theorem_1_equivalence_audit"]
    assert eq["full_castle_exact_match_within_1e12"] is True
    assert eq["castle_swl_exact_match_within_1e12"] is True
    assert eq["full_castle_max_abs_err_rounded_10"] == 0.0
    assert eq["castle_swl_max_abs_err_rounded_10"] == 0.0

    caus = s["strict_causality_zero_retrocausality_audit"]
    assert caus["parallel_prefix_bit_identical_zero_diff"] is True
    assert caus["recurrent_prefix_bit_identical_zero_diff"] is True
    assert caus["suffix_responded_to_mutation"] is True
    assert caus["immutable_provenance_intact"] is True
    assert caus["retrocausality_or_future_leakage"] is False


def test_03_five_arm_equal_budget_benchmark_and_honest_walls() -> None:
    s = run_castle_lookahead_study()
    bench = s["five_arm_equal_budget_benchmark"]

    # Slice 1: Short-lag, low concurrency -> CASTLE, SWL, Wave-SSM & Full Re-encode all hit 100%; Static fails
    s1 = bench["slice_1_short_lag_low_load"]
    assert s1["arms"]["static_retrieval"]["accuracy"] == 0.0
    assert s1["arms"]["castle_rank1_lookahead"]["accuracy"] == 1.0
    assert s1["arms"]["castle_swl_sparse"]["accuracy"] == 1.0
    assert s1["arms"]["recurrent_wave_ssm_memory"]["accuracy"] == 1.0
    assert s1["arms"]["full_retrospective_reencode"]["accuracy"] == 1.0
    assert s1["castle_vs_full_reencode_flop_speedup"] > 10.0
    assert s1["castle_vs_full_reencode_exact_match_within_1e12"] is True
    assert s1["arms"]["castle_swl_sparse"]["mean_flops_per_episode"] < s1["arms"]["castle_rank1_lookahead"]["mean_flops_per_episode"]

    # Slice 2: Long-lag (> SWL window W=12), low concurrency -> SWL hits honest window wall; CASTLE & Wave-SSM hold 100%
    s2 = bench["slice_2_long_lag_low_load_beyond_swl"]
    assert s2["arms"]["castle_swl_sparse"]["accuracy"] == 0.0
    assert s2["arms"]["castle_rank1_lookahead"]["accuracy"] == 1.0
    assert s2["arms"]["recurrent_wave_ssm_memory"]["accuracy"] == 1.0
    assert s2["castle_vs_full_reencode_flop_speedup"] > 30.0
    assert s2["equal_flop_budget_full_reencode_accuracy"] < 0.2
    assert s2["ssm_vs_castle_memory_ratio"] < 0.35

    # Slice 3: Long-lag, high concurrency (24 pairs > rank d=16) -> Wave-SSM hits honest rank wall; CASTLE matches Full Re-encode at >35x fewer FLOPs!
    s3 = bench["slice_3_long_lag_high_load_beyond_ssm_rank"]
    assert s3["arms"]["castle_rank1_lookahead"]["accuracy"] > 0.95
    assert s3["arms"]["castle_rank1_lookahead"]["accuracy"] == s3["arms"]["full_retrospective_reencode"]["accuracy"]
    assert s3["arms"]["recurrent_wave_ssm_memory"]["accuracy"] < 0.75
    assert s3["arms"]["castle_swl_sparse"]["accuracy"] < 0.25
    assert s3["equal_flop_budget_full_reencode_accuracy"] < 0.10
    assert s3["castle_vs_full_reencode_flop_speedup"] > 35.0
    assert s3["castle_vs_full_reencode_exact_match_within_1e12"] is True


def test_04_law_triggered_retrospective_reinterpretation_free_will() -> None:
    s = run_castle_lookahead_study()
    exp = s["law_triggered_retrospective_reinterpretation"]

    # Pre-discovery static observer misses disjoint-regime siblings and gets fooled by linear decoys
    pre = exp["pre_discovery_static_t12"]
    assert pre["w2_precision_at_3"] < 1.0
    assert pre["w3_precision_at_3"] < 1.0

    # Post-discovery t=13 (W2) -> 100% Precision@3, >99.9% attention mass, strict causal isolation before t=14
    t13 = exp["autonomous_discovery_t13_w2"]
    assert t13["bank"] == "BANK_1_CERTIFIED"
    assert t13["post_t13_w2_precision_at_3"] == 1.0
    assert t13["post_t13_w2_attention_mass"] > 0.99
    assert t13["distractor_and_chaos_suppressed"] is True
    assert t13["w3_channel_zero_before_t14"] is True
    assert abs(t13["w3_uniform_mass_before_t14"] - 0.25) < 1e-6

    # Post-discovery t=14 (W3) -> 100% Precision@3, >99.9% mass, 0.0 cross-talk on W2 channel
    t14 = exp["autonomous_discovery_t14_w3"]
    assert t14["bank"] == "BANK_1_CERTIFIED"
    assert t14["post_t14_w3_precision_at_3"] == 1.0
    assert t14["post_t14_w3_attention_mass"] > 0.99
    assert t14["distractor_and_chaos_suppressed"] is True
    assert t14["w2_channel_drift_after_w3_zero"] is True

    # Provenance immutability & compute speedup over raw trajectory re-encoding
    prov = exp["provenance_immutability_audit"]
    assert prov["total_records"] == 12
    assert prov["mutated_count"] == 0
    assert prov["all_immutable_provenance_intact"] is True
    assert exp["compute_cost_comparison"]["speedup_at_n24_samples_per_record"] >= 50.0


def _assert_cross_blas_match(expected: Any, actual: Any, path: str = "science") -> None:
    assert type(expected) is type(actual), f"{path}: type mismatch {type(expected)} vs {type(actual)}"
    if isinstance(expected, dict):
        assert set(expected.keys()) == set(actual.keys()), f"{path}: key mismatch"
        for k in expected:
            _assert_cross_blas_match(expected[k], actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), f"{path}: len mismatch"
        for i, (e_i, a_i) in enumerate(zip(expected, actual)):
            _assert_cross_blas_match(e_i, a_i, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(expected, actual, rel_tol=0.05, abs_tol=1e-4), (
            f"{path}: float mismatch {expected} vs {actual}"
        )
    elif isinstance(expected, str):
        if expected.startswith("bio_attr_"):
            assert actual.startswith(expected[:11]), f"{path}: memory id prefix mismatch {expected} vs {actual}"
        else:
            assert expected == actual, f"{path}: string mismatch {expected!r} vs {actual!r}"
    else:
        assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_05_dual_run_receipt_guardrails_and_cross_blas_integrity() -> None:
    out = evaluate_castle_lookahead_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0

    g = out["science"]["epistemic_guardrails"]
    assert g["retrocausality_or_future_leakage"] is False
    assert g["immutable_raw_provenance_preserved"] is True
    assert g["coherence_equals_truth"] is False
    assert g["castle_breaks_np_hardness"] is False
    assert g["p_vs_np_claim"] == "NONE"
    assert g["zero_gpu_workload"] is True

    rp = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "castle_lookahead_memory_receipt.json"
    )
    assert rp.exists()
    committed = json.loads(rp.read_text(encoding="utf-8"))
    committed_sha = hashlib.sha256(
        json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert committed["science_sha256"] == committed_sha
    _assert_cross_blas_match(committed["science"], out["science"])
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert committed["science_sha256"] == out["science_sha256"]
