"""Tests for PROJECT PLATO — Multiresolution Kernel Profile K_p(k), Fontaine Audit & Frozen Observer."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

from prime.plato import (
    OBSERVER_ARCHITECTURE_BRIDGE,
    abel_summation_smith_loss_from_delta_k,
    audit_bit_complexity_and_swell,
    audit_fontaine_ainf_implementation,
    audit_frozen_observer_cleanliness,
    audit_insufficiency_controls,
    compute_ramified_implicit_derivation,
    compute_witt_w2_derivation,
    evaluate_kernel_observer_study,
    kernel_profile_mod_pk,
    multiresolution_kernel_tower,
    run_frozen_observer_discovery_experiment,
    verify_abel_summation_bridge,
)


def test_01_kernel_profile_differences_and_abel_summation_exactness() -> None:
    # diag(1, 3, 27): K_3(1)=2, K_3(2)=3, K_3(3)=4, K_3(4)=4 -> Delta K = [2, 1, 1, 0], Delta^2 = {0:1, 1:1, 3:1}
    ab1 = verify_abel_summation_bridge([[1, 0, 0], [0, 3, 0], [0, 0, 27]], prime=3)
    assert ab1["exact_p_primary_factor_recovery"] is True
    assert ab1["abel_identity_exact_lt_1e12"] is True
    assert ab1["max_abel_vs_snf_err"] < 1e-13
    assert ab1["det_limit_match"] is True
    assert ab1["coarse_limit_match"] is True
    assert ab1["delta_k_torsion"] == [2, 1, 1, 0]
    assert ab1["adaptive_stop_k"] == 4

    # diag(1, 9, 9): same det=81 & mod-3 rank, yet adaptive stops at k=3 with Delta K = [2, 2, 0]
    ab2 = verify_abel_summation_bridge([[1, 0, 0], [0, 9, 0], [0, 0, 9]], prime=3)
    assert ab2["exact_p_primary_factor_recovery"] is True
    assert ab2["abel_identity_exact_lt_1e12"] is True
    assert ab2["delta_k_torsion"] == [2, 2, 0]
    assert ab2["adaptive_stop_k"] == 3

    # Rectangular 3x4 rank-2 matrix diag(3, 9) + zero col/row
    ab3 = verify_abel_summation_bridge([[3, 0, 0, 0], [0, 9, 0, 0], [0, 0, 0, 0]], prime=3)
    assert ab3["rank_q"] == 2
    assert ab3["exact_p_primary_factor_recovery"] is True
    assert ab3["abel_identity_exact_lt_1e12"] is True

    # Direct check of raw K_p(k) on scrambled 3x3 matrix
    mat_scr = [[1, 3, 27], [2, 9, 63], [1, 6, 36]]
    t_scr = multiresolution_kernel_tower(mat_scr, prime=3, max_k=6)
    ab_scr = verify_abel_summation_bridge(mat_scr, prime=3)
    assert ab_scr["abel_identity_exact_lt_1e12"] is True
    assert t_scr["max_intermediate_bits"] <= 8


def test_02_bit_complexity_coefficient_swell_and_four_insufficiency_controls() -> None:
    sw = audit_bit_complexity_and_swell()
    sc = sw["scrambled_6x6_torsion"]
    assert sc["recovered_p3_factors"] == [1, 1, 3, 9, 27, 27]
    assert sc["snf_max_intermediate_bits"] > sc["mod_pk_max_intermediate_bits"]
    assert sc["bit_op_speedup"] > 1.5

    pair = sw["scrambled_pair_separation_per_bit_op"]
    assert pair["K_3_at_k1_collides"] is True
    assert pair["separated_at_k2"] is True
    assert pair["distinguishability_per_bit_op_gain"] > 3.0

    ins = audit_insufficiency_controls()
    assert ins["I1_unprobed_prime_blind_spot"]["insufficiency_proven"] is True
    assert ins["I2_coarse_depth1_blind_spot"]["insufficiency_proven"] is True
    assert ins["I3_rank_deficiency_vs_deep_torsion"]["insufficiency_proven"] is True
    assert ins["I4_archimedean_height_blind_spot"]["insufficiency_proven"] is True


def test_03_brutal_fontaine_audit_catches_two_defects_and_verifies_w2() -> None:
    fa = audit_fontaine_ainf_implementation()
    assert fa["legacy_612_genuinely_constructs_ainf_mod_xi2"] is False
    assert fa["legacy_612_reproduces_specialized_valuation_formulas"] is True
    assert fa["genuine_truncated_algebraic_derivations"]["all_joyal_leibniz_exact"] is True

    # Defect 1: unramified unit congruence 10 = 1 + 3^2 has v_3(delta_3) = 1, missed by #612
    d1 = fa["defects_caught_by_genuine_algebraic_check"]["defect_1_unramified_unit_congruence_x10_p3"]
    assert d1["true_vp_partial_via_W2"] == 1
    assert d1["legacy_612_missed_p3_entirely"] is True

    # Defect 2: wild ramification sqrt(2) at p=2 has v_2(partial sqrt(2)) = -3/2, not -1/2
    d2 = fa["defects_caught_by_genuine_algebraic_check"]["defect_2_wild_ramification_sqrt2_at_p2"]
    assert d2["defect_proven"] is True
    assert compute_ramified_implicit_derivation(2)["derived_vp_partial_sqrt_p"] == -1.5
    assert compute_witt_w2_derivation(10, 3)["vp_delta_p"] == 1


def test_04_frozen_observer_discovery_and_theseus_abel_law() -> None:
    cl = audit_frozen_observer_cleanliness()
    assert cl["clean_zero_domain_leaks"] is True
    assert len(cl["source_sha256"]) == 64

    exp = run_frozen_observer_discovery_experiment()
    bench = exp["held_out_benchmark"]
    assert bench["learner_beats_coarse_on_accuracy"] is True
    assert bench["learner_beats_snf_on_bit_ops"] is True
    assert bench["learner_beats_all_static_on_utility"] is True
    assert bench["arms"]["PRIME_FROZEN_ADAPTIVE_LEARNER"]["frozen"] is True
    assert bench["arms"]["PRIME_FROZEN_ADAPTIVE_LEARNER"]["accuracy"] >= 0.9

    th = exp["theseus_strict_free_will_abel_law"]
    assert th["discovered_and_promoted"] is True
    assert th["origin_class"] == "AUTONOMOUS_BLIND_DISCOVERY"
    assert th["schema_key_hint_free"] is True
    assert th["frontier_tokens_charged"] == 0
    assert th["unseen_max_err"] < 1e-6


def test_05_architecture_bridge_and_dual_run_receipt() -> None:
    assert "MOVING_OBSERVER" in OBSERVER_ARCHITECTURE_BRIDGE
    assert "INVISIBLE_THIRD" in OBSERVER_ARCHITECTURE_BRIDGE
    assert OBSERVER_ARCHITECTURE_BRIDGE["FONTAINE_DERIVATIVE"]["status"] == "PARTIAL_WITH_PROVEN_GAP"

    ab = abel_summation_smith_loss_from_delta_k(3, [2, 1, 1, 0], prime=3, lam=1.0)
    assert ab["Z_abel"] > 1.0

    # Check raw single-level mod p^k bound guarantees max_intermediate_bits <= theoretical cap
    kres = kernel_profile_mod_pk([[12, 27, 9], [18, 81, 0], [3, 9, 27]], prime=3, k=3)
    assert kres["max_intermediate_bits"] <= kres["theoretical_bit_cap"]

    out = evaluate_kernel_observer_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    assert out["science"]["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"
    assert out["science"]["epistemic_guardrails"]["schema_keyed_snf_excluded_from_autonomous_discovery"] is True

    rp = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "plato_kernel_observer_receipt.json"
    if rp.exists():
        committed = json.loads(rp.read_text(encoding="utf-8"))
        committed_sha = hashlib.sha256(
            json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert committed["science_sha256"] == committed_sha
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert committed["science_sha256"] == out["science_sha256"]
