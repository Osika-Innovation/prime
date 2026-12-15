"""Strict `-W error` tests for Project Plato — The Knot and the Mirror (`#616`).

Verifies:
  1. Universal det=1 companion family M(t) across elliptic Hecke–Satake (Ramanujan tau),
     parabolic Jordan (t=+-2 non-diagonalizable counterexample), and hyperbolic Arnold Cat (t=3).
  2. Three constructive counterexample audits proving:
       - ramification_implies_nonzero_monodromy == False
       - nontrivial_holonomy_implies_strictly_positive_min_energy == False
       - nonsplit_extension_implies_computational_hardness == False
  3. Nonlinear Möbius triple-overlap gluing (flat Bank 1 vs twisted H^1 != 0 knot in Bank 2).
  4. PROJECT FREE WILL frozen-code autonomous discovery across 10 unfamiliar blinded tasks
     with cryptographic discoverer source-SHA256 audit (0 handcoded domain tokens), complete
     5-stage cost accounting (Supplied vs Frozen Autonomous vs Naive Ambient), and honest
     observer-alphabet boundary abstention on U9 (2x/(1-x^2) missing arctan).
  5. Cross-BLAS bit-identical dual-run receipt integrity (0 nulls, strict guardrails).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from prime.plato import (
    UniversalCompanionM,
    analyze_universal_companion_family,
    audit_frozen_discoverer_cleanliness,
    audit_three_false_equivalences,
    evaluate_knot_and_mirror_study,
    run_free_will_frozen_discovery_benchmark,
    run_nonlinear_triple_overlap_study,
)


def test_01_universal_companion_family_elliptic_parabolic_hyperbolic() -> None:
    res = analyze_universal_companion_family()
    ids = res["universal_identities"]
    for key in (
        "elliptic_ramanujan_p2",
        "parabolic_jordan_plus2",
        "parabolic_jordan_minus2",
        "hyperbolic_arnold_cat_3",
    ):
        assert ids[key]["all_identities_exact"] is True
        assert ids[key]["det_one_err"] == 0.0
        assert ids[key]["reciprocal_conjugacy_err"] == 0.0

    # Hecke–Satake–Chebyshev exactness on Ramanujan Delta
    hsc = res["hecke_satake_chebyshev"]
    assert hsc["coprime_multiplicative_violations"] == 0
    assert hsc["coprime_pairs_checked_up_to_27"] > 70
    assert hsc["collision_defect_p2_tau2sq_minus_tau4"] == 2048
    assert hsc["collision_defect_p2_equals_2_pow_11"] is True
    assert hsc["collision_defect_p3_tau3sq_minus_tau9"] == 177147
    assert hsc["collision_defect_p3_equals_3_pow_11"] is True
    assert hsc["tau_2_pow_n_exact_int_err_n1_to_14"] == 0
    assert hsc["satake_basis_cond_p2"] < 2.0

    # Parabolic Jordan counterexample: non-diagonalizable yet exact O(1) at n = 10^6!
    par = res["parabolic_jordan_counterexample"]
    assert par["diagonalizable"] is False
    assert par["rank_M_minus_I"] == 1
    assert par["nilpotent_N_sq_err"] == 0.0
    assert par["exact_jordan_form"] == [[1, 1], [0, 1]]
    assert par["exact_fast_forward_int_err"] == 0
    assert par["exact_entry_bit_length_at_1e6"] <= 21
    conds = [row["eig_basis_cond"] for row in par["eigenvector_cond_blowup_as_t_to_2"]]
    assert conds[-1] > 10_000.0 and conds[0] < conds[1] < conds[2] < conds[3]

    # Hyperbolic Arnold Cat: SL(2, Z) conjugate, exact int roundtrip vs float64 precision wall
    hyp = res["hyperbolic_arnold_cat"]
    assert hyp["sl2z_conjugacy_to_arnold_cat_exact"] is True
    assert hyp["exact_int_roundtrip_err"] == 0
    assert hyp["float64_catastrophic_failure"] is True

    # Direct Chebyshev power verification across all 3 regimes
    for t_val in (-0.53, 2.0, -2.0, 3.0):
        mc = UniversalCompanionM(t_val)
        p5 = mc.power_closed_form(5)
        cur = mc.matrix.copy()
        for _ in range(4):
            cur = cur @ mc.matrix
        assert float(abs(p5 - cur).max()) < 1e-10


def test_02_three_constructive_counterexample_audits() -> None:
    aud = audit_three_false_equivalences()

    # Audit 1: Ramification != nonzero monodromy
    a1 = aud["audit_1_ramification_vs_monodromy"]
    assert a1["claim_holds"] is False
    ce1 = a1["cases"]["counterexample_finite_order_ramified"]
    assert ce1["is_ramified"] is True
    assert ce1["monodromy_is_zero"] is True
    assert ce1["monodromy_norm"] == 0.0
    assert ce1["post_base_change_inertia_err"] == 0.0
    assert a1["cases"]["steinberg_ramified"]["fast_forward_t100_err"] == 0.0

    # Audit 2: Nontrivial holonomy != strictly positive minimum energy
    a2 = aud["audit_2_holonomy_vs_min_energy"]
    assert a2["claim_holds"] is False
    assert a2["cases"]["connected_su2_irreducible_no_fixed_vec"]["strictly_positive"] is True
    ce2a = a2["cases"]["counterexample_A_connected_u2_reducible"]
    assert ce2a["holonomy_dist_from_I"] > 1.0
    assert ce2a["lambda_0"] == 0.0
    assert ce2a["invariant_sector_block_cross_norm"] == 0.0
    assert ce2a["frustrated_sector_lambda_0"] > 0.5
    ce2b = a2["cases"]["counterexample_B_connected_so3_rotation_axis"]
    assert ce2b["holonomy_dist_from_I"] > 1.0 and ce2b["lambda_0"] == 0.0
    ce2c = a2["cases"]["counterexample_C_disconnected_mixed_su2"]
    assert ce2c["global_lambda_0"] == 0.0 and ce2c["zero_eigenvalue_multiplicity"] == 2

    # Audit 3: Non-split algebraic extension != computational hardness
    a3 = aud["audit_3_nonsplit_vs_hardness"]
    assert a3["claim_holds"] is False
    assert a3["witt_z9_homomorphic_splitting_sections"] == 0
    assert a3["witt_z25_fast_forward"]["exact_err"] == 0
    assert a3["heisenberg_h3_unipotent"]["non_abelian_commutator_Z_entry"] == 1
    assert a3["heisenberg_h3_unipotent"]["o1_closed_form_err"] == 0
    assert a3["paper_614_repaired_smith_torsion_check"]["padded_10_unit_pivots_match_exact"] is True
    assert a3["honest_hard_controls"]["chvatal_12v_tr_A4"] == 472
    assert a3["honest_hard_controls"]["chvatal_12v_tr_A5"] == 440
    assert a3["honest_hard_controls"]["brent_shortcut_allowed"] is False


def test_03_nonlinear_triple_overlap_flat_vs_twisted_knot() -> None:
    nl = run_nonlinear_triple_overlap_study()
    flat = nl["flat_mobius_triple_cover"]
    twist = nl["twisted_mobius_h1_knot"]
    assert flat["glued"] is True
    assert flat["bank"] == "BANK_1_CERTIFIED"
    assert flat["triple_cocycle_defect"] == 0.0
    assert flat["dynamical_equivariance_err"] == 0.0
    assert flat["naive_euclidean_blend_err"] > 0.25

    assert twist["glued"] is False
    assert twist["bank"] == "BANK_2_OBSTRUCTION"
    assert twist["obstruction"] == "NONLINEAR_H1_TRIPLE_OVERLAP_KNOT"
    assert twist["triple_cocycle_defect"] > 0.25
    assert twist["cracked_seam_min_bits"] > 10.0


def test_04_free_will_frozen_discovery_zero_leaks_and_alphabet_boundary() -> None:
    clean = audit_frozen_discoverer_cleanliness()
    assert clean["zero_handcoded_domain_rules"] is True
    assert clean["forbidden_domain_leaks"] == []
    assert len(clean["frozen_discoverer_source_sha256"]) == 64

    fw = run_free_will_frozen_discovery_benchmark()
    assert fw["total_unfamiliar_tasks"] == 10
    assert fw["autonomous_bank1_discoveries"] == 7
    assert fw["honest_bank2_abstentions"] == 3
    assert fw["false_promotions"] == 0
    assert fw["observer_alphabet_gap_cleanly_separated"] is True

    by_id = {row["task_id"]: row for row in fw["tasks"]}
    # U1a & U1b discover exact Ramanujan prime-tower recurrences WITHOUT any Satake/Hecke code!
    assert by_id["U1a_prime_tower_sequence"]["frozen_autonomous"]["discovered_coeffs"] == [-24, -2048]
    assert by_id["U1a_prime_tower_sequence"]["frozen_autonomous"]["test_max_err"] == 0.0
    u1b_fa = by_id["U1b_coprime_flat_collision_curved_table"]["frozen_autonomous"]
    assert u1b_fa["flat_on_coprime"] is True
    assert u1b_fa["discovered_tower_recurrences"]["2"]["coeffs"] == [-24, -2048]
    assert u1b_fa["discovered_tower_recurrences"]["3"]["coeffs"] == [252, -177147]

    # U2..U5 resolve non-diagonalizable, hyperbolic-int, non-split Witt, and non-Abelian Heisenberg
    assert by_id["U2_warped_parabolic_jordan"]["frozen_autonomous"]["nilpotent_order"] == 2
    assert by_id["U2_warped_parabolic_jordan"]["frozen_autonomous"]["test_max_err"] == 0.0
    assert by_id["U3_unseen_hyperbolic_M5_integer"]["frozen_autonomous"]["test_max_err"] == 0.0
    assert by_id["U4_nonsplit_witt_mod25_carry"]["frozen_autonomous"]["discovered_affine_ab"] == [7, 3]
    assert by_id["U4_nonsplit_witt_mod25_carry"]["frozen_autonomous"]["test_max_err"] == 0.0
    assert by_id["U5_scrambled_heisenberg_unipotent"]["frozen_autonomous"]["nilpotent_order"] == 3
    assert by_id["U5_scrambled_heisenberg_unipotent"]["frozen_autonomous"]["test_max_err"] == 0.0

    # U6 flat vs twisted nonlinear triple-overlap gluing
    assert by_id["U6_nonlinear_triple_overlap_gluing"]["frozen_autonomous"]["flat_glued"] is True
    assert by_id["U6_nonlinear_triple_overlap_gluing"]["frozen_autonomous"]["twisted_refused"] is True

    # U7, U8 irreducible walls + U9 observer-alphabet gap (supplied wins, frozen abstains!)
    for tid in (
        "U7_non_conjugate_logistic_chaos_3p7",
        "U8_unstructured_bijection_mod_65537",
        "U9_rational_angle_doubling_missing_arctan",
    ):
        assert by_id[tid]["frozen_autonomous"]["bank"] == "BANK_2_WALL"
        assert by_id[tid]["frozen_autonomous"]["k_eff"] == 0.0
    assert by_id["U9_rational_angle_doubling_missing_arctan"]["supplied_oracle"]["bank"] == "BANK_1_CERTIFIED"
    assert by_id["U9_rational_angle_doubling_missing_arctan"]["supplied_oracle"]["test_max_err"] == 0.0

    # Complete 5-stage cost accounting present on EVERY task
    req_cost_keys = {"discovery_ops", "encode_ops", "propagate_ops", "decode_ops", "cert_ops", "precision_bits"}
    for row in fw["tasks"]:
        c = row["frozen_autonomous"]["cost_5stage"]
        assert set(c.keys()) == req_cost_keys
        assert c["discovery_ops"] > 0


def test_05_dual_run_receipt_cross_blas_bit_identical_zero_nulls_and_guardrails() -> None:
    out = evaluate_knot_and_mirror_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0

    g = out["science"]["epistemic_guardrails"]
    assert g["p_vs_np_claim"] == "NONE"
    assert g["coherence_equals_truth"] is False
    assert g["ramification_implies_nonzero_monodromy"] is False
    assert g["nontrivial_holonomy_implies_strictly_positive_min_energy"] is False
    assert g["nonsplit_extension_implies_computational_hardness"] is False
    assert g["diagonalization_necessary_for_fast_forwarding"] is False
    assert g["satake_handcoded_in_discoverer"] is False
    assert g["free_will_frozen_source_audited"] is True
    assert g["zero_gpu_workload"] is True

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "plato_knot_and_mirror_receipt.json"
    )
    assert receipt_path.exists()
    committed = json.loads(receipt_path.read_text(encoding="utf-8"))
    committed_sha = hashlib.sha256(
        json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert committed["science_sha256"] == committed_sha
    assert committed["science_sha256"] == out["science_sha256"]
