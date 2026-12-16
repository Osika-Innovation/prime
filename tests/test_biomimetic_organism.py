"""Strict `-W error` tests for PRIME Unified Biomimetic Organism (`#627`).

Verifies all five mathematical & architectural pillars plus dual-run receipt integrity:
  1. Part A: 4-way obstruction diagnosis separates optimization failure (0 DOFs added),
     coordinate singularity (multi-chart overlap), capacity deficit (MDL-justified growth),
     and chaotic/topological obstruction (Bank-2 abstention, 0 wasted DOFs vs unguarded bloat).
  2. Part B: OpenAI ATG Appendix A exact abelian cut-rank formula & flat Schmidt spectra across
     AME(4,3) perfect tensor vs non-perfect repetition/product codes vs non-abelian control
     (proving flat Schmidt != perfect tensor != Ryu-Takayanagi), plus 12-port spherical MDS
     `[12, 6, 7]_13` 50% hemisphere erasure recovery, 2-port unknown error correction, and
     moving-seam aperture-6 vs aperture-5 Singleton wall.
  3. Part C: OpenAI ATG Appendix B scored exterior powers -> Fermi-Dirac logistic tail via
     Euler's `pi*u / sinh(pi*u)` product, bounded-gate instability counterexample vs Lyapunov
     contractive stability proof, and toroidal heart phase-selective routing beating all
     non-oscillatory schedulers by >10x MSE.
  4. Part D: Plato's Key pretrained 8D audio SSM exact toroidal intertwining (`0.0` error,
     `kappa_2 = 1.0`), lazy recursive mode expansion, and non-normal Jordan `kappa_2 > 1e5` wall.
  5. Part E: Unified 5-arm comparative summary + cross-BLAS dual-run receipt integrity.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

from prime.observer import (
    ObstructionKind,
    SphericalHolonomicMemory12Port,
    ToroidalHeartRegulator,
    evaluate_biomimetic_organism_study,
    run_biomimetic_organism_study,
    verify_appendix_a_abelian_codes,
    verify_appendix_b_exterior_logistic,
)


def test_01_appendix_a_abelian_codes_and_12port_spherical_holonomic_memory() -> None:
    app_a = verify_appendix_a_abelian_codes()
    codes = app_a["appendix_a_abelian_codes"]

    # 1. Genuine 4-qutrit MDS perfect tensor: flat + maximal cut saturation on all cuts
    mds = codes["perfect_mds_4_qutrit"]
    assert mds["formula_matches_svd_all_cuts"] is True
    assert mds["flat_schmidt_spectrum"] is True
    assert mds["is_perfect_tensor_mds_saturated"] is True
    assert mds["gaussian_cut_rel_err"] < 0.03

    # 2. Flat-spectrum non-perfect codes prove flat Schmidt != perfect tensor != RT!
    assert codes["flat_non_perfect_repetition"]["flat_schmidt_spectrum"] is True
    assert codes["flat_non_perfect_repetition"]["is_perfect_tensor_mds_saturated"] is False
    assert codes["flat_non_perfect_product"]["flat_schmidt_spectrum"] is True
    assert codes["flat_non_perfect_product"]["is_perfect_tensor_mds_saturated"] is False
    assert codes["non_abelian_skewed_control"]["flat_schmidt_spectrum"] is False
    assert codes["non_abelian_skewed_control"]["strict_renyi_hierarchy_S0_gt_S1_gt_S2"] is True
    assert app_a["flat_schmidt_implies_perfect_tensor"] is False
    assert app_a["flat_schmidt_implies_ryu_takayanagi"] is False

    # 3. 12-port icosahedral MDS [12, 6, 7]_13 erasure recovery, error correction & moving seam
    holo = SphericalHolonomicMemory12Port()
    msg = [2, 10, 4, 8, 1, 12]
    ports = holo.encode_mds(msg)
    # Any 6 ports erased (50% hemisphere) -> 100% exact recovery
    half_erased = [None if i % 2 == 0 else ports[i] for i in range(12)]
    dec6 = holo.decode_erasures(half_erased)
    assert dec6["recoverable"] is True
    assert dec6["message"] == msg
    # 7 ports erased -> Singleton cut-capacity wall!
    seven_erased = [None if i < 7 else ports[i] for i in range(12)]
    assert holo.decode_erasures(seven_erased)["recoverable"] is False
    # 2 unknown-location adversarial errors corrected!
    bad = list(ports)
    bad[1] = (bad[1] + 4) % 13
    bad[10] = (bad[10] + 7) % 13
    corr = holo.decode_unknown_errors(bad, max_errors=2)
    assert corr["corrected"] is True
    assert corr["message"] == msg
    # Moving seam aperture 6 preserves 12/12 orientations; aperture 5 fails 0/12
    assert holo.moving_seam_sweep_recovery(msg, aperture_ports=6)["full_sweep_preserved"] is True
    assert holo.moving_seam_sweep_recovery(msg, aperture_ports=5)["orientations_recovered_exact"] == 0


def test_02_appendix_b_euler_logistic_and_toroidal_heart_stability() -> None:
    app_b = verify_appendix_b_exterior_logistic()
    assert app_b["all_finite_n_bounds_satisfied"] is True
    assert app_b["fermi_dirac_derivative_max_err"] < 1e-8
    for u_key in ("u_0.5", "u_1.0", "u_2.0"):
        chk = app_b["euler_product_and_barndorff_nielsen_mc"][u_key]
        assert chk["euler_abs_err"] < 1e-4
        assert abs(chk["mc_tail_pr_gt_u"] - chk["exact_fermi_dirac_tail"]) < 0.02

    stab = ToroidalHeartRegulator.audit_bounded_gate_stability()
    assert stab["bounded_logistic_gate_implies_bounded_dynamics"] is False
    assert stab["counterexample_exploded"] is True
    assert stab["stable_max_operator_norm_across_g"] < 1.0
    assert stab["stable_lyapunov_monotone_decay"] is True


def test_03_morphogenesis_4way_platos_key_and_unified_5arm_organism() -> None:
    s = run_biomimetic_organism_study()

    # Part A: 4-way obstruction diagnosis & adversarial controls
    pa = s["part_A_representational_morphogenesis"]
    assert pa["case_1_optimization_failure_zero_expansion"]["diagnosis"] == ObstructionKind.OPTIMIZATION_FAILURE.value
    assert pa["case_1_optimization_failure_zero_expansion"]["dofs_added"] == 0
    assert pa["case_1_optimization_failure_zero_expansion"]["bank"] == "BANK_1_CERTIFIED"

    assert pa["case_2_coordinate_singularity_multi_chart"]["diagnosis"] == ObstructionKind.COORDINATE_SINGULARITY.value
    assert pa["case_2_coordinate_singularity_multi_chart"]["dofs_added"] == 1

    assert pa["case_3_insufficient_capacity_mdl_expansion"]["diagnosis"] == ObstructionKind.INSUFFICIENT_CAPACITY.value
    assert pa["case_3_insufficient_capacity_mdl_expansion"]["mdl_cost_ledger"]["mdl_justifies_expansion"] is True
    assert pa["case_3_insufficient_capacity_mdl_expansion"]["bank"] == "BANK_1_CERTIFIED"

    assert pa["case_4_chaotic_obstruction_bank2_abstention"]["diagnosis"] == (
        ObstructionKind.GENUINE_TOPOLOGICAL_OR_COMPLEXITY_OBSTRUCTION.value
    )
    assert pa["case_4_chaotic_obstruction_bank2_abstention"]["dofs_added"] == 0
    assert pa["unguarded_expansion_on_chaos_harmful_ablation"]["mdl_rejected_expansion"] is True

    # Part C: Toroidal heart beats all non-oscillatory schedulers
    pc = s["part_C_toroidal_heart_and_appendix_B"]
    assert pc["heart_beats_all_non_oscillatory_schedulers"] is True
    assert pc["mse_reduction_vs_best_non_oscillatory"] > 10.0

    # Part D: Plato's Key pretrained SSM intertwiner + non-normal Jordan wall
    pd = s["part_D_platos_key_pretrained_ssm_intertwiner"]
    assert pd["exact_intertwiner_err_RA_minus_AtR"] < 1e-9
    assert pd["parameter_compression_ratio"] >= 2.0
    assert pd["lazy_blocks_selected_at_tol"] < 4
    assert pd["non_normal_jordan_wall_audit"]["requires_orthogonal_schur_not_naive_diag"] is True

    # Part E: Unified organism summary
    pe = s["part_E_unified_organism_5arm_summary"]["unified_biomimetic_prime_organism"]
    assert pe["phase_routing_cosine"] > 0.98
    assert pe["hemisphere_50pct_erasure_recovery"] == 1.0
    assert pe["unknown_2port_error_correction_exact"] is True
    assert pe["adversarial_chaos_wasted_dofs"] == 0
    assert pe["adversarial_opt_fail_wasted_dofs"] == 0
    assert pe["handles_pole_singularity_via_multi_chart"] is True
    assert pe["continual_task_a_retention_err"] < 0.05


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
        assert math.isclose(expected, actual, rel_tol=0.06, abs_tol=5e-4), (
            f"{path}: float mismatch {expected} vs {actual}"
        )
    else:
        assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_04_dual_run_receipt_guardrails_and_cross_blas_integrity() -> None:
    out = evaluate_biomimetic_organism_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0

    g = out["science"]["epistemic_guardrails"]
    assert g["flat_schmidt_implies_perfect_tensor_or_rt"] is False
    assert g["bounded_logistic_gate_implies_bounded_dynamics"] is False
    assert g["naive_diagonalization_works_on_non_normal_jordan"] is False
    assert g["blind_expansion_improves_chaos_or_bad_init"] is False
    assert g["coherence_equals_truth"] is False
    assert g["p_vs_np_claim"] == "NONE"
    assert g["zero_gpu_workload"] is True

    rp = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "biomimetic_organism_receipt.json"
    assert rp.exists()
    committed = json.loads(rp.read_text(encoding="utf-8"))
    committed_sha = hashlib.sha256(
        json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert committed["science_sha256"] == committed_sha
    _assert_cross_blas_match(committed["science"], out["science"])
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert committed["science_sha256"] == out["science_sha256"]
