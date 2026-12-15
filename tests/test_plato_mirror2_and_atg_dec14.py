"""Tests for Project Mirror II (Compositional Invention) & OpenAI Dec-14 Family-385 ATG Primitives."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene, ExecutableGeneStore, JEPA_DIM
from prime.genes.genesis_dna_runtime import SharedFernLogosRegistry
from prime.plato import (
    atg_record_cost_bound,
    atg_smith_adelic_rank_loss,
    atg_soft_direct_sum_price,
    evaluate_project_mirror2_study,
    evaluate_project_mirror_study,
    fontaine_two_layer_height_audit,
    run_dec14_atg_verification_suite,
    run_defensive_signature_audit,
    run_legitimate_sha256_benchmark,
    run_mirror2_invention_curriculum,
)


def test_01_dec14_soft_direct_sum_and_record_cost_bounds() -> None:
    tri = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)]
    res_t = atg_soft_direct_sum_price([2.0, 3.5, 1.0], tri)
    assert res_t["width_W_S"] > 1.49
    assert res_t["sandwich_holds"] is True
    assert res_t["soft_direct_sum_price"] >= res_t["max_summand"]

    res_s = atg_soft_direct_sum_price([2.0, 3.5, 1.0], [(0.0, 0.0)])
    assert res_s["width_W_S"] == 0.0
    assert res_s["soft_direct_sum_price"] == 3.5

    loc = atg_record_cost_bound(same_location=True, dist_ab=0.0, alphabet_size=16, h_inf_before=2.5, h_inf_after=2.5)
    assert loc["local_copy_free"] is True
    assert loc["wire_cost_upper_bound_nats"] == 0.0
    assert loc["height_preserved"] is True

    wire = atg_record_cost_bound(same_location=False, dist_ab=1.5, alphabet_size=16, h_inf_before=2.5, h_inf_after=2.5)
    assert wire["wire_cost_upper_bound_nats"] > 4.0


def test_02_dec14_smith_adelic_rank_loss_unimodular_vs_prime_power() -> None:
    dec14 = run_dec14_atg_verification_suite()
    cat12 = dec14["smith_cat12_unimodular"]
    assert cat12["is_unimodular"] is True
    assert cat12["smith_factors"] == [1, 1]
    assert cat12["total_rank_loss_lhs"] == 0.0
    assert cat12["bound_holds"] is True

    d27 = dec14["smith_diag_27"]
    assert d27["is_unimodular"] is False
    assert d27["smith_factors"] == [1, 27]
    assert d27["total_rank_loss_lhs"] > 0.5
    assert d27["bound_holds"] is True

    m3 = dec14["smith_3x3"]
    assert m3["bound_holds"] is True
    assert m3["margin"] >= 0.0


def test_03_dec14_fontaine_two_layer_height_theorem11_numerical_audit() -> None:
    dec14 = run_dec14_atg_verification_suite()
    assert dec14["all_fontaine_bounds_hold"] is True
    assert len(dec14["fontaine_theorem_1_1_audits"]) == 6
    for row in dec14["fontaine_theorem_1_1_audits"]:
        assert row["theorem_1_1_b2_holds"] is True
        assert row["theorem_1_1_b3_holds"] is True
        assert row["margin_b2"] > 0.0
        assert row["margin_b3"] > 0.0
        assert row["epistemic_status"] == "BANK_2_NUMERICAL_VERIFIED_UNFORMALIZED"


def test_04_mirror2_withheld_compositional_invention_i01_to_i06() -> None:
    cur2 = run_mirror2_invention_curriculum()
    assert cur2["constructive_success_count"] == 5
    assert cur2["adversarial_abstention_count"] == 2

    by_id = {row["task_id"]: row for row in cur2["tasks"]}
    assert "INV(ASINH)" in by_id["I01"]["invented_expression"] and "LOG" in by_id["I01"]["invented_expression"]
    assert "CRT_DECONV([2, 9])" in by_id["I02"]["invented_expression"] and "ASINH" in by_id["I02"]["invented_expression"]
    assert "INV(LOG) o Q^{-10} o LOG" == by_id["I03"]["invented_expression"]
    assert by_id["I04"]["active_probes_used"] > 0
    assert by_id["I05"]["invented_expression"] == "EXACT_FRACTION_UNIMODULAR(SMITH_LOSS=0)"
    assert by_id["I05"]["test_max_err"] == 0.0

    for tid in ("I01", "I02", "I03", "I04", "I05"):
        assert by_id[tid]["bank"] == "BANK_1_CERTIFIED"
        assert by_id[tid]["test_accuracy"] == 1.0
        assert by_id[tid]["test_max_err"] < 1e-8

    # Both adversarial controls must abstain cleanly in Bank 2
    assert by_id["I06a"]["classification"] == "NON_IDENTIFIABLE_MANY_TO_ONE"
    assert by_id["I06a"]["k_eff"] == 0.0
    assert by_id["I06b"]["classification"] == "INVERTIBLE_OR_ONE_WAY_COMPUTATIONAL_WALL"
    assert by_id["I06b"]["k_eff"] == 0.0

    # CompositionalMirrorInventor strictly beats all 4 conventional baselines
    base = cur2["baselines_comparison"]
    assert base["I01_withheld_composition"]["direct_linear"] > 0.1
    assert base["I01_withheld_composition"]["poly_deg2_symbolic_reg"] > 0.01
    assert base["I01_withheld_composition"]["damped_float_pinv"] > 0.1
    assert base["I04_passive_linear_without_probes_err"] > 0.2
    assert base["I05_prime_exact_int_err"] == 0.0


def test_05_mirror2_logos_dna_crystallization_of_invented_intertwiner(tmp_path: Path) -> None:
    cur2 = run_mirror2_invention_curriculum()
    raw = {row["task_id"]: row for row in cur2["_raw_rows"]}
    reg = SharedFernLogosRegistry(tmp_path / "mirror2_logos.sqlite")
    store = ExecutableGeneStore(reg)

    crystallized = 0
    for tid in ("I01", "I03", "I04", "I05"):
        row = raw[tid]
        q_mat = np.asarray(row["linear_core_matrix"], dtype=np.float64)
        r = q_mat.shape[0]
        gene = ExecutableGene(
            gene_id=f"mirror2:{tid}:r{r}",
            family="mirror2_invented_composition",
            adapter_kind="linear",
            ambient_dim=r,
            reduced_rank=r,
            R_enc=np.eye(r, dtype=np.float64),
            Q_core=q_mat,
            D_read=np.eye(r, dtype=np.float64)[0],
            delta_intertwine=float(row["test_max_err"]),
            norm_Q=float(np.linalg.norm(q_mat, 2)),
            rho_Q=float(np.max(np.abs(np.linalg.eigvals(q_mat)))),
            c_disc_flops=int(row["discovery_ops"]),
            c_fast_base_flops=int(max(1, row["exec_ops_per_query"])),
            c_ambient_flops=int(max(2, r ** 3)),
            origin_agent="antigravity-mirror2-inventor",
            lean_anchor="ProjectPlatoFoundations.observable_intertwining_horizon_bound",
            jepa_z=np.ones(JEPA_DIM, dtype=np.float64) / math.sqrt(JEPA_DIM),
        )
        assert gene.verify_integrity() is True
        store.publish_bank1_gene(gene)
        crystallized += 1

    reloaded = store.load_bank1_genes()
    assert len(reloaded) == crystallized == 4


def test_06_mirror1_610_self_audit_brent_gate_and_defensive_metrics() -> None:
    m1 = evaluate_project_mirror_study(write_receipt=False)
    tasks = {row["task_id"]: row for row in m1["science"]["track1_blinded_curriculum"]["tasks"]}
    # #610 self-audit: actual discovery_ops (56) > sqrt(257)=16 -> PROBED_WITHIN_SQRT_P_BUDGET on small 257,
    # while still below sqrt(65536)=256 on M08, and BOTH stay quarantined in Bank 2!
    assert "PROBED_WITHIN_SQRT_P_BUDGET" in tasks["M07"]["discovered_mechanism"]
    assert "REFUSED_UNSTRUCTURED_SQRT_P_WALL" in tasks["M08"]["discovered_mechanism"]
    assert tasks["M07"]["bank"] == "BANK_2_WALL" and tasks["M08"]["bank"] == "BANK_2_WALL"

    sig = run_defensive_signature_audit()
    assert sig["birthday_expected_distinct_r"] > 31.0
    by_s = {row["signer"]: row for row in sig["traces"]}
    assert "r_chi2_8bins" in by_s["compliant_rfc6979_low_s"]
    msb = by_s["defective_msb_range_biased_no_reuse"]
    assert msb["r_reuse_across_distinct_msgs"] == 0
    assert sig["guardrails"]["private_key_recovery_implemented"] is False

    sha_sci, _ = run_legitimate_sha256_benchmark()
    assert sha_sci["epistemic_guardrails"]["exact_execution_optimization_only"] is True
    assert sha_sci["epistemic_guardrails"]["cryptographic_inversion_claimed"] is False
    assert sha_sci["epistemic_guardrails"]["mining_probability_improved"] is False


def _assert_cross_blas_science_match(expected: Any, actual: Any, path: str = "science") -> None:
    assert type(expected) is type(actual), f"{path}: type mismatch {type(expected)} vs {type(actual)}"
    if isinstance(expected, dict):
        assert set(expected.keys()) == set(actual.keys()), f"{path}: key mismatch"
        for k in expected:
            _assert_cross_blas_science_match(expected[k], actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), f"{path}: len mismatch"
        for i, (e_i, a_i) in enumerate(zip(expected, actual)):
            _assert_cross_blas_science_match(e_i, a_i, f"{path}[{i}]")
    elif isinstance(expected, float):
        leaf = path.rsplit(".", 1)[-1]
        if leaf == "test_max_err" and expected < 1e-11:
            assert actual < 1e-11, f"{path}: expected machine-epsilon <1e-11, got {actual}"
        elif leaf == "I05_float_lstsq_err":
            # Deliberately failing ill-conditioned float64 baseline on unimodular M^8;
            # exact value depends on LAPACK/BLAS backend (Accelerate vs OpenBLAS), must stay non-trivial > 1e-5.
            assert actual > 1e-5, f"{path}: expected ill-conditioned float baseline failure >1e-5, got {actual}"
        else:
            assert math.isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-11), (
                f"{path}: float mismatch {expected} vs {actual}"
            )
    else:
        assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_07_dual_run_receipt_bit_identical_zero_nulls() -> None:
    out = evaluate_project_mirror2_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    assert out["science"]["epistemic_guardrails"]["dec14_unformalized_theorems_in_bank2"] is True

    rp = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "plato_mirror2_invention_receipt.json"
    )
    if rp.exists():
        committed = json.loads(rp.read_text(encoding="utf-8"))
        committed_sha = hashlib.sha256(
            json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert committed["science_sha256"] == committed_sha
        _assert_cross_blas_science_match(committed["science"], out["science"])
        if sys.platform == "darwin" and platform.machine() == "arm64":
            assert committed["science_sha256"] == out["science_sha256"]
