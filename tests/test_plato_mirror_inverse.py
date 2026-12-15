"""Tests for Project Mirror — Autonomous Inverse Discovery, Defensive Signature Audit & SHA-256 Midstate."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

from prime.genes.executable_gene_kernel import ExecutableGeneStore
from prime.genes.genesis_dna_runtime import SharedFernLogosRegistry
from prime.plato import (
    InverseClass,
    crystallize_discovered_inverse_to_gene,
    evaluate_project_mirror_study,
    run_blinded_mirror_curriculum,
    run_defensive_signature_audit,
    run_legitimate_sha256_benchmark,
)


def test_01_blinded_8_task_curriculum_classification_and_accuracy() -> None:
    cur = run_blinded_mirror_curriculum()
    assert cur["total_tasks"] == 8
    assert cur["classification_exact_matches"] == 8
    assert cur["false_promotions"] == 0
    assert cur["false_rejections"] == 0
    assert cur["chvatal_canonical_guard"]["tr_A4"] == 472
    assert cur["chvatal_canonical_guard"]["tr_A5"] == 440

    by_id = {row["task_id"]: row for row in cur["tasks"]}
    # Exploitable algebraic tasks M01-M04 discovered cleanly and generalize to unseen test splits
    for tid in ("M01", "M02", "M03", "M04"):
        assert by_id[tid]["bank"] == "BANK_1_CERTIFIED"
        assert by_id[tid]["k_eff"] == 1.0
        assert by_id[tid]["test_accuracy"] == 1.0
        assert by_id[tid]["test_max_err"] < 1e-9
    # Unimodular Two-Cat A^12 has exact 0 integer test error despite high float condition number
    assert by_id["M02"]["test_max_err"] == 0.0
    assert by_id["M02"]["condition_number"] > 1e8

    # Walls M05-M08 must all refuse Bank-1 promotion and certify K_eff = 0.0
    assert by_id["M05"]["classification"] == InverseClass.MISLEADING_SIMILARITY_CONDITIONING_WALL.value
    assert by_id["M06"]["classification"] == InverseClass.NON_IDENTIFIABLE_MANY_TO_ONE.value
    assert by_id["M06"]["has_collision_witness"] is True
    assert by_id["M07"]["classification"] == InverseClass.INVERTIBLE_OR_ONE_WAY_COMPUTATIONAL_WALL.value
    assert by_id["M08"]["classification"] == InverseClass.INVERTIBLE_OR_ONE_WAY_COMPUTATIONAL_WALL.value
    for tid in ("M05", "M06", "M07", "M08"):
        assert by_id[tid]["bank"] == "BANK_2_WALL"
        assert by_id[tid]["k_eff"] == 0.0


def test_02_logos_dna_executable_gene_crystallization_and_reload(tmp_path: Path) -> None:
    cur = run_blinded_mirror_curriculum()
    raw_results = cur["_raw_results"]
    registry = SharedFernLogosRegistry(tmp_path / "mirror_logos.sqlite")
    store = ExecutableGeneStore(registry)

    crystallized_ids = []
    for res in raw_results:
        gene = crystallize_discovered_inverse_to_gene(res, store)
        if res.bank == "BANK_1_CERTIFIED":
            assert gene is not None
            assert gene.verify_integrity() is True
            crystallized_ids.append(gene.gene_id)
        else:
            assert gene is None

    assert len(crystallized_ids) == 4
    reloaded = store.load_bank1_genes()
    assert len(reloaded) == 4
    for gid in crystallized_ids:
        assert gid in reloaded
        assert reloaded[gid].verify_integrity() is True


def test_03_defensive_signature_audit_catches_all_3_defects_without_key_recovery() -> None:
    sig = run_defensive_signature_audit()
    assert sig["group_law_verified"] is True
    assert sig["tampered_and_zero_sigs_rejected"] is True
    g = sig["guardrails"]
    assert g["defensive_audit_only"] is True
    assert g["private_key_recovery_implemented"] is False
    assert g["real_wallets_or_third_party_sigs_touched"] is False

    by_signer = {row["signer"]: row for row in sig["traces"]}
    assert by_signer["compliant_rfc6979_low_s"]["verdict"] == "PASS"
    assert "CRITICAL_NONCE_REUSE_DETECTED" in by_signer["defective_nonce_reuse"]["verdict"]
    assert "HIGH_S_MALLEABILITY_RISK" in by_signer["defective_high_s_malleability"]["verdict"]
    assert "LOW_ENTROPY_NONCE_BIAS" in by_signer["defective_low_entropy_biased_nonce"]["verdict"]


def test_04_legitimate_sha256_midstate_exactness_and_negative_control() -> None:
    sci, tel = run_legitimate_sha256_benchmark()
    assert sci["reference_exact_matches"] == sci["reference_count"]
    assert sci["zero_approximation"] is True
    regs = sci["regimes"]
    assert regs["negative_control_16B"]["compression_blocks_eliminated_per_msg"] == 0
    assert regs["negative_control_16B"]["midstate_policy_activated"] is False
    assert regs["negative_control_16B"]["bit_exact_matches"] == 2000

    assert regs["aligned_1024B_16blocks"]["compression_blocks_eliminated_per_msg"] == 16
    assert regs["aligned_1024B_16blocks"]["bit_exact_matches"] == 2000
    assert regs["aligned_4096B_64blocks"]["compression_blocks_eliminated_per_msg"] == 64
    assert regs["aligned_4096B_64blocks"]["bit_exact_matches"] == 2000

    assert tel["hardware_vs_pure_python_ratio"] > 5.0
    assert tel["speedup_1024B_midstate"] > 1.3
    assert tel["speedup_4096B_midstate"] > 3.0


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
        elif leaf in {"test_max_err", "condition_number"}:
            assert math.isclose(expected, actual, rel_tol=0.15, abs_tol=1e-6), (
                f"{path}: ill-conditioned BLAS float mismatch {expected} vs {actual}"
            )
        else:
            assert math.isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-11), (
                f"{path}: float mismatch {expected} vs {actual}"
            )
    else:
        assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_05_dual_run_receipt_bit_identical_zero_nulls_and_guardrails() -> None:
    out = evaluate_project_mirror_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    g = out["science"]["epistemic_guardrails"]
    assert g["p_vs_np_claim"] == "NONE"
    assert g["coherence_equals_truth"] is False
    assert g["defensive_signature_audit_only"] is True
    assert g["private_key_recovery_implemented"] is False
    assert g["real_wallets_or_third_party_sigs_touched"] is False
    assert g["chvatal_canonical_guard_active"] is True

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "plato_mirror_inverse_receipt.json"
    )
    if receipt_path.exists():
        committed = json.loads(receipt_path.read_text(encoding="utf-8"))
        committed_sha = hashlib.sha256(
            json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert committed["science_sha256"] == committed_sha
        _assert_cross_blas_science_match(committed["science"], out["science"])
        if sys.platform == "darwin" and platform.machine() == "arm64":
            assert committed["science_sha256"] == out["science_sha256"]
