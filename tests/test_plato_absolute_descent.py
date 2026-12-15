#!/usr/bin/env python3
"""Canonical PRIME Project Plato Phase XVII — Absolute Geometry & Descent Suite (6 strict tests)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from prime.plato import (
    EXTENDED_GROWTH_OPS_6,
    check_frobenius_descent_mod_p,
    cracked_seam_min_bits,
    run_absolute_descent_experiment,
    verify_entropy_witt_carry_cocycle,
)

PRIME_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = PRIME_ROOT / "docs" / "receipts" / "plato_absolute_descent_receipt.json"
LEAN_FILE = PRIME_ROOT / "lean" / "ProjectPlatoPhase17AbsoluteDescent.lean"


def test_01_six_way_growth_ops_pairwise_distinct() -> None:
    assert len(EXTENDED_GROWTH_OPS_6) == 6
    sigs = set()
    for props in EXTENDED_GROWTH_OPS_6.values():
        sigs.add(
            (
                props["exact_closure"],
                props["zero_forgetting"],
                props["dim_additive"],
                props["dim_subadditive_on_overlap"],
                props["dim_multiplicative"],
                props["requires_irreducible_poly"],
                props["is_modular_quotient"],
                props["requires_cocycle_check"],
            )
        )
    assert len(sigs) == 6
    assert EXTENDED_GROWTH_OPS_6["DESCENT_GLUING"]["dim_subadditive_on_overlap"] is True


def test_02_entropy_and_witt_carry_2cocycle_identities() -> None:
    for p in (3, 5):
        res = verify_entropy_witt_carry_cocycle(p=p)
        assert res["archimedean_additivity_err"] < 1e-12
        assert res["archimedean_2cocycle_err"] < 1e-12
        assert res["witt_carry_additivity_max_err_mod_p"] == 0
        assert res["witt_carry_2cocycle_max_err_mod_p"] == 0


def test_03_flat_overlap_descent_vs_direct_sum_and_twisted_h1_obstruction() -> None:
    r = run_absolute_descent_experiment()["science"]
    flat = r["flat_overlap_descent"]
    assert flat["glued"] is True
    assert flat["obstruction"] == "NONE"
    assert flat["cocycle_defect"] < 1e-10
    assert flat["overlap_compatibility_err"] < 1e-10
    assert flat["global_dim"] == 5
    assert flat["direct_sum_dim"] == 9
    assert flat["dims_saved_vs_direct_sum"] == 4
    assert flat["max_local_chart_err"] < 1e-10
    assert flat["approx_blend_err"] > 0.1
    assert flat["gene_verified"] is True

    twisted = r["twisted_h1_mobius_neg_control"]
    assert twisted["glued"] is False
    assert twisted["obstruction"] == "NONTRIVIAL_H1_COCYCLE_OBSTRUCTION"
    assert twisted["cocycle_defect"] >= 2.0 - 1e-9
    assert twisted["gene_verified"] is False


def test_04_cracked_seam_bit_bound_and_frobenius_descent() -> None:
    flat_bits = cracked_seam_min_bits(4, eps=1e-6, arch_weights=(0.5, 0.5), bad_prime_indices=((3, 1.0),), cocycle_defect=0.0)
    twist_bits = cracked_seam_min_bits(4, eps=1e-6, arch_weights=(0.5, 0.5), bad_prime_indices=((3, 1.0),), cocycle_defect=2.0)
    assert twist_bits["total_min_seam_bits"] > flat_bits["total_min_seam_bits"]

    inv = check_frobenius_descent_mod_p([[(1, 0), (3, 0)]], p=5)
    assert inv["descends_to_fp"] is True
    assert inv["frobenius_leg_detected"] is False

    leg = check_frobenius_descent_mod_p([[(1, 0), (0, 1)]], p=5)
    assert leg["descends_to_fp"] is False
    assert leg["frobenius_leg_detected"] is True
    assert leg["rank_combined_span"] > leg["rank_base"]


def test_05_dual_run_receipt_zero_nulls_and_guardrails() -> None:
    r1 = run_absolute_descent_experiment()
    r2 = run_absolute_descent_experiment()
    assert r1["science_sha256"] == r2["science_sha256"]
    assert r1["json_null_count"] == 0
    assert RECEIPT_PATH.exists()
    disk = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    live_sha = hashlib.sha256(
        json.dumps(r1["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert disk["science_sha256"] == live_sha
    g = disk["science"]["epistemic_guardrails"]
    assert g["compiled_external_14m_lean_corpus"] is False
    assert g["computable_bound_ne_polytime"] is True
    assert g["dlog_shortcut_claimed"] is False
    assert g["p_vs_np_claim"] == "NONE"


def test_06_lean4_phase17_clean_source_and_axioms() -> None:
    src = LEAN_FILE.read_text(encoding="utf-8")
    stripped = re.sub(r"/\-.*?\-/", "", src, flags=re.S)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "ac_rfl" not in stripped

    toolchain_lean = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.31.0" / "bin" / "lean"
    lean_which = shutil.which("lean")
    lean_bin = toolchain_lean if toolchain_lean.exists() else (Path(lean_which) if lean_which else toolchain_lean)
    if lean_bin.exists():
        proc = subprocess.run([str(lean_bin), str(LEAN_FILE)], capture_output=True, text=True, check=False)
        if "no default toolchain configured" not in proc.stderr:
            assert proc.returncode == 0
            out = proc.stdout + "\n" + proc.stderr
            assert "sorryAx" not in out
            assert "Quot.sound" not in out
            assert "Classical.choice" not in out
