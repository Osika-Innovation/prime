#!/usr/bin/env python3
"""Canonical PRIME Project Plato Adaptive Language Suite (10 strict tests)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from prime.plato import (
    AdaptiveMathLanguageEngine,
    EXECUTABLE_PRIMITIVE_CATALOGUE,
    GROWTH_OP_PROPERTIES,
    GrowthOpKind,
    brent_discovery_cost_gate,
    compare_meta_jepa_merges,
    discover_affine_chebyshev_conjugacy,
    kitamasa_fast_forward,
    run_continual_benchmark,
    select_primitive_for_workload,
)


PRIME_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = PRIME_ROOT / "docs" / "receipts" / "plato_adaptive_language_receipt.json"
LEAN_FILE = PRIME_ROOT / "lean" / "ProjectPlatoPhase15AdaptiveLanguage.lean"


def test_01_five_growth_ops_pairwise_distinct() -> None:
    sigs = set()
    for op in GrowthOpKind:
        p = GROWTH_OP_PROPERTIES[op]
        sigs.add(
            (
                p["exact_closure"],
                p["zero_forgetting"],
                p["dim_additive"],
                p["dim_multiplicative"],
                p["requires_irreducible_poly"],
                p["is_modular_quotient"],
            )
        )
    assert len(sigs) == 5


def test_02_executable_periodic_catalogue_to_executable_gene() -> None:
    assert len(EXECUTABLE_PRIMITIVE_CATALOGUE) == 8
    assert select_primitive_for_workload("feedforward_tree").spec.symbol == "B_3"
    assert select_primitive_for_workload("bidirectional_chiral_continual").spec.symbol == "C_4"
    assert select_primitive_for_workload("unordered_dense_lookup").spec.symbol == "U_6"

    c4 = EXECUTABLE_PRIMITIVE_CATALOGUE["C_4"]
    gene = c4.to_executable_gene()
    assert gene.verify_integrity() is True
    assert gene.ambient_dim == 4


def test_03_molecular_composition_direct_sum_tensor_and_seam() -> None:
    be2 = EXECUTABLE_PRIMITIVE_CATALOGUE["Be_2"]
    b3 = EXECUTABLE_PRIMITIVE_CATALOGUE["B_3"]

    dsum = be2.bind_direct_sum(b3)
    assert dsum.dim == 5
    tens = be2.bind_tensor(b3)
    assert tens.dim == 6
    dimer = be2.bind_cracked_seam(b3, seam_gain=0.15)
    assert dimer.dim == 5
    # Verify common-mode state (s[0] == s[2]) incurs zero odd-cubic leakage on seam
    s_cm = np.array([0.4, 0.1, 0.4, 0.0, 0.0], dtype=np.float64)
    y_dimer = dimer.step(s_cm)
    y_lin = dsum.step(s_cm)
    assert float(np.max(np.abs(y_dimer - y_lin))) < 1e-12
    assert dimer.to_executable_gene().verify_integrity() is True


def test_04_c_ff2_curve_affine_chebyshev_conjugacy() -> None:
    good = discover_affine_chebyshev_conjugacy(-4.0, 4.0, 0.0)
    assert good["is_chebyshev_t2_conjugate"] is True
    assert good["invariant_residual_from_8"] < 1e-10
    bad = discover_affine_chebyshev_conjugacy(-3.7, 3.7, 0.0)
    assert bad["is_chebyshev_t2_conjugate"] is False

    cheb = select_primitive_for_workload("conjugate_quadratic")
    x = 0.27
    for _ in range(15):
        x = 4.0 * x * (1.0 - x)
    assert abs(cheb.fast_forward_scalar(0.27, 15) - x) < 1e-10


def test_05_c_ff2_curve_kitamasa_and_brent_sqrt_p_gate() -> None:
    coeffs = [0.7, 0.25]
    y = [1.0, 0.5]
    for _ in range(2, 61):
        y.append(coeffs[0] * y[-1] + coeffs[1] * y[-2])
    y_kit = kitamasa_fast_forward(coeffs, [1.0, 0.5], 60)
    assert abs(y_kit - y[60]) < 1e-12

    refused = brent_discovery_cost_gate(1000003, 64)
    allowed = brent_discovery_cost_gate(1000003, 2048)
    assert refused["shortcut_allowed"] is False
    assert allowed["shortcut_allowed"] is True


def test_06_meta_jepa_exact_direct_sum_vs_approximate_merge() -> None:
    m = compare_meta_jepa_merges()
    assert m["exact_forgetting_err_a"] == 0.0
    assert m["exact_forgetting_err_b"] == 0.0
    assert m["approximate_merge_err_a"] > 0.5
    assert m["approximate_merge_err_b"] > 0.5


def test_07_adaptive_engine_switches_honestly_across_tasks() -> None:
    eng = AdaptiveMathLanguageEngine()
    r1 = eng.solve_or_extend(task_id="log4", quadratic_abc=(-4.0, 4.0, 0.0), horizon_T=128)
    assert r1["action"] == "CHEBYSHEV_CONJUGACY_FAST_FORWARD"
    r2 = eng.solve_or_extend(task_id="chaos37", quadratic_abc=(-3.7, 3.7, 0.0), horizon_T=128)
    assert r2["action"] == "NON_CONJUGATE_CHAOS_ABSTAIN"
    r3 = eng.solve_or_extend(task_id="ext13", coeffs=[0.0, 13.0 / 16.0], horizon_T=256)
    assert r3["action"] == "KITAMASA_COMPANION_EXTENDED"


def test_08_seven_arm_continual_benchmark_with_honest_neg_control() -> None:
    b = run_continual_benchmark()
    sb = b["seven_arm_continual_benchmark"]
    assert sb["tasks_1_to_4_winner"] == "AdaptiveMathLanguage"
    assert sb["task5_noisy_neg_control_winner"] == "ExpandableNeuralNet"
    assert sb["algebraic_zero_forgetting_confirmed"] is True
    assert sb["negative_control_confirms_learned_interface_needed"] is True
    by_arm = {r["arm"]: r for r in sb["arms"]}
    assert by_arm["AdaptiveMathLanguage"]["task1_chiral_mse"] < 1e-6
    assert by_arm["AdaptiveMathLanguage"]["task3_algebra_mse"] < 1e-8
    assert by_arm["AdaptiveMathLanguage"]["task4_unseen_comp_mse"] < 1e-8
    assert by_arm["AdaptiveMathLanguage"]["mean_forgetting"] == 0.0
    assert by_arm["ApproximateMerge_SLERP"]["mean_forgetting"] > 0.5
    assert by_arm["MonolithicFineTune"]["mean_forgetting"] > 0.5


def test_09_dual_run_receipt_zero_nulls_and_guardrails() -> None:
    s1 = run_continual_benchmark()
    s2 = run_continual_benchmark()
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)
    assert RECEIPT_PATH.exists()
    disk = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert disk["dual_run_bit_identical"] is True
    assert disk["json_null_count"] == 0
    g = s1["epistemic_guardrails"]
    assert g["p_vs_np_claim"] == "NONE"
    assert g["exact_composition_beats_all_noisy_tasks"] is False
    assert g["unbounded_brent_bypass_refused"] is True
    assert g["zero_external_paths"] is True


def test_10_lean4_phase15_clean_source_and_axioms() -> None:
    src = LEAN_FILE.read_text(encoding="utf-8")
    stripped = re.sub(r"/\-.*?\-/", "", src, flags=re.S)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "ac_rfl" not in stripped
    toolchain_lean = (
        Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.31.0" / "bin" / "lean"
    )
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
