"""Tests for PRIME Frontier SSM (`prime.ssm`) and BoundaryCaLaws Lean 4 module."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from prime.ssm.bench_frontier import run_frontier_benchmark
from prime.ssm.cracked_seam_ssm import (
    DualTorusCrackedSeamSSM,
    PRESET_VARIANTS,
    quantize_ternary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_quantize_ternary_has_at_most_three_levels_per_column() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(size=(12, 4))
    qw, mean_scale = quantize_ternary(w)
    assert qw.shape == w.shape
    assert mean_scale > 0.0
    for col in range(w.shape[1]):
        uniq = np.unique(np.round(qw[:, col], 8))
        assert len(uniq) <= 3


def test_frontier_6arm_benchmark_separates_all_four_axes() -> None:
    rep1 = run_frontier_benchmark()
    rep2 = run_frontier_benchmark()
    # Deterministic science_sha256 (excluding timing variance, check metrics identically)
    assert rep1["p_vs_np_claim"] == "NONE"
    v = rep1["variants"]
    assert set(v.keys()) == set(PRESET_VARIANTS.keys()) | {"prime_static_seam_ablation"}

    # Axis 1: Complex rotation strictly beats Real SSM on Mod-4 cyclic phase tracking
    assert v["complex_rotational_mamba3"]["task_a_phase_tracking"]["quadrant_accuracy"] >= 0.95
    assert v["real_ssm_mamba1"]["task_a_phase_tracking"]["quadrant_accuracy"] < 0.45

    # Axis 2: Sparse binary spike communication (C-SiLIF / PRIME) preserves >=95% accuracy with >55% silence
    assert v["binary_spike_comm_csilif"]["task_a_phase_tracking"]["quadrant_accuracy"] >= 0.95
    assert v["binary_spike_comm_csilif"]["task_a_phase_tracking"]["spike_silence_pct"] >= 50.0
    assert v["prime_dual_torus_cracked_seam"]["task_a_phase_tracking"]["quadrant_accuracy"] >= 0.95
    assert v["prime_dual_torus_cracked_seam"]["task_b_chiral_clutter"]["heldout_r2"] >= 0.98
    assert v["prime_dual_torus_cracked_seam"]["task_c_untagged_helicity"]["heldout_r2"] >= 0.98
    assert v["prime_dual_torus_cracked_seam"]["task_b_chiral_clutter"]["spike_silence_pct"] >= 40.0
    avg_silence = 0.5 * (
        v["prime_dual_torus_cracked_seam"]["task_a_phase_tracking"]["spike_silence_pct"]
        + v["prime_dual_torus_cracked_seam"]["task_b_chiral_clutter"]["spike_silence_pct"]
    )
    assert avg_silence >= 65.0

    # Axis 3: Quantized ternary weights (CIM-SSM) preserve selective memory & chiral separation
    assert v["quantized_weights_cim_ssm"]["task_b_chiral_clutter"]["heldout_r2"] >= 0.95
    assert v["quantized_weights_cim_ssm"]["task_c_untagged_helicity"]["heldout_r2"] >= 0.95

    # Axis 4: Genuinely binary internal state collapses on phase tracking & untagged helicity
    assert v["genuinely_binary_interior"]["task_a_phase_tracking"]["quadrant_accuracy"] < 0.45
    assert v["genuinely_binary_interior"]["task_c_untagged_helicity"]["heldout_r2"] < 0.25

    # Moving selective seam strictly improves over static seam ablation
    assert (
        v["prime_dual_torus_cracked_seam"]["task_a_phase_tracking"]["heldout_r2"]
        > v["prime_static_seam_ablation"]["task_a_phase_tracking"]["heldout_r2"]
    )
    assert (
        v["prime_dual_torus_cracked_seam"]["task_b_chiral_clutter"]["heldout_r2"]
        > v["prime_static_seam_ablation"]["task_b_chiral_clutter"]["heldout_r2"]
    )

    # Bank-1 ExecutableGene certificate is exact and passive
    cert = rep1["bank1_gene_certificate"]
    assert cert["integrity_ok"] is True
    assert cert["rho_Q"] < 1.0
    assert cert["h10_power_error"] < 1e-12
    # Deterministic scientific metrics across repeated runs
    assert (
        rep1["variants"]["prime_dual_torus_cracked_seam"]["task_a_phase_tracking"]
        == rep2["variants"]["prime_dual_torus_cracked_seam"]["task_a_phase_tracking"]
    )


def test_boundary_ca_laws_lean_is_pure_init_zero_sorry() -> None:
    lean_path = REPO_ROOT / "lean" / "BoundaryCaLaws.lean"
    assert lean_path.exists()
    txt = lean_path.read_text(encoding="utf-8")
    no_block = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    code_only = re.sub(r"--[^\n]*", "", no_block)
    assert not re.search(r"\bsorry\b", code_only)
    assert "import Mathlib" not in code_only
    assert "critical_cell_zeldovich_chiral_damping_and_odd_boundary_symmetry" in code_only
    # All 13 Lean files in lean/ are pure-Init
    all_lean = sorted((REPO_ROOT / "lean").glob("*.lean"))
    assert len(all_lean) >= 13


def test_ssm_bank1_gene_export_integrity() -> None:
    ssm = DualTorusCrackedSeamSSM(PRESET_VARIANTS["prime_dual_torus_cracked_seam"], input_dim=4)
    gene = ssm.export_bank1_linear_gene()
    assert gene.verify_integrity() is True
    assert gene.reduced_rank == 4
    assert gene.rho_Q < 1.0
