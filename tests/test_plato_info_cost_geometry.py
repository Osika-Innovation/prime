#!/usr/bin/env python3
"""Canonical PRIME Project Plato Phase XVIII — Information-Cost Geometry Suite (5 strict tests)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

from prime.plato import (
    InformationCostWeights,
    atg_wire_cost_lower_bound,
    evaluate_information_cost_geometry,
    planar_convex_hull_half_perimeter,
    route_information_cost_policy,
    sgf_merge_concept_energy,
)

PRIME_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = PRIME_ROOT / "docs" / "receipts" / "plato_info_cost_geometry_receipt.json"
LEAN_FILE = PRIME_ROOT / "lean" / "ProjectPlatoPhase18InfoCostGeometry.lean"


def test_01_atg_planar_hull_half_perimeter_and_wire_cost() -> None:
    assert abs(planar_convex_hull_half_perimeter([(0.0, 0.0), (1.0, 0.0)]) - 1.0) < 1e-12
    tri = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)]
    assert abs(planar_convex_hull_half_perimeter(tri) - 1.5) < 1e-10
    sq = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert abs(planar_convex_hull_half_perimeter(sq) - 2.0) < 1e-12

    w = atg_wire_cost_lower_bound(tri, 2)
    assert abs(w["wire_cost_bits"] - 1.5) < 1e-10


def test_02_sgf_ward_concept_energy_merge_identity() -> None:
    eq = sgf_merge_concept_energy([1.0, -0.5, 0.25], 2.0, [1.0, -0.5, 0.25], 3.0)
    assert eq["lossless_merge"] is True
    assert eq["concept_energy_distortion"] == 0.0

    dist = sgf_merge_concept_energy([0.0, 0.0], 2.0, [1.0, 0.0], 3.0)
    assert dist["lossless_merge"] is False
    assert abs(dist["concept_energy_distortion"] - 1.2) < 1e-12


def test_03_unified_curve_paper_prime_and_chvatal_guard() -> None:
    s = evaluate_information_cost_geometry()["science"]
    assert s["curve_exact_overlap_descent"]["glued"] is True
    assert s["curve_exact_overlap_descent"]["dims_saved_vs_direct_sum"] == 4
    assert s["sgf_concept_energy_and_relocation"]["conservation_holds"] is True
    assert abs(s["atg_planar_wire_bounds"]["triangle_extra_wire_bits"] - 32.0) < 1e-10
    assert s["paper_adaptive_resolution"]["sparse_beats_uniform"] is True
    assert s["paper_adaptive_resolution"]["dense_fallback_to_uniform"] is True
    assert s["chvatal_canonical_guard"]["passed"] is True
    assert s["chvatal_canonical_guard"]["tr_A4"] == 472
    assert s["chvatal_canonical_guard"]["tr_A5"] == 440


def test_04_dual_run_receipt_zero_nulls_and_guardrails() -> None:
    r1 = evaluate_information_cost_geometry()
    r2 = evaluate_information_cost_geometry()
    assert r1["science_sha256"] == r2["science_sha256"]
    assert r1["json_null_count"] == 0
    assert RECEIPT_PATH.exists()
    disk = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    live_sha = hashlib.sha256(
        json.dumps(r1["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert disk["science_sha256"] == live_sha
    g = disk["science"]["epistemic_guardrails"]
    assert g["sgf_full_merge_cost_formula_disclosed_by_author"] is False
    assert g["concept_energy_is_ward_inertia_formalization"] is True
    assert g["resident_compression_creates_free_exact_recall"] is False
    assert g["p_vs_np_claim"] == "NONE"


def test_05_lean4_phase18_clean_source_and_axioms() -> None:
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


def test_06_joint_info_cost_policy_router() -> None:
    tri = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)]

    # 1. Layer-4 LOGOS DNA compilation on recurring exact operators + ATG 64-bit triangle wire check
    r_dna = route_information_cost_policy(
        planar_sites=tri,
        alphabet_size=2,
        n_bits=64,
        overlap_dims=4,
        recurrence_count=4,
        is_exact_operator=True,
        eval_ops=16.0,
    )
    assert r_dna["route"] == "LAYER4_LOGOS_DNA_COMPILE"
    assert abs(r_dna["atg_wire_bits"] - 96.0) < 1e-10
    assert r_dna["dims_saved"] == 4
    assert r_dna["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"

    # 2. CURVE flat overlap gluing (H^1 = 0, Delta E = 0)
    r_glue = route_information_cost_policy(
        k1=[1.0, -0.5, 0.25],
        m1=2.0,
        k2=[1.0, -0.5, 0.25],
        m2=3.0,
        overlap_dims=4,
        cocycle_defect=0.0,
    )
    assert r_glue["route"] == "CURVE_DESCENT_GLUING"
    assert r_glue["concept_energy_distortion"] == 0.0
    assert r_glue["dims_saved"] == 4

    # 3. Cracked seam + orbital on nontrivial H^1 cocycle
    r_crack = route_information_cost_policy(overlap_dims=4, cocycle_defect=0.5, cracked_seam_bits=0.0)
    assert r_crack["route"] == "CRACKED_SEAM_AND_LAYER3_ORBITAL"
    assert r_crack["seam_bits"] >= 1.0
    assert r_crack["dims_saved"] == 0

    # 4. Layer-3 episodic/orbital relocation (Ward energy = 1.2, H=1024, R=256 => O=768)
    r_orb = route_information_cost_policy(
        k1=[0.0, 0.0],
        m1=2.0,
        k2=[1.0, 0.0],
        m2=3.0,
        exact_history_bits=1024.0,
        weights=InformationCostWeights(resident_ram_bits=256.0),
    )
    assert r_orb["route"] == "LAYER3_EPISODIC_ORBITAL"
    assert abs(r_orb["concept_energy_distortion"] - 1.2) < 1e-12
    assert abs(r_orb["orbital_bits_relocated"] - 768.0) < 1e-12

    # 5. Safe Layer-2 S^15 semantic merge within tolerance
    r_sem = route_information_cost_policy(
        k1=[1.0, 0.0],
        m1=2.0,
        k2=[1.05, 0.0],
        m2=2.0,
        exact_history_bits=128.0,
    )
    assert r_sem["route"] == "LAYER2_S15_SEMANTIC_MERGE"
    assert r_sem["concept_energy_distortion"] <= 0.05
    for res in (r_dna, r_glue, r_crack, r_orb, r_sem):
        assert all(v is not None for v in res.values())
        assert all(v is not None for v in res["terms"].values())
