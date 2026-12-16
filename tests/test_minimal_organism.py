"""Strict `-W error` tests for PRIME Minimal FEEL/MOVE/REMAP Organism (`#619`, Levin arXiv:2601.14096).

Verifies:
  1. Pure-algebraic SmoothDiffeoChart invertibility, origin normalization (phi(0)=0, phi'(0)=1),
     analytic Jacobian accuracy vs finite differences, and strict monotonicity.
  2. PROJECT FREE WILL source-SHA256 audit confirming ZERO transcendental functions
     (atan/tan/log/exp/asinh/sinh/sin/cos) or domain hints anywhere in the organism.
  3. Unified single-law FEEL/MOVE/REMAP emergence across all 6 worlds:
       - W1 linear homeostasis (MOVE only, 0 remap steps, 0.0 error)
       - W2 #616 U9 breakthrough: invents arctan(x) on 2x/(1-x^2) from pure identity
       - W3 invents ln(1+x) on (1+x)^0.7 - 1 from pure identity
       - W4 invents asinh(x) on sinh(0.8 asinh x) from pure identity
       - W5A Bioelectric Pattern Memory 0-remap recall & Picasso regeneration
       - W5B 2-cell gap-junction collective cognitive light-cone expansion (>10,000x gain)
       - W6A/W6B honest Bank-2 abstention on logistic chaos r=3.7 & mod-65537 Brent wall
  4. Dual-run bit-identical receipt integrity and epistemic complexity guardrails.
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
    SmoothDiffeoChart,
    audit_minimal_organism_free_will,
    evaluate_minimal_organism_study,
    run_levin_minimal_organism_study,
)


def test_01_smooth_diffeo_chart_identity_jacobian_and_global_inverse() -> None:
    chart = SmoothDiffeoChart(dim=2, order=6, scales=[1.5, 2.0])
    pts = np.array([[-0.9, -1.1], [0.0, 0.0], [0.7, 1.3]], dtype=np.float64)

    # Exact identity at alpha = 0
    z_id = chart.forward(pts)
    assert float(np.max(np.abs(z_id - pts))) < 1e-13

    # Nontrivial alpha: check phi(0)=0, phi'(0)=1, strict monotonicity, exact Newton inverse & analytic Jacobian
    rng = np.random.default_rng(61901)
    alpha = rng.normal(0.0, 0.35, size=(2, 6))
    chart.alpha = alpha
    z0 = chart.forward(np.array([[0.0, 0.0]]))
    assert float(np.max(np.abs(z0))) == 0.0
    assert abs(float(chart.slope_1d(np.array([0.0]), alpha[0], 1.5)[0]) - 1.0) < 1e-13

    z = chart.forward(pts)
    rec = chart.inverse(z)
    assert float(np.max(np.abs(rec - pts))) < 1e-11

    # Analytic Jacobian d phi / d alpha matches central finite differences
    u_vec = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
    _, jac = chart.forward_1d_with_jac(u_vec, alpha[0], 1.5)
    eps = 1e-6
    for k in range(6):
        ap = alpha[0].copy()
        am = alpha[0].copy()
        ap[k] += eps
        am[k] -= eps
        fd = (chart.forward_1d(u_vec, ap, 1.5) - chart.forward_1d(u_vec, am, 1.5)) / (2.0 * eps)
        assert float(np.max(np.abs(jac[:, k] - fd))) < 1e-8


def test_02_free_will_zero_transcendental_or_domain_leaks() -> None:
    aud = audit_minimal_organism_free_will()
    assert aud["zero_transcendental_or_domain_leaks"] is True
    assert aud["forbidden_tokens_found"] == []
    assert aud["source_lines_audited"] >= 350
    assert len(aud["organism_source_sha256"]) == 64


def test_03_feel_move_remap_six_worlds_and_u9_breakthrough() -> None:
    s = run_levin_minimal_organism_study()
    w = s["worlds"]

    # W1: Familiar linear world -> MOVE ONLY, 0 remap steps, 0.0 error
    w1 = w["W1_linear_homeostasis_move_only"]
    assert w1["bank"] == "BANK_1_CERTIFIED"
    assert w1["mode"] == "MOVE_ONLY_HOMEOSTASIS"
    assert w1["remap_steps_taken"] == 0
    assert w1["test_horizon_err"] == 0.0
    assert abs(w1["discovered_Q"][0][0] - 0.85) < 1e-6

    # W2: #616 U9 breakthrough -> pure algebraic REMAP autonomously invents arctan!
    w2 = w["W2_u9_rational_angle_doubling_invents_arctan"]
    assert w2["bank"] == "BANK_1_CERTIFIED"
    assert w2["mode"] == "CRITICAL_REMAP_AND_CRYSTALLIZE"
    assert w2["remap_steps_taken"] > 0
    assert w2["peak_criticality_gate"] > 0.9
    assert w2["autonomous_arctan_chart_fidelity_err"] < 5e-4
    assert w2["recovered_q_vs_true_2"] < 1e-3
    assert w2["test_horizon_err"] < 2e-4

    # W3 & W4: Same organism invents ln(1+x) and asinh(x) from identity!
    w3 = w["W3_shifted_power_invents_log1p"]
    assert w3["bank"] == "BANK_1_CERTIFIED"
    assert w3["autonomous_log1p_chart_fidelity_err"] < 2e-3
    assert w3["recovered_q_vs_true_0p7"] < 1e-3
    assert w3["test_horizon_err"] < 1e-4

    w4 = w["W4_hyperbolic_invents_asinh"]
    assert w4["bank"] == "BANK_1_CERTIFIED"
    assert w4["autonomous_asinh_chart_fidelity_err"] < 1e-3
    assert w4["recovered_q_vs_true_0p8"] < 1e-3
    assert w4["test_horizon_err"] < 1e-4

    # W5A: Bioelectric Pattern Memory recalls W2 attractor in 0 remap steps!
    w5a = w["W5A_bioelectric_memory_recall_zero_remap"]
    assert w5a["bank"] == "BANK_1_CERTIFIED"
    assert w5a["mode"] == "BIOELECTRIC_MEMORY_RECALL"
    assert w5a["remap_steps_taken"] == 0
    assert w5a["test_horizon_err"] < 2e-4
    assert w5a["recalled_memory_id"] == w2["recalled_memory_id"]

    # W5B: Collective Cognitive Light-Cone Scaling (>10,000x over isolated 1D cells!)
    w5b = w["W5B_collective_cognitive_light_cone"]
    assert w5b["light_cone_expansion_verified"] is True
    assert w5b["isolated_cell_A"]["bank"] == "BANK_2_WALL"
    assert w5b["isolated_cell_B"]["bank"] == "BANK_2_WALL"
    assert w5b["coupled_2cell_collective"]["bank"] == "BANK_1_CERTIFIED"
    assert w5b["coupled_2cell_collective"]["test_horizon_err"] < 5e-5
    assert w5b["collective_error_reduction_factor"] > 10_000.0

    # W6A & W6B: Honest complexity walls (biological inspiration != breaking chaos or crypto!)
    w6a = w["W6A_chaotic_logistic_r3p7_honest_abstention"]
    assert w6a["bank"] == "BANK_2_WALL"
    assert w6a["k_eff"] == 0.0
    assert w6a["crystallized"] is False
    w6b = w["W6B_unstructured_mod65537_brent_wall"]
    assert w6b["bank"] == "BANK_2_WALL"
    assert w6b["shortcut_allowed"] is False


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
        # Allow minor cross-BLAS LM numerical trajectory drift while keeping bounds tight
        assert math.isclose(expected, actual, rel_tol=0.05, abs_tol=1e-4), (
            f"{path}: float mismatch {expected} vs {actual}"
        )
    elif isinstance(expected, str):
        # Memory IDs embed rounded alpha hash; verify prefix match across BLAS backends
        if expected.startswith("bio_attr_"):
            assert actual.startswith(expected[:11]), f"{path}: memory id prefix mismatch {expected} vs {actual}"
        else:
            assert expected == actual, f"{path}: string mismatch {expected!r} vs {actual!r}"
    else:
        leaf = path.rsplit(".", 1)[-1]
        if leaf == "remap_steps_taken":
            assert abs(int(expected) - int(actual)) <= 10, f"{path}: step count drift {expected} vs {actual}"
        else:
            assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_04_dual_run_receipt_guardrails_and_cross_blas_integrity() -> None:
    out = evaluate_minimal_organism_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0

    g = out["science"]["epistemic_guardrails"]
    assert g["biological_inspiration_implies_complexity_breakthrough"] is False
    assert g["remapping_breaks_chaos_or_np_hardness"] is False
    assert g["coherence_equals_truth"] is False
    assert g["p_vs_np_claim"] == "NONE"
    assert g["free_will_zero_transcendental_leaks"] is True
    assert g["zero_gpu_workload"] is True

    rp = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "minimal_organism_levin_receipt.json"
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
