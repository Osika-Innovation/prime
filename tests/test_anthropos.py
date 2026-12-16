"""Unit, integration, determinism, and anti-cheat tests for `prime.anthropos`."""

from __future__ import annotations

import inspect
import math

import numpy as np

from prime.anthropos.bench_laboratory import (
    run_exp1_change_proportional_scaling,
)
from prime.anthropos.core import (
    AnthroposConfig,
    AnthroposOrganism,
    EquilibriumSemanticCortex,
    ExternalTruthGate,
    ToroidalHeart,
)
from prime.anthropos.geometry_lab import (
    analyze_golden_winding_and_cat,
    analyze_tiling_euler_defects,
    evaluate_port_geometry,
    generate_port_geometry,
    icosahedral_12_ports,
    run_geometry_laboratory,
)
from prime.anthropos.voice_plato_lab import (
    ContinuousVoiceOrganism,
    plato_key_exact_similarity_audit,
)


def test_icosahedron_12_is_minimal_5_design_tight_frame() -> None:
    ico = evaluate_port_geometry(icosahedral_12_ports(), "icosahedron_12")
    assert ico["n_ports"] == 12
    assert abs(ico["frame_cond"] - 1.0) < 1e-6
    assert ico["t_design_order"] >= 5
    assert ico["obs_rank_of_8"] == 8

    octa = evaluate_port_geometry(generate_port_geometry("octahedron_6", 6), "octahedron_6")
    assert octa["t_design_order"] == 3
    assert octa["obs_rank_of_8"] < 8  # blind to quadrupole off-axis modes


def test_euler_defects_and_arnold_cat_involution() -> None:
    tilings = analyze_tiling_euler_defects()
    assert tilings["euler_invariant_holds"] is True
    assert all(c["total_curvature_defect"] == 12 for c in tilings["sphere_goldberg"])
    assert all(c["total_curvature_defect"] == 0 for c in tilings["torus_5_7_lattice"])

    wc = analyze_golden_winding_and_cat()
    cat = wc["arnold_cat"]
    assert cat["involution_conjugacy_err"] < 1e-12
    assert cat["j_squared_identity_err"] < 1e-12
    assert abs(wc["holonomy_demo"]["consistent_loop_holonomy"]) < 1e-12
    assert abs(wc["holonomy_demo"]["twisted_loop_holonomy"] - 1.0) < 1e-9


def test_coupled_small_gain_and_contraction_certificate() -> None:
    cfg = AnthroposConfig(n_patches=16, patch_dim=4, seed=101)
    org = AnthroposOrganism(cfg)
    cert = org.certify_coupled_stability()
    assert cert["cortex_certified"] is True
    assert cert["q_mind"] < 1.0
    assert cert["coupled_small_gain_holds"] is True

    # Skew-symmetric J check: x^T J x == 0
    rng = np.random.default_rng(7)
    x = rng.normal(size=org.heart.n_modes)
    quad_form = float(np.dot(x, np.einsum("ij,j->i", org.heart.J, x)))
    assert abs(quad_form) < 1e-12


def test_false_equilibrium_rejected_by_external_gate() -> None:
    org = AnthroposOrganism(AnthroposConfig(n_patches=12, patch_dim=4, seed=202))
    truth = np.array([0.65, -0.45, 0.30], dtype=np.float64)
    # Self-consistent sign-inverted input yields low internal strain yet wrong truth!
    corrupted_ports = np.einsum("ij,j->i", org.observer.proj, -truth)
    res = org.step(corrupted_ports, external_truth=truth, learn=False)
    assert res.false_equilibrium_detected is True
    assert res.gate_verified is False


def test_change_proportional_work_stays_bounded_as_k_grows() -> None:
    exp1 = run_exp1_change_proportional_scaling((101,))
    d_rows = exp1["per_arm_by_K"]["D_anthropos_heart_mind"]
    b_rows = exp1["per_arm_by_K"]["B_cadence_equilibrium"]
    u_d_128 = d_rows[-1]["mean_updates_per_step"]
    u_b_128 = b_rows[-1]["mean_updates_per_step"]
    assert u_d_128 < 0.25 * u_b_128


def test_plato_key_similarity_hankel_and_streaming_barge_in() -> None:
    audit = plato_key_exact_similarity_audit()
    assert audit["exact_io_equivalence_holds"] is True
    assert audit["exact_similarity_io_max_err"] < 1e-11
    assert audit["nonlinear_boundary_audit"]["arbitrary_nonlinear_to_small_linear_torus_possible"] is False
    assert all(row["within_hankel_bound"] for row in audit["modal_reduction_sweep"])

    voice = ContinuousVoiceOrganism(sample_rate=16000, frame_ms=10, step_frames=4, seed=101)
    t_ax = np.arange(160, dtype=np.float64) / 16000.0
    voice.speaking = True
    spk = 0.30 * np.sin(2.0 * math.pi * 220.0 * t_ax)
    mic = 0.72 * spk + 0.25 * np.sin(2.0 * math.pi * 440.0 * t_ax)
    ev = voice.push_audio_chunk(mic, self_speaker_chunk=spk)
    assert ev is not None
    assert ev["barge_in_immediate"] is True
    assert voice.speaking is False


def test_dual_run_determinism_and_no_domain_cheats() -> None:
    r1 = run_geometry_laboratory(None)
    r2 = run_geometry_laboratory(None)
    assert r1["science_sha256"] == r2["science_sha256"]

    # Ensure zero hardcoded domain cheats in core organism
    src = inspect.getsource(AnthroposOrganism) + inspect.getsource(EquilibriumSemanticCortex)
    for forbidden in ("tseitin", "chvatal", "petersen", "vat_pct"):
        assert forbidden not in src.lower()
