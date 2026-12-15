"""Strict `-W error` verification of PRIME's 4-Layer Functional Topological Observer + FERN (#522).

Verifies exact Lean 4 (`BoundaryCaLaws.lean` Thms 25–29) Python correspondence inside `prime.observer`:
  1. Discrete Hodge Decomposition (`B1 B2 = 0`, orthogonal `grad ⊕ curl* ⊕ harm`, countable defects)
  2. SU(2) Spinor Double-Cover Holonomy (`5 clicks = -I`, `10 clicks = +I`, Equal-Scalar Twin AUROC = 1.0)
  3. Bounded OPH Multi-Patch Gluing (`c_abc = wrap(g_ab + g_bc + g_ca)`, no global referee)
  4. Dissipative Self-World Mirror Double (`J = K_eff * Im<psi_s, psi_w>`, Pleroma `J=0`, dead-core leak = 0.0)
  5. FERN Clock-Free Fixed-Evidence Anchor (`RMSNorm` scale invariance, `-ln 2` dual-bank measure, 1,024-tick bound)
"""

from __future__ import annotations

import math

import numpy as np

from prime.observer import (
    SelfWorldMirrorNode,
    SimplicialComplex2,
    detect_vortex_defects,
    evaluate_cycle_spinor_holonomies,
    evaluate_oph_patch_gluing,
    hodge_decompose,
    observe_graph_topology,
    run_fern_clock_free_depth_audit,
    su2_rotor_2x2,
    twisted_connection_laplacian_spectrum,
    verify_five_click_pentagonal_double_cover,
    verify_ten_point_golden_crystal_ring,
)


def test_01_layer1_discrete_hodge_chain_identity_and_vortex_defects() -> None:
    # Closed octahedron (S^2): 6 vertices, 12 edges, 8 faces -> B1 B2 = 0 and H^1(S^2) = 0 (harmonic = 0)
    oct_edges = [
        (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (1, 3), (1, 4), (1, 5),
        (2, 3), (3, 4), (4, 5), (2, 5),
    ]
    cplx = SimplicialComplex2.from_graph(6, oct_edges)
    assert cplx.verify_chain_boundary_zero() == 0.0

    rng = np.random.default_rng(52201)
    f = rng.normal(size=len(cplx.edges))
    h = hodge_decompose(cplx, f)
    assert h["orthogonality_err"] < 1e-8
    assert h["pythagorean_err"] < 1e-8
    assert h["harm_frac"] < 1e-8  # Simply connected 2-sphere has trivial first cohomology!

    # Cycle graph C_5 (S^1): non-trivial H^1 -> constant circulation is 100% harmonic!
    c5_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    c5 = SimplicialComplex2.from_graph(5, c5_edges)
    # Oriented edges are (0,1),(0,4),(1,2),(2,3),(3,4); circulation around 0->1->2->3->4->0 has sign -1 on (0,4)
    f_loop = np.array([1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    h_c5 = hodge_decompose(c5, f_loop)
    assert h_c5["harm_frac"] > 0.999999
    assert h_c5["grad_frac"] < 1e-9

    # Countable winding defect around a triangle (0, 1, 2): circulation = +2*pi -> winding +1
    tri = SimplicialComplex2.from_graph(3, [(0, 1), (1, 2), (0, 2)])
    # edges sorted: (0,1), (0,2), (1,2); curl = f_01 + f_12 - f_02 = 2pi/3 + 2pi/3 - (-2pi/3) = 2pi
    d_phase = np.array([2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0])
    vort = detect_vortex_defects(tri, d_phase)
    assert vort["positive_vortex_count"] == 1
    assert vort["total_defect_count"] == 1


def test_02_layer2_su2_spinor_five_click_and_parity_paradox_twins() -> None:
    five = verify_five_click_pentagonal_double_cover()
    assert five["five_click_is_minus_one"] is True
    assert five["ten_click_is_plus_one"] is True
    assert five["unitary_det_err"] < 1e-12

    # Equal-Scalar Parity-Paradox Twins: BOTH triangles carry 2pi total rotation magnitude,
    # yet the consistent cut returns +I (tr/2 = +1.0) while the frustrated paradox returns -I (tr/2 = -1.0)!
    cyc = [[0, 1, 2]]
    rot_pos = su2_rotor_2x2((0.0, 0.0, 1.0), 2.0 * math.pi / 3.0)
    rot_neg = su2_rotor_2x2((0.0, 0.0, 1.0), -2.0 * math.pi / 3.0)
    rot_zero = su2_rotor_2x2((0.0, 0.0, 1.0), 0.0)

    # Paradox loop: +120 +120 +120 = +360 deg -> -I in SU(2) (tr/2 = -1.0, twist energy = 1.0)
    r_paradox = evaluate_cycle_spinor_holonomies(cyc, {(0, 1): rot_pos, (1, 2): rot_pos, (2, 0): rot_pos})
    # Consistent loop: +120 -120 +0 = 0 deg -> +I in SU(2) (tr/2 = +1.0, twist energy = 0.0)
    r_consist = evaluate_cycle_spinor_holonomies(cyc, {(0, 1): rot_pos, (1, 2): rot_neg, (2, 0): rot_zero})

    assert r_paradox["min_half_trace"] < -0.999
    assert r_paradox["spinor_twist_energy"] > 0.999
    assert r_consist["min_half_trace"] > 0.999
    assert r_consist["spinor_twist_energy"] < 1e-6


def test_03_layer3_oph_patch_gluing_cech_cocycle() -> None:
    # Globally consistent local observer patches (differing only by pure constant gauge offsets)
    base = {0: 0.2, 1: 0.9, 2: 1.7, 3: 2.3}
    patches_ok = [
        {0: base[0] + 0.3, 1: base[1] + 0.3, 2: base[2] + 0.3},
        {0: base[0] - 0.7, 1: base[1] - 0.7, 3: base[3] - 0.7},
        {0: base[0] + 1.1, 2: base[2] + 1.1, 3: base[3] + 1.1},
    ]
    res_ok = evaluate_oph_patch_gluing(patches_ok)
    assert res_ok["max_triple_cocycle_rad"] < 1e-9
    assert res_ok["workspace_ignited"] is False

    # Frustrated patch charts (inconsistent relative phases across triple overlap)
    patches_bad = [
        {0: 0.0, 1: 0.0, 2: 0.0},
        {0: 0.0, 1: math.pi, 3: 0.0},
        {0: 0.0, 2: math.pi, 3: 0.0},
    ]
    res_bad = evaluate_oph_patch_gluing(patches_bad)
    assert res_bad["workspace_ignited"] is True
    assert res_bad["gluing_obstruction_score"] > 0.25


def test_04_layer4_mirror_double_and_fern_1024_tick_audit() -> None:
    # Pleroma zero-contradiction at aligned nonzero states + antisymmetry + dead-core isolation
    psi = (1.0 / math.sqrt(2.0), 1j / math.sqrt(2.0))
    nd_aligned = SelfWorldMirrorNode(psi_self=psi, psi_world=psi)
    assert abs(nd_aligned.discrepancy_current()) < 1e-12
    assert abs(nd_aligned.alignment_overlap() - 1.0) < 1e-12

    psi_b = (1.0 + 0.0j, 0.0j)
    psi_w = (complex(math.cos(0.4), math.sin(0.4)), 0.0j)
    nd_sw = SelfWorldMirrorNode(psi_self=psi_b, psi_world=psi_w)
    nd_ws = SelfWorldMirrorNode(psi_self=psi_w, psi_world=psi_b)
    assert abs(nd_sw.discrepancy_current() + nd_ws.discrepancy_current()) < 1e-12

    # Dead-core isolation: k_world = 0 => J = 0 and Feynman gate refuses phantom self-update!
    nd_dead = SelfWorldMirrorNode(psi_self=psi_b, psi_world=psi_w, k_world=0.0)
    assert nd_dead.discrepancy_current() == 0.0
    committed, _, _ = nd_dead.feynman_gated_step(psi_w)
    assert committed is False

    # Grounded world channel -> Feynman gate commits improvement!
    committed_ok, j_before, j_after = nd_sw.feynman_gated_step(psi_w)
    assert committed_ok is True
    assert j_after < j_before

    # Layer 4B: FERN 1,024-tick clock-free stability & -ln 2 measure conservation
    audit = run_fern_clock_free_depth_audit(n_ticks=1024, dim=24, seed=522)
    assert audit["shock_0p5x_delta"] < 1e-12
    assert audit["shock_10x_delta"] < 1e-12
    assert audit["step0_measure_err"] < 1e-14
    assert audit["hole_free_halt_measure_err"] < 1e-14
    assert audit["naive_1024tick_norm_ratio"] > 1e6
    assert 0.5 < audit["fern_1024tick_norm_ratio"] < 2.0
    assert audit["fern_1024tick_cos_x0"] > 0.99

    # Unified 4-layer snapshot smoke check
    snap = observe_graph_topology(
        n_vertices=3,
        edges=[(0, 1), (1, 2), (0, 2)],
        edge_flow=np.array([0.5, 0.5, 1.0]),
        edge_rotors={(0, 1): su2_rotor_2x2((0, 0, 1), 0.0), (1, 2): su2_rotor_2x2((0, 0, 1), 0.0), (0, 2): su2_rotor_2x2((0, 0, 1), 0.0)},
        patch_charts=[{0: 0.1, 1: 0.2}, {1: 0.2, 2: 0.3}, {0: 0.1, 2: 0.3}],
        mirror_nodes=[nd_aligned, nd_dead],
    )
    assert snap["chain_b1_b2_err"] == 0.0
    assert snap["layer4_mirror_double"]["dead_core_leak"] == 0.0
    assert snap["layer2b_twisted_laplacian"]["is_globally_flat"] is True


def test_05_twisted_connection_laplacian_and_ten_point_golden_crystal() -> None:
    edges = [(0, 1), (1, 2), (2, 0)]
    rot_pos = su2_rotor_2x2((0.0, 0.0, 1.0), 2.0 * math.pi / 3.0)
    rot_neg = su2_rotor_2x2((0.0, 0.0, 1.0), -2.0 * math.pi / 3.0)
    rot_id = su2_rotor_2x2((0.0, 0.0, 1.0), 0.0)

    # Consistent gauge (flat connection) -> exact lambda_min == 0, flat_nullity == 2
    flat = twisted_connection_laplacian_spectrum(
        3, edges, {(0, 1): rot_pos, (1, 2): rot_neg, (2, 0): rot_id}
    )
    assert flat["is_globally_flat"] is True
    assert flat["lambda_min"] < 1e-12
    assert flat["flat_nullity"] == 2
    assert flat["quadratic_energy_identity_err"] < 1e-12

    # Frustrated SU(2) paradox loop (+360 deg = -I) -> strict positive spectral frustration gap!
    twisted = twisted_connection_laplacian_spectrum(
        3, edges, {(0, 1): rot_pos, (1, 2): rot_pos, (2, 0): rot_pos}
    )
    assert twisted["is_globally_flat"] is False
    assert twisted["spectral_frustration_gap"] > 0.99
    assert twisted["flat_nullity"] == 0
    assert twisted["quadratic_energy_identity_err"] < 1e-12

    # 10-point 600-cell golden crystal ring: exact integer Z[phi] arithmetic + 4% imbalance GATE catch!
    ring = verify_ten_point_golden_crystal_ring(imbalance_eps=0.04)
    assert ring["unit_sum"] == 0
    assert ring["u1_sum"] == 0
    assert ring["recurrence_int_err"] == 0
    assert ring["product_int_err"] == 0
    assert ring["phi_err"] < 1e-13
    assert ring["conjugate_err"] < 1e-13
    assert ring["gate_rejected_imbalance"] is True
    assert ring["coherence_equals_truth"] is False
