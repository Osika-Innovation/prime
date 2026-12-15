"""Comprehensive standalone verification suite for PRIME — The Moving Observer (`prime.observer`)."""

from __future__ import annotations

import numpy as np

from prime.observer.bench_moving_observer import run_moving_observer_benchmark
from prime.observer.metal_settling_kernel import (
    emit_fused_dual_torus_metal_kernel,
    emit_tied_bipartite_eqprop_metal_epilogue,
    verify_metal_kernel_reference_conformance,
)
from prime.observer.moving_observer import (
    BinaryBoundaryCodec,
    CouplingGeometry,
    FastSeamsMemory,
    LocalTopology57Adapter,
    MovingObserverConfig,
    MovingObserverOrganism,
    TiedFeedbackEqPropHead,
)


def test_event_preservation_certificate_never_skips_hidden_event() -> None:
    org = MovingObserverOrganism(MovingObserverConfig(name="cert_test", use_logos_fast_forward=True))
    stream = np.zeros((32, 6), dtype=np.float64)
    stream[19] = np.array([0.7, -0.3, 0.0, 1.1, 0.0, 0.0])  # hidden external event at t=19!

    cert = org.certify_event_preservation(stream, quiet_eps=0.08, require_zero_interior_spikes=False)
    assert cert.zero_events_skipped_guaranteed is True
    assert cert.earliest_event_index == 19
    assert cert.certified_skip_steps == 19

    # Verify exact match between sequential stepping and fast-forward over silent span
    org_seq = MovingObserverOrganism(MovingObserverConfig(name="seq_ref", use_logos_fast_forward=False))
    org_ff = MovingObserverOrganism(MovingObserverConfig(name="ff_ref", use_logos_fast_forward=True))
    seed_u = np.array([0.9, 0.2, 0.0, 1.3, 0.0, 0.0])
    org_seq.step(seed_u)
    org_ff.step(seed_u)
    for _ in range(25):
        org_seq.step(np.zeros(6))
    org_ff.fast_forward_quiet_span(25)
    assert np.allclose(org_seq.psi_co, org_ff.psi_co, atol=1e-11)
    assert np.allclose(org_seq.psi_ctr, org_ff.psi_ctr, atol=1e-11)


def test_fast_seams_binary_codec_local_topology_and_eqprop_primitives() -> None:
    # Binary boundary codec produces strictly {-1, 0, +1}
    codec = BinaryBoundaryCodec(6, 6)
    bits, sp = codec.encode_ternary(np.array([0.8, 0.05, -0.9, 0.0, 0.1, 0.0]))
    assert set(np.unique(bits)).issubset({-1.0, 0.0, 1.0})
    assert 0.0 <= sp <= 1.0

    # FastSeams exact O(1) associative recall across orthonormal keys
    fs = FastSeamsMemory(key_dim=4, val_dim=2)
    rng = np.random.default_rng(7)
    K, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    V = rng.uniform(-1.0, 1.0, size=(4, 2))
    for i in range(4):
        fs.write(K[i], V[i], aperture=1.0)
    for i in range(4):
        rec = fs.read(K[i])
        cos_sim = float(np.dot(rec, V[i]) / (np.linalg.norm(rec) * np.linalg.norm(V[i])))
        assert cos_sim > 0.99

    # 5/7 local topology adaptation preserves Euler-consistent local growth (+2 nodes, +3 edges)
    topo = LocalTopology57Adapter(initial_nodes=12, max_nodes=24, strain_threshold=0.25)
    n0, e0 = topo.n_nodes, len(topo.edges)
    grew = False
    for _ in range(10):
        if topo.observe_strain(0.9, seam_slot=3):
            grew = True
            break
    assert grew is True
    assert topo.n_nodes == n0 + 2
    assert len(topo.edges) == e0 + 3

    # Tied-feedback 2-colour local EqProp descends MSE cleanly without backprop
    eq = TiedFeedbackEqPropHead(4, hidden_dim=8, out_dim=2, lr=0.08, seed=11)
    X = rng.normal(size=(16, 4))
    Y = np.tanh(X[:, :2])
    mse_start = float(np.mean([(eq.predict(X[i]) - Y[i]) ** 2 for i in range(16)]))
    for _ in range(12):
        for i in range(16):
            eq.learn_local(X[i], Y[i])
    mse_end = float(np.mean([(eq.predict(X[i]) - Y[i]) ** 2 for i in range(16)]))
    assert mse_end < 0.25 * mse_start


def test_metal_settling_kernel_emission_and_conformance() -> None:
    msl_dual = emit_fused_dual_torus_metal_kernel(n_modes=12, substeps=16)
    msl_eq = emit_tied_bipartite_eqprop_metal_epilogue(width=32)
    assert "kernel void prime_dual_torus_fused_settle" in msl_dual
    assert "threadgroup float co_r[12]" in msl_dual
    assert "kernel void prime_bipartite_eqprop_step" in msl_eq
    conf = verify_metal_kernel_reference_conformance()
    assert conf["max_fp32_vs_fp64_err"] < 1e-5
    assert conf["passive_ok"] == 1.0


def test_full_moving_observer_multi_arm_benchmark_verifies_core_hypotheses() -> None:
    rep = run_moving_observer_benchmark()
    assert rep["p_vs_np_claim"] == "NONE"
    assert rep["coherence_equals_truth"] is False
    arms = rep["suite1_eight_arm_shootout"]["arms"]

    # 1. Non-freezing Moving Observer decisively beats Frozen-Clock SSM on variable gaps & 2x OOD
    assert arms["arm7_moving_observer_logos_dna"]["b1_variable_gap_phase_r2"] >= 0.94
    assert arms["arm7_moving_observer_logos_dna"]["b5_ood_2x_horizon_r2"] >= 0.94
    assert arms["arm2_frozen_clock_ssm"]["b5_ood_2x_horizon_r2"] < 0.45

    # 2. Static lossy reciprocal bleed is falsified while selective seam reciprocal preserves coherence
    assert arms["arm6a_static_lossy_reciprocal"]["b1_variable_gap_phase_r2"] < 0.25
    assert arms["arm6_moving_observer_reciprocal"]["b1_variable_gap_phase_r2"] >= 0.94

    # 3. FastSeams beats BOTH Mamba-3 & Falcon-H1 on out-of-window associative recall in smaller state
    assert arms["arm7_moving_observer_logos_dna"]["b2_oow_associative_recall_cos"] >= 0.98
    assert arms["arm4_falcon_h1_sparse_attn"]["b2_in_window_recall_cos"] >= 0.98
    assert arms["arm4_falcon_h1_sparse_attn"]["b2_oow_associative_recall_cos"] < 0.1
    assert arms["arm7_moving_observer_logos_dna"]["state_memory_bytes"] < arms["arm4_falcon_h1_sparse_attn"]["state_memory_bytes"]

    # 4. Bank-1 LOGOS DNA fast-forwarding achieves decisive OOD speedup over Mamba-3 (tolerant of CI CPU jitter)
    assert arms["arm7_moving_observer_logos_dna"]["b5_ood_us_per_step"] * 2.5 < arms["arm3_conventional_mamba3"]["b5_ood_us_per_step"]

    # 5. Moving-Seam + 5/7 growth eliminates overlapping continual-learning forgetting
    cl = rep["suite1_eight_arm_shootout"]["b3_continual_learning_eqprop_57"]
    assert cl["monolithic_eqprop"]["forgetting_delta"] > 1.0
    assert abs(cl["moving_seam_eqprop_57_growth"]["forgetting_delta"]) < 1e-4
    assert cl["moving_seam_eqprop_57_growth"]["task_b_mse"] < 0.08

    # 6. Hardware-aware coherent SIMD-32 compaction beats dense & scattered on amortized 16-step settle
    s2b = rep["suite2_hardware_aware_coherent_geometry"]["regime_b_amortized_16step_settle"]
    assert s2b["coherent_vs_dense_wall_speedup"] >= 2.5
    assert s2b["simd_lane_reduction_coherent_vs_scattered"] >= 6.0

    # 7. Embodied acoustic chiral odd-cubic observer reaches F1 = 1.0 & beats Energy VAD decisively
    ac = rep["suite3_embodied_acoustic_and_telemetry"]["acoustic_voice_vs_echo_path_shift_nonlinear"]
    assert ac["prime_chiral_odd_cubic_observer"]["f1"] >= 0.98
    assert ac["prime_chiral_odd_cubic_observer"]["false_barge_in_rate"] == 0.0
    assert ac["conventional_energy_vad"]["false_barge_in_rate"] >= 0.90

    # 8. Real live telemetry prequential learning shows genuine positive skill over persistence
    tl = rep["suite3_embodied_acoustic_and_telemetry"]["real_live_telemetry_prequential"]
    assert tl["prequential_skill_over_persistence"] >= 0.50

    # 9. Bank-1 ExecutableGene certificate is exact & passive
    g = rep["suite4_metal_and_logos_dna"]["bank1_gene"]
    assert g["integrity_ok"] is True
    assert g["rho_Q"] < 1.0
    assert g["h16_power_error"] < 1e-12
