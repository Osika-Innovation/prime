#!/usr/bin/env python3
"""Standalone 12-test suite for `prime.native` (Hub #574)."""

from __future__ import annotations

import math
import numpy as np

from prime import (
    AdaptiveNervousCell,
    NervousCellConfig,
    OnlinePrequentialRLS,
    SubstrateProfile,
    SubstrateRouter,
    TheoremXFastForwarder,
    export_urc_executable_gene,
)


def test_01_four_presets_share_one_primitive() -> None:
    cfgs = [
        NervousCellConfig.cic2(),
        NervousCellConfig.toroidal_settling(),
        NervousCellConfig.esn(),
        NervousCellConfig.adaptive_nervous(),
    ]
    tt = np.arange(64, dtype=np.float64)
    di = 0.5 * np.cos(0.45 * tt)
    dq = 0.5 * np.sin(0.45 * tt)
    for cfg in cfgs:
        cell = AdaptiveNervousCell(cfg)
        out = cell.rollout(di, dq)
        assert out["total_ticks"] == 64
        assert np.all(np.isfinite(out["final_state"]))


def test_02_sparse_boundary_zero_common_mode_leak() -> None:
    tt = np.arange(64, dtype=np.float64)
    cm = 0.65 * np.sin(0.35 * tt)
    c_lin = AdaptiveNervousCell(
        NervousCellConfig.adaptive_nervous().__class__(
            **{**NervousCellConfig.adaptive_nervous().__dict__, "boundary_nl_mode": "linear"}
        )
    )
    c_bnd = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous())
    r_lin = c_lin.rollout(cm, cm)
    r_bnd = c_bnd.rollout(cm, cm)
    assert np.max(np.abs(r_lin["final_state"] - r_bnd["final_state"])) == 0.0


def test_03_theorem_x_fast_forward_common_mode_exact() -> None:
    cell = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous())
    T = 128
    di = np.full(T, 0.25, dtype=np.float64)
    dq = np.full(T, 0.25, dtype=np.float64)
    ok, reason = TheoremXFastForwarder.can_fast_forward(cell.cfg, di, dq)
    assert ok is True
    assert "common_mode" in reason
    # Compare exact sequential rollout vs TheoremX O(log T) squaring for linear common-mode drive (gate off)
    cfg_ff = NervousCellConfig(**{**cell.cfg.__dict__, "use_coherence_gate": False})
    cell_ff = AdaptiveNervousCell(cfg_ff)
    seq = cell_ff.rollout(di, dq)
    b = cell_ff.B[:, 0] * 0.25 + cell_ff.B[:, 1] * 0.25
    ff, sq = TheoremXFastForwarder.fast_forward_affine(cell_ff.A_crit, b, np.zeros(cell_ff.dim), T)
    assert sq >= 6
    assert float(np.max(np.abs(seq["final_state"] - ff))) < 1e-11


def test_04_esn_distributed_tanh_rejected_by_theorem_x() -> None:
    cfg = NervousCellConfig.esn()
    ok, reason = TheoremXFastForwarder.can_fast_forward(cfg, np.zeros(32), np.zeros(32))
    assert ok is False
    assert "ritt_veselov" in reason


def test_05_urc_chiral_co_rotating_dominates_anti_chiral() -> None:
    cell = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous())
    tt = np.arange(128, dtype=np.float64)
    di = 0.45 * np.cos(0.45 * tt)
    r_co = cell.rollout(di, 0.45 * np.sin(0.45 * tt))
    r_anti = cell.rollout(di, -0.45 * np.sin(0.45 * tt))
    # Mirror-balanced: +omega channel dominates -omega input (>10x) AND signs flip cleanly
    assert r_co["chiral_pos_energy"] > 10.0 * r_anti["chiral_pos_energy"]
    assert r_anti["chiral_neg_energy"] > 10.0 * r_co["chiral_neg_energy"]
    assert r_co["crit_ticks"] > 100 and r_anti["crit_ticks"] < 20


def test_06_urc_white_noise_rejection() -> None:
    rng = np.random.default_rng(57406)
    cell = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous())
    tt = np.arange(128, dtype=np.float64)
    r_sig = cell.rollout(0.45 * np.cos(0.45 * tt), 0.45 * np.sin(0.45 * tt))
    r_nz = cell.rollout(rng.normal(0.0, 0.22, size=128), rng.normal(0.0, 0.22, size=128))
    assert r_sig["chiral_pos_energy"] / max(r_nz["chiral_pos_energy"], 1e-9) > 80.0
    assert r_sig["mean_energy"] / max(r_nz["mean_energy"], 1e-9) > 50.0


def test_07_event_driven_tick_savings() -> None:
    tt = np.arange(128, dtype=np.float64)
    env = np.where((tt >= 84) & (tt < 116), 1.0, 0.0)
    cell = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous(event_thresh=0.05))
    out = cell.rollout(0.6 * env * np.cos(0.45 * tt), 0.6 * env * np.sin(0.45 * tt))
    savings = 1.0 - out["active_ticks"] / float(out["total_ticks"])
    assert savings > 0.50


def test_08_substrate_router_selects_all_four_tiers() -> None:
    router = SubstrateRouter(metal_crossover_k=512)
    profs = {
        "CPU_ARM64_NEON": SubstrateProfile("CPU_ARM64_NEON", wall_latency_us=130.0, power_mw=15000.0, supports_exact_irregular=True),
        "GPU_METAL_SRAM": SubstrateProfile("GPU_METAL_SRAM", wall_latency_us=380.0, power_mw=22000.0, supports_population_fuse=True),
        "ANE_COREML": SubstrateProfile("ANE_COREML", wall_latency_us=160.0, power_mw=8000.0, supports_batched_static=True),
        "AUDIO_OPEN_LOOP": SubstrateProfile("AUDIO_OPEN_LOOP", wall_latency_us=35000.0, power_mw=1800.0, supports_physical_audio=True),
    }
    assert router.select_substrate(population_k=16, requires_physical_sensing=True, profiles=profs)["selected"] == "AUDIO_OPEN_LOOP"
    assert router.select_substrate(population_k=64, is_static_batched_readout=True, profiles=profs)["selected"] == "ANE_COREML"
    assert router.select_substrate(population_k=64, profiles=profs)["selected"] == "CPU_ARM64_NEON"
    profs_4k = {
        "CPU_ARM64_NEON": SubstrateProfile("CPU_ARM64_NEON", wall_latency_us=4457.88, power_mw=15000.0, supports_exact_irregular=True),
        "GPU_METAL_SRAM": SubstrateProfile("GPU_METAL_SRAM", wall_latency_us=380.67, power_mw=22000.0, supports_population_fuse=True),
        "ANE_COREML": SubstrateProfile("ANE_COREML", wall_latency_us=166.21, power_mw=8000.0, supports_batched_static=True),
        "AUDIO_OPEN_LOOP": SubstrateProfile("AUDIO_OPEN_LOOP", wall_latency_us=35000.0, power_mw=1800.0, supports_physical_audio=True),
    }
    assert router.select_substrate(population_k=4096, can_fast_forward=True, profiles=profs_4k)["selected"] == "CPU_ARM64_NEON"
    assert router.select_substrate(population_k=4096, profiles=profs_4k)["selected"] == "GPU_METAL_SRAM"


def test_09_substrate_router_energy_override() -> None:
    router = SubstrateRouter(metal_crossover_k=512)
    profs = {
        "CPU_ARM64_NEON": SubstrateProfile("CPU_ARM64_NEON", wall_latency_us=500.0, power_mw=10000.0),  # 5000 uJ
        "GPU_METAL_SRAM": SubstrateProfile("GPU_METAL_SRAM", wall_latency_us=400.0, power_mw=40000.0),  # 16000 uJ
    }
    # Even at K >= 512, if measured CPU energy beats GPU energy, router favors CPU energy
    sel = router.select_substrate(population_k=512, profiles=profs)
    assert sel["selected"] == "CPU_ARM64_NEON"


def test_10_prequential_rls_learns_periodic_signal_and_zero_leak_on_trng() -> None:
    rls_cos = OnlinePrequentialRLS(4)
    errs_cos = []
    for t in range(120):
        x_t = np.array([math.cos(0.35 * t), math.sin(0.35 * t), 1.0, 0.0])
        y_next = math.cos(0.35 * (t + 1))
        pred = rls_cos.predict(x_t)
        errs_cos.append((y_next - pred) ** 2)
        rls_cos.update(x_t, y_next)
    assert np.mean(errs_cos[40:]) < 1e-4

    rng = np.random.default_rng(57410)
    rls_nz = OnlinePrequentialRLS(4)
    errs_nz = []
    targets = rng.normal(0.0, 1.0, size=160)
    for t in range(159):
        feat = np.array([targets[t], math.sin(0.2 * t), 1.0, 0.0])
        pred = rls_nz.predict(feat)
        errs_nz.append((targets[t + 1] - pred) ** 2)
        rls_nz.update(feat, targets[t + 1])
    skill_nz = 1.0 - np.mean(errs_nz[30:]) / np.var(targets[31:])
    assert skill_nz <= 0.05


def test_11_toroidal_bnc_symmetry_and_bounded_spectrum() -> None:
    cell = AdaptiveNervousCell(NervousCellConfig.toroidal_settling(state_dim=8))
    assert np.allclose(cell.W_mix, cell.W_mix.T, atol=1e-12)
    rho = float(np.max(np.abs(np.linalg.eigvals(cell.A_stable))))
    assert rho < 0.99


def test_12_executable_gene_export_integrity_and_eval() -> None:
    cell = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous(state_dim=8))
    gene = export_urc_executable_gene(cell)
    assert gene.verify_integrity() is True
    assert gene.reduced_rank == 8
    x0 = np.array([0.4, -0.2, 0.1, 0.3, -0.1, 0.2, 0.0, -0.3])
    v, flops = gene.eval_query(x0, query_kind="power", horizon=8)
    assert math.isfinite(v) and flops > 0
