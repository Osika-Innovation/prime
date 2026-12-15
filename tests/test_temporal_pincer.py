"""Strict `-W error` tests for PRIME Learned Temporal Pincer (INTACT) & SADL Demand-Supply Geometry."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pytest

from prime.genes.executable_gene_kernel import JEPA_DIM, SphericalGeneJEPA
from prime.genes.quantum_resonator_compression import mm
from prime.serve.daemon import create_prime_server
from prime.theseus.bench_temporal_pincer import run_all_benchmarks
from prime.theseus.runtime import ShipOfTheseusRuntime
from prime.theseus.temporal_pincer import (
    AnalyticSADLSupplyRepair,
    KinGoalActionPincer,
    PincerActionPrescription,
    PincerConfig,
    SADLDemandSupplyMonitor,
    SADLRegime,
    TemporalPincerOperator,
    sadl_excitation,
    sadl_transmission,
)


def test_01_sadl_excitation_and_transmission_invariance_and_regimes() -> None:
    rng = np.random.default_rng(605001)
    N, d = 128, 12
    H_iso = rng.normal(0.0, 1.0, size=(N, d))
    Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))

    # Orthogonal and global scale invariance of F_exc (SADL Eq. 3)
    k_base, _ = sadl_excitation(H_iso)
    k_rot, _ = sadl_excitation(mm(H_iso, Q))
    k_scaled, _ = sadl_excitation(7.5 * H_iso)
    assert abs(k_base - k_rot) < 1e-8
    assert abs(k_base - k_scaled) < 1e-6
    assert k_base > 0.85

    # Scale invariance of F_tr (SADL Eqs. 4-5)
    Z_iso = mm(H_iso, Q)
    tr_base, _, _ = sadl_transmission(H_iso, Z_iso)
    tr_scaled, _, _ = sadl_transmission(11.0 * H_iso, 0.25 * Z_iso)
    assert abs(tr_base - tr_scaled) < 1e-6
    assert tr_base > 0.95

    # Regime 1: Shared-mean collapse hidden behind BN projector -> EXCITATION_DEFICIT
    mean_vec = np.full((1, d), 18.0, dtype=np.float64)
    H_col = mean_vec + 0.08 * H_iso
    H_bn = (H_col - np.mean(H_col, axis=0, keepdims=True)) / (np.std(H_col, axis=0, keepdims=True) + 1e-6)
    Z_bn = mm(H_bn, Q)

    mon = SADLDemandSupplyMonitor()
    rep_col = mon.evaluate(H_col, Z_bn)
    assert rep_col.regime == SADLRegime.EXCITATION_DEFICIT
    assert rep_col.prescription == PincerActionPrescription.REFINE_GEOMETRY_OR_ALGEBRA
    assert rep_col.endpoint_pr_blind_to_collapse is True
    assert rep_col.supply_loss_s > 1.0
    assert rep_col.bregman_free_energy > 0.1

    # One-sided AnalyticSADLSupplyRepair restores H cleanly
    rep = AnalyticSADLSupplyRepair()
    H_fixed, pre, post = rep.fit_if_needed(H_col, Z_bn, mon)
    assert rep.active is True
    assert post.f_var_h > 0.95
    assert post.k_exc > 0.80
    assert post.supply_loss_s == 0.0
    assert post.regime == SADLRegime.BALANCED
    assert pre.regime == SADLRegime.EXCITATION_DEFICIT

    # Regime 2: Blind-fiber transmission bottleneck -> TRANSMISSION_DEFICIT
    Z_blind_raw = rng.normal(0.0, 1.0, size=(N, d))
    Z_blind_raw[:, :2] = H_iso[:, :2]
    Z_blind = mm((Z_blind_raw - Z_blind_raw.mean(0)) / (Z_blind_raw.std(0) + 1e-6), Q)
    rep_tr = mon.evaluate(H_iso, Z_blind)
    assert rep_tr.regime == SADLRegime.TRANSMISSION_DEFICIT
    assert rep_tr.prescription == PincerActionPrescription.WIDEN_SEAM_OR_OBSERVATION
    assert rep_tr.k_tr < rep_tr.k_exc

    # Regime 3: Balanced healthy channel -> exact one-sided identity no-op!
    rep_noop = AnalyticSADLSupplyRepair()
    H_out, pre_b, _ = rep_noop.fit_if_needed(H_iso, Z_iso, mon)
    assert pre_b.regime == SADLRegime.BALANCED
    assert rep_noop.active is False
    assert float(np.max(np.abs(H_out - H_iso))) == 0.0


def test_02_temporal_pincer_direct_and_guarded_a_and_crypto_wall() -> None:
    rng = np.random.default_rng(605002)
    # Invertible 2-step linear-plus-weak-cubic physical system
    A = np.array([[0.85, -0.25, 0.0, 0.0], [0.25, 0.85, 0.0, 0.0], [0.0, 0.0, 0.90, -0.15], [0.0, 0.0, 0.15, 0.90]])
    B = np.array([[0.75, 0.10], [-0.10, 0.75], [0.40, -0.30], [0.30, 0.40]])

    def step_sys(z: np.ndarray, a: np.ndarray) -> np.ndarray:
        return (A @ z) + (B @ a) + 0.02 * np.array([a[0] ** 3, a[1] ** 3, 0.0, 0.0])

    eps = []
    for _ in range(120):
        z0 = rng.normal(0.0, 0.3, size=(4,))
        Z = np.zeros((3, 4))
        Act = np.zeros((2, 2))
        Z[0] = z0
        a_base = rng.uniform(-1.0, 1.0, size=(2,))
        for t in range(2):
            a_t = np.clip(a_base + rng.normal(0.0, 0.08, size=(2,)), -1.5, 1.5)
            Act[t] = a_t
            Z[t + 1] = step_sys(Z[t], a_t)
        eps.append((Z, Act))

    op = TemporalPincerOperator(
        PincerConfig(state_dim=4, action_dim=2, intent_mode="waypoint", rff_dim=64, verify_tol=0.08, seed=605003)
    )
    info = op.fit_trajectories(eps, mode="intact_shared")
    assert info["non_invertible_wall"] is False
    assert info["action_ambiguity_ratio"] < 0.25

    z0 = rng.normal(0.0, 0.25, size=(4,))
    a_true = np.array([[0.6, -0.5], [0.55, -0.45]])
    z_goal = step_sys(step_sys(z0, a_true[0]), a_true[1])

    def verify_fn(seq: np.ndarray) -> float:
        zc = z0
        for row in seq:
            zc = step_sys(zc, row)
        return float(np.linalg.norm(zc - z_goal))

    res = op.propose_and_verify(z0, z_goal, independent_verifier=verify_fn, horizon=2)
    assert res.verified is True
    assert res.route in ("DIRECT_VERIFIED", "GUARDED_A_VERIFIED")
    assert res.final_verify_err <= 0.08

    # Adversarial non-invertible random wall -> LOOCV ambiguity >= 0.80 -> BANK_2_NON_INVERTIBLE_WALL
    noise_eps = [(rng.normal(0.0, 1.0, size=(2, 4)), rng.uniform(-1.0, 1.0, size=(1, 2))) for _ in range(80)]
    op_wall = TemporalPincerOperator(PincerConfig(state_dim=4, action_dim=2, rff_dim=32, seed=605004))
    w_info = op_wall.fit_trajectories(noise_eps, mode="intact_shared")
    assert w_info["non_invertible_wall"] is True
    res_w = op_wall.propose_and_verify(
        np.zeros(4), np.ones(4), independent_verifier=lambda _a: 1.0, horizon=1
    )
    assert res_w.route == "BANK_2_NON_INVERTIBLE_WALL"
    assert res_w.verified is False
    assert res_w.search_candidates_evaluated == 0


def test_03_benchmark_receipt_and_jepa_and_daemon_routes(tmp_path: Path) -> None:
    # 1. Full 3-domain benchmark receipt assertions
    rec = run_all_benchmarks()
    assert rec["epistemic_guards"]["p_vs_np_claim"] == "NONE"
    assert rec["epistemic_guards"]["coherence_equals_truth"] is False

    d1 = rec["domain1_replicator_field_control"]
    assert d1["arms"]["prime_temporal_pincer_guarded_a"]["success_rate"] > d1["arms"]["pure_cem_600"]["success_rate"]
    assert d1["verifier_call_reduction_pincer_vs_cem"] > 10.0
    assert d1["speedup_direct_vs_cem"] > 50.0

    d2 = rec["domain2_sadl_and_plato_discovery"]
    assert d2["case_a_mean_collapse_hidden_by_bn"]["endpoint_pr_fooled_pre"] is True
    assert d2["case_a_mean_collapse_hidden_by_bn"]["plato_acc_gain_pp"] > 20.0
    assert d2["case_b_blind_fiber_transmission_deficit"]["regime"] == "TRANSMISSION_DEFICIT"
    assert d2["case_c_balanced_one_sided_invariance"]["repair_triggered"] is False
    assert d2["case_d_non_invertible_crypto_wall"]["honest_bank2_abstention_rate"] == 1.0
    assert d2["case_d_non_invertible_crypto_wall"]["hallucinated_inversions"] == 0

    d3 = rec["domain3_kin_software_interaction"]
    assert d3["arms"]["prime_temporal_pincer_gate_guarded_a"]["success_rate"] == 1.0
    assert d3["arms"]["prime_temporal_pincer_gate_guarded_a"]["adversarial_silent_violations"] == 0
    assert d3["verifier_call_reduction_vs_bfs"] > 20.0

    # 2. ShipOfTheseusRuntime + SphericalGeneJEPA live wiring check
    rt = ShipOfTheseusRuntime(tmp_path / "theseus")
    snap = rt.status_snapshot()
    assert "temporal_pincer" in snap
    assert "sadl_jepa" in snap
    assert snap["temporal_pincer"]["p_vs_np_claim"] == "NONE"

    jepa = SphericalGeneJEPA(dim=JEPA_DIM)
    rng = np.random.default_rng(605009)
    H_ok = rng.normal(0.0, 1.0, size=(32, 14))
    Z_ok = rng.normal(0.0, 1.0, size=(32, 16))
    j_rep = jepa.sadl_demand_supply_report(H_override=H_ok, Z_override=Z_ok)
    assert j_rep["available"] is True
    assert j_rep["regime"] == "TRANSMISSION_DEFICIT"

    # 3. Authenticated `:8770` daemon routes `/prime/pincer/status` & `/prime/pincer/diagnose`
    srv, ctx = create_prime_server(host="127.0.0.1", port=0, state_dir=tmp_path / "daemon_state")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        headers = {"Authorization": f"Bearer {ctx.auth_token}", "Content-Type": "application/json"}
        req1 = urllib.request.Request(f"http://127.0.0.1:{port}/prime/pincer/status", headers=headers)
        with urllib.request.urlopen(req1, timeout=5.0) as resp:
            body1 = json.loads(resp.read().decode("utf-8"))
        assert body1["ok"] is True
        assert body1["temporal_pincer"]["p_vs_np_claim"] == "NONE"

        payload = json.dumps({"H": H_ok.tolist(), "Z": H_ok.tolist()}).encode("utf-8")
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/prime/pincer/diagnose", data=payload, headers=headers, method="POST"
        )
        with urllib.request.urlopen(req2, timeout=5.0) as resp:
            body2 = json.loads(resp.read().decode("utf-8"))
        assert body2["ok"] is True
        assert body2["sadl"]["regime"] == "BALANCED"
        assert body2["sadl"]["supply_loss_s"] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()
