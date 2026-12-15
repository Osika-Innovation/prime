"""PROJECT FREE WILL — Provenance, Anti-Substitution & Schema-Blind Discovery Tests."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import numpy as np

from prime.genes.executable_gene_kernel import (
    ComputationalTask,
    JEPA_DIM,
    discover_executable_gene_from_task,
)
from prime.serve.daemon import create_prime_server
from prime.theseus.free_will_discovery import GeneOriginClass
from prime.theseus.runtime import ShipOfTheseusRuntime, WorkflowKind


def test_01_strict_free_will_blocks_handcoded_currency_template_and_discovers_opaque_math(tmp_path: Path) -> None:
    rt = ShipOfTheseusRuntime(tmp_path / "fw1", compile_after_recurrences=3, strict_free_will_mode=True)

    # 1. Arbitrary domain-constant currency conversion MUST NOT fake autonomous discovery in strict_free_will_mode!
    cur_probes = [
        ({"records": [{"amount": 10.0, "currency": "EUR", "category": "ops"}]}, {"total_usd": 10.8, "count": 1, "categories": {"ops": 10.8}}),
    ]
    for amt, exp in ((20.0, 21.6), (50.0, 54.0), (100.0, 108.0)):
        rt.run_everyday_task(
            family="opaque_fx_trap",
            kind=WorkflowKind.DATA_TRANSFORM,
            payload={"records": [{"amount": amt, "currency": "EUR", "category": "ops"}]},
            frontier_output={"total_usd": exp, "count": 1, "categories": {"ops": exp}},
            verification_probes=cur_probes,
        )
    assert "opaque_fx_trap" not in rt.capabilities

    # 2. Opaque-keyed nonlinear rational Padé law `y = (3*u + 2*v) / (1 + u)` discovered with 0 key hints!
    def _pade_law(p: dict) -> float:
        return round((3.0 * p["q_alpha"] + 2.0 * p["q_beta"]) / (1.0 + p["q_alpha"]), 8)

    pade_probes = [({"q_alpha": 4.0, "q_beta": 5.0}, _pade_law({"q_alpha": 4.0, "q_beta": 5.0}))]
    for u, v in ((1.0, 2.0), (2.0, 3.0), (3.0, 1.0), (5.0, 4.0)):
        inp = {"q_alpha": u, "q_beta": v}
        rt.run_everyday_task(
            family="blind_pade",
            kind=WorkflowKind.MATH_CALCULATION,
            payload=inp,
            frontier_output=_pade_law(inp),
            verification_probes=pade_probes,
        )
    assert "blind_pade" in rt.capabilities
    cap = rt.capabilities["blind_pade"]
    assert cap.provenance.origin_class == GeneOriginClass.AUTONOMOUS_BLIND_DISCOVERY
    assert cap.provenance.schema_key_hint_free is True
    assert cap.provenance.frontier_calls_used == 0

    # Verify zero-token local execution on unseen out-of-distribution input
    out = rt.run_everyday_task(
        family="blind_pade",
        kind=WorkflowKind.MATH_CALCULATION,
        payload={"q_alpha": 9.0, "q_beta": 6.0},
    )
    assert out.route == "BANK1_CAPABILITY"
    assert out.tokens_charged == 0
    assert abs(float(out.output) - _pade_law({"q_alpha": 9.0, "q_beta": 6.0})) < 1e-6


def test_02_autonomous_2stage_bank1_pipeline_composition_with_zero_wiring_hints(tmp_path: Path) -> None:
    rt = ShipOfTheseusRuntime(tmp_path / "fw_comp", compile_after_recurrences=3, strict_free_will_mode=True)

    # Wave 1A: Discover opaque quadratic energy `e = 2 * z0^2 + 3 * z1`
    def _f_a(p: dict) -> dict:
        return {"m_out": round(2.0 * (p["z0"] ** 2) + 3.0 * p["z1"], 8)}

    pr_a = [({"z0": 4.0, "z1": 2.0}, _f_a({"z0": 4.0, "z1": 2.0}))]
    for a, b in ((1.0, 1.0), (2.0, 3.0), (3.0, 1.0), (5.0, 2.0), (2.0, 5.0), (4.0, 3.0)):
        p_in = {"z0": a, "z1": b}
        rt.run_everyday_task(
            family="wave1_stage_a",
            kind=WorkflowKind.MATH_CALCULATION,
            payload=p_in,
            frontier_output=_f_a(p_in),
            verification_probes=pr_a,
        )
    assert "wave1_stage_a" in rt.capabilities

    # Wave 1B: Discover opaque affine fast-forward `x_{t+1} = r * x_t + s` under shuffled keys!
    def _f_b(p: dict) -> dict:
        r, s, x0, k = p["k_rate"], p["k_shift"], p["k_init"], p["k_steps"]
        val = x0
        for _ in range(k):
            val = r * val + s
        return {"k_final": round(val, 8)}

    pr_b = [({"k_rate": 0.5, "k_shift": 4.0, "k_init": 10.0, "k_steps": 8}, _f_b({"k_rate": 0.5, "k_shift": 4.0, "k_init": 10.0, "k_steps": 8}))]
    for r, s, x0, k in ((0.5, 2.0, 6.0, 4), (0.8, 1.0, 5.0, 6), (0.25, 3.0, 8.0, 5)):
        p_in = {"k_rate": r, "k_shift": s, "k_init": x0, "k_steps": k}
        rt.run_everyday_task(
            family="wave1_stage_b",
            kind=WorkflowKind.MATH_CALCULATION,
            payload=p_in,
            frontier_output=_f_b(p_in),
            verification_probes=pr_b,
        )
    assert "wave1_stage_b" in rt.capabilities

    # Wave 2: Unseen composite task feeding `wave1_stage_a` into `k_init` of `wave1_stage_b`
    # under COMPLETELY RENAMED keys `u_0, u_1, u_r, u_s, u_n` and ZERO `compose_families` hints!
    def _f_comp(p: dict) -> dict:
        mid = _f_a({"z0": p["u_0"], "z1": p["u_1"]})["m_out"]
        fin = _f_b({"k_rate": p["u_r"], "k_shift": p["u_s"], "k_init": mid, "k_steps": p["u_n"]})["k_final"]
        return {"ans": fin}

    pr_c = [({"u_0": 3.0, "u_1": 2.0, "u_r": 0.5, "u_s": 1.0, "u_n": 10}, _f_comp({"u_0": 3.0, "u_1": 2.0, "u_r": 0.5, "u_s": 1.0, "u_n": 10}))]
    for u0, u1, ur, us, un in ((1.0, 2.0, 0.5, 2.0, 4), (2.0, 1.0, 0.75, 3.0, 5), (4.0, 1.0, 0.5, 1.5, 6)):
        p_in = {"u_0": u0, "u_1": u1, "u_r": ur, "u_s": us, "u_n": un}
        rt.run_everyday_task(
            family="wave2_blind_composite",
            kind=WorkflowKind.MATH_CALCULATION,
            payload=p_in,
            frontier_output=_f_comp(p_in),
            verification_probes=pr_c,
        )
    assert "wave2_blind_composite" in rt.capabilities
    comp_cap = rt.capabilities["wave2_blind_composite"]
    assert comp_cap.provenance.origin_class == GeneOriginClass.AUTONOMOUS_GENE_COMPOSITION
    assert len(comp_cap.provenance.parent_capability_ids) == 2
    assert comp_cap.provenance.schema_key_hint_free is True

    # Test fast-forwarded horizon u_n = 50 at 0 tokens!
    unseen_p = {"u_0": 5.0, "u_1": 3.0, "u_r": 0.5, "u_s": 4.0, "u_n": 50}
    res = rt.run_everyday_task(family="wave2_blind_composite", kind=WorkflowKind.MATH_CALCULATION, payload=unseen_p)
    assert res.route == "BANK1_CAPABILITY"
    assert res.tokens_charged == 0
    assert abs(res.output["ans"] - _f_comp(unseen_p)["ans"]) < 1e-5


def test_03_unmasked_blackbox_linear_krylov_gene_and_daemon_runtime_identity(tmp_path: Path) -> None:
    # Black-box linear operator (T_matrix=None!) with rank-2 observable subspace in R^8
    A = np.diag([0.8, 0.5, 0.3, 0.2, 0.1, -0.4, 0.6, -0.2])
    f_v = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x0_v = np.ones(8, dtype=np.float64)
    gt_v = float(np.dot(f_v, np.linalg.matrix_power(A, 20) @ x0_v))
    task = ComputationalTask(
        task_id="bb_lin",
        family="blackbox_krylov",
        phase="train",
        ambient_dim=8,
        query_kind="power",
        horizon=20,
        eps=0.25,
        x0=x0_v,
        ground_truth=gt_v,
        step_fn=lambda x: A @ x,
        obs_fn=lambda x: float(np.dot(f_v, x)),
        T_matrix=None,
        f_vec=None,
        ambient_solve_flops=8 * 8 * 20,
    )
    z = np.ones(JEPA_DIM, dtype=np.float64) / np.sqrt(float(JEPA_DIM))
    gene, _flops, reason = discover_executable_gene_from_task(task, z)
    assert gene is not None and reason == "COMPILED_LINEAR_KRYLOV"
    assert gene.reduced_rank == 2

    # Daemon /prime/health exposes git_commit, pid, strict_free_will_mode, and provenance summary
    srv, _ctx = create_prime_server(host="127.0.0.1", port=0, state_dir=tmp_path / "daemon", strict_free_will_mode=True)
    try:
        port = srv.server_address[1]
        import threading
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/prime/health", timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["strict_free_will_mode"] is True
        assert "git_commit" in data and len(data["git_commit"]) >= 7
        assert "gene_provenance_summary" in data
    finally:
        srv.shutdown()
        srv.server_close()
