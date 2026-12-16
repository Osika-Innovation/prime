"""PROJECT VIVA ADDENDUM — Comprehensive Causal Mechanics & Continuity Verification (`-W error`)."""

from __future__ import annotations

from http.client import HTTPConnection
import json
import threading

from prime.viva import (
    CausalStateMachine,
    ComputationalDnaGenome,
    VivaLivingVoiceRuntime,
    benchmark_temporal_compression,
    benchmark_whirlpool_turnover_identity,
    create_viva_server,
    run_causal_viva_experiment,
)


def test_causal_state_machine_differentiate_quotient_and_bounds() -> None:
    sm = CausalStateMachine(ComputationalDnaGenome(alphabet_size=4, max_history_len=3))
    cur = 0
    for step in range(90):
        sm.observe(cur)
        cur = (cur + 1) % 3
        if step in (25, 60, 89):
            sm.evolve_structure()
    m = sm.metrics()
    assert m["causal_state_count"] >= 3
    assert m["e_le_c_mu_verified"] is True
    assert m["statistical_complexity_bits"] > 0.5
    assert m["splits_performed"] > 0


def test_whirlpool_100pct_turnover_and_false_habit_control() -> None:
    res = benchmark_whirlpool_turnover_identity(seed=63001)
    assert res["final_100pct_raw_cosine"] < 0.75
    assert res["final_100pct_functional_rel_err"] < 1e-8
    assert res["whirlpool_survives_100pct_turnover"] is True
    assert res["false_habit_control"]["external_truth_gate_flagged"] is True
    assert res["false_habit_control"]["coherence_equals_truth"] is False


def test_temporal_compression_end_to_end_cost_and_overhead_rejection() -> None:
    tc = benchmark_temporal_compression()
    assert tc["symbolic_step_speedup"] > 2.0
    assert tc["end_to_end_op_reduction_ratio"] > 1.5
    assert tc["accepted_option"]["gate_accepted"] is True
    assert tc["rejected_overhead_control"]["gate_accepted"] is False
    assert tc["rejected_overhead_control"]["net_ops_saved"] < 0


def test_full_experiment_and_incompressible_random_control() -> None:
    exp = run_causal_viva_experiment(seed=63002)
    archs = exp["architectures"]
    assert archs["VIVA_CAUSAL_COORDINATE"]["rare_event_retention"] == 1.0
    assert archs["VIVA_CAUSAL_COORDINATE"]["mean_future_tv_error"] < archs["FIXED_STATE_BASELINE"]["mean_future_tv_error"]
    assert archs["VIVA_CAUSAL_COORDINATE"]["serialized_bytes"] < archs["RECURRENT_STATE_CHECKPOINT"]["serialized_bytes"]
    assert archs["VIVA_CAUSAL_COORDINATE"]["serialized_bytes"] < archs["VECTOR_MEMORY_384D"]["serialized_bytes"]
    neg = exp["incompressible_random_negative_control"]
    assert neg["respects_incompressibility_bound"] is True
    assert neg["random_excess_entropy_bits"] <= 0.35
    assert neg["random_no_false_compression"] is True


def test_live_viva_causal_evolve_endpoint() -> None:
    srv, _rt = create_viva_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        for txt in (
            "workflow_a is check telemetry -> compress -> verify",
            "status check now",
            "correction: workflow_a is check telemetry -> gate -> verify",
            "workflow_b is verify -> seal -> report",
        ):
            conn.request(
                "POST",
                "/prime/viva/turn",
                body=json.dumps({"text": txt, "speak": False, "allow_system_tts": False}),
                headers={"Content-Type": "application/json"},
            )
            r = conn.getresponse()
            assert r.status == 200
            _ = r.read()

        conn.request("POST", "/prime/viva/causal/evolve", body=b"{}", headers={"Content-Type": "application/json"})
        r_ev = conn.getresponse()
        assert r_ev.status == 200
        ev_data = json.loads(r_ev.read().decode("utf-8"))
        assert ev_data["ok"] is True
        assert ev_data["state"]["causal_mechanics"]["e_le_c_mu_verified"] is True
        assert ev_data["state"]["causal_mechanics"]["causal_coord_bytes"] > 0
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)
