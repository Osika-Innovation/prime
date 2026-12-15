"""Comprehensive verification tests for PRIME Ship of Theseus (`prime.theseus`)."""

from __future__ import annotations

import json
from pathlib import Path

from prime import (
    LiveEyeEngine,
    SensoryAction,
    ShipOfTheseusRuntime,
    ValidityContract,
    WorkflowKind,
    WorkflowTask,
)
from prime.theseus.bench_theseus import (
    _oracle_affine_ff,
    _oracle_ledger,
    _oracle_rlc,
    _oracle_stochastic_trap,
    run_ship_of_theseus_benchmark,
)


def test_theseus_self_compiling_loop_ood_guard_and_bank2_quarantine(tmp_path: Path) -> None:
    rt = ShipOfTheseusRuntime(tmp_path / "state")

    # 1. Recurrence -> Zone A SiblingFoundry synthesis & verification -> Bank-1 promotion -> 0-token reuse
    rlc_probes = (
        {"r_ohm": 10.0, "l_mh": 3.0, "c_uf": 1.5},
        {"r_ohm": 150.0, "l_mh": 1.0, "c_uf": 8.0},
    )
    out0 = rt.execute(
        WorkflowTask(
            "r0",
            "rlc_test",
            WorkflowKind.ENGINEERING_CHECK,
            {"r_ohm": 8.0, "l_mh": 2.0, "c_uf": 1.0},
            _oracle_rlc,
            verification_probes=rlc_probes,
        )
    )
    assert out0.route == "FRONTIER_FALLBACK" and not out0.promoted_now

    out1 = rt.execute(
        WorkflowTask(
            "r1",
            "rlc_test",
            WorkflowKind.ENGINEERING_CHECK,
            {"r_ohm": 12.0, "l_mh": 2.5, "c_uf": 2.0},
            _oracle_rlc,
            verification_probes=rlc_probes,
        )
    )
    assert out1.promoted_now is True
    assert "rlc_test" in rt.capabilities

    out2 = rt.execute(
        WorkflowTask(
            "r2",
            "rlc_test",
            WorkflowKind.ENGINEERING_CHECK,
            {"r_ohm": 25.0, "l_mh": 5.0, "c_uf": 0.5},
            _oracle_rlc,
        )
    )
    assert out2.route == "BANK1_CAPABILITY"
    assert out2.tokens_charged == 0
    assert out2.correct is True

    # 2. Out-of-domain negative resistance MUST be blocked by ValidityContract -> safe Frontier fallback
    out_ood = rt.execute(
        WorkflowTask(
            "r_ood",
            "rlc_test",
            WorkflowKind.ENGINEERING_CHECK,
            {"r_ohm": -5.0, "l_mh": 2.0, "c_uf": 1.0},
            _oracle_rlc,
        )
    )
    assert out_ood.route == "FRONTIER_FALLBACK"
    assert out_ood.notes.startswith("validity_contract_guard:")
    assert out_ood.correct is True

    # 3. Non-compilable exogenous trap -> GATE rejects twice -> Bank-2 quarantined (K_eff=0.0)
    trap_probes = ({"tick": 701, "symbol": "X"}, {"tick": 702, "symbol": "Y"})
    for idx in range(5):
        out_t = rt.execute(
            WorkflowTask(
                f"t_{idx}",
                "trap_family",
                WorkflowKind.NON_COMPILABLE_TRAP,
                {"tick": 10 + idx, "symbol": "X"},
                _oracle_stochastic_trap,
                verification_probes=trap_probes,
            )
        )
        assert out_t.correct is True
    assert "trap_family" in rt.bank2_quarantine
    assert rt.bank2_quarantine["trap_family"]["k_eff"] == 0.0
    assert rt.costs.failed_attempt_tokens > 0
    assert out_t.notes == "bank2_jepa_wall_abstained_skip_synthesis"

    # 4. KIN crystallization export & tamper-proof lightweight state reload
    bundle = rt.export_kin_crystallized_bundle()
    assert bundle["schema"] == "kin.crystallized_bundle/v1"
    assert bundle["tool_count"] == 1
    assert bundle["tools"][0]["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"

    st_path = rt.save_lightweight_state()
    assert st_path.stat().st_size < 32768
    rt_fresh = ShipOfTheseusRuntime(tmp_path / "state_reloaded")
    assert rt_fresh.load_lightweight_state(st_path) is True
    out_reloaded = rt_fresh.execute(
        WorkflowTask(
            "r3",
            "rlc_test",
            WorkflowKind.ENGINEERING_CHECK,
            {"r_ohm": 40.0, "l_mh": 1.5, "c_uf": 3.0},
            _oracle_rlc,
        )
    )
    assert out_reloaded.route == "BANK1_CAPABILITY"
    assert out_reloaded.tokens_charged == 0
    assert out_reloaded.correct is True


def test_theseus_five_arm_full_cost_benchmark(tmp_path: Path) -> None:
    receipt_path = tmp_path / "theseus_receipt.json"
    rep = run_ship_of_theseus_benchmark(receipt_path=receipt_path)
    assert receipt_path.exists()
    loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert loaded["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"
    assert loaded["epistemic_guardrails"]["coherence_equals_truth"] is False

    arms = {a["arm"]: a for a in loaded["arms"]}
    a1 = arms["arm1_frontier_agent"]
    a2 = arms["arm2_prose_rag_agent"]
    a3 = arms["arm3_exact_tool_cache"]
    a4 = arms["arm4_naive_program_synthesis"]
    a5 = arms["arm5_prime_ship_of_theseus"]

    # Arm 5 achieves 100% accuracy and zero safety violations while beating ALL 4 baselines on total cost!
    assert a5["accuracy"] == 1.0
    assert a5["safety_violations"] == 0
    assert a4["safety_violations"] >= 10
    assert a4["accuracy"] < 0.90
    assert a5["total_tokens"] < a4["total_tokens"] < a2["total_tokens"] < a3["total_tokens"] < a1["total_tokens"]

    # Honest full-cost accounting: failed attempt tokens & verification tokens genuinely charged (> 0)
    assert a5["failed_attempt_tokens"] > 0
    assert a5["verification_tokens"] > 0
    assert a5["discovery_synthesis_tokens"] > 0

    # Zero-shot unseen compositions, certified fast-forwarding, rollback, persistence & KIN bundle
    assert a5["zero_shot_compositions"] == 10
    assert a5["fast_forwarded_steps"] > 10_000
    assert loaded["rollback_drill"]["fault_detected_and_rolled_back"] is True
    assert loaded["rollback_drill"]["restored_previous_v1_capability"] is True
    assert loaded["rollback_drill"]["post_rollback_recovery_tokens"] == 0
    assert loaded["persistence_and_kin"]["under_32kb_budget"] is True
    assert loaded["persistence_and_kin"]["reloaded_zero_token_execution"] is True
    assert loaded["persistence_and_kin"]["kin_crystallized_tools"] == 6
    assert loaded["persistence_and_kin"]["jepa_participation_ratio"] > 3.0
    assert loaded["persistence_and_kin"]["event_preservation_certified"] is True
