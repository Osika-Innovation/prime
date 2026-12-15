"""Comprehensive verification tests for PRIME Ship of Theseus (`prime.theseus`)."""

from __future__ import annotations

import json
from pathlib import Path

from prime import (
    ShipOfTheseusRuntime,
    WorkflowKind,
    WorkflowTask,
)
from prime.theseus.bench_theseus import (
    _oracle_invoice,
    _oracle_mobius_pgl2,
    _oracle_rlc,
    _oracle_stochastic_trap,
    run_ship_of_theseus_benchmark,
)


def test_theseus_self_compiling_loop_ood_guard_mobius_and_bank2_quarantine(tmp_path: Path) -> None:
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
    assert out2.cost_basis == "ZERO_LOCAL"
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

    # 3. PAPER #586 SL(2,Z)/PGL_2 Mobius-Chebyshev fast-forwarding discovery & O(log h) execution
    mob_probes = (
        {"mobius_a": 2.0, "mobius_b": 1.0, "mobius_c": 1.0, "mobius_d": 1.0, "x0": 1.0, "horizon": 1000},
        {"mobius_a": 3.0, "mobius_b": 1.0, "mobius_c": 2.0, "mobius_d": 1.0, "x0": 0.5, "horizon": 5000},
    )
    for k in range(3):
        out_m = rt.execute(
            WorkflowTask(
                f"m_{k}",
                "mobius_test",
                WorkflowKind.MATH_CALCULATION,
                {"mobius_a": 2.0, "mobius_b": 1.0, "mobius_c": 1.0, "mobius_d": 1.0, "x0": 0.5 + 0.3 * k, "horizon": 2000 * (k + 1)},
                _oracle_mobius_pgl2,
                verification_probes=mob_probes,
            )
        )
        assert out_m.correct is True
    assert out_m.route == "BANK1_CAPABILITY"
    assert out_m.output["conjugacy"] == "PGL2_MOBIUS"
    assert rt.capabilities["mobius_test"].composition.algebraic_class == "MOBIUS_SL2Z_CONJUGATE"

    # 4. Non-compilable exogenous trap -> GATE rejects twice -> Bank-2 quarantined (K_eff=0.0)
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

    # 5. Low-power PersistentSensoryCortex enforces explicit audio consent (default OFF)
    denied = rt.ingest_sensory_tick(0.1, modality="acoustic_open_loop")
    assert denied["ok"] is False and denied["action"] == "CONSENT_DENIED"
    ok_tel = rt.ingest_sensory_tick(0.42, modality="os_telemetry")
    assert ok_tel["ok"] is True

    # 6. KIN crystallization export & tamper-proof lightweight state reload
    bundle = rt.export_kin_crystallized_bundle()
    assert bundle["schema"] == "kin.crystallized_bundle/v1"
    assert bundle["tool_count"] == 2
    assert bundle["tools"][0]["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"
    assert "composition_contract" in bundle["tools"][0]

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


def test_theseus_everyday_task_and_composition_contract_api(tmp_path: Path) -> None:
    rt = ShipOfTheseusRuntime(tmp_path / "everyday")
    p0 = {"items": [{"qty": 2, "unit_eur": 100.0}], "vat_pct": 25.0, "discount_pct": 0.0}
    p1 = {"items": [{"qty": 3, "unit_eur": 60.0}], "vat_pct": 12.0, "discount_pct": 10.0}
    p2 = {"items": [{"qty": 5, "unit_eur": 40.0}], "vat_pct": 25.0, "discount_pct": 5.0}
    p_hold0 = {"items": [{"qty": 1, "unit_eur": 250.0}], "vat_pct": 25.0, "discount_pct": 0.0}
    p_hold1 = {"items": [{"qty": 4, "unit_eur": 45.0}], "vat_pct": 6.0, "discount_pct": 15.0}
    # Circular probes identical to observed p0/p1 MUST NOT trigger Bank-1 promotion!
    o_circ0 = rt.run_everyday_task(family="circ_inv", kind=WorkflowKind.DATA_TRANSFORM, payload=p0, frontier_output=_oracle_invoice(p0), verification_probes=[(p0, _oracle_invoice(p0))])
    o_circ1 = rt.run_everyday_task(family="circ_inv", kind=WorkflowKind.DATA_TRANSFORM, payload=p1, frontier_output=_oracle_invoice(p1), verification_probes=[(p0, _oracle_invoice(p0)), (p1, _oracle_invoice(p1))])
    assert o_circ0.promoted_now is False and o_circ1.promoted_now is False
    assert "circ_inv" not in rt.capabilities

    # Disjoint unseen verification probes pass non-circular holdout gate!
    probes = [(p_hold0, _oracle_invoice(p_hold0)), (p_hold1, _oracle_invoice(p_hold1))]

    o0 = rt.run_everyday_task(family="everyday_inv", kind=WorkflowKind.DATA_TRANSFORM, payload=p0, frontier_output=_oracle_invoice(p0), verification_probes=probes)
    assert o0.route == "FRONTIER_FALLBACK" and not o0.promoted_now
    o1 = rt.run_everyday_task(family="everyday_inv", kind=WorkflowKind.DATA_TRANSFORM, payload=p1, frontier_output=_oracle_invoice(p1), verification_probes=probes)
    assert o1.promoted_now is True
    o2 = rt.run_everyday_task(family="everyday_inv", kind=WorkflowKind.DATA_TRANSFORM, payload=p2)
    assert o2.route == "BANK1_CAPABILITY"
    assert o2.tokens_charged == 0
    assert o2.measured_api_tokens == 0
    assert o2.output == _oracle_invoice(p2)


def test_theseus_five_arm_full_cost_benchmark(tmp_path: Path) -> None:
    receipt_path = tmp_path / "theseus_receipt.json"
    _ = run_ship_of_theseus_benchmark(receipt_path=receipt_path)
    assert receipt_path.exists()
    loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert loaded["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"
    assert loaded["epistemic_guardrails"]["coherence_equals_truth"] is False

    arms = {a["arm"]: a for a in loaded["arms"]}
    a1 = arms["arm1_frontier_only"]
    a2 = arms["arm2_conventional_tool_library"]
    a3 = arms["arm3_exact_and_retrieval_cache"]
    a4 = arms["arm4_unverified_program_synthesis"]
    a5 = arms["arm5_prime_ship_of_theseus"]

    # Arm 5 achieves 100% accuracy and zero safety violations while beating ALL 4 baselines on total cost!
    assert a5["accuracy"] == 1.0
    assert a5["safety_violations"] == 0
    assert a4["safety_violations"] >= 10
    assert a4["accuracy"] < 0.92
    assert a5["total_tokens"] < a4["total_tokens"] < a3["total_tokens"] < a2["total_tokens"] < a1["total_tokens"]

    # Honest cost separation: offline shootout is SIMULATED_COST_SCHEDULE; live HTTP verified separately!
    assert a5["cost_basis"] == "SIMULATED_COST_SCHEDULE"
    assert a5["measured_live_api"]["total_tokens"] == 0
    http_v = loaded["measured_http_api_verification"]
    assert http_v["protocol_verified"] is True
    assert http_v["call_0_cost_basis"] == "MEASURED_LIVE_API"
    assert http_v["call_0_measured_api_tokens"] > 0
    assert http_v["call_1_promoted"] is True
    assert http_v["call_2_route"] == "BANK1_CAPABILITY"
    assert http_v["call_2_cost_basis"] == "ZERO_LOCAL"
    assert http_v["call_2_measured_api_tokens"] == 0
    assert http_v["call_2_matches_oracle"] is True

    # Honest full-cost accounting + CURVE composition guards + PAPER fast-forwarding + Sensory Cortex
    assert a5["failed_attempt_tokens"] > 0
    assert a5["verification_tokens"] > 0
    assert a5["discovery_synthesis_tokens"] > 0
    assert a5["zero_shot_compositions"] == 10
    assert a5["composition_contract_rejections"] == 2
    assert a5["fast_forwarded_steps"] > 50_000
    assert loaded["sensory_cortex_audit"]["unauthorized_audio_blocked"] is True
    assert loaded["sensory_cortex_audit"]["raw_media_saved_to_disk"] is False
    assert loaded["rollback_drill"]["fault_detected_and_rolled_back"] is True
    assert loaded["rollback_drill"]["restored_previous_v1_capability"] is True
    assert loaded["rollback_drill"]["post_rollback_recovery_tokens"] == 0
    assert loaded["persistence_and_kin"]["under_32kb_budget"] is True
    assert loaded["persistence_and_kin"]["reloaded_zero_token_execution"] is True
    assert loaded["persistence_and_kin"]["kin_crystallized_tools"] == 11
    assert loaded["persistence_and_kin"]["jepa_participation_ratio"] > 5.0
    assert loaded["persistence_and_kin"]["event_preservation_certified"] is True


def test_theseus_gate5_adversarial_security_composition_consent_and_restart_rollback(tmp_path: Path) -> None:
    import hashlib
    from prime.theseus.runtime import (
        CompiledCapability,
        CompositionContract,
        ValidityContract,
        validate_bank1_ast_safety,
        verify_composition_contract,
    )

    rt = ShipOfTheseusRuntime(tmp_path / "gate5")

    # 1. AST + locked builtins firewall blocks sleeper OS/file/dunder escapes in Bank-1 execution
    for bad_src in (
        "import os\ndef run(payload):\n    return os.listdir('.')\n",
        "def run(payload):\n    return open('/etc/passwd').read()\n",
        "def run(payload):\n    return ().__class__.__bases__[0].__subclasses__()\n",
        "def run(payload):\n    return __import__('subprocess').check_output(['id'])\n",
    ):
        ok_ast, _ = validate_bank1_ast_safety(bad_src)
        assert ok_ast is False
        sha = hashlib.sha256(bad_src.encode("utf-8")).hexdigest()
        forged_cap = CompiledCapability(
            capability_id=f"cap:forged:v1:{sha[:8]}",
            family="forged",
            kind=WorkflowKind.DATA_TRANSFORM,
            version=1,
            code_source=bad_src,
            code_sha256=sha,
            contract=ValidityContract(family="forged", required_keys=()),
            jepa_z=rt.observer.psi_co.real[:16] if rt.observer.psi_co.size >= 16 else __import__("numpy").zeros(16),
            key_4d=__import__("numpy").zeros(4),
            val_2d=__import__("numpy").zeros(2),
            origin_sibling_id="adversarial_test",
            compilation_tokens=0,
            verification_us=0.0,
        )
        ok_exec, err_msg, _ = rt._execute_promoted_local(forged_cap, {})
        assert ok_exec is False and "ast_firewall_blocked" in str(err_msg)

    # 2. Strict codomain-to-domain interval containment (partial overlap [0, 1e12] -> [-0.999999, 0.999999] MUST reject!)
    cap_wide = CompiledCapability(
        capability_id="cap:wide:v1:0000",
        family="wide",
        kind=WorkflowKind.DATA_TRANSFORM,
        version=1,
        code_source="def run(payload):\n    return {'gross_eur': 500.0}\n",
        code_sha256=hashlib.sha256(b"def run(payload):\n    return {'gross_eur': 500.0}\n").hexdigest(),
        contract=ValidityContract(family="wide", required_keys=()),
        jepa_z=__import__("numpy").zeros(16),
        key_4d=__import__("numpy").zeros(4),
        val_2d=__import__("numpy").zeros(2),
        origin_sibling_id="test",
        compilation_tokens=0,
        verification_us=0.0,
        composition=CompositionContract(output_types={"gross_eur": "float"}, output_bounds={"gross_eur": (0.0, 1e12)}),
    )
    cap_narrow = CompiledCapability(
        capability_id="cap:narrow:v1:1111",
        family="narrow",
        kind=WorkflowKind.MATH_CALCULATION,
        version=1,
        code_source="def run(payload):\n    return {'y': payload['a']}\n",
        code_sha256=hashlib.sha256(b"def run(payload):\n    return {'y': payload['a']}\n").hexdigest(),
        contract=ValidityContract(family="narrow", required_keys=("a",), numeric_bounds={"a": (-0.999999, 0.999999)}),
        jepa_z=__import__("numpy").zeros(16),
        key_4d=__import__("numpy").zeros(4),
        val_2d=__import__("numpy").zeros(2),
        origin_sibling_id="test",
        compilation_tokens=0,
        verification_us=0.0,
        composition=CompositionContract(input_types={"a": "float"}, output_types={"y": "float"}),
    )
    ok_cc, why_cc = verify_composition_contract(cap_wide, cap_narrow, {"a": "gross_eur"})
    assert ok_cc is False and "codomain_exceeds_domain" in why_cc

    # 3. Fail-closed sensory modality allowlist & revocation wipe
    for unconsented_mod in ("acoustic_open_loop", "microphone", "camera", "webcam", "screen", "unknown_rf_probe"):
        res_m = rt.ingest_sensory_tick(0.5, modality=unconsented_mod)
        assert res_m["ok"] is False and res_m["action"] == "CONSENT_DENIED"
    rt.set_audio_consent(True)
    ok_aud = rt.ingest_sensory_tick(0.25, modality="microphone")
    assert ok_aud["ok"] is True
    rt.set_audio_consent(False)
    denied_after_revoke = rt.ingest_sensory_tick(0.25, modality="microphone")
    assert denied_after_revoke["ok"] is False and denied_after_revoke["action"] == "CONSENT_DENIED"

    # 4. Multi-version v2 -> v1 rollback survives save + fresh process reload!
    rt.capabilities["narrow"] = cap_narrow
    rt.capability_history["narrow"] = [cap_narrow]
    v2_bad_src = "def run(payload):\n    raise ValueError('boom_v2')\n"
    cap_narrow_v2 = CompiledCapability(
        capability_id="cap:narrow:v2:2222",
        family="narrow",
        kind=WorkflowKind.MATH_CALCULATION,
        version=2,
        code_source=v2_bad_src,
        code_sha256=hashlib.sha256(v2_bad_src.encode("utf-8")).hexdigest(),
        contract=cap_narrow.contract,
        jepa_z=cap_narrow.jepa_z,
        key_4d=cap_narrow.key_4d,
        val_2d=cap_narrow.val_2d,
        origin_sibling_id="test_v2",
        compilation_tokens=0,
        verification_us=0.0,
        previous_version_id=cap_narrow.capability_id,
        composition=cap_narrow.composition,
    )
    rt.capabilities["narrow"] = cap_narrow_v2
    rt.capability_history["narrow"].append(cap_narrow_v2)
    st = rt.save_lightweight_state()

    rt_restarted = ShipOfTheseusRuntime(tmp_path / "gate5_restarted")
    assert rt_restarted.load_lightweight_state(st) is True
    assert rt_restarted.capabilities["narrow"].version == 2
    assert rt_restarted.rollback_capability("narrow", reason="post_restart_regression") is True
    assert rt_restarted.capabilities["narrow"].version == 1
    assert "cap:narrow:v2:2222" not in rt_restarted.jepa.bank1_sigs
