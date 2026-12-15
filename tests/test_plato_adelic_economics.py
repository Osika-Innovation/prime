"""Tests for PROJECT PLATO — The Adelic Economics of Information."""

from __future__ import annotations

import json
import math
from pathlib import Path

from prime.plato import (
    PRIME_ATG_AXIOM_AUDIT,
    atg_soft_direct_sum_variational_dual,
    audit_smith_concealed_distinctions,
    evaluate_adelic_economics_study,
    fontaine_ainf_quadratic_observer,
    route_adelic_information_cost_policy,
    run_adelic_economics_integrated_experiment,
    smith_spectral_profile,
)
from prime.theseus.free_will_discovery import GeneOriginClass
from prime.theseus.runtime import ShipOfTheseusRuntime, ValidityContract, WorkflowKind


def test_01_variational_gibbs_dual_of_soft_w_and_axiom_audit() -> None:
    tri = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)]
    vd = atg_soft_direct_sum_variational_dual([2.0, 3.5, 1.0], tri)
    assert vd["variational_identity_holds"] is True
    assert vd["variational_duality_gap"] < 1e-12
    assert vd["gibbs_shannon_entropy"] > 0.5
    assert vd["entropic_overhead"] > 0.5
    assert abs(sum(vd["gibbs_weights"]) - 1.0) < 1e-6

    # Co-located W(S) = 0 -> zero entropic multiplexing overhead
    vd0 = atg_soft_direct_sum_variational_dual([2.0, 3.5, 1.0], [(0.0, 0.0)])
    assert vd0["width_W_S"] == 0.0
    assert vd0["entropic_overhead"] == 0.0
    assert vd0["primal_soft_w"] == 3.5

    assert PRIME_ATG_AXIOM_AUDIT["DIRECT_SUM"]["definition_1_2_compliance"] == "SATISFIES_EXACT"
    assert PRIME_ATG_AXIOM_AUDIT["WARD_CONCEPT_ENERGY_MERGE"]["definition_1_2_compliance"] == "DOES_NOT_SATISFY_LOSSY_BREGMAN"


def test_02_smith_observer_separates_concealed_torsion_with_full_op_accounting() -> None:
    dist = audit_smith_concealed_distinctions()
    p1 = dist["pair1_identical_invariants"]
    assert p1["det_equal"] is True
    assert p1["rank_equal"] is True
    assert p1["mod3_rank_equal"] is True
    assert p1["separated"] is True
    assert p1["spectral_separation_lam1"] > 0.11
    assert p1["A_witt_depth"] == 3
    assert p1["B_witt_depth"] == 2

    assert dist["pair2_det36_family"]["all_three_det36_rank2_distinguished"] is True

    # Full cost ledger must charge SNF + factoring + curve evals
    prof = smith_spectral_profile([[1, 0, 0], [0, 3, 0], [0, 0, 27]])
    assert prof["cost_ledger"]["snf_ops"] > 0
    assert prof["cost_ledger"]["factor_ops"] > 0
    assert prof["cost_ledger"]["total_observer_ops"] >= prof["cost_ledger"]["snf_ops"]


def test_03_fontaine_ainf_quadratic_bridge_split_ramified_and_imaginary() -> None:
    # Asymmetric split-prime 1 + 2*sqrt(3): norm = 1 - 12 = -11 (11 splits in Q(sqrt(3)): 3 == 5^2 mod 11)
    s = fontaine_ainf_quadratic_observer("1+2*sqrt(3)", a=1, b=2, rad_d=3, den=1)
    assert s["totally_real"] is True
    assert s["conjugate_magnitudes_asymmetric"] is True
    assert s["b2_holds"] is True
    assert s["b3_holds"] is True
    split_11 = [pl for pl in s["places"] if pl["prime"] == 11]
    assert len(split_11) == 2
    assert all(pl["kind"] == "SPLIT" and pl["n_v"] == 0.5 for pl in split_11)
    assert sorted(pl["val_x"] for pl in split_11) == [0.0, 1.0]

    # Ramified odd uniformizer sqrt(3): negative second layer d_v = -0.5 log(3) < 0!
    r = fontaine_ainf_quadratic_observer("sqrt(3)", a=0, b=1, rad_d=3, den=1)
    assert r["has_negative_second_layer"] is True
    assert r["ordinary_mod_p2_carry_misses_ramified_negative_d"] is True
    ram3 = [pl for pl in r["places"] if pl["prime"] == 3]
    assert len(ram3) == 1 and ram3[0]["d_v"] < 0.0

    # Imaginary quadratic sqrt(-5): D < 0 -> b3 constant explicitly flagged as requiring totally real!
    im = fontaine_ainf_quadratic_observer("sqrt(-5)", a=0, b=1, rad_d=-5, den=1)
    assert im["totally_real"] is False
    assert im["b3_constant_requires_totally_real"] is True
    assert im["b2_holds"] is True


def test_04_decisive_integrated_experiment_adelic_beats_coarse_and_honors_single_shot_control() -> None:
    exp = run_adelic_economics_integrated_experiment()
    assert exp["E01_unimodular_precision_win"]["adelic_route"] == "EXACT_UNIMODULAR_INT_SOLVE"
    assert exp["E01_unimodular_precision_win"]["adelic_max_err"] == 0.0
    assert exp["E01_unimodular_precision_win"]["float_baseline_max_err"] > 1e-4

    assert exp["E02_concealed_torsion_separation"]["diag_1_3_27_witt_levels"] == 3
    assert exp["E02_concealed_torsion_separation"]["diag_1_9_9_witt_levels"] == 2
    assert exp["E02_concealed_torsion_separation"]["coarse_mod9_loses_27_state"] is True

    assert exp["E03_variational_gibbs_and_descent_axiom_audit"]["local_route"] == "DESCENT_GLUING_LOCAL_ZERO_WIRE"
    assert exp["E03_variational_gibbs_and_descent_axiom_audit"]["local_math_info_cost"] == 0.0
    assert exp["E03_variational_gibbs_and_descent_axiom_audit"]["local_physical_exec_ops"] > 0

    assert exp["E04_fontaine_ainf_bridge"]["all_b2_bounds_hold"] is True
    assert exp["E04_fontaine_ainf_bridge"]["all_totally_real_b3_hold"] is True
    assert exp["E04_fontaine_ainf_bridge"]["split_asymmetric_detected"] is True
    assert exp["E04_fontaine_ainf_bridge"]["ramified_negative_d_detected"] is True

    assert exp["E05_single_shot_negative_control"]["skipped_unnecessary_snf"] is True


def test_05_ship_of_theseus_reusable_adelic_smith_capability_zero_tokens(tmp_path: Path) -> None:
    rt = ShipOfTheseusRuntime(tmp_path / "theseus_adelic", compile_after_recurrences=2, strict_free_will_mode=True)
    # Register Smith Normal Form + Witt rank-loss router honestly as an INHERITED_SEED_PRIMITIVE
    # (never disguised as a fake 2-example schema-keyed template inside runtime.py!)
    snf_seed_code = (
        "import math\n"
        "def run(payload):\n"
        "    mat = [[int(v) for v in row] for row in payload['int_matrix']]\n"
        "    lam = float(payload['lam'])\n"
        "    if not mat or not mat[0] or lam <= 0.0:\n"
        "        raise ValueError('invalid_matrix_or_lambda')\n"
        "    rows, cols = len(mat), len(mat[0])\n"
        "    M = [list(r) for r in mat]\n"
        "    diag, t = [], 0\n"
        "    while t < rows and t < cols:\n"
        "        bp, bv = None, 0\n"
        "        for i in range(t, rows):\n"
        "            for j in range(t, cols):\n"
        "                v = abs(M[i][j])\n"
        "                if v > 0 and (bp is None or v < bv):\n"
        "                    bp, bv = (i, j), v\n"
        "        if bp is None:\n"
        "            break\n"
        "        pi, pj = bp\n"
        "        M[t], M[pi] = M[pi], M[t]\n"
        "        for r in range(rows):\n"
        "            M[r][t], M[r][pj] = M[r][pj], M[r][t]\n"
        "        if M[t][t] < 0:\n"
        "            for j in range(t, cols):\n"
        "                M[t][j] = -M[t][j]\n"
        "        chg, piv = False, M[t][t]\n"
        "        for i in range(t + 1, rows):\n"
        "            if M[i][t] != 0:\n"
        "                q = M[i][t] // piv\n"
        "                for j in range(t, cols):\n"
        "                    M[i][j] -= q * M[t][j]\n"
        "                chg = chg or (M[i][t] != 0)\n"
        "        for j in range(t + 1, cols):\n"
        "            if M[t][j] != 0:\n"
        "                q = M[t][j] // piv\n"
        "                for i in range(t, rows):\n"
        "                    M[i][j] -= q * M[i][t]\n"
        "                chg = chg or (M[t][j] != 0)\n"
        "        if chg:\n"
        "            continue\n"
        "        bad = None\n"
        "        for i in range(t + 1, rows):\n"
        "            for j in range(t + 1, cols):\n"
        "                if M[i][j] % piv != 0:\n"
        "                    bad = i\n"
        "                    break\n"
        "            if bad is not None:\n"
        "                break\n"
        "        if bad is not None:\n"
        "            for j in range(t, cols):\n"
        "                M[t][j] += M[bad][j]\n"
        "            continue\n"
        "        diag.append(abs(M[t][t]))\n"
        "        t += 1\n"
        "    q_rk = len(diag)\n"
        "    p_dicts, all_p = [], set()\n"
        "    for val in diag:\n"
        "        rem, pd, d = val, {}, 2\n"
        "        while d * d <= rem:\n"
        "            if rem % d == 0:\n"
        "                c = 0\n"
        "                while rem % d == 0:\n"
        "                    rem //= d\n"
        "                    c += 1\n"
        "                pd[d] = c\n"
        "                all_p.add(d)\n"
        "            d += 1 if d == 2 else 2\n"
        "        if rem > 1:\n"
        "            pd[rem] = pd.get(rem, 0) + 1\n"
        "            all_p.add(rem)\n"
        "        p_dicts.append(pd)\n"
        "    loss = sum(math.log(float(q_rk) / sum(float(p) ** (-lam * float(pd.get(p, 0))) for pd in p_dicts)) for p in sorted(all_p))\n"
        "    mw = 0\n"
        "    for pd in p_dicts:\n"
        "        for pv in pd.values():\n"
        "            if pv > mw:\n"
        "                mw = pv\n"
        "    is_uni = (rows == cols == q_rk and all(x == 1 for x in diag))\n"
        "    route = 'EXACT_UNIMODULAR_INT' if is_uni else ('HENSEL_WITT_LIFT' if mw > 0 else 'FLOAT_DIRECT')\n"
        "    return {'smith_factors': diag, 'is_unimodular': is_uni, 'max_witt_depth': mw, 'adelic_loss': round(loss, 8), 'route': route}\n"
    )
    sample_in = {"int_matrix": [[1, 0, 0], [0, 3, 0], [0, 0, 27]], "lam": 1.0}
    sample_out = {
        "smith_factors": [1, 3, 27],
        "is_unimodular": False,
        "max_witt_depth": 3,
        "adelic_loss": round(smith_spectral_profile([[1, 0, 0], [0, 3, 0], [0, 0, 27]], scales=(1.0,))["scale_curve"]["1.0"]["lhs"], 8),
        "route": "HENSEL_WITT_LIFT",
    }
    cap = rt.register_seed_primitive(
        family="adelic_smith_route",
        kind=WorkflowKind.MATH_CALCULATION,
        code_source=snf_seed_code,
        contract=ValidityContract(family="adelic_smith_route", required_keys=("int_matrix", "lam"), numeric_bounds={"lam": (1e-6, 1e6)}),
        sample_in=sample_in,
        sample_out=sample_out,
        discovery_engine="prime.plato.smith_spectral_profile",
    )
    assert cap.provenance.origin_class == GeneOriginClass.INHERITED_SEED_PRIMITIVE
    assert cap.provenance.schema_key_hint_free is False

    # Unseen held-out integer matrix executes locally at 0 frontier tokens with explicit seed provenance!
    r2 = rt.run_everyday_task(
        family="adelic_smith_route",
        kind=WorkflowKind.MATH_CALCULATION,
        payload={"int_matrix": [[1, 0, 0], [0, 5, 0], [0, 0, 25]], "lam": 1.0},
    )
    assert r2.route == "BANK1_CAPABILITY"
    assert r2.cost_basis == "ZERO_LOCAL"
    assert r2.tokens_charged == 0
    assert r2.output["smith_factors"] == [1, 5, 25]
    assert r2.output["max_witt_depth"] == 2
    assert r2.output["route"] == "HENSEL_WITT_LIFT"


def test_06_dual_run_receipt_bit_identical_zero_nulls_and_guardrails() -> None:
    out = evaluate_adelic_economics_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    g = out["epistemic_guardrails"]
    assert g["p_vs_np_claim"] == "NONE"
    assert g["coherence_equals_truth"] is False
    assert g["local_zero_tensor_cost_implies_zero_physical_cost"] is False
    assert g["wire_upper_bound_is_universal_lower_bound"] is False
    assert g["family385_unformalized_theorems_in_bank2"] is True

    rp = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "plato_adelic_economics_receipt.json"
    )
    if rp.exists():
        committed = json.loads(rp.read_text(encoding="utf-8"))
        assert committed["science_sha256"] == out["science_sha256"]


def test_07_direct_router_call_smoke() -> None:
    res = route_adelic_information_cost_policy(int_matrix=[[1, 0], [0, 9]], query_horizon=10)
    assert res["route"] == "HENSEL_WITT_MULTIRESOLUTION_SOLVE"
    assert res["witt_levels_allocated"] == 2
