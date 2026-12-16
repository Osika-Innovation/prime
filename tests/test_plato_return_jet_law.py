"""Tests for PROJECT PLATO — Return-Jet Law: Periodicity & Infinite Non-Repetition."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

from prime.plato import (
    CAT_A,
    EXPECTED_B_12,
    FIB_F,
    RETURN_JET_BRIDGE,
    benchmark_aperiodic_exploration,
    compute_return_jet_tower,
    discover_crack_scale_from_return_defect,
    evaluate_return_jet_law_study,
    run_free_will_return_law_discovery,
    verify_fibonacci_arnold_jet_law,
    verify_periodic_core_non_destructive_expansion,
)


def test_01_fibonacci_arnold_return_jet_identities_and_multi_prime_towers() -> None:
    res = verify_fibonacci_arnold_jet_law()
    ex = res["exact_identities"]
    assert ex["F2_equals_Arnold_Cat"] is True
    assert ex["F4_equals_negI_plus_3F2"] is True
    assert ex["F12_equals_negI_plus_9B_exact"] is True
    assert ex["B_equals_F2_mod3"] is True
    assert ex["F12_mod9_equals_negI"] is True
    assert ex["F24_mod9_equals_I"] is True
    assert ex["J2_24_equals_F2_mod3"] is True
    assert ex["B_matrix"] == EXPECTED_B_12

    rec = res["reciprocal_two_cats_cancellation"]
    assert rec["B_plus_Bprime_equals_9BBprime_equals_36I"] is True
    assert rec["mod81_annihilation"] is True

    for p_key, expected_periods in (("p3", [8, 24, 72, 216]), ("p5", [20, 100, 500]), ("p7", [16, 112, 784])):
        tw = res["prime_towers"][p_key]
        assert tw["geometric_period_tower"] == expected_periods
        assert tw["all_jets_constant_mod_p"] is True
        assert tw["all_traces_zero_mod_p"] is True

    # Verify CAT_A also has F^2 = CAT_A return jet structure mod 3 (period 4 -> 12 -> 36)
    cat_t = compute_return_jet_tower(CAT_A, 3, max_level=3)
    assert cat_t["geometric_period_tower"] == [4, 12, 36]
    assert cat_t["all_jets_constant_mod_p"] is True


def test_02_return_defect_scale_discovery_and_zero_forgetting_core() -> None:
    exp = verify_periodic_core_non_destructive_expansion()
    cs = exp["crack_scales"]
    assert cs["F8_p3"]["k_crack_discovered"] == 2 and cs["F8_p3"]["formula_matches"] is True
    assert cs["F24_p3"]["k_crack_discovered"] == 3 and cs["F24_p3"]["formula_matches"] is True
    assert cs["F20_p5"]["k_crack_discovered"] == 2 and cs["F20_p5"]["formula_matches"] is True
    # Wall-Sun-Sun / Wieferich mock skips k=2 cleanly and cracks at k=3 (mod 27)
    assert cs["wieferich_skip_p3"]["k_crack_discovered"] == 3 and cs["wieferich_skip_p3"]["formula_matches"] is True

    assert exp["canonical_projection_mismatches"] == 0
    assert exp["zero_forgetting_core_preserved"] is True
    assert exp["orbit_periods_observed"] == {"mod_3": 8, "mod_9": 24, "mod_27": 72}

    # Direct check on (A_cat)^12 at p=3 -> F^24 => cracks at k=3 (mod 27)
    cat12 = discover_crack_scale_from_return_defect(FIB_F, 24, 3)
    assert cat12["modulus_cracked"] == 27


def test_03_equal_budget_1d_and_2d_exploration_benchmark() -> None:
    bm = benchmark_aperiodic_exploration()
    assert bm["golden_1d_beats_rational_and_random"] is True
    assert bm["naive_2d_golden_collapses_on_x_plus_y_eq_1"] is True
    assert bm["r2_plastic_and_halton_win_2d"] is True

    # Golden angle in 1D has Three-Distance gap ratio <= phi^2 ~ 2.618 (lower than silver, Halton, random & rational)
    assert bm["results_1d"]["GOLDEN_ANGLE"]["gap_ratio"] < 2.65
    assert bm["results_1d"]["GOLDEN_ANGLE"]["gap_ratio"] < bm["results_1d"]["SILVER_SQRT2"]["gap_ratio"]
    assert bm["results_1d"]["RATIONAL_7_24"]["gap_ratio"] > 1000.0


def test_04_free_will_autonomous_discovery_of_return_defect_recurrence() -> None:
    fw = run_free_will_return_law_discovery()
    assert fw["discovered_and_promoted"] is True
    assert fw["origin_class"] == "AUTONOMOUS_BLIND_DISCOVERY"
    assert fw["discovery_engine"] == "prime.free_will:blind_hankel_kitamasa_order2"
    assert fw["schema_key_hint_free"] is True
    assert fw["frontier_tokens_charged"] == 0
    assert fw["unseen_steps_6_to_8_exact"] is True


def test_05_bridge_and_dual_run_receipt() -> None:
    assert "FONTAINE_JETS_AND_WITT" in RETURN_JET_BRIDGE
    assert "LEVIN_HOMEOSTASIS_REMAPPING" in RETURN_JET_BRIDGE

    out = evaluate_return_jet_law_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    assert out["science"]["epistemic_guardrails"]["p_vs_np_claim"] == "NONE"
    assert out["science"]["epistemic_guardrails"]["mod9_is_uniquely_fundamental"] is False
    assert out["science"]["epistemic_guardrails"]["naive_2d_golden_beats_halton"] is False

    rp = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "plato_return_jet_law_receipt.json"
    if rp.exists():
        committed = json.loads(rp.read_text(encoding="utf-8"))
        committed_sha = hashlib.sha256(
            json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert committed["science_sha256"] == committed_sha
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert committed["science_sha256"] == out["science_sha256"]
