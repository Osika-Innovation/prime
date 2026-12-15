"""Tests for Project Plato Heterogeneous Multi-Modulus Dimensional Geometry."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import pytest

from prime.plato import (
    DimensionalModulusLadder,
    GridCellRNSAddressBook,
    MixedRadixFactorChart,
    evaluate_multi_modulus_dimensional_study,
    factor_coprime_prime_powers,
)


def test_01_dimensional_369_ladder_fiber_product_and_non_uniqueness() -> None:
    ladder = DimensionalModulusLadder((3, 6, 9))
    assert ladder.joint_period() == 18
    assert ladder.base1_collapse(17) == 0

    split = ladder.verify_split_vs_nonsplit_structure()
    assert split["split_z6_is_z2_x_z3"] is True
    assert split["z9_units_iso_z6"] is True
    assert split["homomorphic_splitting_sections_from_base"]["Z/3Z_to_Z/9Z"] == 0
    assert split["fiber_product_cardinality"] == 18
    assert split["blind_fiber_count_on_lcm"] == 1
    assert split["blind_fiber_on_double_lcm"] == [0, 18]
    assert split["blind_fiber_bits_on_double_lcm"] == 1.0

    ping = ladder.audit_standing_wave_collapse()
    assert ping["unique_base1_peak_mod_lcm"] is True
    assert ping["origin_amplitude"] == 1.0
    assert ping["spectral_gap"] > 0.3
    assert ping["per_dim_zero_sum_equilibrium"] is True

    # Non-uniqueness controls: (5, 10, 25) and coprime (3, 4, 5) also collapse uniquely mod lcm
    c1 = DimensionalModulusLadder((5, 10, 25)).audit_standing_wave_collapse()
    c2 = DimensionalModulusLadder((3, 4, 5)).audit_standing_wave_collapse()
    assert c1["unique_base1_peak_mod_lcm"] is True and c1["joint_lcm_period"] == 50
    assert c2["unique_base1_peak_mod_lcm"] is True and c2["joint_lcm_period"] == 60


def test_02_kernel_gated_observer_recall_and_honest_blind_spot() -> None:
    out = evaluate_multi_modulus_dimensional_study(write_receipt=False)["science"][
        "exp2_kernel_gated_quiet_observer"
    ]
    assert out["active_event_recall"] == 1.0
    assert out["eval_reduction_fraction"] > 0.50

    neg = out["intra_kernel_negative_control"]
    assert neg["total_spine_hops"] == 60
    assert neg["mod3_coarse_only_caught"] == 0
    assert neg["mod6_planar_caught"] == 20  # 9 == 3 (mod 6), so mod 6 misses (3,9) and (0,6)
    assert neg["mod9_volumetric_caught"] == 60


def test_03_mixed_radix_good_thomas_beats_zero_padded_radix2_on_18_36_60_360() -> None:
    assert factor_coprime_prime_powers(18) == [2, 9]
    assert factor_coprime_prime_powers(36) == [4, 9]
    assert factor_coprime_prime_powers(60) == [3, 4, 5]
    assert factor_coprime_prime_powers(360) == [5, 8, 9]

    exp3 = evaluate_multi_modulus_dimensional_study(write_receipt=False)["science"][
        "exp3_mixed_radix_spectral_compilation"
    ]
    assert exp3["crt_exact_on_all_5_periods"] is True
    assert exp3["mixed_periods_won_by_crt"] == 4

    by_n = {row["period_N"]: row for row in exp3["periods"]}
    assert by_n[32]["winner"] == "RADIX2_AND_CRT_EQUIVALENT"
    assert by_n[32]["radix2_zeropad_t1000_max_err"] < 1e-11
    for n in (18, 36, 60, 360):
        assert by_n[n]["winner"] == "MIXED_MODULUS_CRT_WITT"
        assert by_n[n]["crt_t1000_max_err"] < 1e-11
        assert by_n[n]["radix2_zeropad_t1000_max_err"] > 0.1
    assert by_n[360]["crt_vs_dense_speedup"] > 16.0


def test_04_grid_cell_rns_zero_collisions_and_100pct_error_repair() -> None:
    exp4 = evaluate_multi_modulus_dimensional_study(write_receipt=False)["science"][
        "exp4_grid_cell_rns_memory"
    ]
    assert exp4["single_mod9_unique_slots"] == 9
    assert exp4["single_mod9_collision_rate"] == 0.982
    assert exp4["ladder_369_lcm18_unique_slots"] == 18
    assert exp4["ladder_369_collision_rate"] == 0.964

    rns_d2 = exp4["rns_d2_single_check_11_control"]
    assert rns_d2["corruptions_detected"] == 200
    assert rns_d2["exact_repairs"] < 200  # d_min = 2 detects 100%, cannot always localize

    rns_metrics = exp4["rns_5_7_8_9_plus_11_13"]
    assert rns_metrics["capacity"] == 2520
    assert rns_metrics["unique_slots_observed"] == 500
    assert rns_metrics["collision_rate"] == 0.0
    assert rns_metrics["bytes_per_key"] == 6
    assert rns_metrics["total_phase_bins"] == 53
    assert rns_metrics["corruptions_detected"] == 200
    assert rns_metrics["exact_repairs"] == 200
    assert rns_metrics["repair_accuracy"] == 1.0


def _assert_cross_blas_science_match(expected: Any, actual: Any, path: str = "science") -> None:
    assert type(expected) is type(actual), f"{path}: type mismatch {type(expected)} vs {type(actual)}"
    if isinstance(expected, dict):
        assert set(expected.keys()) == set(actual.keys()), f"{path}: key mismatch"
        for k in expected:
            _assert_cross_blas_science_match(expected[k], actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), f"{path}: len mismatch"
        for i, (e_i, a_i) in enumerate(zip(expected, actual)):
            _assert_cross_blas_science_match(e_i, a_i, f"{path}[{i}]")
    elif isinstance(expected, float):
        leaf = path.rsplit(".", 1)[-1]
        if leaf == "crt_t1000_max_err" and expected < 1e-11:
            assert actual < 1e-11, f"{path}: expected machine-epsilon <1e-11, got {actual}"
        else:
            assert math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-12), (
                f"{path}: float mismatch {expected} vs {actual}"
            )
    else:
        assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_05_dual_run_receipt_bit_identical_zero_nulls_and_guardrails() -> None:
    out = evaluate_multi_modulus_dimensional_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    g = out["science"]["epistemic_guardrails"]
    assert g["mod9_uniquely_fundamental"] is False
    assert g["single_modulus_universal"] is False
    assert g["heterogeneous_multi_modulus_wins_on_mixed_periods"] is True
    assert g["p_vs_np_claim"] == "NONE"
    assert g["coherence_equals_truth"] is False

    receipt_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "receipts"
        / "plato_multi_modulus_dimensional_receipt.json"
    )
    if receipt_path.exists():
        committed = json.loads(receipt_path.read_text(encoding="utf-8"))
        committed_sha = hashlib.sha256(
            json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert committed["science_sha256"] == committed_sha
        _assert_cross_blas_science_match(committed["science"], out["science"])
        if sys.platform == "darwin" and platform.machine() == "arm64":
            assert committed["science_sha256"] == out["science_sha256"]


def test_06_chart_validation_errors() -> None:
    with pytest.raises(ValueError):
        DimensionalModulusLadder((1, 3))
    with pytest.raises(ValueError):
        MixedRadixFactorChart(1)
    with pytest.raises(ValueError):
        GridCellRNSAddressBook(data_moduli=(3, 6, 9))
