"""Tests for PROJECT TELOS — Temporal Pincer, Recursive Milestones & Predictive Compression."""

from __future__ import annotations

import json
import hashlib
import platform
from pathlib import Path

from prime.telos import (
    BehavioralReturnJetMonitor,
    DualQuotientSessionCompressor,
    MilestoneHierarchy,
    RefinementDiagnosis,
    TaskGraph,
    TaskNode,
    TemporalPincerPlanner,
    benchmark_seam_schedulers,
    evaluate_project_telos_study,
    run_prime_self_subject_experiment,
    run_telos_7arm_laboratory,
)


def test_01_pincer_core_and_5_refinement_diagnoses() -> None:
    planner = TemporalPincerPlanner()
    hier = MilestoneHierarchy(
        projection_map={"S1": "CAP_A", "S2": "CAP_A"},
        level_by_node={"S1": "MILESTONES", "S2": "MILESTONES"},
    )
    g_ok = TaskGraph([TaskNode("R", ()), TaskNode("S1", ("R",)), TaskNode("G", ("S1",))])
    tr_ok = planner.solve_pincer(g_ok, present_done=frozenset(["R"]), goal_nodes=frozenset(["G"]))
    assert tr_ok.goal_reached is True
    assert hier.diagnose(prev_coarse_goal=("CAP_A",), new_coarse_goal=("CAP_A",), trace=tr_ok)["diagnosis"] == RefinementDiagnosis.REFINE_VALID_PLAN.value
    assert hier.diagnose(prev_coarse_goal=("CAP_A",), new_coarse_goal=("CAP_B",), trace=tr_ok)["diagnosis"] == RefinementDiagnosis.GOAL_CHANGE.value
    assert hier.diagnose(prev_coarse_goal=("CAP_A",), new_coarse_goal=("CAP_A",), trace=tr_ok, missing_skill="FAST_F")["diagnosis"] == RefinementDiagnosis.DISCOVER_MISSING_CAPABILITY.value
    assert hier.diagnose(prev_coarse_goal=("CAP_A",), new_coarse_goal=("CAP_A",), trace=tr_ok, cocycle_obstruction=True)["diagnosis"] == RefinementDiagnosis.REPRESENTATIONAL_OBSTRUCTION.value

    g_bad = TaskGraph([TaskNode("R", ()), TaskNode("X", ("R",), available=False), TaskNode("G", ("X",))])
    tr_bad = planner.solve_pincer(g_bad, present_done=frozenset(["R"]), goal_nodes=frozenset(["G"]))
    assert tr_bad.goal_reached is False
    assert hier.diagnose(prev_coarse_goal=("CAP_A",), new_coarse_goal=("CAP_A",), trace=tr_bad)["diagnosis"] == RefinementDiagnosis.CORRECT_INVALID_PLAN.value


def test_02_behavioral_return_jet_monitor() -> None:
    out = evaluate_project_telos_study(write_receipt=False)
    jets = out["science"]["behavioral_return_jets"]
    assert jets["coherence_separates_drift_from_noise"] is True
    assert jets["structural_drift"]["regime"] == "STRUCTURAL_RECURRING_DRIFT"
    assert jets["stochastic_noise"]["regime"] == "ACCIDENTAL_STOCHASTIC_NOISE"
    assert jets["structural_drift"]["quantized_k_crack"] >= 1
    assert jets["structural_drift"]["arithmetic_trace_conservation_assumed"] is False


def test_03_moving_seam_and_dual_quotient_compression() -> None:
    bm = benchmark_seam_schedulers()
    assert bm["naive_golden_misses_off_diagonal"] is True
    assert bm["pq_trapped_on_decoy"] is True
    assert bm["hybrid_wins_or_ties_best_goal_progress"] is True
    assert bm["holonomy_defect_near_target"] > 0.0

    past = DualQuotientSessionCompressor.compress_past_epsilon_machine()
    assert past["epsilon_causal_states"] < past["raw_distinct_histories"]
    assert past["compression_ratio"] > 1.5
    assert past["future_behavior_beats_raw_history_recall"] is True

    fut = DualQuotientSessionCompressor.compress_future_intact_action_law()
    assert fut["invertible_direct_or_guarded_success"] >= 8
    assert fut["irreversible_wall_detected"] is True

    viva = DualQuotientSessionCompressor.coordinate_with_viva_and_shannon_bound()
    assert viva["viva_phase_roundtrip_err"] < 1e-12
    assert viva["move_word_preserved"] is True
    assert viva["shannon_entropy_lower_bound_enforced"] is True


def test_04_7arm_lab_and_self_subject_experiment() -> None:
    lab = run_telos_7arm_laboratory()
    assert lab["s1_pincer_beats_forward_on_ops_and_states"] is True
    assert lab["s2_negative_control_no_pincer_speedup_on_chain"] is True
    assert lab["s5_adaptive_remap_resolves_cycle_where_static_fails"] is True
    assert lab["s8_frozen_roadmap_solved"] is True

    self_exp = run_prime_self_subject_experiment()
    assert self_exp["beats_majority_baseline"] is True
    assert self_exp["theseus_autonomous_skill_compiled"] is True
    assert self_exp["theseus_origin_class"] == "AUTONOMOUS_BLIND_DISCOVERY"
    assert self_exp["circular_self_report_prevented"] is True


def test_05_dual_run_receipt_and_guardrails() -> None:
    out = evaluate_project_telos_study(write_receipt=False)
    assert out["dual_run_bit_identical"] is True
    assert out["json_null_count"] == 0
    g = out["science"]["epistemic_guardrails"]
    assert g["p_vs_np_claim"] == "NONE"
    assert g["coherence_equals_truth"] is False
    assert g["retrocausal_oracle_used"] is False
    assert g["semantic_zero_forgetting_from_modular_projection_alone"] is False

    rp = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "project_telos_receipt.json"
    if rp.exists():
        committed = json.loads(rp.read_text(encoding="utf-8"))
        committed_sha = hashlib.sha256(
            json.dumps(committed["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert committed["science_sha256"] == committed_sha
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert committed["science_sha256"] == out["science_sha256"]
