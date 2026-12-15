"""Tests for CURVE Ward Concept-Energy merge gating & DESCENT_GLUING inside AdaptiveResolutionMemory."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from prime.theseus.adaptive_memory import AdaptiveMemoryConfig, AdaptiveResolutionMemory


def _fmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,jk->ik", a, b)


def test_ward_concept_energy_allows_lossless_and_tracks_energy(tmp_path: Path) -> None:
    mem = AdaptiveResolutionMemory(tmp_path / "ward_lossless.sqlite")
    mem.remember("Routine status check alpha node online.")
    mem.remember("Routine status check alpha node online.")
    metrics = mem.semantic_geometry_metrics()
    assert metrics["prototype_count"] == 1
    assert metrics["ward_merge_refusals"] == 0
    assert metrics["total_concept_energy_absorbed"] == 0.0


def test_ward_concept_energy_gate_refuses_lossy_merge_and_preserves_distinct_slots(tmp_path: Path) -> None:
    cfg = AdaptiveMemoryConfig(
        semantic_slots=8,
        merge_cosine_threshold=0.50,
        max_ward_concept_energy=0.05,
    )
    mem = AdaptiveResolutionMemory(tmp_path / "ward_refusal.sqlite", cfg=cfg)
    mem.remember("Routine status check alpha node online nominal check green", entity_key="node_status")
    mem.remember("Routine status check alpha node online anomaly fault red", entity_key="node_status")
    metrics = mem.semantic_geometry_metrics()
    assert metrics["ward_merge_refusals"] >= 1
    assert metrics["prototype_count"] == 2
    assert metrics["total_concept_energy_absorbed"] == 0.0


def test_reconcile_local_charts_glues_flat_overlap_and_refuses_mobius_cocycle(tmp_path: Path) -> None:
    mem = AdaptiveResolutionMemory(tmp_path / "descent_gluing.sqlite")
    m_true = np.array(
        [
            [0.80, 0.15, 0.00, 0.00, 0.00],
            [-0.15, 0.80, 0.12, 0.00, 0.00],
            [0.00, -0.12, 0.75, 0.10, 0.00],
            [0.00, 0.00, -0.10, 0.75, 0.18],
            [0.00, 0.00, 0.00, -0.18, 0.70],
        ],
        dtype=np.float64,
    )
    d1_loc = np.diag([1.5, -1.25, 1.0])
    patches = [
        {"coords": (0, 1, 2), "op": m_true[np.ix_([0, 1, 2], [0, 1, 2])]},
        {"coords": (1, 2, 3), "op": _fmm(np.linalg.inv(d1_loc), _fmm(m_true[np.ix_([1, 2, 3], [1, 2, 3])], d1_loc))},
        {"coords": (2, 3, 4), "op": m_true[np.ix_([2, 3, 4], [2, 3, 4])]},
    ]
    flat_t = {
        (0, 1): np.diag([1.5, -1.25]),
        (1, 2): np.diag([-0.8, 1.0]),
        (0, 2): np.array([[1.0]], dtype=np.float64),
    }
    res_flat = mem.reconcile_local_charts(patches, flat_t)
    assert res_flat["glued"] is True
    assert res_flat["dims_saved_vs_direct_sum"] == 4
    assert res_flat["max_local_chart_err"] < 1e-12

    twisted_t = {
        (0, 1): np.diag([1.5, -1.25]),
        (1, 2): np.diag([-0.8, 1.0]),
        (0, 2): np.array([[-1.0]], dtype=np.float64),
    }
    res_twist = mem.reconcile_local_charts(patches, twisted_t)
    assert res_twist["glued"] is False
    assert res_twist["obstruction"] == "NONTRIVIAL_H1_COCYCLE_OBSTRUCTION"
    assert res_twist["cracked_seam_min_bits"]["total_min_seam_bits"] >= 1

    metrics = mem.semantic_geometry_metrics()
    assert metrics["descent_glues_succeeded"] == 1
    assert metrics["descent_glues_refused"] == 1


def test_adaptive_memory_import_is_acyclic_with_plato(tmp_path: Path) -> None:
    import prime.plato.adaptive_language as adaptive_language

    mem = AdaptiveResolutionMemory(tmp_path / "acyclic.sqlite")
    assert hasattr(adaptive_language, "glue_overlapping_charts")
    assert hasattr(adaptive_language, "sgf_merge_concept_energy")
    assert mem.semantic_geometry_metrics()["descent_glues_succeeded"] == 0
