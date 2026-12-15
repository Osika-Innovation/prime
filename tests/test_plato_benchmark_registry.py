#!/usr/bin/env python3
"""Canonical PRIME Project Unravel — Immutable Graph Benchmark Registry Suite (6 strict tests)."""

from __future__ import annotations

import json
from pathlib import Path

from prime.plato import (
    CANONICAL_GRAPH_REGISTRY,
    assert_canonical_graph,
    solve_kcol_exact,
    verify_registry_live,
)
from prime.plato.benchmark_registry import canonical_edges, compute_graph_invariants
from prime.plato.geometry_compiler import bipartite_4reg_12v_edges, chvatal_12v_edges

PRIME_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = PRIME_ROOT / "docs" / "receipts" / "canonical_graph_benchmark_registry.json"


def test_01_registry_has_all_eight_graphs_and_live_verification_matches() -> None:
    assert len(CANONICAL_GRAPH_REGISTRY) == 8
    r = verify_registry_live()
    assert r["dual_run_bit_identical"] is True
    assert r["json_null_count"] == 0
    s = r["science"]
    assert s["entry_count"] == 8
    assert s["quarantined_count"] == 1
    assert s["cospectral_srg_pair_equal_traces"] is True


def test_02_genuine_chvatal_vs_quarantined_mock_exact_counts() -> None:
    chv = CANONICAL_GRAPH_REGISTRY["Chvatal_12v"]
    assert solve_kcol_exact(chv.n, chv.edges, 3, count_all=True)["count"] == 0
    assert solve_kcol_exact(chv.n, chv.edges, 4, count_all=True)["count"] == 18024
    inv_c = compute_graph_invariants(chv.n, chv.edges)
    assert (inv_c["tr_A4"], inv_c["tr_A5"], inv_c["lambda_min"]) == (472, 440, -3.0)

    mock = CANONICAL_GRAPH_REGISTRY["QUARANTINED_MockChvatal_3Col_12v"]
    assert mock.quarantined is True
    c3 = solve_kcol_exact(mock.n, mock.edges, 3, count_all=True)
    assert c3["sat"] is True and c3["count"] == 96
    inv_m = compute_graph_invariants(mock.n, mock.edges)
    assert (inv_m["tr_A4"], inv_m["tr_A5"]) == (488, 320)


def test_03_assert_canonical_graph_blocks_quarantined_mock() -> None:
    mock = CANONICAL_GRAPH_REGISTRY["QUARANTINED_MockChvatal_3Col_12v"]
    try:
        assert_canonical_graph("Chvatal_12v", mock.n, mock.edges)
        raise AssertionError("Expected ValueError for quarantined mock!")
    except ValueError as exc:
        assert "Quarantined" in str(exc)


def test_04_geometry_compiler_chvatal_and_bipartite_are_canonical() -> None:
    inv_c = assert_canonical_graph("Chvatal_12v", 12, chvatal_12v_edges())
    inv_b = assert_canonical_graph("Bipartite4Reg_12v", 12, bipartite_4reg_12v_edges())
    assert (inv_c["tr_A4"], inv_c["tr_A5"]) == (472, 440)
    assert (inv_b["tr_A4"], inv_b["tr_A5"]) == (552, 0)
    assert len(canonical_edges(chvatal_12v_edges())) == 24


def test_05_cospectral_srg16_and_mycielski_controls() -> None:
    r = verify_registry_live()["science"]["entries"]
    assert r["Rook4x4_SRG16"]["edge_sha256"] != r["Shrikhande_SRG16"]["edge_sha256"]
    assert r["Rook4x4_SRG16"]["tr_A4"] == r["Shrikhande_SRG16"]["tr_A4"] == 1536
    assert r["Grotzsch_11v_M4"]["3col_sat"] is False
    assert r["Mycielski_23v_M5"]["3col_sat"] is False
    assert r["Petersen_10v"]["3col_sat"] is True


def test_06_receipt_exists_and_matches_live_sha256() -> None:
    assert RECEIPT_PATH.exists()
    disk = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    live = verify_registry_live()
    assert disk["science_sha256"] == live["science_sha256"]
    assert disk["json_null_count"] == 0
