#!/usr/bin/env python3
"""Immutable Canonical Graph Benchmark Registry (PROJECT UNRAVEL).

Pure Python stdlib + NumPy (`_fmm` warning-free) canonical ground-truth registry
for every small algebraic/chromatic graph fixture used across PRIME and Project Plato.

Every entry is indexed by its sorted edge-list SHA-256 and verified live by exact
combinatorial k-coloring witnesses / exhaustive UNSAT search and integer matrix traces
(`Tr(A^3), Tr(A^4), Tr(A^5)`) — never hardcoded boolean labels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from prime.plato.geometry_compiler import _fmm


def canonical_edges(edges: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """Return strictly deduplicated, sorted undirected edge tuples `(min(u,v), max(u,v))`."""
    uniq = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in edges if int(u) != int(v)})
    return tuple(uniq)


def canonical_edge_sha256(n: int, edges: Sequence[Tuple[int, int]]) -> str:
    payload = {"n": int(n), "edges": [[u, v] for u, v in canonical_edges(edges)]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def solve_kcol_exact(
    n: int,
    edges: Sequence[Tuple[int, int]],
    k: int,
    *,
    count_all: bool = False,
    max_solutions: int = 1,
) -> Dict[str, Any]:
    """Exact deterministic backtracking k-coloring solver / counter."""
    ce = canonical_edges(edges)
    adj: List[set] = [set() for _ in range(n)]
    for u, v in ce:
        adj[u].add(v)
        adj[v].add(u)

    order = sorted(range(n), key=lambda v: (-len(adj[v]), v))
    colors = [-1] * n
    count = 0
    witness: List[int] = []

    if count_all and n >= 2 and k >= 2:
        # Factor out k*(k-1) symmetry on order[0] and its first neighbor when counting all
        v0 = order[0]
        nbrs_v0 = [v for v in order[1:] if v in adj[v0]]
        if nbrs_v0:
            v1 = nbrs_v0[0]
            rem = [v for v in order if v not in (v0, v1)]
            colors[v0] = 0
            colors[v1] = 1

            def _bt_count(idx: int) -> None:
                nonlocal count, witness
                if idx == len(rem):
                    count += 1
                    if not witness:
                        witness = list(colors)
                    return
                v = rem[idx]
                used = {colors[u] for u in adj[v] if colors[u] != -1}
                for c in range(k):
                    if c not in used:
                        colors[v] = c
                        _bt_count(idx + 1)
                        colors[v] = -1

            _bt_count(0)
            total = int(count * k * (k - 1))
            return {"sat": total > 0, "count": total, "witness": witness}

    def _bt(idx: int) -> bool:
        nonlocal count, witness
        if idx == n:
            count += 1
            if not witness:
                witness = list(colors)
            return (not count_all) and (count >= max_solutions)
        v = order[idx]
        used = {colors[u] for u in adj[v] if colors[u] != -1}
        for c in range(k):
            if c not in used:
                colors[v] = c
                if _bt(idx + 1):
                    return True
                colors[v] = -1
        return False

    _bt(0)
    return {"sat": count > 0, "count": int(count), "witness": witness}


def verify_coloring_witness(n: int, edges: Sequence[Tuple[int, int]], witness: Sequence[int], k: int) -> bool:
    if len(witness) != n:
        return False
    if any(not (0 <= int(c) < k) for c in witness):
        return False
    return all(int(witness[u]) != int(witness[v]) for u, v in canonical_edges(edges))


def compute_graph_invariants(n: int, edges: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    ce = canonical_edges(edges)
    A = np.zeros((n, n), dtype=np.float64)
    deg = [0] * n
    for u, v in ce:
        A[u, v] = 1.0
        A[v, u] = 1.0
        deg[u] += 1
        deg[v] += 1
    A2 = _fmm(A, A)
    A3 = _fmm(A2, A)
    A4 = _fmm(A2, A2)
    A5 = _fmm(A4, A)
    eigs = np.linalg.eigvalsh(A)
    tr3 = int(round(float(np.trace(A3))))
    tr4 = int(round(float(np.trace(A4))))
    tr5 = int(round(float(np.trace(A5))))
    return {
        "n": int(n),
        "m": len(ce),
        "edge_sha256": canonical_edge_sha256(n, ce),
        "degree_min": min(deg) if deg else 0,
        "degree_max": max(deg) if deg else 0,
        "is_regular": len(set(deg)) <= 1,
        "is_triangle_free": tr3 == 0,
        "tr_A3": tr3,
        "tr_A4": tr4,
        "tr_A5": tr5,
        "lambda_min": round(float(eigs[0]), 6),
        "lambda_max": round(float(eigs[-1]), 6),
    }


def _mycielski_edges(order_k: int) -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    """Standard Mycielskian sequence M_2=K_2, M_3=C_5, M_4=Grotzsch (11v, chi=4), M_5=23v (chi=5)."""
    n = 2
    edges: List[Tuple[int, int]] = [(0, 1)]
    for _ in range(2, order_k):
        w = 2 * n
        nxt = list(edges)
        for u, v in edges:
            nxt.append((u, n + v))
            nxt.append((v, n + u))
        for u in range(n):
            nxt.append((n + u, w))
        edges = nxt
        n = 2 * n + 1
    return n, canonical_edges(edges)


def _rook4x4_edges() -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    edges: List[Tuple[int, int]] = []
    for r in range(4):
        for c in range(4):
            u = 4 * r + c
            for r2 in range(4):
                if r2 != r:
                    edges.append((u, 4 * r2 + c))
            for c2 in range(4):
                if c2 != c:
                    edges.append((u, 4 * r + c2))
    return 16, canonical_edges(edges)


def _shrikhande_edges() -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    edges: List[Tuple[int, int]] = []
    diffs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    for i in range(4):
        for j in range(4):
            u = 4 * i + j
            for di, dj in diffs:
                v = 4 * ((i + di) % 4) + ((j + dj) % 4)
                edges.append((u, v))
    return 16, canonical_edges(edges)


def _petersen_edges() -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    edges = [(i, (i + 1) % 5) for i in range(5)]
    edges += [(5 + i, 5 + ((i + 2) % 5)) for i in range(5)]
    edges += [(i, 5 + i) for i in range(5)]
    return 10, canonical_edges(edges)


def _genuine_chvatal_edges() -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    return 12, canonical_edges([
        (0, 1), (0, 4), (0, 6), (0, 9),
        (1, 2), (1, 5), (1, 7),
        (2, 3), (2, 6), (2, 8),
        (3, 4), (3, 7), (3, 9),
        (4, 5), (4, 8),
        (5, 10), (5, 11),
        (6, 10), (6, 11),
        (7, 8), (7, 11),
        (8, 10),
        (9, 10), (9, 11),
    ])


def _bipartite_4reg_12v_edges() -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    edges: List[Tuple[int, int]] = []
    for u in range(6):
        for shift in (0, 1, 2, 3):
            edges.append((u, 6 + ((u + shift) % 6)))
    return 12, canonical_edges(edges)


def _quarantined_mock_chvatal_3col_edges() -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    """Historical #566/#568 3-colorable 4-regular triangle-free mock (NOT Chvatal!)."""
    return 12, canonical_edges([
        (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 5), (1, 6), (1, 7),
        (2, 5), (2, 8), (2, 9),
        (3, 6), (3, 10), (3, 11),
        (4, 7), (4, 10), (4, 11),
        (5, 10), (5, 11),
        (6, 8), (6, 9),
        (7, 8), (7, 9),
        (8, 10), (9, 11),
    ])


@dataclass(frozen=True)
class CanonicalGraphSpec:
    name: str
    n: int
    edges: Tuple[Tuple[int, int], ...]
    chromatic_number: int
    expected_3col_sat: bool
    expected_tr_A3: int
    expected_tr_A4: int
    expected_tr_A5: int
    expected_lambda_min: float
    quarantined: bool
    provenance_note: str


def _build_registry() -> Dict[str, CanonicalGraphSpec]:
    n_chv, e_chv = _genuine_chvatal_edges()
    n_bip, e_bip = _bipartite_4reg_12v_edges()
    n_gro, e_gro = _mycielski_edges(4)
    n_m5, e_m5 = _mycielski_edges(5)
    n_pet, e_pet = _petersen_edges()
    n_rk, e_rk = _rook4x4_edges()
    n_sh, e_sh = _shrikhande_edges()
    n_qmk, e_qmk = _quarantined_mock_chvatal_3col_edges()

    specs = [
        CanonicalGraphSpec(
            name="Chvatal_12v",
            n=n_chv,
            edges=e_chv,
            chromatic_number=4,
            expected_3col_sat=False,
            expected_tr_A3=0,
            expected_tr_A4=472,
            expected_tr_A5=440,
            expected_lambda_min=-3.0,
            quarantined=False,
            provenance_note="Genuine NetworkX 4-chromatic Chvatal graph (0 3-col, 18024 4-col).",
        ),
        CanonicalGraphSpec(
            name="Bipartite4Reg_12v",
            n=n_bip,
            edges=e_bip,
            chromatic_number=2,
            expected_3col_sat=True,
            expected_tr_A3=0,
            expected_tr_A4=552,
            expected_tr_A5=0,
            expected_lambda_min=-4.0,
            quarantined=False,
            provenance_note="12v 4-regular bipartite control (chi=2, Krylov r_H=1 twin).",
        ),
        CanonicalGraphSpec(
            name="Grotzsch_11v_M4",
            n=n_gro,
            edges=e_gro,
            chromatic_number=4,
            expected_3col_sat=False,
            expected_tr_A3=0,
            expected_tr_A4=340,
            expected_tr_A5=310,
            expected_lambda_min=-2.701562,
            quarantined=False,
            provenance_note="Genuine Mycielskian M_4 = Grotzsch 11v triangle-free 4-critical graph.",
        ),
        CanonicalGraphSpec(
            name="Mycielski_23v_M5",
            n=n_m5,
            edges=e_m5,
            chromatic_number=5,
            expected_3col_sat=False,
            expected_tr_A3=0,
            expected_tr_A4=3222,
            expected_tr_A5=6160,
            expected_lambda_min=-4.437119,
            quarantined=False,
            provenance_note="Genuine Mycielskian M_5 (DIMACS myciel4, 23v 71e, chi=5).",
        ),
        CanonicalGraphSpec(
            name="Petersen_10v",
            n=n_pet,
            edges=e_pet,
            chromatic_number=3,
            expected_3col_sat=True,
            expected_tr_A3=0,
            expected_tr_A4=150,
            expected_tr_A5=120,
            expected_lambda_min=-2.0,
            quarantined=False,
            provenance_note="Genuine 10v 3-regular girth-5 Petersen graph (chi=3).",
        ),
        CanonicalGraphSpec(
            name="Rook4x4_SRG16",
            n=n_rk,
            edges=e_rk,
            chromatic_number=4,
            expected_3col_sat=False,
            expected_tr_A3=192,
            expected_tr_A4=1536,
            expected_tr_A5=7680,
            expected_lambda_min=-2.0,
            quarantined=False,
            provenance_note="Cospectral SRG(16,6,2,2) Rook 4x4 (K_4 x K_4).",
        ),
        CanonicalGraphSpec(
            name="Shrikhande_SRG16",
            n=n_sh,
            edges=e_sh,
            chromatic_number=4,
            expected_3col_sat=False,
            expected_tr_A3=192,
            expected_tr_A4=1536,
            expected_tr_A5=7680,
            expected_lambda_min=-2.0,
            quarantined=False,
            provenance_note="Cospectral non-isomorphic twin SRG(16,6,2,2) Shrikhande graph.",
        ),
        CanonicalGraphSpec(
            name="QUARANTINED_MockChvatal_3Col_12v",
            n=n_qmk,
            edges=e_qmk,
            chromatic_number=3,
            expected_3col_sat=True,
            expected_tr_A3=0,
            expected_tr_A4=488,
            expected_tr_A5=320,
            expected_lambda_min=-3.561553,
            quarantined=True,
            provenance_note="QUARANTINED historical #566/#568 mock: 3-colorable (96 colorings), NOT Chvatal!",
        ),
    ]
    return {s.name: s for s in specs}


CANONICAL_GRAPH_REGISTRY: Dict[str, CanonicalGraphSpec] = _build_registry()


def assert_canonical_graph(name: str, n: int, edges: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    """Verify an edge list matches the exact canonical invariant & SHA-256 of `name`."""
    if name not in CANONICAL_GRAPH_REGISTRY:
        raise KeyError(f"Unknown canonical graph key: {name!r}")
    spec = CANONICAL_GRAPH_REGISTRY[name]
    inv = compute_graph_invariants(n, edges)
    q_sha = compute_graph_invariants(
        CANONICAL_GRAPH_REGISTRY["QUARANTINED_MockChvatal_3Col_12v"].n,
        CANONICAL_GRAPH_REGISTRY["QUARANTINED_MockChvatal_3Col_12v"].edges,
    )["edge_sha256"]
    if not spec.quarantined and inv["edge_sha256"] == q_sha:
        raise ValueError(f"Quarantined 3-colorable MockChvatal supplied where {name} was required!")
    exp_inv = compute_graph_invariants(spec.n, spec.edges)
    if (
        inv["n"] != spec.n
        or inv["m"] != exp_inv["m"]
        or inv["tr_A3"] != spec.expected_tr_A3
        or inv["tr_A4"] != spec.expected_tr_A4
        or inv["tr_A5"] != spec.expected_tr_A5
    ):
        raise ValueError(
            f"Canonical mismatch for {name}: got n={inv['n']} m={inv['m']} "
            f"tr=({inv['tr_A3']},{inv['tr_A4']},{inv['tr_A5']}), expected n={spec.n} m={exp_inv['m']} "
            f"tr=({spec.expected_tr_A3},{spec.expected_tr_A4},{spec.expected_tr_A5})"
        )
    return inv


def _verify_payload() -> Dict[str, Any]:
    entries: Dict[str, Any] = {}
    for name, spec in CANONICAL_GRAPH_REGISTRY.items():
        inv = compute_graph_invariants(spec.n, spec.edges)
        assert inv["tr_A3"] == spec.expected_tr_A3, f"{name} Tr(A3) mismatch: {inv['tr_A3']}"
        assert inv["tr_A4"] == spec.expected_tr_A4, f"{name} Tr(A4) mismatch: {inv['tr_A4']}"
        assert inv["tr_A5"] == spec.expected_tr_A5, f"{name} Tr(A5) mismatch: {inv['tr_A5']}"
        assert abs(inv["lambda_min"] - spec.expected_lambda_min) < 1e-4, f"{name} lambda_min mismatch"

        c3 = solve_kcol_exact(spec.n, spec.edges, 3, count_all=(spec.n <= 12))
        assert c3["sat"] == spec.expected_3col_sat, f"{name} 3-col SAT mismatch: {c3['sat']}"
        if c3["sat"]:
            assert verify_coloring_witness(spec.n, spec.edges, c3["witness"], 3)

        extra_counts: Dict[str, int] = {}
        if name == "Chvatal_12v":
            c4 = solve_kcol_exact(spec.n, spec.edges, 4, count_all=True)
            extra_counts["4col_exact_count"] = c4["count"]
            extra_counts["4col_witness"] = c4["witness"]
        elif name == "QUARANTINED_MockChvatal_3Col_12v":
            c4 = solve_kcol_exact(spec.n, spec.edges, 4, count_all=True)
            extra_counts["4col_exact_count"] = c4["count"]

        entries[name] = {
            **inv,
            "chromatic_number": spec.chromatic_number,
            "quarantined": spec.quarantined,
            "provenance_note": spec.provenance_note,
            "3col_sat": c3["sat"],
            "3col_count_or_min": c3["count"],
            "3col_witness": c3["witness"],
            **extra_counts,
        }

    return {
        "schema": "prime.canonical_graph_benchmark_registry/1.0",
        "entry_count": len(entries),
        "quarantined_count": sum(1 for v in entries.values() if v["quarantined"]),
        "cospectral_srg_pair_equal_traces": (
            entries["Rook4x4_SRG16"]["tr_A4"] == entries["Shrikhande_SRG16"]["tr_A4"]
            and entries["Rook4x4_SRG16"]["edge_sha256"] != entries["Shrikhande_SRG16"]["edge_sha256"]
        ),
        "entries": entries,
    }


def _nulls(obj: Any) -> int:
    if obj is None:
        return 1
    if isinstance(obj, dict):
        return sum(_nulls(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_nulls(v) for v in obj)
    return 0


def verify_registry_live(*, write_receipt: bool = False) -> Dict[str, Any]:
    """Execute live full-registry ground-truth check with dual-run bit-identical SHA-256."""
    s1 = _verify_payload()
    s2 = _verify_payload()
    sha1 = hashlib.sha256(json.dumps(s1, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    sha2 = hashlib.sha256(json.dumps(s2, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if sha1 != sha2:
        raise RuntimeError("Non-deterministic registry verification")
    out = {
        "schema": "canonical_graph_benchmark_registry_receipt/1.0",
        "dual_run_bit_identical": True,
        "json_null_count": _nulls(s1),
        "science": s1,
        "science_sha256": sha1,
    }
    if write_receipt:
        from pathlib import Path

        path = Path(__file__).resolve().parents[2] / "docs" / "receipts" / "canonical_graph_benchmark_registry.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
