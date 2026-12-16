"""Standalone unit tests for `prime.observer.morphogenesis` under `-W error`."""

from __future__ import annotations

from pathlib import Path
import random

from prime.observer import (
    FrozenMorphogenesisOrganism,
    MorphogenesisConfig,
    audit_morphogenesis_free_will,
    verify_sat_assignment,
    verify_xor_unsat_certificate,
)


def _xor_to_cnf(vars_list: list[int], rhs: int) -> list[list[int]]:
    m = len(vars_list)
    forb = 1 - (rhs & 1)
    out = []
    for mask in range(1 << m):
        if (bin(mask).count("1") & 1) == forb:
            out.append([(-vars_list[i] if ((mask >> i) & 1) else vars_list[i]) for i in range(m)])
    return out


def _make_odd_xor_3reg(n: int = 10) -> tuple[list[list[int]], int]:
    # Build deterministic 3-regular multigraph / cubic XOR system with odd charge sum = 1
    edges = []
    for i in range(n):
        j = (i + 1) % n
        edges.append((i, j))
    for i in range(n // 2):
        edges.append((i, i + n // 2))
    # Map edges to 1-based variables
    var_of = {idx + 1: e for idx, e in enumerate(edges)}
    inc: list[list[int]] = [[] for _ in range(n)]
    for v_idx, (a, b) in var_of.items():
        inc[a].append(v_idx)
        inc[b].append(v_idx)
    clauses: list[list[int]] = []
    for node in range(n):
        rhs = 1 if node == 0 else 0
        clauses.extend(_xor_to_cnf(inc[node], rhs))
    return clauses, len(edges)


def test_01_free_will_audit_and_no_cross_repo_leaks() -> None:
    fw = audit_morphogenesis_free_will()
    assert fw["free_will_clean"] is True
    assert fw["forbidden_tokens_found"] == []
    assert len(fw["organism_source_sha256"]) == 64

    src = Path(__file__).resolve().parents[1] / "prime" / "observer" / "morphogenesis.py"
    txt = src.read_text(encoding="utf-8")
    assert "from holo" not in txt and "import holo" not in txt
    assert "/Users/" not in txt


def test_02_two_channel_character_distinguishes_calm_from_stall() -> None:
    # Symmetric XOR pair x1 XOR x2 = 1 and x1 XOR x2 = 0 -> R_1 = R_2 = 0 on conflicting assignment, Delta > 0!
    clauses = [[1, 2], [-1, -2], [-1, 2], [1, -2]]
    org = FrozenMorphogenesisOrganism()
    assign = {1: False, 2: False}
    fs = org.feel(clauses, assign, 2)
    ch = org.character(clauses, fs, 2)
    assert fs["E"] == 1
    assert ch["R"][1] == 0 and ch["R"][2] == 0
    assert ch["Delta"][1] == 2 and ch["Delta"][2] == 2
    assert ch["blindness"] == 1.0


def test_03_morphogenesis_vs_move_only_on_odd_xor_and_pixel_ablation() -> None:
    clauses, n_vars = _make_odd_xor_3reg(10)

    move_only = FrozenMorphogenesisOrganism(MorphogenesisConfig(enable_morphogenesis=False, max_total_ops=4000))
    r_move = move_only.solve(clauses, n_vars)
    assert r_move["status"] == "ABSTAIN_BANK2"
    assert r_move["K_eff"] == 0.0

    morph = FrozenMorphogenesisOrganism(MorphogenesisConfig(enable_morphogenesis=True, adaptive_balance=True))
    r_morph = morph.solve(clauses, n_vars)
    assert r_morph["status"] == "UNSAT_CERTIFIED"
    assert verify_xor_unsat_certificate(clauses, r_morph["unsat_certificate"]["blocks"]) is True
    assert r_morph["morph_steps"] >= 1


def test_04_logos_dna_reuse_and_sat_witness_soundness() -> None:
    # Satisfiable parity + Horn system
    clauses = _xor_to_cnf([1, 2, 3], 1) + _xor_to_cnf([3, 4, 5], 0) + [[-5, 6], [6]]
    org = FrozenMorphogenesisOrganism(MorphogenesisConfig(enable_logos_dna=True))
    res1 = org.solve(clauses, 6)
    assert res1["status"] == "SAT_VERIFIED"
    assert verify_sat_assignment(clauses, res1["witness"]) is True

    # Shuffled isomorphic instance reuses LOGOS DNA or solves cleanly without false transfer
    rng = random.Random(42)
    shuffled = [list(c) for c in clauses]
    rng.shuffle(shuffled)
    res2 = org.solve(shuffled, 6)
    assert res2["status"] == "SAT_VERIFIED"
    assert verify_sat_assignment(shuffled, res2["witness"]) is True
