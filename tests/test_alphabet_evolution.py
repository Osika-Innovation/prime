"""Standalone unit tests for `prime.observer.alphabet_evolution` under `-W error`."""

from __future__ import annotations

from pathlib import Path

from prime.observer import (
    AlphabetEvolutionConfig,
    AlphabetEvolutionOrganism,
    audit_alphabet_evolution_free_will,
    record_cost,
)
from prime.observer.morphogenesis import verify_sat_assignment, verify_xor_unsat_certificate


def test_01_free_will_audit_and_prime_repo_hygiene() -> None:
    fw = audit_alphabet_evolution_free_will()
    assert fw["free_will_clean"] is True
    assert fw["forbidden_tokens_found"] == []
    assert len(fw["organism_source_sha256"]) == 64

    src = Path(__file__).resolve().parents[1] / "prime" / "observer" / "alphabet_evolution.py"
    txt = src.read_text(encoding="utf-8")
    assert "from holo" not in txt and "import holo" not in txt
    assert "/Users/" not in txt


def test_02_autonomous_ite_factoring_reduces_record_cost() -> None:
    # Unlabelled clauses containing 4 shared-head ITE pairs (4*(1+4)=20 > 16 -> delta_rec = -4 < 0)
    a, b, c, r1, r2, r3, r4, d = 1, 2, 3, 4, 5, 6, 7, 8
    clauses = [
        [-a, b, r1], [a, c, r1],
        [-a, b, r2], [a, c, r2],
        [-a, b, r3], [a, c, r3],
        [-a, b, r4], [a, c, r4],
        [-b, -c], [b, c],
        [-r1, d], [-r2, d], [-r3, -d], [-r4, -d],
        [a, r1, d], [-a, r2, -d],
    ]
    org = AlphabetEvolutionOrganism(AlphabetEvolutionConfig(remap_every_conflicts=1))
    res = org.solve(clauses, 8)
    assert res["status"] == "SAT_VERIFIED"
    assert verify_sat_assignment(clauses, res["witness"]) is True
    # Also directly check candidate extractor finds ITE with strict Delta Phi_rec < 0
    from prime.observer.alphabet_evolution import apply_gate_factorization, extract_gate_factorization_candidate

    cand = extract_gate_factorization_candidate(clauses[:8], set(), min_pairs=2)
    assert cand is not None
    assert cand["kind"] == "ITE"
    assert cand["delta_record_cost"] == -4
    old_rec = record_cost(clauses[:8])
    rewritten, _ = apply_gate_factorization(clauses[:8], cand, 9)
    assert record_cost(rewritten) < old_rec


def test_03_affine_xor_unsat_and_logos_dna_reuse() -> None:
    # Unlabelled 3-var parity triangle contradiction: (1^2=0), (2^3=0), (1^3=1)
    clauses = [
        [-1, 2], [1, -2],
        [-2, 3], [2, -3],
        [1, 3], [-1, -3],
    ]
    org = AlphabetEvolutionOrganism(AlphabetEvolutionConfig(enable_logos_dna=True))
    r1 = org.solve(clauses, 3)
    assert r1["status"] == "UNSAT_CERTIFIED"
    assert r1["unsat_certificate"]["kind"] == "gf2_parity_sum"
    assert verify_xor_unsat_certificate(clauses, r1["unsat_certificate"]["blocks"]) is True
    r2 = org.solve(list(reversed(clauses)), 3)
    assert r2["status"] == "UNSAT_CERTIFIED"
    assert org.logos_dna_hits == 1
