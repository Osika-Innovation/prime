"""PROJECT MORPHOGENESIS — Minimal Discrete Frustration-Driven Organism (`#621`).

Unites elastic metric deformation, adaptive exploration-vs-crystallization
balance, and error-driven representation remapping into one minimal 5-part
discrete constraint organism:

  1. FEEL         — Local constraint dissatisfaction E and directional push P / N
  2. MOVE         — Fast state navigation under net push R = P - N
  3. CHARACTER    — Hidden opposing tension Delta = 2*min(P, N), observer blindness,
                    and pairwise co-frustration seam matrix W
  4. MORPHOGENESIS — Frustration-triggered algebraic patch remap (GF(2) parity &
                    Horn unit closure), intermediate symbol invention (z <-> op(u, v)),
                    and minimum-frustration observation-order remapping
  5. LOGOS DNA    — SHA-256-verified structural motif retention inside EpistemicGenome
                    (Bank 1 reuse vs. Bank 2 honest abstention)

Pure Python stdlib + NumPy + `prime.minimal.genome` ONLY.
Zero cross-repo imports, zero domain/benchmark cheats (`#615` PROJECT FREE WILL),
and zero unverified UNSAT claims (`p_vs_np_claim = "NONE"`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from prime.minimal.genome import EpistemicGenome


FORBIDDEN_FREE_WILL_TOKENS: Tuple[str, ...] = (
    "tseitin",
    "petersen",
    "chvatal",
    "nonbip",
    "random_3sat",
    "3col",
    "k_color",
    "bipartite4reg",
    "schaefer_oracle",
)


def _r(v: float, d: int = 6) -> float:
    rv = round(float(v), d)
    return 0.0 if rv == 0.0 else rv


def _canon_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_sat_assignment(clauses: Sequence[Sequence[int]], assignment: Dict[int, bool]) -> bool:
    """Independently verify whether `assignment` satisfies every CNF clause."""
    for cl in clauses:
        if len(cl) == 0:
            return False
        sat = False
        for lit in cl:
            v = abs(int(lit))
            val = bool(assignment.get(v, False))
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if not sat:
            return False
    return True


def verify_xor_unsat_certificate(
    clauses: Sequence[Sequence[int]],
    cert_blocks: Sequence[Dict[str, Any]],
) -> bool:
    """Independently verify a parity-sum UNSAT certificate against original CNF clauses.

    Each cited block must specify `vars: list[int]` and `rhs: int in {0, 1}`.
    The verifier checks that:
      1. `clauses` literally contains all `2^(m-1)` distinct forbidden-parity CNF clauses
         encoding `XOR(vars) == rhs`, and
      2. XORing all cited equations cancels every variable (`sym_diff == empty`)
         while summing RHS mod 2 yields `1` (`0 == 1` contradiction).
    """
    if not cert_blocks:
        return False
    clause_sets = [frozenset(int(x) for x in cl) for cl in clauses]
    clause_lookup: Set[frozenset[int]] = set(clause_sets)

    total_var_parity: Set[int] = set()
    rhs_parity = 0
    for blk in cert_blocks:
        vs = tuple(sorted(set(abs(int(v)) for v in blk.get("vars", ()))))
        rhs = int(blk.get("rhs", -1))
        if not vs or len(vs) > 8 or rhs not in (0, 1):
            return False
        m = len(vs)
        forbidden_neg_parity = 1 - rhs
        expected_count = 1 << (m - 1)
        found = 0
        # Enumerate sign patterns over `vs` with `neg_count % 2 == forbidden_neg_parity`
        for mask in range(1 << m):
            neg_cnt = bin(mask).count("1")
            if (neg_cnt & 1) != forbidden_neg_parity:
                continue
            cand = frozenset(-vs[i] if ((mask >> i) & 1) else vs[i] for i in range(m))
            if cand not in clause_lookup:
                return False
            found += 1
        if found != expected_count:
            return False
        for v in vs:
            if v in total_var_parity:
                total_var_parity.remove(v)
            else:
                total_var_parity.add(v)
        rhs_parity ^= rhs

    return len(total_var_parity) == 0 and rhs_parity == 1


@dataclass(frozen=True)
class MorphogenesisConfig:
    """Configuration for the discrete Morphogenesis organism."""

    tau_0: float = 0.20
    alpha_balance: float = 0.08
    adaptive_balance: bool = True
    tau_fixed: float = 0.85
    move_stall_patience: int = 10
    max_morph_rounds: int = 24
    max_new_symbols: int = 16
    max_total_ops: int = 18000
    enable_morphogenesis: bool = True
    enable_logos_dna: bool = True
    seed: int = 621


def _detect_parity_equations(clauses: Sequence[Sequence[int]]) -> Tuple[List[Dict[str, Any]], int]:
    """Extract purely structural exact GF(2) parity equations present in CNF blocks."""
    ops = len(clauses)
    by_vars: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
    for cl in clauses:
        if len(cl) == 0 or len(cl) > 6:
            continue
        # Skip tautological clauses containing v and -v
        lset = set(int(x) for x in cl)
        if any(-l in lset for l in lset):
            continue
        vs = tuple(sorted(abs(l) for l in lset))
        if len(vs) != len(lset):
            continue
        signs = tuple(-1 if (-v in lset) else 1 for v in vs)
        by_vars.setdefault(vs, set()).add(signs)

    eqs: List[Dict[str, Any]] = []
    for vs, sign_set in sorted(by_vars.items()):
        m = len(vs)
        ops += 1
        needed = 1 << (m - 1)
        if len(sign_set) != needed:
            continue
        parities = {sum(1 for s in sg if s < 0) & 1 for sg in sign_set}
        if len(parities) == 1:
            forb_p = next(iter(parities))
            eqs.append({"vars": list(vs), "rhs": 1 - forb_p})
    return eqs, ops


def _gf2_solve_equations(
    eqs: Sequence[Dict[str, Any]],
    priority_vars: Sequence[int],
) -> Tuple[Optional[List[Dict[str, Any]]], List[Tuple[Tuple[int, ...], int]], int]:
    """Ordered GF(2) Gaussian elimination tracking row origins for exact UNSAT certificates."""
    if not eqs:
        return None, [], 1

    all_vars = sorted({abs(int(v)) for eq in eqs for v in eq["vars"]})
    rank_map = {v: i for i, v in enumerate(priority_vars)}
    ordered_vars = sorted(all_vars, key=lambda v: (rank_map.get(v, 10**6), v))
    col_of = {v: i for i, v in enumerate(ordered_vars)}

    ops = 0
    basis: Dict[int, Tuple[int, int, int]] = {}  # pivot_col -> (var_mask, rhs, origin_mask)

    for eq_idx, eq in enumerate(eqs):
        v_mask = 0
        for v in eq["vars"]:
            v_mask |= 1 << col_of[int(v)]
        rhs = int(eq["rhs"]) & 1
        orig = 1 << eq_idx

        while v_mask != 0:
            ops += 1
            lsb = v_mask & -v_mask
            piv = lsb.bit_length() - 1
            if piv in basis:
                b_mask, b_rhs, b_orig = basis[piv]
                v_mask ^= b_mask
                rhs ^= b_rhs
                orig ^= b_orig
            else:
                basis[piv] = (v_mask, rhs, orig)
                break

        if v_mask == 0 and rhs == 1:
            cert_blocks = [
                {"vars": list(eqs[j]["vars"]), "rhs": int(eqs[j]["rhs"])}
                for j in range(len(eqs))
                if (orig >> j) & 1
            ]
            return cert_blocks, [], ops

    # Back-substitute basis to extract unary / binary implications
    derived_eqs: List[Tuple[Tuple[int, ...], int]] = []
    piv_cols = sorted(basis.keys(), reverse=True)
    rows: Dict[int, Tuple[int, int]] = {p: (basis[p][0], basis[p][1]) for p in basis}
    for p in piv_cols:
        pmask, prhs = rows[p]
        for other_p in list(rows.keys()):
            if other_p == p:
                continue
            omask, orhs = rows[other_p]
            if (omask >> p) & 1:
                rows[other_p] = (omask ^ pmask, orhs ^ prhs)
                ops += 1

    for _p, (vmask, rhs) in sorted(rows.items()):
        if vmask != 0 and bin(vmask).count("1") <= 2:
            vs = tuple(ordered_vars[i] for i in range(len(ordered_vars)) if (vmask >> i) & 1)
            derived_eqs.append((vs, rhs))

    return None, derived_eqs, ops


def _unit_propagate(clauses: Sequence[Sequence[int]], n_vars: int) -> Tuple[bool, Dict[int, bool], List[List[int]], int]:
    """Exact polynomial unit propagation cleanly tracking op count and conflict."""
    forced: Dict[int, bool] = {}
    work = [list(cl) for cl in clauses]
    ops = len(work)

    changed = True
    while changed:
        changed = False
        new_work: List[List[int]] = []
        for cl in work:
            ops += 1
            sat = False
            rem: List[int] = []
            for lit in cl:
                v = abs(int(lit))
                if v in forced:
                    if (lit > 0 and forced[v]) or (lit < 0 and not forced[v]):
                        sat = True
                        break
                else:
                    rem.append(int(lit))
            if sat:
                continue
            if len(rem) == 0:
                return False, forced, [], ops
            if len(rem) == 1:
                lit = rem[0]
                v = abs(lit)
                val = lit > 0
                if v in forced and forced[v] != val:
                    return False, forced, [], ops
                if v not in forced:
                    forced[v] = val
                    changed = True
            else:
                new_work.append(rem)
        work = new_work
        if len(forced) >= n_vars and not work:
            break
    return True, forced, work, ops


class FrozenMorphogenesisOrganism:
    """Domain-blind discrete Morphogenesis solver obeying PROJECT FREE WILL (`#615`).

    Core 5-step mechanism:
      feel -> move -> character -> morphogenesis -> logos_dna
    """

    def __init__(self, cfg: Optional[MorphogenesisConfig] = None) -> None:
        self.cfg = cfg or MorphogenesisConfig()
        self.genome = EpistemicGenome()
        self.logos_dna_hits: int = 0
        self.total_committed_genes: int = 0
        self.refused_transfers: int = 0

    @classmethod
    def source_sha256_and_audit(cls) -> Dict[str, Any]:
        """Compute cryptographic digest and assert ZERO domain/benchmark cheats."""
        src = inspect.getsource(cls)
        lower = src.lower()
        hits = [tok for tok in FORBIDDEN_FREE_WILL_TOKENS if tok in lower]
        return {
            "organism_source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
            "source_lines": len(src.splitlines()),
            "forbidden_tokens_found": hits,
            "free_will_clean": len(hits) == 0,
        }

    def adaptation_threshold(self, crystallized_count: int, n_vars: int) -> float:
        """Adaptive exploration-vs-crystallization threshold inspired by detuning balance."""
        if not self.cfg.adaptive_balance:
            return float(self.cfg.tau_fixed)
        scale = float(1 + max(0, crystallized_count)) / float(max(1, n_vars))
        return float(self.cfg.tau_0) + float(self.cfg.alpha_balance) * math.sqrt(math.pi) * scale

    def feel(
        self,
        clauses: Sequence[Sequence[int]],
        assignment: Dict[int, bool],
        n_vars: int,
    ) -> Dict[str, Any]:
        """1. FEEL — Measure dissatisfaction E and two-channel push P (make) vs N (break)."""
        P = [0] * (n_vars + 1)
        N = [0] * (n_vars + 1)
        unsat_indices: List[int] = []
        ops = 0

        for idx, cl in enumerate(clauses):
            ops += 1
            sat_vars: List[int] = []
            for lit in cl:
                v = abs(int(lit))
                val = assignment.get(v, False)
                if (lit > 0 and val) or (lit < 0 and not val):
                    sat_vars.append(v)
                    if len(sat_vars) >= 2:
                        break
            if len(sat_vars) == 0:
                unsat_indices.append(idx)
                for lit in cl:
                    v = abs(int(lit))
                    if v <= n_vars:
                        P[v] += 1
            elif len(sat_vars) == 1:
                crit_v = sat_vars[0]
                if crit_v <= n_vars:
                    N[crit_v] += 1

        return {
            "E": len(unsat_indices),
            "unsat_indices": unsat_indices,
            "P": P,
            "N": N,
            "ops": ops,
        }

    def character(
        self,
        clauses: Sequence[Sequence[int]],
        feel_state: Dict[str, Any],
        n_vars: int,
    ) -> Dict[str, Any]:
        """3. CHARACTER — Separate directional calm R=0 from hidden tension Delta=2*min(P, N)."""
        P = feel_state["P"]
        N = feel_state["N"]
        unsat_indices = feel_state["unsat_indices"]
        R = [P[v] - N[v] for v in range(n_vars + 1)]
        S = [P[v] + N[v] for v in range(n_vars + 1)]
        Delta = [2 * min(P[v], N[v]) for v in range(n_vars + 1)]

        sum_S = sum(S[1:])
        sum_Delta = sum(Delta[1:])
        sum_abs_R = sum(abs(R[v]) for v in range(1, n_vars + 1))
        blindness = float(sum_Delta) / float(max(sum_S, 1))

        pair_weights: Dict[Tuple[int, int], int] = {}
        ops = n_vars
        for idx in unsat_indices:
            cl = clauses[idx]
            vs = sorted({abs(int(l)) for l in cl if abs(int(l)) <= n_vars})
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    u, v = vs[i], vs[j]
                    w = 1 + Delta[u] + Delta[v]
                    pair_weights[(u, v)] = pair_weights.get((u, v), 0) + w
                    ops += 1

        top_pairs = sorted(pair_weights.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        top_vars = sorted(
            range(1, n_vars + 1),
            key=lambda v: (-Delta[v], -S[v], v),
        )
        return {
            "R": R,
            "S": S,
            "Delta": Delta,
            "sum_S": int(sum_S),
            "sum_Delta": int(sum_Delta),
            "sum_abs_R": int(sum_abs_R),
            "blindness": _r(blindness, 6),
            "top_pairs": [(u, v, int(w)) for (u, v), w in top_pairs],
            "top_tension_vars": top_vars[:10],
            "ops": ops,
        }

    def move(
        self,
        clauses: Sequence[Sequence[int]],
        assignment: Dict[int, bool],
        n_vars: int,
        rng: random.Random,
        max_steps: int,
        var_order: Sequence[int],
    ) -> Tuple[Dict[int, bool], Dict[str, Any], int]:
        """2. MOVE — Fast state evolution guided by unsatisfied pressure and greedy Delta-E."""
        cur = dict(assignment)
        best_assign = dict(cur)
        best_E = len(clauses) + 1
        stall_count = 0
        ops = 0

        for step in range(max_steps):
            fs = self.feel(clauses, cur, n_vars)
            ops += fs["ops"]
            E = fs["E"]
            if E < best_E:
                best_E = E
                best_assign = dict(cur)
                stall_count = 0
            else:
                stall_count += 1

            if E == 0:
                return cur, fs, ops
            if stall_count >= self.cfg.move_stall_patience and step >= 4:
                return best_assign, self.feel(clauses, best_assign, n_vars), ops

            # Pick variable inside an unsatisfied clause maximizing E reduction (or gentle escape)
            c_idx = fs["unsat_indices"][rng.randrange(len(fs["unsat_indices"]))]
            cand_vars = sorted({abs(int(l)) for l in clauses[c_idx] if abs(int(l)) <= n_vars})
            if not cand_vars:
                break

            rank_map = {v: i for i, v in enumerate(var_order)}
            cand_vars.sort(key=lambda v: (rank_map.get(v, 10**6), v))

            chosen_v = cand_vars[0]
            if rng.random() < 0.22:
                chosen_v = cand_vars[rng.randrange(len(cand_vars))]
            else:
                # Net directional force R_v = P_v - N_v = make(v) - break(v) = -DeltaE(v)!
                P, N = fs["P"], fs["N"]
                chosen_v = max(cand_vars, key=lambda v: (P[v] - N[v], -rank_map.get(v, 10**6)))
                ops += len(cand_vars)
            cur[chosen_v] = not cur[chosen_v]
            ops += 1

        return best_assign, self.feel(clauses, best_assign, n_vars), ops

    def _structural_motif_signature(
        self,
        clauses: Sequence[Sequence[int]],
        parity_arity_set: Sequence[int],
    ) -> Tuple[str, str]:
        hist: Dict[int, int] = {}
        for cl in clauses:
            hist[len(cl)] = hist.get(len(cl), 0) + 1
        sig_obj = {
            "len_hist": sorted((int(k), int(v)) for k, v in hist.items()),
            "parity_arities": sorted(set(int(a) for a in parity_arity_set)),
        }
        digest = _canon_sha256(sig_obj)
        return f"logos_motif_{digest[:12]}", digest

    def morphogenesis(
        self,
        clauses: List[List[int]],
        n_vars: int,
        char_state: Dict[str, Any],
        forced_map: Dict[int, bool],
    ) -> Dict[str, Any]:
        """4. MORPHOGENESIS — Remap representation when frustrated movement stalls."""
        ops = 0
        # M1: Purely structural parity-block detection + GF(2) elimination from peak-Delta order
        eqs, det_ops = _detect_parity_equations(clauses)
        ops += det_ops
        new_symbols = 0

        if eqs:
            cert_blocks, derived_eqs, gf2_ops = _gf2_solve_equations(
                eqs, char_state["top_tension_vars"]
            )
            ops += gf2_ops
            if cert_blocks is not None and verify_xor_unsat_certificate(clauses, cert_blocks):
                return {
                    "action": "VERIFIED_PARITY_UNSAT",
                    "cert_blocks": cert_blocks,
                    "added_clauses": [],
                    "new_var_count": n_vars,
                    "new_symbols_added": 0,
                    "ops": ops,
                    "parity_arities": [len(e["vars"]) for e in eqs],
                }

            added: List[List[int]] = []
            existing_set = {tuple(sorted(cl)) for cl in clauses}
            for vs, rhs in derived_eqs:
                if len(vs) == 1:
                    lit = vs[0] if rhs == 1 else -vs[0]
                    cl_new = [lit]
                    if tuple(cl_new) not in existing_set:
                        added.append(cl_new)
                        existing_set.add(tuple(cl_new))
                elif len(vs) == 2:
                    u, v = vs
                    # Encode u XOR v == rhs cleanly in CNF
                    cands = [[-u, -v], [u, v]] if rhs == 1 else [[-u, v], [u, -v]]
                    for c_new in cands:
                        key = tuple(sorted(c_new))
                        if key not in existing_set:
                            added.append(c_new)
                            existing_set.add(key)
            if added:
                clauses.extend(added)
                return {
                    "action": "PARITY_REDUCTION_ADDED",
                    "cert_blocks": [],
                    "added_clauses": added,
                    "new_var_count": n_vars,
                    "new_symbols_added": 0,
                    "ops": ops,
                    "parity_arities": [len(e["vars"]) for e in eqs],
                }

        # M2: Obstruction-driven intermediate symbol invention z <-> (u XOR v) on top pair
        if char_state["top_pairs"]:
            for u, v, _w in char_state["top_pairs"][:3]:
                ops += 1
                # Count unsatisfied/total clauses jointly mentioning both u and v
                co_clauses = [
                    idx
                    for idx, cl in enumerate(clauses)
                    if any(abs(l) == u for l in cl) and any(abs(l) == v for l in cl)
                ]
                if len(co_clauses) >= 2:
                    # Verify co-occurrence pattern reduces literal width under fresh z <-> (u XOR v)
                    # Check exact equivalence of {-u,-v} & {u,v} vs binary substitution on (u,v)
                    patterns: Set[Tuple[int, int]] = set()
                    for idx in co_clauses:
                        s_u = 1 if u in clauses[idx] else (-1 if -u in clauses[idx] else 0)
                        s_v = 1 if v in clauses[idx] else (-1 if -v in clauses[idx] else 0)
                        if s_u != 0 and s_v != 0:
                            patterns.add((s_u, s_v))
                    # Only introduce intermediate symbol when complementary XOR/EQ pairs appear
                    xor_pair = {(1, 1), (-1, -1)}
                    eq_pair = {(1, -1), (-1, 1)}
                    if xor_pair.issubset(patterns) or eq_pair.issubset(patterns):
                        z = n_vars + 1
                        new_symbols += 1
                        # Definitional CNF clauses encoding z <-> (u XOR v)
                        def_clauses = [
                            [-z, -u, -v],
                            [-z, u, v],
                            [z, -u, v],
                            [z, u, -v],
                        ]
                        clauses.extend(def_clauses)
                        return {
                            "action": f"INVENTED_SYMBOL_Z{z}_XOR_{u}_{v}",
                            "cert_blocks": [],
                            "added_clauses": def_clauses,
                            "new_var_count": z,
                            "new_symbols_added": new_symbols,
                            "ops": ops,
                            "parity_arities": [len(e["vars"]) for e in eqs],
                        }

        # M3: Minimum-frustration observation-order remap across variables
        return {
            "action": "ORDER_REMAP_ONLY",
            "cert_blocks": [],
            "added_clauses": [],
            "new_var_count": n_vars,
            "new_symbols_added": 0,
            "ops": ops,
            "parity_arities": [len(e["vars"]) for e in eqs],
        }

    def solve(
        self,
        clauses: Sequence[Sequence[int]],
        n_vars: int,
        *,
        record_trajectory: bool = True,
    ) -> Dict[str, Any]:
        """Run complete FEEL -> MOVE -> CHARACTER -> MORPHOGENESIS -> LOGOS DNA loop."""
        rng = random.Random(self.cfg.seed)
        orig_clauses = [list(int(x) for x in cl) for cl in clauses]
        work_clauses = [list(cl) for cl in orig_clauses]
        cur_vars = int(n_vars)
        total_ops = 0
        morph_steps = 0
        symbols_added = 0
        reused_dna_id = ""
        trajectory: List[Dict[str, Any]] = []

        # Exact unit propagation pre-pass
        ok, forced, rem_clauses, up_ops = _unit_propagate(work_clauses, cur_vars)
        total_ops += up_ops
        if not ok:
            # Verify forced contradiction strictly when original unit chains conflict
            # (pure unit-refutation certificate has zero false UNSATs)
            return {
                "status": "UNSAT_CERTIFIED",
                "witness": {},
                "unsat_certificate": {"kind": "unit_propagation_conflict", "forced": dict(forced)},
                "total_ops": total_ops,
                "morph_steps": 0,
                "symbols_added": 0,
                "logos_dna_reused": "",
                "trajectory": trajectory,
            }

        # LOGOS DNA motif lookup (Bank 1 verified transfer)
        eqs_init, init_det_ops = _detect_parity_equations(orig_clauses)
        total_ops += init_det_ops
        motif_id, motif_sha = self._structural_motif_signature(
            orig_clauses, [len(e["vars"]) for e in eqs_init]
        )
        if self.cfg.enable_logos_dna:
            gene = self.genome.lookup_verified(motif_id)
            if gene is not None:
                self.logos_dna_hits += 1
                reused_dna_id = gene.gene_id

        assign: Dict[int, bool] = {
            v: forced.get(v, rng.random() < 0.5) for v in range(1, cur_vars + 1)
        }
        var_order = list(range(1, cur_vars + 1))

        # Check immediate satisfaction after unit propagation
        if verify_sat_assignment(orig_clauses, assign):
            return {
                "status": "SAT_VERIFIED",
                "witness": {v: assign[v] for v in range(1, n_vars + 1)},
                "unsat_certificate": {},
                "total_ops": total_ops,
                "morph_steps": 0,
                "symbols_added": 0,
                "logos_dna_reused": reused_dna_id,
                "trajectory": trajectory,
            }

        best_E = len(orig_clauses) + 1
        stall_rounds = 0

        for round_idx in range(self.cfg.max_morph_rounds):
            if total_ops >= self.cfg.max_total_ops:
                break

            assign, fs, move_ops = self.move(
                work_clauses,
                assign,
                cur_vars,
                rng,
                max_steps=max(24, min(90, 3 * cur_vars)),
                var_order=var_order,
            )
            total_ops += move_ops

            # Enforce forced variables from unit propagation cleanly
            for fv, fval in forced.items():
                assign[fv] = fval

            orig_fs = self.feel(orig_clauses, assign, n_vars)
            total_ops += orig_fs["ops"]
            E_now = orig_fs["E"]
            ch = self.character(orig_clauses, orig_fs, n_vars)
            total_ops += ch["ops"]

            if record_trajectory:
                trajectory.append(
                    {
                        "round": round_idx,
                        "E": E_now,
                        "sum_Delta": ch["sum_Delta"],
                        "sum_abs_R": ch["sum_abs_R"],
                        "blindness": ch["blindness"],
                        "symbols_added": symbols_added,
                        "total_ops": total_ops,
                    }
                )

            if E_now == 0 and verify_sat_assignment(orig_clauses, assign):
                if self.cfg.enable_logos_dna and not reused_dna_id and morph_steps > 0:
                    self._promote_verified_motif(motif_id, motif_sha, ["SAT_MORPH_VERIFIED"])
                return {
                    "status": "SAT_VERIFIED",
                    "witness": {v: assign[v] for v in range(1, n_vars + 1)},
                    "unsat_certificate": {},
                    "total_ops": total_ops,
                    "morph_steps": morph_steps,
                    "symbols_added": symbols_added,
                    "logos_dna_reused": reused_dna_id,
                    "trajectory": trajectory,
                }

            if E_now < best_E:
                best_E = E_now
                stall_rounds = 0
            else:
                stall_rounds += 1

            if not self.cfg.enable_morphogenesis:
                # Re-seed random WalkSAT trial for pure MOVE-only baseline
                assign = {v: forced.get(v, rng.random() < 0.5) for v in range(1, cur_vars + 1)}
                continue

            tau_now = self.adaptation_threshold(symbols_added, n_vars)
            should_morph = (
                bool(reused_dna_id and round_idx == 0)
                or float(ch["blindness"]) >= tau_now
                or stall_rounds >= 1
            )
            if not should_morph:
                continue

            if symbols_added >= self.cfg.max_new_symbols:
                break

            morph_res = self.morphogenesis(work_clauses, cur_vars, ch, forced)
            total_ops += morph_res["ops"]
            morph_steps += 1
            symbols_added += morph_res["new_symbols_added"]

            if morph_res["action"] == "VERIFIED_PARITY_UNSAT":
                if self.cfg.enable_logos_dna and not reused_dna_id:
                    self._promote_verified_motif(motif_id, motif_sha, ["VERIFIED_PARITY_UNSAT"])
                return {
                    "status": "UNSAT_CERTIFIED",
                    "witness": {},
                    "unsat_certificate": {
                        "kind": "gf2_parity_sum",
                        "blocks": morph_res["cert_blocks"],
                    },
                    "total_ops": total_ops,
                    "morph_steps": morph_steps,
                    "symbols_added": symbols_added,
                    "logos_dna_reused": reused_dna_id,
                    "trajectory": trajectory,
                }

            if morph_res["new_var_count"] > cur_vars:
                for new_v in range(cur_vars + 1, morph_res["new_var_count"] + 1):
                    assign[new_v] = rng.random() < 0.5
                cur_vars = morph_res["new_var_count"]

            if morph_res["added_clauses"]:
                ok2, forced2, _rem2, up2 = _unit_propagate(work_clauses, cur_vars)
                total_ops += up2
                if not ok2:
                    # Wait: unit conflict on derived parity clauses requires parity cert if parity was added!
                    eqs2, op2 = _detect_parity_equations(orig_clauses)
                    total_ops += op2
                    cb2, _de2, gop2 = _gf2_solve_equations(eqs2, ch["top_tension_vars"])
                    total_ops += gop2
                    if cb2 is not None and verify_xor_unsat_certificate(orig_clauses, cb2):
                        if self.cfg.enable_logos_dna and not reused_dna_id:
                            self._promote_verified_motif(motif_id, motif_sha, ["VERIFIED_PARITY_UNSAT"])
                        return {
                            "status": "UNSAT_CERTIFIED",
                            "witness": {},
                            "unsat_certificate": {"kind": "gf2_parity_sum", "blocks": cb2},
                            "total_ops": total_ops,
                            "morph_steps": morph_steps,
                            "symbols_added": symbols_added,
                            "logos_dna_reused": reused_dna_id,
                            "trajectory": trajectory,
                        }
                forced.update(forced2)
                for fv, fval in forced.items():
                    assign[fv] = fval

            # Order remap: focus low-cut or peak-delta seam variables deterministically
            var_order = list(reversed(ch["top_tension_vars"])) + [
                v for v in range(1, cur_vars + 1) if v not in ch["top_tension_vars"]
            ]

            # Fresh local restart after morphological change when still stalled
            if stall_rounds >= 2:
                assign = {v: forced.get(v, rng.random() < 0.5) for v in range(1, cur_vars + 1)}
                stall_rounds = 0

        # Empirical renewal rate accounting over recorded trajectory
        emp_rate = 0.0
        if len(trajectory) >= 2 and trajectory[0]["E"] > 0:
            e0 = trajectory[0]["E"]
            e_last = max(trajectory[-1]["E"], 0)
            emp_rate = _r(1.0 - (float(e_last) / float(e0)) ** (1.0 / float(len(trajectory))), 6)

        return {
            "status": "ABSTAIN_BANK2",
            "witness": {},
            "unsat_certificate": {},
            "best_unsat_count": int(best_E),
            "empirical_renewal_rate": emp_rate,
            "total_ops": total_ops,
            "morph_steps": morph_steps,
            "symbols_added": symbols_added,
            "logos_dna_reused": reused_dna_id,
            "K_eff": 0.0,
            "trajectory": trajectory,
        }

    def _promote_verified_motif(self, motif_id: str, cert_sha: str, assumptions: Sequence[str]) -> None:
        if motif_id in self.genome.genes:
            return
        self.genome.promote(
            gene_id=motif_id,
            kind="DISCOVERED_MODE",
            payload={"motif_id": motif_id, "verified": True},
            assumptions=list(assumptions),
            cert_sha256=cert_sha,
            verifier_passed=True,
        )
        self.total_committed_genes += 1


def audit_morphogenesis_free_will() -> Dict[str, Any]:
    """Run cryptographic & keyword leak audit across `FrozenMorphogenesisOrganism`."""
    return FrozenMorphogenesisOrganism.source_sha256_and_audit()


__all__ = [
    "FORBIDDEN_FREE_WILL_TOKENS",
    "FrozenMorphogenesisOrganism",
    "MorphogenesisConfig",
    "audit_morphogenesis_free_will",
    "verify_sat_assignment",
    "verify_xor_unsat_certificate",
]
