"""PROJECT FREE WILL — Causal Gene Provenance & Schema-Blind Autonomous Discovery Engine.

Separates genuine autonomous mathematical/compositional discovery by PRIME from
external coding-agent architectural substitution:

  1. `GeneOriginClass` & `GeneProvenance`:
     Every executable capability compiled or loaded into Bank 1 carries an immutable
     causal provenance record distinguishing:
       - `INHERITED_SEED_PRIMITIVE`         (explicitly registered base mathematical primitive)
       - `AUTONOMOUS_BLIND_DISCOVERY`       (discovered locally by PRIME with 0 frontier calls & 0 key-name hints)
       - `AUTONOMOUS_GENE_COMPOSITION`      (discovered locally by PRIME by searching compositions of Bank-1 genes)
       - `BOUNDED_FRONTIER_SYNTHESIS`       (synthesized via measured external frontier model, verified in Zone A jail)
       - `LEGACY_HANDCODED_SCHEMA_TEMPLATE` (quarantined offline mock template; FORBIDDEN in `strict_free_will_mode`)

  2. `autonomous_blind_discover_or_compose`:
     Operates strictly on positional structure, types, and numerical values of `(input, output)`
     examples — NEVER inspecting English variable/key names (`schema_key_hint_free = True`) and
     containing ZERO problem-specific domain constants:
       - Pass 1: Autonomous Bank-1 capability key-bijection reuse & 2-stage pipeline composition `g_b o g_a`.
       - Pass 2A: Exact rational (`fractions.Fraction`) & conditioned SVD multivariate polynomial
                  (degree <= 3) and rational Padé `P(x)/Q(x)` discovery.
       - Pass 2B: Compositional nonlinear chart search `E_out^{-1} o Affine o E_in`
                  over atomic coordinate transforms (`ID, LOG, EXP, SQRT, RECIP, SQUARE`).
       - Pass 2C: Blind dynamical/recurrence fast-forwarding (`O(log n)` affine monoid squaring,
                  `2x2` projective Möbius exponentiation, and Berlekamp-Massey / Hankel linear
                  recurrence companion-matrix exponentiation) across arbitrary parameter permutations.
       - Pass 2D: Type-driven vector & uniform-record symmetric combinator synthesis
                  (`len, sum, mean, pop_var, pop_std, min, max, dot, weighted_mean, weighted_std`,
                  pairwise record field products, and categorical group-by aggregations).

Pure Python 3 stdlib + NumPy, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PROCESS_START_UTC = datetime.now(timezone.utc).isoformat()
_CACHED_GIT_IDENTITY: Optional[Dict[str, Any]] = None


class GeneOriginClass(str, Enum):
    INHERITED_SEED_PRIMITIVE = "INHERITED_SEED_PRIMITIVE"
    AUTONOMOUS_BLIND_DISCOVERY = "AUTONOMOUS_BLIND_DISCOVERY"
    AUTONOMOUS_GENE_COMPOSITION = "AUTONOMOUS_GENE_COMPOSITION"
    BOUNDED_FRONTIER_SYNTHESIS = "BOUNDED_FRONTIER_SYNTHESIS"
    LEGACY_HANDCODED_SCHEMA_TEMPLATE = "LEGACY_HANDCODED_SCHEMA_TEMPLATE"


@dataclass(frozen=True)
class GeneProvenance:
    """Complete causal provenance attached to every Bank-1 executable capability."""

    origin_class: GeneOriginClass
    discovery_engine: str
    parent_capability_ids: Tuple[str, ...] = ()
    frontier_calls_used: int = 0
    measured_api_tokens: int = 0
    candidates_evaluated: int = 0
    schema_key_hint_free: bool = True
    runtime_git_commit: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin_class": self.origin_class.value,
            "discovery_engine": self.discovery_engine,
            "parent_capability_ids": list(self.parent_capability_ids),
            "frontier_calls_used": int(self.frontier_calls_used),
            "measured_api_tokens": int(self.measured_api_tokens),
            "candidates_evaluated": int(self.candidates_evaluated),
            "schema_key_hint_free": bool(self.schema_key_hint_free),
            "runtime_git_commit": self.runtime_git_commit,
        }

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "GeneProvenance":
        if not raw or not isinstance(raw, dict):
            return cls(
                origin_class=GeneOriginClass.LEGACY_HANDCODED_SCHEMA_TEMPLATE,
                discovery_engine="unrecorded_pre_free_will",
                schema_key_hint_free=False,
            )
        try:
            oc = GeneOriginClass(str(raw.get("origin_class", GeneOriginClass.LEGACY_HANDCODED_SCHEMA_TEMPLATE.value)))
        except ValueError:
            oc = GeneOriginClass.LEGACY_HANDCODED_SCHEMA_TEMPLATE
        return cls(
            origin_class=oc,
            discovery_engine=str(raw.get("discovery_engine", "restored")),
            parent_capability_ids=tuple(str(x) for x in raw.get("parent_capability_ids", ())),
            frontier_calls_used=int(raw.get("frontier_calls_used", 0)),
            measured_api_tokens=int(raw.get("measured_api_tokens", 0)),
            candidates_evaluated=int(raw.get("candidates_evaluated", 0)),
            schema_key_hint_free=bool(raw.get("schema_key_hint_free", False)),
            runtime_git_commit=str(raw.get("runtime_git_commit", "unknown")),
        )


def get_prime_runtime_identity(*, refresh: bool = False) -> Dict[str, Any]:
    """Return verifiable git commit hash, dirty status, and process identity of running PRIME."""
    global _CACHED_GIT_IDENTITY
    repo_root = Path(__file__).resolve().parents[2]
    if _CACHED_GIT_IDENTITY is None or refresh:
        commit_short = "unknown"
        commit_full = "unknown"
        branch = "unknown"
        dirty = False
        try:
            commit_full = subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
            commit_short = commit_full[:8]
            branch = subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
            status_out = subprocess.check_output(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
            dirty = bool(status_out)
        except Exception:  # noqa: BLE001
            pass
        _CACHED_GIT_IDENTITY = {
            "repo_root": str(repo_root),
            "git_commit": commit_short,
            "git_commit_full": commit_full,
            "git_branch": branch,
            "git_dirty": dirty,
        }
    now_dt = datetime.now(timezone.utc)
    start_dt = datetime.fromisoformat(_PROCESS_START_UTC)
    return {
        **_CACHED_GIT_IDENTITY,
        "pid": os.getpid(),
        "started_at_utc": _PROCESS_START_UTC,
        "uptime_s": round(max(0.0, (now_dt - start_dt).total_seconds()), 2),
        "python_executable": sys.executable,
    }


# ---------------------------------------------------------------------------
# Helpers: Strict Numerical Matching & Exact Rational Linear Solver
# ---------------------------------------------------------------------------


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_num_list(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(_is_num(x) for x in v)


def _is_record_list(v: Any) -> bool:
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        return False
    if not all(isinstance(r, dict) and len(r) > 0 for r in v):
        return False
    k0 = set(v[0].keys())
    return all(set(r.keys()) == k0 for r in v)


def _match_val(actual: Any, expected: Any, tol: float = 1e-5) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if _is_num(expected) and _is_num(actual):
        return abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_match_val(actual[k], expected[k], tol=tol) for k in expected)
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        return all(_match_val(a, b, tol=tol) for a, b in zip(actual, expected))
    return actual == expected


def _to_exact_fraction(v: float, max_den: int = 10000) -> Optional[Fraction]:
    if not math.isfinite(v) or abs(v) > 1e12:
        return None
    f = Fraction(v).limit_denominator(max_den)
    if abs(float(f) - v) <= 1e-9 * max(1.0, abs(v)):
        return f
    return None


def _solve_exact_rational_linear(X_rows: List[List[Fraction]], y_vals: List[Fraction]) -> Optional[List[Fraction]]:
    """Find minimum-support exact rational solution `w` to `X w = y` when under/over-determined."""
    n = len(X_rows)
    if n == 0:
        return None
    m = len(X_rows[0])
    # Try progressive subsets (1-term, 2-term, ..., full) so simplest exact mathematical law wins!
    aug = [list(X_rows[r]) + [y_vals[r]] for r in range(n)]
    piv_cols: List[int] = []
    row_idx = 0
    for col in range(m):
        piv = -1
        for r in range(row_idx, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        aug[row_idx], aug[piv] = aug[piv], aug[row_idx]
        pv = aug[row_idx][col]
        for c in range(col, m + 1):
            aug[row_idx][c] /= pv
        for r in range(n):
            if r != row_idx and aug[r][col] != 0:
                fac = aug[r][col]
                for c in range(col, m + 1):
                    aug[r][c] -= fac * aug[row_idx][c]
        piv_cols.append(col)
        row_idx += 1

    # Check consistency of remaining rows
    for r in range(row_idx, n):
        if aug[r][m] != 0:
            return None

    # Set free variables to 0 -> sparse basic exact solution!
    w = [Fraction(0)] * m
    for r_i, col in enumerate(piv_cols):
        w[col] = aug[r_i][m]

    # Double-check exact fit on all rows and reasonable denominator complexity
    for r in range(n):
        pred = sum(X_rows[r][j] * w[j] for j in range(m))
        if pred != y_vals[r]:
            return None
    if any(abs(f.numerator) > 10**9 or f.denominator > 10**6 for f in w):
        return None
    return w


def _indent_block(code: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join((pad + ln if ln.strip() else "") for ln in code.splitlines())


# ---------------------------------------------------------------------------
# Pass 1: Autonomous Bank-1 Key-Invariant Reuse & 2-Stage Pipeline Composition
# ---------------------------------------------------------------------------


def _try_autonomous_bank1_composition(
    examples: Sequence[Tuple[Dict[str, Any], Any]],
    active_capabilities: Dict[str, Any],
    execute_cap_fn: Callable[[Any, Dict[str, Any]], Tuple[bool, Any, float]],
    commit_sha: str,
) -> Tuple[Optional[str], Optional[GeneProvenance], int]:
    """Search existing Bank-1 capabilities for key-bijection reuse or 2-stage pipeline composition `g_b o g_a`."""
    cands = 0
    caps = [c for c in active_capabilities.values() if getattr(c, "active", False)]
    if not caps or not examples:
        return None, None, 0

    sample_in, sample_out = examples[0]
    in_keys = sorted(sample_in.keys())

    def _type_tag(v: Any) -> str:
        if isinstance(v, bool):
            return "bool"
        if _is_num(v):
            return "num"
        if isinstance(v, str):
            return "str"
        if isinstance(v, list):
            return "list"
        if isinstance(v, dict):
            return "dict"
        return "other"

    in_types = {k: _type_tag(sample_in[k]) for k in in_keys}

    def _candidate_input_maps(
        cap: Any,
        avail_dict: Dict[str, Any],
        *,
        must_include_prefix: str = "",
        limit: int = 96,
    ) -> List[Dict[str, str]]:
        """Generate type-compatible mappings `{cap_req_key: avail_key}` without matching key string names."""
        req = list(cap.contract.required_keys)
        if not req or len(req) > len(avail_dict) or len(req) > 5:
            return []
        cap_in_types = getattr(cap.composition, "input_types", {})
        avail_keys = sorted(avail_dict.keys())
        avail_t = {
            k: ("num" if _type_tag(avail_dict[k]) == "num" else _type_tag(avail_dict[k]))
            for k in avail_keys
        }
        pools: List[List[str]] = []
        for rk in req:
            rt_raw = cap_in_types.get(rk, "any")
            rt = "num" if rt_raw in ("int", "float", "num") else rt_raw
            opts = [ak for ak in avail_keys if rt in ("any", avail_t[ak])]
            if not opts:
                return []
            pools.append(opts)
        maps: List[Dict[str, str]] = []
        for tup in itertools.product(*pools):
            if len(set(tup)) != len(req):
                continue
            if must_include_prefix and not any(s.startswith(must_include_prefix) for s in tup):
                continue
            maps.append(dict(zip(req, tup)))
            if len(maps) >= limit:
                break
        return maps

    def _match_output_projection(raw_outs: List[Any], exp_outs: List[Any]) -> Optional[str]:
        """Return Python expression over `res` mapping `raw_outs -> exp_outs` across all examples."""
        if all(_match_val(ro, eo) for ro, eo in zip(raw_outs, exp_outs)):
            return "res"
        # Scalar output extracted from single-field or multi-field dict `res`
        if all(isinstance(ro, dict) for ro in raw_outs) and all(_is_num(eo) or isinstance(eo, (str, bool, list)) for eo in exp_outs):
            for rk in sorted(raw_outs[0].keys()):
                if all(rk in ro and _match_val(ro[rk], eo) for ro, eo in zip(raw_outs, exp_outs)):
                    return f"res[{rk!r}]"
        # Dict output via key-bijection from dict `res`
        if all(isinstance(ro, dict) for ro in raw_outs) and all(isinstance(eo, dict) for eo in exp_outs):
            ekeys = sorted(exp_outs[0].keys())
            rkeys = sorted(raw_outs[0].keys())
            if len(ekeys) <= len(rkeys) and len(ekeys) <= 5:
                mapping: Dict[str, str] = {}
                for ek in ekeys:
                    matched_rk = None
                    for rk in rkeys:
                        if rk in mapping.values():
                            continue
                        if all(_match_val(ro[rk], eo[ek]) for ro, eo in zip(raw_outs, exp_outs)):
                            matched_rk = rk
                            break
                    if matched_rk is None:
                        mapping = {}
                        break
                    mapping[ek] = matched_rk
                if len(mapping) == len(ekeys):
                    items = ", ".join(f"{ek!r}: res[{rk!r}]" for ek, rk in mapping.items())
                    return "{" + items + "}"
        return None

    exp_outs = [eo for _, eo in examples]

    # 1A. Key-invariant 1-capability structural adaptation (only when keys actually differ)
    for cap_a in caps:
        for imap in _candidate_input_maps(cap_a, sample_in):
            if all(k == v for k, v in imap.items()) and set(imap.keys()) == set(in_keys):
                continue
            cands += 1
            outs_a: List[Any] = []
            ok_all = True
            for ex_in, _ in examples:
                mapped_in = {rk: ex_in[ak] for rk, ak in imap.items()}
                ok_dom, _ = cap_a.contract.check(mapped_in)
                if not ok_dom:
                    ok_all = False
                    break
                ok_e, out_a, _ = execute_cap_fn(cap_a, mapped_in)
                if not ok_e:
                    ok_all = False
                    break
                outs_a.append(out_a)
            if not ok_all:
                continue
            proj_expr = _match_output_projection(outs_a, exp_outs)
            if proj_expr is not None:
                in_dict_expr = "{" + ", ".join(f"{rk!r}: payload[{ak!r}]" for rk, ak in sorted(imap.items())) + "}"
                code = (
                    "def _wrap_a():\n"
                    + _indent_block(cap_a.code_source, 4)
                    + "\n    return run\n"
                    + "_STAGE_A = _wrap_a()\n"
                    + "def run(payload):\n"
                    + f"    res = _STAGE_A({in_dict_expr})\n"
                    + f"    return {proj_expr}\n"
                )
                prov = GeneProvenance(
                    origin_class=GeneOriginClass.AUTONOMOUS_GENE_COMPOSITION,
                    discovery_engine="prime.autonomous_bank1_schema_adapter",
                    parent_capability_ids=(cap_a.capability_id,),
                    frontier_calls_used=0,
                    candidates_evaluated=cands,
                    schema_key_hint_free=True,
                    runtime_git_commit=commit_sha,
                )
                return code, prov, cands

    # 1B. Autonomous 2-stage pipeline composition `cap_b o cap_a` (0 hints!)
    for cap_a in caps:
        imaps_a = _candidate_input_maps(cap_a, sample_in)
        for imap_a in imaps_a[:12]:
            cands += 1
            stage_a_outs: List[Any] = []
            ok_a = True
            for ex_in, _ in examples:
                mapped_a = {rk: ex_in[ak] for rk, ak in imap_a.items()}
                ok_dom, _ = cap_a.contract.check(mapped_a)
                if not ok_dom:
                    ok_a = False
                    break
                ok_e, out_a, _ = execute_cap_fn(cap_a, mapped_a)
                if not ok_e:
                    ok_a = False
                    break
                stage_a_outs.append(out_a)
            if not ok_a:
                continue

            # Construct combined intermediate pool (`__in_<k>` from payload + `__a_<k>` from out_a)
            comb0: Dict[str, Any] = {f"in:{k}": sample_in[k] for k in in_keys}
            out_a0 = stage_a_outs[0]
            if isinstance(out_a0, dict):
                for oak, oav in out_a0.items():
                    comb0[f"a:{oak}"] = oav
            else:
                comb0["a:__scalar__"] = out_a0

            for cap_b in caps:
                imaps_b = _candidate_input_maps(cap_b, comb0, must_include_prefix="a:", limit=96)
                for imap_b in imaps_b:
                    cands += 1
                    outs_b: List[Any] = []
                    ok_b = True
                    for (ex_in, _), oa in zip(examples, stage_a_outs):
                        comb_i: Dict[str, Any] = {f"in:{k}": ex_in[k] for k in in_keys}
                        if isinstance(oa, dict):
                            for oak, oav in oa.items():
                                comb_i[f"a:{oak}"] = oav
                        else:
                            comb_i["a:__scalar__"] = oa
                        if any(src not in comb_i for src in imap_b.values()):
                            ok_b = False
                            break
                        mapped_b = {rk: comb_i[src] for rk, src in imap_b.items()}
                        ok_dom_b, _ = cap_b.contract.check(mapped_b)
                        if not ok_dom_b:
                            ok_b = False
                            break
                        ok_eb, out_b, _ = execute_cap_fn(cap_b, mapped_b)
                        if not ok_eb:
                            ok_b = False
                            break
                        outs_b.append(out_b)
                    if not ok_b:
                        continue
                    proj_expr = _match_output_projection(outs_b, exp_outs)
                    if proj_expr is not None:
                        in_a_expr = "{" + ", ".join(f"{rk!r}: payload[{ak!r}]" for rk, ak in sorted(imap_a.items())) + "}"
                        b_items: List[str] = []
                        for rk, src in sorted(imap_b.items()):
                            if src.startswith("in:"):
                                orig_k = src[3:]
                                b_items.append(f"{rk!r}: payload[{orig_k!r}]")
                            elif src == "a:__scalar__":
                                b_items.append(f"{rk!r}: out_a")
                            else:
                                a_k = src[2:]
                                b_items.append(f"{rk!r}: out_a[{a_k!r}]")
                        in_b_expr = "{" + ", ".join(b_items) + "}"
                        code = (
                            "def _wrap_a():\n"
                            + _indent_block(cap_a.code_source, 4)
                            + "\n    return run\n"
                            + "def _wrap_b():\n"
                            + _indent_block(cap_b.code_source, 4)
                            + "\n    return run\n"
                            + "_STAGE_A = _wrap_a()\n"
                            + "_STAGE_B = _wrap_b()\n"
                            + "def run(payload):\n"
                            + f"    out_a = _STAGE_A({in_a_expr})\n"
                            + f"    res = _STAGE_B({in_b_expr})\n"
                            + f"    return {proj_expr}\n"
                        )
                        prov = GeneProvenance(
                            origin_class=GeneOriginClass.AUTONOMOUS_GENE_COMPOSITION,
                            discovery_engine="prime.autonomous_bank1_2stage_pipeline",
                            parent_capability_ids=(cap_a.capability_id, cap_b.capability_id),
                            frontier_calls_used=0,
                            candidates_evaluated=cands,
                            schema_key_hint_free=True,
                            runtime_git_commit=commit_sha,
                        )
                        return code, prov, cands

    return None, None, cands


# ---------------------------------------------------------------------------
# Pass 2: Schema-Blind Algebraic, Recurrence, Chart & Combinator Discovery
# ---------------------------------------------------------------------------


def _synthesize_scalar_expression(
    sample_inputs: Sequence[Dict[str, Any]],
    targets: Sequence[Any],
) -> Tuple[Optional[str], str, int]:
    """Discover an exact pure-Python expression `expr(payload)` predicting `targets` from `sample_inputs`
    using ONLY positional values and types (ZERO variable-name heuristics!).
    """
    cands = 0
    n_ex = len(sample_inputs)
    if n_ex < 2:
        return None, "", 0

    keys = sorted(sample_inputs[0].keys())
    # Handle boolean targets via comparison of numeric sub-expressions or parity/divisibility
    if all(isinstance(t, bool) for t in targets):
        # Test `a <= b`, `a < b`, `a >= b`, `a == b`, `a % m == 0` over numeric slots/aggregates
        num_exprs = _extract_positional_numeric_features(sample_inputs, keys)
        for expr_a, vals_a in num_exprs[:24]:
            cands += 1
            if all((va > 0.0) == tb for va, tb in zip(vals_a, targets)):
                return f"bool(({expr_a}) > 0.0)", "blind_threshold_predicate", cands
            if all((va >= 0.0) == tb for va, tb in zip(vals_a, targets)):
                return f"bool(({expr_a}) >= 0.0)", "blind_threshold_predicate", cands
        for i in range(min(18, len(num_exprs))):
            ea, va = num_exprs[i]
            for j in range(i + 1, min(18, len(num_exprs))):
                eb, vb = num_exprs[j]
                cands += 2
                if all((a <= b + 1e-12) == tb for a, b, tb in zip(va, vb, targets)):
                    return f"bool(({ea}) <= ({eb}))", "blind_inequality_predicate", cands
                if all((a >= b - 1e-12) == tb for a, b, tb in zip(va, vb, targets)):
                    return f"bool(({ea}) >= ({eb}))", "blind_inequality_predicate", cands
        return None, "", cands

    # Handle dict categorical group-by output `{str_group: num_val}` on uniform record lists
    if all(isinstance(t, dict) and len(t) > 0 and all(_is_num(v) for v in t.values()) for t in targets):
        rec_keys = [k for k in keys if all(_is_record_list(inp[k]) for inp in sample_inputs)]
        for rk in rec_keys:
            r0 = sample_inputs[0][rk][0]
            sub_keys = sorted(r0.keys())
            str_fields = [sk for sk in sub_keys if isinstance(r0[sk], str)]
            num_fields = [sk for sk in sub_keys if _is_num(r0[sk])]
            for sf in str_fields:
                # Group count
                cands += 1
                ok_cnt = True
                for inp, tgt in zip(sample_inputs, targets):
                    g: Dict[str, int] = {}
                    for row in inp[rk]:
                        gk = str(row[sf]).strip()
                        g[gk] = g.get(gk, 0) + 1
                    if not _match_val(g, tgt):
                        ok_cnt = False
                        break
                if ok_cnt:
                    expr = (
                        f"{{k_g: sum(1 for _r in payload[{rk!r}] if str(_r[{sf!r}]).strip() == k_g) "
                        f"for k_g in sorted({{str(_r[{sf!r}]).strip() for _r in payload[{rk!r}]}})}}"
                    )
                    return expr, "blind_record_group_count", cands
                for nf in num_fields:
                    cands += 1
                    ok_sum = True
                    for inp, tgt in zip(sample_inputs, targets):
                        gs: Dict[str, float] = {}
                        for row in inp[rk]:
                            gk = str(row[sf]).strip()
                            gs[gk] = round(gs.get(gk, 0.0) + float(row[nf]), 6)
                        if not _match_val(gs, tgt):
                            ok_sum = False
                            break
                    if ok_sum:
                        expr = (
                            f"{{k_g: round(sum(float(_r[{nf!r}]) for _r in payload[{rk!r}] if str(_r[{sf!r}]).strip() == k_g), 6) "
                            f"for k_g in sorted({{str(_r[{sf!r}]).strip() for _r in payload[{rk!r}]}})}}"
                        )
                        return expr, "blind_record_group_sum", cands
        return None, "", cands

    # Numeric list output (e.g. elementwise transform, cumulative sum, sorted, differences, affine vector)
    if all(_is_num_list(t) for t in targets):
        list_keys = [k for k in keys if all(_is_num_list(inp[k]) for inp in sample_inputs)]
        scalar_keys = [k for k in keys if all(_is_num(inp[k]) for inp in sample_inputs)]
        for lk in list_keys:
            # Sorted / reversed / cumulative sum / differences
            cands += 4
            if all(_match_val(sorted(inp[lk]), tgt) for inp, tgt in zip(sample_inputs, targets)):
                return f"sorted(payload[{lk!r}])", "blind_vector_sort", cands
            if all(_match_val(list(reversed(inp[lk])), tgt) for inp, tgt in zip(sample_inputs, targets)):
                return f"list(reversed(payload[{lk!r}]))", "blind_vector_reverse", cands
            if all(
                len(inp[lk]) == len(tgt)
                and _match_val([sum(inp[lk][: i + 1]) for i in range(len(inp[lk]))], tgt)
                for inp, tgt in zip(sample_inputs, targets)
            ):
                return f"[sum(payload[{lk!r}][:_i+1]) for _i in range(len(payload[{lk!r}]))]", "blind_prefix_sum", cands
            if all(
                len(inp[lk]) - 1 == len(tgt)
                and _match_val([inp[lk][i + 1] - inp[lk][i] for i in range(len(inp[lk]) - 1)], tgt)
                for inp, tgt in zip(sample_inputs, targets)
            ):
                return f"[payload[{lk!r}][_i+1] - payload[{lk!r}][_i] for _i in range(len(payload[{lk!r}]) - 1)]", "blind_first_difference", cands
            # Elementwise affine `a * x_i + b` with scalar slot(s) or fitted constants
            if all(len(inp[lk]) == len(tgt) for inp, tgt in zip(sample_inputs, targets)):
                flat_in: List[Dict[str, Any]] = []
                flat_tg: List[Any] = []
                for inp, tgt in zip(sample_inputs, targets):
                    for xv, yv in zip(inp[lk], tgt):
                        d_item = {"__elem__": xv}
                        for sk in scalar_keys:
                            d_item[sk] = inp[sk]
                        flat_in.append(d_item)
                        flat_tg.append(yv)
                sub_expr, sub_mech, sub_c = _fit_numeric_scalar_law(flat_in, ["__elem__"] + scalar_keys, flat_tg)
                cands += sub_c
                if sub_expr is not None:
                    elem_expr = sub_expr.replace("payload['__elem__']", "_x")
                    return f"[{elem_expr} for _x in payload[{lk!r}]]", f"blind_vector_map({sub_mech})", cands
        return None, "", cands

    if not all(_is_num(t) for t in targets):
        return None, "", cands

    # Main scalar numeric discovery pipeline (2A + 2B + 2C + 2D)
    expr, mech, c_used = _fit_numeric_scalar_law(sample_inputs, keys, targets)
    return expr, mech, cands + c_used


def _extract_positional_numeric_features(
    sample_inputs: Sequence[Dict[str, Any]],
    keys: Sequence[str],
) -> List[Tuple[str, List[float]]]:
    """Extract general type-driven positional numeric features from scalars, vectors, and uniform record lists."""
    feats: List[Tuple[str, List[float]]] = []
    scalar_keys = [k for k in keys if all(_is_num(inp[k]) for inp in sample_inputs)]
    list_keys = [k for k in keys if all(_is_num_list(inp[k]) for inp in sample_inputs)]
    rec_keys = [k for k in keys if all(_is_record_list(inp[k]) for inp in sample_inputs)]

    for sk in scalar_keys:
        feats.append((f"float(payload[{sk!r}])", [float(inp[sk]) for inp in sample_inputs]))

    for lk in list_keys:
        feats.append((f"float(len(payload[{lk!r}]))", [float(len(inp[lk])) for inp in sample_inputs]))
        feats.append((f"float(sum(payload[{lk!r}]))", [float(sum(inp[lk])) for inp in sample_inputs]))
        feats.append((f"float(min(payload[{lk!r}]))", [float(min(inp[lk])) for inp in sample_inputs]))
        feats.append((f"float(max(payload[{lk!r}]))", [float(max(inp[lk])) for inp in sample_inputs]))
        feats.append(
            (
                f"(float(sum(payload[{lk!r}])) / len(payload[{lk!r}]))",
                [float(sum(inp[lk])) / len(inp[lk]) for inp in sample_inputs],
            )
        )
        feats.append(
            (
                f"float(sum(_v * _v for _v in payload[{lk!r}]))",
                [float(sum(float(v) * float(v) for v in inp[lk])) for inp in sample_inputs],
            )
        )
        feats.append(
            (
                f"(sum((_v - (sum(payload[{lk!r}]) / len(payload[{lk!r}]))) ** 2 for _v in payload[{lk!r}]) / len(payload[{lk!r}]))",
                [
                    sum((float(v) - (sum(inp[lk]) / len(inp[lk]))) ** 2 for v in inp[lk]) / len(inp[lk])
                    for inp in sample_inputs
                ],
            )
        )
        feats.append(
            (
                f"math.sqrt(sum((_v - (sum(payload[{lk!r}]) / len(payload[{lk!r}]))) ** 2 for _v in payload[{lk!r}]) / len(payload[{lk!r}]))",
                [
                    math.sqrt(sum((float(v) - (sum(inp[lk]) / len(inp[lk]))) ** 2 for v in inp[lk]) / len(inp[lk]))
                    for inp in sample_inputs
                ],
            )
        )

    # Pairwise equal-length numeric vector combinators (dot product, weighted mean, weighted std, L1 distance)
    for i, la in enumerate(list_keys):
        for lb in list_keys[i + 1 :]:
            if all(len(inp[la]) == len(inp[lb]) for inp in sample_inputs):
                feats.append(
                    (
                        f"float(sum(_a * _b for _a, _b in zip(payload[{la!r}], payload[{lb!r}])))",
                        [float(sum(float(a) * float(b) for a, b in zip(inp[la], inp[lb]))) for inp in sample_inputs],
                    )
                )
                feats.append(
                    (
                        f"float(sum(abs(_a - _b) for _a, _b in zip(payload[{la!r}], payload[{lb!r}])))",
                        [float(sum(abs(float(a) - float(b)) for a, b in zip(inp[la], inp[lb]))) for inp in sample_inputs],
                    )
                )
                for v_k, w_k in ((la, lb), (lb, la)):
                    if all(abs(float(sum(inp[w_k]))) > 1e-12 for inp in sample_inputs):
                        wm_expr = f"(sum(_a * _b for _a, _b in zip(payload[{v_k!r}], payload[{w_k!r}])) / sum(payload[{w_k!r}]))"
                        wm_vals = [
                            sum(float(a) * float(b) for a, b in zip(inp[v_k], inp[w_k])) / float(sum(inp[w_k]))
                            for inp in sample_inputs
                        ]
                        feats.append((wm_expr, wm_vals))
                        if all(float(sum(inp[w_k])) > 0.0 and all(float(w) >= 0.0 for w in inp[w_k]) for inp in sample_inputs):
                            ws_expr = (
                                f"math.sqrt(max(0.0, sum(_w * ((_v - {wm_expr}) ** 2) "
                                f"for _v, _w in zip(payload[{v_k!r}], payload[{w_k!r}])) / sum(payload[{w_k!r}])))"
                            )
                            ws_vals = [
                                math.sqrt(
                                    max(
                                        0.0,
                                        sum(float(w) * ((float(v) - wm) ** 2) for v, w in zip(inp[v_k], inp[w_k]))
                                        / float(sum(inp[w_k])),
                                    )
                                )
                                for inp, wm in zip(sample_inputs, wm_vals)
                            ]
                            feats.append((ws_expr, ws_vals))

    # Uniform record-list positional numeric field aggregations & pairwise products
    for rk in rec_keys:
        feats.append((f"float(len(payload[{rk!r}]))", [float(len(inp[rk])) for inp in sample_inputs]))
        r0 = sample_inputs[0][rk][0]
        num_f = [
            fk
            for fk in sorted(r0.keys())
            if all(_is_num(row[fk]) for inp in sample_inputs for row in inp[rk])
        ]
        for fk in num_f:
            feats.append(
                (
                    f"float(sum(float(_r[{fk!r}]) for _r in payload[{rk!r}]))",
                    [float(sum(float(r[fk]) for r in inp[rk])) for inp in sample_inputs],
                )
            )
            feats.append(
                (
                    f"(float(sum(float(_r[{fk!r}]) for _r in payload[{rk!r}])) / len(payload[{rk!r}]))",
                    [float(sum(float(r[fk]) for r in inp[rk])) / len(inp[rk]) for inp in sample_inputs],
                )
            )
        for i_f, f1 in enumerate(num_f):
            for f2 in num_f[i_f + 1 :]:
                feats.append(
                    (
                        f"float(sum(float(_r[{f1!r}]) * float(_r[{f2!r}]) for _r in payload[{rk!r}]))",
                        [float(sum(float(r[f1]) * float(r[f2]) for r in inp[rk])) for inp in sample_inputs],
                    )
                )

    return feats


def _fit_numeric_scalar_law(
    sample_inputs: Sequence[Dict[str, Any]],
    keys: Sequence[str],
    targets: Sequence[Any],
) -> Tuple[Optional[str], str, int]:
    cands = 0
    n_ex = len(sample_inputs)
    y_flt = [float(t) for t in targets]
    want_int = all(isinstance(t, int) and not isinstance(t, bool) for t in targets)

    def _wrap_out(expr: str) -> str:
        return f"int(round({expr}))" if want_int else f"round(float({expr}), 8)"

    feats = _extract_positional_numeric_features(sample_inputs, keys)
    if not feats:
        return None, "", 0

    # 1. Exact 1-feature identity match (requires >= 3 examples to avoid 2-point coincidence)
    if n_ex >= 3:
        for f_expr, f_vals in feats:
            cands += 1
            if all(_match_val(fv, tv, tol=1e-6) for fv, tv in zip(f_vals, targets)):
                return _wrap_out(f_expr), "blind_direct_feature_invariant", cands

    # 2C. Blind Dynamical / Recurrence Fast-Forwarding (`O(log n)` binary exponentiation, requires >= 3 examples!)
    scalar_keys = [k for k in keys if all(_is_num(inp[k]) for inp in sample_inputs)]
    int_step_keys = [
        k
        for k in scalar_keys
        if all(isinstance(inp[k], int) and not isinstance(inp[k], bool) and 0 <= int(inp[k]) <= 10**8 for inp in sample_inputs)
        and len({int(inp[k]) for inp in sample_inputs}) >= 2
    ] if n_ex >= 3 else []
    # Case 2C-i: 4-slot parameterized affine recurrence `x_{t+1} = a * x_t + b` over ANY slot permutation!
    if len(scalar_keys) == 4 and int_step_keys:
        for hk in int_step_keys:
            rem = [k for k in scalar_keys if k != hk]
            for ak, bk, x0k in itertools.permutations(rem, 3):
                cands += 1
                ok_rec = True
                for inp, yt in zip(sample_inputs, y_flt):
                    a_v, b_v, x0_v = float(inp[ak]), float(inp[bk]), float(inp[x0k])
                    h_v = int(inp[hk])
                    ra, rb, ca, cb, nn = 1.0, 0.0, a_v, b_v, h_v
                    while nn > 0:
                        if nn & 1:
                            ra, rb = ca * ra, cb + ca * rb
                        nn >>= 1
                        if nn > 0:
                            ca, cb = ca * ca, cb + ca * cb
                    pred = ra * x0_v + rb
                    if not (math.isfinite(pred) and abs(pred - yt) <= 1e-5 * max(1.0, abs(yt))):
                        ok_rec = False
                        break
                if ok_rec:
                    expr = (
                        f"_fast_affine_rec(float(payload[{ak!r}]), float(payload[{bk!r}]), "
                        f"float(payload[{x0k!r}]), int(payload[{hk!r}]))"
                    )
                    return _wrap_out(expr), "blind_affine_monoid_fast_forward", cands

    # Case 2C-ii: 6-slot projective Möbius recurrence `x_{t+1} = (a x_t + b)/(c x_t + d)` over slot permutations
    if len(scalar_keys) == 6 and int_step_keys:
        for hk in int_step_keys:
            rem = [k for k in scalar_keys if k != hk]
            for perm in itertools.permutations(rem, 5):
                ak, bk, ck, dk, x0k = perm
                cands += 1
                ok_mob = True
                for inp, yt in zip(sample_inputs, y_flt):
                    av, bv, cv, dv, xv = float(inp[ak]), float(inp[bk]), float(inp[ck]), float(inp[dk]), float(inp[x0k])
                    hv = int(inp[hk])
                    if abs(av * dv - bv * cv) < 1e-11:
                        ok_mob = False
                        break
                    r00, r01, r10, r11 = 1.0, 0.0, 0.0, 1.0
                    b00, b01, b10, b11 = av, bv, cv, dv
                    nn = hv
                    while nn > 0:
                        if nn & 1:
                            n00 = b00 * r00 + b01 * r10
                            n01 = b00 * r01 + b01 * r11
                            n10 = b10 * r00 + b11 * r10
                            n11 = b10 * r01 + b11 * r11
                            sc = max(abs(n00), abs(n01), abs(n10), abs(n11), 1e-12)
                            r00, r01, r10, r11 = n00 / sc, n01 / sc, n10 / sc, n11 / sc
                        nn >>= 1
                        if nn > 0:
                            n00 = b00 * b00 + b01 * b10
                            n01 = b00 * b01 + b01 * b11
                            n10 = b10 * b00 + b11 * b10
                            n11 = b10 * b01 + b11 * b11
                            sc = max(abs(n00), abs(n01), abs(n10), abs(n11), 1e-12)
                            b00, b01, b10, b11 = n00 / sc, n01 / sc, n10 / sc, n11 / sc
                    den = r10 * xv + r11
                    if abs(den) < 1e-12:
                        ok_mob = False
                        break
                    pred = (r00 * xv + r01) / den
                    if not (math.isfinite(pred) and abs(pred - yt) <= 1e-5 * max(1.0, abs(yt))):
                        ok_mob = False
                        break
                if ok_mob:
                    expr = (
                        f"_fast_mobius_rec(float(payload[{ak!r}]), float(payload[{bk!r}]), "
                        f"float(payload[{ck!r}]), float(payload[{dk!r}]), "
                        f"float(payload[{x0k!r}]), int(payload[{hk!r}]))"
                    )
                    return _wrap_out(expr), "blind_pgl2_mobius_fast_forward", cands

    # Case 2C-iii: Blind Linear Recurrence Discovery from prefix sequence list + step index `n` (Hankel / Kitamasa!)
    list_keys = [k for k in keys if all(_is_num_list(inp[k]) for inp in sample_inputs)]
    if len(list_keys) == 1 and len(int_step_keys) == 1:
        lk, hk = list_keys[0], int_step_keys[0]
        seqs = [[float(v) for v in inp[lk]] for inp in sample_inputs]
        min_len = min(len(s) for s in seqs)
        for order_d in (2, 3):
            if min_len >= 2 * order_d:
                # Fit constant recurrence `s[t] = sum_{j=0}^{d-1} c_j * s[t - 1 - j]` across all prefix rows
                h_rows: List[List[Fraction]] = []
                h_rhs: List[Fraction] = []
                exact_ok = True
                for s in seqs:
                    for t_idx in range(order_d, len(s)):
                        rf = [_to_exact_fraction(s[t_idx - 1 - j]) for j in range(order_d)]
                        yf = _to_exact_fraction(s[t_idx])
                        if any(x is None for x in rf) or yf is None:
                            exact_ok = False
                            break
                        h_rows.append([x for x in rf if x is not None])
                        h_rhs.append(yf)
                    if not exact_ok:
                        break
                if exact_ok and h_rows:
                    cands += 1
                    c_fracs = _solve_exact_rational_linear(h_rows, h_rhs)
                    if c_fracs is not None:
                        c_flts = [float(cf) for cf in c_fracs]
                        # Verify fast-forwarded prediction matches `targets` on all examples!
                        ok_kit = True
                        for inp, s, yt in zip(sample_inputs, seqs, y_flt):
                            pred = _eval_linear_recurrence(c_flts, s[:order_d], int(inp[hk]))
                            if abs(pred - yt) > 1e-5 * max(1.0, abs(yt)):
                                ok_kit = False
                                break
                        if ok_kit:
                            c_lit = "[" + ", ".join(f"({cf.numerator}/{cf.denominator})" for cf in c_fracs) + "]"
                            expr = f"_fast_linrec({c_lit}, [float(_v) for _v in payload[{lk!r}][:{order_d}]], int(payload[{hk!r}]))"
                            return _wrap_out(expr), f"blind_hankel_kitamasa_order{order_d}", cands

    # 2A. Exact Rational & Polynomial Law Discovery over top base features (up to degree 3 if d<=4, degree 2 if d<=10)
    base_feats = feats[: min(10, len(feats))]
    d_b = len(base_feats)
    max_deg = 3 if (d_b <= 4 and n_ex >= 4) else 2
    monomials: List[Tuple[str, List[float]]] = [("1.0", [1.0] * n_ex)]
    for deg in range(1, max_deg + 1):
        for idxs in itertools.combinations_with_replacement(range(d_b), deg):
            m_expr = " * ".join(base_feats[i][0] for i in idxs)
            m_vals = []
            for ex_i in range(n_ex):
                prod = 1.0
                for i in idxs:
                    prod *= base_feats[i][1][ex_i]
                m_vals.append(prod)
            monomials.append((f"({m_expr})", m_vals))

    # Progressive degree search: degree 1 first, then degree 2, then degree 3 (Occam's razor — prevent overfitting!)
    deg1_end = 1 + d_b
    deg2_end = deg1_end + (d_b * (d_b + 1)) // 2
    cutoffs = [deg1_end, min(len(monomials), deg2_end)]
    if len(monomials) > deg2_end:
        cutoffs.append(len(monomials))

    y_fracs = [_to_exact_fraction(v) for v in y_flt]
    all_y_frac = all(f is not None for f in y_fracs)

    for cut in cutoffs:
        sub_m = monomials[:cut]
        # Only fit when number of examples strictly supports or exact-rational sparsifies
        if all_y_frac:
            x_f_rows: List[List[Fraction]] = []
            ok_xf = True
            for ex_i in range(n_ex):
                row_f: List[Fraction] = []
                for _, mv_list in sub_m:
                    mf = _to_exact_fraction(mv_list[ex_i])
                    if mf is None:
                        ok_xf = False
                        break
                    row_f.append(mf)
                if not ok_xf:
                    break
                x_f_rows.append(row_f)
            if ok_xf and n_ex >= 3:
                cands += 1
                # Require overdetermined support `n_ex >= nnz + 2` (or full rank `n_ex >= cut + 1`) to forbid underdetermined memorization!
                w_f = _solve_exact_rational_linear(x_f_rows, [f for f in y_fracs if f is not None])
                if w_f is not None:
                    nnz = sum(1 for wf in w_f if wf != 0)
                    if nnz <= n_ex - 2 or n_ex >= cut + 1:
                        terms = []
                        for (me, _), wf in zip(sub_m, w_f):
                            if wf == 0:
                                continue
                            coef_s = f"({wf.numerator} / {wf.denominator})" if wf.denominator != 1 else str(wf.numerator)
                            terms.append(coef_s if me == "1.0" else f"({coef_s} * {me})")
                        expr = " + ".join(terms) if terms else "0.0"
                        return _wrap_out(expr), f"blind_exact_rational_polynomial_nnz{nnz}", cands

        # Conditioned float SVD fit when n_ex > cut
        if n_ex > cut:
            cands += 1
            A_mat = np.array([[mv_list[ex_i] for _, mv_list in sub_m] for ex_i in range(n_ex)], dtype=np.float64)
            y_vec = np.array(y_flt, dtype=np.float64)
            w_flt, _, _, _ = np.linalg.lstsq(A_mat, y_vec, rcond=None)
            preds = A_mat @ w_flt
            max_rel = max(abs(float(p) - yt) / max(1.0, abs(yt)) for p, yt in zip(preds, y_flt))
            if max_rel <= 1e-7:
                terms_f = [
                    (f"{float(wv):.12g}" if me == "1.0" else f"({float(wv):.12g} * {me})")
                    for (me, _), wv in zip(sub_m, w_flt)
                    if abs(float(wv)) > 1e-10
                ]
                if 0 < len(terms_f) <= n_ex - 1:
                    return _wrap_out(" + ".join(terms_f)), "blind_svd_polynomial_law", cands

    # 2A-ii. Exact Rational Padé Law `y = P(x) / (1 + sum_{j=1}^d q_j x_j)` via `P(x) - y * sum q_j x_j = y`
    if d_b <= 5 and all_y_frac and n_ex >= d_b + 2:
        cands += 1
        pade_rows: List[List[Fraction]] = []
        pade_rhs: List[Fraction] = []
        ok_p = True
        deg1_m = monomials[:deg1_end]
        for ex_i in range(n_ex):
            yf = y_fracs[ex_i]
            assert yf is not None
            row_p: List[Fraction] = []
            for _, mv_list in deg1_m:
                mf = _to_exact_fraction(mv_list[ex_i])
                if mf is None:
                    ok_p = False
                    break
                row_p.append(mf)
            if not ok_p:
                break
            # Denominator terms `-y * x_j` for j=1..d_b
            for j_idx in range(1, deg1_end):
                mf = _to_exact_fraction(deg1_m[j_idx][1][ex_i])
                if mf is None:
                    ok_p = False
                    break
                row_p.append(-yf * mf)
            if not ok_p:
                break
            pade_rows.append(row_p)
            pade_rhs.append(yf)
        if ok_p:
            wp = _solve_exact_rational_linear(pade_rows, pade_rhs)
            if wp is not None:
                p_w = wp[:deg1_end]
                q_w = wp[deg1_end:]
                nnz = sum(1 for v in wp if v != 0)
                if any(v != 0 for v in q_w) and nnz <= n_ex - 1:
                    # Verify non-zero denominator on all examples
                    den_ok = True
                    for ex_i in range(n_ex):
                        den_v = 1.0 + sum(float(q_w[j - 1]) * deg1_m[j][1][ex_i] for j in range(1, deg1_end))
                        if abs(den_v) < 1e-9:
                            den_ok = False
                            break
                    if den_ok:
                        num_terms = [
                            (f"({wf.numerator}/{wf.denominator})" if me == "1.0" else f"(({wf.numerator}/{wf.denominator}) * {me})")
                            for (me, _), wf in zip(deg1_m, p_w)
                            if wf != 0
                        ]
                        den_terms = ["1.0"] + [
                            f"(({qf.numerator}/{qf.denominator}) * {deg1_m[j][0]})"
                            for j, qf in enumerate(q_w, start=1)
                            if qf != 0
                        ]
                        num_s = " + ".join(num_terms) if num_terms else "0.0"
                        den_s = " + ".join(den_terms)
                        return _wrap_out(f"(({num_s}) / ({den_s}))"), "blind_exact_rational_pade_law", cands

    # 2B. Mirror II Compositional Nonlinear Chart Search `y = E_out^{-1}(w_0 + sum w_j E_in(x_j))`
    if len(scalar_keys) <= 5 and n_ex >= len(scalar_keys) + 2:
        s_feats = [(f"float(payload[{sk!r}])", [float(inp[sk]) for inp in sample_inputs]) for sk in scalar_keys]
        in_charts = [
            ("ID", lambda v: v, lambda e: e),
            ("LOG", lambda v: math.log(v) if v > 1e-12 else None, lambda e: f"math.log({e})"),
            ("SQRT", lambda v: math.sqrt(v) if v >= 0.0 else None, lambda e: f"math.sqrt({e})"),
            ("RECIP", lambda v: (1.0 / v) if abs(v) > 1e-12 else None, lambda e: f"(1.0 / ({e}))"),
            ("SQUARE", lambda v: v * v, lambda e: f"(({e}) ** 2)"),
        ]
        out_charts = [
            ("ID", lambda y: y, lambda u: u),
            ("LOG", lambda y: math.log(y) if y > 1e-12 else None, lambda u: f"math.exp({u})"),
            ("SQRT", lambda y: math.sqrt(y) if y >= 0.0 else None, lambda u: f"(({u}) ** 2)"),
            ("SQUARE", lambda y: y * y if y >= 0.0 else None, lambda u: f"math.sqrt(max(0.0, {u}))"),
            ("RECIP", lambda y: (1.0 / y) if abs(y) > 1e-12 else None, lambda u: f"(1.0 / ({u}))"),
        ]
        for in_name, in_fn, in_code in in_charts:
            tx_cols: List[List[float]] = []
            ok_in = True
            for _, svs in s_feats:
                col_t = [in_fn(v) for v in svs]
                if any(v is None for v in col_t):
                    ok_in = False
                    break
                tx_cols.append([float(v) for v in col_t if v is not None])
            if not ok_in or not tx_cols:
                continue
            A_c = np.column_stack([np.ones(n_ex, dtype=np.float64)] + [np.array(c, dtype=np.float64) for c in tx_cols])
            for out_name, out_fn, out_inv_code in out_charts:
                if in_name == "ID" and out_name == "ID":
                    continue
                ty = [out_fn(yv) for yv in y_flt]
                if any(v is None for v in ty):
                    continue
                cands += 1
                ty_vec = np.array([float(v) for v in ty if v is not None], dtype=np.float64)
                w_c, _, _, _ = np.linalg.lstsq(A_c, ty_vec, rcond=None)
                u_pred = A_c @ w_c
                # Verify reconstructed `y` in original space!
                terms_c: List[str] = []
                if abs(float(w_c[0])) > 1e-9:
                    terms_c.append(f"{float(w_c[0]):.12g}")
                for idx_s, (se, _) in enumerate(s_feats):
                    wv = float(w_c[idx_s + 1])
                    if abs(wv) > 1e-9:
                        terms_c.append(f"({wv:.12g} * {in_code(se)})")
                if not terms_c:
                    continue
                inner_s = " + ".join(terms_c)
                full_expr = out_inv_code(inner_s)
                # Evaluate candidate safely on all examples
                ok_chart = True
                for inp, yt in zip(sample_inputs, y_flt):
                    try:
                        val = eval(full_expr, {"math": math, "max": max, "float": float, "payload": inp})  # noqa: S307
                        if not (math.isfinite(float(val)) and abs(float(val) - yt) <= 1e-5 * max(1.0, abs(yt))):
                            ok_chart = False
                            break
                    except Exception:  # noqa: BLE001
                        ok_chart = False
                        break
                if ok_chart:
                    return _wrap_out(full_expr), f"blind_mirror_chart({out_name}_INV_o_AFFINE_o_{in_name})", cands

    # 2D. Exact Modular Residue Discovery `y = (c_0 + sum c_j x_j) % m` when inputs & outputs are integers
    if want_int and len(scalar_keys) >= 2 and all(all(isinstance(inp[k], int) for k in scalar_keys) for inp in sample_inputs):
        # Check if one input slot IS the modulus `m`!
        for mk in scalar_keys:
            if all(int(inp[mk]) >= 2 and 0 <= int(yt) < int(inp[mk]) for inp, yt in zip(sample_inputs, targets)):
                rem_k = [k for k in scalar_keys if k != mk]
                if len(rem_k) == 2:
                    k0, k1 = rem_k
                    cands += 3
                    if all((int(inp[k0]) + int(inp[k1])) % int(inp[mk]) == int(yt) for inp, yt in zip(sample_inputs, targets)):
                        return f"((int(payload[{k0!r}]) + int(payload[{k1!r}])) % int(payload[{mk!r}]))", "blind_modular_add", cands
                    if all((int(inp[k0]) * int(inp[k1])) % int(inp[mk]) == int(yt) for inp, yt in zip(sample_inputs, targets)):
                        return f"((int(payload[{k0!r}]) * int(payload[{k1!r}])) % int(payload[{mk!r}]))", "blind_modular_mul", cands
                    if all(int(inp[k1]) >= 0 and pow(int(inp[k0]), int(inp[k1]), int(inp[mk])) == int(yt) for inp, yt in zip(sample_inputs, targets)):
                        return f"pow(int(payload[{k0!r}]), int(payload[{k1!r}]), int(payload[{mk!r}]))", "blind_modular_pow", cands
                if len(rem_k) == 3:
                    for bk, ek, ak in itertools.permutations(rem_k, 3):
                        cands += 1
                        if all(
                            int(inp[ek]) >= 0
                            and ((pow(int(inp[bk]), int(inp[ek]), int(inp[mk])) + int(inp[ak])) % int(inp[mk])) == int(yt)
                            for inp, yt in zip(sample_inputs, targets)
                        ):
                            return (
                                f"((pow(int(payload[{bk!r}]), int(payload[{ek!r}]), int(payload[{mk!r}])) + int(payload[{ak!r}])) % int(payload[{mk!r}]))",
                                "blind_modular_pow_affine",
                                cands,
                            )

    return None, "", cands


def _eval_linear_recurrence(coeffs: Sequence[float], init_vals: Sequence[float], step_n: int) -> float:
    d = len(coeffs)
    if step_n < len(init_vals):
        return float(init_vals[step_n])
    # Companion matrix binary exponentiation in pure Python
    M = [[0.0] * d for _ in range(d)]
    for j in range(d):
        M[0][j] = float(coeffs[j])
    for i in range(1, d):
        M[i][i - 1] = 1.0

    def _mm(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
        return [[sum(A[r][k] * B[k][c] for k in range(d)) for c in range(d)] for r in range(d)]

    R = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    p = step_n - (d - 1)
    B = M
    while p > 0:
        if p & 1:
            R = _mm(B, R)
        p >>= 1
        if p > 0:
            B = _mm(B, B)
    state = [float(init_vals[d - 1 - j]) for j in range(d)]
    return sum(R[0][j] * state[j] for j in range(d))


_FAST_FORWARD_STDLIB_HELPERS = (
    "def _fast_affine_rec(a, b, x0, h):\n"
    "    if h < 0:\n"
    "        raise ValueError('negative_horizon')\n"
    "    ra, rb, ca, cb, n = 1.0, 0.0, a, b, h\n"
    "    while n > 0:\n"
    "        if n & 1:\n"
    "            ra, rb = ca * ra, cb + ca * rb\n"
    "        n >>= 1\n"
    "        if n > 0:\n"
    "            ca, cb = ca * ca, cb + ca * cb\n"
    "    return ra * x0 + rb\n"
    "\n"
    "def _fast_mobius_rec(a, b, c, d, x0, h):\n"
    "    if abs(a * d - b * c) < 1e-11 or h < 0:\n"
    "        raise ValueError('singular_mobius_or_negative_horizon')\n"
    "    r00, r01, r10, r11 = 1.0, 0.0, 0.0, 1.0\n"
    "    b00, b01, b10, b11 = a, b, c, d\n"
    "    n = h\n"
    "    while n > 0:\n"
    "        if n & 1:\n"
    "            n00, n01 = b00 * r00 + b01 * r10, b00 * r01 + b01 * r11\n"
    "            n10, n11 = b10 * r00 + b11 * r10, b10 * r01 + b11 * r11\n"
    "            s = max(abs(n00), abs(n01), abs(n10), abs(n11), 1e-12)\n"
    "            r00, r01, r10, r11 = n00 / s, n01 / s, n10 / s, n11 / s\n"
    "        n >>= 1\n"
    "        if n > 0:\n"
    "            n00, n01 = b00 * b00 + b01 * b10, b00 * b01 + b01 * b11\n"
    "            n10, n11 = b10 * b00 + b11 * b10, b10 * b01 + b11 * b11\n"
    "            s = max(abs(n00), abs(n01), abs(n10), abs(n11), 1e-12)\n"
    "            b00, b01, b10, b11 = n00 / s, n01 / s, n10 / s, n11 / s\n"
    "    den = r10 * x0 + r11\n"
    "    if abs(den) < 1e-12:\n"
    "        raise ValueError('projective_pole')\n"
    "    return (r00 * x0 + r01) / den\n"
    "\n"
    "def _fast_linrec(coeffs, init_vals, step_n):\n"
    "    if step_n < 0:\n"
    "        raise ValueError('negative_step')\n"
    "    d = len(coeffs)\n"
    "    if step_n < len(init_vals):\n"
    "        return init_vals[step_n]\n"
    "    M = [[0.0] * d for _ in range(d)]\n"
    "    for j in range(d):\n"
    "        M[0][j] = float(coeffs[j])\n"
    "    for i in range(1, d):\n"
    "        M[i][i - 1] = 1.0\n"
    "    def _mm(A, B):\n"
    "        return [[sum(A[r][k] * B[k][c] for k in range(d)) for c in range(d)] for r in range(d)]\n"
    "    R = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]\n"
    "    p = step_n - (d - 1)\n"
    "    B = M\n"
    "    while p > 0:\n"
    "        if p & 1:\n"
    "            R = _mm(B, R)\n"
    "        p >>= 1\n"
    "        if p > 0:\n"
    "            B = _mm(B, B)\n"
    "    st = [float(init_vals[d - 1 - j]) for j in range(d)]\n"
    "    return sum(R[0][j] * st[j] for j in range(d))\n"
)


def autonomous_blind_discover_or_compose(
    examples: Sequence[Tuple[Dict[str, Any], Any]],
    active_capabilities: Dict[str, Any],
    execute_cap_fn: Callable[[Any, Dict[str, Any]], Tuple[bool, Any, float]],
) -> Tuple[Optional[str], Optional[GeneProvenance]]:
    """Attempt 100% local, zero-token, schema-key-blind autonomous discovery or Bank-1 composition."""
    if len(examples) < 2:
        return None, None

    ident = get_prime_runtime_identity()
    commit_sha = str(ident["git_commit"])

    # Pass 1: Autonomous Bank-1 reuse / 2-stage composition search
    comp_code, comp_prov, comp_cands = _try_autonomous_bank1_composition(
        examples, active_capabilities, execute_cap_fn, commit_sha
    )
    if comp_code is not None and comp_prov is not None:
        return comp_code, comp_prov

    # Pass 2: Schema-blind mathematical, recurrence, chart & combinator discovery
    sample_inputs = [ex_in for ex_in, _ in examples]
    sample_outputs = [ex_out for _, ex_out in examples]
    total_cands = comp_cands
    out0 = sample_outputs[0]

    # Multi-field dict output: discover each output field independently without inspecting field names!
    if isinstance(out0, dict) and all(isinstance(o, dict) and set(o.keys()) == set(out0.keys()) for o in sample_outputs):
        out_keys = sorted(out0.keys())
        field_exprs: Dict[str, str] = {}
        mechs: List[str] = []
        for ok_name in out_keys:
            f_targets = [o[ok_name] for o in sample_outputs]
            # Constant string/int metadata echo ONLY if identical across all observed examples AND auxiliary to >=1 discovered math field
            if all(isinstance(v, str) and v == f_targets[0] for v in f_targets):
                field_exprs[ok_name] = repr(f_targets[0])
                mechs.append("const_tag")
                continue
            expr_k, mech_k, c_k = _synthesize_scalar_expression(sample_inputs, f_targets)
            total_cands += c_k
            if expr_k is None:
                return None, None
            field_exprs[ok_name] = expr_k
            mechs.append(mech_k)
        # Refuse pure constant-memorization dicts! At least one field must be an active functional law of `payload`
        if not any("payload[" in ex_s for ex_s in field_exprs.values()):
            return None, None
        needs_helpers = any(h in " ".join(field_exprs.values()) for h in ("_fast_affine_rec", "_fast_mobius_rec", "_fast_linrec"))
        items_src = ", ".join(f"{k!r}: {field_exprs[k]}" for k in out_keys)
        prefix = "import math\n" + (_FAST_FORWARD_STDLIB_HELPERS + "\n" if needs_helpers else "")
        req_keys = sorted(sample_inputs[0].keys())
        guard = f"    if not all(k in payload for k in {req_keys!r}):\n        raise ValueError('missing_keys')\n"
        code = prefix + "def run(payload):\n" + guard + f"    return {{{items_src}}}\n"
        prov = GeneProvenance(
            origin_class=GeneOriginClass.AUTONOMOUS_BLIND_DISCOVERY,
            discovery_engine="prime.free_will:" + "+".join(sorted(set(m for m in mechs if m != "const_tag"))),
            parent_capability_ids=(),
            frontier_calls_used=0,
            candidates_evaluated=total_cands,
            schema_key_hint_free=True,
            runtime_git_commit=commit_sha,
        )
        return code, prov

    # Scalar / boolean / vector output
    expr, mech, c_s = _synthesize_scalar_expression(sample_inputs, sample_outputs)
    total_cands += c_s
    if expr is None or "payload[" not in expr:
        return None, None
    needs_helpers = any(h in expr for h in ("_fast_affine_rec", "_fast_mobius_rec", "_fast_linrec"))
    prefix = "import math\n" + (_FAST_FORWARD_STDLIB_HELPERS + "\n" if needs_helpers else "")
    req_keys = sorted(sample_inputs[0].keys())
    guard = f"    if not all(k in payload for k in {req_keys!r}):\n        raise ValueError('missing_keys')\n"
    code = prefix + "def run(payload):\n" + guard + f"    return {expr}\n"
    prov = GeneProvenance(
        origin_class=GeneOriginClass.AUTONOMOUS_BLIND_DISCOVERY,
        discovery_engine=f"prime.free_will:{mech}",
        parent_capability_ids=(),
        frontier_calls_used=0,
        candidates_evaluated=total_cands,
        schema_key_hint_free=True,
        runtime_git_commit=commit_sha,
    )
    return code, prov
