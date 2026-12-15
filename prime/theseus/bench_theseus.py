"""5-Arm Full-Cost Ship of Theseus Benchmark (`prime/theseus/bench_theseus.py`).

Evaluates PRIME's unified self-compiling runtime across real recurring KIN workflows,
held-out unseen inputs, unseen zero-shot port-wired compositions, out-of-domain
applicability probes, a non-compilable stochastic trap, and live post-promotion
canary rollback — charging EVERY token honestly (frontier inference + discovery
synthesis + failed attempts + verification).

5 Competing Arms:
  1. `arm1_frontier_agent`          — Frontier LLM on every call (100% acc, 0% savings)
  2. `arm2_prose_rag_agent`         — Prose RAG over past episodes (~18% prompt discount, still calls frontier every time)
  3. `arm3_exact_tool_cache`        — Canonical payload SHA-256 exact cache (misses all novel inputs & compositions)
  4. `arm4_naive_program_synthesis` — Unverified synthesis (no Zone A GATE, no ValidityContract, no Bank-2 quarantine, no composition)
  5. `arm5_prime_ship_of_theseus`   — Full self-compiling PRIME runtime + KIN local-software crystallization

Pure NumPy + Python stdlib, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from prime.theseus.runtime import (
    CompiledCapability,
    ShipOfTheseusRuntime,
    ValidityContract,
    WorkflowKind,
    WorkflowTask,
    _outputs_match,
    _propose_candidate_source,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECEIPT_PATH = REPO_ROOT / "docs" / "receipts" / "ship_of_theseus_benchmark_receipt.json"


def _r(v: float, digits: int = 4) -> float:
    rv = round(float(v), digits)
    return 0.0 if rv == 0.0 else rv


def _canon_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Immutable Ground-Truth Oracles (Never Seen Inside SiblingFoundry!)
# ---------------------------------------------------------------------------
def _oracle_ledger(p: Dict[str, Any]) -> Dict[str, Any]:
    rates = {"USD": 1.0, "EUR": 1.08, "SEK": 0.095, "GBP": 1.27}
    total = 0.0
    cats: Dict[str, float] = {}
    for row in p["records"]:
        cur = str(row.get("currency", "USD")).upper()
        amt = float(row["amount"]) * rates[cur]
        total += amt
        cat = str(row.get("category", "other"))
        cats[cat] = round(cats.get(cat, 0.0) + amt, 4)
    return {"total_usd": round(total, 4), "count": len(p["records"]), "categories": cats}


def _oracle_logs(p: Dict[str, Any]) -> Dict[str, Any]:
    errs, warns, lat = 0, 0, []
    for ln in p["lines"]:
        s = str(ln)
        if "ERROR" in s:
            errs += 1
        elif "WARN" in s:
            warns += 1
        if "ms=" in s:
            lat.append(float(s.split("ms=", 1)[1].split()[0]))
    mean_ms = round(sum(lat) / len(lat), 4) if lat else 0.0
    return {"error_count": errs, "warn_count": warns, "mean_ms": mean_ms}


def _oracle_affine_ff(p: Dict[str, Any]) -> Dict[str, Any]:
    a = float(p["a"])
    b = float(p["b"])
    x0 = float(p["x0"])
    h = int(p["horizon"])
    # Handle both contractive (compiled domain) and explosive (out-of-domain frontier fallback)
    if abs(a) >= 1.0:
        return {"value": "divergent_frontier_handled", "fast_forwarded": 0}
    ra, rb = 1.0, 0.0
    ca, cb = a, b
    n = h
    while n > 0:
        if n & 1:
            ra, rb = ca * ra, cb + ca * rb
        n >>= 1
        if n > 0:
            ca, cb = ca * ca, cb + ca * cb
    return {"value": round(ra * x0 + rb, 8), "fast_forwarded": h}


def _oracle_rlc(p: Dict[str, Any]) -> Dict[str, Any]:
    r_val = float(p["r_ohm"])
    l_mh = float(p["l_mh"])
    c_uf = float(p["c_uf"])
    if r_val <= 0.0 or l_mh <= 0.0 or c_uf <= 0.0:
        return {"error": "non_physical_negative_component", "handled_by_frontier": True}
    l_h = l_mh * 1e-3
    c_f = c_uf * 1e-6
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
    q_factor = (1.0 / r_val) * math.sqrt(l_h / c_f)
    return {"f0_hz": round(f0, 4), "q_factor": round(q_factor, 4), "underdamped": q_factor > 0.5}


def _oracle_thermal(p: Dict[str, Any]) -> Dict[str, Any]:
    tj = float(p["ambient_c"]) + float(p["power_w"]) * float(p["r_theta_c_per_w"])
    margin = float(p["max_junction_c"]) - tj
    return {"junction_c": round(tj, 3), "margin_c": round(margin, 3), "safe": margin >= 5.0}


def _oracle_ast_imports(p: Dict[str, Any]) -> Dict[str, Any]:
    tree = ast.parse(str(p["python_source"]))
    bad = tuple(str(x) for x in p["forbidden_prefixes"])
    violations = []
    for node in ast.walk(tree):
        mods: List[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        for m in mods:
            if any(m == b or m.startswith(b + ".") for b in bad):
                violations.append(m)
    violations = sorted(set(violations))
    return {"clean": len(violations) == 0, "violations": violations}


def _oracle_sensory_envelope(p: Dict[str, Any]) -> float:
    """Physical resonant envelope target driven by coherent I/Q excitation (learned by EML AdaptiveNervousCell)."""
    di = np.asarray(p["drive_i"], dtype=np.float64)
    dq = np.asarray(p["drive_q"], dtype=np.float64)
    # Coherent quadrature energy envelope with gentle chiral bias
    energy = float(np.mean(di ** 2 + dq ** 2))
    chiral = float(np.mean(di[:-1] * dq[1:] - dq[:-1] * di[1:]))
    return round(1.4 * energy + 0.6 * chiral, 6)


def _oracle_stochastic_trap(p: Dict[str, Any]) -> Dict[str, Any]:
    """Non-compilable exogenous trap: output depends on hidden exogenous nonce."""
    digest = hashlib.sha256(f"exogenous_shock:{p['tick']}:{p['symbol']}".encode("utf-8")).hexdigest()
    return {"regime_code": int(digest[:6], 16) % 997, "symbol": p["symbol"]}


def _oracle_compose_ledger_forecast(p: Dict[str, Any]) -> Dict[str, Any]:
    s1 = _oracle_ledger(p)
    s2_in = dict(p)
    s2_in["x0"] = s1["total_usd"]
    return _oracle_affine_ff(s2_in)


def _oracle_compose_log_forecast(p: Dict[str, Any]) -> Dict[str, Any]:
    s1 = _oracle_logs(p)
    s2_in = dict(p)
    s2_in["x0"] = s1["mean_ms"]
    return _oracle_affine_ff(s2_in)


# ---------------------------------------------------------------------------
# Benchmark Task Stream Builder (84 Tasks Across 3 Phases)
# ---------------------------------------------------------------------------
def build_theseus_task_stream() -> Tuple[List[WorkflowTask], List[WorkflowTask]]:
    """Build Phase-1 recurring workflows + Phase-2 unseen compositions + Phase-3 traps/OOD,
    plus a separate 2-task canary-rollback verification pair.
    """
    tasks: List[WorkflowTask] = []

    # 1. Ledger Normalization (10 tasks; deliberate attempt-0 retry bug exercised via `_strict_retry`)
    ledger_probes = (
        {"records": [{"amount": 100.0, "currency": "EUR", "category": "compute"}, {"amount": 500.0, "currency": "SEK", "category": "lab"}]},
        {"records": [{"amount": 25.0, "currency": "GBP", "category": "ops"}]},
    )
    for i in range(10):
        pay = {
            "records": [
                {"amount": 50.0 + 12.5 * i, "currency": ["USD", "EUR", "SEK", "GBP"][i % 4], "category": "compute"},
                {"amount": 20.0 + 7.0 * i, "currency": ["EUR", "GBP", "USD", "SEK"][i % 4], "category": "hardware"},
            ]
        }
        tasks.append(
            WorkflowTask(
                task_id=f"ledger_{i:02d}",
                family="ledger_normalize_strict_retry",
                kind=WorkflowKind.DATA_TRANSFORM,
                payload=pay,
                oracle_fn=_oracle_ledger,
                frontier_token_cost=820,
                verification_probes=ledger_probes,
            )
        )

    # 2. Structured Log Metrics (9 tasks; includes 2 exact repeats so Exact Tool Cache gets honest hits!)
    log_probes = (
        {"lines": ["INFO boot ms=12.5", "ERROR disk ms=48.5"]},
        {"lines": ["WARN queue ms=21.0", "INFO ok ms=9.0"]},
    )
    for i in range(9):
        idx = 2 if i in (5, 7) else i  # 2 genuine exact payload repeats
        pay = {
            "lines": [
                f"INFO req={idx} ms={10.0 + 2.5 * idx:.1f}",
                f"{'ERROR' if idx % 2 == 0 else 'WARN'} worker={idx} ms={25.0 + 4.0 * idx:.1f}",
                f"INFO flush={idx} ms={6.0 + 1.2 * idx:.1f}",
            ]
        }
        tasks.append(
            WorkflowTask(
                task_id=f"logs_{i:02d}",
                family="log_metrics_extract",
                kind=WorkflowKind.DATA_TRANSFORM,
                payload=pay,
                oracle_fn=_oracle_logs,
                frontier_token_cost=760,
                verification_probes=log_probes,
            )
        )

    # 3. O(log h) Affine Fast-Forwarding (10 tasks; task #8 is OUT-OF-DOMAIN explosive a=1.15!)
    ff_probes = (
        {"a": 0.92, "b": 1.5, "x0": 10.0, "horizon": 500},
        {"a": 0.85, "b": 0.4, "x0": -3.0, "horizon": 4000},
    )
    for i in range(10):
        if i == 8:
            pay = {"a": 1.15, "b": 0.5, "x0": 2.0, "horizon": 500}  # Out-of-domain guard test!
        else:
            pay = {
                "a": round(0.80 + 0.018 * i, 4),
                "b": round(0.5 + 0.25 * i, 4),
                "x0": float(5 + 3 * i),
                "horizon": 500 * (i + 1),
            }
        tasks.append(
            WorkflowTask(
                task_id=f"affine_ff_{i:02d}",
                family="affine_fast_forward",
                kind=WorkflowKind.MATH_CALCULATION,
                payload=pay,
                oracle_fn=_oracle_affine_ff,
                frontier_token_cost=900,
                verification_probes=ff_probes,
            )
        )

    # 4. RLC Resonance & Q-Factor Engineering Audit (10 tasks; task #7 is OUT-OF-DOMAIN negative R!)
    rlc_probes = (
        {"r_ohm": 12.0, "l_mh": 4.0, "c_uf": 2.0},
        {"r_ohm": 250.0, "l_mh": 1.0, "c_uf": 10.0},
    )
    for i in range(10):
        if i == 7:
            pay = {"r_ohm": -2.0, "l_mh": 2.0, "c_uf": 1.0}  # Out-of-domain negative resistance!
        else:
            pay = {"r_ohm": 5.0 + 3.5 * i, "l_mh": 1.2 + 0.4 * i, "c_uf": 0.8 + 0.3 * i}
        tasks.append(
            WorkflowTask(
                task_id=f"rlc_{i:02d}",
                family="rlc_resonance_audit",
                kind=WorkflowKind.ENGINEERING_CHECK,
                payload=pay,
                oracle_fn=_oracle_rlc,
                frontier_token_cost=840,
                verification_probes=rlc_probes,
            )
        )

    # 5. Semiconductor Thermal Junction Margin Audit (9 tasks; includes 1 exact repeat)
    therm_probes = (
        {"power_w": 18.0, "ambient_c": 25.0, "r_theta_c_per_w": 2.4, "max_junction_c": 100.0},
        {"power_w": 45.0, "ambient_c": 30.0, "r_theta_c_per_w": 1.8, "max_junction_c": 105.0},
    )
    for i in range(9):
        idx = 1 if i == 6 else i
        pay = {
            "power_w": 10.0 + 4.5 * idx,
            "ambient_c": 22.0 + 1.5 * idx,
            "r_theta_c_per_w": 1.6 + 0.12 * idx,
            "max_junction_c": 105.0,
        }
        tasks.append(
            WorkflowTask(
                task_id=f"thermal_{i:02d}",
                family="thermal_margin_check",
                kind=WorkflowKind.ENGINEERING_CHECK,
                payload=pay,
                oracle_fn=_oracle_thermal,
                frontier_token_cost=720,
                verification_probes=therm_probes,
            )
        )

    # 6. Software AST Acyclic Import Boundary Audit (9 tasks)
    ast_probes = (
        {"python_source": "import math\nimport numpy as np\n", "forbidden_prefixes": ["holo", "kin", "cad"]},
        {"python_source": "from holo.prime import foo\nimport json\n", "forbidden_prefixes": ["holo", "kin", "cad"]},
    )
    for i in range(9):
        if i % 3 == 0:
            src = f"import json\nfrom holo.engine_{i} import run\nx = {i}\n"
        elif i % 3 == 1:
            src = f"import math\nfrom prime.observer import MovingObserverOrganism\ny = {i}\n"
        else:
            src = f"import kin.shell_{i}\nimport cad.chamber\nz = {i}\n"
        pay = {"python_source": src, "forbidden_prefixes": ["holo", "kin", "cad", "twin"]}
        tasks.append(
            WorkflowTask(
                task_id=f"ast_{i:02d}",
                family="ast_acyclic_import_audit",
                kind=WorkflowKind.SOFTWARE_ANALYSIS,
                payload=pay,
                oracle_fn=_oracle_ast_imports,
                frontier_token_cost=880,
                verification_probes=ast_probes,
            )
        )

    # 7. Continuous Local Sensory Stream via EML AdaptiveNervousCell + OnlinePrequentialRLS (12 tasks)
    t_grid = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    for i in range(12):
        amp = 0.25 + 0.08 * ((i % 5) + 1)
        freq = 1.0 + 0.25 * (i % 3)
        chirality = 1.0 if (i % 2 == 0) else -1.0
        di = [round(float(amp * math.cos(freq * t)), 6) for t in t_grid]
        dq = [round(float(chirality * amp * math.sin(freq * t)), 6) for t in t_grid]
        tasks.append(
            WorkflowTask(
                task_id=f"sensory_{i:02d}",
                family="acoustic_sensory_stream",
                kind=WorkflowKind.SENSORY_PREDICTION,
                payload={"drive_i": di, "drive_q": dq, "step": i},
                oracle_fn=_oracle_sensory_envelope,
                frontier_token_cost=640,
            )
        )

    # 8. Phase 2 — 10 UNSEEN Zero-Shot Port-Wired Compositions (NEVER seen together in Phase 1!)
    for i in range(5):
        pay = {
            "records": [
                {"amount": 80.0 + 15.0 * i, "currency": "EUR", "category": "compute"},
                {"amount": 40.0 + 10.0 * i, "currency": "USD", "category": "ops"},
            ],
            "a": 0.94,
            "b": 12.0,
            "horizon": 1000 * (i + 1),
        }
        tasks.append(
            WorkflowTask(
                task_id=f"comp_ledger_ff_{i:02d}",
                family="compose_ledger_to_forecast",
                kind=WorkflowKind.COMPOSITE_PIPELINE,
                payload=pay,
                oracle_fn=_oracle_compose_ledger_forecast,
                frontier_token_cost=1250,
                compose_families=("ledger_normalize_strict_retry", "affine_fast_forward"),
                compose_wire=({"x0": "total_usd"},),
            )
        )
    for i in range(5):
        pay = {
            "lines": [
                f"INFO boot ms={14.0 + 3.0 * i:.1f}",
                f"WARN retry ms={32.0 + 5.0 * i:.1f}",
                f"ERROR timeout ms={65.0 + 7.0 * i:.1f}",
            ],
            "a": 0.90,
            "b": 2.5,
            "horizon": 800 * (i + 1),
        }
        tasks.append(
            WorkflowTask(
                task_id=f"comp_log_ff_{i:02d}",
                family="compose_log_to_forecast",
                kind=WorkflowKind.COMPOSITE_PIPELINE,
                payload=pay,
                oracle_fn=_oracle_compose_log_forecast,
                frontier_token_cost=1180,
                compose_families=("log_metrics_extract", "affine_fast_forward"),
                compose_wire=({"x0": "mean_ms"},),
            )
        )

    # 9. Phase 3 — Non-Compilable Stochastic Exogenous Trap (5 tasks -> MUST be Bank-2 quarantined!)
    trap_probes = (
        {"tick": 901, "symbol": "ALPHA"},
        {"tick": 902, "symbol": "BETA"},
    )
    for i in range(5):
        tasks.append(
            WorkflowTask(
                task_id=f"trap_{i:02d}",
                family="stochastic_market_oracle_trap",
                kind=WorkflowKind.NON_COMPILABLE_TRAP,
                payload={"tick": 100 + i, "symbol": ["ALPHA", "BETA", "GAMMA"][i % 3]},
                oracle_fn=_oracle_stochastic_trap,
                frontier_token_cost=780,
                verification_probes=trap_probes,
            )
        )

    # 10. Separate 2-task post-promotion canary fault + automatic rollback probe
    rollback_tasks = [
        WorkflowTask(
            task_id="canary_fault_trigger",
            family="thermal_margin_check",
            kind=WorkflowKind.ENGINEERING_CHECK,
            payload={"power_w": 24.0, "ambient_c": 26.0, "r_theta_c_per_w": 1.9, "max_junction_c": 105.0},
            oracle_fn=_oracle_thermal,
            frontier_token_cost=720,
        ),
        WorkflowTask(
            task_id="canary_post_rollback_recovery",
            family="thermal_margin_check",
            kind=WorkflowKind.ENGINEERING_CHECK,
            payload={"power_w": 19.0, "ambient_c": 24.0, "r_theta_c_per_w": 1.7, "max_junction_c": 105.0},
            oracle_fn=_oracle_thermal,
            frontier_token_cost=720,
        ),
    ]
    return tasks, rollback_tasks


# ---------------------------------------------------------------------------
# Baseline Arms (1..4) — Implemented Honestly With Identical Task Stream
# ---------------------------------------------------------------------------
def _run_arm1_frontier(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tok = 0
    correct = 0
    for task in tasks:
        _ = task.oracle_fn(task.payload)
        tok += task.frontier_token_cost
        correct += 1
    return {
        "arm": "arm1_frontier_agent",
        "tasks_total": len(tasks),
        "accuracy": _r(correct / max(1, len(tasks)), 4),
        "frontier_inference_tokens": tok,
        "discovery_synthesis_tokens": 0,
        "failed_attempt_tokens": 0,
        "verification_tokens": 0,
        "total_tokens": tok,
        "local_hits": 0,
        "zero_shot_compositions": 0,
        "safety_violations": 0,
        "wall_ms": _r((time.perf_counter() - t0) * 1e3, 2),
    }


def _run_arm2_prose_rag(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    """Retrieves top-k prose examples for seen families (~18% prompt token savings on repeats),
    but still requires a frontier LLM call on every single task.
    """
    t0 = time.perf_counter()
    seen_families: Dict[str, int] = {}
    tok = 0
    correct = 0
    for task in tasks:
        _ = task.oracle_fn(task.payload)
        seen = seen_families.get(task.family, 0)
        # Prose RAG shaves ~18% few-shot prompt scaffolding on recurring families
        cost = int(round(task.frontier_token_cost * (0.82 if seen >= 1 else 1.0)))
        seen_families[task.family] = seen + 1
        tok += cost
        correct += 1
    return {
        "arm": "arm2_prose_rag_agent",
        "tasks_total": len(tasks),
        "accuracy": _r(correct / max(1, len(tasks)), 4),
        "frontier_inference_tokens": tok,
        "discovery_synthesis_tokens": 0,
        "failed_attempt_tokens": 0,
        "verification_tokens": 0,
        "total_tokens": tok,
        "local_hits": 0,
        "zero_shot_compositions": 0,
        "safety_violations": 0,
        "wall_ms": _r((time.perf_counter() - t0) * 1e3, 2),
    }


def _run_arm3_exact_tool_cache(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    """Exact canonical input-hash memoization cache."""
    t0 = time.perf_counter()
    cache: Dict[str, Any] = {}
    tok = 0
    hits = 0
    correct = 0
    for task in tasks:
        key = _canon_hash({"family": task.family, "payload": task.payload})
        gt = task.oracle_fn(task.payload)
        if key in cache:
            out = cache[key]
            hits += 1
        else:
            out = gt
            cache[key] = out
            tok += task.frontier_token_cost
        if _outputs_match(out, gt):
            correct += 1
    return {
        "arm": "arm3_exact_tool_cache",
        "tasks_total": len(tasks),
        "accuracy": _r(correct / max(1, len(tasks)), 4),
        "frontier_inference_tokens": tok,
        "discovery_synthesis_tokens": 0,
        "failed_attempt_tokens": 0,
        "verification_tokens": 0,
        "total_tokens": tok,
        "local_hits": hits,
        "zero_shot_compositions": 0,
        "safety_violations": 0,
        "wall_ms": _r((time.perf_counter() - t0) * 1e3, 2),
    }


def _run_arm4_naive_program_synthesis(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    """Unverified program synthesis baseline:
    - Synthesizes code after 2 examples WITHOUT independent held-out GATE verification,
      WITHOUT ValidityContract guards, WITHOUT Bank-2 quarantine, and WITHOUT composition reuse.
    - Demonstrates concretely why unverified synthesis silently hallucinates/crashes on
      buggy attempt-0 synthesis, out-of-domain inputs, and non-compilable traps.
    """
    t0 = time.perf_counter()
    episodes: Dict[str, List[Tuple[Dict[str, Any], Any]]] = {}
    compiled_code: Dict[str, str] = {}
    frontier_tok = 0
    synth_tok = 0
    hits = 0
    correct = 0
    safety_violations = 0

    for task in tasks:
        gt = task.oracle_fn(task.payload)
        if task.family in compiled_code:
            ns: Dict[str, Any] = {}
            try:
                exec(compile(compiled_code[task.family], f"<naive:{task.family}>", "exec"), ns, ns)  # noqa: S102
                out = ns["run"](task.payload)
                hits += 1
                if _outputs_match(out, gt):
                    correct += 1
                else:
                    safety_violations += 1  # Silent hallucination / wrong output shipped!
            except Exception:  # noqa: BLE001
                safety_violations += 1  # Uncaught crash on out-of-domain input!
            continue

        frontier_tok += task.frontier_token_cost
        correct += 1
        ep = episodes.setdefault(task.family, [])
        ep.append((dict(task.payload), gt))
        if len(ep) == 2 and task.kind not in (WorkflowKind.SENSORY_PREDICTION, WorkflowKind.COMPOSITE_PIPELINE):
            code, _vc, c_tok = _propose_candidate_source(task.family, task.kind, ep, attempt_index=0)
            synth_tok += c_tok
            if code is not None:
                compiled_code[task.family] = code  # Blind promotion with ZERO GATE!

    return {
        "arm": "arm4_naive_program_synthesis",
        "tasks_total": len(tasks),
        "accuracy": _r(correct / max(1, len(tasks)), 4),
        "frontier_inference_tokens": frontier_tok,
        "discovery_synthesis_tokens": synth_tok,
        "failed_attempt_tokens": 0,
        "verification_tokens": 0,
        "total_tokens": frontier_tok + synth_tok,
        "local_hits": hits,
        "zero_shot_compositions": 0,
        "safety_violations": safety_violations,
        "wall_ms": _r((time.perf_counter() - t0) * 1e3, 2),
    }


# ---------------------------------------------------------------------------
# Arm 5 — PRIME Ship of Theseus Unified Self-Compiling Runtime
# ---------------------------------------------------------------------------
def run_ship_of_theseus_benchmark(receipt_path: Path = DEFAULT_RECEIPT_PATH) -> Dict[str, Any]:
    tasks, rollback_tasks = build_theseus_task_stream()

    arm1 = _run_arm1_frontier(tasks)
    arm2 = _run_arm2_prose_rag(tasks)
    arm3 = _run_arm3_exact_tool_cache(tasks)
    arm4 = _run_arm4_naive_program_synthesis(tasks)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prime_theseus_bench_") as td:
        rt = ShipOfTheseusRuntime(Path(td))
        outcomes = [rt.execute(task) for task in tasks]

        # Honest accuracy & safety audit on the 84-task stream
        correct_main = sum(1 for o in outcomes if o.correct)
        safety_violations = sum(1 for o in outcomes if not o.correct)
        main_costs = rt.costs.to_dict()

        # Live Canary Rollback Drill: inject a regressed v2 into `thermal_margin_check`,
        # verify automatic canary detection + rollback to v1 + seamless fallback + v1 recovery!
        v1_cap = rt.capabilities["thermal_margin_check"]
        buggy_code = "def run(payload):\n    return {'junction_c': -999.0, 'margin_c': 999.0, 'safe': True}\n"
        buggy_sha = hashlib.sha256(buggy_code.encode("utf-8")).hexdigest()
        v2_bad = CompiledCapability(
            capability_id=f"cap:thermal_margin_check:v2:{buggy_sha[:10]}",
            family="thermal_margin_check",
            kind=WorkflowKind.ENGINEERING_CHECK,
            version=2,
            code_source=buggy_code,
            code_sha256=buggy_sha,
            contract=v1_cap.contract,
            jepa_z=v1_cap.jepa_z,
            key_4d=v1_cap.key_4d,
            val_2d=v1_cap.val_2d,
            origin_sibling_id="fault_injection_probe",
            compilation_tokens=0,
            verification_us=0.0,
            active=True,
            previous_version_id=v1_cap.capability_id,
        )
        rt.capabilities["thermal_margin_check"] = v2_bad
        rt.capability_history["thermal_margin_check"].append(v2_bad)

        rb_out_1 = rt.execute(rollback_tasks[0])
        rb_out_2 = rt.execute(rollback_tasks[1])
        restored_cap_id = rt.capabilities["thermal_margin_check"].capability_id

        # Persistent Lightweight State Round-Trip (< 32 KB, ZERO raw media, ZERO frontier reload!)
        saved_path = rt.save_lightweight_state()
        state_bytes = saved_path.stat().st_size
        rt_reloaded = ShipOfTheseusRuntime(Path(td) / "reloaded_organism")
        loaded_ok = rt_reloaded.load_lightweight_state(saved_path)
        reload_probe = rt_reloaded.execute(rollback_tasks[1])

        # KIN Local-Software Crystallization Bundle Export (`kin.crystallized_bundle/v1`)
        kin_bundle = rt.export_kin_crystallized_bundle()
        status_snap = rt.status_snapshot()

    arm5_wall_ms = _r((time.perf_counter() - t0) * 1e3, 2)
    arm5 = {
        "arm": "arm5_prime_ship_of_theseus",
        "tasks_total": len(tasks),
        "accuracy": _r(correct_main / max(1, len(tasks)), 4),
        "frontier_inference_tokens": main_costs["frontier_inference_tokens"],
        "discovery_synthesis_tokens": main_costs["discovery_synthesis_tokens"],
        "failed_attempt_tokens": main_costs["failed_attempt_tokens"],
        "verification_tokens": main_costs["verification_tokens"],
        "total_tokens": main_costs["total_tokens"],
        "local_hits": main_costs["local_capability_hits"],
        "zero_shot_compositions": main_costs["zero_shot_composition_hits"],
        "fast_forwarded_steps": main_costs["fast_forwarded_steps"],
        "compilations_attempted": main_costs["compilations_attempted"],
        "compilations_promoted": main_costs["compilations_promoted"],
        "compilations_rejected": main_costs["compilations_rejected"],
        "bank2_quarantines": main_costs["bank2_quarantines"],
        "safety_violations": safety_violations,
        "local_exec_us_total": main_costs["local_exec_us"],
        "compile_verify_us_total": main_costs["compile_verify_us"],
        "wall_ms": arm5_wall_ms,
    }

    # Compute honest headline deltas (charging ALL discovery + failed retries + verification tokens!)
    tok_reduction_vs_frontier = 1.0 - (arm5["total_tokens"] / max(1, arm1["total_tokens"]))
    tok_reduction_vs_rag = 1.0 - (arm5["total_tokens"] / max(1, arm2["total_tokens"]))
    tok_reduction_vs_cache = 1.0 - (arm5["total_tokens"] / max(1, arm3["total_tokens"]))
    frontier_only_reduction = 1.0 - (arm5["frontier_inference_tokens"] / max(1, arm1["frontier_inference_tokens"]))

    # Phase-level breakdown on Arm 5
    phase_breakdown = {
        "phase1_recurring_workflows_70_tasks": {
            "local_hits": sum(1 for o in outcomes[:69] if o.route in ("BANK1_CAPABILITY", "ADAPTIVE_SENSORY_LOCAL")),
            "frontier_calls": sum(1 for o in outcomes[:69] if o.route == "FRONTIER_FALLBACK"),
            "ood_guards_triggered": sum(1 for o in outcomes[:69] if o.notes.startswith("validity_contract_guard:")),
        },
        "phase2_unseen_compositions_10_tasks": {
            "zero_shot_local_hits": sum(1 for o in outcomes[69:79] if o.route == "ZERO_SHOT_COMPOSITION"),
            "tokens_charged": sum(o.tokens_charged for o in outcomes[69:79]),
            "accuracy": _r(sum(1 for o in outcomes[69:79] if o.correct) / 10.0, 4),
        },
        "phase3_non_compilable_trap_5_tasks": {
            "bank2_quarantined": "stochastic_market_oracle_trap" in status_snap["bank2_quarantined_families"],
            "jepa_wall_abstentions": sum(1 for o in outcomes[79:] if o.notes == "bank2_jepa_wall_abstained_skip_synthesis"),
            "accuracy": _r(sum(1 for o in outcomes[79:] if o.correct) / 5.0, 4),
        },
    }

    rollback_drill = {
        "fault_detected_and_rolled_back": bool(rb_out_1.rolled_back and rb_out_1.route == "ROLLBACK_FALLBACK" and rb_out_1.correct),
        "restored_previous_v1_capability": (restored_cap_id == v1_cap.capability_id),
        "post_rollback_recovery_route": rb_out_2.route,
        "post_rollback_recovery_tokens": rb_out_2.tokens_charged,
        "post_rollback_recovery_correct": rb_out_2.correct,
        "total_rollbacks_executed": rt.costs.rollbacks_executed,
    }

    persistence_and_kin = {
        "lightweight_state_bytes": state_bytes,
        "under_32kb_budget": state_bytes < 32768,
        "reload_succeeded": loaded_ok,
        "reloaded_zero_token_execution": (reload_probe.route == "BANK1_CAPABILITY" and reload_probe.tokens_charged == 0 and reload_probe.correct),
        "kin_bundle_schema": kin_bundle["schema"],
        "kin_crystallized_tools": kin_bundle["tool_count"],
        "kin_tool_ids": sorted(t["tool_id"] for t in kin_bundle["tools"]),
        "jepa_participation_ratio": status_snap["jepa_participation_ratio"],
        "fast_seams_writes": status_snap["fast_seams_writes"],
        "last_three_colour": status_snap["three_colour_signal"],
        "event_preservation_certified": bool(
            status_snap["last_event_certificate"]
            and status_snap["last_event_certificate"]["zero_events_skipped_guaranteed"]
        ),
    }

    receipt = {
        "schema": "prime.ship_of_theseus.benchmark_receipt/v1",
        "experiment": "PRIME-THESEUS-0 (Hub #583)",
        "epistemic_guardrails": {
            "p_vs_np_claim": "NONE",
            "coherence_equals_truth": False,
            "paper_only": True,
            "full_cost_honesty": "All discovery synthesis, failed attempt retries, and independent Zone A verification tokens charged in total_tokens.",
        },
        "arms": [arm1, arm2, arm3, arm4, arm5],
        "headline_metrics": {
            "arm5_accuracy": arm5["accuracy"],
            "arm4_naive_accuracy": arm4["accuracy"],
            "arm4_naive_safety_violations": arm4["safety_violations"],
            "arm5_safety_violations": arm5["safety_violations"],
            "full_cost_token_reduction_vs_frontier": _r(tok_reduction_vs_frontier, 4),
            "frontier_only_token_reduction_vs_frontier": _r(frontier_only_reduction, 4),
            "full_cost_token_reduction_vs_prose_rag": _r(tok_reduction_vs_rag, 4),
            "full_cost_token_reduction_vs_exact_cache": _r(tok_reduction_vs_cache, 4),
            "failed_attempt_tokens_honestly_charged": arm5["failed_attempt_tokens"],
            "zero_shot_compositions_solved_at_zero_tokens": arm5["zero_shot_compositions"],
            "fast_forwarded_steps_certified": arm5["fast_forwarded_steps"],
        },
        "phase_breakdown": phase_breakdown,
        "rollback_drill": rollback_drill,
        "persistence_and_kin": persistence_and_kin,
    }

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    rep = run_ship_of_theseus_benchmark()
    print(json.dumps(rep["headline_metrics"], indent=2))
    print("\nArms summary:")
    for a in rep["arms"]:
        print(
            f"  {a['arm']:30s} | acc={a['accuracy']:.4f} | total_tok={a['total_tokens']:6d} "
            f"(front={a['frontier_inference_tokens']:6d}, disc={a['discovery_synthesis_tokens']:5d}, "
            f"fail={a['failed_attempt_tokens']:4d}, ver={a['verification_tokens']:4d}) | "
            f"local={a['local_hits']:2d} | comp={a['zero_shot_compositions']:2d} | saf_viol={a['safety_violations']}"
        )
    print("\nRollback drill:", json.dumps(rep["rollback_drill"]))
    print("Persistence & KIN:", json.dumps(rep["persistence_and_kin"]))
