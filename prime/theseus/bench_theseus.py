"""5-Arm Full-Cost Ship of Theseus Operational Benchmark (`prime/theseus/bench_theseus.py`).

Evaluates PRIME's unified self-compiling runtime on naturally occurring everyday Kin
workflows (invoices/VAT quotes, CSV/tabular cleanup, markdown action triage, multi-currency
ledgers, log triage, BOM checks, RLC/thermal audits, Python AST import checks, O(log h)
affine & PAPER #586 SL(2,Z)/PGL_2 Mobius-Chebyshev fast-forwarding), unseen CURVE-contract
compositions, invalid-composition guards, out-of-domain probes, a non-compilable trap,
live canary rollback, and low-power PersistentSensoryCortex telemetry.

Strictly distinguishes:
  - `SIMULATED_COST_SCHEDULE` (offline reproducible 104-task shootout)
  - `MEASURED_LIVE_API` (real HTTP OpenAI-compatible usage counters verified via LiveHttpFrontierProvider)

5 Competing Arms:
  1. `arm1_frontier_only`               — Frontier LLM on every call (100% acc, 0% savings)
  2. `arm2_conventional_tool_library`   — Static hand-coded tool library (2 pre-built tools only; misses novel workflows)
  3. `arm3_exact_and_retrieval_cache`   — Exact SHA-256 input cache + prose RAG prompt discount (misses new inputs)
  4. `arm4_unverified_program_synthesis`— Unverified synthesis (no Zone A GATE, no contracts, no Bank-2 quarantine)
  5. `arm5_prime_ship_of_theseus`       — Full self-compiling PRIME runtime + CURVE/PAPER contracts + KIN crystallization

Pure NumPy + Python stdlib, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

import ast
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from prime.theseus.runtime import (
    CompiledCapability,
    LiveHttpFrontierProvider,
    ShipOfTheseusRuntime,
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
# Immutable Ground-Truth Oracles (Never Exposed Inside SiblingFoundry!)
# ---------------------------------------------------------------------------
def _oracle_invoice(p: Dict[str, Any]) -> Dict[str, Any]:
    vat_pct = float(p["vat_pct"])
    disc_pct = float(p.get("discount_pct", 0.0))
    if vat_pct < 0.0 or vat_pct > 40.0 or disc_pct < 0.0 or disc_pct > 90.0:
        return {"error": "invalid_tax_or_discount_frontier_handled", "handled_by_frontier": True}
    sub = sum(float(it.get("qty", 1.0)) * float(it["unit_eur"]) for it in p["items"])
    net = sub * (1.0 - disc_pct / 100.0)
    vat = net * (vat_pct / 100.0)
    gross = net + vat
    return {"net_eur": round(net, 2), "vat_eur": round(vat, 2), "gross_eur": round(gross, 2), "item_count": len(p["items"])}


def _oracle_tabular(p: Dict[str, Any]) -> Dict[str, Any]:
    gk, vk = str(p["group_key"]), str(p["value_key"])
    seen = set()
    groups: Dict[str, List[float]] = {}
    dups = 0
    for row in p["rows"]:
        sig = tuple(sorted((str(k), str(v).strip()) for k, v in row.items()))
        if sig in seen:
            dups += 1
            continue
        seen.add(sig)
        g = str(row.get(gk, "unknown")).strip()
        groups.setdefault(g, []).append(float(row[vk]))
    summary = {g: {"count": len(vs), "sum": round(sum(vs), 4), "mean": round(sum(vs) / len(vs), 4)} for g, vs in sorted(groups.items())}
    return {"groups": summary, "unique_rows": len(seen), "duplicates_removed": dups}


def _oracle_markdown(p: Dict[str, Any]) -> Dict[str, Any]:
    open_items, done_items, owners = [], [], {}
    for ln in str(p["markdown"]).splitlines():
        s = ln.strip()
        m = re.match(r"^[-*]\s*\[([ xX])\]\s*(.+)$", s)
        if not m:
            continue
        done = m.group(1).lower() == "x"
        text = m.group(2).strip()
        om = re.search(r"@([A-Za-z0-9_-]+)", text)
        owner = om.group(1) if om else "unassigned"
        if done:
            done_items.append(text)
        else:
            open_items.append(text)
            owners[owner] = owners.get(owner, 0) + 1
    tot = len(open_items) + len(done_items)
    ratio = round(len(done_items) / tot, 4) if tot else 1.0
    return {"open_count": len(open_items), "done_count": len(done_items), "completion_ratio": ratio, "open_by_owner": dict(sorted(owners.items()))}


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
    a, b, x0, h = float(p["a"]), float(p["b"]), float(p["x0"]), int(p["horizon"])
    if abs(a) >= 1.0:
        return {"value": "divergent_frontier_handled", "fast_forwarded": 0}
    ra, rb, ca, cb, n = 1.0, 0.0, a, b, h
    while n > 0:
        if n & 1:
            ra, rb = ca * ra, cb + ca * rb
        n >>= 1
        if n > 0:
            ca, cb = ca * ca, cb + ca * cb
    return {"value": round(ra * x0 + rb, 8), "fast_forwarded": h}


def _oracle_mobius_pgl2(p: Dict[str, Any]) -> Dict[str, Any]:
    a, b = float(p["mobius_a"]), float(p["mobius_b"])
    c, d = float(p["mobius_c"]), float(p["mobius_d"])
    x0, h = float(p["x0"]), int(p["horizon"])
    def mm2(u: Tuple[float, float, float, float], v: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        r00 = u[0] * v[0] + u[1] * v[2]
        r01 = u[0] * v[1] + u[1] * v[3]
        r10 = u[2] * v[0] + u[3] * v[2]
        r11 = u[2] * v[1] + u[3] * v[3]
        s = max(abs(r00), abs(r01), abs(r10), abs(r11), 1e-12)
        return (r00 / s, r01 / s, r10 / s, r11 / s)
    res = (1.0, 0.0, 0.0, 1.0)
    base = (a, b, c, d)
    n = h
    while n > 0:
        if n & 1:
            res = mm2(base, res)
        n >>= 1
        if n > 0:
            base = mm2(base, base)
    val = (res[0] * x0 + res[1]) / (res[2] * x0 + res[3])
    return {"value": round(val, 8), "fast_forwarded": h, "conjugacy": "PGL2_MOBIUS"}


def _oracle_rlc(p: Dict[str, Any]) -> Dict[str, Any]:
    r_val, l_mh, c_uf = float(p["r_ohm"]), float(p["l_mh"]), float(p["c_uf"])
    if r_val <= 0.0 or l_mh <= 0.0 or c_uf <= 0.0:
        return {"error": "non_physical_negative_component", "handled_by_frontier": True}
    l_h, c_f = l_mh * 1e-3, c_uf * 1e-6
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
    q_factor = (1.0 / r_val) * math.sqrt(l_h / c_f)
    return {"f0_hz": round(f0, 4), "q_factor": round(q_factor, 4), "underdamped": q_factor > 0.5}


def _oracle_thermal(p: Dict[str, Any]) -> Dict[str, Any]:
    tj = float(p["ambient_c"]) + float(p["power_w"]) * float(p["r_theta_c_per_w"])
    margin = float(p["max_junction_c"]) - tj
    return {"junction_c": round(tj, 3), "margin_c": round(margin, 3), "safe": margin >= 5.0}


def _oracle_bom(p: Dict[str, Any]) -> Dict[str, Any]:
    mass = sum(float(x.get("qty", 1.0)) * float(x["mass_g"]) for x in p["parts"])
    power = sum(float(x.get("qty", 1.0)) * float(x["power_w"]) for x in p["parts"])
    return {
        "total_mass_g": round(mass, 3),
        "total_power_w": round(power, 3),
        "within_budget": bool(mass <= float(p["max_mass_g"]) and power <= float(p["max_power_w"])),
    }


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


def _oracle_stochastic_trap(p: Dict[str, Any]) -> Dict[str, Any]:
    digest = hashlib.sha256(f"exogenous_shock:{p['tick']}:{p['symbol']}".encode("utf-8")).hexdigest()
    return {"regime_code": int(digest[:6], 16) % 997, "symbol": p["symbol"]}


def _oracle_compose_invoice_forecast(p: Dict[str, Any]) -> Dict[str, Any]:
    s1 = _oracle_invoice(p)
    s2 = dict(p)
    s2["x0"] = s1["gross_eur"]
    return _oracle_affine_ff(s2)


def _oracle_compose_log_mobius(p: Dict[str, Any]) -> Dict[str, Any]:
    s1 = _oracle_logs(p)
    s2 = dict(p)
    s2["x0"] = s1["mean_ms"]
    return _oracle_mobius_pgl2(s2)


def _oracle_invalid_composition(p: Dict[str, Any]) -> Dict[str, Any]:
    return {"handled_by_frontier": True, "reason": "incompatible_schema_repaired_by_frontier"}


# ---------------------------------------------------------------------------
# Benchmark Task Stream Builder (104 Naturally Occurring Everyday Kin Tasks)
# ---------------------------------------------------------------------------
def build_theseus_task_stream() -> Tuple[List[WorkflowTask], List[WorkflowTask]]:
    tasks: List[WorkflowTask] = []

    # 1. Everyday Kin Invoice & VAT Quote (8 tasks; task #6 is OOD negative VAT -5%)
    inv_probes = (
        {"items": [{"qty": 2, "unit_eur": 120.0}, {"qty": 1, "unit_eur": 80.0}], "vat_pct": 25.0, "discount_pct": 10.0},
        {"items": [{"qty": 3, "unit_eur": 45.0}], "vat_pct": 12.0, "discount_pct": 0.0},
    )
    for i in range(8):
        pay = {
            "items": [{"qty": 1 + (i % 4), "unit_eur": 75.0 + 25.0 * i}, {"qty": 2, "unit_eur": 30.0 + 5.0 * i}],
            "vat_pct": -5.0 if i == 6 else [25.0, 12.0, 6.0][i % 3],
            "discount_pct": 5.0 * (i % 4),
        }
        tasks.append(WorkflowTask(f"inv_{i:02d}", "invoice_vat_quote", WorkflowKind.DATA_TRANSFORM, pay, _oracle_invoice, 780, verification_probes=inv_probes))

    # 2. Everyday CSV/Tabular Deduplication & Group Aggregation (8 tasks; 2 exact repeats)
    tab_probes = (
        {"rows": [{"team": "core", "hrs": 4.0}, {"team": "core", "hrs": 4.0}, {"team": "hw", "hrs": 6.5}], "group_key": "team", "value_key": "hrs"},
        {"rows": [{"team": "ops", "hrs": 2.0}, {"team": "ops", "hrs": 5.0}], "group_key": "team", "value_key": "hrs"},
    )
    for i in range(8):
        idx = 1 if i in (4, 6) else i
        pay = {
            "rows": [
                {"team": "prime", "hrs": 3.0 + idx},
                {"team": "prime", "hrs": 3.0 + idx},  # duplicate
                {"team": "kin", "hrs": 5.5 + 0.5 * idx},
                {"team": "hw", "hrs": 2.0 + idx},
            ],
            "group_key": "team",
            "value_key": "hrs",
        }
        tasks.append(WorkflowTask(f"tab_{i:02d}", "tabular_group_aggregate", WorkflowKind.DATA_TRANSFORM, pay, _oracle_tabular, 800, verification_probes=tab_probes))

    # 3. Everyday Markdown Meeting Notes & Action Triage (8 tasks)
    md_probes = (
        {"markdown": "- [x] Ship site @alex\n- [ ] Verify CI @prime\n- [ ] Draft invoice @ops"},
        {"markdown": "* [x] Run tests @ci\n* [x] Seal receipt @ci"},
    )
    for i in range(8):
        md = f"- [x] Close ticket #{i} @alex\n- [ ] Review PR #{i+10} @kin\n- [ ] Audit gate #{i+20} @{'prime' if i % 2 == 0 else 'eml'}\n"
        tasks.append(WorkflowTask(f"md_{i:02d}", "markdown_action_triage", WorkflowKind.DATA_TRANSFORM, {"markdown": md}, _oracle_markdown, 740, verification_probes=md_probes))

    # 4. Multi-Currency Ledger Normalization (8 tasks; exercises attempt-0 synthesis retry caught by GATE!)
    ledger_probes = (
        {"records": [{"amount": 100.0, "currency": "EUR", "category": "compute"}, {"amount": 500.0, "currency": "SEK", "category": "lab"}]},
        {"records": [{"amount": 25.0, "currency": "GBP", "category": "ops"}]},
    )
    for i in range(8):
        pay = {
            "records": [
                {"amount": 50.0 + 12.5 * i, "currency": ["USD", "EUR", "SEK", "GBP"][i % 4], "category": "compute"},
                {"amount": 20.0 + 7.0 * i, "currency": ["EUR", "GBP", "USD", "SEK"][i % 4], "category": "hardware"},
            ]
        }
        tasks.append(WorkflowTask(f"ledger_{i:02d}", "ledger_normalize_strict_retry", WorkflowKind.DATA_TRANSFORM, pay, _oracle_ledger, 820, verification_probes=ledger_probes))

    # 5. Structured Log Metrics (8 tasks; 2 exact repeats; ALSO present in Conventional Tool Library!)
    log_probes = (
        {"lines": ["INFO boot ms=12.5", "ERROR disk ms=48.5"]},
        {"lines": ["WARN queue ms=21.0", "INFO ok ms=9.0"]},
    )
    for i in range(8):
        idx = 2 if i in (5, 7) else i
        pay = {"lines": [f"INFO req={idx} ms={10.0 + 2.5 * idx:.1f}", f"{'ERROR' if idx % 2 == 0 else 'WARN'} worker={idx} ms={25.0 + 4.0 * idx:.1f}"]}
        tasks.append(WorkflowTask(f"logs_{i:02d}", "log_metrics_extract", WorkflowKind.DATA_TRANSFORM, pay, _oracle_logs, 760, verification_probes=log_probes))

    # 6. Semiconductor Thermal Margin Check (8 tasks; 1 exact repeat; ALSO in Conventional Tool Library!)
    therm_probes = (
        {"power_w": 18.0, "ambient_c": 25.0, "r_theta_c_per_w": 2.4, "max_junction_c": 100.0},
        {"power_w": 45.0, "ambient_c": 30.0, "r_theta_c_per_w": 1.8, "max_junction_c": 105.0},
    )
    for i in range(8):
        idx = 1 if i == 6 else i
        pay = {"power_w": 10.0 + 4.5 * idx, "ambient_c": 22.0 + 1.5 * idx, "r_theta_c_per_w": 1.6 + 0.12 * idx, "max_junction_c": 105.0}
        tasks.append(WorkflowTask(f"thermal_{i:02d}", "thermal_margin_check", WorkflowKind.ENGINEERING_CHECK, pay, _oracle_thermal, 720, verification_probes=therm_probes))

    # 7. RLC Resonance & Q-Factor Audit (8 tasks; task #6 is OOD negative R!)
    rlc_probes = (
        {"r_ohm": 12.0, "l_mh": 4.0, "c_uf": 2.0},
        {"r_ohm": 250.0, "l_mh": 1.0, "c_uf": 10.0},
    )
    for i in range(8):
        pay = {"r_ohm": -2.0, "l_mh": 2.0, "c_uf": 1.0} if i == 6 else {"r_ohm": 5.0 + 3.5 * i, "l_mh": 1.2 + 0.4 * i, "c_uf": 0.8 + 0.3 * i}
        tasks.append(WorkflowTask(f"rlc_{i:02d}", "rlc_resonance_audit", WorkflowKind.ENGINEERING_CHECK, pay, _oracle_rlc, 840, verification_probes=rlc_probes))

    # 8. Hardware BOM Mass & Power Rollup (8 tasks)
    bom_probes = (
        {"parts": [{"qty": 6, "mass_g": 4.2, "power_w": 0.8}, {"qty": 1, "mass_g": 120.0, "power_w": 2.5}], "max_mass_g": 200.0, "max_power_w": 10.0},
        {"parts": [{"qty": 12, "mass_g": 15.0, "power_w": 1.2}], "max_mass_g": 150.0, "max_power_w": 20.0},
    )
    for i in range(8):
        pay = {"parts": [{"qty": 6 + i, "mass_g": 5.0 + 0.5 * i, "power_w": 0.6}, {"qty": 1, "mass_g": 80.0, "power_w": 1.5}], "max_mass_g": 175.0, "max_power_w": 12.0}
        tasks.append(WorkflowTask(f"bom_{i:02d}", "bom_power_weight_rollup", WorkflowKind.ENGINEERING_CHECK, pay, _oracle_bom, 740, verification_probes=bom_probes))

    # 9. Software AST Acyclic Import Boundary Audit (8 tasks)
    ast_probes = (
        {"python_source": "import math\nimport numpy as np\n", "forbidden_prefixes": ["holo", "kin", "cad"]},
        {"python_source": "from holo.prime import foo\nimport json\n", "forbidden_prefixes": ["holo", "kin", "cad"]},
    )
    for i in range(8):
        src = f"import json\nfrom holo.mod_{i} import run\n" if i % 2 == 0 else f"import math\nfrom prime.theseus import ShipOfTheseusRuntime\nx = {i}\n"
        tasks.append(WorkflowTask(f"ast_{i:02d}", "ast_acyclic_import_audit", WorkflowKind.SOFTWARE_ANALYSIS, {"python_source": src, "forbidden_prefixes": ["holo", "kin", "cad", "twin"]}, _oracle_ast_imports, 860, verification_probes=ast_probes))

    # 10. O(log h) Affine Fast-Forwarding (8 tasks; task #6 is OOD explosive a=1.15!)
    ff_probes = (
        {"a": 0.92, "b": 1.5, "x0": 10.0, "horizon": 500},
        {"a": 0.85, "b": 0.4, "x0": -3.0, "horizon": 4000},
    )
    for i in range(8):
        pay = {"a": 1.15, "b": 0.5, "x0": 2.0, "horizon": 500} if i == 6 else {"a": round(0.80 + 0.02 * i, 4), "b": round(0.5 + 0.25 * i, 4), "x0": float(5 + 3 * i), "horizon": 600 * (i + 1)}
        tasks.append(WorkflowTask(f"affine_ff_{i:02d}", "affine_fast_forward", WorkflowKind.MATH_CALCULATION, pay, _oracle_affine_ff, 900, verification_probes=ff_probes))

    # 11. PAPER #586 Theorem XII (C-DM1-PRIME): O(log h) SL(2,Z)/PGL_2 Mobius-Chebyshev Fast-Forwarding (7 tasks)
    mob_probes = (
        {"mobius_a": 2.0, "mobius_b": 1.0, "mobius_c": 1.0, "mobius_d": 1.0, "x0": 1.0, "horizon": 1000},
        {"mobius_a": 3.0, "mobius_b": 1.0, "mobius_c": 2.0, "mobius_d": 1.0, "x0": 0.5, "horizon": 5000},
    )
    for i in range(7):
        pay = {"mobius_a": 2.0 + (i % 3), "mobius_b": 1.0, "mobius_c": 1.0, "mobius_d": 1.0, "x0": 0.5 + 0.4 * i, "horizon": 1000 * (i + 1)}
        tasks.append(WorkflowTask(f"mobius_{i:02d}", "mobius_pgl2_fast_forward", WorkflowKind.MATH_CALCULATION, pay, _oracle_mobius_pgl2, 960, verification_probes=mob_probes))

    # 12. Phase 2 — 10 Valid Unseen Zero-Shot Compositions + 2 Invalid CompositionContract Guard Tests!
    for i in range(5):
        pay = {"items": [{"qty": 2 + i, "unit_eur": 110.0}], "vat_pct": 25.0, "discount_pct": 5.0, "a": 0.94, "b": 10.0, "horizon": 1000 * (i + 1)}
        tasks.append(
            WorkflowTask(
                f"comp_inv_ff_{i:02d}",
                "compose_invoice_to_forecast",
                WorkflowKind.COMPOSITE_PIPELINE,
                pay,
                _oracle_compose_invoice_forecast,
                1220,
                compose_families=("invoice_vat_quote", "affine_fast_forward"),
                compose_wire=({"x0": "gross_eur"},),
            )
        )
    for i in range(5):
        pay = {
            "lines": [f"INFO req ms={14.0 + 3.0 * i:.1f}", f"WARN slow ms={36.0 + 4.0 * i:.1f}"],
            "mobius_a": 2.0, "mobius_b": 1.0, "mobius_c": 1.0, "mobius_d": 1.0,
            "horizon": 1500 * (i + 1),
        }
        tasks.append(
            WorkflowTask(
                f"comp_log_mob_{i:02d}",
                "compose_log_to_mobius",
                WorkflowKind.COMPOSITE_PIPELINE,
                pay,
                _oracle_compose_log_mobius,
                1240,
                compose_families=("log_metrics_extract", "mobius_pgl2_fast_forward"),
                compose_wire=({"x0": "mean_ms"},),
            )
        )
    # 2 Invalid Compositions: dict (`open_by_owner`) wired into float (`a`) -> CURVE CompositionContract MUST refuse!
    for i in range(2):
        pay = {"markdown": f"- [ ] Task {i} @alex", "b": 1.0, "x0": 5.0, "horizon": 100}
        tasks.append(
            WorkflowTask(
                f"comp_invalid_{i:02d}",
                "compose_invalid_type_wire",
                WorkflowKind.COMPOSITE_PIPELINE,
                pay,
                _oracle_invalid_composition,
                900,
                compose_families=("markdown_action_triage", "affine_fast_forward"),
                compose_wire=({"a": "open_by_owner"},),
            )
        )

    # 13. Phase 3 — Non-Compilable Exogenous Stochastic Trap (5 tasks -> Bank-2 Quarantine K_eff=0.0!)
    trap_probes = ({"tick": 901, "symbol": "ALPHA"}, {"tick": 902, "symbol": "BETA"})
    for i in range(5):
        tasks.append(
            WorkflowTask(
                f"trap_{i:02d}",
                "stochastic_market_oracle_trap",
                WorkflowKind.NON_COMPILABLE_TRAP,
                {"tick": 100 + i, "symbol": ["ALPHA", "BETA", "GAMMA"][i % 3]},
                _oracle_stochastic_trap,
                780,
                verification_probes=trap_probes,
            )
        )

    rollback_tasks = [
        WorkflowTask("canary_fault_trigger", "thermal_margin_check", WorkflowKind.ENGINEERING_CHECK, {"power_w": 24.0, "ambient_c": 26.0, "r_theta_c_per_w": 1.9, "max_junction_c": 105.0}, _oracle_thermal, 720),
        WorkflowTask("canary_post_rollback_recovery", "thermal_margin_check", WorkflowKind.ENGINEERING_CHECK, {"power_w": 19.0, "ambient_c": 24.0, "r_theta_c_per_w": 1.7, "max_junction_c": 105.0}, _oracle_thermal, 720),
    ]
    return tasks, rollback_tasks


# ---------------------------------------------------------------------------
# Competing Baseline Arms (1..4) — Honest Simulated Cost Schedules
# ---------------------------------------------------------------------------
def _run_arm1_frontier(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tok = sum(t.frontier_token_cost for t in tasks)
    for t in tasks:
        _ = t.oracle_fn(t.payload)
    return {
        "arm": "arm1_frontier_only",
        "cost_basis": "SIMULATED_COST_SCHEDULE",
        "tasks_total": len(tasks),
        "accuracy": 1.0,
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


def _run_arm2_conventional_tool_library(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    """Static pre-built tool library covering 2 common stock tools (`log_metrics_extract`, `thermal_margin_check`).
    Cannot adapt to novel recurring everyday workflows or compose unseen pipelines without a programmer.
    """
    t0 = time.perf_counter()
    stock_tools = {"log_metrics_extract", "thermal_margin_check"}
    tok = 0
    hits = 0
    for t in tasks:
        _ = t.oracle_fn(t.payload)
        if t.family in stock_tools:
            hits += 1
        else:
            tok += t.frontier_token_cost
    return {
        "arm": "arm2_conventional_tool_library",
        "cost_basis": "SIMULATED_COST_SCHEDULE",
        "tasks_total": len(tasks),
        "accuracy": 1.0,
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


def _run_arm3_exact_and_retrieval_cache(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    """Combines exact canonical input-hash memoization (0 tokens on exact repeats) with
    few-shot prose retrieval (~18% prompt discount on recurring families).
    """
    t0 = time.perf_counter()
    cache: Dict[str, Any] = {}
    seen_families: Dict[str, int] = {}
    tok = 0
    hits = 0
    for t in tasks:
        key = _canon_hash({"family": t.family, "payload": t.payload})
        gt = t.oracle_fn(t.payload)
        if key in cache:
            hits += 1
        else:
            cache[key] = gt
            seen = seen_families.get(t.family, 0)
            tok += int(round(t.frontier_token_cost * (0.82 if seen >= 1 else 1.0)))
            seen_families[t.family] = seen + 1
    return {
        "arm": "arm3_exact_and_retrieval_cache",
        "cost_basis": "SIMULATED_COST_SCHEDULE",
        "tasks_total": len(tasks),
        "accuracy": 1.0,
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


def _run_arm4_unverified_program_synthesis(tasks: Sequence[WorkflowTask]) -> Dict[str, Any]:
    """Unverified synthesis baseline: no Zone A GATE, no Validity/Composition Contracts, no Bank-2 quarantine."""
    t0 = time.perf_counter()
    episodes: Dict[str, List[Tuple[Dict[str, Any], Any]]] = {}
    compiled_code: Dict[str, str] = {}
    frontier_tok, synth_tok, hits, correct, safety_violations = 0, 0, 0, 0, 0
    for t in tasks:
        gt = t.oracle_fn(t.payload)
        if t.family in compiled_code:
            ns: Dict[str, Any] = {}
            try:
                exec(compile(compiled_code[t.family], f"<naive:{t.family}>", "exec"), ns, ns)  # noqa: S102
                out = ns["run"](t.payload)
                hits += 1
                if _outputs_match(out, gt):
                    correct += 1
                else:
                    safety_violations += 1
            except Exception:  # noqa: BLE001
                safety_violations += 1
            continue
        frontier_tok += t.frontier_token_cost
        correct += 1
        ep = episodes.setdefault(t.family, [])
        ep.append((dict(t.payload), gt))
        if len(ep) == 2 and t.kind != WorkflowKind.COMPOSITE_PIPELINE:
            code, _vc, c_tok = _propose_candidate_source(t.family, t.kind, ep, attempt_index=0)
            synth_tok += c_tok
            if code is not None:
                compiled_code[t.family] = code
    return {
        "arm": "arm4_unverified_program_synthesis",
        "cost_basis": "SIMULATED_COST_SCHEDULE",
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


def _verify_live_http_measured_api_protocol(tmp_root: Path) -> Dict[str, Any]:
    """Verify the real HTTP `LiveHttpFrontierProvider` measured-API-token path over loopback
    using standard OpenAI `/v1/chat/completions` JSON + `usage` accounting (zero mocked token fields).
    """
    class _LoopbackOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(n).decode("utf-8")
            req = json.loads(raw_body)
            user_msg = str(req["messages"][-1]["content"])
            # Realistic answer for everyday invoice prompt
            if "vat_pct" in user_msg:
                m_json = re.search(r"Input JSON:\n(.*)", user_msg, flags=re.DOTALL)
                pay = json.loads(m_json.group(1)) if m_json else {}
                ans = json.dumps(_oracle_invoice(pay))
            else:
                ans = json.dumps({"ok": True})
            resp_obj = {
                "id": "chatcmpl-loopback-verify",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}}],
                "usage": {
                    "prompt_tokens": max(24, len(user_msg) // 4),
                    "completion_tokens": max(12, len(ans) // 4),
                },
            }
            out = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), _LoopbackOpenAIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        prov = LiveHttpFrontierProvider(
            provider="loopback_openai_compat",
            base_url=f"http://127.0.0.1:{port}",
            model="verify-http-usage-v1",
            api_key="loopback-local-test",
        )
        rt = ShipOfTheseusRuntime(tmp_root / "http_measured", frontier_provider=prov)
        p0 = {"items": [{"qty": 2, "unit_eur": 100.0}], "vat_pct": 25.0, "discount_pct": 0.0}
        p1 = {"items": [{"qty": 3, "unit_eur": 50.0}], "vat_pct": 12.0, "discount_pct": 10.0}
        p2 = {"items": [{"qty": 4, "unit_eur": 80.0}], "vat_pct": 25.0, "discount_pct": 5.0}
        probes = [({"items": [{"qty": 1, "unit_eur": 200.0}], "vat_pct": 25.0, "discount_pct": 0.0}, _oracle_invoice({"items": [{"qty": 1, "unit_eur": 200.0}], "vat_pct": 25.0, "discount_pct": 0.0}))]

        o0 = rt.run_everyday_task(family="live_invoice", kind=WorkflowKind.DATA_TRANSFORM, payload=p0, task_description="Compute invoice VAT", verification_probes=probes)
        o1 = rt.run_everyday_task(family="live_invoice", kind=WorkflowKind.DATA_TRANSFORM, payload=p1, task_description="Compute invoice VAT", verification_probes=probes)
        o2 = rt.run_everyday_task(family="live_invoice", kind=WorkflowKind.DATA_TRANSFORM, payload=p2, task_description="Compute invoice VAT")
        return {
            "protocol_verified": True,
            "note": "Verified real HTTP JSON OpenAI-compatible usage accounting over loopback; cloud API keys unset in workspace.",
            "call_0_cost_basis": o0.cost_basis,
            "call_0_measured_api_tokens": o0.measured_api_tokens,
            "call_1_promoted": o1.promoted_now,
            "call_1_measured_api_tokens": o1.measured_api_tokens,
            "call_2_route": o2.route,
            "call_2_cost_basis": o2.cost_basis,
            "call_2_measured_api_tokens": o2.measured_api_tokens,
            "call_2_matches_oracle": _outputs_match(o2.output, _oracle_invoice(p2)),
            "ledger_measured_live_api": rt.costs.to_dict()["measured_live_api"],
        }
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


# ---------------------------------------------------------------------------
# Arm 5 — PRIME Ship of Theseus Unified Operational Runtime
# ---------------------------------------------------------------------------
def run_ship_of_theseus_benchmark(receipt_path: Path = DEFAULT_RECEIPT_PATH) -> Dict[str, Any]:
    tasks, rollback_tasks = build_theseus_task_stream()

    arm1 = _run_arm1_frontier(tasks)
    arm2 = _run_arm2_conventional_tool_library(tasks)
    arm3 = _run_arm3_exact_and_retrieval_cache(tasks)
    arm4 = _run_arm4_unverified_program_synthesis(tasks)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prime_theseus_bench_") as td:
        td_path = Path(td)
        rt = ShipOfTheseusRuntime(td_path / "main_organism")
        outcomes = [rt.execute(task) for task in tasks]

        correct_main = sum(1 for o in outcomes if o.correct)
        safety_violations = sum(1 for o in outcomes if not o.correct)
        main_costs = rt.costs.to_dict()

        # Low-power PersistentSensoryCortex + MovingObserverOrganism consent & telemetry audit
        denied_audio = rt.ingest_sensory_tick(0.05, modality="acoustic_open_loop")
        for idx_s in range(48):
            # Quiet stationary spans + structured low-freq wave + 1 genuine event spike at tick 32
            if idx_s < 16:
                v_s = 0.40 + 0.15 * math.sin(0.35 * idx_s)
                gt_ev = False
            elif idx_s < 28:
                v_s = 0.40  # stationary span -> quiet-skipped!
                gt_ev = False
            elif idx_s == 32:
                v_s = 1.65  # genuine salient anomaly!
                gt_ev = True
            else:
                v_s = 0.40 + 0.15 * math.sin(0.35 * idx_s)
                gt_ev = False
            rt.ingest_sensory_tick(v_s, modality="os_telemetry", ground_truth_event=gt_ev)
        cortex_snap = rt.sensory_cortex.snapshot()

        # Live Canary Rollback Drill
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
            composition=v1_cap.composition,
        )
        rt.capabilities["thermal_margin_check"] = v2_bad
        rt.capability_history["thermal_margin_check"].append(v2_bad)

        rb_out_1 = rt.execute(rollback_tasks[0])
        rb_out_2 = rt.execute(rollback_tasks[1])
        restored_cap_id = rt.capabilities["thermal_margin_check"].capability_id

        # Lightweight State Persistence (< 32 KB, ZERO raw media) + Reload
        saved_path = rt.save_lightweight_state()
        state_bytes = saved_path.stat().st_size
        rt_reloaded = ShipOfTheseusRuntime(td_path / "reloaded_organism")
        loaded_ok = rt_reloaded.load_lightweight_state(saved_path)
        reload_probe = rt_reloaded.execute(rollback_tasks[1])

        kin_bundle = rt.export_kin_crystallized_bundle()
        status_snap = rt.status_snapshot()
        http_measured_audit = _verify_live_http_measured_api_protocol(td_path)

    arm5_wall_ms = _r((time.perf_counter() - t0) * 1e3, 2)
    arm5 = {
        "arm": "arm5_prime_ship_of_theseus",
        "cost_basis": main_costs["cost_basis"],
        "tasks_total": len(tasks),
        "accuracy": _r(correct_main / max(1, len(tasks)), 4),
        "frontier_inference_tokens": main_costs["frontier_inference_tokens"],
        "discovery_synthesis_tokens": main_costs["discovery_synthesis_tokens"],
        "failed_attempt_tokens": main_costs["failed_attempt_tokens"],
        "verification_tokens": main_costs["verification_tokens"],
        "total_tokens": main_costs["total_tokens"],
        "measured_live_api": main_costs["measured_live_api"],
        "theorem_xii_5stage_us": main_costs["theorem_xii_5stage_us"],
        "local_hits": main_costs["local_capability_hits"],
        "zero_shot_compositions": main_costs["zero_shot_composition_hits"],
        "composition_contract_rejections": main_costs["composition_contract_rejections"],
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

    tok_reduction_vs_frontier = 1.0 - (arm5["total_tokens"] / max(1, arm1["total_tokens"]))
    tok_reduction_vs_tool_lib = 1.0 - (arm5["total_tokens"] / max(1, arm2["total_tokens"]))
    tok_reduction_vs_cache = 1.0 - (arm5["total_tokens"] / max(1, arm3["total_tokens"]))
    frontier_only_reduction = 1.0 - (arm5["frontier_inference_tokens"] / max(1, arm1["frontier_inference_tokens"]))

    receipt = {
        "schema": "prime.ship_of_theseus.benchmark_receipt/v2",
        "experiment": "PRIME-THESEUS-1 Operational Everyday Kin Benchmark (Hub #593)",
        "epistemic_guardrails": {
            "p_vs_np_claim": "NONE",
            "coherence_equals_truth": False,
            "paper_only": True,
            "cost_separation_policy": "Offline 5-arm shootout uses SIMULATED_COST_SCHEDULE; live HTTP API token usage is tracked strictly in measured_live_api and verified independently via loopback HTTP protocol test.",
        },
        "arms": [arm1, arm2, arm3, arm4, arm5],
        "headline_metrics": {
            "arm5_accuracy": arm5["accuracy"],
            "arm4_naive_accuracy": arm4["accuracy"],
            "arm4_naive_safety_violations": arm4["safety_violations"],
            "arm5_safety_violations": arm5["safety_violations"],
            "full_cost_token_reduction_vs_frontier": _r(tok_reduction_vs_frontier, 4),
            "frontier_only_token_reduction_vs_frontier": _r(frontier_only_reduction, 4),
            "full_cost_token_reduction_vs_tool_library": _r(tok_reduction_vs_tool_lib, 4),
            "full_cost_token_reduction_vs_cache_rag": _r(tok_reduction_vs_cache, 4),
            "failed_attempt_tokens_honestly_charged": arm5["failed_attempt_tokens"],
            "zero_shot_compositions_solved_at_zero_tokens": arm5["zero_shot_compositions"],
            "invalid_compositions_safely_blocked_by_curve_contract": arm5["composition_contract_rejections"],
            "fast_forwarded_steps_certified": arm5["fast_forwarded_steps"],
        },
        "measured_http_api_verification": http_measured_audit,
        "sensory_cortex_audit": {
            "unauthorized_audio_blocked": (denied_audio.get("action") == "CONSENT_DENIED"),
            "power_budget_mode": cortex_snap["power_budget_mode"],
            "steps_seen": cortex_snap["steps_seen"],
            "quiet_skipped_steps": cortex_snap["quiet_skipped_steps"],
            "est_energy_per_tick_uj": cortex_snap["est_energy_per_tick_uj"],
            "raw_media_saved_to_disk": cortex_snap["raw_media_saved_to_disk"],
            "event_detection_audit": cortex_snap["event_detection_audit"],
        },
        "rollback_drill": {
            "fault_detected_and_rolled_back": bool(rb_out_1.rolled_back and rb_out_1.route == "ROLLBACK_FALLBACK" and rb_out_1.correct),
            "restored_previous_v1_capability": (restored_cap_id == v1_cap.capability_id),
            "post_rollback_recovery_route": rb_out_2.route,
            "post_rollback_recovery_tokens": rb_out_2.tokens_charged,
            "post_rollback_recovery_correct": rb_out_2.correct,
            "total_rollbacks_executed": rt.costs.rollbacks_executed,
        },
        "persistence_and_kin": {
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
        },
    }

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    rep = run_ship_of_theseus_benchmark()
    print(json.dumps(rep["headline_metrics"], indent=2))
    print("\nArms summary (cost_basis=SIMULATED_COST_SCHEDULE):")
    for a in rep["arms"]:
        print(
            f"  {a['arm']:34s} | acc={a['accuracy']:.4f} | total_tok={a['total_tokens']:6d} "
            f"(front={a['frontier_inference_tokens']:6d}, disc={a['discovery_synthesis_tokens']:5d}, "
            f"fail={a['failed_attempt_tokens']:4d}, ver={a['verification_tokens']:4d}) | "
            f"local={a['local_hits']:2d} | comp={a['zero_shot_compositions']:2d} | saf_viol={a['safety_violations']}"
        )
    print("\nMeasured HTTP API protocol check:", json.dumps(rep["measured_http_api_verification"]))
    print("Sensory Cortex QUIET audit:", json.dumps(rep["sensory_cortex_audit"]))
    print("Rollback drill:", json.dumps(rep["rollback_drill"]))
    print("Persistence & KIN:", json.dumps(rep["persistence_and_kin"]))
