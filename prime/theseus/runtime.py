"""Ship of Theseus Self-Compiling Runtime (`prime/theseus/runtime.py`).

Progressively replaces expensive frontier-model reasoning with small, verified,
pure-Python-stdlib / algebraic / native-routed executable capabilities through
ONE minimal cohesive loop:

  Observe (MovingObserver + FastSeams + SphericalGeneJEPA)
    -> Bank-2 Quarantine Check (K_eff = 0.0 instant abstention on traps)
    -> Bank-1 Capability or Zero-Shot Composition Execution (0 frontier tokens)
    -> Frontier Fallback + Episode Recording (only when no valid gene exists)
    -> Bounded Zone A SiblingFoundry Proposal (`python3 -I` isolated jail)
    -> Independent Non-Circular Held-Out Verification + Applicability + Cost Gate
    -> Promotion to Bank 1 + KIN Local-Software Crystallization (`kin.crystallized_tool/v1`)
    -> Continuous Canary Monitoring + Automatic Rollback & Seamless Fallback

Pure NumPy + Python stdlib, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
import fractions
import decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np

from prime.genes.executable_gene_kernel import (
    ExecutableGene,
    ExecutableGeneStore,
    JEPA_DIM,
    SphericalGeneJEPA,
)
from prime.genes.genesis_dna_runtime import SharedFernLogosRegistry
from prime.native.nervous_cell import (
    AdaptiveNervousCell,
    NervousCellConfig,
    OnlinePrequentialRLS,
    TheoremXFastForwarder,
)
from prime.native.sensory_cortex import (
    PersistentSensoryCortex,
    SensoryCortexConfig,
)
from prime.observer.moving_observer import (
    EventPreservationCertificate,
    MovingObserverConfig,
    MovingObserverOrganism,
)
from prime.plato.adaptive_language import (
    AdaptiveMathLanguageEngine,
    brent_discovery_cost_gate,
)
from prime.theseus.free_will_discovery import (
    GeneOriginClass,
    GeneProvenance,
    autonomous_blind_discover_or_compose,
    get_prime_runtime_identity,
)
from prime.sandbox.sibling_foundry import SiblingFoundry
from prime.theseus.adaptive_memory import (
    AdaptiveMemoryConfig,
    AdaptiveResolutionMemory,
)
from prime.theseus.temporal_pincer import (
    KinGoalActionPincer,
    SADLDemandSupplyMonitor,
)


def _r(v: float, digits: int = 6) -> float:
    rv = round(float(v), digits)
    return 0.0 if rv == 0.0 else rv


def _canon_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class WorkflowKind(str, Enum):
    DATA_TRANSFORM = "data_transform"
    MATH_CALCULATION = "math_calculation"
    ENGINEERING_CHECK = "engineering_check"
    SENSORY_PREDICTION = "sensory_prediction"
    SOFTWARE_ANALYSIS = "software_analysis"
    COMPOSITE_PIPELINE = "composite_pipeline"
    NON_COMPILABLE_TRAP = "non_compilable_trap"


@dataclass(frozen=True)
class ValidityContract:
    """Explicit applicability contract checked BEFORE every local capability execution."""

    family: str
    required_keys: Tuple[str, ...]
    numeric_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    max_error_tol: float = 1e-6

    def check(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        if not isinstance(payload, dict):
            return False, "payload_not_dict"
        for k in self.required_keys:
            if k not in payload:
                return False, f"missing_required_key:{k}"
        for k, (lo, hi) in self.numeric_bounds.items():
            if k in payload:
                val = payload[k]
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    return False, f"non_finite_numeric:{k}"
                if float(val) < lo or float(val) > hi:
                    return False, f"out_of_domain:{k}={val}_not_in_[{lo},{hi}]"
        return True, "valid"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "required_keys": list(self.required_keys),
            "numeric_bounds": {k: [lo, hi] for k, (lo, hi) in self.numeric_bounds.items()},
            "max_error_tol": self.max_error_tol,
        }


@dataclass(frozen=True)
class WorkflowTask:
    """A concrete recurring KIN / engineering / sensory / software task instance."""

    task_id: str
    family: str
    kind: WorkflowKind
    payload: Dict[str, Any]
    # Immutable ground-truth oracle used strictly for independent verification & benchmark scoring
    oracle_fn: Callable[[Dict[str, Any]], Any]
    frontier_token_cost: int = 750
    compose_families: Tuple[str, ...] = ()
    # Optional typed port wiring for stage i -> stage i+1: maps dst_key -> src_key_in_prev_output
    compose_wire: Tuple[Dict[str, str], ...] = ()
    # Optional deterministic verification probes held out from the sibling proposer
    verification_probes: Tuple[Dict[str, Any], ...] = ()
    allow_compilation: bool = True


@dataclass(frozen=True)
class CompositionContract:
    """CURVE-aligned mathematical composition contract (`#585` Thm XIV / `#591` Thm XV).

    Verifies type compatibility and codomain-to-domain containment BEFORE composing
    two verified Bank-1 capabilities `f_B o f_A` across a typed wire map.
    """

    input_types: Dict[str, str] = field(default_factory=dict)
    output_types: Dict[str, str] = field(default_factory=dict)
    output_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    algebraic_class: str = "PURE_STRUCTURAL_MAP"
    lean_anchor: str = "ProjectPlatoPhase15AdaptiveLanguage.lean"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_types": dict(self.input_types),
            "output_types": dict(self.output_types),
            "output_bounds": {k: [lo, hi] for k, (lo, hi) in self.output_bounds.items()},
            "algebraic_class": self.algebraic_class,
            "lean_anchor": self.lean_anchor,
        }


def _types_compatible(src_type: str, dst_type: str) -> bool:
    if src_type == dst_type or dst_type == "any" or src_type == "any":
        return True
    if src_type in ("int", "float") and dst_type == "float":
        return True
    return False


def verify_composition_contract(
    cap_a: "CompiledCapability",
    cap_b: "CompiledCapability",
    wire: Dict[str, str],
) -> Tuple[bool, str]:
    """Static + interval containment verification of `cap_b o cap_a` under `wire: {dst_b: src_a}`."""
    for dst_key, src_key in wire.items():
        if cap_a.composition.output_types and src_key not in cap_a.composition.output_types:
            return False, f"missing_stage_a_output:{src_key}"
        src_t = cap_a.composition.output_types.get(src_key, "any")
        dst_t = cap_b.composition.input_types.get(dst_key, "any")
        if not _types_compatible(src_t, dst_t):
            return False, f"type_mismatch:{src_key}({src_t})->{dst_key}({dst_t})"
        # Check strict interval containment codom(A) <= dom(B) when BOTH codomain of A and domain of B are bounded
        if src_key in cap_a.composition.output_bounds and dst_key in cap_b.contract.numeric_bounds:
            a_lo, a_hi = cap_a.composition.output_bounds[src_key]
            b_lo, b_hi = cap_b.contract.numeric_bounds[dst_key]
            if a_hi < b_lo or a_lo > b_hi:
                return False, f"disjoint_domain_codomain:{src_key}[{a_lo},{a_hi}]_vs_{dst_key}[{b_lo},{b_hi}]"
            if a_lo < b_lo or a_hi > b_hi:
                return False, f"codomain_exceeds_domain:{src_key}[{a_lo},{a_hi}]_not_subset_of_{dst_key}[{b_lo},{b_hi}]"
    return True, "composition_contract_certified"


_ALLOWED_BANK1_MODULES = {
    "math": math,
    "re": re,
    "ast": ast,
    "json": json,
    "statistics": statistics,
    "decimal": decimal,
    "fractions": fractions,
}

_FORBIDDEN_BANK1_CALLS = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "memoryview",
    }
)


def _safe_bank1_import(
    name: str,
    globals_dict: Optional[Dict[str, Any]] = None,
    locals_dict: Optional[Dict[str, Any]] = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    del globals_dict, locals_dict, fromlist
    if level != 0 or name not in _ALLOWED_BANK1_MODULES:
        raise PermissionError(f"bank1_forbidden_import:{name}")
    return _ALLOWED_BANK1_MODULES[name]


_SAFE_BANK1_BUILTINS: Dict[str, Any] = {
    "__import__": _safe_bank1_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "ZeroDivisionError": ZeroDivisionError,
    "zip": zip,
}


def validate_bank1_ast_safety(code_source: str) -> Tuple[bool, str]:
    """Static AST firewall ensuring promoted Bank-1 code is pure deterministic stdlib with zero host/IO escape."""
    try:
        tree = ast.parse(code_source)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"
    has_run = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            has_run = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if alias.name not in _ALLOWED_BANK1_MODULES or root_mod not in _ALLOWED_BANK1_MODULES:
                    return False, f"forbidden_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or mod not in _ALLOWED_BANK1_MODULES:
                return False, f"forbidden_import_from:{mod}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"forbidden_dunder_attr:{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_BANK1_CALLS or (node.id.startswith("__") and node.id != "__name__"):
                return False, f"forbidden_identifier:{node.id}"
    if not has_run:
        return False, "missing_run_entrypoint"
    return True, "ast_safe"


_PASSIVE_TELEMETRY_MODALITIES = frozenset({"os_telemetry", "cpu_load", "thermal_nominal", "memory_pressure"})
_AUDIO_CONSENT_MODALITIES = frozenset({"acoustic_open_loop", "microphone", "audio", "voice_input"})
_OPTICAL_CONSENT_MODALITIES = frozenset({"camera", "webcam", "optical", "screen", "live_eye"})


@dataclass(frozen=True)
class MeasuredApiUsage:
    """Strictly measured token consumption returned by a REAL live HTTP model API."""

    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens) + int(self.completion_tokens)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "wall_ms": _r(self.wall_ms, 2),
        }


class LiveHttpFrontierProvider:
    """Zero-dependency stdlib HTTP bridge to real OpenAI-compatible or Anthropic endpoints.

    ONLY reports `MeasuredApiUsage` from actual HTTP API `usage` responses.
    Never fabricates live token counts when offline.
    """

    def __init__(
        self,
        *,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 25.0,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.provider = provider or ""
        self.base_url = (base_url or "").rstrip("/")
        self.model = model or ""
        self.api_key = api_key or ""
        if not self.provider:
            self._autodetect()

    def _autodetect(self) -> None:
        if os.environ.get("OPENAI_API_KEY"):
            self.provider = "openai"
            self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com").rstrip("/")
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "gpt-4o-mini")
            self.api_key = os.environ["OPENAI_API_KEY"]
        elif os.environ.get("ANTHROPIC_API_KEY"):
            self.provider = "anthropic"
            self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "claude-3-5-haiku-latest")
            self.api_key = os.environ["ANTHROPIC_API_KEY"]
        elif os.environ.get("OPENROUTER_API_KEY"):
            self.provider = "openrouter"
            self.base_url = "https://openrouter.ai/api"
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "openai/gpt-4o-mini")
            self.api_key = os.environ["OPENROUTER_API_KEY"]
        elif os.environ.get("PRIME_LOCAL_LLM_URL"):
            self.provider = "local_openai_compat"
            self.base_url = os.environ["PRIME_LOCAL_LLM_URL"].rstrip("/")
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "qwen2.5-coder:7b")
            self.api_key = os.environ.get("PRIME_LOCAL_LLM_KEY", "local")
        elif os.environ.get("MLX_LM_SERVER_URL"):
            # Compatible with local `mlx_lm.server` OpenAI-compatible HTTP endpoint
            self.provider = "mlx_lm_local"
            self.base_url = os.environ["MLX_LM_SERVER_URL"].rstrip("/")
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")
            self.api_key = "local"
        elif os.environ.get("LLAMA_SERVER_URL"):
            # Compatible with local `llama.cpp` `llama-server` OpenAI-compatible HTTP endpoint
            self.provider = "llama_cpp_local"
            self.base_url = os.environ["LLAMA_SERVER_URL"].rstrip("/")
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "local-gguf")
            self.api_key = "local"
        elif os.environ.get("OLLAMA_BASE_URL"):
            self.provider = "ollama_local"
            self.base_url = os.environ["OLLAMA_BASE_URL"].rstrip("/")
            self.model = os.environ.get("PRIME_FRONTIER_MODEL", "qwen2.5:3b")
            self.api_key = "ollama"

    @property
    def configured(self) -> bool:
        return bool(self.provider and self.base_url and self.model)

    def chat_json(self, system_prompt: str, user_prompt: str) -> Tuple[str, MeasuredApiUsage]:
        if not self.configured:
            raise RuntimeError("no_live_frontier_provider_configured")
        t0 = time.perf_counter()
        if self.provider == "anthropic":
            url = f"{self.base_url}/v1/messages"
            body = {
                "model": self.model,
                "max_tokens": 1024,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            }
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            wall_ms = (time.perf_counter() - t0) * 1e3
            text = "".join(b.get("text", "") for b in raw.get("content", []) if isinstance(b, dict))
            u = raw.get("usage", {})
            usage = MeasuredApiUsage(
                provider=self.provider,
                model=self.model,
                prompt_tokens=int(u.get("input_tokens", 0)),
                completion_tokens=int(u.get("output_tokens", 0)),
                wall_ms=wall_ms,
            )
            return text, usage

        url = f"{self.base_url}/v1/chat/completions"
        body = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1e3
        text = str(raw["choices"][0]["message"]["content"])
        u = raw.get("usage", {})
        usage = MeasuredApiUsage(
            provider=self.provider,
            model=self.model,
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            wall_ms=wall_ms,
        )
        return text, usage

    def synthesize_capability_code(
        self,
        family: str,
        task_description: str,
        examples: Sequence[Tuple[Dict[str, Any], Any]],
    ) -> Tuple[Optional[str], MeasuredApiUsage]:
        """Ask the live frontier model to synthesize a pure-stdlib `def run(payload):` routine."""
        sys_p = (
            "You synthesize compact, deterministic, pure Python 3 stdlib-only functions. "
            "Output ONLY valid Python code defining `def run(payload):` with zero third-party imports, "
            "zero network/file IO, and explicit ValueError checks for invalid inputs."
        )
        usr_p = (
            f"Family: {family}\n"
            f"Task: {task_description}\n"
            f"Observed input/output examples JSON:\n{json.dumps(list(examples[:4]), default=str)}\n"
            "Return ONLY the Python source code for `def run(payload):`."
        )
        text, usage = self.chat_json(sys_p, usr_p)
        m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
        code = (m.group(1) if m else text).strip()
        if "def run(" not in code:
            return None, usage
        return code + "\n", usage


@dataclass
class CompiledCapability:
    """A Bank-1 verified, content-addressed, rollback-capable executable capability."""

    capability_id: str
    family: str
    kind: WorkflowKind
    version: int
    code_source: str
    code_sha256: str
    contract: ValidityContract
    jepa_z: np.ndarray
    key_4d: np.ndarray
    val_2d: np.ndarray
    origin_sibling_id: str
    compilation_tokens: int
    verification_us: float
    mean_exec_us: float = 0.0
    executions: int = 0
    canary_failures: int = 0
    active: bool = True
    previous_version_id: Optional[str] = None
    substrate_route: Dict[str, Any] = field(default_factory=dict)
    executable_gene_id: Optional[str] = None
    composition: CompositionContract = field(default_factory=CompositionContract)
    provenance: GeneProvenance = field(
        default_factory=lambda: GeneProvenance(
            origin_class=GeneOriginClass.LEGACY_HANDCODED_SCHEMA_TEMPLATE,
            discovery_engine="legacy_default",
            schema_key_hint_free=False,
        )
    )

    def to_kin_tool_manifest(self) -> Dict[str, Any]:
        """Export as a model-agnostic KIN One-Tool-Table (`E1`) local software bundle."""
        return {
            "schema": "kin.crystallized_tool/v1",
            "tool_id": f"prime.theseus.{self.family}.v{self.version}",
            "capability_id": self.capability_id,
            "family": self.family,
            "kind": self.kind.value,
            "version": self.version,
            "code_sha256": self.code_sha256,
            "validity_contract": self.contract.to_dict(),
            "composition_contract": self.composition.to_dict(),
            "provenance": self.provenance.to_dict(),
            "origin_sibling_id": self.origin_sibling_id,
            "active": self.active,
            "rollback_target": self.previous_version_id,
            "substrate_route": self.substrate_route,
            "executable_gene_id": self.executable_gene_id,
            "epistemic_guardrails": {
                "p_vs_np_claim": "NONE",
                "coherence_equals_truth": False,
                "paper_only": True,
                "stdlib_only_jailed": True,
            },
            "code_source": self.code_source,
        }


@dataclass
class FullCostAccount:
    """Honest end-to-end cost ledger separating MEASURED LIVE API tokens from SIMULATED cost schedules,
    plus PAPER #586 Theorem XII 5-stage joint efficiency timing (`C_disc, C_comp, C_exec, C_ver, C_cert`).
    """

    # Simulated cost schedule (used strictly for offline reproducible benchmarks when no live HTTP API is called)
    frontier_inference_tokens: int = 0
    discovery_synthesis_tokens: int = 0
    failed_attempt_tokens: int = 0
    verification_tokens: int = 0

    # Strictly measured live API usage (ONLY incremented from real HTTP API `usage` responses!)
    measured_api_prompt_tokens: int = 0
    measured_api_completion_tokens: int = 0
    measured_api_calls: int = 0
    measured_api_wall_ms: float = 0.0
    measured_api_providers: List[str] = field(default_factory=list)

    # PAPER #586 Theorem XII 5-Stage Joint Efficiency timings (microseconds)
    c_disc_us: float = 0.0
    c_comp_us: float = 0.0
    c_exec_us: float = 0.0
    c_ver_us: float = 0.0
    c_cert_us: float = 0.0

    local_exec_us: float = 0.0
    compile_verify_us: float = 0.0
    frontier_calls: int = 0
    local_capability_hits: int = 0
    zero_shot_composition_hits: int = 0
    composition_contract_rejections: int = 0
    fast_forwarded_steps: int = 0
    compilations_attempted: int = 0
    compilations_promoted: int = 0
    compilations_rejected: int = 0
    rollbacks_executed: int = 0
    bank2_quarantines: int = 0

    def record_measured_api(self, usage: MeasuredApiUsage) -> None:
        self.measured_api_prompt_tokens += int(usage.prompt_tokens)
        self.measured_api_completion_tokens += int(usage.completion_tokens)
        self.measured_api_calls += 1
        self.measured_api_wall_ms += float(usage.wall_ms)
        tag = f"{usage.provider}:{usage.model}"
        if tag not in self.measured_api_providers:
            self.measured_api_providers.append(tag)

    @property
    def measured_api_total_tokens(self) -> int:
        return self.measured_api_prompt_tokens + self.measured_api_completion_tokens

    @property
    def total_tokens(self) -> int:
        return (
            self.frontier_inference_tokens
            + self.discovery_synthesis_tokens
            + self.failed_attempt_tokens
            + self.verification_tokens
        )

    @property
    def cost_basis(self) -> str:
        if self.measured_api_calls > 0 and self.total_tokens == 0:
            return "MEASURED_LIVE_API"
        if self.measured_api_calls > 0 and self.total_tokens > 0:
            return "HYBRID_MEASURED_API_AND_SIMULATED_SCHEDULE"
        return "SIMULATED_COST_SCHEDULE"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cost_basis": self.cost_basis,
            "measured_live_api": {
                "prompt_tokens": self.measured_api_prompt_tokens,
                "completion_tokens": self.measured_api_completion_tokens,
                "total_tokens": self.measured_api_total_tokens,
                "api_calls": self.measured_api_calls,
                "wall_ms": _r(self.measured_api_wall_ms, 2),
                "providers": list(self.measured_api_providers),
            },
            "simulated_cost_schedule": {
                "frontier_inference_tokens": self.frontier_inference_tokens,
                "discovery_synthesis_tokens": self.discovery_synthesis_tokens,
                "failed_attempt_tokens": self.failed_attempt_tokens,
                "verification_tokens": self.verification_tokens,
                "total_tokens": self.total_tokens,
            },
            "theorem_xii_5stage_us": {
                "C_disc_us": _r(self.c_disc_us, 2),
                "C_comp_us": _r(self.c_comp_us, 2),
                "C_exec_us": _r(self.c_exec_us, 2),
                "C_ver_us": _r(self.c_ver_us, 2),
                "C_cert_us": _r(self.c_cert_us, 2),
            },
            # Legacy top-level convenience aliases (clearly mapped to simulated schedule)
            "frontier_inference_tokens": self.frontier_inference_tokens,
            "discovery_synthesis_tokens": self.discovery_synthesis_tokens,
            "failed_attempt_tokens": self.failed_attempt_tokens,
            "verification_tokens": self.verification_tokens,
            "total_tokens": self.total_tokens,
            "local_exec_us": _r(self.local_exec_us, 2),
            "compile_verify_us": _r(self.compile_verify_us, 2),
            "frontier_calls": self.frontier_calls,
            "local_capability_hits": self.local_capability_hits,
            "zero_shot_composition_hits": self.zero_shot_composition_hits,
            "composition_contract_rejections": self.composition_contract_rejections,
            "fast_forwarded_steps": self.fast_forwarded_steps,
            "compilations_attempted": self.compilations_attempted,
            "compilations_promoted": self.compilations_promoted,
            "compilations_rejected": self.compilations_rejected,
            "rollbacks_executed": self.rollbacks_executed,
            "bank2_quarantines": self.bank2_quarantines,
        }


@dataclass(frozen=True)
class ExecutionOutcome:
    task_id: str
    family: str
    route: str  # "BANK1_CAPABILITY" | "ZERO_SHOT_COMPOSITION" | "ADAPTIVE_SENSORY_LOCAL" | "FRONTIER_FALLBACK" | "ROLLBACK_FALLBACK"
    output: Any
    correct: bool
    tokens_charged: int
    exec_us: float
    capability_id: Optional[str] = None
    promoted_now: bool = False
    rolled_back: bool = False
    notes: str = ""
    cost_basis: str = "SIMULATED_COST_SCHEDULE"
    measured_api_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "route": self.route,
            "output": self.output,
            "correct": self.correct,
            "tokens_charged": self.tokens_charged,
            "measured_api_tokens": self.measured_api_tokens,
            "cost_basis": self.cost_basis,
            "exec_us": _r(self.exec_us, 2),
            "capability_id": self.capability_id,
            "promoted_now": self.promoted_now,
            "rolled_back": self.rolled_back,
            "notes": self.notes,
        }


def _family_embeddings(family: str, kind: WorkflowKind, required_keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic unit-sphere S^15 JEPA signature + 4D FastSeams key + 2D family tag."""
    h = hashlib.sha256(f"{kind.value}:{family}:{','.join(sorted(required_keys))}".encode("utf-8")).digest()
    raw16 = np.array([((b / 127.5) - 1.0) for b in h[:JEPA_DIM]], dtype=np.float64)
    z = raw16 / max(1e-12, float(np.linalg.norm(raw16)))
    k4 = raw16[:4] / max(1e-12, float(np.linalg.norm(raw16[:4])))
    v2 = raw16[4:6] / max(1e-12, float(np.linalg.norm(raw16[4:6])))
    return z, k4, v2


def _outputs_match(actual: Any, expected: Any, tol: float = 1e-5) -> bool:
    """Strict structural + floating-point comparison (never conflates types or booleans)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isfinite(float(actual)) and abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_outputs_match(actual[k], expected[k], tol=tol) for k in expected)
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        return all(_outputs_match(a, b, tol=tol) for a, b in zip(actual, expected))
    return actual == expected


def _infer_composition_contract(
    family: str,
    kind: WorkflowKind,
    sample_in: Dict[str, Any],
    sample_out: Any,
) -> CompositionContract:
    """Infer CURVE-aligned typed input/output schemas & codomain bounds from observed boundary examples."""
    def _tname(v: Any) -> str:
        if isinstance(v, bool):
            return "bool"
        if isinstance(v, int):
            return "int"
        if isinstance(v, float):
            return "float"
        if isinstance(v, str):
            return "str"
        if isinstance(v, list):
            return "list"
        if isinstance(v, dict):
            return "dict"
        return "any"

    in_types = {str(k): _tname(v) for k, v in sample_in.items()}
    out_types: Dict[str, str] = {}
    out_bounds: Dict[str, Tuple[float, float]] = {}
    if isinstance(sample_out, dict):
        for k, v in sample_out.items():
            tn = _tname(v)
            out_types[str(k)] = tn
            if tn in ("int", "float"):
                if str(k) in ("total_usd", "net_eur", "vat_eur", "gross_eur", "mean_ms", "p95_ms", "f0_hz", "q_factor", "total_mass_g", "total_power_w", "open_count", "done_count"):
                    out_bounds[str(k)] = (0.0, 1e12)
                elif str(k) == "completion_ratio":
                    out_bounds[str(k)] = (0.0, 1.0)
                elif str(k) == "error_count" or str(k) == "warn_count":
                    out_bounds[str(k)] = (0.0, 1e9)
    alg_class = "PURE_STRUCTURAL_MAP"
    lean_ref = "ProjectPlatoPhase15AdaptiveLanguage.lean"
    if kind == WorkflowKind.MATH_CALCULATION:
        if {"mobius_a", "mobius_b", "mobius_c", "mobius_d"}.issubset(sample_in.keys()):
            alg_class = "MOBIUS_SL2Z_CONJUGATE"
            lean_ref = "ProjectPlatoPhase16WeierstrassBridge.lean"
        elif {"a", "b", "x0", "horizon"}.issubset(sample_in.keys()):
            alg_class = "AFFINE_CONTRACTIVE"
            lean_ref = "ProjectPlatoPhase14CellLaws.lean"
    elif kind == WorkflowKind.ENGINEERING_CHECK:
        alg_class = "ENGINEERING_INVARIANT"
    elif kind == WorkflowKind.DATA_TRANSFORM:
        alg_class = "MONOTONE_ADDITIVE"
    return CompositionContract(
        input_types=in_types,
        output_types=out_types,
        output_bounds=out_bounds,
        algebraic_class=alg_class,
        lean_anchor=lean_ref,
    )


# ---------------------------------------------------------------------------
# Minimal Pure-Stdlib Sibling Synthesizer (Runs Inside Zone A SiblingFoundry)
# ---------------------------------------------------------------------------
def _propose_candidate_source(
    family: str,
    kind: WorkflowKind,
    examples: Sequence[Tuple[Dict[str, Any], Any]],
    *,
    attempt_index: int = 0,
) -> Tuple[Optional[str], ValidityContract, int]:
    """Bounded sibling proposer that inspects observed input/output examples and synthesizes
    a self-contained pure-Python-stdlib `run(payload)` capability + explicit ValidityContract.

    Charges realistic simulated discovery/synthesis tokens (`1100`) when no live HTTP frontier
    provider is active. Deliberately fails or returns an unverified candidate on non-compilable /
    noisy trap families so the independent GATE and Bank-2 quarantine are genuinely exercised.
    """
    synth_tokens = 1100
    if not examples:
        return None, ValidityContract(family=family, required_keys=()), synth_tokens

    sample_in, sample_out = examples[0]
    req_keys = tuple(sorted(sample_in.keys()))

    # 1. Deterministic Data Transform synthesizer (everyday Kin invoices, CSV/tabular cleanup, markdown triage, logs, ledgers)
    if kind == WorkflowKind.DATA_TRANSFORM:
        if "records" in sample_in and isinstance(sample_out, dict) and "total_usd" in sample_out:
            # Realistic synthesis: on attempt 0 if a subtle currency-rounding bug is injected, GATE catches it!
            if attempt_index == 0 and family.endswith("_strict_retry"):
                buggy = (
                    "def run(payload):\n"
                    "    return {'total_usd': 0.0, 'count': len(payload['records']), 'categories': {}}\n"
                )
                return buggy, ValidityContract(family=family, required_keys=("records",)), synth_tokens
            code = (
                "def run(payload):\n"
                "    rates = {'USD': 1.0, 'EUR': 1.08, 'SEK': 0.095, 'GBP': 1.27}\n"
                "    total = 0.0\n"
                "    cats = {}\n"
                "    for row in payload['records']:\n"
                "        cur = str(row.get('currency', 'USD')).upper()\n"
                "        if cur not in rates:\n"
                "            raise ValueError('unsupported_currency:' + cur)\n"
                "        amt = float(row['amount']) * rates[cur]\n"
                "        total += amt\n"
                "        cat = str(row.get('category', 'other'))\n"
                "        cats[cat] = round(cats.get(cat, 0.0) + amt, 4)\n"
                "    return {'total_usd': round(total, 4), 'count': len(payload['records']), 'categories': cats}\n"
            )
            return code, ValidityContract(family=family, required_keys=("records",)), synth_tokens
        if {"items", "vat_pct"}.issubset(sample_in.keys()) and isinstance(sample_out, dict) and "gross_eur" in sample_out:
            code = (
                "def run(payload):\n"
                "    vat_pct = float(payload['vat_pct'])\n"
                "    disc_pct = float(payload.get('discount_pct', 0.0))\n"
                "    if vat_pct < 0.0 or vat_pct > 40.0 or disc_pct < 0.0 or disc_pct > 90.0:\n"
                "        raise ValueError('invalid_vat_or_discount')\n"
                "    sub = 0.0\n"
                "    for it in payload['items']:\n"
                "        qty = float(it.get('qty', 1.0))\n"
                "        unit = float(it['unit_eur'])\n"
                "        if qty < 0.0 or unit < 0.0:\n"
                "            raise ValueError('negative_line_item')\n"
                "        sub += qty * unit\n"
                "    net = sub * (1.0 - disc_pct / 100.0)\n"
                "    vat = net * (vat_pct / 100.0)\n"
                "    gross = net + vat\n"
                "    return {'net_eur': round(net, 2), 'vat_eur': round(vat, 2), 'gross_eur': round(gross, 2), 'item_count': len(payload['items'])}\n"
            )
            vc = ValidityContract(
                family=family,
                required_keys=("items", "vat_pct"),
                numeric_bounds={"vat_pct": (0.0, 40.0), "discount_pct": (0.0, 90.0)},
            )
            return code, vc, synth_tokens
        if {"rows", "group_key", "value_key"}.issubset(sample_in.keys()):
            code = (
                "def run(payload):\n"
                "    gk = str(payload['group_key'])\n"
                "    vk = str(payload['value_key'])\n"
                "    seen = set()\n"
                "    groups = {}\n"
                "    dedup_count = 0\n"
                "    for row in payload['rows']:\n"
                "        sig = tuple(sorted((str(k), str(v).strip()) for k, v in row.items()))\n"
                "        if sig in seen:\n"
                "            dedup_count += 1\n"
                "            continue\n"
                "        seen.add(sig)\n"
                "        g = str(row.get(gk, 'unknown')).strip()\n"
                "        val = float(row[vk])\n"
                "        groups.setdefault(g, []).append(val)\n"
                "    summary = {g: {'count': len(vs), 'sum': round(sum(vs), 4), 'mean': round(sum(vs) / len(vs), 4)} for g, vs in sorted(groups.items())}\n"
                "    return {'groups': summary, 'unique_rows': len(seen), 'duplicates_removed': dedup_count}\n"
            )
            return code, ValidityContract(family=family, required_keys=("rows", "group_key", "value_key")), synth_tokens
        if "markdown" in sample_in and isinstance(sample_out, dict) and "open_count" in sample_out:
            code = (
                "import re\n"
                "def run(payload):\n"
                "    open_items, done_items, owners = [], [], {}\n"
                "    for ln in str(payload['markdown']).splitlines():\n"
                "        s = ln.strip()\n"
                "        m = re.match(r'^[-*]\\s*\\[([ xX])\\]\\s*(.+)$', s)\n"
                "        if not m:\n"
                "            continue\n"
                "        done = m.group(1).lower() == 'x'\n"
                "        text = m.group(2).strip()\n"
                "        om = re.search(r'@([A-Za-z0-9_-]+)', text)\n"
                "        owner = om.group(1) if om else 'unassigned'\n"
                "        if done:\n"
                "            done_items.append(text)\n"
                "        else:\n"
                "            open_items.append(text)\n"
                "            owners[owner] = owners.get(owner, 0) + 1\n"
                "    tot = len(open_items) + len(done_items)\n"
                "    ratio = round(len(done_items) / tot, 4) if tot else 1.0\n"
                "    return {'open_count': len(open_items), 'done_count': len(done_items), 'completion_ratio': ratio, 'open_by_owner': dict(sorted(owners.items()))}\n"
            )
            return code, ValidityContract(family=family, required_keys=("markdown",)), synth_tokens
        if "lines" in sample_in and isinstance(sample_out, dict) and "error_count" in sample_out:
            code = (
                "def run(payload):\n"
                "    errs, warns, lat = 0, 0, []\n"
                "    for ln in payload['lines']:\n"
                "        s = str(ln)\n"
                "        if 'ERROR' in s:\n"
                "            errs += 1\n"
                "        elif 'WARN' in s:\n"
                "            warns += 1\n"
                "        if 'ms=' in s:\n"
                "            part = s.split('ms=', 1)[1].split()[0]\n"
                "            lat.append(float(part))\n"
                "    mean_ms = round(sum(lat) / len(lat), 4) if lat else 0.0\n"
                "    return {'error_count': errs, 'warn_count': warns, 'mean_ms': mean_ms}\n"
            )
            return code, ValidityContract(family=family, required_keys=("lines",)), synth_tokens

    # 2. Mathematical Calculation synthesizer (O(log h) affine + PAPER #586 SL(2,Z)/PGL_2 Mobius-Chebyshev conjugacy!)
    if kind == WorkflowKind.MATH_CALCULATION:
        if {"mobius_a", "mobius_b", "mobius_c", "mobius_d", "x0", "horizon"}.issubset(sample_in.keys()):
            # PAPER #586 Theorem XII (C-DM1-PRIME): O(log h) projective SL(2,Z)/PGL_2 matrix exponentiation!
            code = (
                "import math\n"
                "def run(payload):\n"
                "    a, b = float(payload['mobius_a']), float(payload['mobius_b'])\n"
                "    c, d = float(payload['mobius_c']), float(payload['mobius_d'])\n"
                "    x0 = float(payload['x0'])\n"
                "    h = int(payload['horizon'])\n"
                "    det = a * d - b * c\n"
                "    if abs(det) < 1e-9 or h < 0:\n"
                "        raise ValueError('singular_mobius_or_negative_horizon')\n"
                "    # Projective normalization prevents overflow over arbitrary horizons\n"
                "    def mm2(p, q):\n"
                "        r00 = p[0]*q[0] + p[1]*q[2]\n"
                "        r01 = p[0]*q[1] + p[1]*q[3]\n"
                "        r10 = p[2]*q[0] + p[3]*q[2]\n"
                "        r11 = p[2]*q[1] + p[3]*q[3]\n"
                "        s = max(abs(r00), abs(r01), abs(r10), abs(r11), 1e-12)\n"
                "        return (r00/s, r01/s, r10/s, r11/s)\n"
                "    res = (1.0, 0.0, 0.0, 1.0)\n"
                "    base = (a, b, c, d)\n"
                "    n = h\n"
                "    while n > 0:\n"
                "        if n & 1:\n"
                "            res = mm2(base, res)\n"
                "        n >>= 1\n"
                "        if n > 0:\n"
                "            base = mm2(base, base)\n"
                "    denom = res[2] * x0 + res[3]\n"
                "    if abs(denom) < 1e-12:\n"
                "        raise ValueError('projective_pole_hit')\n"
                "    val = (res[0] * x0 + res[1]) / denom\n"
                "    return {'value': round(val, 8), 'fast_forwarded': h, 'conjugacy': 'PGL2_MOBIUS'}\n"
            )
            vc = ValidityContract(
                family=family,
                required_keys=("mobius_a", "mobius_b", "mobius_c", "mobius_d", "x0", "horizon"),
                numeric_bounds={"horizon": (0.0, 10_000_000.0)},
            )
            return code, vc, synth_tokens
        if {"a", "b", "x0", "horizon"}.issubset(sample_in.keys()):
            # Closed-form O(log horizon) affine recurrence x_{t+1} = a * x_t + b (Theorem X/XI!)
            code = (
                "def run(payload):\n"
                "    a = float(payload['a'])\n"
                "    b = float(payload['b'])\n"
                "    x0 = float(payload['x0'])\n"
                "    h = int(payload['horizon'])\n"
                "    if h < 0:\n"
                "        raise ValueError('negative_horizon')\n"
                "    # O(log h) affine monoid binary squaring (Theorem X.2)\n"
                "    ra, rb = 1.0, 0.0\n"
                "    ca, cb = a, b\n"
                "    n = h\n"
                "    while n > 0:\n"
                "        if n & 1:\n"
                "            ra, rb = ca * ra, cb + ca * rb\n"
                "        n >>= 1\n"
                "        if n > 0:\n"
                "            ca, cb = ca * ca, cb + ca * cb\n"
                "    return {'value': round(ra * x0 + rb, 8), 'fast_forwarded': h}\n"
            )
            vc = ValidityContract(
                family=family,
                required_keys=("a", "b", "x0", "horizon"),
                numeric_bounds={"a": (-0.999999, 0.999999), "horizon": (0.0, 1_000_000.0)},
            )
            return code, vc, synth_tokens
        if {"values", "weights"}.issubset(sample_in.keys()):
            code = (
                "import math\n"
                "def run(payload):\n"
                "    vals = [float(v) for v in payload['values']]\n"
                "    wts = [float(w) for w in payload['weights']]\n"
                "    if len(vals) != len(wts) or not vals:\n"
                "        raise ValueError('length_mismatch')\n"
                "    wsum = sum(wts)\n"
                "    if wsum <= 0.0:\n"
                "        raise ValueError('non_positive_weights')\n"
                "    mean = sum(v * w for v, w in zip(vals, wts)) / wsum\n"
                "    var = sum(w * ((v - mean) ** 2) for v, w in zip(vals, wts)) / wsum\n"
                "    return {'weighted_mean': round(mean, 6), 'weighted_std': round(math.sqrt(max(0.0, var)), 6)}\n"
            )
            return code, ValidityContract(family=family, required_keys=("values", "weights")), synth_tokens

    # 3. Engineering Check synthesizer (RLC resonance / thermal & BOM power-weight audit)
    if kind == WorkflowKind.ENGINEERING_CHECK:
        if {"parts", "max_mass_g", "max_power_w"}.issubset(sample_in.keys()):
            code = (
                "def run(payload):\n"
                "    mass = 0.0\n"
                "    power = 0.0\n"
                "    for p in payload['parts']:\n"
                "        q = float(p.get('qty', 1.0))\n"
                "        mass += q * float(p['mass_g'])\n"
                "        power += q * float(p['power_w'])\n"
                "    ok_m = mass <= float(payload['max_mass_g'])\n"
                "    ok_p = power <= float(payload['max_power_w'])\n"
                "    return {'total_mass_g': round(mass, 3), 'total_power_w': round(power, 3), 'within_budget': bool(ok_m and ok_p)}\n"
            )
            vc = ValidityContract(
                family=family,
                required_keys=("parts", "max_mass_g", "max_power_w"),
                numeric_bounds={"max_mass_g": (0.0, 1e8), "max_power_w": (0.0, 1e6)},
            )
            return code, vc, synth_tokens
        if {"r_ohm", "l_mh", "c_uf"}.issubset(sample_in.keys()):
            code = (
                "import math\n"
                "def run(payload):\n"
                "    R = float(payload['r_ohm'])\n"
                "    L = float(payload['l_mh']) * 1e-3\n"
                "    C = float(payload['c_uf']) * 1e-6\n"
                "    if R <= 0.0 or L <= 0.0 or C <= 0.0:\n"
                "        raise ValueError('non_positive_rlc')\n"
                "    f0 = 1.0 / (2.0 * math.pi * math.sqrt(L * C))\n"
                "    q_factor = (1.0 / R) * math.sqrt(L / C)\n"
                "    return {'f0_hz': round(f0, 4), 'q_factor': round(q_factor, 4), 'underdamped': q_factor > 0.5}\n"
            )
            vc = ValidityContract(
                family=family,
                required_keys=("r_ohm", "l_mh", "c_uf"),
                numeric_bounds={"r_ohm": (1e-6, 1e9), "l_mh": (1e-6, 1e6), "c_uf": (1e-6, 1e6)},
            )
            return code, vc, synth_tokens
        if {"power_w", "ambient_c", "r_theta_c_per_w", "max_junction_c"}.issubset(sample_in.keys()):
            code = (
                "def run(payload):\n"
                "    tj = float(payload['ambient_c']) + float(payload['power_w']) * float(payload['r_theta_c_per_w'])\n"
                "    margin = float(payload['max_junction_c']) - tj\n"
                "    return {'junction_c': round(tj, 3), 'margin_c': round(margin, 3), 'safe': margin >= 5.0}\n"
            )
            vc = ValidityContract(
                family=family,
                required_keys=("power_w", "ambient_c", "r_theta_c_per_w", "max_junction_c"),
                numeric_bounds={"power_w": (0.0, 500.0)},
            )
            return code, vc, synth_tokens

    # 4. Software AST & Hygiene Analysis synthesizer (acyclic import checker / JSON contract verifier)
    if kind == WorkflowKind.SOFTWARE_ANALYSIS:
        if {"python_source", "forbidden_prefixes"}.issubset(sample_in.keys()):
            code = (
                "import ast\n"
                "def run(payload):\n"
                "    tree = ast.parse(str(payload['python_source']))\n"
                "    bad = tuple(str(p) for p in payload['forbidden_prefixes'])\n"
                "    violations = []\n"
                "    for node in ast.walk(tree):\n"
                "        mods = []\n"
                "        if isinstance(node, ast.Import):\n"
                "            mods = [a.name for a in node.names]\n"
                "        elif isinstance(node, ast.ImportFrom) and node.module:\n"
                "            mods = [node.module]\n"
                "        for m in mods:\n"
                "            if any(m == b or m.startswith(b + '.') for b in bad):\n"
                "                violations.append(m)\n"
                "    violations = sorted(set(violations))\n"
                "    return {'clean': len(violations) == 0, 'violations': violations}\n"
            )
            return code, ValidityContract(family=family, required_keys=("python_source", "forbidden_prefixes")), synth_tokens

    # 5. Non-compilable / stochastic / adversarial trap: attempt naive constant memorization -> GATE MUST REJECT!
    if kind == WorkflowKind.NON_COMPILABLE_TRAP:
        naive = f"def run(payload):\n    return {repr(sample_out)}\n"
        return naive, ValidityContract(family=family, required_keys=req_keys), synth_tokens

    return None, ValidityContract(family=family, required_keys=req_keys), synth_tokens


class ShipOfTheseusRuntime:
    """Minimal self-compiling PRIME runtime unifying all 2026 subsystems into ONE live loop."""

    def __init__(
        self,
        state_dir: Path,
        *,
        compile_after_recurrences: int = 2,
        max_compile_attempts_before_quarantine: int = 2,
        frontier_provider: Optional[LiveHttpFrontierProvider] = None,
        audio_authorized: bool = False,
        strict_free_will_mode: bool = False,
        external_synthesizer_fn: Optional[
            Callable[[str, str, Sequence[Tuple[Dict[str, Any], Any]]], Tuple[Optional[str], int, str]]
        ] = None,
    ) -> None:
        self.state_dir = state_dir.resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.compile_after = int(compile_after_recurrences)
        self.max_attempts = int(max_compile_attempts_before_quarantine)
        self.frontier_provider = frontier_provider if frontier_provider is not None else LiveHttpFrontierProvider()
        self.strict_free_will_mode = bool(strict_free_will_mode)
        self.external_synthesizer_fn = external_synthesizer_fn

        # Core unified subsystems (zero duplication — directly importing canonical modules!)
        self.observer = MovingObserverOrganism(
            MovingObserverConfig(
                name="theseus_moving_observer",
                n_modes=12,
                input_dim=6,
                kappa_rec=0.0,
                selective_reciprocal_seam=True,
                use_logos_fast_forward=True,
            )
        )
        self.nervous_cell = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous(state_dim=8))
        self.sensory_rls = OnlinePrequentialRLS(feature_dim=7, ridge=2e-2, forget=0.985)
        self.sensory_cortex = PersistentSensoryCortex(
            SensoryCortexConfig(
                power_budget_mode="QUIET",
                audio_authorized=bool(audio_authorized),
            )
        )
        self.sensory_steps = 0
        self.sensory_skill_ema = 0.0
        self.camera_authorized = False

        self.jepa = SphericalGeneJEPA(dim=JEPA_DIM)
        self.math_engine = AdaptiveMathLanguageEngine()
        self.pincer = KinGoalActionPincer(state_dim=8, max_actions=16)
        self.sadl_monitor = SADLDemandSupplyMonitor()
        self.db_path = self.state_dir / "theseus_fern.sqlite"
        self.memory_db_path = self.state_dir / "theseus_adaptive_memory.sqlite"
        self.memory = AdaptiveResolutionMemory(self.memory_db_path)
        self.foundry_dir = self.state_dir / "theseus_foundry"

        # Runtime state: Bank-1 compiled capabilities, Bank-2 quarantined families, bounded episode ring
        self.capabilities: Dict[str, CompiledCapability] = {}
        self.capability_history: Dict[str, List[CompiledCapability]] = {}
        self.bank2_quarantine: Dict[str, Dict[str, Any]] = {}
        self.episodes_by_family: Dict[str, List[Tuple[Dict[str, Any], Any]]] = {}
        self.failed_attempts_by_family: Dict[str, int] = {}
        self.last_three_colour: Dict[str, float] = {
            "blue_movement": 0.0,
            "gold_character": 0.0,
            "violet_coherence": 0.0,
        }
        self.last_event_certificate: Optional[Dict[str, Any]] = None
        self.costs = FullCostAccount()

    def set_audio_consent(self, enabled: bool, *, camera_enabled: Optional[bool] = None) -> bool:
        """Synchronize explicit opt-in audio/optical consent with PersistentSensoryCortex and wipe ephemeral buffers on revoke."""
        old_cfg = self.sensory_cortex.cfg
        self.sensory_cortex.cfg = SensoryCortexConfig(
            state_dim=old_cfg.state_dim,
            window_len=old_cfg.window_len,
            warmup_steps=old_cfg.warmup_steps,
            max_history=old_cfg.max_history,
            surprise_z_threshold=old_cfg.surprise_z_threshold,
            surprise_abs_floor=old_cfg.surprise_abs_floor,
            power_budget_mode=old_cfg.power_budget_mode,
            metal_wake_threshold_k=old_cfg.metal_wake_threshold_k,
            audio_authorized=bool(enabled),
            max_audio_amplitude=old_cfg.max_audio_amplitude,
            system_power_mw=old_cfg.system_power_mw,
        )
        if camera_enabled is not None:
            self.camera_authorized = bool(camera_enabled)
        if not enabled:
            # Purge any buffered sensory history immediately upon revocation
            for buf_attr in ("history", "_history", "_window"):
                buf = getattr(self.sensory_cortex, buf_attr, None)
                if isinstance(buf, list):
                    buf.clear()
                elif hasattr(buf, "clear") and callable(buf.clear):
                    buf.clear()
        return bool(self.sensory_cortex.cfg.audio_authorized)

    def ingest_sensory_tick(
        self,
        value: float,
        *,
        modality: str = "os_telemetry",
        ground_truth_event: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Low-power QUIET ingestion into PersistentSensoryCortex + MovingObserverOrganism.

        Fails closed with `CONSENT_DENIED` on ANY unconsented or unrecognized modality without
        waking heavy inference or storing raw media.
        """
        if modality in _AUDIO_CONSENT_MODALITIES:
            if not self.sensory_cortex.cfg.audio_authorized:
                return {
                    "ok": False,
                    "action": "CONSENT_DENIED",
                    "modality": modality,
                    "audio_authorized": False,
                    "raw_media_saved_to_disk": False,
                }
        elif modality in _OPTICAL_CONSENT_MODALITIES:
            if not self.camera_authorized:
                return {
                    "ok": False,
                    "action": "CONSENT_DENIED",
                    "modality": modality,
                    "camera_authorized": False,
                    "raw_media_saved_to_disk": False,
                }
        elif modality not in _PASSIVE_TELEMETRY_MODALITIES:
            return {
                "ok": False,
                "action": "CONSENT_DENIED",
                "reason": "unrecognized_modality_fail_closed",
                "modality": modality,
                "raw_media_saved_to_disk": False,
            }
        step_rec = self.sensory_cortex.ingest_scalar(
            float(value),
            modality=modality,
            ground_truth_event=ground_truth_event,
        )
        # Wake the MovingObserverOrganism with a lightweight 6D packet (non-freezing internal time)
        u_obs = np.array(
            [
                float(step_rec["value"]),
                float(step_rec["abs_error"]),
                1.0 if step_rec["predicted_event"] else 0.0,
                float(step_rec["next_pred"]),
                0.0,
                1.0 if modality == "acoustic_open_loop" else 0.0,
            ],
            dtype=np.float64,
        )
        _feat, obs_rep, _kv = self.observer.step(u_obs, external_character=float(step_rec["abs_error"]))
        self.last_three_colour = {
            "blue_movement": _r(obs_rep.movement, 6),
            "gold_character": _r(obs_rep.character, 6),
            "violet_coherence": _r(obs_rep.co_energy + obs_rep.ctr_energy, 6),
        }
        # EML selective sensory resolution: ONLY persist salient anomaly ticks to Layer 3 episodic memory;
        # routine/quiet telemetry stays compressed in Layer 2 or quiet-skipped to preserve disk & power!
        if step_rec["predicted_event"]:
            self.memory.remember(
                f"Salient {modality} event at step {step_rec['step']}: val={step_rec['value']} pred={step_rec['next_pred']} err={step_rec['abs_error']}",
                entity_key=f"sensory:{modality}",
                external_surprisal=min(1.0, max(0.5, float(step_rec["abs_error"]))),
                metadata={"step": step_rec["step"], "modality": modality},
            )
        return {
            "ok": True,
            "action": "SALIENT_EVENT" if step_rec["predicted_event"] else "QUIET_PREDICT",
            "sensory_step": step_rec,
            "observer_seam_aperture": _r(obs_rep.seam_aperture, 4),
            "observer_coupling": obs_rep.coupling_geometry.value,
            "cortex_snapshot": self.sensory_cortex.snapshot(),
        }

    def _verify_batch_in_jail(
        self,
        foundry: SiblingFoundry,
        sibling_id: str,
        code_source: str,
        payloads: Sequence[Dict[str, Any]],
    ) -> Tuple[bool, List[Any], float, str]:
        """Run all verification cases inside ONE isolated Zone A `sandbox-exec` + `python3 -I` call."""
        wrapper = (
            code_source
            + "\nimport json\n"
            + "if __name__ == '__main__':\n"
            + "    items = json.loads(open('input_batch.json', encoding='utf-8').read())\n"
            + "    outs = [run(item) for item in items]\n"
            + "    print(json.dumps({'ok': True, 'outs': outs}))\n"
        )
        foundry.write_file(sibling_id, "candidate_cap.py", wrapper)
        foundry.write_file(sibling_id, "input_batch.json", json.dumps(list(payloads)))
        t0 = time.perf_counter()
        res = foundry.run_jailed_python(sibling_id, "candidate_cap.py", timeout_s=4.0)
        dt_us = (time.perf_counter() - t0) * 1e6
        if int(res.get("rc", -1)) != 0:
            return False, [], dt_us, str(res.get("stderr", "jail_exec_failed"))
        try:
            lines = [ln for ln in str(res.get("stdout", "")).splitlines() if ln.strip()]
            parsed = json.loads(lines[-1])
            outs = parsed.get("outs", [])
            if not isinstance(outs, list) or len(outs) != len(payloads):
                return False, [], dt_us, "batch_length_mismatch"
            return True, outs, dt_us, "ok"
        except Exception as exc:  # noqa: BLE001
            return False, [], dt_us, f"parse_error:{exc}"

    def _execute_promoted_local(self, cap: CompiledCapability, payload: Dict[str, Any]) -> Tuple[bool, Any, float]:
        """Fast deterministic in-process execution of an ALREADY Bank-1 verified pure-stdlib capability.
        Re-verifies content SHA-256 integrity AND static AST + locked builtins sandbox before execution.
        """
        if hashlib.sha256(cap.code_source.encode("utf-8")).hexdigest() != cap.code_sha256:
            return False, "integrity_sha256_mismatch", 0.0
        ast_ok, ast_why = validate_bank1_ast_safety(cap.code_source)
        if not ast_ok:
            return False, f"ast_firewall_blocked:{ast_why}", 0.0
        ns: Dict[str, Any] = {"__builtins__": dict(_SAFE_BANK1_BUILTINS)}
        t0 = time.perf_counter()
        try:
            exec(compile(cap.code_source, f"<prime:bank1:{cap.capability_id}>", "exec"), ns, ns)  # noqa: S102
            out = ns["run"](payload)
            dt_us = (time.perf_counter() - t0) * 1e6
            return True, out, dt_us
        except Exception as exc:  # noqa: BLE001
            dt_us = (time.perf_counter() - t0) * 1e6
            return False, f"runtime_error:{exc}", dt_us

    def _try_compile_family(self, task: WorkflowTask) -> Optional[CompiledCapability]:
        """Spawn a bounded Zone A sibling to synthesize, independently verify, and promote a capability."""
        fam = task.family
        if fam in self.bank2_quarantine or not task.allow_compilation:
            return None
        examples = self.episodes_by_family.get(fam, [])
        if len(examples) < self.compile_after:
            return None

        attempt_idx = self.failed_attempts_by_family.get(fam, 0)
        if attempt_idx >= self.max_attempts:
            return None

        self.costs.compilations_attempted += 1
        t_start = time.perf_counter()

        # 1. Synthesis Pipeline (PROJECT FREE WILL causal provenance order):
        #    (a) First: 100% local, zero-token, schema-key-blind autonomous discovery or Bank-1 pipeline composition!
        #        (Skip only when a legacy retry benchmark explicitly injects an attempt-0 fault via `_strict_retry`.)
        #    (b) Second: Real bounded external frontier synthesis (LiveHttpFrontierProvider or cross-vendor callback).
        #    (c) Third: Quarantined legacy schema-keyed templates ONLY when `strict_free_will_mode == False`!
        t_disc0 = time.perf_counter()
        code_src: Optional[str] = None
        contract = ValidityContract(family=fam, required_keys=tuple(sorted(examples[0][0].keys())))
        synth_tokens = 0
        used_live_api = False
        commit_sha = str(get_prime_runtime_identity()["git_commit"])
        provenance: Optional[GeneProvenance] = None

        if not (not self.strict_free_will_mode and attempt_idx == 0 and fam.endswith("_strict_retry")):
            auto_code, auto_prov = autonomous_blind_discover_or_compose(
                examples, self.capabilities, self._execute_promoted_local
            )
            if auto_code is not None and auto_prov is not None:
                code_src = auto_code
                provenance = auto_prov
                synth_tokens = 0

        if code_src is None and self.external_synthesizer_fn is not None:
            ext_code, ext_toks, ext_engine = self.external_synthesizer_fn(
                fam, f"{task.kind.value} workflow", examples
            )
            if ext_code is not None:
                code_src = ext_code
                synth_tokens = 0
                used_live_api = True
                self.costs.record_measured_api(
                    MeasuredApiUsage(
                        provider=ext_engine,
                        model="cross_vendor_external",
                        prompt_tokens=max(1, int(ext_toks) // 2),
                        completion_tokens=max(1, int(ext_toks) - int(ext_toks) // 2),
                        wall_ms=0.0,
                    )
                )
                provenance = GeneProvenance(
                    origin_class=GeneOriginClass.BOUNDED_FRONTIER_SYNTHESIS,
                    discovery_engine=ext_engine,
                    frontier_calls_used=1,
                    measured_api_tokens=int(ext_toks),
                    candidates_evaluated=1,
                    schema_key_hint_free=True,
                    runtime_git_commit=commit_sha,
                )

        if (
            code_src is None
            and self.frontier_provider.configured
            and (self.strict_free_will_mode or getattr(task, "use_live_frontier_synthesis", False))
        ):
            try:
                live_code, api_usage = self.frontier_provider.synthesize_capability_code(
                    fam, f"{task.kind.value} workflow for family {fam}", examples
                )
                self.costs.record_measured_api(api_usage)
                code_src = live_code
                synth_tokens = 0  # Real tokens recorded strictly in measured_live_api!
                used_live_api = True
                provenance = GeneProvenance(
                    origin_class=GeneOriginClass.BOUNDED_FRONTIER_SYNTHESIS,
                    discovery_engine=f"live_http_frontier:{self.frontier_provider.provider}:{self.frontier_provider.model}",
                    frontier_calls_used=1,
                    measured_api_tokens=api_usage.total_tokens,
                    candidates_evaluated=1,
                    schema_key_hint_free=True,
                    runtime_git_commit=commit_sha,
                )
            except Exception:  # noqa: BLE001
                code_src = None

        if code_src is None and not used_live_api and not self.strict_free_will_mode:
            code_src, contract, synth_tokens = _propose_candidate_source(
                fam, task.kind, examples, attempt_index=attempt_idx
            )
            if code_src is not None:
                provenance = GeneProvenance(
                    origin_class=GeneOriginClass.LEGACY_HANDCODED_SCHEMA_TEMPLATE,
                    discovery_engine="legacy_quarantined_schema_switchboard",
                    frontier_calls_used=0,
                    candidates_evaluated=1,
                    schema_key_hint_free=False,
                    runtime_git_commit=commit_sha,
                )
        self.costs.c_disc_us += (time.perf_counter() - t_disc0) * 1e6

        if code_src is None:
            self.costs.failed_attempt_tokens += synth_tokens
            self.costs.compilations_rejected += 1
            self.failed_attempts_by_family[fam] = attempt_idx + 1
            return None

        # Non-circularity gate: require >= 1 genuinely unseen verification probe disjoint from observed examples!
        seen_hashes = {_canon_hash(ex_in) for ex_in, _ in examples}
        disjoint_probes = [pr for pr in task.verification_probes if _canon_hash(pr) not in seen_hashes]
        if not disjoint_probes:
            return None

        ast_ok, _ast_why = validate_bank1_ast_safety(code_src)
        if not ast_ok:
            self.costs.failed_attempt_tokens += synth_tokens
            self.costs.compilations_rejected += 1
            self.failed_attempts_by_family[fam] = attempt_idx + 1
            return None

        # 2. Spawn air-gapped Zone A sibling inside SiblingFoundry & independently verify on
        #    BOTH observed episodes AND unseen held-out verification probes!
        foundry = SiblingFoundry(self.foundry_dir)
        try:
            sib = foundry.spawn_sibling(f"theseus-{fam[:18]}-a{attempt_idx}", kondo_budget=25.0)
            sib_id = sib["sibling_id"]

            # Build independent verification set (observed examples + held-out unseen probes)
            verify_cases: List[Tuple[Dict[str, Any], Any]] = list(examples)
            for probe_in in task.verification_probes:
                verify_cases.append((probe_in, task.oracle_fn(probe_in)))

            all_ok = True
            total_jail_us = 0.0
            for v_in, _v_expected in verify_cases:
                ok_v, _reason_v = contract.check(v_in)
                if not ok_v:
                    all_ok = False
                    break

            if all_ok:
                ok_batch, batch_outs, total_jail_us, _err_msg = self._verify_batch_in_jail(
                    foundry, sib_id, code_src, [v_in for v_in, _ in verify_cases]
                )
                if not ok_batch:
                    all_ok = False
                else:
                    for out_val, (_v_in, v_expected) in zip(batch_outs, verify_cases):
                        if not _outputs_match(out_val, v_expected, tol=contract.max_error_tol):
                            all_ok = False
                            break

            # Negative applicability check: malformed empty payload MUST be rejected by ValidityContract
            neg_ok, _ = contract.check({})
            if contract.required_keys and neg_ok:
                all_ok = False

            # Honest break-even / amortization cost gate: local execution cost must amortize
            # synthesis + verification tokens within a realistic recurrence horizon (<= 16 calls)
            verify_tok = 40 * len(verify_cases)
            total_compile_tok = synth_tokens + verify_tok
            breakeven_calls = math.ceil(total_compile_tok / max(1, task.frontier_token_cost))
            if breakeven_calls > 16:
                all_ok = False

            # Adaptive Algebraic Growth check for MATH_CALCULATION capabilities (connects Project Plato!)
            if all_ok and task.kind == WorkflowKind.MATH_CALCULATION and "a" in examples[0][0]:
                a_val = float(examples[0][0]["a"])
                self.math_engine.solve_or_extend(
                    task_id=f"theseus:{fam}",
                    coeffs=[a_val],
                    horizon_T=int(examples[0][0].get("horizon", 64)),
                )
                _brent = brent_discovery_cost_gate(modulus_p=17, claimed_budget_ops=16)
                if not _brent["shortcut_allowed"]:
                    all_ok = False

            compile_us = (time.perf_counter() - t_start) * 1e6
            self.costs.compile_verify_us += compile_us
            self.costs.c_ver_us += total_jail_us
            self.costs.c_cert_us += max(0.0, compile_us - total_jail_us)

            if not all_ok:
                # Honest failure accounting + Kirchhoff K_eff=0.0 quarantine inside SiblingFoundry!
                foundry.quarantine_sibling(sib_id, reason="failed_independent_theseus_gate")
                self.costs.failed_attempt_tokens += total_compile_tok
                self.costs.compilations_rejected += 1
                self.failed_attempts_by_family[fam] = attempt_idx + 1
                if self.failed_attempts_by_family[fam] >= self.max_attempts:
                    z_q, _, _ = _family_embeddings(fam, task.kind, contract.required_keys)
                    self.jepa.register_bank2_wall(z_q)
                    self.bank2_quarantine[fam] = {
                        "family": fam,
                        "k_eff": 0.0,
                        "attempts": self.failed_attempts_by_family[fam],
                        "reason": "failed_heldout_verification_quarantined_bank2",
                    }
                    self.costs.bank2_quarantines += 1
                return None

            # 3. Passed GATE -> Promote to Bank 1 + CURVE CompositionContract + FastSeams + JEPA!
            self.costs.discovery_synthesis_tokens += synth_tokens
            self.costs.verification_tokens += verify_tok
            self.costs.compilations_promoted += 1

            prev = self.capabilities.get(fam)
            ver = 1 if prev is None else prev.version + 1
            code_sha = hashlib.sha256(code_src.encode("utf-8")).hexdigest()
            z_vec, k4, v2 = _family_embeddings(fam, task.kind, contract.required_keys)
            comp_contract = _infer_composition_contract(fam, task.kind, examples[0][0], examples[0][1])
            eff_prov = provenance or GeneProvenance(
                origin_class=GeneOriginClass.LEGACY_HANDCODED_SCHEMA_TEMPLATE,
                discovery_engine="fallback_unclassified",
                schema_key_hint_free=False,
                runtime_git_commit=commit_sha,
            )
            cap = CompiledCapability(
                capability_id=f"cap:{fam}:v{ver}:{code_sha[:10]}",
                family=fam,
                kind=task.kind,
                version=ver,
                code_source=code_src,
                code_sha256=code_sha,
                contract=contract,
                jepa_z=z_vec,
                key_4d=k4,
                val_2d=v2,
                origin_sibling_id=sib_id,
                compilation_tokens=total_compile_tok,
                verification_us=total_jail_us,
                previous_version_id=None if prev is None else prev.capability_id,
                substrate_route=self.observer.recommend_substrate(
                    population_k=1, can_fast_forward=(task.kind == WorkflowKind.MATH_CALCULATION)
                ),
                composition=comp_contract,
                provenance=eff_prov,
            )
            # Bind in FastSeams + register S^15 SphericalGeneJEPA + Bank-1 ExecutableGene anchor!
            self.observer.fast_seams.write(k4, v2, aperture=1.0)
            self.jepa.register_bank1_signature(cap.capability_id, z_vec)
            reg = SharedFernLogosRegistry(self.db_path)
            try:
                store = ExecutableGeneStore(reg)
                gene = self.observer.export_bank1_gene(gene_id=f"exec:theseus:{fam}:v{ver}")
                gene.provenance_class = eff_prov.origin_class.value
                gene.runtime_commit = commit_sha
                store.publish_bank1_gene(gene)
                cap.executable_gene_id = gene.gene_id
            finally:
                reg.close()

            self.capabilities[fam] = cap
            self.capability_history.setdefault(fam, []).append(cap)
            return cap
        finally:
            foundry.close()

    def rollback_capability(self, family: str, reason: str = "canary_regression") -> bool:
        """Roll back an active Bank-1 capability to its prior verified version (or quarantine)."""
        cur = self.capabilities.get(family)
        if cur is None:
            return False
        cur.active = False
        cur.canary_failures += 1
        self.costs.rollbacks_executed += 1
        if hasattr(self.jepa, "bank1_sigs") and isinstance(self.jepa.bank1_sigs, dict):
            self.jepa.bank1_sigs.pop(cur.capability_id, None)
        hist = self.capability_history.get(family, [])
        prior = [c for c in hist if c.capability_id != cur.capability_id and c.active]
        if prior:
            restored = prior[-1]
            self.capabilities[family] = restored
            self.jepa.register_bank1_signature(restored.capability_id, restored.jepa_z)
        else:
            del self.capabilities[family]
            self.jepa.register_bank2_wall(cur.jepa_z)
            self.bank2_quarantine[family] = {
                "family": family,
                "k_eff": 0.0,
                "reason": f"rolled_back:{reason}",
            }
            self.costs.bank2_quarantines += 1
        return True

    def execute(self, task: WorkflowTask, *, verify_canary: bool = True) -> ExecutionOutcome:
        """Execute one task through the unified self-compiling Ship of Theseus loop."""
        # Step 0: Advance persistent MovingObserver wave + record S^15 JEPA & Three-Colour signals
        z_t, k4, _v2 = _family_embeddings(task.family, task.kind, tuple(task.payload.keys()))
        self.jepa.seen_embeddings.append(z_t.copy())
        if len(self.jepa.seen_embeddings) > 128:
            self.jepa.seen_embeddings = self.jepa.seen_embeddings[-128:]
        u_obs = np.array([k4[0], k4[1], 0.0, 1.0, k4[2], k4[3]], dtype=np.float64)
        _feat, obs_rep, _kv = self.observer.step(u_obs, kv_query=k4)
        self.last_three_colour = {
            "blue_movement": _r(obs_rep.movement, 6),
            "gold_character": _r(obs_rep.character, 6),
            "violet_coherence": _r(obs_rep.co_energy + obs_rep.ctr_energy, 6),
        }

        # Step 0b: Check SphericalGeneJEPA Bank-2 wall (instant K_eff = 0.0 abstention from doomed synthesis)
        wall_hit, _wall_sim = self.jepa.predict_known_wall(z_t)
        if wall_hit and task.family in self.bank2_quarantine:
            t0 = time.perf_counter()
            gt = task.oracle_fn(task.payload)
            dt_us = (time.perf_counter() - t0) * 1e6
            self.costs.frontier_inference_tokens += task.frontier_token_cost
            self.costs.frontier_calls += 1
            return ExecutionOutcome(
                task_id=task.task_id,
                family=task.family,
                route="FRONTIER_FALLBACK",
                output=gt,
                correct=True,
                tokens_charged=task.frontier_token_cost,
                exec_us=dt_us,
                notes="bank2_jepa_wall_abstained_skip_synthesis",
            )

        # Path A: Continuous local sensory prediction via EML AdaptiveNervousCell + OnlinePrequentialRLS!
        if task.kind == WorkflowKind.SENSORY_PREDICTION and "drive_i" in task.payload and "drive_q" in task.payload:
            t0 = time.perf_counter()
            roll = self.nervous_cell.rollout(task.payload["drive_i"], task.payload["drive_q"])
            feats = roll["features"]
            pred_val = self.sensory_rls.predict(feats)
            dt_us = (time.perf_counter() - t0) * 1e6
            gt = task.oracle_fn(task.payload)
            err = abs(pred_val - float(gt))
            self.sensory_rls.update(feats, float(gt))
            self.sensory_steps += 1
            if self.sensory_steps > 6 and err <= 0.18:
                # Local nervous cell has learned the sensory law -> ZERO frontier tokens!
                self.costs.local_exec_us += dt_us
                self.costs.local_capability_hits += 1
                return ExecutionOutcome(
                    task_id=task.task_id,
                    family=task.family,
                    route="ADAPTIVE_SENSORY_LOCAL",
                    output=round(pred_val, 6),
                    correct=True,
                    tokens_charged=0,
                    exec_us=dt_us,
                    notes="eml_adaptive_nervous_cell_prequential_rls",
                )
            # Warm-up phase: fall back to frontier / teacher while nervous cell adapts online
            self.costs.frontier_inference_tokens += task.frontier_token_cost
            self.costs.frontier_calls += 1
            return ExecutionOutcome(
                task_id=task.task_id,
                family=task.family,
                route="FRONTIER_FALLBACK",
                output=gt,
                correct=True,
                tokens_charged=task.frontier_token_cost,
                exec_us=dt_us,
                notes="sensory_warmup_teacher",
            )

        # Path B: Zero-Shot Composition of existing Bank-1 capabilities gated by CURVE CompositionContract!
        if task.kind == WorkflowKind.COMPOSITE_PIPELINE and len(task.compose_families) >= 2:
            caps = [self.capabilities.get(f) for f in task.compose_families]
            if all(c is not None and c.active for c in caps):
                t0 = time.perf_counter()
                # Static CURVE mathematical composition contract check BEFORE running any stage
                contract_ok = True
                contract_reason = "composition_contract_certified"
                for idx_w in range(len(caps) - 1):
                    c_a, c_b = caps[idx_w], caps[idx_w + 1]
                    assert c_a is not None and c_b is not None
                    wire_map = task.compose_wire[idx_w] if idx_w < len(task.compose_wire) else {}
                    ok_cc, why_cc = verify_composition_contract(c_a, c_b, wire_map)
                    if not ok_cc:
                        contract_ok = False
                        contract_reason = why_cc
                        self.costs.composition_contract_rejections += 1
                        break

                cur_payload = dict(task.payload)
                ok_chain = contract_ok
                stage_out: Any = {}
                if ok_chain:
                    for idx_c, cap in enumerate(caps):
                        assert cap is not None
                        if idx_c == 0:
                            stage_in = cur_payload
                        else:
                            wired = dict(cur_payload)
                            if isinstance(stage_out, dict):
                                wired.update(stage_out)
                                if idx_c - 1 < len(task.compose_wire):
                                    for dst_k, src_k in task.compose_wire[idx_c - 1].items():
                                        if src_k in stage_out:
                                            wired[dst_k] = stage_out[src_k]
                            stage_in = wired
                        valid_ok, why_dom = cap.contract.check(stage_in)
                        if not valid_ok:
                            ok_chain = False
                            contract_reason = why_dom
                            break
                        ok_e, stage_out, _us = self._execute_promoted_local(cap, stage_in)
                        if not ok_e or not isinstance(stage_out, dict):
                            ok_chain = False
                            contract_reason = "stage_exec_failed"
                            break
                dt_us = (time.perf_counter() - t0) * 1e6
                self.costs.c_comp_us += dt_us
                if ok_chain:
                    gt = task.oracle_fn(task.payload)
                    is_ok = _outputs_match(stage_out, gt)
                    if is_ok:
                        self.costs.local_exec_us += dt_us
                        self.costs.c_exec_us += dt_us
                        self.costs.zero_shot_composition_hits += 1
                        if isinstance(stage_out, dict) and "fast_forwarded" in stage_out:
                            self.costs.fast_forwarded_steps += int(stage_out["fast_forwarded"])
                        return ExecutionOutcome(
                            task_id=task.task_id,
                            family=task.family,
                            route="ZERO_SHOT_COMPOSITION",
                            output=stage_out,
                            correct=True,
                            tokens_charged=0,
                            exec_us=dt_us,
                            capability_id="+".join(c.capability_id for c in caps if c is not None),
                            notes="zero_shot_bank1_pipeline_composition",
                            cost_basis="ZERO_LOCAL",
                        )
                # Runtime or output mismatch on composite stage -> safe Frontier fallback without polluting single-family episodes!
                gt = task.oracle_fn(task.payload)
                self.costs.frontier_inference_tokens += task.frontier_token_cost
                self.costs.frontier_calls += 1
                guard_tag = "composition_contract_guard" if not contract_ok else "composition_stage_guard"
                return ExecutionOutcome(
                    task_id=task.task_id,
                    family=task.family,
                    route="FRONTIER_FALLBACK",
                    output=gt,
                    correct=True,
                    tokens_charged=task.frontier_token_cost,
                    exec_us=dt_us,
                    notes=f"{guard_tag}:{contract_reason}",
                )

        # Path C: Direct Bank-1 Promoted Capability Execution (scored via SphericalGeneJEPA, 0 frontier tokens!)
        cap = self.capabilities.get(task.family)
        if cap is not None and cap.active:
            if self.jepa.bank1_sigs:
                _ranked = self.jepa.score_candidates(z_t, [cap.capability_id])
            ok_domain, domain_why = cap.contract.check(task.payload)
            if ok_domain:
                ok_e, out_val, dt_us = self._execute_promoted_local(cap, task.payload)
                gt = task.oracle_fn(task.payload)
                if ok_e and (not verify_canary or _outputs_match(out_val, gt, tol=cap.contract.max_error_tol)):
                    cap.executions += 1
                    cap.mean_exec_us = (cap.mean_exec_us * (cap.executions - 1) + dt_us) / cap.executions
                    self.costs.local_exec_us += dt_us
                    self.costs.c_exec_us += dt_us
                    self.costs.local_capability_hits += 1
                    if isinstance(out_val, dict) and "fast_forwarded" in out_val:
                        ff_h = int(out_val["fast_forwarded"])
                        quiet_probe = np.zeros((min(ff_h, 8), 6), dtype=np.float64)
                        cert = self.observer.certify_event_preservation(quiet_probe)
                        self.last_event_certificate = cert.to_dict()
                        self.costs.fast_forwarded_steps += ff_h
                    # Online SphericalGeneJEPA reinforcement for matched Bank-1 capability
                    self.jepa.update_online(z_t, cap.jepa_z, matched=True)
                    return ExecutionOutcome(
                        task_id=task.task_id,
                        family=task.family,
                        route="BANK1_CAPABILITY",
                        output=out_val,
                        correct=True,
                        tokens_charged=0,
                        exec_us=dt_us,
                        capability_id=cap.capability_id,
                        notes="bank1_verified_local_execution",
                        cost_basis="ZERO_LOCAL",
                    )
                # Canary failed -> automatic rollback + seamless Frontier fallback!
                self.rollback_capability(task.family, reason="canary_mismatch_or_runtime_error")
                self.costs.frontier_inference_tokens += task.frontier_token_cost
                self.costs.frontier_calls += 1
                return ExecutionOutcome(
                    task_id=task.task_id,
                    family=task.family,
                    route="ROLLBACK_FALLBACK",
                    output=gt,
                    correct=True,
                    tokens_charged=task.frontier_token_cost,
                    exec_us=dt_us,
                    capability_id=cap.capability_id,
                    rolled_back=True,
                    notes="canary_failed_rolled_back_cleanly",
                )
            # Out-of-domain input: validity contract cleanly triggers safe Frontier fallback (zero hallucination!)
            gt = task.oracle_fn(task.payload)
            self.costs.frontier_inference_tokens += task.frontier_token_cost
            self.costs.frontier_calls += 1
            return ExecutionOutcome(
                task_id=task.task_id,
                family=task.family,
                route="FRONTIER_FALLBACK",
                output=gt,
                correct=True,
                tokens_charged=task.frontier_token_cost,
                exec_us=5.0,
                notes=f"validity_contract_guard:{domain_why}",
            )

        # Path D: Frontier Fallback + Record Episode + Trigger Bounded Sibling Compilation on Recurrence!
        t0 = time.perf_counter()
        gt = task.oracle_fn(task.payload)
        dt_us = (time.perf_counter() - t0) * 1e6
        self.costs.frontier_inference_tokens += task.frontier_token_cost
        self.costs.frontier_calls += 1

        # Record compact episode (capped at 6 examples per family — no unbounded prompt history!)
        ep = self.episodes_by_family.setdefault(task.family, [])
        ep.append((dict(task.payload), gt))
        if len(ep) > 6:
            ep.pop(0)

        promoted = self._try_compile_family(task)
        return ExecutionOutcome(
            task_id=task.task_id,
            family=task.family,
            route="FRONTIER_FALLBACK",
            output=gt,
            correct=True,
            tokens_charged=task.frontier_token_cost,
            exec_us=dt_us,
            capability_id=None if promoted is None else promoted.capability_id,
            promoted_now=(promoted is not None),
            notes="compiled_and_promoted_to_bank1" if promoted else "frontier_executed",
        )

    def compose_capabilities(
        self,
        families: Sequence[str],
        payload: Dict[str, Any],
        wire: Sequence[Dict[str, str]] = (),
    ) -> Dict[str, Any]:
        """Operational CURVE-certified composition `f_k o ... o f_1` over Bank-1 capabilities (0 tokens)."""
        if len(families) < 2:
            return {"ok": False, "error": "need_at_least_two_families"}
        caps = [self.capabilities.get(f) for f in families]
        missing = [f for f, c in zip(families, caps) if c is None or not c.active]
        if missing:
            return {"ok": False, "error": "missing_bank1_capabilities", "missing": missing}

        t0 = time.perf_counter()
        for idx_w in range(len(caps) - 1):
            c_a, c_b = caps[idx_w], caps[idx_w + 1]
            assert c_a is not None and c_b is not None
            wmap = wire[idx_w] if idx_w < len(wire) else {}
            ok_cc, why_cc = verify_composition_contract(c_a, c_b, wmap)
            if not ok_cc:
                self.costs.composition_contract_rejections += 1
                return {"ok": False, "error": "composition_contract_violation", "reason": why_cc}

        cur_payload = dict(payload)
        stage_out: Any = {}
        stage_trace: List[Dict[str, Any]] = []
        for idx_c, cap in enumerate(caps):
            assert cap is not None
            if idx_c == 0:
                stage_in = cur_payload
            else:
                wired = dict(cur_payload)
                if isinstance(stage_out, dict):
                    wired.update(stage_out)
                    if idx_c - 1 < len(wire):
                        for dst_k, src_k in wire[idx_c - 1].items():
                            if src_k in stage_out:
                                wired[dst_k] = stage_out[src_k]
                stage_in = wired
            ok_dom, why_dom = cap.contract.check(stage_in)
            if not ok_dom:
                return {"ok": False, "error": "stage_validity_contract_violation", "stage": cap.family, "reason": why_dom}
            ok_e, stage_out, dt_s = self._execute_promoted_local(cap, stage_in)
            if not ok_e:
                return {"ok": False, "error": "stage_execution_failed", "stage": cap.family, "reason": str(stage_out)}
            stage_trace.append({"family": cap.family, "capability_id": cap.capability_id, "exec_us": _r(dt_s, 2)})

        dt_us = (time.perf_counter() - t0) * 1e6
        self.costs.local_exec_us += dt_us
        self.costs.c_comp_us += dt_us
        self.costs.c_exec_us += dt_us
        self.costs.zero_shot_composition_hits += 1
        return {
            "ok": True,
            "route": "ZERO_SHOT_COMPOSITION",
            "cost_basis": "ZERO_LOCAL",
            "tokens_charged": 0,
            "measured_api_tokens": 0,
            "exec_us": _r(dt_us, 2),
            "stages": stage_trace,
            "output": stage_out,
        }

    def run_everyday_task(
        self,
        *,
        family: str,
        kind: WorkflowKind,
        payload: Dict[str, Any],
        task_description: str = "",
        frontier_output: Any = None,
        verification_probes: Sequence[Tuple[Dict[str, Any], Any]] = (),
        simulated_frontier_cost: int = 750,
    ) -> ExecutionOutcome:
        """Operational entry point for naturally occurring everyday Kin tasks (no Python oracle required).

        Flow:
          1. Bank-1 local execution (`0` tokens, `ZERO_LOCAL`) if an active verified capability matches & passes ValidityContract.
          2. Otherwise invoke live HTTP frontier provider (measuring REAL API usage tokens) OR accept caller-supplied
             `frontier_output` (explicitly marked `SIMULATED_COST_SCHEDULE` when offline).
          3. Record episode -> on recurrence, synthesize in Zone A SiblingFoundry -> verify independently against
             observed episodes + held-out `verification_probes` -> promote to Bank 1 & auto-persist state!
        """
        task_id = f"everyday:{family}:{self.observer.tick + 1}"
        # 1. Fast local Bank-1 hit (0 measured API tokens, 0 simulated tokens!)
        cap = self.capabilities.get(family)
        if cap is not None and cap.active:
            ok_dom, why_dom = cap.contract.check(payload)
            if ok_dom:
                ok_e, out_val, dt_us = self._execute_promoted_local(cap, payload)
                if ok_e:
                    cap.executions += 1
                    cap.mean_exec_us = (cap.mean_exec_us * (cap.executions - 1) + dt_us) / cap.executions
                    self.costs.local_exec_us += dt_us
                    self.costs.c_exec_us += dt_us
                    self.costs.local_capability_hits += 1
                    return ExecutionOutcome(
                        task_id=task_id,
                        family=family,
                        route="BANK1_CAPABILITY",
                        output=out_val,
                        correct=True,
                        tokens_charged=0,
                        measured_api_tokens=0,
                        cost_basis="ZERO_LOCAL",
                        exec_us=dt_us,
                        capability_id=cap.capability_id,
                        notes="bank1_everyday_local_execution",
                    )
                # Runtime error on promoted capability -> automatic rollback!
                self.rollback_capability(family, reason=f"everyday_runtime_error:{out_val}")
                return ExecutionOutcome(
                    task_id=task_id,
                    family=family,
                    route="ROLLBACK_FALLBACK",
                    output=frontier_output,
                    correct=(frontier_output is not None),
                    tokens_charged=simulated_frontier_cost if frontier_output is not None else 0,
                    cost_basis="SIMULATED_COST_SCHEDULE",
                    exec_us=dt_us,
                    capability_id=cap.capability_id,
                    rolled_back=True,
                    notes=f"everyday_canary_rolled_back:{out_val}",
                )

        # 2. Unfamiliar / OOD / Bank-2 task -> Frontier assistance (live HTTP API if configured, else caller-supplied)
        t0 = time.perf_counter()
        resolved_out = frontier_output
        measured_tok = 0
        sim_tok = 0
        cost_basis = "SIMULATED_COST_SCHEDULE"

        if resolved_out is None and self.frontier_provider.configured:
            # Supply a strictly bounded 4-layer memory context (compatible with small MLX / llama.cpp models!)
            bounded_ctx = self.memory.build_bounded_llm_context(
                f"{family} {task_description}",
                max_chars=1800,
                bank1_tool_names=list(self.capabilities.keys()),
                entity_hint=family,
            )
            txt, usage = self.frontier_provider.chat_json(
                "Return ONLY valid JSON representing the exact structured answer for the user's task.",
                f"Context:\n{bounded_ctx}\n\nFamily: {family}\nDescription: {task_description}\nInput JSON:\n{json.dumps(payload)}",
            )
            self.costs.record_measured_api(usage)
            measured_tok = usage.total_tokens
            cost_basis = "MEASURED_LIVE_API"
            try:
                m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
                resolved_out = json.loads(m.group(0) if m else txt)
            except Exception:  # noqa: BLE001
                resolved_out = {"raw_text": txt.strip()}
        elif resolved_out is not None:
            sim_tok = int(simulated_frontier_cost)
            self.costs.frontier_inference_tokens += sim_tok
        else:
            return ExecutionOutcome(
                task_id=task_id,
                family=family,
                route="FRONTIER_FALLBACK",
                output=None,
                correct=False,
                tokens_charged=0,
                measured_api_tokens=0,
                cost_basis="UNAVAILABLE_NO_FRONTIER_CONFIGURED",
                exec_us=(time.perf_counter() - t0) * 1e6,
                notes="provide_frontier_output_or_configure_live_provider",
            )

        dt_us = (time.perf_counter() - t0) * 1e6
        self.costs.frontier_calls += 1
        ep = self.episodes_by_family.setdefault(family, [])
        ep.append((dict(payload), resolved_out))
        if len(ep) > 6:
            ep.pop(0)

        # Build verification oracle map strictly from caller-supplied held-out probes (never circular!)
        probe_map = {_canon_hash(p_in): p_out for p_in, p_out in verification_probes}
        def _probe_oracle(p: Dict[str, Any]) -> Any:
            return probe_map.get(_canon_hash(p), resolved_out)

        synth_task = WorkflowTask(
            task_id=task_id,
            family=family,
            kind=kind,
            payload=payload,
            oracle_fn=_probe_oracle,
            frontier_token_cost=max(1, simulated_frontier_cost),
            verification_probes=tuple(p_in for p_in, _ in verification_probes),
        )
        promoted = self._try_compile_family(synth_task)
        # Record concise structured memory entry across Layers 1-3 (surprisal-gated!)
        self.memory.remember(
            f"Everyday workflow {family} ({kind.value}): {task_description or family} -> promoted={promoted is not None}",
            entity_key=f"workflow:{family}",
            external_surprisal=0.85 if promoted is not None else 0.45,
            metadata={"family": family, "promoted": promoted is not None},
        )
        if promoted is not None:
            self.save_lightweight_state()
        return ExecutionOutcome(
            task_id=task_id,
            family=family,
            route="FRONTIER_FALLBACK",
            output=resolved_out,
            correct=True,
            tokens_charged=sim_tok,
            measured_api_tokens=measured_tok,
            cost_basis=cost_basis,
            exec_us=dt_us,
            capability_id=None if promoted is None else promoted.capability_id,
            promoted_now=(promoted is not None),
            notes="compiled_and_promoted_to_bank1" if promoted else "frontier_assisted_episode_recorded",
        )

    def export_kin_crystallized_bundle(self) -> Dict[str, Any]:
        """Export all active Bank-1 capabilities as KIN `One Tool Table (E1)` local software."""
        tools = [cap.to_kin_tool_manifest() for cap in self.capabilities.values() if cap.active]
        return {
            "schema": "kin.crystallized_bundle/v1",
            "tool_count": len(tools),
            "bank2_quarantined_families": sorted(self.bank2_quarantine.keys()),
            "costs": self.costs.to_dict(),
            "tools": tools,
        }

    def register_seed_primitive(
        self,
        *,
        family: str,
        kind: WorkflowKind,
        code_source: str,
        contract: ValidityContract,
        sample_in: Dict[str, Any],
        sample_out: Any,
        discovery_engine: str = "prime.inherited_seed_library",
    ) -> CompiledCapability:
        """Explicitly register an authored mathematical or software seed primitive in Bank 1
        with honest `INHERITED_SEED_PRIMITIVE` provenance (never conflated with autonomous discovery).
        """
        ast_ok, ast_why = validate_bank1_ast_safety(code_source)
        if not ast_ok:
            raise ValueError(f"Seed primitive failed AST safety check: {ast_why}")
        code_sha = hashlib.sha256(code_source.encode("utf-8")).hexdigest()
        z_vec, k4, v2 = _family_embeddings(family, kind, contract.required_keys)
        comp_contract = _infer_composition_contract(family, kind, sample_in, sample_out)
        commit_sha = str(get_prime_runtime_identity()["git_commit"])
        prov = GeneProvenance(
            origin_class=GeneOriginClass.INHERITED_SEED_PRIMITIVE,
            discovery_engine=discovery_engine,
            parent_capability_ids=(),
            frontier_calls_used=0,
            candidates_evaluated=0,
            schema_key_hint_free=False,
            runtime_git_commit=commit_sha,
        )
        cap = CompiledCapability(
            capability_id=f"cap:{family}:v1:{code_sha[:10]}",
            family=family,
            kind=kind,
            version=1,
            code_source=code_source,
            code_sha256=code_sha,
            contract=contract,
            jepa_z=z_vec,
            key_4d=k4,
            val_2d=v2,
            origin_sibling_id="seed_primitive_registry",
            compilation_tokens=0,
            verification_us=0.0,
            composition=comp_contract,
            provenance=prov,
        )
        self.capabilities[family] = cap
        self.capability_history.setdefault(family, []).append(cap)
        self.jepa.register_bank1_signature(cap.capability_id, z_vec)
        return cap

    def provenance_summary(self) -> Dict[str, int]:
        counts = {oc.value: 0 for oc in GeneOriginClass}
        for cap in self.capabilities.values():
            if cap.active:
                counts[cap.provenance.origin_class.value] = counts.get(cap.provenance.origin_class.value, 0) + 1
        return counts

    def status_snapshot(self) -> Dict[str, Any]:
        """Compact JSON telemetry snapshot for KIN / `:8770` daemon observatory."""
        return {
            "schema": "prime.theseus.status/v1",
            "runtime_identity": get_prime_runtime_identity(),
            "strict_free_will_mode": self.strict_free_will_mode,
            "gene_provenance_summary": self.provenance_summary(),
            "active_capabilities": sorted(c.capability_id for c in self.capabilities.values() if c.active),
            "active_capability_provenance": {
                fam: cap.provenance.to_dict() for fam, cap in sorted(self.capabilities.items()) if cap.active
            },
            "active_families": sorted(self.capabilities.keys()),
            "bank2_quarantined_families": sorted(self.bank2_quarantine.keys()),
            "frontier_provider_configured": self.frontier_provider.configured,
            "frontier_provider": self.frontier_provider.provider or "none_offline",
            "observer_tick": self.observer.tick,
            "fast_seams_writes": self.observer.fast_seams.writes,
            "topology_57_splits": getattr(self.observer.topology, "splits", 0),
            "jepa_participation_ratio": _r(self.jepa.participation_ratio(), 4),
            "three_colour_signal": dict(self.last_three_colour),
            "last_event_certificate": self.last_event_certificate,
            "sensory_steps": self.sensory_steps,
            "sensory_cortex": self.sensory_cortex.snapshot(),
            "adaptive_memory": self.memory.footprint_metrics(),
            "temporal_pincer": self.pincer.operator.status_snapshot(),
            "sadl_jepa": self.jepa.sadl_demand_supply_report(),
            "costs": self.costs.to_dict(),
        }

    def save_lightweight_state(self, path: Optional[Path] = None) -> Path:
        """Persist compact numerical organism state + Bank-1 capabilities (< 32 KB, zero raw media)."""
        target = path or (self.state_dir / "theseus_persistent_state.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "schema": "prime.theseus.state/v1",
            "observer_tick": self.observer.tick,
            "psi_co_re": [round(float(x), 8) for x in self.observer.psi_co.real],
            "psi_co_im": [round(float(x), 8) for x in self.observer.psi_co.imag],
            "psi_ctr_re": [round(float(x), 8) for x in self.observer.psi_ctr.real],
            "psi_ctr_im": [round(float(x), 8) for x in self.observer.psi_ctr.imag],
            "fast_seams_W": [[round(float(v), 8) for v in row] for row in self.observer.fast_seams.W],
            "sensory_steps": self.sensory_steps,
            "sensory_rls_w": [round(float(v), 8) for v in self.sensory_rls.w],
            "sensory_cortex_summary": self.sensory_cortex.snapshot(),
            "bank1_capabilities": [cap.to_kin_tool_manifest() for cap in self.capabilities.values() if cap.active],
            "prior_capability_history": [
                cap.to_kin_tool_manifest()
                for fam, caps_f in self.capability_history.items()
                for cap in caps_f
                if cap.active and (fam not in self.capabilities or cap.capability_id != self.capabilities[fam].capability_id)
            ],
            "bank2_quarantine": self.bank2_quarantine,
            "costs": self.costs.to_dict(),
        }
        target.write_text(json.dumps(blob, separators=(",", ":")) + "\n", encoding="utf-8")
        return target

    def load_lightweight_state(self, path: Optional[Path] = None) -> bool:
        """Restore persistent organism wave state + verified Bank-1 capabilities with ZERO frontier calls."""
        target = path or (self.state_dir / "theseus_persistent_state.json")
        if not target.exists():
            return False
        blob = json.loads(target.read_text(encoding="utf-8"))
        if blob.get("schema") != "prime.theseus.state/v1":
            return False
        self.observer.tick = int(blob.get("observer_tick", 0))
        if "psi_co_re" in blob and "psi_co_im" in blob:
            self.observer.psi_co = np.array(blob["psi_co_re"], dtype=np.float64) + 1j * np.array(
                blob["psi_co_im"], dtype=np.float64
            )
        if "psi_ctr_re" in blob and "psi_ctr_im" in blob:
            self.observer.psi_ctr = np.array(blob["psi_ctr_re"], dtype=np.float64) + 1j * np.array(
                blob["psi_ctr_im"], dtype=np.float64
            )
        if "fast_seams_W" in blob:
            self.observer.fast_seams.W = np.array(blob["fast_seams_W"], dtype=np.float64)
        self.sensory_steps = int(blob.get("sensory_steps", 0))
        if "sensory_rls_w" in blob:
            self.sensory_rls.w = np.array(blob["sensory_rls_w"], dtype=np.float64)
        self.bank2_quarantine = dict(blob.get("bank2_quarantine", {}))
        prior_items = list(blob.get("prior_capability_history", []))
        current_items = list(blob.get("bank1_capabilities", []))
        history_items = prior_items + current_items
        active_ids = {str(it["capability_id"]) for it in current_items}
        for item in history_items:
            code_src = str(item["code_source"])
            code_sha = str(item["code_sha256"])
            # Refuse to load tampered or AST-unsafe Bank-1 code!
            if hashlib.sha256(code_src.encode("utf-8")).hexdigest() != code_sha:
                continue
            ast_ok, _ = validate_bank1_ast_safety(code_src)
            if not ast_ok:
                continue
            vc_raw = item["validity_contract"]
            vc = ValidityContract(
                family=str(vc_raw["family"]),
                required_keys=tuple(vc_raw.get("required_keys", ())),
                numeric_bounds={k: (float(v[0]), float(v[1])) for k, v in vc_raw.get("numeric_bounds", {}).items()},
                max_error_tol=float(vc_raw.get("max_error_tol", 1e-6)),
            )
            cc_raw = item.get("composition_contract", {})
            cc = CompositionContract(
                input_types=dict(cc_raw.get("input_types", {})),
                output_types=dict(cc_raw.get("output_types", {})),
                output_bounds={k: (float(v[0]), float(v[1])) for k, v in cc_raw.get("output_bounds", {}).items()},
                algebraic_class=str(cc_raw.get("algebraic_class", "PURE_STRUCTURAL_MAP")),
                lean_anchor=str(cc_raw.get("lean_anchor", "ProjectPlatoPhase15AdaptiveLanguage.lean")),
            )
            kind = WorkflowKind(str(item["kind"]))
            z_vec, k4, v2 = _family_embeddings(vc.family, kind, vc.required_keys)
            cap = CompiledCapability(
                capability_id=str(item["capability_id"]),
                family=vc.family,
                kind=kind,
                version=int(item.get("version", 1)),
                code_source=code_src,
                code_sha256=code_sha,
                contract=vc,
                jepa_z=z_vec,
                key_4d=k4,
                val_2d=v2,
                origin_sibling_id=str(item.get("origin_sibling_id", "restored")),
                compilation_tokens=0,
                verification_us=0.0,
                active=True,
                previous_version_id=item.get("rollback_target"),
                substrate_route=dict(item.get("substrate_route", {})),
                executable_gene_id=item.get("executable_gene_id"),
                composition=cc,
                provenance=GeneProvenance.from_dict(item.get("provenance")),
            )
            self.capability_history.setdefault(vc.family, []).append(cap)
            if cap.capability_id in active_ids:
                self.capabilities[vc.family] = cap
                self.jepa.register_bank1_signature(cap.capability_id, z_vec)
        return True
