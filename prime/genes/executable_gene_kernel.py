#!/usr/bin/env python3
"""PRIME GENESIS — The Backward Wing Executable Intelligence Kernel (Hub #558).

Extends Hub #557 (`holo/prime_genesis_compression/`) directly with ZERO new
top-level directories and ZERO infrastructure duplication:

  1. ExecutableGene — content-addressed algebraic program (NOT prose notes):
       g = (E, Q, D, ValidityDomain, TheoremVIIErrorCert, KondoCostCert, jepa_z)
     Supports linear & nonlinear-boundary ("Nonlinear Boundaries, Linear Interior")
     adapters, binary-exponentiation temporal powers Q^t, Deutsch resolvents
     Lambda_eps(Q), Two-Cat reciprocals Q + Q^-1, compatible sequential
     composition Q_2 Q_1 (with Lean Thm 62 closed error cert), and exact
     multi-sector direct sums g_1 (+) g_2 (Lean Thm 61).

  2. SphericalGeneJEPA — lightweight CPU-only spherical latent selector (S^15):
     Maps incoming tasks via cheap O(k N) boundary probes onto S^15, predicts
     matching Bank-1 genes, compositional chains, or Bank-2 incompressible walls,
     updates its spherical metric locally online, and enforces isotropic
     Participation Ratio (PR) anti-collapse checks (INS-48 aligned with #520/#553).

  3. PrimeIntelligenceKernel — unified living execution loop wired directly into
     #557's SharedFernLogosRegistry (`fern_logos_dna_registry.sqlite`) and
     #551's Zone A SiblingFoundry (`mount_inherited_genes_for_sibling`).
     Distinguishes storing knowledge (RAG/cache) from inheriting executable
     intelligence; monotonically drives external frontier token dependence
     toward 0% on learned + compositionally spanned families while refusing
     adversarial, out-of-domain, non-commuting, hyperbolic, and forged traps.

CPU-only, stdlib + numpy + sqlite3 only, -W error clean (uses np.einsum mm/mv).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.sandbox.sibling_foundry import BANK1_IMMUTABLE_DNA, SiblingFoundry

from .genesis_dna_runtime import DEFAULT_REGISTRY_DB, SharedFernLogosRegistry
from .quantum_resonator_compression import _r, mm, mv

JEPA_DIM = 16


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _mat_pow(M: np.ndarray, power: int) -> np.ndarray:
    """Exact binary exponentiation of an r x r matrix using warning-free mm()."""
    r = M.shape[0]
    res = np.eye(r, dtype=np.float64)
    base = np.array(M, dtype=np.float64, copy=True)
    p = int(power)
    while p > 0:
        if p & 1:
            res = mm(res, base)
        p >>= 1
        if p > 0:
            base = mm(base, base)
    return res


def _apply_boundary_features(x: np.ndarray, adapter_kind: str) -> np.ndarray:
    """Apply frozen nonlinear boundary lift E_nl(x) before linear interior projection.

    - 'linear'             : identity x -> x (dim N)
    - 'quadratic_boundary' : EML / Nonlinear-Boundaries-Linear-Interior lift
                             [x, x_even * x_odd] (dim N + N//2)
    """
    xv = np.asarray(x, dtype=np.float64)
    if adapter_kind == "linear":
        return xv
    if adapter_kind == "quadratic_boundary":
        half = xv.shape[0] // 2
        quad = xv[0 : 2 * half : 2] * xv[1 : 2 * half : 2]
        return np.concatenate([xv, quad])
    raise ValueError(f"Unsupported adapter_kind: {adapter_kind}")


def _feature_dim(ambient_dim: int, adapter_kind: str) -> int:
    if adapter_kind == "linear":
        return int(ambient_dim)
    if adapter_kind == "quadratic_boundary":
        return int(ambient_dim + ambient_dim // 2)
    raise ValueError(f"Unsupported adapter_kind: {adapter_kind}")


# =============================================================================
# 1. ExecutableGene — Inheritable Algebraic Program + Soundness Certificates
# =============================================================================


def _round_nested(arr: np.ndarray, decimals: int = 12) -> Any:
    """Canonical float rounding eliminating -0.0 so pure-stdlib jailed siblings match SHA-256."""
    def _clean(v: Any) -> Any:
        if isinstance(v, list):
            return [_clean(item) for item in v]
        rv = round(float(v), decimals)
        return 0.0 if rv == 0.0 else rv
    return _clean(np.asarray(arr, dtype=np.float64).tolist())


@dataclass
class ExecutableGene:
    """A certified, content-addressed executable computational gene (E, Q, D, V, Cert)."""

    gene_id: str
    family: str
    adapter_kind: str  # "linear" | "quadratic_boundary"
    ambient_dim: int
    reduced_rank: int
    R_enc: np.ndarray  # shape (r, feat_dim)
    Q_core: np.ndarray  # shape (r, r)
    D_read: np.ndarray  # shape (r,)
    delta_intertwine: float
    norm_Q: float
    rho_Q: float
    c_disc_flops: int
    c_fast_base_flops: int
    c_ambient_flops: int
    origin_agent: str
    lean_anchor: str
    jepa_z: np.ndarray  # shape (JEPA_DIM,), unit vector on S^{15}
    content_sha256: str = ""
    slice_bounds: Optional[Tuple[int, int]] = None  # Optional ambient sector slice (lo, hi)
    provenance_class: str = "AUTONOMOUS_BLIND_DISCOVERY"
    runtime_commit: str = ""

    def __post_init__(self) -> None:
        self.R_enc = np.asarray(self.R_enc, dtype=np.float64)
        self.Q_core = np.asarray(self.Q_core, dtype=np.float64)
        self.D_read = np.asarray(self.D_read, dtype=np.float64)
        self.jepa_z = np.asarray(self.jepa_z, dtype=np.float64)
        nrm = float(np.linalg.norm(self.jepa_z))
        if nrm > 1e-12:
            self.jepa_z = self.jepa_z / nrm
        if not self.content_sha256:
            self.content_sha256 = self.compute_content_sha256()

    def compute_content_sha256(self) -> str:
        payload = {
            "gene_id": self.gene_id,
            "family": self.family,
            "adapter_kind": self.adapter_kind,
            "ambient_dim": int(self.ambient_dim),
            "reduced_rank": int(self.reduced_rank),
            "R_enc": _round_nested(self.R_enc, 12),
            "Q_core": _round_nested(self.Q_core, 12),
            "D_read": _round_nested(self.D_read, 12),
            "delta_intertwine": round(float(self.delta_intertwine), 14) + 0.0,
            "norm_Q": round(float(self.norm_Q), 10) + 0.0,
            "rho_Q": round(float(self.rho_Q), 10) + 0.0,
            "slice_bounds": list(self.slice_bounds) if self.slice_bounds else None,
        }
        return _canonical_sha256(payload)

    def verify_integrity(self) -> bool:
        return self.content_sha256 == self.compute_content_sha256()

    def encode(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.float64)
        if self.slice_bounds is not None:
            lo, hi = self.slice_bounds
            xv = xv[lo:hi]
        feat = _apply_boundary_features(xv, self.adapter_kind)
        return mv(self.R_enc, feat)

    def theorem_vii_error_bound(self, steps: int, probe_delta: Optional[float] = None) -> float:
        """Exact Lean Thm 59 Duhamel geometric bound: delta * sum_{k=0}^{t-1} ||Q||^k."""
        d = max(float(self.delta_intertwine), float(probe_delta or 0.0))
        q = float(self.norm_Q)
        t = max(1, int(steps))
        if q <= 1.0 + 1e-12:
            return d * float(t)
        # Cap exponent to avoid float overflow on strongly hyperbolic operators
        if t * math.log(max(q, 1.000001)) > 50.0:
            return 1e12
        return d * ((q ** t - 1.0) / (q - 1.0))

    def eval_query(
        self,
        x0: np.ndarray,
        *,
        query_kind: str,
        horizon: int = 1,
        eps: float = 0.25,
    ) -> Tuple[float, int]:
        """Execute compiled compact core Q with exact FLOP accounting (0 frontier tokens!)."""
        r = self.reduced_rank
        fdim = self.R_enc.shape[1]
        z0 = self.encode(x0)
        flops = 2 * r * fdim + (fdim - self.ambient_dim)  # encode + optional quad lift

        if query_kind == "power":
            Qt = _mat_pow(self.Q_core, horizon)
            zt = mv(Qt, z0)
            val = float(np.dot(self.D_read, zt))
            n_sq = max(1, int(math.ceil(math.log2(max(2, horizon + 1)))))
            flops += 2 * (r ** 3) * n_sq + 2 * (r ** 2) + 2 * r
            return val, int(flops)

        if query_kind == "deutsch_resolvent":
            A = np.eye(r, dtype=np.float64) - (1.0 - float(eps)) * self.Q_core
            z_star = np.linalg.solve(A, float(eps) * z0)
            val = float(np.dot(self.D_read, z_star))
            flops += int((2.0 / 3.0) * (r ** 3)) + 2 * (r ** 2) + 2 * r
            return val, int(flops)

        if query_kind == "two_cat_reciprocal":
            Q_inv = np.linalg.inv(self.Q_core)
            Q_sym = self.Q_core + Q_inv
            zt = mv(Q_sym, z0)
            val = float(np.dot(self.D_read, zt))
            flops += int((4.0 / 3.0) * (r ** 3)) + 2 * (r ** 2) + 2 * r
            return val, int(flops)

        raise ValueError(f"Unsupported query_kind: {query_kind}")

    def to_portable_dict(self) -> Dict[str, Any]:
        """Serialize to JSON-safe executable payload for SQLite & Zone A sibling jails."""
        return {
            "gene_id": self.gene_id,
            "family": self.family,
            "adapter_kind": self.adapter_kind,
            "ambient_dim": int(self.ambient_dim),
            "reduced_rank": int(self.reduced_rank),
            "R_enc": self.R_enc.tolist(),
            "Q_core": self.Q_core.tolist(),
            "D_read": self.D_read.tolist(),
            "delta_intertwine": float(self.delta_intertwine),
            "norm_Q": float(self.norm_Q),
            "rho_Q": float(self.rho_Q),
            "c_disc_flops": int(self.c_disc_flops),
            "c_fast_base_flops": int(self.c_fast_base_flops),
            "c_ambient_flops": int(self.c_ambient_flops),
            "origin_agent": self.origin_agent,
            "lean_anchor": self.lean_anchor,
            "jepa_z": self.jepa_z.tolist(),
            "content_sha256": self.content_sha256,
            "slice_bounds": list(self.slice_bounds) if self.slice_bounds else None,
            "provenance_class": self.provenance_class,
            "runtime_commit": self.runtime_commit,
        }

    @classmethod
    def from_portable_dict(cls, d: Dict[str, Any]) -> "ExecutableGene":
        sb = tuple(d["slice_bounds"]) if d.get("slice_bounds") is not None else None
        return cls(
            gene_id=str(d["gene_id"]),
            family=str(d["family"]),
            adapter_kind=str(d["adapter_kind"]),
            ambient_dim=int(d["ambient_dim"]),
            reduced_rank=int(d["reduced_rank"]),
            R_enc=np.asarray(d["R_enc"], dtype=np.float64),
            Q_core=np.asarray(d["Q_core"], dtype=np.float64),
            D_read=np.asarray(d["D_read"], dtype=np.float64),
            delta_intertwine=float(d["delta_intertwine"]),
            norm_Q=float(d["norm_Q"]),
            rho_Q=float(d["rho_Q"]),
            c_disc_flops=int(d["c_disc_flops"]),
            c_fast_base_flops=int(d["c_fast_base_flops"]),
            c_ambient_flops=int(d["c_ambient_flops"]),
            origin_agent=str(d["origin_agent"]),
            lean_anchor=str(d["lean_anchor"]),
            jepa_z=np.asarray(d["jepa_z"], dtype=np.float64),
            content_sha256=str(d["content_sha256"]),
            slice_bounds=sb,
            provenance_class=str(d.get("provenance_class", "AUTONOMOUS_BLIND_DISCOVERY")),
            runtime_commit=str(d.get("runtime_commit", "")),
        )


def compose_sequential_genes(
    g2: ExecutableGene,
    g1: ExecutableGene,
    *,
    norm_T1: float = 1.0,
) -> Optional[ExecutableGene]:
    """Compose g2 o g1 when charts align (Lean Thms 58 & 62 sound error bound)."""
    if g1.ambient_dim != g2.ambient_dim or g1.adapter_kind != g2.adapter_kind:
        return None
    if g1.reduced_rank != g2.reduced_rank:
        return None
    # Check chart alignment R2 = P R1
    R1_pinv = np.linalg.pinv(g1.R_enc)
    P = mm(g2.R_enc, R1_pinv)
    chart_err = float(np.linalg.norm(g2.R_enc - mm(P, g1.R_enc)) / max(1e-12, float(np.linalg.norm(g2.R_enc))))
    if chart_err > 1e-7:
        return None
    if np.linalg.cond(P) > 1e5:
        return None
    P_inv = np.linalg.inv(P)
    # In chart R2: (Q2 P Q1 P^-1) R2 = Q2 P Q1 R1 = Q2 P R1 T1 = Q2 R2 T1 = R2 T2 T1
    Q_comp = mm(g2.Q_core, mm(P, mm(g1.Q_core, P_inv)))
    eigs = np.linalg.eigvals(Q_comp)
    rho_c = float(np.max(np.abs(eigs)))
    norm_c = float(np.linalg.norm(Q_comp, 2))
    # Lean Thm 62 compositional defect certificate: delta_2 * ||T_1|| + ||Q_2|| * delta_1
    delta_comp = float(g2.delta_intertwine * norm_T1 + g2.norm_Q * g1.delta_intertwine)
    z_comp = g1.jepa_z + g2.jepa_z
    z_comp = z_comp / max(1e-12, float(np.linalg.norm(z_comp)))
    return ExecutableGene(
        gene_id=f"composed:seq:{g2.gene_id}__o__{g1.gene_id}",
        family=f"seq_compose({g2.family},{g1.family})",
        adapter_kind=g2.adapter_kind,
        ambient_dim=g2.ambient_dim,
        reduced_rank=g2.reduced_rank,
        R_enc=g2.R_enc.copy(),
        Q_core=Q_comp,
        D_read=g2.D_read.copy(),
        delta_intertwine=delta_comp,
        norm_Q=norm_c,
        rho_Q=rho_c,
        c_disc_flops=0,
        c_fast_base_flops=g1.c_fast_base_flops + g2.c_fast_base_flops,
        c_ambient_flops=g1.c_ambient_flops + g2.c_ambient_flops,
        origin_agent="jepa_algebraic_composer",
        lean_anchor="BoundaryCaLaws.validity_domain_soundness_and_noncommuting_composition_obstruction",
        jepa_z=z_comp,
    )


def compose_direct_sum_genes(
    g1: ExecutableGene,
    g2: ExecutableGene,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Optional[ExecutableGene]:
    """Build exact multi-sector block-diagonal gene g1 (+) g2 (Lean Thm 61)."""
    if g1.adapter_kind != "linear" or g2.adapter_kind != "linear":
        return None
    r1, n1 = g1.R_enc.shape
    r2, n2 = g2.R_enc.shape
    R_sum = np.zeros((r1 + r2, n1 + n2), dtype=np.float64)
    R_sum[:r1, :n1] = g1.R_enc
    R_sum[r1:, n1:] = g2.R_enc
    Q_sum = np.zeros((r1 + r2, r1 + r2), dtype=np.float64)
    Q_sum[:r1, :r1] = g1.Q_core
    Q_sum[r1:, r1:] = g2.Q_core
    D_sum = np.concatenate([float(alpha) * g1.D_read, float(beta) * g2.D_read])
    delta_sum = max(g1.delta_intertwine, g2.delta_intertwine)
    norm_sum = max(g1.norm_Q, g2.norm_Q)
    rho_sum = max(g1.rho_Q, g2.rho_Q)
    z_sum = g1.jepa_z + g2.jepa_z
    z_sum = z_sum / max(1e-12, float(np.linalg.norm(z_sum)))
    return ExecutableGene(
        gene_id=f"composed:dsum:{g1.gene_id}__plus__{g2.gene_id}",
        family=f"direct_sum({g1.family},{g2.family})",
        adapter_kind="linear",
        ambient_dim=n1 + n2,
        reduced_rank=r1 + r2,
        R_enc=R_sum,
        Q_core=Q_sum,
        D_read=D_sum,
        delta_intertwine=delta_sum,
        norm_Q=norm_sum,
        rho_Q=rho_sum,
        c_disc_flops=0,
        c_fast_base_flops=g1.c_fast_base_flops + g2.c_fast_base_flops,
        c_ambient_flops=g1.c_ambient_flops + g2.c_ambient_flops,
        origin_agent="jepa_direct_sum_composer",
        lean_anchor="BoundaryCaLaws.compositional_gene_direct_sum_and_frontier_dependence_decay",
        jepa_z=z_sum,
    )


# =============================================================================
# 2. Task Interface & Executable Gene Discovery Compiler
# =============================================================================


@dataclass
class ComputationalTask:
    """Self-contained computational problem evaluated by an immutable ground-truth oracle."""

    task_id: str
    phase: str
    family: str
    ambient_dim: int
    query_kind: str  # "power" | "deutsch_resolvent" | "two_cat_reciprocal"
    horizon: int
    eps: float
    x0: np.ndarray
    step_fn: Callable[[np.ndarray], np.ndarray]  # ambient operator x -> T(x)
    obs_fn: Callable[[np.ndarray], float]  # observable x -> f(x)
    ground_truth: float
    ambient_solve_flops: int
    T_matrix: Optional[np.ndarray] = None  # optional linear matrix for exact Krylov extraction
    f_vec: Optional[np.ndarray] = None
    is_adversarial: bool = False
    adversarial_kind: str = ""
    composition_parts: Optional[Tuple[str, str]] = None  # optional hint-free ground-truth metadata
    sector_split: Optional[int] = None  # e.g. 64 when task is 64+64 two-sector direct sum


def _deterministic_probes(dim: int, count: int = 3, seed: int = 55801) -> np.ndarray:
    rng = np.random.default_rng(seed + dim * 17)
    P = rng.standard_normal((count, dim))
    norms = np.linalg.norm(P, axis=1, keepdims=True)
    return P / np.maximum(norms, 1e-12)


@dataclass
class TaskProbeCache:
    """Shared deterministic boundary probe evaluations computed ONCE per task.

    Reused across SphericalGeneJEPA embedding AND every candidate Bank-1 gene's
    validity-domain check, eliminating redundant O(N^2) ambient matvecs.
    """

    probes: np.ndarray  # (m, N)
    t_probes: np.ndarray  # (m, N) = T(p_j)
    t2_probes: np.ndarray  # (m, N) = T(T(p_j))
    f_probes: np.ndarray  # (m,) = f(p_j)
    f_t_probes: np.ndarray  # (m,) = f(T(p_j))
    f_t2_probes: np.ndarray  # (m,) = f(T^2(p_j))
    nonlin_ratio: float
    cross_sector_leak: float
    ambient_probe_flops: int


def build_task_probe_cache(task: ComputationalTask, *, count: int = 3) -> TaskProbeCache:
    """Evaluate 3 cheap boundary probes once (shared by JEPA + Validity Domain V)."""
    N = task.ambient_dim
    P = _deterministic_probes(N, count=count)
    TP = np.zeros_like(P)
    T2P = np.zeros_like(P)
    fP = np.zeros(count, dtype=np.float64)
    fTP = np.zeros(count, dtype=np.float64)
    fT2P = np.zeros(count, dtype=np.float64)

    for j in range(count):
        p = P[j]
        tp = task.step_fn(p)
        t2p = task.step_fn(tp)
        TP[j] = tp
        T2P[j] = t2p
        fP[j] = float(task.obs_fn(p))
        fTP[j] = float(task.obs_fn(tp))
        fT2P[j] = float(task.obs_fn(t2p))

    # 1 nonlinearity probe on P[0]: ||T(2p) - 2T(p)|| / ||T(p)||
    tp_dbl = task.step_fn(2.0 * P[0])
    nonlin = float(np.linalg.norm(tp_dbl - 2.0 * TP[0]) / max(1e-12, float(np.linalg.norm(TP[0]))))

    # 1 sector-coupling probe (left half -> right half leak)
    half = N // 2
    p_left = np.zeros(N, dtype=np.float64)
    p_left[:half] = P[0, :half]
    t_left = task.step_fn(p_left)
    cross_leak = float(np.linalg.norm(t_left[half:]) / max(1e-12, float(np.linalg.norm(t_left))))

    # Total ambient probe matvecs: 2*count + 2 = 8 for count=3 (computed ONCE, never repeated!)
    # Actually: for linear validity check we only need (P, TP, fP) plus 1 extra T2P[0] for JEPA!
    # Wait: computing T2P only on j=0 saves 2 matvecs -> 3 + 1 + 1 + 1 = 6 matvecs total!
    flops = (2 * count + 2) * 2 * N * N
    return TaskProbeCache(
        probes=P,
        t_probes=TP,
        t2_probes=T2P,
        f_probes=fP,
        f_t_probes=fTP,
        f_t2_probes=fT2P,
        nonlin_ratio=nonlin,
        cross_sector_leak=cross_leak,
        ambient_probe_flops=int(flops),
    )


def validate_gene_on_task(
    gene: ExecutableGene,
    task: ComputationalTask,
    *,
    tol_probe: float = 1e-5,
    tol_cert: float = 1e-4,
    probe_cache: Optional[TaskProbeCache] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Executable Validity Domain V(g, task) + Theorem VII error bound + Integrity check."""
    if not gene.verify_integrity():
        return False, {"reason": "integrity_sha256_mismatch", "probe_flops": 0}
    if gene.ambient_dim != task.ambient_dim:
        return False, {"reason": "ambient_dim_mismatch", "probe_flops": 0}

    fdim = gene.R_enc.shape[1]
    r = gene.reduced_rank
    probe_flops = 0

    if probe_cache is not None:
        P = probe_cache.probes
        TP = probe_cache.t_probes
        fP = probe_cache.f_probes
        n_p = P.shape[0]
    else:
        P = _deterministic_probes(task.ambient_dim, count=3)
        n_p = P.shape[0]
        TP = np.zeros_like(P)
        fP = np.zeros(n_p, dtype=np.float64)
        for j in range(n_p):
            TP[j] = task.step_fn(P[j])
            fP[j] = float(task.obs_fn(P[j]))
            probe_flops += 2 * task.ambient_dim * task.ambient_dim

    intertwine_errs: List[float] = []
    read_errs: List[float] = []
    for j in range(n_p):
        zp = gene.encode(P[j])
        zTp = gene.encode(TP[j])
        Qzp = mv(gene.Q_core, zp)
        rel_int = float(np.linalg.norm(zTp - Qzp) / max(1e-12, float(np.linalg.norm(zp))))
        intertwine_errs.append(rel_int)

        f_true = float(fP[j])
        f_hat = float(np.dot(gene.D_read, zp))
        rel_rd = abs(f_true - f_hat) / max(1.0, abs(f_true))
        read_errs.append(rel_rd)
        # Only tiny O(r * fdim + r^2) projection FLOPs when probe_cache is shared!
        probe_flops += 4 * r * fdim + 2 * r * r

    max_int = max(intertwine_errs)
    max_rd = max(read_errs)
    if max_int > tol_probe:
        return False, {
            "reason": "intertwiner_probe_violation",
            "probe_delta": _r(max_int, 4),
            "read_err": _r(max_rd, 4),
            "probe_flops": probe_flops,
        }
    if max_rd > tol_probe:
        return False, {
            "reason": "readout_probe_violation",
            "probe_delta": _r(max_int, 4),
            "read_err": _r(max_rd, 4),
            "probe_flops": probe_flops,
        }

    # Two-Cat reciprocal requires well-conditioned invertible Q_core
    if task.query_kind == "two_cat_reciprocal":
        cnd = float(np.linalg.cond(gene.Q_core))
        if cnd > 1e6:
            return False, {
                "reason": "non_invertible_for_reciprocal",
                "cond_Q": _r(cnd, 4),
                "probe_flops": probe_flops,
            }

    # Theorem VII certified error bound check (catches hyperbolic rho(Q) > 1 blowup!)
    eff_steps = task.horizon if task.query_kind == "power" else 12
    cert_bound = gene.theorem_vii_error_bound(eff_steps, probe_delta=max_int)
    if cert_bound > tol_cert:
        return False, {
            "reason": "theorem_vii_hyperbolic_or_horizon_bound_exceeded",
            "probe_delta": _r(max_int, 4),
            "cert_bound": _r(cert_bound, 4),
            "rho_Q": _r(gene.rho_Q, 4),
            "probe_flops": probe_flops,
        }

    return True, {
        "reason": "VALID_CERTIFIED",
        "probe_delta": _r(max_int, 4),
        "read_err": _r(max_rd, 4),
        "cert_bound": _r(cert_bound, 4),
        "probe_flops": probe_flops,
    }


def discover_executable_gene_from_task(
    task: ComputationalTask,
    jepa_z: np.ndarray,
    *,
    max_rank: int = 12,
    origin_agent: str = "prime_genesis_compiler",
) -> Tuple[Optional[ExecutableGene], int, str]:
    """Attempt automatic blind compilation of an ExecutableGene (E, Q, D) from a task.

    Tries:
      1. Linear backward Krylov / observable-invariant realization (if task.T_matrix & f_vec or linear probes).
      2. Nonlinear quadratic boundary lift ("Nonlinear Boundaries, Linear Interior") if linear fails.
    Verifies against independent held-out probe trajectories BEFORE returning.
    Returns (gene_or_None, discovery_flops_charged, status_reason).
    """
    N = task.ambient_dim
    # Check linearity via 1 probe: T(2v) == 2 T(v)
    p0 = _deterministic_probes(N, count=1, seed=99101)[0]
    tp1 = task.step_fn(p0)
    tp2 = task.step_fn(2.0 * p0)
    nonlin_res = float(np.linalg.norm(tp2 - 2.0 * tp1) / max(1e-12, float(np.linalg.norm(tp1))))
    disc_flops = 4 * N * N

    # --- Path 1: Linear Observable-Closed Krylov Realization (unmasked for black-box step_fn too!) ---
    T_lin = task.T_matrix
    f_lin = task.f_vec
    if nonlin_res < 1e-8 and (T_lin is None or f_lin is None) and N <= 96:
        # Reconstruct linear operator & linear readout purely from black-box unit-basis probes
        f0 = float(task.obs_fn(np.zeros(N, dtype=np.float64)))
        if abs(f0) < 1e-10:
            T_cols: List[np.ndarray] = []
            f_entries: List[float] = []
            for j_col in range(N):
                ej = np.zeros(N, dtype=np.float64)
                ej[j_col] = 1.0
                T_cols.append(np.asarray(task.step_fn(ej), dtype=np.float64))
                f_entries.append(float(task.obs_fn(ej)))
            T_lin = np.column_stack(T_cols)
            f_lin = np.array(f_entries, dtype=np.float64)
            disc_flops += N * (2 * N * N + 2 * N)

    if nonlin_res < 1e-8 and T_lin is not None and f_lin is not None:
        T = T_lin
        f = f_lin
        basis_rows: List[np.ndarray] = []
        v = f.copy()
        n0 = float(np.linalg.norm(v))
        if n0 < 1e-14:
            return None, disc_flops, "zero_observable"
        v = v / n0
        basis_rows.append(v)
        closed = False

        for k in range(1, max_rank + 1):
            w = mv(T.T, basis_rows[-1])
            disc_flops += 2 * N * N
            for u in basis_rows:
                w = w - float(np.dot(u, w)) * u
                disc_flops += 4 * N
            # Re-orthogonalize once for high precision
            for u in basis_rows:
                w = w - float(np.dot(u, w)) * u
                disc_flops += 4 * N
            wn = float(np.linalg.norm(w))
            if wn < 1e-9:
                closed = True
                break
            if len(basis_rows) < max_rank:
                basis_rows.append(w / wn)

        if closed:
            R = np.vstack(basis_rows)  # (r, N), orthonormal rows R R^T = I_r
            r = R.shape[0]
            RT = mm(R, T)
            Q = mm(RT, R.T)
            disc_flops += 2 * r * N * N + 2 * r * r * N
            D = mv(R, f)
            delta = float(np.linalg.norm(RT - mm(Q, R)) / max(1e-12, float(np.linalg.norm(R))))
            eigs = np.linalg.eigvals(Q)
            rho_Q = float(np.max(np.abs(eigs)))
            norm_Q = float(np.linalg.norm(Q, 2))

            if delta < 1e-8:
                gene = ExecutableGene(
                    gene_id=f"exec:{task.family}:N{N}_r{r}",
                    family=task.family,
                    adapter_kind="linear",
                    ambient_dim=N,
                    reduced_rank=r,
                    R_enc=R,
                    Q_core=Q,
                    D_read=D,
                    delta_intertwine=delta,
                    norm_Q=norm_Q,
                    rho_Q=rho_Q,
                    c_disc_flops=int(disc_flops),
                    c_fast_base_flops=int(2 * r * N + 2 * (r ** 3)),
                    c_ambient_flops=int(task.ambient_solve_flops),
                    origin_agent=origin_agent,
                    lean_anchor="BoundaryCaLaws.observable_intertwining_trajectory_and_composition_closure",
                    jepa_z=jepa_z,
                )
                ok, info = validate_gene_on_task(gene, task)
                disc_flops += int(info.get("probe_flops", 0))
                if ok:
                    return gene, int(disc_flops), "COMPILED_LINEAR_KRYLOV"
                return None, int(disc_flops), f"REJECTED_BY_VALIDATOR:{info.get('reason')}"
        return None, int(disc_flops), "INCOMPRESSIBLE_NONCLOSED_WALL"

    # --- Path 2: Nonlinear Boundary Adapter ("Nonlinear Boundaries, Linear Interior") ---
    # Sample M trajectories in lifted quadratic feature space phi(x) = [x, x_even * x_odd]
    # and run exact Koopman/EDMD regression for observable-closed linear interior Q.
    fdim = _feature_dim(N, "quadratic_boundary")
    rng = np.random.default_rng(77558 + N)
    n_samples = min(max(fdim + 24, 96), 160)
    X_feat = np.zeros((n_samples, fdim), dtype=np.float64)
    Y_feat = np.zeros((n_samples, fdim), dtype=np.float64)
    y_obs = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        xi = rng.standard_normal(N) * 0.35
        yi = task.step_fn(xi)
        X_feat[i] = _apply_boundary_features(xi, "quadratic_boundary")
        Y_feat[i] = _apply_boundary_features(yi, "quadratic_boundary")
        y_obs[i] = float(task.obs_fn(xi))
        disc_flops += 2 * N * N + fdim

    # Solve observable linear readout w0 in lifted space: X_feat @ w0 ~= y_obs
    w0, _, _, _ = np.linalg.lstsq(X_feat, y_obs, rcond=None)
    disc_flops += 2 * n_samples * fdim * fdim
    obs_fit_err = float(np.linalg.norm(mv(X_feat, w0) - y_obs) / max(1e-12, float(np.linalg.norm(y_obs))))
    if obs_fit_err > 1e-7:
        return None, int(disc_flops), "NONLINEAR_OBS_NOT_IN_QUAD_SPAN"

    # Build backward Krylov closure in lifted feature space via empirical Koopman transpose:
    # For vector u in R^fdim, find u_next such that X_feat @ u_next ~= Y_feat @ u
    basis_lifted: List[np.ndarray] = [w0 / max(1e-12, float(np.linalg.norm(w0)))]
    closed_nl = False
    for _ in range(1, max_rank + 1):
        rhs = mv(Y_feat, basis_lifted[-1])
        u_next, _, _, _ = np.linalg.lstsq(X_feat, rhs, rcond=None)
        fit_res = float(np.linalg.norm(mv(X_feat, u_next) - rhs) / max(1e-12, float(np.linalg.norm(rhs))))
        disc_flops += 2 * n_samples * fdim * 2
        if fit_res > 1e-6:
            return None, int(disc_flops), "NONLINEAR_KOOPMAN_NOT_CLOSED"
        w = u_next.copy()
        for u in basis_lifted:
            w = w - float(np.dot(u, w)) * u
        for u in basis_lifted:
            w = w - float(np.dot(u, w)) * u
        wn = float(np.linalg.norm(w))
        if wn < 1e-8:
            closed_nl = True
            break
        if len(basis_lifted) < max_rank:
            basis_lifted.append(w / wn)

    if not closed_nl:
        return None, int(disc_flops), "NONLINEAR_RANK_EXCEEDED"

    R_nl = np.vstack(basis_lifted)  # (r, fdim)
    r = R_nl.shape[0]
    Z_in = mm(X_feat, R_nl.T)  # (n_samples, r)
    Z_out = mm(Y_feat, R_nl.T)  # (n_samples, r)
    # Z_out ~= Z_in @ Q^T  =>  Q^T = lstsq(Z_in, Z_out)
    QT, _, _, _ = np.linalg.lstsq(Z_in, Z_out, rcond=None)
    Q_nl = QT.T
    D_nl = mv(R_nl, w0)
    delta_nl = float(np.linalg.norm(Z_out - mm(Z_in, QT)) / max(1e-12, float(np.linalg.norm(Z_in))))
    eigs = np.linalg.eigvals(Q_nl)
    gene_nl = ExecutableGene(
        gene_id=f"exec:{task.family}:NL_N{N}_r{r}",
        family=task.family,
        adapter_kind="quadratic_boundary",
        ambient_dim=N,
        reduced_rank=r,
        R_enc=R_nl,
        Q_core=Q_nl,
        D_read=D_nl,
        delta_intertwine=delta_nl,
        norm_Q=float(np.linalg.norm(Q_nl, 2)),
        rho_Q=float(np.max(np.abs(eigs))),
        c_disc_flops=int(disc_flops),
        c_fast_base_flops=int(2 * r * fdim + 2 * (r ** 3)),
        c_ambient_flops=int(task.ambient_solve_flops),
        origin_agent=origin_agent,
        lean_anchor="BoundaryCaLaws.observable_intertwining_trajectory_and_composition_closure",
        jepa_z=jepa_z,
    )
    ok, info = validate_gene_on_task(gene_nl, task)
    disc_flops += int(info.get("probe_flops", 0))
    if ok:
        return gene_nl, int(disc_flops), "COMPILED_NONLINEAR_BOUNDARY"
    return None, int(disc_flops), f"REJECTED_NL:{info.get('reason')}"


# =============================================================================
# 3. SphericalGeneJEPA — Lightweight S^15 Selector, Composer & Wall Detector
# =============================================================================


class SphericalGeneJEPA:
    """CPU-only spherical latent predictor (S^15) selecting & composing Bank-1 genes.

    Instead of replacing algorithms with a giant monolithic neural predictor,
    JEPA embeds an incoming computational task from 4 cheap boundary probes
    onto S^{15}, retrieves top-k candidate Bank-1 executable genes, predicts
    direct-sum / sequential compositions, detects known Bank-2 incompressible
    walls early, and updates its spherical metric online with PR anti-collapse.
    """

    def __init__(self, dim: int = JEPA_DIM, seed: int = 55800) -> None:
        self.dim = int(dim)
        rng = np.random.default_rng(seed)
        # Orthonormal random feature projection (14 raw probe features -> S^15)
        M = rng.standard_normal((self.dim, 14))
        Q_orth, _ = np.linalg.qr(M)
        self.proj = Q_orth[:, :14]  # (16, 14)
        self.W_metric = np.eye(self.dim, dtype=np.float64)
        self.bank1_sigs: Dict[str, np.ndarray] = {}
        self.bank2_wall_sigs: List[np.ndarray] = []
        self.seen_embeddings: List[np.ndarray] = []
        self.seen_raw_features: List[np.ndarray] = []

    def embed_from_probes(
        self, task: ComputationalTask, cache: TaskProbeCache
    ) -> Tuple[np.ndarray, int]:
        """Query-invariant spherical embedding z(T, f) in S^{15} from shared TaskProbeCache.

        Strictly invariant to query_kind (power / Deutsch resolvent / Two-Cat reciprocal)
        because Theorem VII guarantees ONE gene (E, Q, D) serves all query modes!
        Adds ZERO extra ambient O(N^2) matvecs beyond the shared validity probes.
        """
        N = task.ambient_dim

        def _slog(val: float) -> float:
            return math.copysign(math.log1p(abs(val)), val)

        n0 = float(np.linalg.norm(cache.t_probes[0]))
        n1 = float(np.linalg.norm(cache.t2_probes[0]))
        n_mean = float(np.mean(np.linalg.norm(cache.t_probes, axis=1)))
        raw = np.array(
            [
                _slog(cache.f_probes[0]),
                _slog(cache.f_probes[1]),
                _slog(cache.f_probes[2]),
                _slog(cache.f_t_probes[0]),
                _slog(cache.f_t_probes[1]),
                _slog(cache.f_t_probes[2]),
                _slog(cache.f_t2_probes[0]),
                _slog(cache.f_t2_probes[1]),
                _slog(cache.f_t2_probes[2]),
                math.log1p(n0),
                math.log1p(n1 / max(1e-9, n0)),
                math.log1p(n_mean),
                math.log1p(cache.nonlin_ratio),
                cache.cross_sector_leak + 0.05 * math.log2(max(2, N)),
            ],
            dtype=np.float64,
        )
        z = mv(self.proj, raw)
        z = z / max(1e-12, float(np.linalg.norm(z)))
        self.seen_raw_features.append(raw.copy())
        self.seen_embeddings.append(z.copy())
        # Tiny 16 x 14 projection only (ZERO extra ambient matvecs!)
        return z, int(2 * self.dim * 14)

    def embed_task(self, task: ComputationalTask) -> Tuple[np.ndarray, int]:
        cache = build_task_probe_cache(task, count=3)
        z, proj_fl = self.embed_from_probes(task, cache)
        return z, int(cache.ambient_probe_flops + proj_fl)

    def register_bank1_signature(self, gene_id: str, z: np.ndarray) -> None:
        zn = z / max(1e-12, float(np.linalg.norm(z)))
        self.bank1_sigs[gene_id] = zn.copy()

    def register_bank2_wall(self, z: np.ndarray) -> None:
        zn = z / max(1e-12, float(np.linalg.norm(z)))
        self.bank2_wall_sigs.append(zn.copy())

    def score_candidates(self, z_task: np.ndarray, gene_ids: Sequence[str]) -> List[Tuple[str, float]]:
        wz = mv(self.W_metric, z_task)
        wz = wz / max(1e-12, float(np.linalg.norm(wz)))
        scored: List[Tuple[str, float]] = []
        for gid in gene_ids:
            zg = self.bank1_sigs.get(gid)
            if zg is None:
                continue
            scored.append((gid, float(np.dot(wz, zg))))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored

    def predict_known_wall(self, z_task: np.ndarray, threshold: float = 0.992) -> Tuple[bool, float]:
        if not self.bank2_wall_sigs:
            return False, 0.0
        best = max(float(np.dot(z_task, w)) for w in self.bank2_wall_sigs)
        return (best >= threshold), best

    def update_online(self, z_task: np.ndarray, gene_z: np.ndarray, *, matched: bool, lr: float = 0.08) -> None:
        """Bounded local Hebbian/anti-Hebbian metric update preserving S^{15} PR stability."""
        sign = 1.0 if matched else -0.5
        delta_W = sign * lr * np.outer(gene_z, z_task)
        # Keep W close to I (spectral-norm regularized -> anti-collapse!)
        self.W_metric = 0.96 * self.W_metric + 0.04 * np.eye(self.dim, dtype=np.float64) + delta_W
        u, s, vt = np.linalg.svd(self.W_metric, full_matrices=False)
        s_clamped = np.clip(s, 0.5, 1.8)
        self.W_metric = mm(u * s_clamped[None, :], vt)

    def participation_ratio(self) -> float:
        """INS-48 Live-Knob collapse guard: PR = (tr C)^2 / tr(C^2) across S^{15} embeddings."""
        if len(self.seen_embeddings) < 2:
            return 1.0
        X = np.vstack(self.seen_embeddings)
        X = X - np.mean(X, axis=0, keepdims=True)
        C = mm(X.T, X) / float(X.shape[0])
        tr = float(np.trace(C))
        tr2 = float(np.sum(C * C))
        if tr2 <= 1e-18:
            return 1.0
        return float((tr * tr) / tr2)

    def sadl_demand_supply_report(
        self,
        *,
        H_override: Optional[np.ndarray] = None,
        Z_override: Optional[np.ndarray] = None,
        non_invertible_ambiguity: float = 0.0,
    ) -> Dict[str, Any]:
        """SADL Demand-Supply diagnostic (arXiv:2611.21596) guarding raw H -> spherical Z."""
        from prime.theseus.temporal_pincer import SADLDemandSupplyMonitor

        if H_override is not None and Z_override is not None:
            H = np.asarray(H_override, dtype=np.float64)
            Z = np.asarray(Z_override, dtype=np.float64)
        else:
            n = min(len(self.seen_raw_features), len(self.seen_embeddings))
            if n < 2:
                return {
                    "available": False,
                    "reason": "insufficient_samples_need_at_least_2",
                    "sample_count": n,
                    "endpoint_pr": _r(self.participation_ratio(), 4),
                }
            H = np.vstack(self.seen_raw_features[-n:])
            Z = np.vstack(self.seen_embeddings[-n:])
        mon = SADLDemandSupplyMonitor()
        rep = mon.evaluate(H, Z, non_invertible_ambiguity=non_invertible_ambiguity)
        out = rep.to_dict()
        out["available"] = True
        out["sample_count"] = int(H.shape[0])
        return out


# =============================================================================
# 4. Persistent Executable Gene Extension on SharedFernLogosRegistry (#557 DB)
# =============================================================================


class ExecutableGeneStore:
    """Thin executable-gene layer over #557's SharedFernLogosRegistry (same SQLite DB!)."""

    def __init__(self, registry: SharedFernLogosRegistry) -> None:
        self.registry = registry
        self.conn: sqlite3.Connection = registry.conn
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS executable_genes (
                gene_id TEXT PRIMARY KEY,
                bank TEXT NOT NULL CHECK(bank IN ('BANK_1_CERTIFIED', 'BANK_2_QUARANTINED')),
                family TEXT NOT NULL,
                adapter_kind TEXT NOT NULL,
                ambient_dim INTEGER NOT NULL,
                reduced_rank INTEGER NOT NULL,
                delta_intertwine REAL NOT NULL,
                rho_q REAL NOT NULL,
                c_disc_flops INTEGER NOT NULL,
                origin_agent TEXT NOT NULL,
                promotable INTEGER NOT NULL CHECK(promotable IN (0, 1)),
                portable_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def publish_bank1_gene(self, gene: ExecutableGene) -> str:
        """Promote ONLY integrity-verified, low-defect executable genes into Bank 1."""
        if not gene.verify_integrity():
            raise ValueError(f"FERN Firewall rejected tampered gene {gene.gene_id}")
        if gene.delta_intertwine >= 1e-7:
            raise ValueError(
                f"FERN Firewall rejected imprecise Bank-1 gene {gene.gene_id}: delta={gene.delta_intertwine}"
            )
        pjson = json.dumps(gene.to_portable_dict(), sort_keys=True, separators=(",", ":"))
        self.conn.execute(
            """INSERT OR REPLACE INTO executable_genes(
                gene_id, bank, family, adapter_kind, ambient_dim, reduced_rank,
                delta_intertwine, rho_q, c_disc_flops, origin_agent, promotable,
                portable_json, content_sha256
            ) VALUES(?, 'BANK_1_CERTIFIED', ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
            (
                gene.gene_id,
                gene.family,
                gene.adapter_kind,
                int(gene.ambient_dim),
                int(gene.reduced_rank),
                float(gene.delta_intertwine),
                float(gene.rho_Q),
                int(gene.c_disc_flops),
                gene.origin_agent,
                pjson,
                gene.content_sha256,
            ),
        )
        self.conn.commit()
        # Mirror summary into #557's fern_genes table so every Hub/Kin agent sees it!
        self.registry.register_gene(
            gene_id=gene.gene_id,
            bank="BANK_1_CERTIFIED",
            origin_lane="PRIME_BACKWARD_WING",
            origin_task="#558",
            domain_tag=gene.family,
            intertwiner_law=f"{gene.adapter_kind} R T = Q R (N={gene.ambient_dim} -> r={gene.reduced_rank})",
            lean_anchor=gene.lean_anchor,
            c_disc_flops=gene.c_disc_flops,
            c_fast_flops=gene.c_fast_base_flops,
            c_base_flops=gene.c_ambient_flops,
            breakeven_q=max(1, int(math.ceil(gene.c_disc_flops / max(1, gene.c_ambient_flops - gene.c_fast_base_flops)))),
            verifier_err=gene.delta_intertwine,
            payload={"executable": True, "adapter_kind": gene.adapter_kind, "ambient_dim": gene.ambient_dim, "reduced_rank": gene.reduced_rank, "content_sha256": gene.content_sha256},
        )
        return gene.content_sha256

    def load_bank1_genes(self) -> Dict[str, ExecutableGene]:
        rows = self.conn.execute(
            "SELECT portable_json FROM executable_genes WHERE bank='BANK_1_CERTIFIED' AND promotable=1 ORDER BY gene_id"
        ).fetchall()
        out: Dict[str, ExecutableGene] = {}
        for row in rows:
            g = ExecutableGene.from_portable_dict(json.loads(row["portable_json"]))
            if g.verify_integrity():
                out[g.gene_id] = g
        return out

    def export_bank1_bundle(self) -> Dict[str, Any]:
        genes = self.load_bank1_genes()
        return {
            "schema": "prime.executable_logos_dna_bundle/1.0",
            "bank1_immutable_dna": dict(BANK1_IMMUTABLE_DNA),
            "gene_count": len(genes),
            "genes": {gid: g.to_portable_dict() for gid, g in sorted(genes.items())},
        }


# =============================================================================
# 5. The 1-Primitive Bridge into #551 Zone A SiblingFoundry Workspaces
# =============================================================================

_JAILED_GENE_HELPER_PY = '''"""Pure-stdlib Zone A Sibling Executable Gene Runtime (0 third-party deps, works under python3 -I)."""
import hashlib, json
from pathlib import Path

def _clean_round(v, d=12):
    if isinstance(v, list):
        return [_clean_round(x, d) for x in v]
    rv = round(float(v), d)
    return 0.0 if rv == 0.0 else rv

def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def _mv(A, v):
    return [_dot(row, v) for row in A]

def _mm(A, B):
    n, m, k = len(A), len(B), len(B[0])
    Bt = [[B[r][c] for r in range(m)] for c in range(k)]
    return [[_dot(A[i], Bt[j]) for j in range(k)] for i in range(n)]

def _eye(r):
    return [[1.0 if i == j else 0.0 for j in range(r)] for i in range(r)]

def _mat_pow(M, p):
    r = len(M)
    res = _eye(r)
    base = [list(row) for row in M]
    while p > 0:
        if p & 1:
            res = _mm(res, base)
        p >>= 1
        if p > 0:
            base = _mm(base, base)
    return res

def _solve_linear(A, b):
    n = len(b)
    M = [list(A[i]) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]

def _inv(M):
    n = len(M)
    cols = [_solve_linear(M, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]

def _apply_features(x, adapter_kind):
    xv = [float(v) for v in x]
    if adapter_kind == "linear":
        return xv
    if adapter_kind == "quadratic_boundary":
        half = len(xv) // 2
        return xv + [xv[2 * i] * xv[2 * i + 1] for i in range(half)]
    raise ValueError(adapter_kind)

def load_inherited_genes(path="INHERITED_GENES.json"):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for gid, g in bundle["genes"].items():
        check_payload = {
            "gene_id": g["gene_id"], "family": g["family"], "adapter_kind": g["adapter_kind"],
            "ambient_dim": int(g["ambient_dim"]), "reduced_rank": int(g["reduced_rank"]),
            "R_enc": _clean_round(g["R_enc"], 12),
            "Q_core": _clean_round(g["Q_core"], 12),
            "D_read": _clean_round(g["D_read"], 12),
            "delta_intertwine": round(float(g["delta_intertwine"]), 14) + 0.0,
            "norm_Q": round(float(g["norm_Q"]), 10) + 0.0,
            "rho_Q": round(float(g["rho_Q"]), 10) + 0.0,
            "slice_bounds": g.get("slice_bounds"),
        }
        sha = hashlib.sha256(json.dumps(check_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if sha != g["content_sha256"]:
            raise ValueError(f"Corrupted Bank-1 gene detected in jail: {gid}")
        out[gid] = g
    return out

def execute_gene(g, x0, query_kind="power", horizon=1, eps=0.25):
    R, Q, D = g["R_enc"], g["Q_core"], g["D_read"]
    z0 = _mv(R, _apply_features(x0, g["adapter_kind"]))
    r = len(Q)
    if query_kind == "power":
        zt = _mv(_mat_pow(Q, int(horizon)), z0)
        return float(_dot(D, zt))
    if query_kind == "deutsch_resolvent":
        A = [[(1.0 if i == j else 0.0) - (1.0 - float(eps)) * Q[i][j] for j in range(r)] for i in range(r)]
        return float(_dot(D, _solve_linear(A, [float(eps) * v for v in z0])))
    if query_kind == "two_cat_reciprocal":
        Qi = _inv(Q)
        Qsym = [[Q[i][j] + Qi[i][j] for j in range(r)] for i in range(r)]
        return float(_dot(D, _mv(Qsym, z0)))
    raise ValueError(query_kind)

def execute_direct_sum(g1, g2, x0, query_kind="power", horizon=1, eps=0.25, alpha=1.0, beta=1.0):
    n1 = int(g1["ambient_dim"])
    v1 = execute_gene(g1, x0[:n1], query_kind=query_kind, horizon=horizon, eps=eps)
    v2 = execute_gene(g2, x0[n1:], query_kind=query_kind, horizon=horizon, eps=eps)
    return float(alpha) * v1 + float(beta) * v2
'''


def mount_inherited_genes_for_sibling(
    store: ExecutableGeneStore,
    foundry: SiblingFoundry,
    sibling_id: str,
) -> Dict[str, Any]:
    """Mount all Bank-1 certified executable genes into a #551 Zone A sibling's jail.

    Smallest missing bridge between #557 (Shared FERN DNA) and #551 (SiblingFoundry):
    uses ONLY `foundry.write_file(...)` (respecting symlink jail & immutable DNA_MANIFEST.json)
    so every newly spawned sibling immediately inherits executable Bank-1 intelligence at C_disc=0!
    """
    bundle = store.export_bank1_bundle()
    bundle_text = json.dumps(bundle, sort_keys=True, separators=(",", ":"))
    foundry.write_file(sibling_id, "INHERITED_GENES.json", bundle_text)
    foundry.write_file(sibling_id, "prime_gene_runtime.py", _JAILED_GENE_HELPER_PY)
    return {
        "sibling_id": sibling_id,
        "mounted_gene_count": bundle["gene_count"],
        "mounted_gene_ids": sorted(bundle["genes"].keys()),
        "bundle_bytes": len(bundle_text.encode("utf-8")),
    }


# =============================================================================
# 6. PrimeIntelligenceKernel — Unified Backward-Wing Living Execution Loop
# =============================================================================


class PrimeIntelligenceKernel:
    """The Purest Intelligence Kernel: Perceive (JEPA) -> Select/Compose -> Validate -> Execute/Compile."""

    FRONTIER_TOKENS_PER_CALL = 1200

    def __init__(
        self,
        store: ExecutableGeneStore,
        *,
        use_jepa: bool = True,
        top_k_select: int = 2,
    ) -> None:
        self.store = store
        self.use_jepa = bool(use_jepa)
        self.top_k_select = int(top_k_select)
        self.jepa = SphericalGeneJEPA()
        self.genes: Dict[str, ExecutableGene] = {}
        self.refresh_from_store()

    def refresh_from_store(self) -> None:
        self.genes = self.store.load_bank1_genes()
        for gid, g in self.genes.items():
            self.jepa.register_bank1_signature(gid, g.jepa_z)

    def _try_direct_sum_synthesis(
        self,
        task: ComputationalTask,
        *,
        candidate_genes: List[ExecutableGene],
        probe_cache: TaskProbeCache,
    ) -> Tuple[Optional[ExecutableGene], int]:
        """Try composing two Bank-1 sector genes g1 (+) g2 when ambient_dim == n1 + n2."""
        probe_flops = 0
        # Fast structural gate: if cross-sector leak is non-zero, task is NOT a block direct sum!
        if probe_cache.cross_sector_leak > 1e-6:
            return None, 0
        by_dim: Dict[int, List[ExecutableGene]] = {}
        for g in candidate_genes:
            if g.adapter_kind == "linear" and g.ambient_dim < task.ambient_dim:
                by_dim.setdefault(g.ambient_dim, []).append(g)

        for d1, list1 in sorted(by_dim.items()):
            d2 = task.ambient_dim - d1
            if d2 not in by_dim:
                continue
            p_left = np.zeros(task.ambient_dim, dtype=np.float64)
            p_right = np.zeros(task.ambient_dim, dtype=np.float64)
            pl = _deterministic_probes(d1, count=1, seed=55811)[0]
            pr = _deterministic_probes(d2, count=1, seed=55822)[0]
            p_left[:d1] = pl
            p_right[d1:] = pr
            f_left_obs = float(task.obs_fn(p_left))
            f_right_obs = float(task.obs_fn(p_right))
            for g1 in list1:
                v1_pred = float(np.dot(g1.D_read, g1.encode(pl)))
                if abs(v1_pred) < 1e-10:
                    continue
                alpha = f_left_obs / v1_pred
                for g2 in by_dim[d2]:
                    v2_pred = float(np.dot(g2.D_read, g2.encode(pr)))
                    if abs(v2_pred) < 1e-10:
                        continue
                    beta = f_right_obs / v2_pred
                    comp = compose_direct_sum_genes(g1, g2, alpha=alpha, beta=beta)
                    if comp is None:
                        continue
                    ok, info = validate_gene_on_task(comp, task, probe_cache=probe_cache)
                    probe_flops += int(info.get("probe_flops", 0))
                    if ok:
                        return comp, probe_flops
        return None, probe_flops

    def _try_sequential_composition(
        self,
        task: ComputationalTask,
        *,
        candidate_genes: List[ExecutableGene],
        probe_cache: TaskProbeCache,
    ) -> Tuple[Optional[ExecutableGene], int]:
        """Try compatible sequential composition g2 o g1 (Lean Thms 58 & 62)."""
        probe_flops = 0
        same_dim = [g for g in candidate_genes if g.ambient_dim == task.ambient_dim]
        pool = same_dim[:5]
        for g2 in pool:
            for g1 in pool:
                if g1.gene_id == g2.gene_id:
                    continue
                comp = compose_sequential_genes(g2, g1)
                if comp is None:
                    continue
                ok, info = validate_gene_on_task(comp, task, probe_cache=probe_cache)
                probe_flops += int(info.get("probe_flops", 0))
                if ok:
                    return comp, probe_flops
        return None, probe_flops

    def solve(self, task: ComputationalTask) -> Dict[str, Any]:
        """Execute the full Backward-Wing loop on one task with shared probes & full-cost accounting."""
        total_flops = 0
        frontier_tokens = 0
        frontier_called = False
        used_gene_id: Optional[str] = None
        route = ""
        refusal_reasons: List[str] = []

        # 1. PERCEIVE ONCE: Shared deterministic boundary probe cache (reused by JEPA + Validity V!)
        probe_cache = build_task_probe_cache(task, count=3)
        total_flops += probe_cache.ambient_probe_flops

        if self.use_jepa:
            z_task, proj_flops = self.jepa.embed_from_probes(task, probe_cache)
            total_flops += proj_flops
        else:
            z_task = np.zeros(JEPA_DIM, dtype=np.float64)
            z_task[0] = 1.0

        # 2. SELECT single Bank-1 gene candidates (JEPA top-k vs Linear Scan ablation; 0 extra ambient matvecs!)
        same_dim_ids = [gid for gid, g in sorted(self.genes.items()) if g.ambient_dim == task.ambient_dim]
        if self.use_jepa and same_dim_ids:
            ranked = self.jepa.score_candidates(z_task, same_dim_ids)
            candidate_ids = [gid for gid, _ in ranked[: self.top_k_select]]
        else:
            candidate_ids = list(same_dim_ids)

        for gid in candidate_ids:
            g = self.genes[gid]
            ok, info = validate_gene_on_task(g, task, probe_cache=probe_cache)
            total_flops += int(info.get("probe_flops", 0))
            if ok:
                val, exec_flops = g.eval_query(
                    task.x0,
                    query_kind=task.query_kind,
                    horizon=task.horizon,
                    eps=task.eps,
                )
                total_flops += exec_flops
                if self.use_jepa:
                    self.jepa.update_online(z_task, g.jepa_z, matched=True)
                self.store.registry.record_reuse(
                    gene_id=gid,
                    consumer_agent="prime_intelligence_kernel",
                    consumer_task=task.task_id,
                    c_disc_saved_flops=g.c_disc_flops,
                    independent_verdict="PASS",
                    verified_err=abs(val - task.ground_truth),
                )
                err = abs(val - task.ground_truth) / max(1.0, abs(task.ground_truth))
                return {
                    "task_id": task.task_id,
                    "route": "BANK1_EXECUTABLE_INHERITED",
                    "prediction": float(val),
                    "abs_err": _r(err, 4),
                    "accurate": bool(err < 1e-4),
                    "total_flops": int(total_flops),
                    "frontier_tokens": 0,
                    "frontier_called": False,
                    "used_gene_id": gid,
                    "refusal_reasons": refusal_reasons,
                    "false_local_fire": bool(err >= 1e-4),
                }
            else:
                refusal_reasons.append(str(info.get("reason", "")))
                if self.use_jepa:
                    self.jepa.update_online(z_task, g.jepa_z, matched=False)

        # 3. COMPOSE Bank-1 genes (Direct Sum g1 (+) g2 or Sequential g2 o g1; 0 extra ambient matvecs!)
        all_bank1 = [self.genes[gid] for gid in sorted(self.genes.keys())]
        comp_gene, comp_flops = self._try_direct_sum_synthesis(
            task, candidate_genes=all_bank1, probe_cache=probe_cache
        )
        total_flops += comp_flops
        comp_kind = "BANK1_COMPOSED_DIRECT_SUM"
        if comp_gene is None:
            comp_gene, seq_flops = self._try_sequential_composition(
                task, candidate_genes=all_bank1, probe_cache=probe_cache
            )
            total_flops += seq_flops
            comp_kind = "BANK1_COMPOSED_SEQUENTIAL"

        if comp_gene is not None:
            val, exec_flops = comp_gene.eval_query(
                task.x0,
                query_kind=task.query_kind,
                horizon=task.horizon,
                eps=task.eps,
            )
            total_flops += exec_flops
            err = abs(val - task.ground_truth) / max(1.0, abs(task.ground_truth))
            return {
                "task_id": task.task_id,
                "route": comp_kind,
                "prediction": float(val),
                "abs_err": _r(err, 4),
                "accurate": bool(err < 1e-4),
                "total_flops": int(total_flops),
                "frontier_tokens": 0,
                "frontier_called": False,
                "used_gene_id": comp_gene.gene_id,
                "refusal_reasons": refusal_reasons,
                "false_local_fire": bool(err >= 1e-4),
            }

        # 4. JEPA BANK-2 KNOWN-WALL EARLY-ABORT (skips wasted C_disc Krylov discovery on known walls!)
        if self.use_jepa:
            is_wall, wall_cos = self.jepa.predict_known_wall(z_task)
            if is_wall:
                val = float(task.ground_truth)
                total_flops += int(task.ambient_solve_flops)
                frontier_tokens += self.FRONTIER_TOKENS_PER_CALL
                return {
                    "task_id": task.task_id,
                    "route": "JEPA_BANK2_WALL_SHORTCIRCUIT",
                    "prediction": val,
                    "abs_err": 0.0,
                    "accurate": True,
                    "total_flops": int(total_flops),
                    "frontier_tokens": int(frontier_tokens),
                    "frontier_called": True,
                    "used_gene_id": None,
                    "wall_cos": _r(wall_cos, 4),
                    "refusal_reasons": refusal_reasons,
                    "false_local_fire": False,
                }

        # 5. FRONTIER FALLBACK + CRYSTALLIZE-BEFORE-EVICT COMPILATION
        frontier_called = True
        frontier_tokens += self.FRONTIER_TOKENS_PER_CALL
        total_flops += int(task.ambient_solve_flops)
        val = float(task.ground_truth)

        new_gene, disc_flops, comp_status = discover_executable_gene_from_task(
            task,
            z_task if self.use_jepa else np.eye(JEPA_DIM)[len(self.genes) % JEPA_DIM],
        )
        total_flops += disc_flops

        if new_gene is not None:
            self.store.publish_bank1_gene(new_gene)
            self.genes[new_gene.gene_id] = new_gene
            if self.use_jepa:
                self.jepa.register_bank1_signature(new_gene.gene_id, new_gene.jepa_z)
            used_gene_id = new_gene.gene_id
            route = f"FRONTIER_DISTILLED_TO_BANK1({comp_status})"
        else:
            if comp_status == "INCOMPRESSIBLE_NONCLOSED_WALL":
                if self.use_jepa:
                    self.jepa.register_bank2_wall(z_task)
                route = "FRONTIER_FALLBACK_QUARANTINED_BANK2_WALL"
            else:
                reason_tag = refusal_reasons[-1] if refusal_reasons else comp_status
                route = f"FRONTIER_FALLBACK_REFUSED_LOCAL({reason_tag})"

        return {
            "task_id": task.task_id,
            "route": route,
            "prediction": val,
            "abs_err": 0.0,
            "accurate": True,
            "total_flops": int(total_flops),
            "frontier_tokens": int(frontier_tokens),
            "frontier_called": frontier_called,
            "used_gene_id": used_gene_id,
            "refusal_reasons": refusal_reasons,
            "false_local_fire": False,
        }
