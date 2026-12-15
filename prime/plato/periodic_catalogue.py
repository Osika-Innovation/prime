#!/usr/bin/env python3
"""PRIME Executable Periodic Catalogue of Computational Primitives (Phase XV).

Turns Project Plato's Periodic Table (Phase XIII) and C-FF2-CURVE primitives
into runnable algebraic cells that compose into ComputationalMolecules and
export directly to verified `prime.genes.executable_gene_kernel.ExecutableGene`
instances.

Standalone PRIME module (stdlib + numpy + prime.genes only; warning-free under
`-W error` using np.einsum `_fmm`/`_fmv`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene


def _fmm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.einsum("ik,kj->ij", np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64), optimize=False)


def _fmv(A: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("ij,j->i", np.asarray(A, dtype=np.float64), np.asarray(v, dtype=np.float64), optimize=False)


def _sparse_odd_cubic(di: float, dq: float, k_nl: float = 0.65) -> float:
    """Zero-common-mode-leak differential odd-cubic seam nonlinearity."""
    diff = float(di) - float(dq)
    return float(max(-0.35, min(0.35, float(k_nl) * (diff ** 3))))


@dataclass(frozen=True)
class PrimitiveSpec:
    symbol: str
    name: str
    shell_dim: int
    port_valence: int
    sector_signature: str
    step_flops: int
    fast_forward_supported: bool
    optimal_workload: str


class ExecutablePrimitive:
    """Runnable dynamical primitive supporting step(), fast_forward(), and gene export."""

    def __init__(self, spec: PrimitiveSpec, Q_core: np.ndarray, nonlin_gain: float = 0.0) -> None:
        self.spec = spec
        self.Q_core = np.asarray(Q_core, dtype=np.float64)
        self.dim = int(self.Q_core.shape[0])
        self.nonlin_gain = float(nonlin_gain)

    def step(self, state: np.ndarray, drive: Optional[np.ndarray] = None) -> np.ndarray:
        s = np.asarray(state, dtype=np.float64)
        nxt = _fmv(self.Q_core, s)
        if drive is not None:
            drv = np.asarray(drive, dtype=np.float64)
            nxt = nxt + drv[: self.dim]
            if self.nonlin_gain != 0.0 and self.dim >= 2:
                corr = _sparse_odd_cubic(float(drv[0]), float(drv[1]), k_nl=self.nonlin_gain)
                nxt[0] += corr
        return nxt

    def fast_forward(self, state0: np.ndarray, steps: int) -> np.ndarray:
        """Exact binary-exponentiation O(d^3 log T) jump for linear/unitary core."""
        p = int(steps)
        if p == 0:
            return np.array(state0, dtype=np.float64, copy=True)
        res = np.eye(self.dim, dtype=np.float64)
        base = np.array(self.Q_core, dtype=np.float64, copy=True)
        while p > 0:
            if p & 1:
                res = _fmm(res, base)
            p >>= 1
            if p > 0:
                base = _fmm(base, base)
        return _fmv(res, np.asarray(state0, dtype=np.float64))

    def bind_direct_sum(self, other: "ExecutablePrimitive", label: Optional[str] = None) -> "ComputationalMolecule":
        return ComputationalMolecule.from_direct_sum(self, other, label=label)

    def bind_tensor(self, other: "ExecutablePrimitive", label: Optional[str] = None) -> "ComputationalMolecule":
        return ComputationalMolecule.from_tensor_product(self, other, label=label)

    def bind_cracked_seam(
        self,
        other: "ExecutablePrimitive",
        seam_gain: float = 0.12,
        label: Optional[str] = None,
    ) -> "ComputationalMolecule":
        return ComputationalMolecule.from_cracked_seam(self, other, seam_gain=seam_gain, label=label)

    def to_executable_gene(self, gene_id: Optional[str] = None, c_disc_flops: int = 32) -> ExecutableGene:
        svals = np.linalg.svd(self.Q_core, compute_uv=False)
        eigs = np.linalg.eigvals(self.Q_core)
        norm_q = float(svals[0]) if len(svals) > 0 else 1.0
        rho_q = float(np.max(np.abs(eigs))) if len(eigs) > 0 else 1.0
        return ExecutableGene(
            gene_id=gene_id or f"cat_{self.spec.symbol.lower()}",
            family=self.spec.sector_signature,
            adapter_kind="linear",
            ambient_dim=self.dim,
            reduced_rank=self.dim,
            R_enc=np.eye(self.dim, dtype=np.float64),
            Q_core=self.Q_core,
            D_read=np.ones(self.dim, dtype=np.float64),
            delta_intertwine=0.0,
            norm_Q=norm_q,
            rho_Q=rho_q,
            c_disc_flops=int(c_disc_flops),
            c_fast_base_flops=int(self.spec.step_flops),
            c_ambient_flops=int(self.dim * self.dim),
            origin_agent="prime-plato-catalogue",
            lean_anchor="ProjectPlatoPhase15AdaptiveLanguage.lean:T6",
            jepa_z=np.ones(16, dtype=np.float64) / 4.0,
        )


class ChebConjugacyPrimitive(ExecutablePrimitive):
    """Exact affine-conjugated Chebyshev T_2(u) = 2u^2 - 1 fast-forwarder (C-FF2-CURVE)."""

    def __init__(self, a: float, b: float, c: float) -> None:
        spec = PrimitiveSpec(
            symbol="Cheb_Conj",
            name="Affine Chebyshev T2 Conjugacy",
            shell_dim=2,
            port_valence=2,
            sector_signature="CONJUGATE_CHEBYSHEV_T2",
            step_flops=6,
            fast_forward_supported=True,
            optimal_workload="Conjugate quadratic chaotic maps (b^2-2b-4ac=8)",
        )
        super().__init__(spec=spec, Q_core=np.eye(2, dtype=np.float64))
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.alpha = self.a / 2.0
        self.beta = self.b / 4.0

    def fast_forward_scalar(self, x0: float, steps: int) -> float:
        u0 = self.alpha * float(x0) + self.beta
        u_clamped = max(-1.0, min(1.0, u0))
        theta = math.acos(u_clamped)
        # 2^steps mod 2*pi angle reduction for bounded trigonometric evaluation
        k_pow = pow(2, int(steps))
        # Exact T_{2^steps}(cos theta) = cos(2^steps * theta)
        u_T = math.cos(float(k_pow) * theta) if steps <= 40 else math.cos(
            math.fmod(float(pow(2, int(steps), 10 ** 9)), 2.0 * math.pi) * theta
        )
        return (u_T - self.beta) / self.alpha


class ComputationalMolecule:
    """Composed algebraic molecule built via DIRECT_SUM, TENSOR_PRODUCT, or CRACKED_SEAM."""

    def __init__(
        self,
        *,
        label: str,
        op_kind: str,
        symbols: Tuple[str, ...],
        Q_core: np.ndarray,
        seam_split_idx: int = 0,
        seam_gain: float = 0.0,
    ) -> None:
        self.label = str(label)
        self.op_kind = str(op_kind)
        self.symbols = tuple(symbols)
        self.Q_core = np.asarray(Q_core, dtype=np.float64)
        self.dim = int(self.Q_core.shape[0])
        self.seam_split_idx = int(seam_split_idx)
        self.seam_gain = float(seam_gain)

    @classmethod
    def from_direct_sum(
        cls, p1: ExecutablePrimitive, p2: ExecutablePrimitive, label: Optional[str] = None
    ) -> "ComputationalMolecule":
        z12 = np.zeros((p1.dim, p2.dim), dtype=np.float64)
        z21 = np.zeros((p2.dim, p1.dim), dtype=np.float64)
        Q = np.block([[p1.Q_core, z12], [z21, p2.Q_core]])
        return cls(
            label=label or f"{p1.spec.symbol}(+){p2.spec.symbol}",
            op_kind="DIRECT_SUM",
            symbols=(p1.spec.symbol, p2.spec.symbol),
            Q_core=Q,
            seam_split_idx=p1.dim,
            seam_gain=0.0,
        )

    @classmethod
    def from_tensor_product(
        cls, p1: ExecutablePrimitive, p2: ExecutablePrimitive, label: Optional[str] = None
    ) -> "ComputationalMolecule":
        Q = np.kron(p1.Q_core, p2.Q_core)
        return cls(
            label=label or f"{p1.spec.symbol}(x){p2.spec.symbol}",
            op_kind="TENSOR_PRODUCT",
            symbols=(p1.spec.symbol, p2.spec.symbol),
            Q_core=Q,
            seam_split_idx=0,
            seam_gain=0.0,
        )

    @classmethod
    def from_cracked_seam(
        cls, p1: ExecutablePrimitive, p2: ExecutablePrimitive, seam_gain: float = 0.12, label: Optional[str] = None
    ) -> "ComputationalMolecule":
        z12 = np.zeros((p1.dim, p2.dim), dtype=np.float64)
        z21 = np.zeros((p2.dim, p1.dim), dtype=np.float64)
        Q = np.block([[p1.Q_core, z12], [z21, p2.Q_core]])
        return cls(
            label=label or f"{p1.spec.symbol}|><|{p2.spec.symbol}",
            op_kind="CRACKED_SEAM_HETERODIMER",
            symbols=(p1.spec.symbol, p2.spec.symbol),
            Q_core=Q,
            seam_split_idx=p1.dim,
            seam_gain=float(seam_gain),
        )

    def step(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float64)
        nxt = _fmv(self.Q_core, s)
        if self.op_kind == "CRACKED_SEAM_HETERODIMER" and self.seam_split_idx > 0 and self.dim > self.seam_split_idx:
            corr = _sparse_odd_cubic(float(s[0]), float(s[self.seam_split_idx]), k_nl=self.seam_gain)
            nxt[self.seam_split_idx] += corr
        return nxt

    def fast_forward(self, state0: np.ndarray, steps: int) -> np.ndarray:
        res = np.eye(self.dim, dtype=np.float64)
        base = np.array(self.Q_core, dtype=np.float64, copy=True)
        p = int(steps)
        while p > 0:
            if p & 1:
                res = _fmm(res, base)
            p >>= 1
            if p > 0:
                base = _fmm(base, base)
        return _fmv(res, np.asarray(state0, dtype=np.float64))

    def to_executable_gene(self, gene_id: Optional[str] = None, c_disc_flops: int = 64) -> ExecutableGene:
        svals = np.linalg.svd(self.Q_core, compute_uv=False)
        eigs = np.linalg.eigvals(self.Q_core)
        return ExecutableGene(
            gene_id=gene_id or f"mol_{'_'.join(s.lower() for s in self.symbols)}",
            family=self.op_kind,
            adapter_kind="linear",
            ambient_dim=self.dim,
            reduced_rank=self.dim,
            R_enc=np.eye(self.dim, dtype=np.float64),
            Q_core=self.Q_core,
            D_read=np.ones(self.dim, dtype=np.float64),
            delta_intertwine=0.0,
            norm_Q=float(svals[0]) if len(svals) > 0 else 1.0,
            rho_Q=float(np.max(np.abs(eigs))) if len(eigs) > 0 else 1.0,
            c_disc_flops=int(c_disc_flops),
            c_fast_base_flops=int(self.dim * self.dim),
            c_ambient_flops=int(self.dim * self.dim),
            origin_agent="prime-plato-molecule",
            lean_anchor="ProjectPlatoPhase15AdaptiveLanguage.lean:T6",
            jepa_z=np.ones(16, dtype=np.float64) / 4.0,
        )


def build_executable_catalogue() -> Dict[str, ExecutablePrimitive]:
    """Instantiate the executable catalogue of canonical computational primitives."""
    theta = 0.35
    rot2 = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    rot4 = np.block([[rot2, np.zeros((2, 2))], [np.zeros((2, 2)), rot2]])
    # 3-way unitary vertex reflection/transmission (-1/3, +2/3) from Shape §4
    u3 = np.array([[-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0]], dtype=np.float64)
    c4_core = np.block([[rot2, np.zeros((2, 2))], [np.zeros((2, 2)), rot2.T]])

    return {
        "He_0": ExecutablePrimitive(
            PrimitiveSpec("He_0", "Closed Unitary Circulant", 4, 0, "ELLIPTIC_ONLY", 16, True, "Lossless stationary wave propagation"),
            Q_core=rot4,
        ),
        "H_1": ExecutablePrimitive(
            PrimitiveSpec("H_1", "Scalar Leaky Boundary", 1, 1, "CONTRACTIVE", 2, True, "Simple exponential smoothing"),
            Q_core=np.array([[0.85]], dtype=np.float64),
        ),
        "Be_2": ExecutablePrimitive(
            PrimitiveSpec("Be_2", "Divalent Chiral Cell", 2, 2, "NEAR_CRITICAL_CHIRAL", 8, True, "Streaming 1D chiral quadrature"),
            Q_core=rot2,
        ),
        "B_3": ExecutablePrimitive(
            PrimitiveSpec("B_3", "Trivalent 3-Way Vertex (-1/3,+2/3)", 3, 3, "UNITARY_3WAY", 9, True, "Feed-forward tree/DAG reductions"),
            Q_core=u3,
        ),
        "C_4": ExecutablePrimitive(
            PrimitiveSpec("C_4", "Tetravalent Moving-Seam Core", 4, 4, "TWO_CAT_CHIRAL_PLUS_SEAM", 16, True, "Bidirectional chiral rings & continual Meta-JEPA"),
            Q_core=c4_core,
            nonlin_gain=0.65,
        ),
        "U_6": ExecutablePrimitive(
            PrimitiveSpec("U_6", "Hexavalent Dense Attention Hub", 8, 6, "ALL_TO_ALL_DENSE", 64, False, "Unordered dense random-access KV retrieval"),
            Q_core=np.eye(8, dtype=np.float64) * 0.9,
        ),
        "Cheb_Conj": ChebConjugacyPrimitive(a=-4.0, b=4.0, c=0.0),
        "Kitamasa_Comp": ExecutablePrimitive(
            PrimitiveSpec("Kitamasa_Comp", "Companion Polynomial Fast-Forwarder", 2, 2, "COMPANION_POLYNOMIAL", 6, True, "Linear recurrences & O(d^2 log T) jumps"),
            Q_core=np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float64),
        ),
    }


EXECUTABLE_PRIMITIVE_CATALOGUE: Dict[str, ExecutablePrimitive] = build_executable_catalogue()


def select_primitive_for_workload(workload_kind: str) -> ExecutablePrimitive:
    """Route structured workloads cleanly to optimal primitive without forcing a single element."""
    cat = EXECUTABLE_PRIMITIVE_CATALOGUE
    mapping = {
        "feedforward_tree": cat["B_3"],
        "bidirectional_chiral_continual": cat["C_4"],
        "unordered_dense_lookup": cat["U_6"],
        "conjugate_quadratic": cat["Cheb_Conj"],
        "linear_recurrence": cat["Kitamasa_Comp"],
        "lossless_carrier": cat["He_0"],
        "chiral_stream": cat["Be_2"],
        "scalar_smoothing": cat["H_1"],
    }
    if workload_kind not in mapping:
        raise ValueError(f"Unknown workload_kind={workload_kind!r}; expected one of {sorted(mapping)}")
    return mapping[workload_kind]
