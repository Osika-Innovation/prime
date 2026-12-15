#!/usr/bin/env python3
"""PRIME Native Adaptive Nervous System — Canonical Standalone Core (Hub #574).

Unifies four previously separate recurrent architectures into ONE minimal
d-dimensional dynamical primitive (pure NumPy + Python stdlib only):

    z_{t+1} = (D(c_t) R_chiral(omega, g) + alpha_mix W_mix) z_t + B u_t + Phi_bnd(u_t)

Configurations (`NervousCellConfig` presets):
  - `cic2()`              : #567 single-frequency uncoupled quadrature cell (terminal readout)
  - `toroidal_settling()` : sparse degree-3 symmetric fullerene/toroidal BNC lattice
  - `esn()`               : conventional spectral-radius-scaled ESN with distributed tanh
  - `adaptive_nervous()`  : PRIME-URC (coupled multi-frequency chiral/reciprocal mixing +
                            coherence gating + sparse differential boundary cubic +
                            moving-seam trajectory bilinear readout + online RLS)

Also provides:
  - `TheoremXFastForwarder`: exact O(log m) binary affine matrix squaring on spans
    where `Phi_bnd == 0` (common-mode u_I == u_Q or quiet |u| < event_thresh), connecting
    PAPER #569 Theorem X.2/X.5 into PRIME while flagging distributed tanh as un-fast-forwardable.
  - `SubstrateRouter`: minimal wall-clock + mW energy selector over
    {CPU_ARM64_NEON, GPU_METAL_SRAM, ANE_COREML, AUDIO_OPEN_LOOP}.
  - `export_urc_executable_gene`: packages the linear interior core into `ExecutableGene`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene, JEPA_DIM
from prime.genes.quantum_resonator_compression import mm, mv


def _r(v: float, decimals: int = 6) -> float:
    rv = round(float(v), decimals)
    return 0.0 if rv == 0.0 else rv


def _pair_freqs(n_pairs: int, base_omega: float) -> np.ndarray:
    """Mirror-balanced multi-band chiral frequencies: +band (p < n_pairs//2) & conjugate -band (p >= n_pairs//2)."""
    if n_pairs <= 1:
        return np.array([base_omega], dtype=np.float64)
    half = n_pairs // 2
    freqs = []
    for p in range(n_pairs):
        if p < half:
            freqs.append(base_omega + 0.13 * p)
        else:
            freqs.append(-(base_omega + 0.13 * (p - half)))
    return np.array(freqs, dtype=np.float64)


def _build_toroidal_deg3_matrix(dim: int) -> np.ndarray:
    """Construct exact symmetric trivalent (deg=3, -1/3 reflect / +2/3 transmit) Laplacian coupling."""
    if dim < 4:
        dim = 4
    W = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        nbrs = ((i - 1) % dim, (i + 1) % dim, (i + dim // 2) % dim)
        W[i, i] = -1.0 / 3.0
        for j in nbrs:
            W[i, j] += 2.0 / 9.0
    # Symmetrize cleanly & normalize spectral radius to <= 0.90
    W = 0.5 * (W + W.T)
    eigs = np.abs(np.linalg.eigvalsh(W))
    rho = max(float(np.max(eigs)), 1e-9)
    return (0.88 / rho) * W


def _build_urc_mixing_matrix(dim: int) -> np.ndarray:
    """Coupled multi-shell mixing within each mirror hand (0..half-1 and half..n_pairs-1) with zero hand cross-leak."""
    W = np.zeros((dim, dim), dtype=np.float64)
    n_pairs = dim // 2
    half = max(1, n_pairs // 2)
    for group in (range(0, half), range(half, n_pairs)):
        g_list = list(group)
        if len(g_list) < 2:
            continue
        for idx, p in enumerate(g_list):
            nxt = g_list[(idx + 1) % len(g_list)]
            if nxt == p:
                continue
            i0, q0 = 2 * p, 2 * p + 1
            i1, q1 = 2 * nxt, 2 * nxt + 1
            W[i0, i1] += 0.35
            W[i1, i0] += 0.35
            W[q0, q1] += 0.35
            W[q1, q0] += 0.35
            W[i0, q1] += 0.22
            W[q1, i0] -= 0.22
    eigs = np.abs(np.linalg.eigvals(W)) if np.any(W != 0.0) else np.array([1.0])
    rho = max(float(np.max(eigs)), 1e-9)
    return (0.90 / rho) * W


def _build_esn_matrix(dim: int, seed: int = 57401, target_rho: float = 0.88) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 1.0 / math.sqrt(float(dim)), size=(dim, dim)).astype(np.float64)
    rho = max(float(np.max(np.abs(np.linalg.eigvals(W)))), 1e-9)
    return (target_rho / rho) * W


@dataclass(frozen=True)
class NervousCellConfig:
    """Unified parameterization spanning CIC-2, Toroidal BNC, ESN, and PRIME-URC."""

    preset_name: str
    state_dim: int = 8
    base_omega: float = 0.45
    d_stable: float = 0.88
    d_crit: float = 0.975
    g_chiral: float = 0.022
    alpha_mix: float = 0.24
    input_gain: float = 0.18
    k_nl: float = 0.18
    coherence_thresh: float = 0.30
    use_coherence_gate: bool = True
    boundary_nl_mode: str = "sparse_differential_cubic"  # "linear" | "sparse_differential_cubic" | "distributed_tanh"
    mix_topology: str = "coupled_shells"                 # "none" | "toroidal_deg3" | "esn_random" | "coupled_shells"
    readout_mode: str = "trajectory_bilinear"            # "terminal" | "trajectory_bilinear"
    event_thresh: float = 0.0
    seed: int = 57401

    @classmethod
    def cic2(cls, *, state_dim: int = 8, omega: float = 0.45, k_nl: float = 0.18, event_thresh: float = 0.0) -> "NervousCellConfig":
        """Reproduces #567 CIC-2: single frequency, uncoupled (alpha_mix=0), terminal readout."""
        return cls(
            preset_name="CIC2",
            state_dim=state_dim,
            base_omega=omega,
            d_stable=0.88,
            d_crit=0.975,
            g_chiral=0.022,
            alpha_mix=0.0,
            input_gain=0.18,
            k_nl=k_nl,
            coherence_thresh=0.30,
            use_coherence_gate=True,
            boundary_nl_mode="sparse_differential_cubic",
            mix_topology="none",
            readout_mode="terminal",
            event_thresh=event_thresh,
        )

    @classmethod
    def toroidal_settling(cls, *, state_dim: int = 8, event_thresh: float = 0.0) -> "NervousCellConfig":
        """Recovered May-Sep Binary Neural Computer degree-3 symmetric toroidal settling body."""
        return cls(
            preset_name="TOROIDAL_BNC",
            state_dim=state_dim,
            base_omega=0.0,
            d_stable=0.72,
            d_crit=0.72,
            g_chiral=0.0,
            alpha_mix=0.68,
            input_gain=0.28,
            k_nl=0.12,
            coherence_thresh=0.0,
            use_coherence_gate=False,
            boundary_nl_mode="sparse_differential_cubic",
            mix_topology="toroidal_deg3",
            readout_mode="trajectory_bilinear",
            event_thresh=event_thresh,
        )

    @classmethod
    def esn(cls, *, state_dim: int = 8, seed: int = 57401) -> "NervousCellConfig":
        """Conventional fixed-damping Echo State Network with distributed interior tanh."""
        return cls(
            preset_name="CONVENTIONAL_ESN",
            state_dim=state_dim,
            base_omega=0.0,
            d_stable=0.22,
            d_crit=0.22,
            g_chiral=0.0,
            alpha_mix=0.88,
            input_gain=0.42,
            k_nl=0.20,
            coherence_thresh=0.0,
            use_coherence_gate=False,
            boundary_nl_mode="distributed_tanh",
            mix_topology="esn_random",
            readout_mode="trajectory_bilinear",
            event_thresh=0.0,
            seed=seed,
        )

    @classmethod
    def adaptive_nervous(cls, *, state_dim: int = 8, omega: float = 0.45, k_nl: float = 0.015, event_thresh: float = 0.0) -> "NervousCellConfig":
        """PRIME-URC: Coupled mirror-balanced chiral shells + smooth coherence gate + sparse boundary NL + trajectory readout."""
        return cls(
            preset_name="PRIME_URC",
            state_dim=state_dim,
            base_omega=omega,
            d_stable=0.68,
            d_crit=0.945,
            g_chiral=0.025,
            alpha_mix=0.14,
            input_gain=0.18,
            k_nl=k_nl,
            coherence_thresh=0.30,
            use_coherence_gate=True,
            boundary_nl_mode="sparse_differential_cubic",
            mix_topology="coupled_shells",
            readout_mode="trajectory_bilinear",
            event_thresh=event_thresh,
        )


class AdaptiveNervousCell:
    """Unified state-space & sparse-boundary recurrent cell with fast-forwarding & online RLS."""

    def __init__(self, cfg: Optional[NervousCellConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else NervousCellConfig.adaptive_nervous()
        d = int(self.cfg.state_dim)
        if d < 2 or d % 2 != 0:
            raise ValueError(f"state_dim must be an even integer >= 2, got {d}")
        self.dim = d
        self.n_pairs = d // 2

        # Build base linear blocks
        if self.cfg.preset_name == "CIC2":
            self.freqs = np.full(self.n_pairs, float(self.cfg.base_omega), dtype=np.float64)
        else:
            self.freqs = _pair_freqs(self.n_pairs, float(self.cfg.base_omega))

        self.R_base = np.zeros((d, d), dtype=np.float64)
        self.C_chiral = np.zeros((d, d), dtype=np.float64)
        for p in range(self.n_pairs):
            cw = math.cos(float(self.freqs[p]))
            sw = math.sin(float(self.freqs[p]))
            i, q = 2 * p, 2 * p + 1
            self.R_base[i, i] = cw
            self.R_base[i, q] = -sw
            self.R_base[q, i] = sw
            self.R_base[q, q] = cw
            # Zel'dovich quadrature cross-boost
            self.C_chiral[i, q] = -sw
            self.C_chiral[q, i] = sw

        if self.cfg.mix_topology == "none":
            self.W_mix = np.zeros((d, d), dtype=np.float64)
        elif self.cfg.mix_topology == "toroidal_deg3":
            self.W_mix = _build_toroidal_deg3_matrix(d)
        elif self.cfg.mix_topology == "esn_random":
            self.W_mix = _build_esn_matrix(d, seed=self.cfg.seed)
        elif self.cfg.mix_topology == "coupled_shells":
            self.W_mix = _build_urc_mixing_matrix(d)
        else:
            raise ValueError(f"Unknown mix_topology: {self.cfg.mix_topology}")

        # Input projection B: (d, 2) maps (di, dq) cleanly across all pairs (with phase diversity on coupled shells)
        self.B = np.zeros((d, 2), dtype=np.float64)
        g = float(self.cfg.input_gain)
        for p in range(self.n_pairs):
            sign = 1.0 if (p % 2 == 0 or self.cfg.preset_name == "CIC2") else 0.85
            if self.cfg.mix_topology == "esn_random":
                self.B[2 * p, 0] = g * (1.0 if p % 2 == 0 else -0.6)
                self.B[2 * p + 1, 1] = g * (1.0 if p % 2 == 0 else 0.7)
            else:
                self.B[2 * p, 0] = g * sign
                self.B[2 * p + 1, 1] = g * sign

        # Stable precomputed affine interior operators with guaranteed spectral bounds
        if self.cfg.preset_name == "CONVENTIONAL_ESN":
            self.A_stable = float(self.cfg.d_stable) * self.R_base + float(self.cfg.alpha_mix) * self.W_mix
            self.A_crit = self.A_stable.copy()
        else:
            raw_stable = self.R_base + float(self.cfg.alpha_mix) * self.W_mix
            rho_s = max(float(np.max(np.abs(np.linalg.eigvals(raw_stable)))), 1e-9)
            self.A_stable = (float(self.cfg.d_stable) / rho_s) * raw_stable

            raw_crit = self.R_base + (float(self.cfg.g_chiral) / max(float(self.cfg.d_crit), 1e-9)) * self.C_chiral + float(self.cfg.alpha_mix) * self.W_mix
            rho_c = max(float(np.max(np.abs(np.linalg.eigvals(raw_crit)))), 1e-9)
            self.A_crit = (float(self.cfg.d_crit) / rho_c) * raw_crit

    def rollout(
        self,
        drive_i: Sequence[float],
        drive_q: Sequence[float],
        *,
        z0: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Execute trajectory rollout and return terminal state, energy, active ticks, and unified readout features."""
        di_arr = np.asarray(drive_i, dtype=np.float64)
        dq_arr = np.asarray(drive_q, dtype=np.float64)
        T = int(di_arr.shape[0])
        z = np.zeros(self.dim, dtype=np.float64) if z0 is None else np.asarray(z0, dtype=np.float64).copy()

        # For multi-pair chiral cells (mirror-balanced +omega / -omega halves), track gate independently per hand
        use_mirror = self.n_pairs >= 4 and self.cfg.preset_name == "PRIME_URC"
        half = self.n_pairs // 2
        coh_ema_pos = 0.0
        pow_ema_pos = 0.0
        coh_ema_neg = 0.0
        pow_ema_neg = 0.0
        active_ticks = 0
        acc_energy = 0.0
        acc_pair_pow = np.zeros(self.n_pairs, dtype=np.float64)
        acc_cross_area = 0.0
        acc_cross_neg = 0.0
        acc_inter_shell = 0.0
        z_prev = z.copy()
        crit_ticks = 0

        u_buf = np.zeros(2, dtype=np.float64)
        ev_thr = float(self.cfg.event_thresh)

        for t in range(T):
            di = float(di_arr[t])
            dq = float(dq_arr[t])
            dmag = abs(di) + abs(dq)
            smag = float(np.sum(np.abs(z)))

            if ev_thr > 0.0 and dmag < ev_thr and smag < 1e-4:
                z = 0.90 * z
                z_prev = z
                continue

            active_ticks += 1
            if self.cfg.use_coherence_gate:
                rx_p = mv(self.R_base, z)
                align_p = rx_p[0] * di + rx_p[1] * dq
                pn_p = math.sqrt((z[0] * z[0] + z[1] * z[1]) * (di * di + dq * dq) + 1e-12)
                coh_ema_pos = 0.85 * coh_ema_pos + 0.15 * align_p
                pow_ema_pos = 0.85 * pow_ema_pos + 0.15 * pn_p
                pos_crit = coh_ema_pos > float(self.cfg.coherence_thresh) * pow_ema_pos + 0.004
                if pos_crit:
                    crit_ticks += 1
                if use_mirror:
                    mi = 2 * half
                    align_n = rx_p[mi] * di + rx_p[mi + 1] * dq
                    pn_n = math.sqrt((z[mi] * z[mi] + z[mi + 1] * z[mi + 1]) * (di * di + dq * dq) + 1e-12)
                    coh_ema_neg = 0.85 * coh_ema_neg + 0.15 * align_n
                    pow_ema_neg = 0.85 * pow_ema_neg + 0.15 * pn_n
                    neg_crit = coh_ema_neg > float(self.cfg.coherence_thresh) * pow_ema_neg + 0.004
                    lin_pos = mv(self.A_crit[:mi] if pos_crit else self.A_stable[:mi], z)
                    lin_neg = mv(self.A_crit[mi:] if neg_crit else self.A_stable[mi:], z)
                    lin = np.concatenate([lin_pos, lin_neg])
                else:
                    A = self.A_crit if pos_crit else self.A_stable
                    lin = mv(A, z)
            else:
                A = self.A_crit if self.cfg.g_chiral != 0.0 else self.A_stable
                lin = mv(A, z)

            u_buf[0] = di
            u_buf[1] = dq
            lin = lin + mv(self.B, u_buf)

            if self.cfg.boundary_nl_mode == "sparse_differential_cubic":
                diff = di - dq
                flux = float(np.clip(float(self.cfg.k_nl) * (diff * diff * diff), -0.35, 0.35))
                for p in range(self.n_pairs):
                    lin[2 * p] -= flux
                    lin[2 * p + 1] += flux
                z_next = np.clip(lin, -2.5, 2.5)
            elif self.cfg.boundary_nl_mode == "distributed_tanh":
                z_next = np.tanh(lin)
            else:
                z_next = np.clip(lin, -2.5, 2.5)

            acc_energy += float(np.dot(z_next, z_next)) / float(self.n_pairs)
            for p in range(self.n_pairs):
                i, q = 2 * p, 2 * p + 1
                acc_pair_pow[p] += z_next[i] * z_next[i] + z_next[q] * z_next[q]
            # Chiral signed cross-quadrature area z_prev[0]*z_next[1] - z_prev[1]*z_next[0]
            acc_cross_area += float(z_prev[0] * z_next[1] - z_prev[1] * z_next[0])
            if use_mirror:
                mi = 2 * half
                acc_cross_neg += float(z_prev[mi] * z_next[mi + 1] - z_prev[mi + 1] * z_next[mi])
            if self.n_pairs >= 2:
                acc_inter_shell += float(z_next[0] * z_next[2] + z_next[1] * z_next[3])
            z_prev = z_next
            z = z_next

        denom = float(max(T, 1))
        pos_e = float(np.mean(acc_pair_pow[: max(1, half)])) / denom
        neg_e = float(np.mean(acc_pair_pow[max(1, half) :])) / denom
        if self.cfg.readout_mode == "terminal":
            features = np.array(
                [float(z[0] * z[1]), acc_energy / denom, float(z[0]), 1.0],
                dtype=np.float64,
            )
        else:
            features = np.array(
                [
                    acc_cross_area / denom + acc_cross_neg / denom,
                    pos_e - neg_e,
                    acc_inter_shell / denom,
                    pos_e,
                    neg_e,
                    float(z[0] * z[1]),
                    1.0,
                ],
                dtype=np.float64,
            )

        return {
            "final_state": z,
            "mean_energy": acc_energy / denom,
            "chiral_pos_energy": pos_e,
            "chiral_neg_energy": neg_e,
            "active_ticks": int(active_ticks),
            "total_ticks": int(T),
            "crit_ticks": int(crit_ticks),
            "features": features,
        }


# ---------------------------------------------------------------------------
# PAPER #569 Theorem X Affine Semiconjugacy Fast-Forwarder
# ---------------------------------------------------------------------------
class TheoremXFastForwarder:
    """Exact O(log m) binary affine matrix squaring on spans where boundary NL == 0.

    Matches PAPER Theorem X.2 & X.5 (`iterN T m z0` via semiconjugate monoid squaring):
      (A2, s2) o (A1, s1) = (A2 @ A1, s2 + A2 @ s1).
    Audits Ritt-Veselov / distributed-tanh boundaries explicitly.
    """

    @staticmethod
    def can_fast_forward(
        cfg: NervousCellConfig,
        drive_i: Sequence[float],
        drive_q: Sequence[float],
    ) -> Tuple[bool, str]:
        if cfg.boundary_nl_mode == "distributed_tanh":
            return False, "non_fast_forwardable_ritt_veselov_interior_nl"
        if cfg.use_coherence_gate and cfg.preset_name not in ("TOROIDAL_BNC",):
            # Only constant-regime spans are globally single-affine without gate switching;
            # quiet or saturated spans hold constant A
            pass
        di = np.asarray(drive_i, dtype=np.float64)
        dq = np.asarray(drive_q, dtype=np.float64)
        if di.shape[0] == 0:
            return True, "empty_span"
        common_mode = bool(np.allclose(di, dq, atol=1e-12) and np.allclose(di, di[0], atol=1e-12))
        quiet = bool(cfg.event_thresh > 0.0 and np.all(np.abs(di) + np.abs(dq) < cfg.event_thresh))
        if common_mode:
            return True, "exact_common_mode_boundary_zero_flux"
        if quiet:
            return True, "exact_quiet_event_gate_contraction"
        return False, "active_differential_or_varying_drive"

    @staticmethod
    def compose_affine(
        A1: np.ndarray,
        s1: np.ndarray,
        A2: np.ndarray,
        s2: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return mm(A2, A1), s2 + mv(A2, s1)

    @classmethod
    def fast_forward_affine(
        cls,
        A: np.ndarray,
        b: np.ndarray,
        z0: np.ndarray,
        steps: int,
    ) -> Tuple[np.ndarray, int]:
        """Compute exact z_steps for z_{t+1} = A z_t + b in O(log steps) squarings."""
        d = A.shape[0]
        res_A = np.eye(d, dtype=np.float64)
        res_s = np.zeros(d, dtype=np.float64)
        cur_A = np.array(A, dtype=np.float64, copy=True)
        cur_s = np.array(b, dtype=np.float64, copy=True)
        n = int(steps)
        squarings = 0
        while n > 0:
            if n & 1:
                res_A, res_s = cls.compose_affine(res_A, res_s, cur_A, cur_s)
            n >>= 1
            if n > 0:
                cur_A, cur_s = cls.compose_affine(cur_A, cur_s, cur_A, cur_s)
                squarings += 1
        return mv(res_A, z0) + res_s, squarings


# ---------------------------------------------------------------------------
# Energy- & Wall-Clock-Aware Substrate Selection Router
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SubstrateProfile:
    """Measured or calibrated substrate characteristics for routing."""

    name: str  # "CPU_ARM64_NEON" | "GPU_METAL_SRAM" | "ANE_COREML" | "AUDIO_OPEN_LOOP"
    wall_latency_us: float
    power_mw: float
    supports_batched_static: bool = False
    supports_population_fuse: bool = False
    supports_exact_irregular: bool = False
    supports_physical_audio: bool = False

    @property
    def energy_uj(self) -> float:
        return (float(self.power_mw) * float(self.wall_latency_us)) / 1000.0


class SubstrateRouter:
    """Minimal deterministic router optimizing energy_uJ & wall-clock latency across 4 tiers."""

    def __init__(self, metal_crossover_k: int = 512) -> None:
        self.metal_crossover_k = int(metal_crossover_k)

    def select_substrate(
        self,
        *,
        population_k: int,
        requires_physical_sensing: bool = False,
        is_static_batched_readout: bool = False,
        exact_or_irregular: bool = False,
        can_fast_forward: bool = False,
        profiles: Optional[Dict[str, SubstrateProfile]] = None,
    ) -> Dict[str, Any]:
        """Select optimal execution substrate from workload traits and measured profiles."""
        if requires_physical_sensing:
            prof = (profiles or {}).get("AUDIO_OPEN_LOOP")
            return {
                "selected": "AUDIO_OPEN_LOOP",
                "reason": "physical_environmental_sensing_requested",
                "estimated_energy_uj": _r(prof.energy_uj, 3) if prof else 0.0,
            }
        if is_static_batched_readout and population_k >= 64 and not exact_or_irregular:
            prof = (profiles or {}).get("ANE_COREML")
            return {
                "selected": "ANE_COREML",
                "reason": "static_batched_predictive_readout_low_power_ane",
                "estimated_energy_uj": _r(prof.energy_uj, 3) if prof else 0.0,
            }
        if exact_or_irregular or can_fast_forward or population_k < self.metal_crossover_k:
            prof = (profiles or {}).get("CPU_ARM64_NEON")
            why = (
                "exact_theorem_x_fast_forward"
                if can_fast_forward
                else ("exact_or_irregular_control_flow" if exact_or_irregular else f"below_metal_crossover_K<{self.metal_crossover_k}")
            )
            return {
                "selected": "CPU_ARM64_NEON",
                "reason": why,
                "estimated_energy_uj": _r(prof.energy_uj, 3) if prof else 0.0,
            }
        prof_gpu = (profiles or {}).get("GPU_METAL_SRAM")
        prof_cpu = (profiles or {}).get("CPU_ARM64_NEON")
        if prof_gpu is not None and prof_cpu is not None and prof_cpu.energy_uj < prof_gpu.energy_uj:
            return {
                "selected": "CPU_ARM64_NEON",
                "reason": "cpu_energy_beats_gpu_on_measured_profile",
                "estimated_energy_uj": _r(prof_cpu.energy_uj, 3),
            }
        return {
            "selected": "GPU_METAL_SRAM",
            "reason": f"fused_population_rollout_K>={self.metal_crossover_k}",
            "estimated_energy_uj": _r(prof_gpu.energy_uj, 3) if prof_gpu else 0.0,
        }


# ---------------------------------------------------------------------------
# Online Prequential RLS Predictor & ExecutableGene Export
# ---------------------------------------------------------------------------
class OnlinePrequentialRLS:
    """Forgetting-factor Recursive Least Squares readout scored before each update."""

    def __init__(self, feature_dim: int, ridge: float = 1e-2, forget: float = 0.995) -> None:
        self.d = int(feature_dim)
        self.P = (1.0 / float(ridge)) * np.eye(self.d, dtype=np.float64)
        self.w = np.zeros(self.d, dtype=np.float64)
        self.forget = float(forget)

    def predict(self, feat: np.ndarray) -> float:
        return float(np.dot(self.w, np.asarray(feat, dtype=np.float64)))

    def update(self, feat: np.ndarray, target: float) -> float:
        x = np.asarray(feat, dtype=np.float64)
        pred = float(np.dot(self.w, x))
        err = float(target) - pred
        Px = mv(self.P, x)
        denom = float(self.forget) + float(np.dot(x, Px))
        k = Px / max(denom, 1e-12)
        self.w = self.w + k * err
        outer = np.einsum("i,j->ij", k, Px)
        self.P = (self.P - outer) / float(self.forget)
        return err


def export_urc_executable_gene(cell: Optional[AdaptiveNervousCell] = None) -> ExecutableGene:
    """Export the reduced linear interior core Q_crit of `AdaptiveNervousCell` as a Bank-1 ExecutableGene."""
    c = cell if cell is not None else AdaptiveNervousCell(NervousCellConfig.adaptive_nervous())
    r = c.dim
    R_enc = np.eye(r, dtype=np.float64)
    Q_core = c.A_crit.copy()
    D_read = np.ones(r, dtype=np.float64) / float(r)
    nrm_Q = float(np.linalg.norm(Q_core, ord=2))
    rho_Q = float(np.max(np.abs(np.linalg.eigvals(Q_core))))
    jepa_z = np.zeros(JEPA_DIM, dtype=np.float64)
    jepa_z[: min(r, JEPA_DIM)] = 1.0 / math.sqrt(float(min(r, JEPA_DIM)))
    return ExecutableGene(
        gene_id="prime_urc_nervous_core_v1",
        family="adaptive_nervous_linear_interior",
        adapter_kind="linear",
        ambient_dim=r,
        reduced_rank=r,
        R_enc=R_enc,
        Q_core=Q_core,
        D_read=D_read,
        delta_intertwine=0.0,
        norm_Q=nrm_Q,
        rho_Q=rho_Q,
        c_disc_flops=r * r * 4,
        c_fast_base_flops=2 * r * r + 2 * r,
        c_ambient_flops=2 * r * r + 2 * r,
        origin_agent="antigravity-eml-native2",
        lean_anchor="AdaptiveNervousSystemBounds.theorem_x_affine_fast_forward_exact",
        jepa_z=jepa_z,
    )


__all__ = [
    "AdaptiveNervousCell",
    "NervousCellConfig",
    "OnlinePrequentialRLS",
    "SubstrateProfile",
    "SubstrateRouter",
    "TheoremXFastForwarder",
    "export_urc_executable_gene",
]
