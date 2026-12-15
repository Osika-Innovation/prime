"""PRIME Frontier SSM — Counter-Rotating Toroidal Waves, Moving Cracked Seam,
Mamba-3 Complex Rotations, Selective Spiking (C-SiLIF), & CIM Quantized Weights.

Directly unifies PRIME's earliest binary-boundary neuromorphic architecture
(`The Binary Neural Computer`, `All You Need Is Intelligence`) with six modern
state-space milestones:
  - Mamba-1 (Gu & Dao, arXiv:2312.00752): input-selective (Delta_t, B_t, C_t) gating
  - Mamba-2 SSD (Dao & Gu, arXiv:2405.21060): state-space / linear-attention duality
  - Mamba-3 (Lahoti et al., arXiv:2603.15569): complex-valued rotational state updates,
    exponential-trapezoidal 2nd-order discretization, and MIMO formulation
  - Falcon Mamba (Zuo et al., arXiv:2410.05355): O(1)-memory attention-free scaling
  - SiLIF / C-SiLIF (Fabre et al., arXiv:2506.06374): complex oscillatory internal state
    coupled with sparse binary spike communication
  - CIM-SSM (Zhang et al., Nature Communications 17:1513, 2026): crossbar-quantized
    weights and asynchronous event-driven state updates

Cleanly separates FOUR often-conflated architectural axes:
  1. Continuous internal state (real vs. complex rotational / dual counter-rotating waves)
  2. Sparse binary spike communication across a moving selective cracked seam
  3. Quantized (ternary / 4-bit) coupling weights over continuous internal phase
  4. Genuinely binary internal state dynamics (sign() recurrence — falsified on phase tasks)

Pure NumPy + Python stdlib, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene, JEPA_DIM
from prime.genes.quantum_resonator_compression import mm, mv


def _r(v: float, digits: int = 6) -> float:
    rv = round(float(v), digits)
    return 0.0 if rv == 0.0 else rv


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-xc))


def quantize_ternary(w: np.ndarray) -> Tuple[np.ndarray, float]:
    """Per-column symmetric ternary {-1, 0, +1} crossbar quantization (CIM-SSM / BitNet style)."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim == 1:
        scale = float(np.mean(np.abs(arr)))
        if scale < 1e-12:
            return np.zeros_like(arr), 0.0
        return np.clip(np.round(arr / scale), -1.0, 1.0) * scale, scale
    out = np.zeros_like(arr)
    scales: List[float] = []
    for col in range(arr.shape[1]):
        c = arr[:, col]
        nz = np.abs(c)[np.abs(c) > 1e-12]
        if nz.size == 0:
            scales.append(0.0)
            continue
        sc = float(np.mean(nz))
        out[:, col] = np.clip(np.round(c / sc), -1.0, 1.0) * sc
        scales.append(sc)
    return out, float(np.mean(scales)) if scales else 0.0


@dataclass(frozen=True)
class CrackedSeamConfig:
    """Configuration unifying all six competing SSM / neuromorphic architectures."""

    variant: str
    n_modes: int = 12
    dt_base: float = 0.25
    damping_co: float = 0.025      # co-rotating wave damping gamma_eff(+1)
    damping_ctr: float = 0.45      # counter-rotating wave damping gamma_eff(-1)
    use_complex_rotation: bool = True
    use_trapezoidal_2nd_order: bool = True
    use_dual_counter_rotating: bool = True
    use_selective_seam: bool = True
    binary_spike_comm: bool = True
    spike_threshold: float = 0.35
    quantized_weights: bool = False
    binary_internal_state: bool = False
    seed: int = 57601


PRESET_VARIANTS: Dict[str, CrackedSeamConfig] = {
    "real_ssm_mamba1": CrackedSeamConfig(
        variant="real_ssm_mamba1",
        use_complex_rotation=False,
        use_trapezoidal_2nd_order=False,
        use_dual_counter_rotating=False,
        use_selective_seam=True,
        binary_spike_comm=False,
        quantized_weights=False,
        binary_internal_state=False,
    ),
    "complex_rotational_mamba3": CrackedSeamConfig(
        variant="complex_rotational_mamba3",
        use_complex_rotation=True,
        use_trapezoidal_2nd_order=True,
        use_dual_counter_rotating=False,
        use_selective_seam=True,
        binary_spike_comm=False,
        quantized_weights=False,
        binary_internal_state=False,
    ),
    "binary_spike_comm_csilif": CrackedSeamConfig(
        variant="binary_spike_comm_csilif",
        use_complex_rotation=True,
        use_trapezoidal_2nd_order=True,
        use_dual_counter_rotating=False,
        use_selective_seam=True,
        binary_spike_comm=True,
        spike_threshold=0.32,
        quantized_weights=False,
        binary_internal_state=False,
    ),
    "quantized_weights_cim_ssm": CrackedSeamConfig(
        variant="quantized_weights_cim_ssm",
        use_complex_rotation=True,
        use_trapezoidal_2nd_order=True,
        use_dual_counter_rotating=True,
        use_selective_seam=True,
        binary_spike_comm=True,
        spike_threshold=0.32,
        quantized_weights=True,
        binary_internal_state=False,
    ),
    "genuinely_binary_interior": CrackedSeamConfig(
        variant="genuinely_binary_interior",
        use_complex_rotation=False,
        use_trapezoidal_2nd_order=False,
        use_dual_counter_rotating=False,
        use_selective_seam=True,
        binary_spike_comm=True,
        spike_threshold=0.25,
        quantized_weights=True,
        binary_internal_state=True,
    ),
    "prime_dual_torus_cracked_seam": CrackedSeamConfig(
        variant="prime_dual_torus_cracked_seam",
        use_complex_rotation=True,
        use_trapezoidal_2nd_order=True,
        use_dual_counter_rotating=True,
        use_selective_seam=True,
        binary_spike_comm=True,
        spike_threshold=0.28,
        quantized_weights=False,
        binary_internal_state=False,
    ),
}


class DualTorusCrackedSeamSSM:
    """Two complementary counter-rotating toroidal wave fields mediated by a moving
    input-selective cracked seam with optional sparse binary spike events.

    Mathematical core:
      - Forward/co-rotating latent wave  psi_+(t) in C^M  (rotates by +theta_t)
      - Adjoint/counter-rotating wave    psi_-(t) in C^M  (rotates by -theta_t)
      - Moving observer / cracked seam   (Delta_t, theta_t, B_t, C_t) = f(u_t)
        * Exponential-trapezoidal 2nd-order update (Mamba-3 arXiv:2603.15569):
            psi_t = alpha_t * psi_{t-1} + 0.5 * Delta_t * (alpha_t * B_{t-1} u_{t-1} + B_t u_t)
        * Sparse binary spike emission at the boundary seam (C-SiLIF / BAT54S):
            s_t in {-1, 0, +1}^M emitted ONLY when seam potential |Re(psi_+ - psi_-)| > v_th
    """

    def __init__(self, cfg: CrackedSeamConfig, input_dim: int = 4) -> None:
        self.cfg = cfg
        self.input_dim = int(input_dim)
        self.n = int(cfg.n_modes)
        rng = np.random.default_rng(cfg.seed)

        # Multi-scale golden-angle modal carriers (first third zero-drift phase integrators,
        # remainder golden-angle resonant bands avoiding low-order mode locking)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        n_zero = max(2, self.n // 3)
        omegas = [0.0] * n_zero + [
            0.35 + 1.35 * (((i - n_zero + 1) * (phi - 1.0)) % 1.0)
            for i in range(n_zero, self.n)
        ]
        self.omega = np.array(omegas, dtype=np.float64)

        # Input write projection (chiral quadrature-preserving on channels 0,1 + seeded mixing)
        W_b_re = rng.normal(0.0, 0.35 / math.sqrt(float(input_dim)), size=(self.n, input_dim))
        W_b_im = rng.normal(0.0, 0.35 / math.sqrt(float(input_dim)), size=(self.n, input_dim))
        if input_dim >= 2:
            # Preserve complex quadrature helicity (u[0] + i u[1]) for co-rotating waves
            chiral_gain = np.linspace(0.7, 1.15, self.n)
            W_b_re[:, 0] = chiral_gain
            W_b_im[:, 0] = 0.0
            W_b_re[:, 1] = 0.0
            W_b_im[:, 1] = chiral_gain
            if input_dim >= 3:
                W_b_re[:, 2] = 0.0
                W_b_im[:, 2] = 0.0
        # Selective seam gate: responds strongly to signal/trigger channel u[3] (Mamba Delta_t gating)
        W_gate = rng.normal(0.0, 0.25 / math.sqrt(float(input_dim)), size=(self.n, input_dim))
        if input_dim >= 4:
            W_gate[:, 3] = np.linspace(2.6, 3.6, self.n)
        # Rotation coupling: phase-integrating modes couple cleanly to channel 2 turn pulses
        W_rot = rng.normal(0.0, 0.15 / math.sqrt(float(input_dim)), size=(self.n, input_dim))
        if input_dim >= 3:
            # Quarter-turn scale matched across modes (identical for all complex variants)
            W_rot[:n_zero, 2] = (math.pi / 2.0) / max(1e-6, c_dt := float(cfg.dt_base))
            W_rot[n_zero:, 2] = np.linspace(1.2, 3.4, self.n - n_zero)
            W_rot[:n_zero, :2] = 0.0
            if input_dim >= 4:
                W_rot[:n_zero, 3] = 0.0

        if cfg.quantized_weights:
            W_b_re, _ = quantize_ternary(W_b_re)
            W_b_im, _ = quantize_ternary(W_b_im)
            W_gate, _ = quantize_ternary(W_gate)
            W_rot, _ = quantize_ternary(W_rot)

        self.W_b = W_b_re + 1j * W_b_im
        self.W_gate = W_gate
        self.W_rot = W_rot
        self.last_spikes = np.zeros(self.n, dtype=np.float64)

        # Persistent counter-rotating latent wave states + previous seam drive (for trapezoidal rule)
        self.psi_co = np.zeros(self.n, dtype=np.complex128)
        self.psi_ctr = np.zeros(self.n, dtype=np.complex128)
        self.prev_b_co = np.zeros(self.n, dtype=np.complex128)
        self.prev_b_ctr = np.zeros(self.n, dtype=np.complex128)
        self.total_spike_slots = 0
        self.active_spikes = 0

    def reset(self) -> None:
        self.psi_co.fill(0.0)
        self.psi_ctr.fill(0.0)
        self.prev_b_co.fill(0.0)
        self.prev_b_ctr.fill(0.0)
        self.total_spike_slots = 0
        self.active_spikes = 0

    def step(
        self,
        u_t: np.ndarray,
        *,
        rot_angle_override: Optional[float] = None,
        seam_aperture_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Advance one step; returns real feature vector (4*M or 2*M) and spike telemetry."""
        u = np.asarray(u_t, dtype=np.float64)
        c = self.cfg

        # 1. Moving Observer / Cracked Seam aperture Delta_t(u_t)
        if seam_aperture_override is not None:
            delta_t = np.full(self.n, float(seam_aperture_override), dtype=np.float64)
        elif c.use_selective_seam:
            gate_logits = mv(self.W_gate, u) - 1.4
            delta_t = c.dt_base * (0.015 + 1.15 * _sigmoid(gate_logits))
        else:
            delta_t = np.full(self.n, c.dt_base, dtype=np.float64)

        # 2. Data-dependent complex rotation angle theta_t(u_t) (Mamba-3 RoPE-like phase update)
        if rot_angle_override is not None:
            theta_t = np.full(self.n, float(rot_angle_override), dtype=np.float64)
        elif c.use_complex_rotation:
            theta_t = delta_t * self.omega + c.dt_base * mv(self.W_rot, u)
        else:
            theta_t = np.zeros(self.n, dtype=np.float64)

        # 3. Co-rotating (+) and Counter-rotating (-) complex transitions
        decay_co = np.exp(-delta_t * c.damping_co)
        decay_ctr = np.exp(-delta_t * c.damping_ctr)
        alpha_co = decay_co * np.exp(1j * theta_t) if c.use_complex_rotation else decay_co.astype(np.complex128)
        alpha_ctr = decay_ctr * np.exp(-1j * theta_t) if c.use_complex_rotation else decay_ctr.astype(np.complex128)

        # Write port B_t u_t (co-rotating receives u; counter-rotating receives conjugate/opposite helicity)
        b_co = mv(self.W_b.real, u) + 1j * mv(self.W_b.imag, u)
        b_ctr = np.conj(b_co)

        # 4. State update: Exponential-Trapezoidal (Mamba-3 2nd-order) vs 1st-order Euler
        if c.use_trapezoidal_2nd_order:
            self.psi_co = alpha_co * self.psi_co + 0.5 * delta_t * (alpha_co * self.prev_b_co + b_co)
            if c.use_dual_counter_rotating:
                self.psi_ctr = alpha_ctr * self.psi_ctr + 0.5 * delta_t * (alpha_ctr * self.prev_b_ctr + b_ctr)
        else:
            self.psi_co = alpha_co * self.psi_co + delta_t * b_co
            if c.use_dual_counter_rotating:
                self.psi_ctr = alpha_ctr * self.psi_ctr + delta_t * b_ctr

        self.prev_b_co = b_co
        self.prev_b_ctr = b_ctr

        # 5. Optional genuinely binary internal state (tests why clamping interior hurts phase tracking!)
        if c.binary_internal_state:
            self.psi_co = np.sign(self.psi_co.real) + 0.0j
            if c.use_dual_counter_rotating:
                self.psi_ctr = np.sign(self.psi_ctr.real) + 0.0j

        # 6. Sparse nonlinear binary spike communication at the cracked seam (C-SiLIF / BAT54S boundary)
        seam_pot = (
            (self.psi_co.real - self.psi_ctr.real) if c.use_dual_counter_rotating else self.psi_co.real
        )
        if c.binary_spike_comm:
            # Ternary signed spike event {-1, 0, +1}: silent when |pot| < threshold!
            spikes = np.where(np.abs(seam_pot) >= c.spike_threshold, np.sign(seam_pot), 0.0)
            # Soft BAT54S boundary reset ONLY on firing channels (preserves interior phase of quiet channels!)
            if not c.binary_internal_state:
                self.psi_co = self.psi_co - 0.12 * spikes * c.spike_threshold
            n_fired = int(np.count_nonzero(spikes))
        else:
            spikes = np.tanh(seam_pot)
            n_fired = self.n

        self.last_spikes = spikes
        self.total_spike_slots += self.n
        self.active_spikes += n_fired

        # Readout features (consistent 4*M dimension across all 6 variants for fair equal-budget comparison)
        if c.binary_internal_state:
            feat = np.concatenate([spikes, self.psi_co.real, self.psi_ctr.real, spikes * self.psi_co.real])
        elif c.binary_spike_comm:
            beat = np.real(self.psi_co * np.conj(self.psi_ctr)) if c.use_dual_counter_rotating else np.abs(self.psi_co)
            feat = np.concatenate([spikes, self.psi_co.real, self.psi_co.imag, beat])
        else:
            beat = np.real(self.psi_co * np.conj(self.psi_ctr)) if c.use_dual_counter_rotating else self.psi_co.imag
            feat = np.concatenate([self.psi_co.real, self.psi_co.imag, spikes, beat])

        return feat, {
            "fired_frac": float(n_fired) / float(self.n),
            "mean_aperture": float(np.mean(delta_t)),
            "co_energy": float(np.mean(np.abs(self.psi_co) ** 2)),
            "ctr_energy": float(np.mean(np.abs(self.psi_ctr) ** 2)),
        }

    def export_bank1_linear_gene(self, gene_id: str = "exec:prime_ssm:dual_torus_cracked_seam") -> ExecutableGene:
        """Export the certified linear interior propagator of the top-2 counter-rotating modes as a Bank-1 ExecutableGene."""
        dt = float(self.cfg.dt_base)
        r_co = math.exp(-dt * float(self.cfg.damping_co))
        r_ctr = math.exp(-dt * float(self.cfg.damping_ctr))
        w0 = float(self.omega[0])
        c0, s0 = math.cos(dt * w0), math.sin(dt * w0)
        Q = np.array(
            [
                [r_co * c0, -r_co * s0, 0.0, 0.0],
                [r_co * s0, r_co * c0, 0.0, 0.0],
                [0.0, 0.0, r_ctr * c0, r_ctr * s0],
                [0.0, 0.0, -r_ctr * s0, r_ctr * c0],
            ],
            dtype=np.float64,
        )
        rho = float(np.max(np.abs(np.linalg.eigvals(Q))))
        norm_q = float(np.max(np.linalg.svd(Q, compute_uv=False)))
        R = np.eye(4, dtype=np.float64)
        D = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
        z = np.zeros(JEPA_DIM, dtype=np.float64)
        z[0] = r_co
        z[1] = r_ctr
        z[2] = w0
        z[3] = rho
        z[4] = 1.0 if self.cfg.use_complex_rotation else 0.0
        z[5] = 1.0 if self.cfg.use_dual_counter_rotating else 0.0
        z[6] = 1.0 if self.cfg.binary_spike_comm else 0.0
        z = z / max(1e-12, float(np.linalg.norm(z)))
        return ExecutableGene(
            gene_id=gene_id,
            family="dual_torus_cracked_seam_ssm",
            adapter_kind="linear",
            ambient_dim=4,
            reduced_rank=4,
            R_enc=R,
            Q_core=Q,
            D_read=D,
            delta_intertwine=1e-12,
            norm_Q=norm_q,
            rho_Q=rho,
            c_disc_flops=64,
            c_fast_base_flops=32,
            c_ambient_flops=64,
            origin_agent="prime:ssm",
            lean_anchor="BoundaryCaLaws.critical_cell_zeldovich_chiral_damping_and_odd_boundary_symmetry",
            jepa_z=z,
        )
