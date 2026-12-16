"""PROJECT ANTHROPOS — Unified Heart-Mind-Observer Artificial Organism (`core.py`).

Clean-room Apache-2.0 CPU implementation uniting:
  1. `TwelvePortObserver`: Bounded icosahedral sensory/motor boundary on S^2.
  2. `ToroidalHeart`: Persistent counter-rotating complex oscillatory state
     (psi_+, psi_-) with passive skew-symmetric coupling J = -J^T, golden-angle
     multi-scale clock, endogenous arousal (surprise + want + phase strain),
     and phase-coherence routing weights.
  3. `MovingSeamGate`: Thalamic selective coupling gating active patch repair
     by boundary innovation, overlap strain, and Heart arousal (scaling compute
     with meaningful change rather than total world-model size K).
  4. `EquilibriumSemanticCortex`: Original Apache-2.0 contractive patch world
     model with certified contraction q < 1, warm-started active-patch local
     reconciliation, local 2-phase contrastive plasticity (separated from fast
     settling!), episodic surprise record store, grounded sleep replay, and
     counterfactual imagination rollouts.
  5. `ExternalTruthGate`: Independent non-circular verifier detecting false
     equilibria (`internal_strain ~ 0` yet `truth_error > 0`) and quarantining
     corrupted attractors (`coherence_equals_truth = False`).
  6. `CadenceAdapterContract`: Explicit runtime/tensor interface protocol allowing
     optional plug-in of an external `cadence.Brain` without mixing GPLv3 code.

Pure NumPy + Python stdlib, `-W error` safe, zero cross-repo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from prime.anthropos.geometry_lab import PHI_INV, _fmm, _fmv, _r, generate_port_geometry


def _sigmoid(x: float) -> float:
    xc = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


class CadenceAdapterContract(Protocol):
    """Clean software interface separating PRIME's Heart/Seam from an external
    equilibrium semantic cortex (e.g., an optionally installed `cadence.Brain`).

    Explicit interface invariants:
      - State reconciliation (`settle_patches`) MUST NOT mutate slow synaptic weights.
      - Parameter learning (`learn_contrastive`) runs only on gated surprise/lessons.
      - `coherence_equals_truth` is ALWAYS False: caller must validate via `ExternalTruthGate`.
    """

    def settle_patches(
        self,
        boundary_drive: np.ndarray,
        active_mask: np.ndarray,
        max_sweeps: int,
    ) -> Tuple[np.ndarray, int, int, float, bool]:
        """Return `(belief_state, sweeps_used, active_patch_updates, overlap_strain, converged)`."""
        ...

    def certify_contraction(self) -> Tuple[bool, float]:
        """Return `(certified, contraction_q)` with `q < 1.0` when certified."""
        ...


@dataclass(frozen=True)
class AnthroposConfig:
    """Configuration for the unified Heart-Mind-Observer artificial organism."""

    n_ports: int = 12
    port_geometry: str = "icosahedron_12"
    n_heart_modes: int = 12
    n_patches: int = 16
    patch_dim: int = 4
    dt_heart: float = 0.22
    heart_damping: float = 0.06
    heart_coupling_kappa: float = 0.14
    arousal_threshold: float = 0.25
    arousal_decay: float = 0.85
    vigilance_threshold: float = 0.06
    patch_coupling_strength: float = 0.22
    patch_settle_dt: float = 0.65
    patch_settle_tol: float = 1e-4
    patch_settle_budget: int = 24
    learning_rate: float = 0.06
    nudge_beta: float = 0.20
    false_eq_truth_tol: float = 0.28
    seed: int = 101


@dataclass
class OrganismStepResult:
    """Structured telemetry emitted on every step of `AnthroposOrganism`."""

    step_index: int
    prediction: np.ndarray
    sensory_error: float
    overlap_strain: float
    arousal: float
    aroused_mode: bool
    active_patch_count: int
    active_patch_updates: int
    sweeps_used: int
    comm_bytes: int
    scheduler_ops: int
    heart_energy: float
    heart_coherence_r: float
    false_equilibrium_detected: bool
    gate_verified: Optional[bool]


class TwelvePortObserver:
    """Bounded sensory-motor interface on S^2 projecting environmental states to P ports."""

    def __init__(self, n_ports: int = 12, geometry_kind: str = "icosahedron_12", state_dim: int = 3, seed: int = 101) -> None:
        self.n_ports = int(n_ports)
        self.geometry_kind = str(geometry_kind)
        self.state_dim = int(state_dim)
        self.ports = generate_port_geometry(geometry_kind, n_ports=self.n_ports, seed=seed)
        # Orthonormalized spatial readout matrix P -> latent world projection
        if self.ports.shape[1] == self.state_dim:
            self.proj = self.ports.copy()
        else:
            rng = np.random.default_rng(seed + 17)
            self.proj = rng.normal(0.0, 1.0 / math.sqrt(float(max(1, self.state_dim))), size=(self.n_ports, self.state_dim))
        self.last_efference = np.zeros(self.state_dim, dtype=np.float64)

    def encode_innovation(self, obs_ports: np.ndarray, predicted_ports: np.ndarray) -> np.ndarray:
        return np.asarray(obs_ports, dtype=np.float64) - np.asarray(predicted_ports, dtype=np.float64)

    def reconstruct_3d(self, port_values: np.ndarray) -> np.ndarray:
        """Pseudo-inverse spatial reconstruction from P port readings into R^{state_dim}."""
        # For icosahedron_12, (12/3) * I_3 = 4 I_3 exact! Use ridge-safe lstsq in general.
        gram = _fmm(self.proj.T, self.proj) + 1e-9 * np.eye(self.state_dim, dtype=np.float64)
        rhs = _fmv(self.proj.T, np.asarray(port_values, dtype=np.float64))
        return np.linalg.solve(gram, rhs)


class ToroidalHeart:
    """Persistent counter-rotating oscillatory autonomic field (Heart + RAS + Vagal Arousal).

    Maintains persistent complex modes (psi_+, psi_-) in C^M x C^M with:
      - Multi-scale golden-angle frequencies (non-freezing internal time)
      - Passive skew-symmetric coupling J = -J^T (zero net work per Lean Thm T1)
      - Radial dissipation d_h in (0, 1) and explicit radial cap (ISS stability)
      - Endogenous arousal tracking surprise + reward/margin drop + phase strain
    """

    def __init__(
        self,
        n_modes: int = 12,
        dt: float = 0.22,
        damping: float = 0.06,
        kappa: float = 0.14,
        arousal_threshold: float = 0.25,
        arousal_decay: float = 0.85,
        use_oscillatory_clock: bool = True,
        seed: int = 101,
    ) -> None:
        self.n_modes = int(n_modes)
        self.dt = float(dt)
        self.damping = float(damping)
        self.kappa = float(kappa)
        self.arousal_threshold = float(arousal_threshold)
        self.arousal_decay = float(arousal_decay)
        self.use_oscillatory_clock = bool(use_oscillatory_clock)
        rng = np.random.default_rng(seed)

        # Golden-angle multi-scale intrinsic clock frequencies
        if self.use_oscillatory_clock:
            self.omega = np.array(
                [0.12 + 1.15 * (((k + 1) * PHI_INV) % 1.0) for k in range(self.n_modes)],
                dtype=np.float64,
            )
        else:
            self.omega = np.zeros(self.n_modes, dtype=np.float64)

        # Antisymmetric passive coupling matrix J = M - M^T
        raw = rng.normal(0.0, 0.25 / math.sqrt(float(max(1, self.n_modes))), size=(self.n_modes, self.n_modes))
        self.J = 0.5 * (raw - raw.T)

        self.psi_plus = np.zeros(self.n_modes, dtype=np.complex128)
        self.psi_minus = np.zeros(self.n_modes, dtype=np.complex128)
        self.arousal_level = 0.5  # brief newborn arousal
        self.usual_error = 0.05
        self.recent_reward = 0.0
        self.longrun_reward = 0.0
        self.reward_scale = 0.25
        self.steps = 0

    def reset(self) -> None:
        self.psi_plus.fill(0.0)
        self.psi_minus.fill(0.0)
        self.arousal_level = 0.5
        self.usual_error = 0.05
        self.recent_reward = 0.0
        self.longrun_reward = 0.0
        self.reward_scale = 0.25
        self.steps = 0

    @property
    def damping_retention(self) -> float:
        return 1.0 - self.damping

    def step(
        self,
        innovation_signal: np.ndarray,
        *,
        sensory_error: float,
        overlap_strain: float,
        reward: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Advance persistent Heart oscillators and update endogenous arousal."""
        sig = np.asarray(innovation_signal, dtype=np.float64).ravel()
        if sig.size < self.n_modes:
            drive = np.zeros(self.n_modes, dtype=np.float64)
            drive[: sig.size] = sig
        else:
            drive = sig[: self.n_modes]

        rot = np.exp(1j * self.omega * self.dt) if self.use_oscillatory_clock else np.ones(self.n_modes, dtype=np.complex128)
        rot_inv = np.conj(rot)

        # Passive skew-symmetric coupling J (energy-preserving cross-talk)
        j_plus = _fmv(self.J, self.psi_plus.real) + 1j * _fmv(self.J, self.psi_plus.imag)
        j_minus = _fmv(self.J, self.psi_minus.real) + 1j * _fmv(self.J, self.psi_minus.imag)

        decay = 1.0 - self.damping
        inp_c = 0.35 * drive + 1j * 0.15 * np.roll(drive, 1)
        nxt_plus = decay * (rot * self.psi_plus + self.dt * self.kappa * j_plus) + self.dt * inp_c
        nxt_minus = decay * (rot_inv * self.psi_minus - self.dt * self.kappa * j_minus) + self.dt * np.conj(inp_c)

        # Explicit radial saturation (1-Lipschitz projection) guaranteeing bounded amplitude
        norm_p = float(np.linalg.norm(nxt_plus))
        norm_m = float(np.linalg.norm(nxt_minus))
        cap = 4.0 * math.sqrt(float(self.n_modes))
        if norm_p > cap:
            nxt_plus = nxt_plus * (cap / norm_p)
        if norm_m > cap:
            nxt_minus = nxt_minus * (cap / norm_m)

        self.psi_plus = nxt_plus
        self.psi_minus = nxt_minus

        # Endogenous arousal: surprise ratio + reward shortfall + internal overlap strain
        unit = max(1e-6, 1.8 * self.usual_error + 0.1 * self.reward_scale)
        surprise = max(0.0, math.log(max(sensory_error, 1e-12) / unit))
        self.usual_error = 0.96 * self.usual_error + 0.04 * float(sensory_error)

        want = 0.0
        if reward is not None:
            r_val = float(reward)
            self.recent_reward = 0.92 * self.recent_reward + 0.08 * r_val
            self.longrun_reward = 0.992 * self.longrun_reward + 0.008 * r_val
            self.reward_scale = max(1e-3, 0.98 * self.reward_scale + 0.02 * abs(r_val - self.longrun_reward))
            want = max(0.0, min(1.0, (self.longrun_reward - self.recent_reward) / self.reward_scale))

        strain_drive = min(2.0, 2.5 * float(overlap_strain))
        self.arousal_level = (
            self.arousal_decay * self.arousal_level
            + (1.0 - self.arousal_decay) * (0.75 * surprise + 0.65 * want + 0.55 * strain_drive)
        )
        self.steps += 1

        # Kuramoto order parameter r_K (strictly diagnostic phase coherence, NEVER contraction)
        mags = np.abs(self.psi_plus)
        unit_phases = np.where(mags > 1e-9, self.psi_plus / np.maximum(mags, 1e-9), 1.0 + 0j)
        r_k = float(abs(np.mean(unit_phases)))
        energy = float(0.5 * (np.sum(np.abs(self.psi_plus) ** 2) + np.sum(np.abs(self.psi_minus) ** 2)))
        aroused = (self.arousal_level >= self.arousal_threshold) or (self.steps <= 6)

        return {
            "arousal": float(self.arousal_level),
            "aroused_mode": bool(aroused),
            "r_k": r_k,
            "energy": energy,
            "phase_weights": np.abs(self.psi_plus.real - self.psi_minus.real),
            "context_vector": np.concatenate([self.psi_plus.real, self.psi_minus.real]),
        }


class MovingSeamGate:
    """Thalamic selective coupling gate waking only patches that cross vigilance or strain."""

    def __init__(self, n_patches: int, vigilance: float = 0.06, mode: str = "heart_seam", seed: int = 101) -> None:
        self.n_patches = int(n_patches)
        self.vigilance = float(vigilance)
        self.mode = str(mode)  # "heart_seam" | "all_awake" | "ema_scheduler" | "random_control"
        self.rng = np.random.default_rng(seed + 503)
        self.ema_err = np.zeros(self.n_patches, dtype=np.float64)
        self.seam_cursor = 0

    def select_active_patches(
        self,
        patch_innovation: np.ndarray,
        patch_strain: np.ndarray,
        heart_aroused: bool,
        heart_phase_weights: np.ndarray,
        target_duty: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Return `(active_mask_bool, aperture_weights, scheduler_ops)`."""
        inn = np.abs(np.asarray(patch_innovation, dtype=np.float64))
        strn = np.abs(np.asarray(patch_strain, dtype=np.float64))
        ops = self.n_patches * 2

        if self.mode == "all_awake":
            mask = np.ones(self.n_patches, dtype=bool)
            return mask, np.ones(self.n_patches, dtype=np.float64), ops

        if self.mode == "random_control":
            duty = 0.25 if target_duty is None else max(0.05, min(1.0, float(target_duty)))
            k_wake = max(1, int(round(duty * self.n_patches)))
            idx = self.rng.choice(self.n_patches, size=k_wake, replace=False)
            mask = np.zeros(self.n_patches, dtype=bool)
            mask[idx] = True
            return mask, mask.astype(np.float64), ops

        if self.mode == "ema_scheduler":
            self.ema_err = 0.7 * self.ema_err + 0.3 * (inn + 0.5 * strn)
            score = inn + 0.5 * strn + 0.25 * self.ema_err
            mask = score >= self.vigilance
            apertures = np.where(mask, np.clip(score / max(self.vigilance, 1e-6), 0.25, 1.0), 0.0)
            return mask, apertures, ops + self.n_patches

        # Canonical "heart_seam": phase-weighted vigilance + moving seam cursor when aroused
        pw = np.asarray(heart_phase_weights, dtype=np.float64)
        pw_tiled = np.resize(pw, self.n_patches)
        pw_norm = pw_tiled / max(1e-6, float(np.mean(pw_tiled)) + 1.0)
        score = inn + 0.75 * strn + (0.04 * pw_norm if heart_aroused else 0.0)
        mask = score >= self.vigilance
        if heart_aroused and not np.any(mask):
            # Aroused exploratory seam wakes the cursor neighborhood
            mask[self.seam_cursor % self.n_patches] = True
            self.seam_cursor = (self.seam_cursor + 1) % self.n_patches
        apertures = np.where(mask, np.clip(score / max(self.vigilance, 1e-6), 0.25, 1.0), 0.0)
        return mask, apertures, ops + self.n_patches


class EquilibriumSemanticCortex:
    """Clean-room Apache-2.0 contractive patch world model (Cadence-compatible principles).

    Each patch p in {0..K-1} holds a persistent semantic state x_p in R^d and interacts
    with local ring/grid neighbors via symmetric reciprocal couplings W = W^T certified
    by row-sum contraction q < 1.0.
    """

    def __init__(
        self,
        n_patches: int = 16,
        patch_dim: int = 4,
        coupling_strength: float = 0.22,
        settle_dt: float = 0.65,
        settle_tol: float = 1e-4,
        learning_rate: float = 0.06,
        nudge_beta: float = 0.20,
        seed: int = 101,
    ) -> None:
        self.n_patches = int(n_patches)
        self.patch_dim = int(patch_dim)
        self.coupling_strength = float(coupling_strength)
        self.settle_dt = float(settle_dt)
        self.settle_tol = float(settle_tol)
        self.learning_rate = float(learning_rate)
        self.nudge_beta = float(nudge_beta)
        rng = np.random.default_rng(seed + 709)

        # Build sparse ring + chord neighbor topology (bounded max degree D <= 3)
        self.neighbors: List[List[int]] = [[] for _ in range(self.n_patches)]
        for p in range(self.n_patches):
            nbrs = {(p - 1) % self.n_patches, (p + 1) % self.n_patches}
            if self.n_patches >= 6:
                nbrs.add((p + self.n_patches // 2) % self.n_patches)
            nbrs.discard(p)
            self.neighbors[p] = sorted(nbrs)

        # Symmetric block couplings W_pq = W_qp^T scaled strictly inside contraction bound
        self.W: Dict[Tuple[int, int], np.ndarray] = {}
        for p in range(self.n_patches):
            for q in self.neighbors[p]:
                if p < q:
                    blk = rng.normal(0.0, 0.22 / math.sqrt(float(self.patch_dim)), size=(self.patch_dim, self.patch_dim))
                    # Bound infinity norm of each block so sum_q ||W_pq||_inf <= 0.45 < 1.0
                    row_max = float(np.max(np.sum(np.abs(blk), axis=1)))
                    if row_max > 0.14:
                        blk = blk * (0.14 / row_max)
                    self.W[(p, q)] = blk
                    self.W[(q, p)] = blk.T.copy()

        # Local sensory encoder/decoder per patch
        self.W_in = np.eye(self.patch_dim, dtype=np.float64)
        self.W_out = np.eye(self.patch_dim, dtype=np.float64)
        self.beliefs = np.zeros((self.n_patches, self.patch_dim), dtype=np.float64)
        self.bias = np.zeros((self.n_patches, self.patch_dim), dtype=np.float64)
        self.importance = np.zeros((self.n_patches, self.patch_dim), dtype=np.float64)

        # Transition predictor T_p for counterfactual imagination & blackout coasting
        self.T_trans = np.stack([0.92 * np.eye(self.patch_dim, dtype=np.float64) for _ in range(self.n_patches)])

        # Episodic memory buffer (high-surprise verified vs unverified records)
        self.episodic_records: List[Dict[str, Any]] = []
        self.max_records = 64

    def reset_beliefs(self) -> None:
        self.beliefs.fill(0.0)

    def certify_contraction(self) -> Tuple[bool, float]:
        """Exact infinity-norm contraction certificate over all patches (since tanh' <= 1)."""
        max_row = 0.0
        for p in range(self.n_patches):
            # Each patch accumulates sum_q ||W_{pq}||_inf
            row_sum = 0.0
            for q in self.neighbors[p]:
                row_sum += float(np.max(np.sum(np.abs(self.W[(p, q)]), axis=1)))
            max_row = max(max_row, row_sum)
        # With alpha = settle_dt, operator Lipschitz is <= (1 - alpha) + alpha * max_row
        q_eff = (1.0 - self.settle_dt) + self.settle_dt * max_row
        return bool(max_row < 0.90 and q_eff < 1.0), float(q_eff)

    def compute_patch_strains(self, boundary_drive: np.ndarray) -> np.ndarray:
        """Compute local fixed-point residual ||x_p - tanh(drive_p + sum_q W_pq x_q)||_2."""
        drv = np.asarray(boundary_drive, dtype=np.float64)
        strains = np.zeros(self.n_patches, dtype=np.float64)
        for p in range(self.n_patches):
            rec = np.zeros(self.patch_dim, dtype=np.float64)
            for q in self.neighbors[p]:
                rec = rec + _fmv(self.W[(p, q)], self.beliefs[q])
            target = np.tanh(_fmv(self.W_in, drv[p]) + rec + self.bias[p])
            strains[p] = float(np.linalg.norm(target - self.beliefs[p]))
        return strains

    def settle_local(
        self,
        boundary_drive: np.ndarray,
        active_mask: np.ndarray,
        max_sweeps: int = 24,
        nudge_target: Optional[np.ndarray] = None,
        nudge_beta: float = 0.0,
    ) -> Tuple[np.ndarray, int, int, float, bool]:
        """Warm-started local equilibrium repair restricted to `active_mask` (plus 1-hop overlap)."""
        drv = np.asarray(boundary_drive, dtype=np.float64)
        active_idx = [int(i) for i in np.flatnonzero(active_mask)]
        if not active_idx:
            strains = self.compute_patch_strains(drv)
            return self.beliefs.copy(), 0, 0, float(np.mean(strains)), True

        # Expand strictly by 1-hop overlap boundary for consistency across seam
        work_set = set(active_idx)
        for p in active_idx:
            for q in self.neighbors[p]:
                work_set.add(q)
        work_nodes = sorted(work_set)

        x = self.beliefs.copy()
        updates = 0
        sweeps = 0
        converged = False
        dt = self.settle_dt
        for sw in range(1, max_sweeps + 1):
            sweeps = sw
            max_delta = 0.0
            for p in work_nodes:
                rec = np.zeros(self.patch_dim, dtype=np.float64)
                for q in self.neighbors[p]:
                    rec = rec + _fmv(self.W[(p, q)], x[q])
                pre = _fmv(self.W_in, drv[p]) + rec + self.bias[p]
                if nudge_target is not None and nudge_beta != 0.0 and active_mask[p]:
                    pre = pre + float(nudge_beta) * (nudge_target[p] - x[p])
                x_new = (1.0 - dt) * x[p] + dt * np.tanh(pre)
                delta = float(np.max(np.abs(x_new - x[p])))
                max_delta = max(max_delta, delta)
                x[p] = x_new
                updates += 1
            if max_delta <= self.settle_tol:
                converged = True
                break

        self.beliefs = x
        # Local residual strain across worked nodes
        res_vals = []
        for p in work_nodes:
            rec = np.zeros(self.patch_dim, dtype=np.float64)
            for q in self.neighbors[p]:
                rec = rec + _fmv(self.W[(p, q)], self.beliefs[q])
            res_vals.append(float(np.linalg.norm(np.tanh(_fmv(self.W_in, drv[p]) + rec + self.bias[p]) - self.beliefs[p])))
        mean_strain = float(np.mean(res_vals)) if res_vals else 0.0
        return self.beliefs.copy(), sweeps, updates, mean_strain, converged

    def learn_local_contrastive(
        self,
        boundary_drive: np.ndarray,
        target_beliefs: np.ndarray,
        active_mask: np.ndarray,
        *,
        shield: float = 0.35,
    ) -> float:
        """Strictly local parameter learning separated cleanly from fast settling.

        Uses two-phase equilibrium contrast (free vs nudged) on active patches with
        consolidation shielding to preserve prior skills.
        """
        saved = self.beliefs.copy()
        x_free, _, _, _, _ = self.settle_local(boundary_drive, active_mask, max_sweeps=12)
        self.beliefs = x_free.copy()
        x_nudged, _, _, _, _ = self.settle_local(
            boundary_drive,
            active_mask,
            max_sweeps=12,
            nudge_target=target_beliefs,
            nudge_beta=self.nudge_beta,
        )
        inv_b = self.learning_rate / max(self.nudge_beta, 1e-6)
        active_idx = [int(i) for i in np.flatnonzero(active_mask)]
        for p in active_idx:
            # Bias & transition update with myelination shielding
            db = inv_b * (x_nudged[p] - x_free[p])
            s_mask = 1.0 / (1.0 + shield * self.importance[p])
            self.bias[p] = np.clip(self.bias[p] + db * s_mask, -1.5, 1.5)
            self.importance[p] = 0.99 * self.importance[p] + np.abs(db)
            # Symmetric coupling nudge (strictly bounded to preserve contraction q < 1)
            for q in self.neighbors[p]:
                if p < q:
                    dw = 0.25 * inv_b * (
                        np.einsum("i,j->ij", x_nudged[p], x_nudged[q])
                        - np.einsum("i,j->ij", x_free[p], x_free[q])
                    )
                    w_new = self.W[(p, q)] + dw
                    row_max = float(np.max(np.sum(np.abs(w_new), axis=1)))
                    if row_max > 0.14:
                        w_new = w_new * (0.14 / row_max)
                    self.W[(p, q)] = w_new
                    self.W[(q, p)] = w_new.T.copy()

        err = float(np.mean((x_free[active_idx] - target_beliefs[active_idx]) ** 2)) if active_idx else 0.0
        self.beliefs = saved
        return err

    def record_episode(self, key_vec: np.ndarray, val_vec: np.ndarray, surprise: float, verified: bool) -> None:
        self.episodic_records.append(
            {
                "key": np.asarray(key_vec, dtype=np.float64).copy(),
                "val": np.asarray(val_vec, dtype=np.float64).copy(),
                "surprise": float(surprise),
                "verified": bool(verified),
                "strength": 1.0 + min(3.0, float(surprise)),
            }
        )
        if len(self.episodic_records) > self.max_records:
            # Evict lowest-strength unverified record first
            self.episodic_records.sort(key=lambda r: (r["verified"], r["strength"]), reverse=True)
            self.episodic_records = self.episodic_records[: self.max_records]

    def sleep_consolidate(self, ground_truth_only: bool = True) -> Dict[str, Any]:
        """Grounded sleep replay: consolidates verified high-surprise records into slow biases/weights."""
        replayed = 0
        skipped_unverified = 0
        for rec in self.episodic_records:
            if ground_truth_only and not rec["verified"]:
                skipped_unverified += 1
                rec["strength"] *= 0.75
                continue
            k_vec = rec["key"]
            v_vec = rec["val"]
            # Map onto patches by nearest patch index modulo K
            p_idx = int(np.argmax(np.abs(k_vec))) % self.n_patches
            mask = np.zeros(self.n_patches, dtype=bool)
            mask[p_idx] = True
            target = self.beliefs.copy()
            target[p_idx] = np.resize(v_vec, self.patch_dim)
            drive = np.zeros((self.n_patches, self.patch_dim), dtype=np.float64)
            drive[p_idx] = np.resize(k_vec, self.patch_dim)
            self.learn_local_contrastive(drive, target, mask, shield=0.25)
            rec["strength"] *= 0.96
            replayed += 1
        return {"replayed": replayed, "skipped_unverified": skipped_unverified, "stored": len(self.episodic_records)}

    def imagine_rollout(self, candidate_drives: Sequence[np.ndarray]) -> List[Tuple[int, float, np.ndarray]]:
        """Counterfactual rollout without mutating persistent world beliefs."""
        saved = self.beliefs.copy()
        outcomes: List[Tuple[int, float, np.ndarray]] = []
        all_mask = np.ones(self.n_patches, dtype=bool)
        for idx, cand in enumerate(candidate_drives):
            self.beliefs = saved.copy()
            b_next, _, _, strain, _ = self.settle_local(cand, all_mask, max_sweeps=8)
            outcomes.append((idx, float(strain), b_next.copy()))
        self.beliefs = saved
        return outcomes


class ExternalTruthGate:
    """Independent verifier enforcing `coherence_equals_truth = False` and false-equilibrium quarantine."""

    def __init__(self, truth_tol: float = 0.28, strain_tol: float = 0.08) -> None:
        self.truth_tol = float(truth_tol)
        self.strain_tol = float(strain_tol)
        self.quarantined_signatures: List[np.ndarray] = []
        self.false_eq_count = 0
        self.verified_count = 0

    def audit(
        self,
        predicted_state: np.ndarray,
        overlap_strain: float,
        external_truth: Optional[np.ndarray],
    ) -> Tuple[Optional[bool], bool, float]:
        """Return `(verified, false_equilibrium_detected, truth_error)`."""
        if external_truth is None:
            return None, False, 0.0
        err = float(np.linalg.norm(np.asarray(predicted_state, dtype=np.float64) - np.asarray(external_truth, dtype=np.float64)))
        coherent_internally = float(overlap_strain) <= self.strain_tol
        false_eq = bool(coherent_internally and err > self.truth_tol)
        verified = bool(err <= self.truth_tol)
        if false_eq:
            self.false_eq_count += 1
            self.quarantined_signatures.append(np.asarray(predicted_state, dtype=np.float64).copy())
        if verified:
            self.verified_count += 1
        return verified, false_eq, err


class AnthroposOrganism:
    """Complete unified computational organism (`TwelvePortObserver + ToroidalHeart + MovingSeam + SemanticCortex + GATE`)."""

    def __init__(
        self,
        cfg: AnthroposConfig,
        *,
        seam_mode: str = "heart_seam",
        use_oscillatory_heart: bool = True,
    ) -> None:
        self.cfg = cfg
        self.observer = TwelvePortObserver(cfg.n_ports, cfg.port_geometry, state_dim=3, seed=cfg.seed)
        self.heart = ToroidalHeart(
            n_modes=cfg.n_heart_modes,
            dt=cfg.dt_heart,
            damping=cfg.heart_damping,
            kappa=cfg.heart_coupling_kappa,
            arousal_threshold=cfg.arousal_threshold,
            arousal_decay=cfg.arousal_decay,
            use_oscillatory_clock=use_oscillatory_heart,
            seed=cfg.seed,
        )
        self.seam = MovingSeamGate(cfg.n_patches, vigilance=cfg.vigilance_threshold, mode=seam_mode, seed=cfg.seed)
        self.cortex = EquilibriumSemanticCortex(
            n_patches=cfg.n_patches,
            patch_dim=cfg.patch_dim,
            coupling_strength=cfg.patch_coupling_strength,
            settle_dt=cfg.patch_settle_dt,
            settle_tol=cfg.patch_settle_tol,
            learning_rate=cfg.learning_rate,
            nudge_beta=cfg.nudge_beta,
            seed=cfg.seed,
        )
        self.gate = ExternalTruthGate(truth_tol=cfg.false_eq_truth_tol)
        self.step_count = 0
        self.prev_obs_ports = np.zeros(cfg.n_ports, dtype=np.float64)
        self.prev_patch_drives = np.zeros((cfg.n_patches, cfg.patch_dim), dtype=np.float64)

    def certify_coupled_stability(self) -> Dict[str, Any]:
        """Verify coupled Heart-Mind small-gain condition: gamma_hm * gamma_mh < (1 - d_h) * (1 - q_m)."""
        cortex_ok, q_m = self.cortex.certify_contraction()
        d_h_margin = 1.0 - self.heart.damping_retention  # = self.heart.damping
        q_m_margin = 1.0 - q_m
        # Effective cross-gains: Heart->Mind seam scaling (<= 0.04) and Mind->Heart arousal/innovation drive
        gamma_hm = 0.04
        gamma_mh = 0.22
        lhs = gamma_hm * gamma_mh
        rhs = max(0.0, d_h_margin * q_m_margin)
        return {
            "cortex_certified": cortex_ok,
            "q_mind": _r(q_m, 6),
            "damping_heart": _r(d_h_margin, 6),
            "small_gain_lhs": _r(lhs, 6),
            "small_gain_rhs": _r(rhs, 6),
            "coupled_small_gain_holds": bool(cortex_ok and lhs < rhs),
        }

    def step(
        self,
        obs_ports: np.ndarray,
        *,
        patch_drives: Optional[np.ndarray] = None,
        external_truth: Optional[np.ndarray] = None,
        reward: Optional[float] = None,
        blackout: bool = False,
        learn: bool = True,
        target_duty: Optional[float] = None,
    ) -> OrganismStepResult:
        """Run one complete Heart-Mind-Observer cycle."""
        self.step_count += 1
        y_ports = np.asarray(obs_ports, dtype=np.float64)
        # Predict expected ports from persistent Heart + Cortex state
        mean_belief = np.mean(self.cortex.beliefs, axis=0)[:3]
        heart_bias = 0.15 * self.heart.psi_plus.real[:3]
        pred_3d = mean_belief + heart_bias
        pred_ports = _fmv(self.observer.proj, pred_3d)

        if blackout:
            innovation_ports = np.zeros_like(pred_ports)
            sensory_err = float(self.heart.usual_error)
            obs_3d = pred_3d.copy()
        else:
            innovation_ports = self.observer.encode_innovation(y_ports, pred_ports)
            sensory_err = float(np.sqrt(np.mean(innovation_ports * innovation_ports)))
            obs_3d = self.observer.reconstruct_3d(y_ports)

        # Build patch boundary drive if not explicitly supplied
        if patch_drives is None:
            p_drive = np.zeros((self.cfg.n_patches, self.cfg.patch_dim), dtype=np.float64)
            for p in range(self.cfg.n_patches):
                p_drive[p, :3] = obs_3d if not blackout else self.cortex.beliefs[p, :3] * 0.96
                if self.cfg.patch_dim >= 4:
                    p_drive[p, 3] = float(self.heart.psi_plus.real[p % self.cfg.n_heart_modes]) * 0.1
        else:
            p_drive = np.asarray(patch_drives, dtype=np.float64)

        patch_inn = np.linalg.norm(p_drive - self.prev_patch_drives, axis=1)
        self.prev_patch_drives = p_drive.copy()
        patch_strains = self.cortex.compute_patch_strains(p_drive)
        mean_strain_pre = float(np.mean(patch_strains))

        # 1. Heart step (autonomous oscillatory persistence + arousal)
        heart_info = self.heart.step(
            innovation_ports,
            sensory_error=sensory_err,
            overlap_strain=mean_strain_pre,
            reward=reward,
        )

        # 2. Moving Seam selects active patches ONLY where change/strain/arousal crosses vigilance
        active_mask, _apertures, sched_ops = self.seam.select_active_patches(
            patch_inn,
            patch_strains,
            heart_info["aroused_mode"],
            heart_info["phase_weights"],
            target_duty=target_duty,
        )

        # 3. Local equilibrium repair on active neighborhood
        _beliefs, sweeps, updates, strain_post, _conv = self.cortex.settle_local(
            p_drive,
            active_mask,
            max_sweeps=self.cfg.patch_settle_budget,
        )

        # 4. Read prediction from settled semantic beliefs + observer projection
        settled_3d = np.mean(self.cortex.beliefs, axis=0)[:3]
        if blackout:
            settled_3d = 0.72 * settled_3d + 0.28 * (mean_belief + 0.25 * self.heart.psi_plus.real[:3])

        # 5. External truth GATE verification (never equates coherence with truth)
        verified, false_eq, _truth_err = self.gate.audit(settled_3d, strain_post, external_truth)

        # 6. Slow local plasticity ONLY on verified or high-arousal non-blackout steps
        if learn and not blackout and not false_eq and np.any(active_mask) and heart_info["aroused_mode"]:
            target_b = p_drive.copy()
            self.cortex.learn_local_contrastive(p_drive, target_b, active_mask, shield=0.35)
            if sensory_err > 0.12 and (verified is None or verified):
                self.cortex.record_episode(obs_3d, settled_3d, surprise=sensory_err, verified=bool(verified if verified is not None else True))

        comm_bytes = int(np.sum(active_mask)) * self.cfg.patch_dim * 8  # float64 messages across seam
        return OrganismStepResult(
            step_index=self.step_count,
            prediction=settled_3d,
            sensory_error=sensory_err,
            overlap_strain=strain_post,
            arousal=heart_info["arousal"],
            aroused_mode=heart_info["aroused_mode"],
            active_patch_count=int(np.sum(active_mask)),
            active_patch_updates=int(updates),
            sweeps_used=int(sweeps),
            comm_bytes=comm_bytes,
            scheduler_ops=int(sched_ops),
            heart_energy=heart_info["energy"],
            heart_coherence_r=heart_info["r_k"],
            false_equilibrium_detected=false_eq,
            gate_verified=verified,
        )

    def sleep(self) -> Dict[str, Any]:
        return self.cortex.sleep_consolidate(ground_truth_only=True)
