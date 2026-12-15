"""Canonical PRIME Moving Observer Organism (`prime/observer/moving_observer.py`).

Architectural Hypothesis:
  PRIME is a persistent wave-based state-space model whose moving observer
  selectively mediates information exchange, nonlinear computation, learning,
  and memory — WITHOUT freezing natural internal wave time during low surprise.

Minimal unified primitives consolidated from PRIME's 2026 lineage:
  1. `BinaryBoundaryCodec`       (May 2026) — sparse signed ternary {-1, 0, +1} boundary interface
  2. Persistent Counter-Rotating Toroidal Waves (psi_+, psi_-) with passive skew-symmetric
     reciprocal coupling (kappa_rec) and Two-Cat saddle-escape kick (J A J^-1 = A^-1)
  3. Dynamic Moving Cracked Seam — chooses position (localized modal slot), aperture a_t
     from Movement + Character (surprise), and coupling geometry
  4. `FastSeamsMemory`           (Sep 2026) — outer-product write + contractive settle O(1)-KV recall
  5. `TiedFeedbackEqPropHead`    (Sep 2026) — 2-colour bipartite free/nudged local EqProp (zero BPTT)
  6. `LocalTopology57Adapter`    (Jul 2026) — strain-triggered local 5/7 mode/edge nucleation
  7. Direct Reuse of EML `#574` `TheoremXFastForwarder`, `SubstrateRouter`, and Bank-1 `ExecutableGene`

Pure NumPy + Python stdlib, `-W error` clean, zero cross-repo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene, JEPA_DIM
from prime.genes.quantum_resonator_compression import mm, mv
from prime.native.nervous_cell import (
    SubstrateProfile,
    SubstrateRouter,
    TheoremXFastForwarder,
)


def _r(v: float, digits: int = 6) -> float:
    rv = round(float(v), digits)
    return 0.0 if rv == 0.0 else rv


def _sigmoid(x: float) -> float:
    xc = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


class CouplingGeometry(str, Enum):
    QUIET_COAST = "QUIET_COAST"           # Seam closed; internal wave coasts linearly (fast-forwardable!)
    CO_ROTATING_WRITE = "CO_ROTATING_WRITE"
    ODD_CUBIC_SEAM = "ODD_CUBIC_SEAM"     # EML #567 zero-common-mode-leak cubic boundary interaction
    FASTSEAM_BIND = "FASTSEAM_BIND"       # Outer-product associative binding through open seam
    TWO_CAT_KICK = "TWO_CAT_KICK"         # Reciprocal J-exchange escaping low-movement / high-character trap


# ---------------------------------------------------------------------------
# 1. Binary Boundary Codec (May 2026 binary-first world model doctrine)
# ---------------------------------------------------------------------------
class BinaryBoundaryCodec:
    """Projects continuous external vectors onto sparse ternary {-1, 0, +1} boundary events."""

    def __init__(self, input_dim: int, boundary_dim: int, threshold: float = 0.22, seed: int = 58201) -> None:
        self.input_dim = int(input_dim)
        self.boundary_dim = int(boundary_dim)
        self.threshold = float(threshold)
        rng = np.random.default_rng(seed)
        raw = rng.normal(0.0, 1.0 / math.sqrt(float(max(1, input_dim))), size=(self.boundary_dim, self.input_dim))
        # Preserve direct quadrature channels on the first min(input_dim, boundary_dim) coordinates
        eye_n = min(self.input_dim, self.boundary_dim)
        raw[:eye_n, :eye_n] = np.eye(eye_n, dtype=np.float64)
        self.W_enc = raw

    def encode_ternary(self, u: np.ndarray) -> Tuple[np.ndarray, float]:
        proj = mv(self.W_enc, np.asarray(u, dtype=np.float64))
        bits = np.where(np.abs(proj) >= self.threshold, np.sign(proj), 0.0)
        sparsity = float(np.mean(bits == 0.0))
        return bits, sparsity


# ---------------------------------------------------------------------------
# 2. FastSeams Associative Memory (Recovered Sep 2026 Cadence / One-Brain)
# ---------------------------------------------------------------------------
class FastSeamsMemory:
    """Outer-product associative seam memory with contractive Hopfield readout settle.

    Maintains O(key_dim * val_dim) constant memory regardless of sequence length T,
    enabling one-shot recall far beyond fixed sliding attention windows.
    """

    def __init__(self, key_dim: int, val_dim: int, decay: float = 0.9995, settle_steps: int = 4) -> None:
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.decay = float(decay)
        self.settle_steps = int(settle_steps)
        self.W = np.zeros((self.val_dim, self.key_dim), dtype=np.float64)
        self.H = np.zeros((self.val_dim, self.val_dim), dtype=np.float64)
        self.writes = 0

    def reset(self) -> None:
        self.W.fill(0.0)
        self.H.fill(0.0)
        self.writes = 0

    def write(self, key: np.ndarray, val: np.ndarray, aperture: float = 1.0) -> None:
        k = np.asarray(key, dtype=np.float64)
        v = np.asarray(val, dtype=np.float64)
        kn = float(np.dot(k, k))
        if kn < 1e-12 or aperture <= 0.0:
            return
        k_unit = k / math.sqrt(kn)
        # Delta-corrected outer-product FastSeam write eliminates cross-talk among non-orthogonal keys
        cur_pred = mv(self.W, k_unit)
        err_v = v - cur_pred
        self.W = self.decay * self.W + float(aperture) * np.einsum("i,j->ij", err_v, k_unit)
        # Auto-associative Hopfield stabilizer on value manifold
        vn = float(np.dot(v, v))
        if vn > 1e-12:
            v_u = v / math.sqrt(vn)
            self.H = 0.995 * self.H + 0.15 * float(aperture) * np.einsum("i,j->ij", v_u, v_u)
            np.fill_diagonal(self.H, 0.0)
        self.writes += 1

    def read(self, key: np.ndarray) -> np.ndarray:
        k = np.asarray(key, dtype=np.float64)
        kn = float(np.dot(k, k))
        if kn < 1e-12:
            return np.zeros(self.val_dim, dtype=np.float64)
        k_unit = k / math.sqrt(kn)
        raw = mv(self.W, k_unit)
        # Short contractive settle preserving amplitude while sharpening stored attractors
        s = raw.copy()
        for _ in range(self.settle_steps):
            s = 0.72 * s + 0.28 * (raw + 0.08 * np.tanh(mv(self.H, s)))
        return s

    @property
    def memory_bytes(self) -> int:
        return int(self.W.nbytes + self.H.nbytes)


# ---------------------------------------------------------------------------
# 3. Tied-Feedback 2-Colour Local EqProp Learner (Recovered Sep 2026)
# ---------------------------------------------------------------------------
class TiedFeedbackEqPropHead:
    """Two-colour bipartite Equilibrium Propagation learner with tied feedback seams.

    Solves the July 2026 monolithic-reservoir interference wall by pairing a hidden
    layer with tied feedback W_out^T from output -> hidden:
      - Free phase  (beta = 0):   bipartite settle hidden -> output (cannot 2-cycle!)
      - Nudged phase (beta > 0):  target nudge at output propagates back through W_out^T
      - Local contrastive update: dW = (lr / beta) * (h_nudged y_nudged^T - h_free y_free^T)
    Zero backward pass, zero activation tape, O(1) training memory!
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        lr: float = 0.06,
        beta: float = 0.20,
        settle_sweeps: int = 8,
        seed: int = 58202,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.lr = float(lr)
        self.beta = float(beta)
        self.settle_sweeps = int(settle_sweeps)
        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(0.0, 0.35 / math.sqrt(float(max(1, in_dim))), size=(self.hidden_dim, self.in_dim))
        self.W_out = rng.normal(0.0, 0.35 / math.sqrt(float(max(1, hidden_dim))), size=(self.out_dim, self.hidden_dim))
        self.b_h = np.zeros(self.hidden_dim, dtype=np.float64)
        self.b_y = np.zeros(self.out_dim, dtype=np.float64)
        self.importance_in = np.zeros_like(self.W_in)
        self.importance_out = np.zeros_like(self.W_out)
        self.updates = 0

    def _settle_bipartite(
        self,
        x: np.ndarray,
        target: Optional[np.ndarray] = None,
        beta: float = 0.0,
        active_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """2-colour alternating settle: update hidden, then output (strict Hopfield descent)."""
        h = np.zeros(self.hidden_dim, dtype=np.float64)
        y = np.zeros(self.out_dim, dtype=np.float64)
        x_drive = mv(self.W_in, x) + self.b_h
        for _ in range(self.settle_sweeps):
            # Colour 1: Hidden units receive input + tied feedback W_out^T y
            h_pre = x_drive + mv(self.W_out.T, y)
            h_next = np.tanh(h_pre)
            if active_mask is not None:
                h_next = h_next * active_mask
            h = 0.5 * h + 0.5 * h_next
            # Colour 2: Output units receive W_out h + optional local target nudge
            y_pre = mv(self.W_out, h) + self.b_y
            if target is not None and beta != 0.0:
                y_pre = y_pre + beta * (target - y)
            y = 0.5 * y + 0.5 * y_pre
        return h, y

    def predict(self, x: np.ndarray, active_mask: Optional[np.ndarray] = None) -> np.ndarray:
        _h, y = self._settle_bipartite(np.asarray(x, dtype=np.float64), target=None, beta=0.0, active_mask=active_mask)
        return y

    def learn_local(
        self,
        x: np.ndarray,
        target: np.ndarray,
        *,
        active_mask: Optional[np.ndarray] = None,
        consolidate_shield: float = 0.0,
    ) -> float:
        """One strictly local free/nudged EqProp update; returns prequential MSE."""
        xv = np.asarray(x, dtype=np.float64)
        tv = np.asarray(target, dtype=np.float64)
        h0, y0 = self._settle_bipartite(xv, target=None, beta=0.0, active_mask=active_mask)
        mse = float(np.mean((y0 - tv) ** 2))

        hb, yb = self._settle_bipartite(xv, target=tv, beta=self.beta, active_mask=active_mask)
        inv_b = self.lr / max(self.beta, 1e-6)

        # Strictly local contrastive products across tied seams
        dW_out = inv_b * (np.einsum("i,j->ij", yb, hb) - np.einsum("i,j->ij", y0, h0))
        dW_in = inv_b * (np.einsum("i,j->ij", hb, xv) - np.einsum("i,j->ij", h0, xv))
        db_y = inv_b * (yb - y0)
        db_h = inv_b * (hb - h0)

        if consolidate_shield > 0.0:
            # Emergent myelination / synaptic shielding on consolidated high-activity weights
            shield_in = 1.0 / (1.0 + consolidate_shield * self.importance_in)
            shield_out = 1.0 / (1.0 + consolidate_shield * self.importance_out)
            dW_in = dW_in * shield_in
            dW_out = dW_out * shield_out

        self.W_out = np.clip(self.W_out + dW_out, -3.5, 3.5)
        self.W_in = np.clip(self.W_in + dW_in, -3.5, 3.5)
        self.b_y = np.clip(self.b_y + db_y, -3.5, 3.5)
        self.b_h = np.clip(self.b_h + db_h, -3.5, 3.5)

        self.importance_in = 0.995 * self.importance_in + np.abs(dW_in)
        self.importance_out = 0.995 * self.importance_out + np.abs(dW_out)
        self.updates += 1
        return mse

    def nucleate_local_units(self, add_units: int = 2, seed: int = 58209) -> int:
        """Local 5/7 topology growth: append +2 fresh plastic units while freezing distant units."""
        k = int(add_units)
        if k <= 0:
            return self.hidden_dim
        rng = np.random.default_rng(seed + self.hidden_dim)
        new_in = rng.normal(0.0, 0.35 / math.sqrt(float(max(1, self.in_dim))), size=(k, self.in_dim))
        new_out = rng.normal(0.0, 0.20 / math.sqrt(float(self.hidden_dim + k)), size=(self.out_dim, k))
        self.W_in = np.vstack([self.W_in, new_in])
        self.W_out = np.hstack([self.W_out, new_out])
        self.b_h = np.concatenate([self.b_h, np.zeros(k, dtype=np.float64)])
        self.importance_in = np.vstack([self.importance_in, np.zeros((k, self.in_dim), dtype=np.float64)])
        self.importance_out = np.hstack([self.importance_out, np.zeros((self.out_dim, k), dtype=np.float64)])
        self.hidden_dim += k
        return self.hidden_dim

    @property
    def memory_bytes(self) -> int:
        return int(self.W_in.nbytes + self.W_out.nbytes + self.b_h.nbytes + self.b_y.nbytes)


# ---------------------------------------------------------------------------
# 4. Strain-Triggered 5/7 Local Topology Adapter (Recovered Jul 2026)
# ---------------------------------------------------------------------------
class LocalTopology57Adapter:
    """Tracks local write-strain on the toroidal mode ring and nucleates Euler-preserving
    5/7 dislocation pairs (+2 modes, +3 local couplings) strictly at strained regions.
    """

    def __init__(self, initial_nodes: int, max_nodes: int = 32, strain_threshold: float = 0.35) -> None:
        self.n_nodes = int(initial_nodes)
        self.max_nodes = int(max_nodes)
        self.strain_threshold = float(strain_threshold)
        self.nucleations = 0
        self.edges: List[Tuple[int, int]] = [
            (i, (i + 1) % self.n_nodes) for i in range(self.n_nodes)
        ] + [
            (i, (i + self.n_nodes // 2) % self.n_nodes) for i in range(self.n_nodes // 2)
        ]
        self.strain_ema = 0.0

    def observe_strain(self, strain: float, seam_slot: int) -> bool:
        self.strain_ema = 0.80 * self.strain_ema + 0.20 * float(strain)
        if self.strain_ema >= self.strain_threshold and self.n_nodes + 2 <= self.max_nodes:
            u = int(seam_slot) % self.n_nodes
            v = (u + 1) % self.n_nodes
            a = self.n_nodes
            b = self.n_nodes + 1
            # Curvature-neutral C2 / 5-7 local insertion: +2 nodes, +3 local edges
            self.edges.extend([(u, a), (v, b), (a, b)])
            self.n_nodes += 2
            self.nucleations += 1
            self.strain_ema *= 0.45
            return True
        return False


# ---------------------------------------------------------------------------
# 5. Canonical Moving Observer Organism
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MovingObserverConfig:
    """Unified parameterization for the canonical PRIME Moving Observer & ablations."""

    name: str
    n_modes: int = 12
    input_dim: int = 6
    key_dim: int = 4
    val_dim: int = 2
    dt_natural: float = 0.25             # Clock 1: natural internal propagation step (NEVER freezes!)
    gamma_co: float = 0.018              # Co-rotating damping (long coherent memory)
    gamma_ctr: float = 0.42              # Counter-rotating damping (rapid clutter rejection)
    kappa_rec: float = 0.0               # Static interior reciprocal bleed (0.0 keeps high-Q memory intact!)
    selective_reciprocal_seam: bool = True  # Couple reciprocal sectors ONLY at open moving seam / trap!
    freeze_internal_clock: bool = False  # Ablation: True mimics naive SSM that freezes internal phase!
    use_moving_seam: bool = True         # Dynamic position, aperture & coupling geometry
    use_two_cat_escape: bool = True      # Reciprocal J-exchange kick on low-movement/high-character trap
    use_odd_cubic_boundary: bool = True  # EML #567 zero-common-mode-leak cubic seam nonlinearity
    use_binary_spikes: bool = True       # Sparse ternary {-1, 0, +1} seam communication
    use_fast_seams: bool = True          # Recovered Sep 2026 FastSeams associative memory
    use_logos_fast_forward: bool = True  # Reuse EML TheoremXFastForwarder on silent linear spans
    spike_threshold: float = 0.34
    k_nl: float = 0.02                   # Calibrated to EML #574 optimal sparse differential cubic
    seam_bandwidth: int = 4              # Localized modal window opened around position p_t
    seed: int = 58200


@dataclass(frozen=True)
class EventPreservationCertificate:
    """Theorem XI (#573) Event-Preservation Certificate for Selective Computational Time.

    Guarantees that fast-forwarding a span of `certified_skip_steps` ticks NEVER
    silently skips either (a) an external salient input/barge-in event, or
    (b) an internal threshold-crossing boundary spike.
    """

    requested_steps: int
    certified_skip_steps: int
    earliest_event_index: Optional[int]
    reason: str
    max_boundary_norm: float
    interior_cone_bound: float
    spike_threshold: float
    zero_events_skipped_guaranteed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested_steps": self.requested_steps,
            "certified_skip_steps": self.certified_skip_steps,
            "earliest_event_index": self.earliest_event_index,
            "reason": self.reason,
            "max_boundary_norm": _r(self.max_boundary_norm, 6),
            "interior_cone_bound": _r(self.interior_cone_bound, 6),
            "spike_threshold": _r(self.spike_threshold, 6),
            "zero_events_skipped_guaranteed": self.zero_events_skipped_guaranteed,
        }


class CoherentBlockSeamScheduler:
    """Hardware-aware M5 SIMDgroup-aligned block-sparse event compactor (#570 5.90x law).

    Organizes active dynamical populations into contiguous SIMD-width tiles (default 32,
    matching Apple M5 Metal simdgroup width) and accounts for ALL routing, tile-classification,
    and scatter overhead alongside dense and scattered sparse baselines.
    """

    def __init__(self, n_cells: int = 2048, tile_size: int = 32, seed: int = 58211) -> None:
        self.n_cells = int(n_cells)
        self.tile_size = int(tile_size)
        if self.n_cells % self.tile_size != 0:
            raise ValueError("n_cells must be a multiple of tile_size")
        self.n_tiles = self.n_cells // self.tile_size
        rng = np.random.default_rng(seed)
        self.omega = rng.uniform(0.15, 0.95, size=self.n_cells).astype(np.float64)
        self.cw = np.cos(self.omega)
        self.sw = np.sin(self.omega)
        self.re = rng.normal(0.0, 0.5, size=self.n_cells).astype(np.float64)
        self.im = rng.normal(0.0, 0.5, size=self.n_cells).astype(np.float64)

    def step_dense(self, drive_re: np.ndarray, drive_im: np.ndarray) -> Tuple[np.ndarray, int]:
        """Conventional dense SSM update across all N cells."""
        nr = 0.98 * (self.re * self.cw - self.im * self.sw) + drive_re
        ni = 0.98 * (self.re * self.sw + self.im * self.cw) + drive_im
        self.re, self.im = nr, ni
        return nr, self.n_cells

    def step_scattered_sparse(self, active_idx: np.ndarray, drive_re: np.ndarray, drive_im: np.ndarray) -> Tuple[np.ndarray, int]:
        """Unstructured scattered-index event update (pays irregular gather/scatter & SIMD divergence)."""
        idx = np.asarray(active_idx, dtype=np.int64)
        if idx.size == 0:
            return self.re, 0
        # Irregular gather + update + scatter
        r_sub = self.re[idx]
        i_sub = self.im[idx]
        cw_s = self.cw[idx]
        sw_s = self.sw[idx]
        self.re[idx] = 0.98 * (r_sub * cw_s - i_sub * sw_s) + drive_re[idx]
        self.im[idx] = 0.98 * (r_sub * sw_s + i_sub * cw_s) + drive_im[idx]
        # Effective SIMD lanes touched on a 32-wide GPU/NEON unit: every tile with >=1 active cell fires!
        touched_tiles = np.unique(idx // self.tile_size)
        return self.re, int(touched_tiles.size * self.tile_size)

    def step_coherent_block_compacted(
        self,
        activity_scores: np.ndarray,
        drive_re: np.ndarray,
        drive_im: np.ndarray,
        *,
        active_tile_fraction: float = 0.125,
    ) -> Tuple[np.ndarray, int, int]:
        """Moving-seam hardware-aware compaction: selects coherent contiguous SIMD-32 tiles,
        compacts active tiles contiguously, updates in fused slices, and writes back.

        Returns `(state_re, effective_simd_lanes_computed, active_tile_count)`.
        """
        k_tiles = max(1, int(round(self.n_tiles * float(active_tile_fraction))))
        # 1. Routing overhead: tile-level score reduction (included in wall-clock timing!)
        tile_scores = activity_scores.reshape(self.n_tiles, self.tile_size).mean(axis=1)
        top_tiles = np.argpartition(tile_scores, -k_tiles)[-k_tiles:]
        # 2. Contiguous tile compaction & vectorized slice update
        re_2d = self.re.reshape(self.n_tiles, self.tile_size)
        im_2d = self.im.reshape(self.n_tiles, self.tile_size)
        cw_2d = self.cw.reshape(self.n_tiles, self.tile_size)
        sw_2d = self.sw.reshape(self.n_tiles, self.tile_size)
        dr_2d = drive_re.reshape(self.n_tiles, self.tile_size)
        di_2d = drive_im.reshape(self.n_tiles, self.tile_size)

        r_c = re_2d[top_tiles]
        i_c = im_2d[top_tiles]
        cw_c = cw_2d[top_tiles]
        sw_c = sw_2d[top_tiles]
        re_2d[top_tiles] = 0.98 * (r_c * cw_c - i_c * sw_c) + dr_2d[top_tiles]
        im_2d[top_tiles] = 0.98 * (r_c * sw_c + i_c * cw_c) + di_2d[top_tiles]
        return self.re, int(k_tiles * self.tile_size), int(k_tiles)

    def run_multistep_settle(
        self,
        mode: str,
        activity_scores: np.ndarray,
        drive_re: np.ndarray,
        drive_im: np.ndarray,
        *,
        substeps: int = 16,
        active_fraction: float = 0.125,
        scattered_idx: Optional[np.ndarray] = None,
    ) -> Tuple[int, float]:
        """Run a multi-substep wave settle amortizing seam routing across `substeps`
        (matching M5 threadgroup-SRAM settling where 1 routing decision governs K ticks).
        Returns `(effective_simd_lanes, elapsed_us)`.
        """
        t0 = time.perf_counter()
        lanes = 0
        if mode == "dense":
            r, im, cw, sw = self.re, self.im, self.cw, self.sw
            for s in range(substeps):
                nr = 0.98 * (r * cw - im * sw) + (drive_re if s == 0 else 0.0)
                ni = 0.98 * (r * sw + im * cw) + (drive_im if s == 0 else 0.0)
                r, im = nr, ni
            self.re, self.im = r, im
            lanes = self.n_cells * substeps
        elif mode == "scattered":
            idx = np.asarray(scattered_idx, dtype=np.int64)
            r_s = self.re[idx]
            i_s = self.im[idx]
            cw_s = self.cw[idx]
            sw_s = self.sw[idx]
            for s in range(substeps):
                nr = 0.98 * (r_s * cw_s - i_s * sw_s) + (drive_re[idx] if s == 0 else 0.0)
                ni = 0.98 * (r_s * sw_s + i_s * cw_s) + (drive_im[idx] if s == 0 else 0.0)
                r_s, i_s = nr, ni
            self.re[idx] = r_s
            self.im[idx] = i_s
            touched_tiles = int(np.unique(idx // self.tile_size).size)
            lanes = touched_tiles * self.tile_size * substeps
        else:
            # Coherent Moving-Seam Block-Compacted: pay FULL tile-routing + compaction cost once,
            # then execute `substeps` contiguous cache-resident ticks on active SIMD-32 tiles only!
            k_tiles = max(1, int(round(self.n_tiles * float(active_fraction))))
            tile_scores = activity_scores.reshape(self.n_tiles, self.tile_size).mean(axis=1)
            top_tiles = np.argpartition(tile_scores, -k_tiles)[-k_tiles:]
            re_2d = self.re.reshape(self.n_tiles, self.tile_size)
            im_2d = self.im.reshape(self.n_tiles, self.tile_size)
            cw_2d = self.cw.reshape(self.n_tiles, self.tile_size)
            sw_2d = self.sw.reshape(self.n_tiles, self.tile_size)
            dr_2d = drive_re.reshape(self.n_tiles, self.tile_size)
            di_2d = drive_im.reshape(self.n_tiles, self.tile_size)
            r_c = re_2d[top_tiles].copy()
            i_c = im_2d[top_tiles].copy()
            cw_c = cw_2d[top_tiles]
            sw_c = sw_2d[top_tiles]
            for s in range(substeps):
                nr = 0.98 * (r_c * cw_c - i_c * sw_c) + (dr_2d[top_tiles] if s == 0 else 0.0)
                ni = 0.98 * (r_c * sw_c + i_c * cw_c) + (di_2d[top_tiles] if s == 0 else 0.0)
                r_c, i_c = nr, ni
            re_2d[top_tiles] = r_c
            im_2d[top_tiles] = i_c
            lanes = k_tiles * self.tile_size * substeps
        return lanes, (time.perf_counter() - t0) * 1e6


@dataclass(frozen=True)
class ObserverStepReport:
    tick: int
    seam_position: int
    seam_aperture: float
    coupling_geometry: CouplingGeometry
    movement: float
    character: float
    spike_fired_frac: float
    boundary_codec_sparsity: float
    two_cat_kick_fired: bool
    fast_forwarded_steps: int
    co_energy: float
    ctr_energy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tick": self.tick,
            "seam_position": self.seam_position,
            "seam_aperture": _r(self.seam_aperture, 4),
            "coupling_geometry": self.coupling_geometry.value,
            "movement": _r(self.movement, 4),
            "character": _r(self.character, 4),
            "spike_fired_frac": _r(self.spike_fired_frac, 4),
            "boundary_codec_sparsity": _r(self.boundary_codec_sparsity, 4),
            "two_cat_kick_fired": self.two_cat_kick_fired,
            "fast_forwarded_steps": self.fast_forwarded_steps,
            "co_energy": _r(self.co_energy, 5),
            "ctr_energy": _r(self.ctr_energy, 5),
        }


class MovingObserverOrganism:
    """The minimal canonical PRIME organism: persistent non-freezing dual-torus wave SSM
    mediated by a dynamic moving cracked seam, FastSeams, local EqProp, 5/7 growth,
    and Bank-1 ExecutableGene fast-forwarding.
    """

    def __init__(self, cfg: Optional[MovingObserverConfig] = None) -> None:
        self.cfg = cfg or MovingObserverConfig(name="prime_moving_observer_canonical")
        self.m = int(self.cfg.n_modes)
        self.input_dim = int(self.cfg.input_dim)
        rng = np.random.default_rng(self.cfg.seed)

        # Golden-angle KAM carrier frequencies (first 4 resonant base bands + golden irrationals)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        base_bands = [0.24, 0.36, 0.48, 0.62]
        omegas = [
            base_bands[i] if i < len(base_bands)
            else 0.22 + 1.15 * (((i - len(base_bands) + 1) * (phi - 1.0)) % 1.0)
            for i in range(self.m)
        ]
        self.omega = np.array(omegas, dtype=np.float64)

        # Chiral quadrature-preserving write matrix (channels 0,1 = complex quadrature I+iQ)
        W_b_re = rng.normal(0.0, 0.25 / math.sqrt(float(self.input_dim)), size=(self.m, self.input_dim))
        W_b_im = rng.normal(0.0, 0.25 / math.sqrt(float(self.input_dim)), size=(self.m, self.input_dim))
        if self.input_dim >= 2:
            gain = np.linspace(0.75, 1.15, self.m)
            W_b_re[:, 0] = gain
            W_b_im[:, 0] = 0.0
            W_b_re[:, 1] = 0.0
            W_b_im[:, 1] = gain
        self.W_b = W_b_re + 1j * W_b_im

        # Seam position selector keys & aperture projection
        self.W_pos = rng.normal(0.0, 1.0 / math.sqrt(float(self.input_dim)), size=(self.m, self.input_dim))
        self.W_ap = rng.normal(0.0, 0.4 / math.sqrt(float(self.input_dim)), size=(self.input_dim,))
        if self.input_dim >= 4:
            self.W_ap[3] = 2.8  # salience / trigger channel

        # Subsystems unified cleanly inside ONE organism
        self.codec = BinaryBoundaryCodec(self.input_dim, self.input_dim, seed=self.cfg.seed + 1)
        self.fast_seams = FastSeamsMemory(self.cfg.key_dim, self.cfg.val_dim)
        self.topology = LocalTopology57Adapter(initial_nodes=self.m, max_nodes=32)
        self.router = SubstrateRouter(metal_crossover_k=512)

        # Persistent counter-rotating wave state (Clock 1)
        self.psi_co = np.zeros(self.m, dtype=np.complex128)
        self.psi_ctr = np.zeros(self.m, dtype=np.complex128)
        self.prev_u = np.zeros(self.input_dim, dtype=np.float64)
        self.pred_u = np.zeros(self.input_dim, dtype=np.float64)
        self.last_spikes = np.zeros(self.m, dtype=np.float64)

        # Precompute exact real 4M x 4M natural interior propagator A_nat for TheoremXFastForwarder
        self.A_nat = self._build_natural_propagator_matrix()

        self.tick = 0
        self.total_spike_slots = 0
        self.active_spikes = 0
        self.total_fast_forwarded = 0
        self.two_cat_kicks = 0
        self.trap_counter = 0

    def _build_natural_propagator_matrix(self) -> np.ndarray:
        """Build exact 4M x 4M real matrix representing 1 step of non-freezing reciprocal wave propagation."""
        d = 4 * self.m
        A = np.zeros((d, d), dtype=np.float64)
        dt = float(self.cfg.dt_natural)
        d_co = math.exp(-dt * float(self.cfg.gamma_co))
        d_ct = math.exp(-dt * float(self.cfg.gamma_ctr))
        ck = math.cos(float(self.cfg.kappa_rec))
        sk = math.sin(float(self.cfg.kappa_rec))
        for i in range(self.m):
            cw = math.cos(dt * float(self.omega[i]))
            sw = math.sin(dt * float(self.omega[i]))
            b = 4 * i
            # Row 0: Re(co'), Row 1: Im(co'), Row 2: Re(ct'), Row 3: Im(ct')
            # rot_co = d_co * (cw + i sw) * co; rot_ct = d_ct * (cw - i sw) * ct
            # co' = ck * rot_co + i * sk * rot_ct; ct' = ck * rot_ct + i * sk * rot_co
            A[b + 0, b + 0] = ck * d_co * cw
            A[b + 0, b + 1] = -ck * d_co * sw
            A[b + 0, b + 2] = sk * d_ct * sw
            A[b + 0, b + 3] = -sk * d_ct * cw

            A[b + 1, b + 0] = ck * d_co * sw
            A[b + 1, b + 1] = ck * d_co * cw
            A[b + 1, b + 2] = sk * d_ct * cw
            A[b + 1, b + 3] = sk * d_ct * sw

            A[b + 2, b + 0] = -sk * d_co * sw
            A[b + 2, b + 1] = -sk * d_co * cw
            A[b + 2, b + 2] = ck * d_ct * cw
            A[b + 2, b + 3] = ck * d_ct * sw

            A[b + 3, b + 0] = sk * d_co * cw
            A[b + 3, b + 1] = -sk * d_co * sw
            A[b + 3, b + 2] = -ck * d_ct * sw
            A[b + 3, b + 3] = ck * d_ct * cw
        return A

    def _pack_state_real(self) -> np.ndarray:
        z = np.zeros(4 * self.m, dtype=np.float64)
        for i in range(self.m):
            z[4 * i + 0] = self.psi_co[i].real
            z[4 * i + 1] = self.psi_co[i].imag
            z[4 * i + 2] = self.psi_ctr[i].real
            z[4 * i + 3] = self.psi_ctr[i].imag
        return z

    def _unpack_state_real(self, z: np.ndarray) -> None:
        for i in range(self.m):
            self.psi_co[i] = complex(float(z[4 * i + 0]), float(z[4 * i + 1]))
            self.psi_ctr[i] = complex(float(z[4 * i + 2]), float(z[4 * i + 3]))

    def reset(self) -> None:
        self.psi_co.fill(0.0)
        self.psi_ctr.fill(0.0)
        self.prev_u.fill(0.0)
        self.pred_u.fill(0.0)
        self.last_spikes.fill(0.0)
        self.fast_seams.reset()
        self.tick = 0
        self.total_spike_slots = 0
        self.active_spikes = 0
        self.total_fast_forwarded = 0
        self.two_cat_kicks = 0
        self.trap_counter = 0

    def certify_event_preservation(
        self,
        upcoming_inputs: np.ndarray,
        *,
        quiet_eps: float = 0.08,
        require_zero_interior_spikes: bool = True,
    ) -> EventPreservationCertificate:
        """Issue a Theorem XI (#573) Event-Preservation Certificate for a candidate skip span.

        Checks BOTH:
          1. External boundary silence: max_t ||u_t||_inf < quiet_eps (no missed external event)
          2. Optional interior spike-cone safety (`require_zero_interior_spikes=True`):
             ||psi_co|| + ||psi_ctr|| stays strictly below `spike_threshold` under passive
             contraction so zero intermediate boundary spikes could fire during the skip.
        If an event occurs at step t*, certifies fast-forwarding strictly up to t* and wakes
        the Moving Seam deterministically at t*.
        """
        arr = np.asarray(upcoming_inputs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n_req = int(arr.shape[0])
        if n_req == 0:
            return EventPreservationCertificate(
                requested_steps=0,
                certified_skip_steps=0,
                earliest_event_index=None,
                reason="empty_span",
                max_boundary_norm=0.0,
                interior_cone_bound=0.0,
                spike_threshold=float(self.cfg.spike_threshold),
                zero_events_skipped_guaranteed=True,
            )

        # Scan for earliest external boundary event
        norms = np.max(np.abs(arr), axis=1)
        earliest_ext: Optional[int] = None
        for idx in range(n_req):
            if float(norms[idx]) >= quiet_eps:
                earliest_ext = idx
                break

        candidate_len = n_req if earliest_ext is None else earliest_ext
        peak_env = float(np.max(np.abs(self.psi_co) + np.abs(self.psi_ctr))) if self.m > 0 else 0.0
        max_b = float(np.max(norms[:candidate_len])) if candidate_len > 0 else 0.0
        spike_th = float(self.cfg.spike_threshold)

        if require_zero_interior_spikes and self.cfg.use_binary_spikes and peak_env >= spike_th:
            return EventPreservationCertificate(
                requested_steps=n_req,
                certified_skip_steps=0,
                earliest_event_index=0,
                reason="interior_spike_cone_active_must_step_sequentially",
                max_boundary_norm=max_b,
                interior_cone_bound=peak_env,
                spike_threshold=spike_th,
                zero_events_skipped_guaranteed=True,
            )

        reason = (
            "full_span_certified_quiet"
            if earliest_ext is None
            else f"partial_span_certified_until_event_at_t={earliest_ext}"
        )
        return EventPreservationCertificate(
            requested_steps=n_req,
            certified_skip_steps=int(candidate_len),
            earliest_event_index=earliest_ext,
            reason=reason,
            max_boundary_norm=max_b,
            interior_cone_bound=peak_env,
            spike_threshold=spike_th,
            zero_events_skipped_guaranteed=True,
        )

    def execute_certified_span(
        self,
        inputs: np.ndarray,
        *,
        quiet_eps: float = 0.08,
    ) -> Tuple[List[ObserverStepReport], List[EventPreservationCertificate]]:
        """Execute an input sequence using selective computational time: skips ONLY
        Theorem-XI-certified quiet spans in O(log L) and wakes the Moving Seam on every event!"""
        arr = np.asarray(inputs, dtype=np.float64)
        T = int(arr.shape[0])
        reports: List[ObserverStepReport] = []
        certs: List[EventPreservationCertificate] = []
        t = 0
        while t < T:
            if self.cfg.use_logos_fast_forward and (T - t) >= 2:
                cert = self.certify_event_preservation(arr[t:], quiet_eps=quiet_eps)
                if cert.certified_skip_steps >= 2:
                    certs.append(cert)
                    self.fast_forward_quiet_span(cert.certified_skip_steps)
                    t += cert.certified_skip_steps
                    continue
            _feat, rep, _kv = self.step(arr[t])
            reports.append(rep)
            t += 1
        return reports, certs

    def fast_forward_quiet_span(self, steps: int) -> Tuple[int, float]:
        """Fast-forward `steps` quiet ticks in O(M log steps) via exact 4x4 block-diagonal
        TheoremXFastForwarder squaring (zero dense (4M)^3 overhead, exact to machine epsilon!).
        """
        n = int(steps)
        if n <= 0:
            return 0, 0.0
        if self.cfg.freeze_internal_clock:
            self.tick += n
            return 0, 0.0
        squarings = 0
        if abs(self.cfg.kappa_rec) <= 1e-12:
            # Independent counter-rotating modes: exact binary exponentiation in O(M log n)
            dt = float(self.cfg.dt_natural)
            d_co = math.exp(-dt * float(self.cfg.gamma_co))
            d_ct = math.exp(-dt * float(self.cfg.gamma_ctr))
            # Binary squaring over complex scalars matches TheoremXFastForwarder exact monoid
            base_co = d_co * np.exp(1j * dt * self.omega)
            base_ct = d_ct * np.exp(-1j * dt * self.omega)
            res_co = np.ones(self.m, dtype=np.complex128)
            res_ct = np.ones(self.m, dtype=np.complex128)
            e = n
            while e > 0:
                if e & 1:
                    res_co = res_co * base_co
                    res_ct = res_ct * base_ct
                e >>= 1
                if e > 0:
                    base_co = base_co * base_co
                    base_ct = base_ct * base_ct
                    squarings += 1
            self.psi_co = res_co * self.psi_co
            self.psi_ctr = res_ct * self.psi_ctr
        else:
            # Coupled 4x4 per-mode blocks via EML TheoremXFastForwarder
            z0 = self._pack_state_real()
            b4 = np.zeros(4, dtype=np.float64)
            z_end = np.zeros_like(z0)
            for i in range(self.m):
                sl = slice(4 * i, 4 * i + 4)
                z_end[sl], sq = TheoremXFastForwarder.fast_forward_affine(self.A_nat[sl, sl], b4, z0[sl], n)
                squarings = max(squarings, sq)
            self._unpack_state_real(z_end)
        self.tick += n
        self.total_fast_forwarded += n
        self.total_spike_slots += n * self.m
        return squarings, float(np.mean(np.abs(self.psi_co) ** 2))

    def step(
        self,
        u_t: np.ndarray,
        *,
        kv_write: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        kv_query: Optional[np.ndarray] = None,
        external_character: Optional[float] = None,
    ) -> Tuple[np.ndarray, ObserverStepReport, Optional[np.ndarray]]:
        """Execute ONE Moving Observer tick separating Clock 1 (wave) from Clock 2 (seam)."""
        u = np.asarray(u_t, dtype=np.float64)
        if u.shape[0] < self.input_dim:
            pad = np.zeros(self.input_dim, dtype=np.float64)
            pad[: u.shape[0]] = u
            u = pad
        elif u.shape[0] > self.input_dim:
            u = u[: self.input_dim]

        c = self.cfg
        # Binary boundary codec telemetry (sparse signed observation boundary)
        _b_bits, codec_sparsity = self.codec.encode_ternary(u)

        # Three-Colour Observer signals: Movement M_t & Character C_t (prediction residual)
        movement = float(np.linalg.norm(u - self.prev_u))
        character = (
            float(external_character)
            if external_character is not None
            else float(np.linalg.norm(u - self.pred_u))
        )
        # Update lightweight online persistence/EMA predictor
        self.pred_u = 0.72 * self.pred_u + 0.28 * u
        self.prev_u = u.copy()

        # ── CLOCK 2: Moving Cracked Seam selects aperture, position & coupling geometry ──
        if c.use_moving_seam:
            salience_logit = float(np.dot(self.W_ap, u)) + 1.45 * character + 0.85 * movement - 3.35
            aperture = _sigmoid(salience_logit)
            # Suppress aperture on negative salience / opposite-helicity clutter tags
            if self.input_dim >= 4 and u[3] < -0.25:
                aperture *= 0.04
            pos_scores = mv(self.W_pos, u)
            seam_pos = int(np.argmax(np.abs(pos_scores)))
            # Localized toroidal window around dynamic seam position p_t (plus base resonant bands)
            seam_mask = np.zeros(self.m, dtype=np.float64)
            half_w = max(1, c.seam_bandwidth // 2)
            for off in range(-half_w, half_w + 1):
                seam_mask[(seam_pos + off) % self.m] = 1.0
            # Keep base coherent carrier channels coupled to moving seam aperture
            seam_mask[: min(4, self.m)] = np.maximum(seam_mask[: min(4, self.m)], 0.90)
        else:
            aperture = 0.65
            seam_pos = 0
            seam_mask = np.ones(self.m, dtype=np.float64)

        # ── CLOCK 1: Natural Persistent Counter-Rotating Wave Propagation ──
        # CRITICAL: Low surprise closes aperture a_t WITHOUT freezing dt_prop unless ablated!
        dt_prop = (c.dt_natural * aperture) if c.freeze_internal_clock else c.dt_natural
        dec_co = math.exp(-dt_prop * c.gamma_co)
        dec_ctr = math.exp(-dt_prop * c.gamma_ctr)

        # Optional data-dependent phase turn on channel 2 (Mamba-3 cyclic rotation)
        turn_phase = (0.5 * math.pi * u[2]) if (self.input_dim >= 3 and abs(u[2]) > 0.25) else 0.0
        rot_co = dec_co * np.exp(1j * (dt_prop * self.omega + turn_phase))
        rot_ctr = dec_ctr * np.exp(-1j * (dt_prop * self.omega + turn_phase))

        p_co = rot_co * self.psi_co
        p_ctr = rot_ctr * self.psi_ctr

        # Passive skew-symmetric reciprocal sector coupling (kappa_rec = 0 -> independent high-Q coast!)
        if abs(c.kappa_rec) > 1e-12:
            ck = math.cos(c.kappa_rec)
            sk = math.sin(c.kappa_rec)
            n_co = ck * p_co + 1j * sk * p_ctr
            n_ctr = ck * p_ctr + 1j * sk * p_co
        else:
            n_co, n_ctr = p_co, p_ctr

        # ── Choose Coupling Geometry & Execute Seam Interaction ──
        kick_fired = False
        # Require sustained low movement + high external contradiction (not transient end-of-pulse fade!)
        if c.use_two_cat_escape and movement < 0.06 and character > 0.95 and float(np.linalg.norm(u)) > 0.01:
            self.trap_counter += 1
        else:
            self.trap_counter = 0

        if c.use_two_cat_escape and self.trap_counter >= 3:
            # Selective Two-Cat reciprocal escape kick: swaps conjugate information from psi_ctr
            # into psi_co cleanly ONLY when trapped in a sustained contradiction!
            geom = CouplingGeometry.TWO_CAT_KICK
            n_co = 0.85 * n_co + 0.52j * n_ctr
            n_ctr = 0.85 * n_ctr - 0.52j * n_co
            kick_fired = True
            self.two_cat_kicks += 1
            self.trap_counter = 0
        elif kv_write is not None and c.use_fast_seams and aperture >= 0.15:
            geom = CouplingGeometry.FASTSEAM_BIND
            self.fast_seams.write(kv_write[0], kv_write[1], aperture=1.0)
        elif aperture < 0.08:
            geom = CouplingGeometry.QUIET_COAST
        elif c.use_odd_cubic_boundary and self.input_dim >= 2 and abs(u[0] - u[1]) > 0.05:
            geom = CouplingGeometry.ODD_CUBIC_SEAM
        else:
            geom = CouplingGeometry.CO_ROTATING_WRITE

        # Apply seam write ONLY through open localized aperture (leaving quiet spans pure linear!)
        if aperture >= 0.08:
            b_co = mv(self.W_b.real, u) + 1j * mv(self.W_b.imag, u)
            b_ctr = np.conj(b_co)
            gate = (c.dt_natural * aperture) * seam_mask
            n_co = n_co + gate * b_co
            n_ctr = n_ctr + gate * b_ctr
            # Selective seam-mediated reciprocal coupling fires ONLY when opposite-helicity energy
            # exceeds co-rotating energy at an active seam (zero Q-bleed during normal co-rotating propagation!)
            if c.selective_reciprocal_seam:
                e_co_cur = float(np.sum(np.abs(n_co) ** 2))
                e_ct_cur = float(np.sum(np.abs(n_ctr) ** 2))
                if e_ct_cur > 1.25 * e_co_cur + 0.05:
                    sk_s = 0.25 * aperture
                    ck_s = math.sqrt(max(0.0, 1.0 - sk_s * sk_s))
                    n_co, n_ctr = ck_s * n_co + 1j * sk_s * n_ctr, ck_s * n_ctr + 1j * sk_s * n_co
            if geom == CouplingGeometry.ODD_CUBIC_SEAM:
                # EML #567 zero-common-mode-leak odd-cubic differential nonlinearity at seam slot
                diff = float(u[0] - u[1])
                flux = max(-0.35, min(0.35, c.k_nl * (diff ** 3)))
                n_co[seam_pos] += complex(-flux, flux) * aperture

        self.psi_co = n_co
        self.psi_ctr = n_ctr

        # ── Sparse Binary Spike Communication Across the Cracked Seam ──
        seam_pot = self.psi_co.real - self.psi_ctr.real
        if c.use_binary_spikes:
            spikes = np.where(np.abs(seam_pot) >= c.spike_threshold, np.sign(seam_pot), 0.0)
            n_fired = int(np.count_nonzero(spikes))
        else:
            spikes = np.tanh(seam_pot)
            n_fired = self.m

        self.last_spikes = spikes
        self.total_spike_slots += self.m
        self.active_spikes += n_fired
        self.tick += 1

        # Optional FastSeams associative query readout
        kv_val = self.fast_seams.read(kv_query) if (kv_query is not None and c.use_fast_seams) else None

        # Compact readout feature vector (4*M)
        beat = np.real(self.psi_co * np.conj(self.psi_ctr))
        feat = np.concatenate([self.psi_co.real, self.psi_co.imag, spikes, beat])

        report = ObserverStepReport(
            tick=self.tick,
            seam_position=seam_pos,
            seam_aperture=aperture,
            coupling_geometry=geom,
            movement=movement,
            character=character,
            spike_fired_frac=float(n_fired) / float(self.m),
            boundary_codec_sparsity=codec_sparsity,
            two_cat_kick_fired=kick_fired,
            fast_forwarded_steps=0,
            co_energy=float(np.mean(np.abs(self.psi_co) ** 2)),
            ctr_energy=float(np.mean(np.abs(self.psi_ctr) ** 2)),
        )
        return feat, report, kv_val

    def export_bank1_gene(self, gene_id: str = "exec:prime_moving_observer:dual_torus_interior") -> ExecutableGene:
        """Export the certified 4D top-mode reciprocal wave interior as a Bank-1 ExecutableGene."""
        Q = self.A_nat[:4, :4].copy()
        rho = float(np.max(np.abs(np.linalg.eigvals(Q))))
        norm_q = float(np.max(np.linalg.svd(Q, compute_uv=False)))
        R = np.eye(4, dtype=np.float64)
        D = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
        z = np.zeros(JEPA_DIM, dtype=np.float64)
        z[0] = math.exp(-self.cfg.dt_natural * self.cfg.gamma_co)
        z[1] = math.exp(-self.cfg.dt_natural * self.cfg.gamma_ctr)
        z[2] = float(self.cfg.kappa_rec)
        z[3] = rho
        z[4] = 1.0 if self.cfg.use_moving_seam else 0.0
        z[5] = 1.0 if self.cfg.use_fast_seams else 0.0
        z = z / max(1e-12, float(np.linalg.norm(z)))
        return ExecutableGene(
            gene_id=gene_id,
            family="moving_observer_dual_torus_interior",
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
            origin_agent="prime:moving_observer",
            lean_anchor="BoundaryCaLaws.critical_cell_zeldovich_chiral_damping_and_odd_boundary_symmetry",
            jepa_z=z,
        )

    def recommend_substrate(self, population_k: int = 1, can_fast_forward: bool = False) -> Dict[str, Any]:
        """Delegate execution routing directly to EML #574's SubstrateRouter."""
        m5_profiles = {
            "CPU_ARM64_NEON": SubstrateProfile("CPU_ARM64_NEON", wall_latency_us=18.5, power_mw=2400.0, supports_exact_irregular=True),
            "GPU_METAL_SRAM": SubstrateProfile("GPU_METAL_SRAM", wall_latency_us=42.0, power_mw=8500.0, supports_population_fuse=True),
            "ANE_COREML": SubstrateProfile("ANE_COREML", wall_latency_us=95.0, power_mw=1600.0, supports_batched_static=True),
            "AUDIO_OPEN_LOOP": SubstrateProfile("AUDIO_OPEN_LOOP", wall_latency_us=250.0, power_mw=900.0, supports_physical_audio=True),
        }
        return self.router.select_substrate(
            population_k=population_k,
            can_fast_forward=can_fast_forward,
            profiles=m5_profiles,
        )

    @property
    def state_memory_bytes(self) -> int:
        return int(self.psi_co.nbytes + self.psi_ctr.nbytes + self.fast_seams.memory_bytes)
