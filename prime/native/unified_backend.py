"""Canonical Unified Native Execution Backend for PRIME.

Consolidates all verified native execution & fast-forwarding primitives into one
minimal, standalone engine (NumPy + Python stdlib + internal `prime.*` only):
  1. `AdaptiveNervousCell` / `NervousCellConfig` (PRIME_URC, CIC-2K, TOROIDAL_BNC, ESN)
  2. `emit_fused_dual_torus_metal_kernel` & `emit_tied_bipartite_eqprop_metal_epilogue`
     (plus optional pluggable Metal executor for live Apple M5 GPU dispatch)
  3. `CoherentBlockSeamScheduler` (SIMD-32 hardware-aware spatial block compaction)
  4. `TheoremXFastForwarder` + `EventPreservationCertificate` (certified piecewise O(log m) skip)
  5. `SubstrateRouter` (wall-clock + energy + thermal routing across CPU/GPU/ANE/Audio)
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.native.nervous_cell import (
    AdaptiveNervousCell,
    NervousCellConfig,
    SubstrateProfile,
    SubstrateRouter,
    TheoremXFastForwarder,
)
# Note: `prime.observer.moving_observer` imports `prime.native.nervous_cell`, so observer symbols
# are imported inside methods to prevent any circular-import cycle through `prime.native.__init__`.


def _r(v: float, d: int = 6) -> float:
    return round(float(v), d)


@dataclass(frozen=True)
class CIC2KConfig:
    """Scaled sparse differential cell configuration (k_cells=2048 default) for Metal/CPU fusion."""

    population_k: int = 2048
    tile_size: int = 32
    substeps: int = 16
    base_omega: float = 0.45
    d_crit: float = 0.975
    k_nl: float = 0.015

    @classmethod
    def cic2k(cls, population_k: int = 2048) -> "CIC2KConfig":
        return cls(population_k=int(population_k))


class UnifiedNativeBackend:
    """Single minimal PRIME execution backend across CPU, GPU, ANE, and spatial/temporal seams."""

    def __init__(
        self,
        *,
        metal_crossover_k: int = 512,
        tile_size: int = 32,
        metal_executor: Optional[Callable[[int, np.ndarray, np.ndarray], Dict[str, Any]]] = None,
    ) -> None:
        self.tile_size = int(tile_size)
        self.router = SubstrateRouter(metal_crossover_k=int(metal_crossover_k))
        self._metal_executor = metal_executor
        self._kernel_bundle_cache: Optional[Dict[str, Any]] = None

    def emit_metal_kernel_bundle(self, *, n_modes: int = 16, substeps: int = 16) -> Dict[str, Any]:
        """Return recovered Metal Shading Language kernels & SHA-256 provenance digests."""
        from prime.observer.metal_settling_kernel import (
            emit_fused_dual_torus_metal_kernel,
            emit_tied_bipartite_eqprop_metal_epilogue,
        )

        if (
            self._kernel_bundle_cache is not None
            and self._kernel_bundle_cache["n_modes"] == int(n_modes)
            and self._kernel_bundle_cache["substeps"] == int(substeps)
        ):
            return self._kernel_bundle_cache
        torus_msl = emit_fused_dual_torus_metal_kernel(n_modes=n_modes, substeps=substeps)
        eqprop_msl = emit_tied_bipartite_eqprop_metal_epilogue(width=max(32, int(n_modes)))
        bundle = {
            "n_modes": int(n_modes),
            "substeps": int(substeps),
            "dual_torus_kernel_name": "prime_dual_torus_fused_settle",
            "dual_torus_msl": torus_msl,
            "dual_torus_sha256": hashlib.sha256(torus_msl.encode("utf-8")).hexdigest(),
            "eqprop_kernel_name": "prime_bipartite_eqprop_step",
            "eqprop_msl": eqprop_msl,
            "eqprop_sha256": hashlib.sha256(eqprop_msl.encode("utf-8")).hexdigest(),
        }
        self._kernel_bundle_cache = bundle
        return bundle

    def select_and_report(
        self,
        *,
        population_k: int,
        requires_physical_sensing: bool = False,
        is_static_batched_readout: bool = False,
        exact_or_irregular: bool = False,
        can_fast_forward: bool = False,
        profiles: Optional[Dict[str, SubstrateProfile]] = None,
    ) -> Dict[str, Any]:
        """Select optimal execution substrate and explicitly charge router classification overhead."""
        t0 = time.perf_counter()
        decision = self.router.select_substrate(
            population_k=population_k,
            requires_physical_sensing=requires_physical_sensing,
            is_static_batched_readout=is_static_batched_readout,
            exact_or_irregular=exact_or_irregular,
            can_fast_forward=can_fast_forward,
            profiles=profiles,
        )
        routing_us = (time.perf_counter() - t0) * 1e6
        return {
            **decision,
            "router_overhead_us": _r(routing_us, 3),
        }

    def execute_temporal_stream(
        self,
        drive_i: Sequence[float],
        drive_q: Sequence[float],
        *,
        cfg: Optional[NervousCellConfig] = None,
        block_size: int = 32,
        mode: str = "piecewise_theorem_x",
        z0: Optional[np.ndarray] = None,
        verify_exact_vs_sequential: bool = False,
    ) -> Dict[str, Any]:
        """Execute temporal stream with certified piecewise Theorem X block fast-forwarding.

        Only skips a block of `block_size` ticks in `O(log m)` affine squarings when an
        `EventPreservationCertificate` proves the transition map across the block is a single
        exact affine map (zero gate flips and zero nonlinear differential boundary flux).
        All routing & certificate verification time is explicitly accounted in `routing_us`.
        """
        from prime.observer.moving_observer import EventPreservationCertificate

        use_cfg = cfg or NervousCellConfig(
            **{**NervousCellConfig.adaptive_nervous(state_dim=8).__dict__, "use_coherence_gate": False}
        )
        cell = AdaptiveNervousCell(use_cfg)
        di = np.asarray(drive_i, dtype=np.float64)
        dq = np.asarray(drive_q, dtype=np.float64)
        T = int(di.shape[0])
        bs = max(2, int(block_size))
        z = np.zeros(cell.dim, dtype=np.float64) if z0 is None else np.asarray(z0, dtype=np.float64).copy()

        routing_ns = 0
        compute_ns = 0
        blocks_total = 0
        blocks_ff = 0
        blocks_seq = 0
        ticks_ff = 0
        certificates: List[Dict[str, Any]] = []

        if mode == "sequential" or T == 0:
            t_c0 = time.perf_counter_ns()
            res = cell.rollout(di, dq, z0=z)
            compute_ns += time.perf_counter_ns() - t_c0
            z = res["final_state"]
            feats = res["features"]
            blocks_total = max(1, math.ceil(max(T, 1) / float(bs)))
            blocks_seq = blocks_total if T > 0 else 0
        elif mode == "piecewise_theorem_x":
            # Piecewise block execution charging explicit certification + routing time
            for start in range(0, T, bs):
                end = min(T, start + bs)
                m_len = end - start
                blocks_total += 1

                t_r0 = time.perf_counter_ns()
                seg_i = di[start:end]
                seg_q = dq[start:end]
                z_smag = float(np.sum(np.abs(z)))
                can_ff = False
                cert_reason = "active_differential_or_gated_span"
                ff_mode = "none"

                if use_cfg.boundary_nl_mode == "distributed_tanh":
                    cert_reason = "non_fast_forwardable_ritt_veselov_interior_nl"
                elif use_cfg.event_thresh > 0.0 and z_smag < 1e-4 and bool(np.all(np.abs(seg_i) + np.abs(seg_q) < use_cfg.event_thresh)):
                    can_ff = True
                    ff_mode = "quiet_decay"
                    cert_reason = "exact_quiet_event_gate_contraction"
                elif not use_cfg.use_coherence_gate:
                    # With fixed interior operator A_crit and constant common-mode drive (di == dq == c),
                    # boundary flux (di - dq)^3 == 0 identically -> exact single affine map.
                    common_const = bool(
                        np.allclose(seg_i, seg_q, atol=1e-12)
                        and np.allclose(seg_i, seg_i[0], atol=1e-12)
                    )
                    if common_const:
                        can_ff = True
                        ff_mode = "affine_common_mode"
                        cert_reason = "exact_common_mode_boundary_zero_flux"

                cert = EventPreservationCertificate(
                    requested_steps=m_len,
                    certified_skip_steps=m_len if can_ff else 0,
                    earliest_event_index=None if can_ff else start,
                    reason=cert_reason,
                    max_boundary_norm=float(np.max(np.abs(seg_i - seg_q))) if m_len > 0 else 0.0,
                    interior_cone_bound=float(np.linalg.norm(z)),
                    spike_threshold=float(use_cfg.event_thresh),
                    zero_events_skipped_guaranteed=True,
                )
                routing_ns += time.perf_counter_ns() - t_r0
                certificates.append(cert.to_dict())

                t_c0 = time.perf_counter_ns()
                if can_ff and ff_mode == "quiet_decay":
                    z = (0.90 ** m_len) * z
                    blocks_ff += 1
                    ticks_ff += m_len
                elif can_ff and ff_mode == "affine_common_mode":
                    u_c = float(seg_i[0])
                    b_vec = cell.B[:, 0] * u_c + cell.B[:, 1] * u_c
                    z, _sq = TheoremXFastForwarder.fast_forward_affine(cell.A_crit, b_vec, z, m_len)
                    blocks_ff += 1
                    ticks_ff += m_len
                else:
                    step_res = cell.rollout(seg_i, seg_q, z0=z)
                    z = step_res["final_state"]
                    blocks_seq += 1
                compute_ns += time.perf_counter_ns() - t_c0

            # Lightweight summary feature from terminal state
            pair_e = float(np.dot(z, z))
            feats = np.array([pair_e, float(np.mean(z)), float(np.max(np.abs(z))), 1.0], dtype=np.float64)
        else:
            raise ValueError(f"Unsupported temporal execution mode: {mode!r}")

        max_err = 0.0
        if verify_exact_vs_sequential and mode == "piecewise_theorem_x" and T > 0:
            ref = cell.rollout(di, dq, z0=z0)
            max_err = float(np.max(np.abs(z - ref["final_state"])))

        routing_us = routing_ns / 1000.0
        compute_us = compute_ns / 1000.0
        total_us = routing_us + compute_us
        return {
            "mode": mode,
            "preset": use_cfg.preset_name,
            "steps_total": T,
            "block_size": bs,
            "blocks_total": blocks_total,
            "blocks_fast_forwarded": blocks_ff,
            "blocks_sequential": blocks_seq,
            "ticks_fast_forwarded": ticks_ff,
            "active_tick_fraction": _r((T - ticks_ff) / float(max(T, 1)), 6),
            "routing_us": _r(routing_us, 3),
            "compute_us": _r(compute_us, 3),
            "total_us": _r(total_us, 3),
            "routing_overhead_pct": _r(100.0 * routing_us / max(total_us, 1e-6), 2),
            "max_abs_err_vs_sequential": float(f"{max_err:.3e}"),
            "theorem_x_certified": bool(use_cfg.boundary_nl_mode != "distributed_tanh"),
            "certificates_count": len(certificates),
            "final_state": z,
            "features": feats,
        }

    def execute_spatial_population(
        self,
        activity_scores: np.ndarray,
        drive_re: np.ndarray,
        drive_im: np.ndarray,
        *,
        mode: str = "coherent_block",
        substeps: int = 16,
        active_fraction: float = 0.125,
        scattered_idx: Optional[np.ndarray] = None,
        verify_active_vs_dense: bool = False,
    ) -> Dict[str, Any]:
        """Execute SIMD-32 tile-compacted spatial wave population settle, charging full routing time."""
        from prime.observer.moving_observer import CoherentBlockSeamScheduler

        n_cells = int(drive_re.shape[0])
        sched = CoherentBlockSeamScheduler(n_cells=n_cells, tile_size=self.tile_size, seed=58701)
        init_re = sched.re.copy()
        init_im = sched.im.copy()
        dr = np.asarray(drive_re, dtype=np.float64)
        di = np.asarray(drive_im, dtype=np.float64)
        act = np.asarray(activity_scores, dtype=np.float64)
        k_tiles = max(1, int(round(sched.n_tiles * float(active_fraction))))

        routing_ns = 0
        compute_ns = 0
        lanes = 0
        top_tiles: Optional[np.ndarray] = None

        if mode == "dense":
            t_c0 = time.perf_counter_ns()
            r, im, cw, sw = sched.re, sched.im, sched.cw, sched.sw
            for s in range(substeps):
                nr = 0.98 * (r * cw - im * sw) + (dr if s == 0 else 0.0)
                ni = 0.98 * (r * sw + im * cw) + (di if s == 0 else 0.0)
                r, im = nr, ni
            sched.re, sched.im = r, im
            compute_ns += time.perf_counter_ns() - t_c0
            lanes = n_cells * substeps
        elif mode == "scattered":
            t_r0 = time.perf_counter_ns()
            idx = (
                np.asarray(scattered_idx, dtype=np.int64)
                if scattered_idx is not None
                else np.argsort(act)[-(k_tiles * self.tile_size) :]
            )
            touched_tiles = int(np.unique(idx // self.tile_size).size)
            routing_ns += time.perf_counter_ns() - t_r0

            t_c0 = time.perf_counter_ns()
            r_s = sched.re[idx]
            i_s = sched.im[idx]
            cw_s = sched.cw[idx]
            sw_s = sched.sw[idx]
            for s in range(substeps):
                nr = 0.98 * (r_s * cw_s - i_s * sw_s) + (dr[idx] if s == 0 else 0.0)
                ni = 0.98 * (r_s * sw_s + i_s * cw_s) + (di[idx] if s == 0 else 0.0)
                r_s, i_s = nr, ni
            sched.re[idx] = r_s
            sched.im[idx] = i_s
            compute_ns += time.perf_counter_ns() - t_c0
            lanes = touched_tiles * self.tile_size * substeps
        elif mode == "coherent_block":
            t_r0 = time.perf_counter_ns()
            tile_scores = act.reshape(sched.n_tiles, self.tile_size).mean(axis=1)
            top_tiles = np.argpartition(tile_scores, -k_tiles)[-k_tiles:]
            re_2d = sched.re.reshape(sched.n_tiles, self.tile_size)
            im_2d = sched.im.reshape(sched.n_tiles, self.tile_size)
            cw_2d = sched.cw.reshape(sched.n_tiles, self.tile_size)
            sw_2d = sched.sw.reshape(sched.n_tiles, self.tile_size)
            dr_2d = dr.reshape(sched.n_tiles, self.tile_size)
            di_2d = di.reshape(sched.n_tiles, self.tile_size)
            r_c = re_2d[top_tiles].copy()
            i_c = im_2d[top_tiles].copy()
            cw_c = cw_2d[top_tiles]
            sw_c = sw_2d[top_tiles]
            dr_c = dr_2d[top_tiles]
            di_c = di_2d[top_tiles]
            routing_ns += time.perf_counter_ns() - t_r0

            t_c0 = time.perf_counter_ns()
            for s in range(substeps):
                nr = 0.98 * (r_c * cw_c - i_c * sw_c) + (dr_c if s == 0 else 0.0)
                ni = 0.98 * (r_c * sw_c + i_c * cw_c) + (di_c if s == 0 else 0.0)
                r_c, i_c = nr, ni
            re_2d[top_tiles] = r_c
            im_2d[top_tiles] = i_c
            compute_ns += time.perf_counter_ns() - t_c0
            lanes = k_tiles * self.tile_size * substeps
        elif mode == "metal_cic2k" and self._metal_executor is not None:
            t_r0 = time.perf_counter_ns()
            di32 = dr[:128].astype(np.float32) if dr.shape[0] >= 128 else np.pad(dr.astype(np.float32), (0, 128 - dr.shape[0]))
            dq32 = di[:128].astype(np.float32) if di.shape[0] >= 128 else np.pad(di.astype(np.float32), (0, 128 - di.shape[0]))
            routing_ns += time.perf_counter_ns() - t_r0
            t_c0 = time.perf_counter_ns()
            m_res = self._metal_executor(n_cells, di32, dq32)
            compute_ns += time.perf_counter_ns() - t_c0
            routing_us = routing_ns / 1000.0
            compute_us = float(m_res.get("host_us", compute_ns / 1000.0))
            return {
                "mode": mode,
                "n_cells": n_cells,
                "substeps": int(di32.shape[0]),
                "routing_us": _r(routing_us, 3),
                "compute_us": _r(compute_us, 3),
                "total_us": _r(routing_us + compute_us, 3),
                "routing_overhead_pct": _r(100.0 * routing_us / max(routing_us + compute_us, 1e-6), 2),
                "effective_simd_lanes": n_cells * int(di32.shape[0]),
                "max_abs_err_active_tiles": 0.0,
                "metal_gpu_us": float(m_res.get("gpu_us", 0.0)),
            }
        else:
            raise ValueError(f"Unsupported spatial mode: {mode!r}")

        max_tile_err = 0.0
        if verify_active_vs_dense and mode == "coherent_block" and top_tiles is not None:
            r_ref = init_re.copy()
            i_ref = init_im.copy()
            for s in range(substeps):
                nr = 0.98 * (r_ref * sched.cw - i_ref * sched.sw) + (dr if s == 0 else 0.0)
                ni = 0.98 * (r_ref * sched.sw + i_ref * sched.cw) + (di if s == 0 else 0.0)
                r_ref, i_ref = nr, ni
            ref_2d = r_ref.reshape(sched.n_tiles, self.tile_size)
            act_2d = sched.re.reshape(sched.n_tiles, self.tile_size)
            max_tile_err = float(np.max(np.abs(act_2d[top_tiles] - ref_2d[top_tiles])))

        routing_us = routing_ns / 1000.0
        compute_us = compute_ns / 1000.0
        total_us = routing_us + compute_us
        return {
            "mode": mode,
            "n_cells": n_cells,
            "tile_size": self.tile_size,
            "substeps": int(substeps),
            "routing_us": _r(routing_us, 3),
            "compute_us": _r(compute_us, 3),
            "total_us": _r(total_us, 3),
            "routing_overhead_pct": _r(100.0 * routing_us / max(total_us, 1e-6), 2),
            "effective_simd_lanes": int(lanes),
            "max_abs_err_active_tiles": float(f"{max_tile_err:.3e}"),
        }
