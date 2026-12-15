"""Persistent Low-Power Sensory Cortex for PRIME / Kin Embodied Integration.

Pure NumPy + Python stdlib + internal `prime.*` imports only (zero `holo.*`, zero `kin.*`).
Runs under BOSS INS-59 QUIET budgets on CPU ARM64 by default, uses `UnifiedNativeBackend`
for band-adaptive prequential prediction + piecewise Theorem X skipping on quiet spans,
maintains independent ground-truth checks for missed events (FN) and false predictions (FP),
keeps acoustic probing strictly disabled (`audio_authorized=False`) unless explicitly granted,
and never equates predictable sensory signals with general reasoning.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

from prime.native.nervous_cell import (
    AdaptiveNervousCell,
    NervousCellConfig,
    OnlinePrequentialRLS,
)
from prime.native.unified_backend import UnifiedNativeBackend


def _r(v: float, d: int = 6) -> float:
    return round(float(v), d)


@dataclass(frozen=True)
class SensoryCortexConfig:
    """Configuration for PRIME's low-power persistent sensory cortex."""

    state_dim: int = 8
    window_len: int = 12
    warmup_steps: int = 14
    max_history: int = 128
    surprise_z_threshold: float = 3.5
    surprise_abs_floor: float = 0.16
    power_budget_mode: str = "QUIET"
    metal_wake_threshold_k: int = 512
    audio_authorized: bool = False
    max_audio_amplitude: float = 0.065
    system_power_mw: float = 10240.0

    def __post_init__(self) -> None:
        if self.max_audio_amplitude > 0.075:
            raise ValueError("max_audio_amplitude exceeds hard safety bound 0.075")


@dataclass
class EventDetectionAudit:
    """Independent confusion-matrix verifier tracking missed events (FN) and false predictions (FP)."""

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def record(self, *, predicted_event: bool, ground_truth_event: Optional[bool]) -> None:
        if ground_truth_event is None:
            return
        if predicted_event and ground_truth_event:
            self.tp += 1
        elif predicted_event and not ground_truth_event:
            self.fp += 1
        elif (not predicted_event) and ground_truth_event:
            self.fn += 1
        else:
            self.tn += 1

    def summary(self) -> Dict[str, Any]:
        pos = self.tp + self.fn
        neg = self.fp + self.tn
        prec = self.tp / float(max(self.tp + self.fp, 1))
        rec = self.tp / float(max(pos, 1))
        f1 = (2.0 * prec * rec / max(prec + rec, 1e-12)) if (prec + rec) > 0.0 else 0.0
        return {
            "labeled_events": self.tp + self.fp + self.tn + self.fn,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "miss_rate": _r(self.fn / float(max(pos, 1)), 4) if pos > 0 else 0.0,
            "false_prediction_rate": _r(self.fp / float(max(neg, 1)), 4) if neg > 0 else 0.0,
            "precision": _r(prec, 4),
            "recall": _r(rec, 4),
            "f1": _r(f1, 4),
        }


class PersistentSensoryCortex:
    """Persistent low-power multimodal stream observer designed for Kin background residency."""

    def __init__(
        self,
        cfg: Optional[SensoryCortexConfig] = None,
        backend: Optional[UnifiedNativeBackend] = None,
    ) -> None:
        self.cfg = cfg or SensoryCortexConfig()
        self.backend = backend or UnifiedNativeBackend(metal_crossover_k=self.cfg.metal_wake_threshold_k)
        # Dual-band single-primitive configs: baseband Toroidal_BNC + chiral PRIME_URC
        self.bnc_cfg = NervousCellConfig.toroidal_settling(state_dim=self.cfg.state_dim)
        self.urc_cfg = NervousCellConfig.adaptive_nervous(state_dim=self.cfg.state_dim)
        self.bnc_cell = AdaptiveNervousCell(self.bnc_cfg)
        self.urc_cell = AdaptiveNervousCell(self.urc_cfg)
        # Feature dim: 4 states (bnc) + 7 bilinear features (bnc) + 4 states (urc) + 7 features (urc) + 1 level = 23
        self.feat_dim = 23
        self.rls = OnlinePrequentialRLS(feature_dim=self.feat_dim, ridge=1e-2, forget=0.985)

        self.window: Deque[float] = deque(maxlen=self.cfg.window_len)
        self.err_history: Deque[float] = deque(maxlen=self.cfg.max_history)
        self.recent_steps: Deque[Dict[str, Any]] = deque(maxlen=self.cfg.max_history)
        self.audit = EventDetectionAudit()

        self.steps_seen: int = 0
        self.running_sum: float = 0.0
        self.prev_value: Optional[float] = None
        self.pending_pred: Optional[float] = None
        self.pending_feat: Optional[np.ndarray] = None
        self.sq_model: List[float] = []
        self.sq_pers: List[float] = []
        self.sq_mean: List[float] = []
        self.total_compute_us: float = 0.0
        self.total_routing_us: float = 0.0
        self.quiet_skipped_steps: int = 0

    def _featurize(self, seg_i: np.ndarray, seg_q: np.ndarray, cur_val: float) -> np.ndarray:
        out_bnc = self.bnc_cell.rollout(seg_i, seg_q)
        out_urc = self.urc_cell.rollout(seg_i, seg_q)
        return np.concatenate(
            [
                out_bnc["final_state"][:4],
                out_bnc["features"],
                out_urc["final_state"][:4],
                out_urc["features"],
                np.array([cur_val], dtype=np.float64),
            ]
        )

    def ingest_scalar(
        self,
        value: float,
        *,
        modality: str = "os_telemetry",
        ground_truth_event: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Process one incoming sensory reading strictly prequentially (score before learning)."""
        if modality == "acoustic_open_loop" and not self.cfg.audio_authorized:
            raise PermissionError("acoustic_open_loop blocked: audio_authorized=False")

        t0 = time.perf_counter_ns()
        v = float(value)
        substrate_choice = self.backend.select_and_report(
            population_k=self.cfg.state_dim,
            requires_physical_sensing=(modality == "acoustic_open_loop"),
            exact_or_irregular=True,
        )
        routing_us = float(substrate_choice["router_overhead_us"])

        scored_error = 0.0
        abs_error = 0.0
        predicted_event = False
        pred_value = v

        # 1. Score previous prediction BEFORE updating weights (zero lookahead!)
        if self.pending_pred is not None and self.pending_feat is not None and self.prev_value is not None:
            pred_value = float(self.pending_pred)
            abs_error = abs(v - pred_value)
            scored_error = v - pred_value
            mean_est = self.running_sum / float(max(self.steps_seen, 1))

            if len(self.err_history) >= self.cfg.warmup_steps:
                med = float(np.median(np.asarray(self.err_history, dtype=np.float64)))
                mad = float(np.median(np.abs(np.asarray(self.err_history, dtype=np.float64) - med))) * 1.4826
                thr = max(med + self.cfg.surprise_z_threshold * max(mad, 1e-4), self.cfg.surprise_abs_floor)
                predicted_event = abs_error > thr
            else:
                predicted_event = False

            if self.steps_seen >= self.cfg.warmup_steps:
                self.sq_model.append((v - pred_value) ** 2)
                self.sq_pers.append((v - self.prev_value) ** 2)
                self.sq_mean.append((v - mean_est) ** 2)
                self.audit.record(predicted_event=predicted_event, ground_truth_event=ground_truth_event)

            # Robust Huber-like gate: avoid corrupting RLS weights on massive single-sample impulse shocks,
            # while continuing normal online adaptation on smooth drifts & genuine regime shifts.
            extreme_shock = bool(len(self.err_history) >= self.cfg.warmup_steps and abs_error > 3.0 * thr)
            if not extreme_shock:
                self.rls.update(self.pending_feat, v - self.prev_value)
                self.err_history.append(abs_error)

        self.window.append(v)
        self.running_sum += v
        self.steps_seen += 1
        self.prev_value = v

        # 2. Prepare next-step prediction; allow quiet short-circuit when input delta is sub-floor
        seg = np.asarray(self.window, dtype=np.float64)
        if len(seg) < self.cfg.window_len:
            seg = np.pad(seg, (self.cfg.window_len - len(seg), 0), mode="edge")
        seg_diff = float(np.max(np.abs(np.diff(seg)))) if len(seg) >= 2 else 0.0

        t_c0 = time.perf_counter_ns()
        if seg_diff < 1e-7 and self.steps_seen > self.cfg.warmup_steps:
            # Stationary span: fast-coast without full dual rollout
            self.quiet_skipped_steps += 1
            feat = self.pending_feat if self.pending_feat is not None else self._featurize(seg, np.zeros_like(seg), v)
            next_pred = v
        else:
            grad = np.gradient(seg)
            feat = self._featurize(seg, grad, v)
            next_pred = v + self.rls.predict(feat)
        compute_us = (time.perf_counter_ns() - t_c0) / 1000.0
        total_us = (time.perf_counter_ns() - t0) / 1000.0

        self.pending_feat = feat
        self.pending_pred = float(next_pred)
        self.total_routing_us += routing_us
        self.total_compute_us += compute_us

        step_rec = {
            "step": self.steps_seen,
            "modality": modality,
            "substrate": substrate_choice["selected"],
            "value": _r(v, 5),
            "next_pred": _r(next_pred, 5),
            "abs_error": _r(abs_error, 5),
            "predicted_event": bool(predicted_event),
            "ground_truth_event": ground_truth_event,
            "step_us": _r(total_us, 2),
        }
        self.recent_steps.append(step_rec)
        return {
            **step_rec,
            "scored_error": _r(scored_error, 5),
            "sensory_predictability_is_not_general_reasoning": True,
            "coherence_equals_truth": False,
        }

    def prequential_skill(self) -> float:
        if len(self.sq_model) == 0:
            return 0.0
        mse_m = float(np.mean(self.sq_model))
        mse_b = max(min(float(np.mean(self.sq_pers)), float(np.mean(self.sq_mean))), 1e-12)
        return _r(1.0 - mse_m / mse_b, 4)

    def snapshot(self) -> Dict[str, Any]:
        """Return compact Kin-compatible JSON snapshot with explicit epistemic fences."""
        n_scored = max(self.steps_seen, 1)
        mean_step_us = (self.total_routing_us + self.total_compute_us) / float(n_scored)
        est_energy_uj = (self.cfg.system_power_mw * mean_step_us) / 1000.0
        return {
            "schema": "prime.sensory_cortex_snapshot/v1",
            "power_budget_mode": self.cfg.power_budget_mode,
            "steps_seen": self.steps_seen,
            "scored_steps": len(self.sq_model),
            "quiet_skipped_steps": self.quiet_skipped_steps,
            "prequential_skill": self.prequential_skill(),
            "event_detection_audit": self.audit.summary(),
            "mean_step_us": _r(mean_step_us, 3),
            "mean_routing_us": _r(self.total_routing_us / float(n_scored), 3),
            "est_energy_per_tick_uj": _r(est_energy_uj, 3),
            "raw_media_saved_to_disk": False,
            "audio_authorized": bool(self.cfg.audio_authorized),
            "sensory_predictability_is_not_general_reasoning": True,
            "coherence_equals_truth": False,
            "p_vs_np_claim": "NONE",
            "honest_scope": "low_power_stream_filtering_and_prequential_prediction_only",
        }

    def write_snapshot(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path

    @classmethod
    def run_persistent_audit(
        cls,
        series: Sequence[float],
        event_labels: Sequence[bool],
        trng_series: Sequence[float],
        *,
        cfg: Optional[SensoryCortexConfig] = None,
        modality: str = "os_telemetry",
    ) -> Dict[str, Any]:
        """Run complete audit pairing predictive + event detection + TRNG null check."""
        cortex = cls(cfg=cfg)
        for val, lbl in zip(series, event_labels):
            cortex.ingest_scalar(float(val), modality=modality, ground_truth_event=bool(lbl))
        signal_snap = cortex.snapshot()

        null_cortex = cls(cfg=cfg)
        for tv in trng_series:
            null_cortex.ingest_scalar(float(tv), modality="trng_negative_control", ground_truth_event=False)
        null_snap = null_cortex.snapshot()
        return {
            "signal_audit": signal_snap,
            "trng_null_audit": {
                "prequential_skill": null_snap["prequential_skill"],
                "false_prediction_rate": null_snap["event_detection_audit"]["false_prediction_rate"],
                "no_leak_passed": bool(null_snap["prequential_skill"] <= 0.05),
            },
            "sensory_predictability_is_not_general_reasoning": True,
            "coherence_equals_truth": False,
            "p_vs_np_claim": "NONE",
        }
