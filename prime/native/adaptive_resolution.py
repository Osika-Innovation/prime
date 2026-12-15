"""Adaptive Multi-Resolution Sensing, Bounded Latency, Conformal Uncertainty
& Semantic Gravity Selective Memory (`prime.native.adaptive_resolution`).

Pure NumPy + Python stdlib + internal `prime.*` imports only (zero cross-repo
imports, zero absolute user paths). Designed for BOSS INS-59 QUIET CPU
residency inside canonical PRIME / Kin.

Core principles enforced in code:
  1. `predicted_quietness_is_not_certified_absence = True`:
     Never confuse a quiet low-power forecast with certified absence of an
     isolated modality shock. Run ultra-cheap `LOW` sentinels every tick and
     escalate `LOW -> MED -> HIGH` on surprise, calibrated uncertainty
     exceedance, Semantic Gravity novelty, cross-channel alert, or latency SLA.
  2. Bounded observation latency & calibrated split-conformal uncertainty:
     Tracks explicit `max_detection_latency_ticks`, `max_high_res_refresh_ticks`,
     sliding-window conformal interval coverage, Brier score, and 5-bin ECE.
  3. Semantic Gravity Fields & selective memory commitment:
     Projects sensory windows onto `S^15` (`JEPA_DIM = 16`), compresses recurring
     verified environmental regimes into SHA-256-verified `CompressedSensoryOperator`
     instances + exportable `ExecutableGene` / `EpistemicGenome` entries,
     invalidates assumptions cleanly on drift, and keeps unfamiliar observations
     in `unfamiliar_learning_buffer` without ever committing random noise.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene, JEPA_DIM
from prime.minimal.genome import EpistemicGenome
from prime.native.nervous_cell import (
    AdaptiveNervousCell,
    NervousCellConfig,
    OnlinePrequentialRLS,
)


def _r(v: float, d: int = 6) -> float:
    rv = round(float(v), d)
    return 0.0 if rv == 0.0 else rv


def _canon_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ResolutionTier(str, Enum):
    """Per-tick observation resolution tier (`SKIPPED` allowed only in baseline control)."""

    SKIPPED = "skipped"
    LOW = "low"
    MED = "med"
    HIGH = "high"


@dataclass(frozen=True)
class ModalityResolutionSpec:
    """Declarative multi-resolution resource, latency, and uncertainty SLA per modality."""

    name: str
    modality: str
    energy_uj_by_tier: Dict[str, float]
    sample_budget_by_tier: Dict[str, int]
    always_on_baseline: bool = True
    max_detection_latency_ticks: int = 1
    max_high_res_refresh_ticks: int = 12
    max_staleness_ms: float = 1200.0
    uncertainty_budget: float = 0.22
    low_res_trigger_z: float = 3.0
    low_res_abs_floor: float = 0.12
    requires_consent: bool = True
    consented_lab_only: bool = True

    def __post_init__(self) -> None:
        if not self.consented_lab_only:
            raise PermissionError("Sensory resolution specs must preserve consented_lab_only=True")
        for tier in ("low", "med", "high"):
            if tier not in self.energy_uj_by_tier or tier not in self.sample_budget_by_tier:
                raise ValueError(f"Spec {self.name!r} missing tier {tier!r}")
        e_low = float(self.energy_uj_by_tier["low"])
        e_med = float(self.energy_uj_by_tier["med"])
        e_high = float(self.energy_uj_by_tier["high"])
        if not (0.0 <= e_low < e_med < e_high):
            raise ValueError(f"Spec {self.name!r} energy_uj_by_tier must satisfy 0 <= low < med < high")
        if int(self.max_detection_latency_ticks) < 1 or int(self.max_high_res_refresh_ticks) < 1:
            raise ValueError("Latency and refresh bounds must be >= 1 tick")


class ModalityUncertaintyCalibrator:
    """Prequential sliding-window split-conformal residual & probability calibrator."""

    def __init__(
        self,
        *,
        window_size: int = 48,
        target_alpha: float = 0.10,
        warmup_samples: int = 10,
        prior_half_width: float = 0.16,
        min_half_width: float = 1e-4,
        shock_freeze_mult: float = 3.5,
    ) -> None:
        self.window_size = max(8, int(window_size))
        self.target_alpha = min(0.49, max(0.01, float(target_alpha)))
        self.warmup_samples = max(4, int(warmup_samples))
        self.prior_half_width = float(prior_half_width)
        self.min_half_width = float(min_half_width)
        self.shock_freeze_mult = float(shock_freeze_mult)

        self.residuals: Deque[float] = deque(maxlen=self.window_size)
        self.covered_flags: List[bool] = []
        self.half_widths: List[float] = []
        self.pred_probs: List[float] = []
        self.true_events: List[bool] = []

    def current_half_width(self) -> float:
        """Finite-sample conformal quantile half-width before seeing next observation."""
        n = len(self.residuals)
        if n < self.warmup_samples:
            return self.prior_half_width
        ordered = sorted(self.residuals)
        q_level = ((n + 1) * (1.0 - self.target_alpha)) / float(n)
        idx = min(n - 1, max(0, int(math.ceil(q_level * n)) - 1))
        return max(float(ordered[idx]), self.min_half_width)

    def event_probability(
        self, abs_err: float, half_width: float, *, threshold: Optional[float] = None
    ) -> float:
        """Calibrated event probability anchored to conformal scale & anomaly threshold."""
        eff_scale = max(float(threshold) if threshold is not None else 2.2 * float(half_width), 2.2 * float(half_width), 0.08)
        ratio = float(abs_err) / eff_scale
        logit = min(18.0, max(-18.0, 5.5 * (ratio - 1.05)))
        p = 1.0 / (1.0 + math.exp(-logit))
        return min(1.0 - 1e-4, max(1e-4, p))

    def score_and_update(
        self,
        abs_err: float,
        *,
        ground_truth_event: Optional[bool] = None,
        freeze_on_shock: bool = True,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Score empirical conformal coverage and event probability BEFORE updating buffer."""
        q_before = self.current_half_width()
        err = max(0.0, float(abs_err))
        covered = bool(err <= q_before)
        p_event = self.event_probability(err, q_before, threshold=threshold)

        if len(self.residuals) >= self.warmup_samples:
            self.covered_flags.append(covered)
            self.half_widths.append(q_before)
            if ground_truth_event is not None:
                self.pred_probs.append(p_event)
                self.true_events.append(bool(ground_truth_event))

        shock = bool(
            freeze_on_shock
            and len(self.residuals) >= self.warmup_samples
            and err > self.shock_freeze_mult * max(q_before, self.prior_half_width * 0.25)
        )
        if not shock:
            self.residuals.append(err)

        return {
            "conformal_half_width": _r(q_before, 6),
            "covered": covered,
            "event_probability": _r(p_event, 6),
            "shock_frozen_update": shock,
        }

    def summary(self) -> Dict[str, Any]:
        n_cov = len(self.covered_flags)
        emp_cov = (sum(1 for f in self.covered_flags if f) / float(n_cov)) if n_cov > 0 else 1.0
        mean_hw = (sum(self.half_widths) / float(n_cov)) if n_cov > 0 else self.prior_half_width

        n_prob = len(self.pred_probs)
        if n_prob > 0:
            y = np.asarray([1.0 if t else 0.0 for t in self.true_events], dtype=np.float64)
            p = np.asarray(self.pred_probs, dtype=np.float64)
            brier = float(np.mean((p - y) ** 2))
            base_rate = float(np.mean(y))
            brier_clim = max(float(np.mean((base_rate - y) ** 2)), 1e-9)
            brier_skill = 1.0 - (brier / brier_clim) if base_rate > 0.0 and base_rate < 1.0 else (1.0 - brier)
            ece = 0.0
            for b in range(5):
                lo, hi = b * 0.2, (b + 1) * 0.2 + (1e-9 if b == 4 else 0.0)
                mask = (p >= lo) & (p < hi)
                cnt = int(np.sum(mask))
                if cnt > 0:
                    ece += (cnt / float(n_prob)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
        else:
            brier = 0.0
            brier_skill = 0.0
            ece = 0.0

        return {
            "nominal_coverage": _r(1.0 - self.target_alpha, 4),
            "empirical_coverage": _r(emp_cov, 4),
            "scored_coverage_count": n_cov,
            "mean_half_width": _r(mean_hw, 6),
            "brier_score": _r(brier, 6),
            "brier_skill": _r(brier_skill, 4),
            "expected_calibration_error": _r(ece, 6),
        }


def embed_window_s15(window: Sequence[float], modality_idx: int = 0) -> np.ndarray:
    """Deterministic phase-invariant projection of a sensory window onto unit sphere S^15."""
    w = np.asarray(window, dtype=np.float64)
    if w.size < 4:
        w = np.pad(w, (max(0, 4 - w.size), 0), mode="edge")
    n = w.size
    mean_v = float(np.mean(w))
    centered = w - mean_v
    scale = float(np.std(centered))
    normed = centered / max(scale, 1e-4)

    # First & second difference energy ratios (phase-invariant dynamic regime signature)
    d1 = np.diff(normed)
    d2 = np.diff(normed, n=2) if n >= 3 else np.zeros(1, dtype=np.float64)
    rms_d1 = float(np.sqrt(np.mean(d1 * d1))) if d1.size else 0.0
    rms_d2 = float(np.sqrt(np.mean(d2 * d2))) if d2.size else 0.0

    # Phase-invariant spectral magnitudes over normalized residual
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    p1 = math.hypot(float(np.mean(normed * np.cos(angles))), float(np.mean(normed * np.sin(angles))))
    p2 = math.hypot(float(np.mean(normed * np.cos(2.0 * angles))), float(np.mean(normed * np.sin(2.0 * angles))))
    p3 = math.hypot(float(np.mean(normed * np.cos(3.0 * angles))), float(np.mean(normed * np.sin(3.0 * angles))))

    denom = max(float(np.dot(normed, normed)), 1e-8)
    ac1 = float(np.dot(normed[1:], normed[:-1]) / denom)
    ac2 = float(np.dot(normed[2:], normed[:-2]) / denom) if n >= 3 else 0.0
    ac3 = float(np.dot(normed[3:], normed[:-3]) / denom) if n >= 4 else 0.0
    kurt_proxy = float(np.mean(normed ** 4))

    z = np.zeros(JEPA_DIM, dtype=np.float64)
    z[0] = math.tanh(mean_v * 0.75)
    z[1] = math.tanh(scale * 3.0)
    z[2] = math.tanh(rms_d1 * 1.5)
    z[3] = math.tanh(rms_d2 * 1.5)
    z[4] = min(1.0, 2.0 * p1)
    z[5] = min(1.0, 2.0 * p2)
    z[6] = min(1.0, 2.0 * p3)
    z[7] = math.tanh(ac1 * 1.5)
    z[8] = math.tanh(ac2 * 1.5)
    z[9] = math.tanh(ac3 * 1.5)
    z[10] = math.tanh((kurt_proxy - 1.5) * 0.5)
    z[11] = math.tanh(float(np.max(np.abs(centered))) * 2.0)
    sector = int(modality_idx) % 4
    z[12 + sector] = 0.45

    nrm = float(np.linalg.norm(z))
    if nrm <= 1e-12:
        z[0] = 1.0
        return z
    return z / nrm


def _basis6(window: Sequence[float]) -> np.ndarray:
    """Compact 6-parameter affine + short-lag AR feature basis."""
    w = np.asarray(window, dtype=np.float64)
    if w.size < 3:
        w = np.pad(w, (max(0, 3 - w.size), 0), mode="edge")
    return np.array(
        [1.0, float(w[-1]), float(w[-2]), float(w[-3]), float(w[-1] - w[-2]), float(np.mean(w))],
        dtype=np.float64,
    )


@dataclass
class CompressedSensoryOperator:
    """Verified compact predictive operator compressed from recurring sensory episodes."""

    operator_id: str
    modality: str
    centroid_s15: np.ndarray
    weights: np.ndarray
    validity_cos_min: float
    heldout_skill: float
    baseline_tolerance: float
    compression_ratio: float
    mass: float
    assumption_tag: str
    cert_sha256: str
    reuse_count: int = 0
    consecutive_drift_violations: int = 0
    active: bool = True

    def predict_next(self, window: Sequence[float]) -> float:
        return float(np.dot(self.weights, _basis6(window)))

    def to_executable_gene(self) -> ExecutableGene:
        """Export as a content-addressed Bank-1 PRIME `ExecutableGene`."""
        r = 6
        R_enc = np.eye(r, dtype=np.float64)
        Q_core = np.zeros((r, r), dtype=np.float64)
        Q_core[0, :] = np.asarray(self.weights, dtype=np.float64)
        D_read = np.zeros(r, dtype=np.float64)
        D_read[0] = 1.0
        norm_Q = float(np.linalg.norm(Q_core, ord=2))
        rho_Q = float(np.max(np.abs(np.linalg.eigvals(Q_core))))
        return ExecutableGene(
            gene_id=self.operator_id,
            family="compressed_sensory_operator",
            adapter_kind="linear",
            ambient_dim=r,
            reduced_rank=r,
            R_enc=R_enc,
            Q_core=Q_core,
            D_read=D_read,
            delta_intertwine=0.0,
            norm_Q=norm_Q,
            rho_Q=rho_Q,
            c_disc_flops=6 * 12 * 2,
            c_fast_base_flops=12,
            c_ambient_flops=6 * 20,
            origin_agent="antigravity-eml-adaptive-res",
            lean_anchor="AdaptiveNervousSystemBounds.theorem_x_affine_fast_forward_exact",
            jepa_z=np.asarray(self.centroid_s15, dtype=np.float64),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operator_id": self.operator_id,
            "modality": self.modality,
            "validity_cos_min": _r(self.validity_cos_min, 4),
            "heldout_skill": _r(self.heldout_skill, 4),
            "baseline_tolerance": _r(self.baseline_tolerance, 6),
            "compression_ratio": _r(self.compression_ratio, 3),
            "mass": _r(self.mass, 4),
            "assumption_tag": self.assumption_tag,
            "cert_sha256": self.cert_sha256,
            "reuse_count": int(self.reuse_count),
            "active": bool(self.active),
        }


class SemanticGravityMemory:
    """Selective sensory memory commitment anchored on S^15 Semantic Gravity & EpistemicGenome.

    - Recurring verified environmental patterns condense into SHA-256-verified
      `CompressedSensoryOperator` attractors (+ `ExecutableGene` + `EpistemicGenome` entries).
    - Unfamiliar / OOD / noisy windows stay in `unfamiliar_learning_buffer` (Bank-2 staging),
      and TRNG/random streams fail held-out skill verification (`0` operators committed).
    - Real regime drift (`>= 3` consecutive violations inside a basin) surgically invalidates
      ONLY that operator's assumption tag inside `EpistemicGenome` (`NEEDS_REPAIR`).
    """

    def __init__(
        self,
        *,
        min_recurrence_windows: int = 20,
        cluster_cos_min: float = 0.90,
        min_commit_skill: float = 0.45,
        max_unfamiliar_buffer: int = 120,
    ) -> None:
        self.min_recurrence_windows = max(12, int(min_recurrence_windows))
        self.cluster_cos_min = float(cluster_cos_min)
        self.min_commit_skill = float(min_commit_skill)
        self.genome = EpistemicGenome()
        self.operators: Dict[str, CompressedSensoryOperator] = {}
        self.exported_genes: Dict[str, ExecutableGene] = {}
        self.unfamiliar_learning_buffer: Deque[Dict[str, Any]] = deque(maxlen=max(32, int(max_unfamiliar_buffer)))

        self.verified_operator_hits: int = 0
        self.invalidated_operator_count: int = 0
        self.refused_commit_attempts: int = 0
        self.total_observed: int = 0

    def gravity_field_eval(
        self,
        z_s15: np.ndarray,
        window: Sequence[float],
        modality: str,
    ) -> Dict[str, Any]:
        """Compute Semantic Gravity potential and closest active operator for `modality`."""
        potential = 0.0
        best_op: Optional[CompressedSensoryOperator] = None
        best_cos = -1.0
        best_pull = 0.0
        for op in self.operators.values():
            if (not op.active) or op.modality != modality:
                continue
            cos_sim = float(np.dot(z_s15, op.centroid_s15))
            pos_cos = max(0.0, cos_sim)
            pull = float(op.mass) * (pos_cos * pos_cos)
            potential -= pull
            if cos_sim > best_cos:
                best_cos = cos_sim
                best_pull = pull
                best_op = op

        if best_op is not None and best_cos >= best_op.validity_cos_min:
            pred = best_op.predict_next(window)
            return {
                "in_verified_basin": True,
                "matched_operator_id": best_op.operator_id,
                "cosine_similarity": _r(best_cos, 6),
                "gravity_potential": _r(potential, 6),
                "best_pull": _r(best_pull, 6),
                "operator_prediction": pred,
            }
        return {
            "in_verified_basin": False,
            "matched_operator_id": "NONE",
            "cosine_similarity": _r(max(0.0, best_cos), 6),
            "gravity_potential": _r(potential, 6),
            "best_pull": _r(best_pull, 6),
            "operator_prediction": 0.0,
        }

    def observe_and_maybe_commit(
        self,
        *,
        window: Sequence[float],
        next_value: float,
        modality: str,
        modality_idx: int,
        is_event: bool = False,
    ) -> Dict[str, Any]:
        """Route one complete window through Semantic Gravity evaluation & selective commitment."""
        self.total_observed += 1
        w_arr = np.asarray(window, dtype=np.float64)
        z = embed_window_s15(w_arr, modality_idx=modality_idx)
        grav = self.gravity_field_eval(z, w_arr, modality)

        action = "RETAINED_UNFAMILIAR"
        committed_id = ""
        invalidated_id = ""

        if grav["in_verified_basin"]:
            op = self.operators[grav["matched_operator_id"]]
            err = abs(float(next_value) - float(grav["operator_prediction"]))
            if (not is_event) and err <= max(op.baseline_tolerance * 2.5, 0.08):
                op.reuse_count += 1
                op.consecutive_drift_violations = 0
                op.mass = min(8.0, op.mass + 0.04)
                self.verified_operator_hits += 1
                action = "VERIFIED_OPERATOR_HIT"
            elif is_event:
                self.unfamiliar_learning_buffer.append(
                    {
                        "modality": modality,
                        "z": z,
                        "feat": _basis6(w_arr),
                        "last": float(w_arr[-1]),
                        "target": float(next_value),
                        "is_event": True,
                        "attempts": 0,
                    }
                )
            else:
                op.consecutive_drift_violations += 1
                if op.consecutive_drift_violations >= 3:
                    op.active = False
                    self.genome.invalidate_assumption(
                        op.assumption_tag,
                        evidence=f"regime_drift_err={err:.5f}_on_{modality}",
                    )
                    self.invalidated_operator_count += 1
                    invalidated_id = op.operator_id
                    action = "INVALIDATED_DRIFT_TO_BUFFER"
                self.unfamiliar_learning_buffer.append(
                    {
                        "modality": modality,
                        "z": z,
                        "feat": _basis6(w_arr),
                        "last": float(w_arr[-1]),
                        "target": float(next_value),
                        "is_event": False,
                        "attempts": 0,
                    }
                )
        else:
            self.unfamiliar_learning_buffer.append(
                {
                    "modality": modality,
                    "z": z,
                    "feat": _basis6(w_arr),
                    "last": float(w_arr[-1]),
                    "target": float(next_value),
                    "is_event": bool(is_event),
                    "attempts": 0,
                }
            )
            committed_id = self._try_commit_for_modality(modality)
            if committed_id:
                action = "COMMITTED_NEW_OPERATOR"

        return {
            "action": action,
            "in_verified_basin": bool(grav["in_verified_basin"]),
            "matched_operator_id": grav["matched_operator_id"],
            "gravity_potential": grav["gravity_potential"],
            "committed_operator_id": committed_id,
            "invalidated_operator_id": invalidated_id,
        }

    def _try_commit_for_modality(self, modality: str) -> str:
        """Condense a tight held-out-verified cluster from `unfamiliar_learning_buffer`."""
        indices = [
            idx
            for idx, item in enumerate(self.unfamiliar_learning_buffer)
            if item["modality"] == modality and (not item["is_event"]) and int(item["attempts"]) < 3
        ]
        if len(indices) < self.min_recurrence_windows:
            return ""

        buf_list = list(self.unfamiliar_learning_buffer)
        # Anchor candidate cluster around most recent non-event window
        anchor_z = buf_list[indices[-1]]["z"]
        cluster_idx = [
            idx for idx in indices if float(np.dot(buf_list[idx]["z"], anchor_z)) >= self.cluster_cos_min
        ]
        if len(cluster_idx) < self.min_recurrence_windows:
            return ""

        n_tot = len(cluster_idx)
        n_train = max(10, int(0.60 * n_tot))
        if n_tot - n_train < 6:
            return ""

        X_tr = np.asarray([buf_list[i]["feat"] for i in cluster_idx[:n_train]], dtype=np.float64)
        y_tr = np.asarray([buf_list[i]["target"] for i in cluster_idx[:n_train]], dtype=np.float64)
        X_va = np.asarray([buf_list[i]["feat"] for i in cluster_idx[n_train:]], dtype=np.float64)
        y_va = np.asarray([buf_list[i]["target"] for i in cluster_idx[n_train:]], dtype=np.float64)
        last_va = np.asarray([buf_list[i]["last"] for i in cluster_idx[n_train:]], dtype=np.float64)

        xtx = np.einsum("ni,nj->ij", X_tr, X_tr) + 1e-4 * np.eye(6, dtype=np.float64)
        xty = np.einsum("ni,n->i", X_tr, y_tr)
        weights = np.linalg.solve(xtx, xty)

        preds_va = np.einsum("ni,i->n", X_va, weights)
        mse_model = float(np.mean((y_va - preds_va) ** 2))
        mse_pers = float(np.mean((y_va - last_va) ** 2))
        mse_mean = float(np.mean((y_va - float(np.mean(y_va))) ** 2))
        mse_base = max(min(mse_pers, mse_mean), 1e-12)
        heldout_skill = 1.0 - (mse_model / mse_base)

        if heldout_skill < self.min_commit_skill or mse_model > 0.02:
            self.refused_commit_attempts += 1
            for i in cluster_idx:
                buf_list[i]["attempts"] = int(buf_list[i]["attempts"]) + 1
            self.unfamiliar_learning_buffer = deque(buf_list, maxlen=self.unfamiliar_learning_buffer.maxlen)
            return ""

        Z_cluster = np.asarray([buf_list[i]["z"] for i in cluster_idx], dtype=np.float64)
        centroid = np.mean(Z_cluster, axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        mae_va = float(np.mean(np.abs(y_va - preds_va)))

        op_num = len(self.operators) + 1
        op_id = f"sg_op_{modality}_{op_num}"
        assumption_tag = f"STATIONARY_HARMONIC_BASIN_{modality}_{op_num}".upper()
        raw_bytes = len(cluster_idx) * 12 * 8
        op_bytes = (16 + 6) * 8
        comp_ratio = raw_bytes / float(op_bytes)

        cert_payload = {
            "operator_id": op_id,
            "modality": modality,
            "weights": [round(float(w), 10) + 0.0 for w in weights],
            "centroid_s15": [round(float(c), 10) + 0.0 for c in centroid],
            "heldout_skill": round(float(heldout_skill), 6),
        }
        cert_sha = _canon_sha256(cert_payload)
        op = CompressedSensoryOperator(
            operator_id=op_id,
            modality=modality,
            centroid_s15=centroid,
            weights=weights,
            validity_cos_min=self.cluster_cos_min - 0.04,
            heldout_skill=heldout_skill,
            baseline_tolerance=max(mae_va * 2.5, 0.04),
            compression_ratio=comp_ratio,
            mass=1.0 + heldout_skill,
            assumption_tag=assumption_tag,
            cert_sha256=cert_sha,
        )
        gene = op.to_executable_gene()
        if not gene.verify_integrity():
            raise AssertionError(f"ExecutableGene integrity failure for {op_id}")

        self.genome.promote(
            gene_id=op_id,
            kind="DISCOVERED_MODE",
            payload=op.to_dict(),
            assumptions=[assumption_tag],
            cert_sha256=cert_sha,
            verifier_passed=True,
        )
        self.operators[op_id] = op
        self.exported_genes[op_id] = gene

        # Remove compressed cluster windows while retaining genuine unfamiliar/event observations
        remove_set = set(cluster_idx)
        kept = [item for idx, item in enumerate(buf_list) if idx not in remove_set]
        self.unfamiliar_learning_buffer = deque(kept, maxlen=self.unfamiliar_learning_buffer.maxlen)
        return op_id

    def summary(self) -> Dict[str, Any]:
        active_ops = [op for op in self.operators.values() if op.active]
        return {
            "total_observed_windows": int(self.total_observed),
            "committed_operator_count": len(self.operators),
            "active_operator_count": len(active_ops),
            "invalidated_operator_count": int(self.invalidated_operator_count),
            "verified_operator_hits": int(self.verified_operator_hits),
            "refused_commit_attempts": int(self.refused_commit_attempts),
            "unfamiliar_learning_buffer_count": len(self.unfamiliar_learning_buffer),
            "exported_executable_gene_ids": sorted(self.exported_genes.keys()),
            "genome_status": {gid: self.genome.genes[gid].status for gid in sorted(self.genome.genes.keys())},
            "operators": [op.to_dict() for op in self.operators.values()],
        }


@dataclass
class _ChannelRuntime:
    """Internal per-modality dual-band prequential state (zero lookahead)."""

    spec: ModalityResolutionSpec
    modality_idx: int
    bnc_cell: AdaptiveNervousCell
    urc_cell: AdaptiveNervousCell
    rls: OnlinePrequentialRLS
    calibrator: ModalityUncertaintyCalibrator
    window: Deque[float]
    err_history: Deque[float]
    prev_value: Optional[float] = None
    pending_pred: Optional[float] = None
    pending_feat: Optional[np.ndarray] = None
    ticks_since_high_res: int = 0
    max_observed_high_res_staleness: int = 0
    last_tier: ResolutionTier = ResolutionTier.LOW
    last_abs_error: float = 0.0
    last_predicted_event: bool = False
    pending_event_onset_tick: Optional[int] = None


class AdaptiveResolutionController:
    """Unified Adaptive Multi-Resolution Controller comparing `adaptive_resolution` against
    `always_high_res` and `naive_polling_skip` under bounded latency and calibrated uncertainty.
    """

    def __init__(
        self,
        specs: Sequence[ModalityResolutionSpec],
        *,
        window_len: int = 12,
        warmup_steps: int = 12,
        heartbeat_every: int = 8,
        policy: str = "adaptive_resolution",
        commit_learned_operators: bool = True,
    ) -> None:
        if policy not in ("always_high_res", "naive_polling_skip", "adaptive_resolution"):
            raise ValueError(f"Unsupported policy: {policy!r}")
        self.specs: List[ModalityResolutionSpec] = list(specs)
        self.window_len = max(6, int(window_len))
        self.warmup_steps = max(6, int(warmup_steps))
        self.heartbeat_every = max(1, int(heartbeat_every))
        self.policy = policy
        self.commit_learned_operators = bool(commit_learned_operators)
        self.gravity_memory = SemanticGravityMemory()

        self.runtimes: Dict[str, _ChannelRuntime] = {}
        self.tier_counts: Dict[str, Dict[str, int]] = {}
        self.escalation_reasons: Dict[str, int] = {
            "low_res_surprise": 0,
            "uncertainty_exceedance": 0,
            "semantic_gravity_novelty": 0,
            "cross_channel_alert": 0,
            "latency_sla": 0,
        }
        for idx, sp in enumerate(self.specs):
            bnc = AdaptiveNervousCell(NervousCellConfig.toroidal_settling(state_dim=8))
            urc = AdaptiveNervousCell(NervousCellConfig.adaptive_nervous(state_dim=8))
            cal = ModalityUncertaintyCalibrator(warmup_samples=max(6, self.warmup_steps - 2))
            self.runtimes[sp.name] = _ChannelRuntime(
                spec=sp,
                modality_idx=idx,
                bnc_cell=bnc,
                urc_cell=urc,
                rls=OnlinePrequentialRLS(feature_dim=23, ridge=1e-2, forget=0.985),
                calibrator=cal,
                window=deque(maxlen=self.window_len),
                err_history=deque(maxlen=96),
            )
            self.tier_counts[sp.name] = {"low": 0, "med": 0, "high": 0, "skipped": 0}

        self.ticks: int = 0
        self.tp: int = 0
        self.fp: int = 0
        self.tn: int = 0
        self.fn: int = 0
        self.detection_latencies_ticks: List[int] = []
        self.total_sensor_energy_uj: float = 0.0
        self.total_compute_cpu_us: float = 0.0
        self.total_wall_us: float = 0.0
        self.total_routing_us: float = 0.0

    @staticmethod
    def _featurize(rt: _ChannelRuntime, cur_val: float) -> np.ndarray:
        seg = np.asarray(rt.window, dtype=np.float64)
        if seg.size < rt.window.maxlen:
            seg = np.pad(seg, (rt.window.maxlen - seg.size, 0), mode="edge")
        grad = np.gradient(seg)
        out_b = rt.bnc_cell.rollout(seg, grad)
        out_u = rt.urc_cell.rollout(seg, grad)
        return np.concatenate(
            [
                out_b["final_state"][:4],
                out_b["features"],
                out_u["final_state"][:4],
                out_u["features"],
                np.array([cur_val], dtype=np.float64),
            ]
        )

    @staticmethod
    def _read_tier(reader: Any, tier: ResolutionTier, tick_zero_idx: int) -> float:
        if callable(reader):
            try:
                return float(reader(tier.value, tick_zero_idx))
            except TypeError:
                return float(reader(tick_zero_idx))
        if isinstance(reader, dict):
            if tier.value in reader:
                return float(reader[tier.value])
            return float(reader["high"])
        return float(reader)

    def _score_and_predict_channel(
        self,
        rt: _ChannelRuntime,
        val: float,
        *,
        ground_truth_event: Optional[bool],
        freeze_learn_on_event: bool = False,
    ) -> Tuple[float, bool, Dict[str, Any]]:
        """Score prequential error, update conformal calibrator + Semantic Gravity, and forecast next."""
        spec = rt.spec
        abs_err = 0.0
        predicted_event = False
        thr = spec.low_res_abs_floor
        cal_out = {
            "conformal_half_width": rt.calibrator.current_half_width(),
            "covered": True,
            "event_probability": 0.0,
            "shock_frozen_update": False,
        }

        if rt.pending_pred is not None and rt.pending_feat is not None and rt.prev_value is not None:
            abs_err = abs(val - rt.pending_pred)
            if len(rt.err_history) >= self.warmup_steps:
                arr = np.asarray(rt.err_history, dtype=np.float64)
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med))) * 1.4826
                thr = max(med + spec.low_res_trigger_z * max(mad, 1e-4), spec.low_res_abs_floor)
                predicted_event = bool(abs_err > thr)

            if self.ticks > self.warmup_steps:
                cal_out = rt.calibrator.score_and_update(
                    abs_err, ground_truth_event=ground_truth_event, freeze_on_shock=True, threshold=thr
                )
            else:
                rt.calibrator.residuals.append(abs_err)

            shock = bool(len(rt.err_history) >= self.warmup_steps and abs_err > 2.8 * thr)
            if not shock and not freeze_learn_on_event:
                rt.rls.update(rt.pending_feat, val - rt.prev_value)
                rt.err_history.append(abs_err)

            if self.commit_learned_operators and len(rt.window) == rt.window.maxlen:
                self.gravity_memory.observe_and_maybe_commit(
                    window=list(rt.window),
                    next_value=val,
                    modality=spec.modality,
                    modality_idx=rt.modality_idx,
                    is_event=predicted_event,
                )

        rt.window.append(val)
        rt.prev_value = val
        feat = self._featurize(rt, val)
        next_pred = val + rt.rls.predict(feat)

        if len(rt.window) == rt.window.maxlen:
            z = embed_window_s15(list(rt.window), modality_idx=rt.modality_idx)
            grav = self.gravity_memory.gravity_field_eval(z, list(rt.window), spec.modality)
        else:
            grav = {"in_verified_basin": False, "cosine_similarity": 0.0, "gravity_potential": 0.0}

        rt.pending_feat = feat
        rt.pending_pred = float(next_pred)
        rt.last_abs_error = abs_err
        rt.last_predicted_event = predicted_event
        return abs_err, predicted_event, {"threshold": thr, "cal": cal_out, "gravity": grav}

    def step_tick(
        self,
        readers: Dict[str, Any],
        *,
        ground_truth_event: Optional[bool] = None,
        per_channel_gt: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, Any]:
        """Run one synchronized multimodal observation tick."""
        t_w0 = time.perf_counter_ns()
        t_c0 = time.process_time_ns()
        tick_idx = self.ticks
        self.ticks += 1

        ordered = sorted(self.specs, key=lambda s: (0 if s.always_on_baseline else 1, s.energy_uj_by_tier["low"]))
        always_on_alert = False
        any_alert = False
        routing_ns = 0
        tiers_this_tick: Dict[str, str] = {}
        alerts_this_tick: List[str] = []
        max_hw_this_tick = 0.0

        for sp in ordered:
            rt = self.runtimes[sp.name]
            ch_gt = per_channel_gt.get(sp.name) if per_channel_gt is not None else ground_truth_event

            if self.policy == "always_high_res":
                val_h = self._read_tier(readers[sp.name], ResolutionTier.HIGH, tick_idx)
                self.total_sensor_energy_uj += float(sp.energy_uj_by_tier["high"])
                self.tier_counts[sp.name]["high"] += 1
                rt.ticks_since_high_res = 0
                rt.last_tier = ResolutionTier.HIGH
                tiers_this_tick[sp.name] = ResolutionTier.HIGH.value
                _err, pred_ev, info = self._score_and_predict_channel(rt, val_h, ground_truth_event=ch_gt)
                max_hw_this_tick = max(max_hw_this_tick, float(info["cal"]["conformal_half_width"]))
                if pred_ev:
                    any_alert = True
                    alerts_this_tick.append(sp.name)
                continue

            if self.policy == "naive_polling_skip":
                is_hb = (self.ticks <= self.warmup_steps) or (self.ticks % self.heartbeat_every == 0)
                should_poll = sp.always_on_baseline or is_hb or always_on_alert
                if not should_poll:
                    rt.ticks_since_high_res += 1
                    rt.max_observed_high_res_staleness = max(rt.max_observed_high_res_staleness, rt.ticks_since_high_res)
                    rt.last_tier = ResolutionTier.SKIPPED
                    self.tier_counts[sp.name]["skipped"] += 1
                    tiers_this_tick[sp.name] = ResolutionTier.SKIPPED.value
                    continue
                val_h = self._read_tier(readers[sp.name], ResolutionTier.HIGH, tick_idx)
                self.total_sensor_energy_uj += float(sp.energy_uj_by_tier["high"])
                self.tier_counts[sp.name]["high"] += 1
                rt.ticks_since_high_res = 0
                rt.last_tier = ResolutionTier.HIGH
                tiers_this_tick[sp.name] = ResolutionTier.HIGH.value
                _err, pred_ev, info = self._score_and_predict_channel(rt, val_h, ground_truth_event=ch_gt)
                max_hw_this_tick = max(max_hw_this_tick, float(info["cal"]["conformal_half_width"]))
                if pred_ev:
                    any_alert = True
                    alerts_this_tick.append(sp.name)
                    if sp.always_on_baseline:
                        always_on_alert = True
                continue

            # `adaptive_resolution`: ALWAYS execute cheap LOW sentinel first (<= 1 tick latency!)
            val_low = self._read_tier(readers[sp.name], ResolutionTier.LOW, tick_idx)
            self.total_sensor_energy_uj += float(sp.energy_uj_by_tier["low"])
            err_low, low_ev, info_low = self._score_and_predict_channel(rt, val_low, ground_truth_event=ch_gt)
            thr = float(info_low["threshold"])
            half_w = float(info_low["cal"]["conformal_half_width"])
            max_hw_this_tick = max(max_hw_this_tick, half_w)
            in_basin = bool(info_low["gravity"]["in_verified_basin"])

            t_r0 = time.perf_counter_ns()
            escalate_tier = ResolutionTier.LOW
            if rt.ticks_since_high_res + 1 >= sp.max_high_res_refresh_ticks:
                escalate_tier = ResolutionTier.HIGH
                self.escalation_reasons["latency_sla"] += 1
            elif any_alert:
                escalate_tier = ResolutionTier.HIGH
                self.escalation_reasons["cross_channel_alert"] += 1
            elif low_ev or err_low > thr:
                escalate_tier = ResolutionTier.HIGH if err_low >= 1.35 * thr else ResolutionTier.MED
                self.escalation_reasons["low_res_surprise"] += 1
            elif half_w > sp.uncertainty_budget:
                escalate_tier = ResolutionTier.HIGH if half_w > 1.35 * sp.uncertainty_budget else ResolutionTier.MED
                self.escalation_reasons["uncertainty_exceedance"] += 1
            elif (not in_basin) and self.ticks > self.warmup_steps and err_low > 0.65 * thr:
                escalate_tier = ResolutionTier.MED
                self.escalation_reasons["semantic_gravity_novelty"] += 1
            routing_ns += time.perf_counter_ns() - t_r0

            final_tier = escalate_tier
            final_ev = low_ev

            if escalate_tier == ResolutionTier.MED:
                val_med = self._read_tier(readers[sp.name], ResolutionTier.MED, tick_idx)
                self.total_sensor_energy_uj += float(sp.energy_uj_by_tier["med"])
                med_err = abs(val_med - (rt.pending_pred if rt.pending_pred is not None else val_med))
                if med_err > thr or abs(val_med - val_low) > thr:
                    final_ev = True
                    final_tier = ResolutionTier.HIGH
                    self._read_tier(readers[sp.name], ResolutionTier.HIGH, tick_idx)
                    self.total_sensor_energy_uj += float(sp.energy_uj_by_tier["high"])
            elif escalate_tier == ResolutionTier.HIGH:
                val_hi = self._read_tier(readers[sp.name], ResolutionTier.HIGH, tick_idx)
                self.total_sensor_energy_uj += float(sp.energy_uj_by_tier["high"])
                hi_err = abs(val_hi - (rt.prev_value if rt.prev_value is not None else val_hi))
                if hi_err > thr or low_ev:
                    final_ev = True

            if final_tier == ResolutionTier.HIGH:
                rt.ticks_since_high_res = 0
                self.tier_counts[sp.name]["high"] += 1
            elif final_tier == ResolutionTier.MED:
                rt.ticks_since_high_res += 1
                rt.max_observed_high_res_staleness = max(rt.max_observed_high_res_staleness, rt.ticks_since_high_res)
                self.tier_counts[sp.name]["med"] += 1
            else:
                rt.ticks_since_high_res += 1
                rt.max_observed_high_res_staleness = max(rt.max_observed_high_res_staleness, rt.ticks_since_high_res)
                self.tier_counts[sp.name]["low"] += 1

            rt.last_tier = final_tier
            tiers_this_tick[sp.name] = final_tier.value
            if final_ev:
                any_alert = True
                alerts_this_tick.append(sp.name)

        # Confusion audit & bounded detection latency accounting after warmup
        if self.ticks > self.warmup_steps and ground_truth_event is not None:
            if any_alert and ground_truth_event:
                self.tp += 1
                self.detection_latencies_ticks.append(0)
            elif any_alert and not ground_truth_event:
                self.fp += 1
            elif (not any_alert) and ground_truth_event:
                self.fn += 1
            else:
                self.tn += 1

        wall_us = (time.perf_counter_ns() - t_w0) / 1000.0
        cpu_us = (time.process_time_ns() - t_c0) / 1000.0
        self.total_wall_us += wall_us
        self.total_cpu_us_acc(cpu_us)
        self.total_routing_us += routing_ns / 1000.0

        return {
            "tick": self.ticks,
            "policy": self.policy,
            "tiers": tiers_this_tick,
            "alert_channels": alerts_this_tick,
            "predicted_event": bool(any_alert),
            "max_conformal_half_width": _r(max_hw_this_tick, 6),
            "predicted_quietness_is_not_certified_absence": True,
            "sensory_predictability_is_not_general_reasoning": True,
        }

    def total_cpu_us_acc(self, cpu_us: float) -> None:
        self.total_compute_cpu_us += float(cpu_us)

    def summary(self) -> Dict[str, Any]:
        pos = self.tp + self.fn
        neg = self.fp + self.tn
        prec = self.tp / float(max(self.tp + self.fp, 1))
        rec = self.tp / float(max(pos, 1))
        per_mod_cal = {name: rt.calibrator.summary() for name, rt in self.runtimes.items()}
        max_staleness = {
            name: max(int(rt.max_observed_high_res_staleness), int(rt.ticks_since_high_res))
            for name, rt in self.runtimes.items()
        }
        max_det_lat = max(self.detection_latencies_ticks) if self.detection_latencies_ticks else (999 if self.fn > 0 else 0)
        if self.fn > 0:
            max_det_lat = 999  # unrecovered missed event breaks bounded latency

        return {
            "schema": "prime.adaptive_resolution_summary/v1",
            "policy": self.policy,
            "ticks": int(self.ticks),
            "tier_counts": {k: dict(v) for k, v in self.tier_counts.items()},
            "escalation_reasons": dict(self.escalation_reasons),
            "event_detection_audit": {
                "tp": int(self.tp),
                "fp": int(self.fp),
                "tn": int(self.tn),
                "fn": int(self.fn),
                "precision": _r(prec, 4),
                "recall": _r(rec, 4),
                "miss_rate": _r(self.fn / float(max(pos, 1)), 4) if pos > 0 else 0.0,
                "false_prediction_rate": _r(self.fp / float(max(neg, 1)), 4) if neg > 0 else 0.0,
            },
            "bounded_latency": {
                "max_detection_latency_ticks": int(max_det_lat),
                "mean_detection_latency_ticks": _r(
                    sum(self.detection_latencies_ticks) / float(len(self.detection_latencies_ticks)), 4
                )
                if self.detection_latencies_ticks
                else 0.0,
                "max_high_res_staleness_ticks": max_staleness,
                "latency_sla_satisfied": bool(
                    self.fn == 0
                    and all(
                        max_staleness[sp.name] <= sp.max_high_res_refresh_ticks
                        for sp in self.specs
                    )
                )
                if self.policy == "adaptive_resolution"
                else bool(self.fn == 0),
            },
            "calibrator_by_modality": per_mod_cal,
            "semantic_gravity_memory": self.gravity_memory.summary(),
            "sensor_energy_mj": _r(self.total_sensor_energy_uj / 1000.0, 4),
            "total_cpu_ms": _r(self.total_compute_cpu_us / 1000.0, 3),
            "total_wall_ms": _r(self.total_wall_us / 1000.0, 3),
            "total_routing_us": _r(self.total_routing_us, 2),
            "predicted_quietness_is_not_certified_absence": True,
            "raw_media_saved_to_disk": False,
            "audio_tx_authorized": False,
            "sensory_predictability_is_not_general_reasoning": True,
            "coherence_equals_truth": False,
            "p_vs_np_claim": "NONE",
        }


__all__ = [
    "AdaptiveResolutionController",
    "CompressedSensoryOperator",
    "ModalityResolutionSpec",
    "ModalityUncertaintyCalibrator",
    "ResolutionTier",
    "SemanticGravityMemory",
    "embed_window_s15",
]
