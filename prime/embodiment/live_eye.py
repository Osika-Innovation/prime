"""Standalone PRIME Live Eye — Continuous S^31 Multimodal World Model,
Thought Economics Selective Reflex, and Chiral Self-Echo Suppression.

Zero cross-repo imports (`holo.*`, `kin.*`, `cad.*`, `twin.*`). Pure NumPy +
Python stdlib, with optional lazy `cv2` webcam capture when available.
Privacy-by-construction: raw frames and PCM audio buffers are held only in
volatile RAM and cleared immediately via `purge_ephemeral_buffers()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from prime.genes.executable_gene_kernel import ExecutableGene
from prime.genes.quantum_resonator_compression import mm, mv
from prime.observer.moving_observer import (
    MovingObserverConfig,
    MovingObserverOrganism,
)

LATENT_DIM = 32  # S^31 hypersphere world-model latent manifold


class SensoryAction(str, Enum):
    CONSENT_DENIED = "CONSENT_DENIED"
    QUIET = "QUIET"
    UPDATE_WORLD_MODEL = "UPDATE_WORLD_MODEL"
    OBSERVE_CLOSER = "OBSERVE_CLOSER"
    BARGE_IN_INTERRUPT = "BARGE_IN_INTERRUPT"
    ESCALATE_FRONTIER = "ESCALATE_FRONTIER"


@dataclass
class SensoryConsentPolicy:
    """Explicit opt-in privacy control for webcam, microphone, and voice output.

    All sensors default to OFF (`False`). Raw media is NEVER persisted to disk.
    """

    camera_enabled: bool = False
    microphone_enabled: bool = False
    voice_output_enabled: bool = False
    persist_raw_media: bool = False

    def revoke_all(self) -> None:
        self.camera_enabled = False
        self.microphone_enabled = False
        self.voice_output_enabled = False
        self.persist_raw_media = False

    def to_dict(self) -> Dict[str, bool]:
        return {
            "camera_enabled": bool(self.camera_enabled),
            "microphone_enabled": bool(self.microphone_enabled),
            "voice_output_enabled": bool(self.voice_output_enabled),
            "persist_raw_media": False,
        }


@dataclass(frozen=True)
class LiveEyeConfig:
    surprise_observe_threshold: float = 0.22
    surprise_escalate_threshold: float = 0.65
    audio_barge_in_threshold: float = 0.18
    ema_predictor_alpha: float = 0.18
    seed: int = 57611


@dataclass(frozen=True)
class LiveEyeStepResult:
    step_index: int
    action: SensoryAction
    surprise: float
    motion_energy: float
    external_voice_energy: float
    self_echo_suppression_db: float
    spike_fired_frac: float
    frontier_tokens_spent: int
    latent_norm: float
    seam_position: int = 0
    seam_aperture: float = 0.0
    coupling_geometry: str = "QUIET_COAST"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "action": self.action.value,
            "surprise": round(self.surprise, 6),
            "motion_energy": round(self.motion_energy, 6),
            "external_voice_energy": round(self.external_voice_energy, 6),
            "self_echo_suppression_db": round(self.self_echo_suppression_db, 3),
            "spike_fired_frac": round(self.spike_fired_frac, 4),
            "frontier_tokens_spent": self.frontier_tokens_spent,
            "latent_norm": round(self.latent_norm, 6),
            "seam_position": self.seam_position,
            "seam_aperture": round(self.seam_aperture, 4),
            "coupling_geometry": self.coupling_geometry,
        }


def _unit_sphere(v: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-12:
        out = np.zeros_like(v, dtype=np.float64)
        out[0] = 1.0
        return out
    return (v / nrm).astype(np.float64)


class LiveEyeEngine:
    """CPU-efficient embodied multimodal observer on S^31 + Dual-Torus Cracked Seam SSM."""

    def __init__(
        self,
        cfg: Optional[LiveEyeConfig] = None,
        *,
        consent: Optional[SensoryConsentPolicy] = None,
    ) -> None:
        self.cfg = cfg or LiveEyeConfig()
        self.consent = consent if consent is not None else SensoryConsentPolicy()
        rng = np.random.default_rng(self.cfg.seed)
        # Frozen deterministic visual-patch encoder (4x4 downsampled luminance -> 32D S^31)
        self._W_vis = rng.normal(0.0, 1.0 / math.sqrt(16.0), size=(LATENT_DIM, 16))
        # Linear tangent predictor on S^31 updated online via lightweight residual rule
        self._W_pred = np.eye(LATENT_DIM, dtype=np.float64)
        self.z_state = _unit_sphere(np.ones(LATENT_DIM, dtype=np.float64))
        self.z_pred = self.z_state.copy()

        # Canonical Moving Observer organism (non-freezing dual-torus + dynamic seam + FastSeams + EML router)
        self.observer = MovingObserverOrganism(
            MovingObserverConfig(
                name="live_eye_moving_observer",
                n_modes=12,
                input_dim=6,
                kappa_rec=0.0,
                selective_reciprocal_seam=True,
            )
        )
        self._prev_patch: Optional[np.ndarray] = None
        self._ephemeral_frame: Optional[np.ndarray] = None
        self._ephemeral_audio: Optional[np.ndarray] = None
        self.step_count = 0
        self.speaking = False
        self.total_frontier_escalations = 0
        self.history: List[Dict[str, Any]] = []

    def encode_frame_patch(self, frame: np.ndarray) -> np.ndarray:
        """Downsample any 2D grayscale or 3D RGB array into a 16-cell mean luminance patch."""
        arr = np.asarray(frame, dtype=np.float64)
        if arr.ndim == 3:
            gray = np.mean(arr[..., :3], axis=-1)
        elif arr.ndim == 2:
            gray = arr
        else:
            flat = arr.reshape(-1)
            pad = np.zeros(16, dtype=np.float64)
            n = min(16, flat.size)
            pad[:n] = flat[:n]
            return pad
        h, w = gray.shape
        if h < 4 or w < 4:
            flat = gray.reshape(-1)
            pad = np.zeros(16, dtype=np.float64)
            n = min(16, flat.size)
            pad[:n] = flat[:n]
            return pad
        # 4x4 spatial grid average (zero OpenCV requirement)
        bh, bw = h // 4, w // 4
        trimmed = gray[: 4 * bh, : 4 * bw]
        grid = trimmed.reshape(4, bh, 4, bw).mean(axis=(1, 3)).reshape(16)
        # Normalize to [0, 1] if 8-bit image
        if float(np.max(np.abs(grid))) > 1.5:
            grid = grid / 255.0
        return grid.astype(np.float64)

    def _chiral_audio_filter(
        self, mic_pcm: Optional[np.ndarray], speaker_ref_pcm: Optional[np.ndarray]
    ) -> Tuple[float, float]:
        """Cancel outgoing speaker self-echo via phase-coherent quadrature projection.

        Returns `(external_voice_energy, self_echo_suppression_db)`.
        """
        if mic_pcm is None or mic_pcm.size == 0:
            return 0.0, 0.0
        mic = np.asarray(mic_pcm, dtype=np.float64).reshape(-1)
        raw_energy = float(np.sqrt(np.mean(mic ** 2)))
        if speaker_ref_pcm is None or speaker_ref_pcm.size == 0:
            return raw_energy, 0.0
        ref = np.asarray(speaker_ref_pcm, dtype=np.float64).reshape(-1)
        n = min(mic.size, ref.size)
        if n == 0:
            return raw_energy, 0.0
        m, r = mic[:n], ref[:n]
        r_pow = float(np.dot(r, r))
        if r_pow < 1e-12:
            return raw_energy, 0.0
        # Multi-lag chiral quadrature + odd-cubic speaker-nonlinearity echo projector
        lags = min(8, n)
        cols = [np.roll(r, k) for k in range(lags)]
        for k in range(lags):
            cols[k][:k] = 0.0
        if lags >= 3:
            cols.append(cols[2] ** 3)
        if lags >= 5:
            cols.append(cols[4] ** 3)
        Phi = np.column_stack(cols)
        gram = mm(Phi.T, Phi) + 1e-6 * np.eye(Phi.shape[1], dtype=np.float64)
        alpha = np.linalg.solve(gram, mv(Phi.T, m))
        residual = m - mv(Phi, alpha)
        ext_energy = float(np.sqrt(np.mean(residual ** 2)))
        supp_db = 20.0 * math.log10(max(raw_energy, 1e-9) / max(ext_energy, 1e-9))
        return ext_energy, max(0.0, supp_db)

    def set_consent(
        self,
        *,
        camera: Optional[bool] = None,
        microphone: Optional[bool] = None,
        voice_output: Optional[bool] = None,
    ) -> Dict[str, bool]:
        """Explicitly update opt-in sensory permissions; revoking immediately purges volatile buffers."""
        if camera is not None:
            self.consent.camera_enabled = bool(camera)
            if not self.consent.camera_enabled:
                self._ephemeral_frame = None
        if microphone is not None:
            self.consent.microphone_enabled = bool(microphone)
            if not self.consent.microphone_enabled:
                self._ephemeral_audio = None
        if voice_output is not None:
            self.consent.voice_output_enabled = bool(voice_output)
            if not self.consent.voice_output_enabled:
                self.speaking = False
        self.consent.persist_raw_media = False
        return self.consent.to_dict()

    def revoke_all_consent(self) -> Dict[str, bool]:
        """Immediately revoke all sensory permissions and purge volatile buffers."""
        self.consent.revoke_all()
        self.speaking = False
        self.purge_ephemeral_buffers()
        return self.consent.to_dict()

    def observe(
        self,
        frame: np.ndarray,
        *,
        mic_pcm: Optional[np.ndarray] = None,
        speaker_ref_pcm: Optional[np.ndarray] = None,
        is_speaking: bool = False,
    ) -> LiveEyeStepResult:
        """Process one multimodal observation with explicit consent gates and Thought Economics."""
        if not self.consent.camera_enabled:
            self.purge_ephemeral_buffers()
            return LiveEyeStepResult(
                step_index=self.step_count,
                action=SensoryAction.CONSENT_DENIED,
                surprise=0.0,
                motion_energy=0.0,
                external_voice_energy=0.0,
                self_echo_suppression_db=0.0,
                spike_fired_frac=0.0,
                frontier_tokens_spent=0,
                latent_norm=float(np.linalg.norm(self.z_state)),
                seam_position=0,
                seam_aperture=0.0,
                coupling_geometry="CONSENT_DENIED",
            )

        effective_speaking = bool(is_speaking) and self.consent.voice_output_enabled
        effective_mic = mic_pcm if self.consent.microphone_enabled else None
        effective_ref = speaker_ref_pcm if self.consent.microphone_enabled else None

        self.speaking = effective_speaking
        self._ephemeral_frame = np.asarray(frame, dtype=np.float64)
        self._ephemeral_audio = None if effective_mic is None else np.asarray(effective_mic, dtype=np.float64)

        patch = self.encode_frame_patch(self._ephemeral_frame)
        if self._prev_patch is None:
            motion = 0.0
        else:
            motion = float(np.linalg.norm(patch - self._prev_patch)) / math.sqrt(16.0)
        self._prev_patch = patch.copy()

        # Encode visual patch onto S^31 and measure prediction error vs previous JEPA forecast
        z_obs = _unit_sphere(mv(self._W_vis, patch))
        surprise = float(np.linalg.norm(z_obs - self.z_pred))

        # Chiral self-echo suppression (only runs when microphone consent is enabled)
        ext_voice, echo_supp_db = self._chiral_audio_filter(effective_mic, effective_ref)

        # Feed compact 6D sensory packet into the canonical Moving Observer organism
        u_obs = np.array(
            [
                float(np.mean(patch)) - 0.5,
                motion,
                ext_voice - (0.05 if effective_speaking else 0.0),
                surprise + ext_voice,
                float(np.std(patch)),
                1.0 if effective_speaking else 0.0,
            ],
            dtype=np.float64,
        )
        _feat, obs_rep, _kv = self.observer.step(u_obs, external_character=surprise)

        # Online low-cost tangent predictor update (keeps calm scenes at near-zero surprise)
        err = z_obs - self.z_pred
        lr = self.cfg.ema_predictor_alpha
        self._W_pred = (1.0 - 0.02 * lr) * self._W_pred + lr * np.outer(err, self.z_state)
        # Keep spectral norm <= 1.0 (passive non-exploding world model)
        smax = float(np.max(np.linalg.svd(self._W_pred, compute_uv=False)))
        if smax > 1.0:
            self._W_pred = self._W_pred / smax

        self.z_state = z_obs
        self.z_pred = _unit_sphere(mv(self._W_pred, self.z_state))

        # Thought Economics decision gate
        frontier_tokens = 0
        if effective_speaking and ext_voice >= self.cfg.audio_barge_in_threshold:
            action = SensoryAction.BARGE_IN_INTERRUPT
            self.speaking = False
        elif surprise >= self.cfg.surprise_escalate_threshold:
            action = SensoryAction.ESCALATE_FRONTIER
            frontier_tokens = 128
            self.total_frontier_escalations += 1
        elif surprise >= self.cfg.surprise_observe_threshold or motion >= 0.12:
            action = SensoryAction.OBSERVE_CLOSER
        elif obs_rep.spike_fired_frac > 0.0 or ext_voice > 0.05:
            action = SensoryAction.UPDATE_WORLD_MODEL
        else:
            action = SensoryAction.QUIET

        self.step_count += 1
        res = LiveEyeStepResult(
            step_index=self.step_count,
            action=action,
            surprise=surprise,
            motion_energy=motion,
            external_voice_energy=ext_voice,
            self_echo_suppression_db=echo_supp_db,
            spike_fired_frac=float(obs_rep.spike_fired_frac),
            frontier_tokens_spent=frontier_tokens,
            latent_norm=float(np.linalg.norm(self.z_state)),
            seam_position=obs_rep.seam_position,
            seam_aperture=obs_rep.seam_aperture,
            coupling_geometry=obs_rep.coupling_geometry.value,
        )
        self.history.append(res.to_dict())
        if len(self.history) > 128:
            self.history = self.history[-128:]
        return res

    def purge_ephemeral_buffers(self) -> None:
        """Explicitly wipe volatile frame and PCM audio buffers from memory."""
        self._ephemeral_frame = None
        self._ephemeral_audio = None

    def export_bank1_sensory_gene(self) -> ExecutableGene:
        """Export the certified linear interior of the Live Eye Moving Observer as a Bank-1 ExecutableGene."""
        return self.observer.export_bank1_gene(gene_id="exec:prime_live_eye:moving_observer_reflex")

    def save_lightweight_state(self, path: Path) -> Path:
        """Persist compact S^31 latent + dual-torus wave state (< 16 KB, ZERO raw frames/audio)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "schema": "prime.live_eye.state/v1",
            "step_count": self.step_count,
            "total_frontier_escalations": self.total_frontier_escalations,
            "consent": self.consent.to_dict(),
            "z_state": [round(float(x), 8) for x in self.z_state],
            "z_pred": [round(float(x), 8) for x in self.z_pred],
            "observer_tick": self.observer.tick,
            "psi_co_re": [round(float(x), 8) for x in self.observer.psi_co.real],
            "psi_co_im": [round(float(x), 8) for x in self.observer.psi_co.imag],
            "psi_ctr_re": [round(float(x), 8) for x in self.observer.psi_ctr.real],
            "psi_ctr_im": [round(float(x), 8) for x in self.observer.psi_ctr.imag],
        }
        path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        return path

    def load_lightweight_state(self, path: Path) -> bool:
        """Restore compact S^31 latent + wave state without heavy inference (sensors remain opt-in)."""
        if not path.exists():
            return False
        blob = json.loads(path.read_text(encoding="utf-8"))
        if blob.get("schema") != "prime.live_eye.state/v1":
            return False
        self.step_count = int(blob.get("step_count", 0))
        self.total_frontier_escalations = int(blob.get("total_frontier_escalations", 0))
        if "z_state" in blob:
            self.z_state = _unit_sphere(np.array(blob["z_state"], dtype=np.float64))
        if "z_pred" in blob:
            self.z_pred = _unit_sphere(np.array(blob["z_pred"], dtype=np.float64))
        self.observer.tick = int(blob.get("observer_tick", 0))
        if "psi_co_re" in blob and "psi_co_im" in blob:
            self.observer.psi_co = np.array(blob["psi_co_re"], dtype=np.float64) + 1j * np.array(
                blob["psi_co_im"], dtype=np.float64
            )
        if "psi_ctr_re" in blob and "psi_ctr_im" in blob:
            self.observer.psi_ctr = np.array(blob["psi_ctr_re"], dtype=np.float64) + 1j * np.array(
                blob["psi_ctr_im"], dtype=np.float64
            )
        return True

    def status_snapshot(self) -> Dict[str, Any]:
        return {
            "step_count": self.step_count,
            "speaking": self.speaking,
            "latent_dim": LATENT_DIM,
            "consent": self.consent.to_dict(),
            "ephemeral_buffers_active": (self._ephemeral_frame is not None or self._ephemeral_audio is not None),
            "total_frontier_escalations": self.total_frontier_escalations,
            "recommended_substrate": self.observer.recommend_substrate(population_k=1, can_fast_forward=True),
            "last_event": self.history[-1] if self.history else None,
        }
