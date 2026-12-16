"""PROJECT VIVA — Continuous Living Voice Runtime for PRIME (`runtime.py`).

Unifies:
  - `(A) external_pretrained_weights`: Optional local CPU STT (`faster-whisper` /
    `whisper-cli`), macOS local neural TTS (`say`), and optional local OpenAI-compatible
    HTTP model augmentation when already warm and explicitly enabled.
  - `(B) existing_prime_mechanism`: `AnthroposOrganism` (`TwelvePortObserver`,
    `ToroidalHeart`, `MovingSeamGate`, `EquilibriumSemanticCortex`, `ExternalTruthGate`),
    `AdaptiveResolutionMemory`, and `SensoryConsentPolicy`.
  - `(C) new_eml_viva_mechanism`: `VivaAudioDuplex` (#626 chiral self-echo +
    fractional-Laplacian barge-in), `VivaSessionCoordinate` (6-layer information
    accounting + Rubik's-cube group-theory state coordinate), and
    `VivaContinualLearner` (FAST/MEDIUM/SLOW + recursive MDL + FERN/GATE rollback).
  - `(D) hypothetical_future`: End-to-end native full-duplex wave-SSM speech generator
    with zero pretrained neural codec/LLM dependencies (explicitly NOT yet realized).

Privacy & Safety Invariants:
  - All sensors default to OFF until explicit user opt-in.
  - Zero raw mic/speaker audio persisted to disk.
  - Strictly loopback & CPU-first (`0` GPU / MLX bloat by default under QUIET mode).
  - `p_vs_np_claim = "NONE"`, `coherence_equals_truth = False`.

Python 3.9+ safe, `-W error` safe, zero cross-repo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import resource
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from prime.anthropos.core import AnthroposConfig, AnthroposOrganism
from prime.anthropos.geometry_lab import _fmv
from prime.embodiment.live_eye import SensoryConsentPolicy
from prime.viva.audio_duplex import VivaAudioDuplex, decode_wav_bytes_to_float
from prime.viva.causal_mechanics import CausalStateMachine, ComputationalDnaGenome
from prime.viva.neural_plato_core import DEFAULT_PRIMARY_MODEL, PlatoNeuralCore
from prime.viva.neural_voice import DEFAULT_KOKORO_VOICE, KokoroVoiceEngine
from prime.viva.skydive_agent import SkydiveAsyncExecutor
from prime.viva.vocal_organ import ContinuousPresenceOrganism
from prime.viva.continual_learning import (
    VivaContinualLearner,
    compute_knowledge_mdl_bits,
)
from prime.viva.session_geometry import (
    GENERATOR_MOVES,
    apply_group_move_to_phases,
    encode_session_coordinate,
    invert_move_word,
    restore_session_coordinate,
)


PROVENANCE_CATALOG: List[Dict[str, str]] = [
    {
        "component": "Speech-to-Text (faster-whisper tiny.en / Web Speech)",
        "layer": "A_external_pretrained_weights",
        "detail": "Pretrained Whisper/Apple Speech recognizer running locally on CPU; no cloud upload.",
    },
    {
        "component": "Text-to-Speech (macOS say / Kokoro-82M / Web Audio)",
        "layer": "A_external_pretrained_weights",
        "detail": "Local CPU neural/system voice synthesizer streaming WAV into volatile RAM.",
    },
    {
        "component": "Optional Local LLM Augmentation",
        "layer": "A_external_pretrained_weights",
        "detail": "Optional local OpenAI-compatible HTTP endpoint (off by default to protect Battery/QUIET budget).",
    },
    {
        "component": "12-Port Observer, Toroidal Heart, Moving Seam & Equilibrium Cortex",
        "layer": "B_existing_prime_mechanism",
        "detail": "prime.anthropos.core.AnthroposOrganism maintaining continuous oscillatory/semantic state between turns.",
    },
    {
        "component": "Adaptive Resolution Selective Memory",
        "layer": "B_existing_prime_mechanism",
        "detail": "prime.theseus.adaptive_memory.AdaptiveResolutionMemory storing salience-weighted anchors.",
    },
    {
        "component": "#626 Chiral Self-Echo Separator & Barge-In Detector",
        "layer": "C_new_eml_viva_mechanism",
        "detail": "Multi-lag quadrature + Cov(Lz_self, Lz_mic) + fractional-Laplacian L^{1/2} double-talk detector.",
    },
    {
        "component": "6-Layer Session Coordinate & Group-Move Lab",
        "layer": "C_new_eml_viva_mechanism",
        "detail": "Quantized T^12 + generator-word + sparse semantic residual coordinate respecting Shannon H(X).",
    },
    {
        "component": "FAST/MEDIUM/SLOW Continual Learning & FERN/GATE Rollback",
        "layer": "C_new_eml_viva_mechanism",
        "detail": "Recursive MDL macro factoring + immutable rare/contradiction invariance gate + reversible checkpoints.",
    },
    {
        "component": "100% Native Zero-Weight End-to-End Neural Acoustic Codec",
        "layer": "D_hypothetical_future",
        "detail": "Replacing pretrained Whisper/Kokoro/LLM completely with trained oscillator-SSM codecs (not yet achieved).",
    },
]


def _process_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


@dataclass(frozen=True)
class VivaConfig:
    name: str = "prime_viva_living_voice"
    n_modes: int = 12
    heartbeat_step_limit: int = 128
    max_history: int = 40


class VivaLivingVoiceRuntime:
    """Continuous living voice runtime connecting PRIME's Heart-Mind organism to Kin."""

    def __init__(
        self,
        cfg: Optional[VivaConfig] = None,
        *,
        state_dir: Optional[Path] = None,
        use_real_neural: bool = False,
        model_id: str = DEFAULT_PRIMARY_MODEL,
        kokoro_voice: str = DEFAULT_KOKORO_VOICE,
    ) -> None:
        self.cfg = cfg or VivaConfig()
        self.state_dir = state_dir
        self.use_real_neural = bool(use_real_neural)
        self.consent = SensoryConsentPolicy(
            camera_enabled=False,
            microphone_enabled=False,
            voice_output_enabled=True,
            persist_raw_media=False,
        )
        self.organism = AnthroposOrganism(AnthroposConfig(n_ports=12, n_heart_modes=12, seed=202612))
        self.duplex = VivaAudioDuplex(stt_model_size="base.en" if use_real_neural else "tiny.en")
        self.learner = VivaContinualLearner(state_dir=state_dir)
        self.causal_engine = CausalStateMachine(ComputationalDnaGenome())
        self.neural_core = PlatoNeuralCore(
            model_id=model_id,
            use_headless_mock=not self.use_real_neural,
        )
        self.voice_engine = KokoroVoiceEngine(
            voice=kokoro_voice,
            use_headless_fallback=not self.use_real_neural,
        )
        notes_path = None if state_dir is None else (state_dir / "viva_notes")
        self.skydive = SkydiveAsyncExecutor(notes_dir=notes_path)
        self.vocal_organ = ContinuousPresenceOrganism()
        self._cancel_lock = threading.Lock()
        self._active_cancel: Optional[threading.Event] = None

        self.tick_count = 0
        self.turn_count = 0
        self.barge_in_count = 0
        self.last_barge_in_via = "none"
        self.last_barge_in_ms = 0.0
        self.last_prediction_error = 0.0
        self.last_overlap_strain = 0.0
        self.last_coherence_r = 1.0
        self.last_heart_energy = 0.0
        self.last_active_patch_count = 0
        self.last_seam_mask: List[int] = [0] * 16
        self.last_echo_suppression_db = 0.0
        self.last_chiral_lz_corr = 0.0
        self.last_turn_latency_ms = 0.0
        self.last_speaker_envelope: List[float] = []
        self.last_mic_rms = 0.0
        self.move_word: List[str] = []
        self.rubik_preview_phases: Optional[List[float]] = None
        self.rubik_preview_word: List[str] = []
        self.episodic_anchors: List[Dict[str, Any]] = []
        self.transcript_history: List[Dict[str, Any]] = []
        self.error_trace: List[float] = []
        self.arousal_trace: List[float] = []
        self.is_speaking = False

        # Seed baseline Heart-Mind tick so geometry vectors are live immediately
        self.step_heartbeat(audio_rms=0.01, speaker_rms=0.0)

    def _encode_text_to_12ports(self, text: str, energy: float = 0.25) -> np.ndarray:
        """Deterministically hash utterance text into a bounded 12-port spherical stimulus."""
        arr = np.zeros(12, dtype=np.float64)
        clean = str(text or "")
        if not clean:
            return arr
        for idx, ch in enumerate(clean.encode("utf-8")):
            port = (idx * 5 + ch) % 12
            arr[port] += 0.12 * math.cos(0.37 * float(ch) + 0.5 * float(idx))
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-9:
            arr = arr / nrm * min(1.2, 0.35 + float(energy))
        return arr

    def _heart_phases(self) -> List[float]:
        psi = self.organism.heart.psi_plus
        return [round(float(math.atan2(float(z.imag), float(z.real)) % (2.0 * math.pi)), 6) for z in psi[:12]]

    def _heart_mags(self) -> List[float]:
        psi = self.organism.heart.psi_plus
        return [round(float(abs(z)), 6) for z in psi[:12]]

    def _port_readings(self) -> List[float]:
        mean_belief = np.mean(self.organism.cortex.beliefs, axis=0)[:3]
        pred_ports = _fmv(self.organism.observer.proj, mean_belief)
        return [round(float(v), 5) for v in pred_ports[:12]]

    def step_heartbeat(
        self,
        *,
        audio_rms: float = 0.0,
        speaker_rms: float = 0.0,
        mic_pcm: Optional[np.ndarray] = None,
        speaker_ref_pcm: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Advance the persistent 12-port Heart-Mind-Seam loop between or during utterances."""
        t0 = time.perf_counter()
        self.tick_count += 1
        chiral = self.duplex.analyze_chiral_duplex(mic_pcm, speaker_ref_pcm)
        if mic_pcm is not None and mic_pcm.size > 0:
            self.last_mic_rms = chiral.mic_rms
            self.last_echo_suppression_db = chiral.echo_suppression_db
            self.last_chiral_lz_corr = chiral.chiral_lz_corr
            drive = chiral.external_rms
        else:
            self.last_mic_rms = float(audio_rms)
            drive = float(audio_rms)

        barge_triggered = False
        if chiral.barge_in_detected and self.is_speaking:
            self.barge_in(via="chiral_duplex_voice")
            barge_triggered = True

        # Quiet coasting when no meaningful input; active ports wake smoothly on speech
        quiet_blackout = drive < 0.015 and speaker_rms < 0.015
        obs_ports = np.zeros(12, dtype=np.float64)
        for p in range(12):
            obs_ports[p] = drive * math.sin(0.52 * float(self.tick_count) + 0.55 * float(p))
        res = self.organism.step(
            obs_ports,
            target_duty=0.18 if quiet_blackout else 0.45,
            blackout=quiet_blackout,
            learn=False,
        )
        self.last_prediction_error = float(res.sensory_error)
        self.last_overlap_strain = float(res.overlap_strain)
        self.last_coherence_r = float(res.heart_coherence_r)
        self.last_heart_energy = float(res.heart_energy)
        self.last_active_patch_count = int(res.active_patch_count)
        self.last_seam_mask = [1 if float(e) >= self.organism.seam.vigilance else 0 for e in self.organism.seam.ema_err[:16]]
        self.error_trace = (self.error_trace + [round(float(res.sensory_error), 5)])[-36:]
        self.arousal_trace = (self.arousal_trace + [round(float(res.arousal), 5)])[-36:]

        return {
            "ok": True,
            "tick": self.tick_count,
            "barge_in_triggered": barge_triggered,
            "chiral": chiral.to_dict(),
            "sensory_error": round(float(res.sensory_error), 5),
            "overlap_strain": round(float(res.overlap_strain), 5),
            "arousal": round(float(res.arousal), 5),
            "heart_coherence_r": round(float(res.heart_coherence_r), 5),
            "active_patches": int(res.active_patch_count),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def barge_in(self, *, via: str = "manual") -> Dict[str, Any]:
        """Interrupt active speech output cleanly while preserving Heart-Mind continuity."""
        t0 = time.perf_counter()
        self.is_speaking = False
        self.vocal_organ.is_speaking = False
        self.barge_in_count += 1
        self.last_barge_in_via = str(via)
        with self._cancel_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
        self.organism.heart.arousal_level = min(1.0, float(self.organism.heart.arousal_level) + 0.25)
        self.last_barge_in_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "barge_in_count": self.barge_in_count,
            "via": self.last_barge_in_via,
            "latency_ms": self.last_barge_in_ms,
            "arousal": round(float(self.organism.heart.arousal_level), 4),
            "is_speaking": False,
        }

    def _compose_grounded_reply(
        self,
        user_text: str,
        ingest: Dict[str, Any],
        org_res: Any,
    ) -> str:
        """Compose a concise, honest spoken reply directly from live PRIME state + memory."""
        clean = " ".join(str(user_text or "").strip().split())
        lower = clean.lower()

        if ingest.get("learned_key"):
            k_disp = str(ingest["learned_key"]).replace("_", " ")
            if ingest.get("contradiction_repaired"):
                return (
                    f"Updated and verified: {k_disp} is now {ingest['learned_val']}. "
                    f"Coherence r equals {org_res.heart_coherence_r:.2f}."
                )
            return (
                f"Learned: {k_disp} equals {ingest['learned_val']}. "
                f"Stored in adaptive memory with salience verified."
            )

        if any(w in lower for w in ("status", "how are you", "feeling", "state", "telemetry", "heart", "coherence")):
            return (
                f"PRIME VIVA online on local CPU. "
                f"Turn {self.turn_count}, toroidal coherence r is {org_res.heart_coherence_r:.2f}, "
                f"arousal {org_res.arousal:.2f}, active seam patches {org_res.active_patch_count}, "
                f"holding {len(self.learner.facts)} learned rules and {len(self.learner.macros)} MDL macros."
            )

        if any(w in lower for w in ("consolidate", "sleep", "compress")):
            cons = self.consolidate()
            p = cons["primary_proposal"]
            return (
                f"Consolidation complete. MDL moved from {p['mdl_bits_before']} to {p['mdl_bits_after']} bits. "
                f"Rare-event retention is {int(round(p['rare_event_retention'] * 100))} percent."
            )

        if any(w in lower for w in ("hello", "hi prime", "hey prime", "good morning", "wake")):
            return (
                f"Hello! I am listening locally through Kin. "
                f"My 12-port observer and toroidal heart are live at coherence {org_res.heart_coherence_r:.2f}. "
                f"Teach me a rule or ask about my live state."
            )

        ans = self.learner.query(clean)
        if ans.get("found") and ans.get("source") == "learned_fact":
            return f"From memory, {str(ans['key']).replace('_', ' ')} is {ans['value']}."

        if len(self.learner.facts) > 0 and ("what" in lower or "remember" in lower or "recall" in lower):
            latest = self.learner.facts[-1]
            return f"Most recent rule in memory: {latest['key'].replace('_', ' ')} is {latest['value']}."

        return (
            f"Heard you clearly: {clean[:120]}. "
            f"Seam focused {org_res.active_patch_count} of {self.organism.cfg.n_patches} patches "
            f"with surprise {org_res.sensory_error:.2f}."
        )

    def process_turn(
        self,
        text: str,
        *,
        engine: str = "text",
        speak: bool = True,
        allow_system_tts: bool = True,
    ) -> Dict[str, Any]:
        """Process one conversational utterance across FAST Heart-Mind + MEDIUM learning."""
        t0 = time.perf_counter()
        clean = " ".join(str(text or "").strip().split())
        if not clean:
            return {"ok": False, "error": "empty_utterance"}

        self.turn_count += 1
        # 1. FAST pass: encode utterance on 12-port observer & evolve Heart-Seam-Cortex
        ports = self._encode_text_to_12ports(clean, energy=0.55)
        org_res = self.organism.step(ports, target_duty=0.5, blackout=False, learn=True)
        self.last_prediction_error = float(org_res.sensory_error)
        self.last_overlap_strain = float(org_res.overlap_strain)
        self.last_coherence_r = float(org_res.heart_coherence_r)
        self.last_heart_energy = float(org_res.heart_energy)
        self.last_active_patch_count = int(org_res.active_patch_count)
        self.last_seam_mask = [1 if float(e) >= self.organism.seam.vigilance else 0 for e in self.organism.seam.ema_err[:16]]
        self.error_trace = (self.error_trace + [round(float(org_res.sensory_error), 5)])[-36:]
        self.arousal_trace = (self.arousal_trace + [round(float(org_res.arousal), 5)])[-36:]

        # Map high surprise turns to an invertible group move token for session-geometry tracking
        mv = GENERATOR_MOVES[self.turn_count % len(GENERATOR_MOVES)]
        self.move_word = (self.move_word + [mv])[-16:]

        # 2. MEDIUM pass: learn structured facts / macros / corrections + step causal epsilon-machine
        ingest = self.learner.ingest_turn_medium(clean, surprisal=max(0.2, float(org_res.sensory_error)))
        ek = str(ingest.get("extracted_kind", "episode"))
        causal_sym = 1 if ek in ("fact", "definition") else (2 if ek == "correction" else (3 if ingest.get("rare_flag") else 0))
        self.causal_engine.observe(
            causal_sym,
            rare_tag=(str(ingest["learned_key"]), str(ingest["learned_val"])) if ingest.get("rare_flag") and ingest.get("learned_key") else None,
        )
        if self.turn_count % 4 == 0:
            self.causal_engine.evolve_structure()
        reply = self._compose_grounded_reply(clean, ingest, org_res)

        self.episodic_anchors.append(
            {
                "turn": self.turn_count,
                "user_text": clean[:180],
                "reply_text": reply[:180],
                "salience": round(min(1.0, 0.35 + float(org_res.sensory_error) + (0.3 if ingest.get("learned_key") else 0.0)), 3),
            }
        )
        self.episodic_anchors = self.episodic_anchors[-24:]
        self.transcript_history.append(
            {
                "turn": self.turn_count,
                "engine": engine,
                "user": clean,
                "prime": reply,
                "coherence_r": round(float(org_res.heart_coherence_r), 4),
                "arousal": round(float(org_res.arousal), 4),
            }
        )
        self.transcript_history = self.transcript_history[-self.cfg.max_history :]

        tts: Dict[str, Any] = {
            "ok": False,
            "engine": "muted",
            "wav_b64": "",
            "envelope": [],
            "duration_ms": 0.0,
            "synth_ms": 0.0,
            "sample_rate": self.duplex.sample_rate,
        }
        if speak and self.consent.voice_output_enabled:
            self.is_speaking = True
            tts = self.duplex.synthesize_speech_wav_b64(reply, allow_system_tts=allow_system_tts)
            self.last_speaker_envelope = list(tts.get("envelope", []))
        else:
            self.is_speaking = False

        coord_compact, ledger_compact = self.export_session_coordinate(mode="compact")
        self.last_turn_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "ok": True,
            "turn": self.turn_count,
            "user_text": clean,
            "reply": reply,
            "stt_engine": engine,
            "ingest": ingest,
            "tts": tts,
            "coordinate_compact": coord_compact,
            "six_layer_ledger": ledger_compact,
            "latency_ms": self.last_turn_latency_ms,
            "state": self.get_status_snapshot(),
        }

    def process_audio_turn(
        self,
        wav_b64: str,
        *,
        speaker_ref_b64: Optional[str] = None,
        speak: bool = True,
        allow_system_tts: bool = True,
    ) -> Dict[str, Any]:
        """Decode volatile WAV audio, run #626 chiral echo analysis, STT on CPU, and respond."""
        import base64

        if not self.consent.microphone_enabled:
            return {
                "ok": False,
                "error": "microphone_consent_disabled",
                "consent": self.consent.to_dict(),
            }
        try:
            wav_bytes = base64.b64decode(wav_b64)
            mic_pcm, _sr = decode_wav_bytes_to_float(wav_bytes)
        except Exception as exc:
            return {"ok": False, "error": f"invalid_wav_b64: {exc}"}

        ref_pcm: Optional[np.ndarray] = None
        if speaker_ref_b64:
            try:
                ref_bytes = base64.b64decode(speaker_ref_b64)
                ref_pcm, _ = decode_wav_bytes_to_float(ref_bytes)
            except Exception:
                ref_pcm = None

        chiral = self.duplex.analyze_chiral_duplex(mic_pcm, ref_pcm)
        self.last_mic_rms = chiral.mic_rms
        self.last_echo_suppression_db = chiral.echo_suppression_db
        self.last_chiral_lz_corr = chiral.chiral_lz_corr

        stt = self.duplex.transcribe_wav_bytes(wav_bytes, load_model=True)
        text = str(stt.get("text", "")).strip()
        if not text:
            return {
                "ok": True,
                "transcribed": False,
                "stt": stt,
                "chiral": chiral.to_dict(),
                "state": self.get_status_snapshot(),
            }

        turn_out = self.process_turn(
            text,
            engine=str(stt.get("engine", "faster-whisper")),
            speak=speak,
            allow_system_tts=allow_system_tts,
        )
        turn_out["transcribed"] = True
        turn_out["stt"] = stt
        turn_out["chiral"] = chiral.to_dict()
        return turn_out

    def _build_session_state_dict(self) -> Dict[str, Any]:
        return {
            "heart_phases": self._heart_phases(),
            "heart_mags": self._heart_mags(),
            "seam_position": int(self.organism.seam.seam_cursor),
            "arousal": round(float(self.organism.heart.arousal_level), 5),
            "prediction_error": round(float(self.last_prediction_error), 5),
            "turn_count": int(self.turn_count),
            "move_word": list(self.move_word),
            "learned_facts": list(self.learner.facts),
            "compiled_macros": list(self.learner.macros),
            "episodic_anchors": list(self.episodic_anchors),
        }

    def export_session_coordinate(self, *, mode: str = "compact") -> tuple[str, Dict[str, Any]]:
        state = self._build_session_state_dict()
        tok, ledger = encode_session_coordinate(state, mode=mode)
        return tok, ledger.to_dict()

    def restore_from_coordinate(self, token: str) -> Dict[str, Any]:
        """Restore live Heart phases, Seam state, and learned facts/macros from a coordinate."""
        t0 = time.perf_counter()
        restored = restore_session_coordinate(token)
        phases = np.asarray(restored["heart_phases"][:12], dtype=np.float64)
        mags = np.asarray(restored["heart_mags"][:12], dtype=np.float64)
        psi_new = mags * (np.cos(phases) + 1j * np.sin(phases))
        self.organism.heart.psi_plus[:12] = psi_new
        self.organism.heart.psi_minus[:12] = np.conj(psi_new)
        self.organism.heart.arousal_level = float(restored.get("arousal", 0.2))
        self.organism.seam.seam_cursor = int(restored.get("seam_position", 0))
        self.turn_count = int(restored.get("turn_count", self.turn_count))
        self.move_word = list(restored.get("move_word", []))
        self.learner.facts = list(restored.get("learned_facts", []))
        self.learner.macros = list(restored.get("compiled_macros", []))
        self.episodic_anchors = list(restored.get("episodic_anchors", []))
        self.rubik_preview_phases = None
        self.rubik_preview_word = []

        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            (self.state_dir / "viva_last_coordinate.txt").write_text(token, encoding="utf-8")

        return {
            "ok": True,
            "restored_mode": restored["mode"],
            "turn_count": self.turn_count,
            "fact_count": len(self.learner.facts),
            "macro_count": len(self.learner.macros),
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "state": self.get_status_snapshot(),
        }

    def apply_sandboxed_rubik_move(self, move: str) -> Dict[str, Any]:
        """Apply a group generator move on the interactive Rubik/Torus lab preview (non-destructive)."""
        base = self.rubik_preview_phases if self.rubik_preview_phases is not None else self._heart_phases()
        if move == "RESET":
            self.rubik_preview_phases = None
            self.rubik_preview_word = []
            cur = self._heart_phases()
        elif move == "INVERT":
            inv_seq = invert_move_word(self.rubik_preview_word)
            cur = base
            for m in inv_seq:
                cur = apply_group_move_to_phases(cur, m)
            self.rubik_preview_phases = [round(float(x), 6) for x in cur]
            self.rubik_preview_word = []
        else:
            cur = apply_group_move_to_phases(base, move)
            self.rubik_preview_phases = [round(float(x), 6) for x in cur]
            self.rubik_preview_word = (self.rubik_preview_word + [move])[-24:]

        live_ph = self._heart_phases()
        rmse = float(math.sqrt(sum((a - b) ** 2 for a, b in zip(cur, live_ph)) / 12.0))
        return {
            "ok": True,
            "move": move,
            "preview_phases": [round(float(x), 5) for x in cur],
            "preview_move_word": list(self.rubik_preview_word),
            "inverse_word": invert_move_word(self.rubik_preview_word),
            "distance_from_live_rad": round(rmse, 6),
        }

    def consolidate(self, *, test_adversarial_overcompression: bool = True) -> Dict[str, Any]:
        res = self.learner.consolidate_slow(test_adversarial_overcompression=test_adversarial_overcompression)
        return res

    def rollback_last_update(self) -> Dict[str, Any]:
        if not self.learner.checkpoints:
            return {"ok": False, "error": "no_checkpoint_available"}
        ckpt = self.learner.restore_checkpoint()
        return {
            "ok": True,
            "restored_checkpoint_id": ckpt.checkpoint_id,
            "mdl_bits": ckpt.mdl_bits,
            "fact_count": len(self.learner.facts),
            "macro_count": len(self.learner.macros),
            "state": self.get_status_snapshot(),
        }

    def switch_neural_model(self, model_id: str) -> Dict[str, Any]:
        return self.neural_core.switch_model(model_id)

    def stream_chat_turn(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        speak: bool = True,
        enable_skydive: bool = True,
        engine: str = "text",
        allow_system_tts: bool = False,
    ) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Yield `(event_name, payload)` SSE pairs: text_delta -> audio_chunk -> skydive_task -> done."""
        clean = " ".join(str(text or "").strip().split())
        if not clean:
            yield ("error", {"ok": False, "error": "empty_text"})
            return

        cancel = threading.Event()
        with self._cancel_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._active_cancel = cancel

        self.turn_count += 1
        self.is_speaking = bool(speak)
        self.vocal_organ.is_speaking = bool(speak)
        t_start = time.perf_counter()
        first_audio_ms: Optional[float] = None
        chunk_idx = 0

        # Step physical Heart-Seam organism quietly alongside neural core
        ports = self._encode_text_to_12ports(clean, energy=0.55)
        org_res = self.organism.step(ports, target_duty=0.45, blackout=False, learn=True)
        self.last_prediction_error = float(org_res.sensory_error)
        self.last_overlap_strain = float(org_res.overlap_strain)
        self.last_coherence_r = float(org_res.heart_coherence_r)
        self.last_heart_energy = float(org_res.heart_energy)
        self.last_active_patch_count = int(org_res.active_patch_count)
        self.last_seam_mask = [1 if float(e) >= self.organism.seam.vigilance else 0 for e in self.organism.seam.ema_err[:16]]
        self.error_trace = (self.error_trace + [round(float(org_res.sensory_error), 5)])[-36:]
        self.arousal_trace = (self.arousal_trace + [round(float(org_res.arousal), 5)])[-36:]

        sky_ctx = self.skydive.recent_findings_context(limit=3) if enable_skydive else ""
        reply_spoken = ""
        last_metrics: Dict[str, Any] = {}
        plato_info: Dict[str, Any] = {}
        spawned_tasks: List[Dict[str, Any]] = []
        audio_chunks_meta: List[Dict[str, Any]] = []

        try:
            for ev in self.neural_core.stream_turn_sentences(
                clean,
                skydive_context=sky_ctx,
                enable_skydive=enable_skydive,
                cancel_event=cancel,
            ):
                etype = ev.get("event")
                if etype == "text_delta":
                    yield ("text_delta", {"turn": self.turn_count, "delta": ev["text"]})
                elif etype == "sentence" and speak and self.consent.voice_output_enabled and not cancel.is_set():
                    affect_speed = float(self.vocal_organ.heart.state.speaking_speed)
                    tts = self.voice_engine.synthesize_sentence(
                        ev["text"],
                        voice=voice,
                        speed=affect_speed,
                        cancel_event=cancel,
                        allow_system_fallback=allow_system_tts,
                    )
                    if tts.get("ok") and not cancel.is_set():
                        chunk_idx += 1
                        if first_audio_ms is None:
                            first_audio_ms = (time.perf_counter() - t_start) * 1000.0
                        audio_chunks_meta.append(
                            {
                                "chunk": chunk_idx,
                                "synth_ms": tts.get("synth_ms", 0.0),
                                "duration_ms": tts.get("duration_ms", 0.0),
                                "rtf": tts.get("rtf", 0.0),
                            }
                        )
                        yield (
                            "audio_chunk",
                            {
                                "turn": self.turn_count,
                                "chunk_index": chunk_idx,
                                "text": ev["text"],
                                "engine": tts.get("engine", "kokoro-82m"),
                                "sample_rate": tts.get("sample_rate", 24000),
                                "duration_ms": tts.get("duration_ms", 0.0),
                                "synth_ms": tts.get("synth_ms", 0.0),
                                "rtf": tts.get("rtf", 0.0),
                                "wav_b64": tts.get("wav_b64", ""),
                            },
                        )
                elif etype == "turn_complete":
                    reply_spoken = str(ev.get("reply_spoken", ""))
                    plato_info = dict(ev.get("plato", {}))
                    last_metrics = dict(ev.get("metrics", {}))
                    for call in ev.get("skydive_calls", []):
                        rec = self.skydive.submit(str(call.get("tool", "search_workspace")), str(call.get("arg", "")))
                        td = rec.to_dict()
                        spawned_tasks.append(td)
                        yield ("skydive_task", td)
        finally:
            self.is_speaking = False
            self.vocal_organ.is_speaking = False
            with self._cancel_lock:
                if self._active_cancel is cancel:
                    self._active_cancel = None

        self.transcript_history.append(
            {
                "turn": self.turn_count,
                "engine": engine,
                "user": clean,
                "prime": reply_spoken,
                "coherence_r": round(float(org_res.heart_coherence_r), 4),
                "arousal": round(float(org_res.arousal), 4),
            }
        )
        self.transcript_history = self.transcript_history[-self.cfg.max_history :]
        self.last_turn_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        yield ("plato_update", plato_info)
        yield (
            "done",
            {
                "ok": True,
                "turn": self.turn_count,
                "user_text": clean,
                "reply": reply_spoken,
                "first_audio_ms": round(first_audio_ms or self.last_turn_latency_ms, 1),
                "chunks_emitted": chunk_idx,
                "audio_chunks": audio_chunks_meta,
                "skydive_spawned": spawned_tasks,
                "metrics": last_metrics,
                "state": self.get_status_snapshot(),
            },
        )

    def stream_audio_turn(
        self,
        wav_b64: str,
        *,
        speaker_ref_b64: Optional[str] = None,
        voice: Optional[str] = None,
        speak: bool = True,
        enable_skydive: bool = True,
        allow_system_tts: bool = False,
    ) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Transcribe local mic WAV via faster-whisper, check #626 chiral echo, then stream chat."""
        import base64

        if not self.consent.microphone_enabled:
            yield ("error", {"ok": False, "error": "microphone_consent_disabled"})
            return
        try:
            wav_bytes = base64.b64decode(wav_b64)
            mic_pcm, _sr = decode_wav_bytes_to_float(wav_bytes)
        except Exception as exc:
            yield ("error", {"ok": False, "error": f"invalid_wav_b64: {exc}"})
            return

        ref_pcm: Optional[np.ndarray] = None
        if speaker_ref_b64:
            try:
                ref_bytes = base64.b64decode(speaker_ref_b64)
                ref_pcm, _ = decode_wav_bytes_to_float(ref_bytes)
            except Exception:
                ref_pcm = None

        chiral = self.duplex.analyze_chiral_duplex(mic_pcm, ref_pcm)
        self.last_mic_rms = chiral.mic_rms
        self.last_echo_suppression_db = chiral.echo_suppression_db
        self.last_chiral_lz_corr = chiral.chiral_lz_corr

        stt = self.duplex.transcribe_wav_bytes(wav_bytes, load_model=True)
        text = str(stt.get("text", "")).strip()
        yield ("transcript", {"ok": bool(text), "text": text, "stt": stt, "chiral": chiral.to_dict()})
        if not text:
            yield ("done", {"ok": True, "transcribed": False, "state": self.get_status_snapshot()})
            return

        yield from self.stream_chat_turn(
            text,
            voice=voice,
            speak=speak,
            enable_skydive=enable_skydive,
            engine=str(stt.get("engine", "faster-whisper")),
            allow_system_tts=allow_system_tts,
        )

    def evolve_causal_states(self) -> Dict[str, Any]:
        """Run one Causal DNA differentiate / quotient / reorganize pass and return state."""
        ev = self.causal_engine.evolve_structure()
        return {"ok": True, "evolution": ev, "state": self.get_status_snapshot()}

    def get_status_snapshot(self) -> Dict[str, Any]:
        tok_compact, ledger_compact = self.export_session_coordinate(mode="compact")
        tok_exact, ledger_exact = self.export_session_coordinate(mode="exact")
        seam_mask = list(self.last_seam_mask)
        mdl_bits = compute_knowledge_mdl_bits(self.learner.facts, self.learner.macros)
        mags = np.abs(self.organism.heart.psi_plus)
        unit_ph = np.where(mags > 1e-9, self.organism.heart.psi_plus / np.maximum(mags, 1e-9), 1.0 + 0j)
        coherence_r = float(abs(np.mean(unit_ph)))
        heart_energy = float(0.5 * (np.sum(np.abs(self.organism.heart.psi_plus) ** 2) + np.sum(np.abs(self.organism.heart.psi_minus) ** 2)))
        return {
            "ok": True,
            "service": "prime-viva-runtime",
            "provenance_mode": "CPU_FIRST_HYBRID",
            "p_vs_np_claim": "NONE",
            "coherence_equals_truth": False,
            "vacuum_energy_extraction_claimed": False,
            "instantaneous_or_ftl_communication": False,
            "consent": self.consent.to_dict(),
            "is_speaking": self.is_speaking,
            "tick_count": self.tick_count,
            "turn_count": self.turn_count,
            "barge_in_count": self.barge_in_count,
            "last_barge_in_via": self.last_barge_in_via,
            "last_barge_in_ms": self.last_barge_in_ms,
            "last_turn_latency_ms": self.last_turn_latency_ms,
            "process_rss_mb": round(_process_rss_mb(), 2),
            "heart": {
                "phases_rad": self._heart_phases(),
                "magnitudes": self._heart_mags(),
                "coherence_r": round(coherence_r, 5),
                "arousal": round(float(self.organism.heart.arousal_level), 5),
                "energy": round(heart_energy, 5),
                "seam_mask": seam_mask,
                "active_patch_count": int(self.last_active_patch_count),
                "prediction_error": round(float(self.last_prediction_error), 5),
                "overlap_strain": round(float(self.last_overlap_strain), 5),
            },
            "ports_12": self._port_readings(),
            "audio": {
                "last_mic_rms": round(float(self.last_mic_rms), 5),
                "echo_suppression_db": round(float(self.last_echo_suppression_db), 3),
                "chiral_lz_corr": round(float(self.last_chiral_lz_corr), 5),
                "speaker_envelope": list(self.last_speaker_envelope),
            },
            "memory": {
                "fact_count": len(self.learner.facts),
                "macro_count": len(self.learner.macros),
                "mdl_bits": int(mdl_bits),
                "checkpoint_count": len(self.learner.checkpoints),
                "facts": list(self.learner.facts[-12:]),
                "macros": list(self.learner.macros[-8:]),
                "proposals": [p.to_dict() for p in self.learner.proposals[-8:]],
            },
            "session_geometry": {
                "compact_coordinate": tok_compact,
                "compact_bytes": int(ledger_compact["restoration_payload_bytes"]),
                "exact_bytes": int(ledger_exact["restoration_payload_bytes"]),
                "six_layer_ledger_compact": ledger_compact,
                "move_word": list(self.move_word),
                "rubik_preview_word": list(self.rubik_preview_word),
                "rubik_inverse_word": invert_move_word(self.rubik_preview_word),
            },
            "traces": {
                "prediction_error": list(self.error_trace),
                "arousal": list(self.arousal_trace),
            },
            "causal_mechanics": {
                **self.causal_engine.metrics(),
                "causal_coord_bytes": self.causal_engine.encode_causal_coordinate()[1]["predictive_coordinate_bytes"],
                "shared_genome_bytes": self.causal_engine.encode_causal_coordinate()[1]["shared_genome_bytes"],
            },
            "neural_core": {
                "use_real_neural": self.use_real_neural,
                "model_id": getattr(self.neural_core.backend, "model_id", "unknown"),
                "voice_name": self.voice_engine.voice,
                "plato": self.neural_core.plato_mem.status(),
            },
            "skydive": {
                "tasks": self.skydive.list_tasks(limit=8),
            },
            "vocal_organ": {
                "listening_mode": self.vocal_organ.listening_mode,
                "proactive_enabled": self.vocal_organ.proactive_enabled,
                "affect": self.vocal_organ.heart.state.to_dict(),
                "formants_hz": list(self.vocal_organ.resonator.current_formants),
                "inner_monologue": self.vocal_organ.inner_monologue_hint,
                "counters": {
                    "soft_yields": self.vocal_organ.soft_yield_count,
                    "backchannels": self.vocal_organ.backchannel_triggers,
                    "proactive_speaks": self.vocal_organ.proactive_speaks,
                },
            },
            "transcript": list(self.transcript_history[-10:]),
            "provenance_catalog": PROVENANCE_CATALOG,
        }
