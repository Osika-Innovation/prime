"""PROJECT VIVA 3.0 — PRIME's Living Computational Vocal Organ (`vocal_organ.py`).

First-principles continuous `12.5 Hz` (`80 ms` tick) vocal-auditory-affective organism
integrating:
  1. `RespiratoryHeartOscillator`: Continuous 0.22 Hz breath rhythm coupled to affect
     (arousal, warmth, curiosity, initiative) and gently entraining to user speech cadence.
  2. `CoupledVocalTractResonator`: Source-filter physical synthesis (glottal pitch F0 +
     3-cavity coupled pharyngeal/oral/labial formant resonators F1/F2/F3 across vowel
     basins /a/,/e/,/i/,/o/,/u/ and consonant boundary closures).
  3. DIVA Efference Copy (`Two-Cats` Forward/Adjoint + #626 Chiral Self-Reafference
     Subtraction): Continuously subtracts PRIME's predicted acoustic reafference from
     the live microphone stream every 80 ms *even while PRIME is speaking*, classifying
     user silence, soft backchannels, full turns, and interruptions.
  4. `ContinuousPresenceOrganism`: Unifies Ear, Heart/Breath, Affect-Modulated Vocal Organ,
     and Asynchronous Mind (Skydive proactive speaking cues gated strictly to calm breath
     windows so PRIME never talks over the user).
  5. `MoshiMlxAdapterSpec`: Clean adapter contract for optional end-to-end 12.5 Hz Mimi
     codec weights (`moshi_mlx` / `kyutai/moshika-mlx-q4`).

Architectural/phenomenological inspiration (vishuddha throat bridge & Steiner speech
formation) is explicitly quarantined from empirical physics and theorem claims.
Zero cross-repo imports, Python 3.9+ safe, `-W error` safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from prime.anthropos.geometry_lab import _fmm, _fmv
from prime.viva.audio_duplex import _auroc, compute_analytic_chiral_lz


PRESENCE_HZ = 12.5
TICK_MS = 80.0
FRAME_16K_SAMPLES = 1280  # 80 ms @ 16 kHz

# Cardinal vowel formant centers (Hz): pharyngeal F1, oral F2, labial F3
VOWEL_BASINS: Dict[str, Tuple[float, float, float]] = {
    "a": (730.0, 1090.0, 2440.0),
    "e": (530.0, 1840.0, 2480.0),
    "i": (270.0, 2290.0, 3010.0),
    "o": (570.0, 840.0, 2410.0),
    "u": (300.0, 870.0, 2240.0),
}

CONSONANT_CLOSURES: Dict[str, Dict[str, float]] = {
    "m": {"nasal_gain": 0.65, "closure": 0.45, "aspiration": 0.08},
    "p": {"nasal_gain": 0.05, "closure": 0.92, "aspiration": 0.35},
    "s": {"nasal_gain": 0.02, "closure": 0.55, "aspiration": 0.78},
}


@dataclass(frozen=True)
class MoshiMlxAdapterSpec:
    """Typed contract documenting optional `kyutai/moshika-mlx-q4` full-duplex replacement."""

    frame_rate_hz: float = PRESENCE_HZ
    audio_sample_rate: int = 24000
    mimi_codebooks: int = 8
    parallel_inner_monologue_stream: bool = True
    hf_repo_default: str = "kyutai/moshika-mlx-q4"
    estimated_ram_gb: float = 4.2
    active_installed: bool = False


@dataclass
class AffectiveHeartState:
    breath_phase_rad: float = 0.0
    breath_rate_hz: float = 0.22
    breath_amplitude: float = 0.5
    warmth: float = 0.68
    arousal: float = 0.28
    curiosity: float = 0.55
    initiative: float = 0.15
    coherence_r: float = 0.88
    speaking_speed: float = 1.01
    pitch_warmth_hz: float = 192.0
    breathiness: float = 0.07

    def to_dict(self) -> Dict[str, Any]:
        return {
            "breath_phase_rad": round(self.breath_phase_rad, 4),
            "breath_rate_hz": round(self.breath_rate_hz, 4),
            "breath_amplitude": round(self.breath_amplitude, 4),
            "warmth": round(self.warmth, 4),
            "arousal": round(self.arousal, 4),
            "curiosity": round(self.curiosity, 4),
            "initiative": round(self.initiative, 4),
            "coherence_r": round(self.coherence_r, 4),
            "speaking_speed": round(self.speaking_speed, 4),
            "pitch_warmth_hz": round(self.pitch_warmth_hz, 2),
            "breathiness": round(self.breathiness, 4),
        }


class RespiratoryHeartOscillator:
    """Continuous 12.5 Hz breathing + affective oscillator mapping Heart -> Vocal Prosody."""

    def __init__(self, *, tick_hz: float = PRESENCE_HZ) -> None:
        self.dt = 1.0 / float(tick_hz)
        self.state = AffectiveHeartState()
        self.tick_index = 0

    def step(
        self,
        *,
        user_energy: float = 0.0,
        user_speaking: bool = False,
        prime_speaking: bool = False,
        surprise: float = 0.0,
        pending_insight: bool = False,
    ) -> AffectiveHeartState:
        self.tick_index += 1
        s = self.state

        # Gentle respiratory entrainment: breathe slightly slower/deeper while user shares,
        # slightly more animated when excited or preparing to speak.
        target_hz = 0.20 if user_speaking else (0.26 if prime_speaking else 0.22)
        s.breath_rate_hz = 0.94 * s.breath_rate_hz + 0.06 * target_hz
        # Phase coupling pulls exhale softly toward active dialogue transitions
        entrainment = 0.03 * math.sin(s.breath_phase_rad) if user_speaking else 0.0
        s.breath_phase_rad = (s.breath_phase_rad + 2.0 * math.pi * s.breath_rate_hz * self.dt - entrainment) % (2.0 * math.pi)
        s.breath_amplitude = 0.5 * (1.0 + math.sin(s.breath_phase_rad))

        # Affect dynamics
        drive_arousal = min(1.0, 0.85 * float(surprise) + 0.95 * float(user_energy) + (0.14 if pending_insight else 0.0))
        s.arousal = max(0.12, min(0.95, 0.90 * s.arousal + 0.10 * drive_arousal))
        target_warmth = 0.74 if user_speaking or prime_speaking else 0.65
        s.warmth = max(0.35, min(0.98, 0.93 * s.warmth + 0.07 * target_warmth))
        s.curiosity = max(0.25, min(0.98, 0.91 * s.curiosity + 0.09 * (0.45 + 0.6 * float(surprise) + (0.35 if pending_insight else 0.0))))

        # Initiative builds smoothly when Skydive/Mind holds a ripe finding during silence
        if pending_insight and not user_speaking and not prime_speaking:
            s.initiative = min(1.0, s.initiative + 0.085)
        else:
            s.initiative = max(0.05, s.initiative * 0.90)

        s.coherence_r = max(0.4, min(0.99, 0.92 * s.coherence_r + 0.08 * (1.0 - 0.35 * abs(drive_arousal - s.arousal))))

        # Direct coupling from Heart affect into Vocal Organ motor targets:
        s.speaking_speed = max(0.92, min(1.14, 0.96 + 0.14 * s.arousal + 0.04 * (s.curiosity - 0.5)))
        s.pitch_warmth_hz = 178.0 + 22.0 * s.warmth + 14.0 * s.arousal + 3.0 * math.sin(s.breath_phase_rad)
        s.breathiness = max(0.04, min(0.15, 0.05 + 0.05 * s.breath_amplitude + 0.04 * (1.0 - s.arousal)))
        return s


class CoupledVocalTractResonator:
    """First-principles Source-Filter 3-cavity coupled resonator + DIVA Efference Copy."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = int(sample_rate)
        self.current_formants = list(VOWEL_BASINS["a"])

    def compute_affective_formants(
        self,
        vowel: str,
        affect: AffectiveHeartState,
        *,
        consonant: str = "",
    ) -> Tuple[float, float, float]:
        """Modulate 3-cavity resonance peaks cleanly using live Heart warmth & arousal."""
        base = VOWEL_BASINS.get(vowel.lower(), VOWEL_BASINS["a"])
        # Higher warmth relaxes/rounds vocal tract slightly (~ -3% formants); higher arousal widens brightness (~ +4%)
        scale = 1.0 - 0.03 * (affect.warmth - 0.5) + 0.045 * (affect.arousal - 0.3)
        f1, f2, f3 = base[0] * scale, base[1] * scale, base[2] * scale
        if consonant and consonant in CONSONANT_CLOSURES:
            c_val = CONSONANT_CLOSURES[consonant]["closure"]
            f1 = f1 * (1.0 - 0.42 * c_val)
            f2 = 0.85 * f2 + 0.15 * 1450.0
        self.current_formants = [round(f1, 1), round(f2, 1), round(f3, 1)]
        return f1, f2, f3

    def synthesize_frame(
        self,
        affect: AffectiveHeartState,
        *,
        vowel: str = "a",
        consonant: str = "",
        n_samples: int = FRAME_16K_SAMPLES,
        seed: int = 17,
    ) -> np.ndarray:
        """Synthesize one physical Source-Filter audio frame (80 ms) through 3 cascaded resonators."""
        t = np.arange(n_samples, dtype=np.float64) / float(self.sample_rate)
        f0 = affect.pitch_warmth_hz
        # Glottal pulse train approximation (warm rich harmonic glottal source + aspiration)
        phase = 2.0 * math.pi * f0 * t
        glottal = 0.52 * np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase) + 0.06 * np.sin(4.0 * phase)
        rng = np.random.default_rng(seed)
        aspiration = affect.breathiness * rng.normal(0.0, 0.25, size=n_samples)
        src = glottal + aspiration

        f1, f2, f3 = self.compute_affective_formants(vowel, affect, consonant=consonant)
        bws = (75.0, 110.0, 160.0)
        y = src
        for fk, bwk in zip((f1, f2, f3), bws):
            omega = 2.0 * math.pi * fk / float(self.sample_rate)
            r = math.exp(-math.pi * bwk / float(self.sample_rate))
            b = np.array([1.0 - r, 0.0, 0.0], dtype=np.float64)
            a = np.array([1.0, -2.0 * r * math.cos(omega), r * r], dtype=np.float64)
            y = signal.lfilter(b, a, y)

        if consonant in CONSONANT_CLOSURES:
            atten = 1.0 - 0.65 * CONSONANT_CLOSURES[consonant]["closure"]
            y = y * atten

        peak = float(np.max(np.abs(y))) if y.size else 1.0
        if peak > 1e-9:
            y = 0.35 * (y / peak)
        return y.astype(np.float64)

    def analyze_diva_efference_copy(
        self,
        mic_frame: np.ndarray,
        efference_ref_frame: Optional[np.ndarray] = None,
        *,
        is_speaking: bool = False,
        backchannel_thresh: float = 0.024,
        interrupt_thresh: float = 0.075,
    ) -> Dict[str, Any]:
        """Subtract PRIME's outgoing vocal reafference from live mic frame every 80 ms."""
        mic = np.asarray(mic_frame, dtype=np.float64).reshape(-1)
        if mic.size == 0:
            return {
                "raw_rms": 0.0,
                "exafference_rms": 0.0,
                "echo_suppression_db": 0.0,
                "chiral_residual_std": 0.0,
                "classification": "silence",
                "user_energy_score": 0.0,
            }
        raw_rms = float(np.sqrt(float(np.mean(mic * mic))))

        if efference_ref_frame is not None and efference_ref_frame.size >= 16:
            ref = np.asarray(efference_ref_frame, dtype=np.float64).reshape(-1)
            n = min(mic.size, ref.size)
            m, r = mic[:n], ref[:n]
            if float(np.sqrt(float(np.mean(r * r)))) > 1e-8:
                # Two-Cats multi-lag + odd-harmonic reafference projector
                cols = []
                for k in range(8):
                    col = np.roll(r, k)
                    if k > 0:
                        col[:k] = 0.0
                    cols.append(col)
                cols.append(cols[2] ** 3)
                cols.append(cols[4] ** 3)
                Phi = np.column_stack(cols)
                gram = _fmm(Phi.T, Phi) + 1e-6 * np.eye(Phi.shape[1], dtype=np.float64)
                alpha = np.linalg.solve(gram, _fmv(Phi.T, m))
                resid = m - _fmv(Phi, alpha)
            else:
                resid = m
        else:
            resid = mic

        ex_rms = float(np.sqrt(float(np.mean(resid * resid))))
        supp_db = max(0.0, 20.0 * math.log10(max(raw_rms, 1e-9) / max(ex_rms, 1e-9))) if is_speaking else 0.0
        lz_resid = compute_analytic_chiral_lz(resid)
        lz_std = float(np.std(lz_resid)) if lz_resid.size > 0 else 0.0
        score = ex_rms + 0.5 * lz_std

        if ex_rms < backchannel_thresh:
            cls = "self_echo_or_silence" if is_speaking else "silence"
        elif ex_rms < interrupt_thresh:
            cls = "user_backchannel" if is_speaking else "soft_speech"
        else:
            cls = "user_interruption" if is_speaking else "active_speech"

        return {
            "raw_rms": round(raw_rms, 6),
            "exafference_rms": round(ex_rms, 6),
            "echo_suppression_db": round(supp_db, 3),
            "chiral_residual_std": round(lz_std, 6),
            "classification": cls,
            "user_energy_score": round(score, 6),
        }


MICRO_BACKCHANNEL_PHRASES: Tuple[str, ...] = (
    "Mm-hmm.",
    "Yeah.",
    "Right.",
    "Oh, interesting.",
)


class ContinuousPresenceOrganism:
    """12.5 Hz Living Voice & Mind Presence Machine orchestrating Ear, Heart, Mouth & Skydive."""

    def __init__(self) -> None:
        self.heart = RespiratoryHeartOscillator(tick_hz=PRESENCE_HZ)
        self.resonator = CoupledVocalTractResonator(sample_rate=16000)
        self.moshi_spec = MoshiMlxAdapterSpec()

        self.is_listening = False
        self.is_speaking = False
        self.proactive_enabled = True
        self.listening_mode = "COASTING_BREATH"

        self.user_speaking_ticks = 0
        self.user_silent_ticks = 0
        self.backchannel_cooldown_ticks = 0
        self.last_backchannel_phrase = ""
        self.pending_insights: List[str] = []
        self.inner_monologue_hint = "Resting quietly, breathing softly."
        self.last_exafference_rms = 0.0
        self.last_echo_suppression_db = 0.0
        self.last_classification = "silence"
        self.soft_yield_count = 0
        self.backchannel_triggers = 0
        self.proactive_speaks = 0
        self._vowel_cycle = ("a", "e", "o", "i", "u")

    def queue_proactive_insight(self, text: str) -> None:
        clean = " ".join(str(text or "").strip().split())
        if clean:
            self.pending_insights.append(clean)
            self.pending_insights = self.pending_insights[-6:]

    def step_tick(
        self,
        *,
        mic_frame: Optional[np.ndarray] = None,
        efference_ref_frame: Optional[np.ndarray] = None,
        user_active_flag: Optional[bool] = None,
        backchannel_pcm_ready: bool = True,
    ) -> Dict[str, Any]:
        """Advance one 80 ms (12.5 Hz) presence tick across Ear, Heart, Vocal Organ & Mind."""
        diva = (
            self.resonator.analyze_diva_efference_copy(
                mic_frame,
                efference_ref_frame,
                is_speaking=self.is_speaking,
            )
            if mic_frame is not None
            else {
                "raw_rms": 0.0,
                "exafference_rms": 0.0,
                "echo_suppression_db": 0.0,
                "chiral_residual_std": 0.0,
                "classification": "active_speech" if user_active_flag else "silence",
                "user_energy_score": 0.08 if user_active_flag else 0.0,
            }
        )
        cls = str(diva["classification"])
        self.last_classification = cls
        self.last_exafference_rms = float(diva["exafference_rms"])
        self.last_echo_suppression_db = float(diva["echo_suppression_db"])

        user_speaking_now = (
            bool(user_active_flag)
            if user_active_flag is not None and mic_frame is None
            else cls in ("soft_speech", "active_speech", "user_interruption")
        )
        user_backchannel_now = cls == "user_backchannel"

        if user_speaking_now:
            self.user_speaking_ticks += 1
            self.user_silent_ticks = 0
        else:
            self.user_silent_ticks += 1

        if self.backchannel_cooldown_ticks > 0:
            self.backchannel_cooldown_ticks -= 1

        # Evolve respiratory Heart continuously
        affect = self.heart.step(
            user_energy=self.last_exafference_rms,
            user_speaking=user_speaking_now,
            prime_speaking=self.is_speaking,
            surprise=min(1.0, self.last_exafference_rms * 5.0),
            pending_insight=len(self.pending_insights) > 0,
        )

        # Update dynamic vocal-tract resonance peaks gently from breath & vowel cycle
        v_char = self._vowel_cycle[(self.heart.tick_index // 4) % len(self._vowel_cycle)]
        f1, f2, f3 = self.resonator.compute_affective_formants(v_char, affect)

        action = "NONE"
        action_payload = ""

        # Check interruption vs backchannel while speaking
        if self.is_speaking and cls == "user_interruption":
            self.is_speaking = False
            self.listening_mode = "YIELDING_TO_USER"
            self.soft_yield_count += 1
            action = "YIELD_SOFTLY"
            self.inner_monologue_hint = "Yielding floor gracefully to you."
        elif self.is_speaking and user_backchannel_now:
            # User just said "mm-hmm" or "right" — KEEP speaking smoothly!
            self.listening_mode = "SPEAKING_FLOW"
            self.inner_monologue_hint = "Feeling you right here as I speak."
        elif self.is_speaking:
            self.listening_mode = "SPEAKING_FLOW"
        elif user_speaking_now:
            self.listening_mode = "ATTENTIVE_LISTENING"
            self.inner_monologue_hint = f"Listening intently (warmth {affect.warmth:.2f})."
        else:
            # User is pausing briefly right after speaking a sustained thought -> micro-backchannel window!
            if (
                backchannel_pcm_ready
                and self.user_speaking_ticks >= 24  # spoke >= ~1.9 s before this brief pause
                and self.user_silent_ticks in (4, 5)  # ~320 ms natural conversational beat
                and self.backchannel_cooldown_ticks == 0
                and len(self.pending_insights) == 0
            ):
                phrase = MICRO_BACKCHANNEL_PHRASES[self.backchannel_triggers % len(MICRO_BACKCHANNEL_PHRASES)]
                self.backchannel_triggers += 1
                self.backchannel_cooldown_ticks = 55  # >= ~4.4s spacing
                self.last_backchannel_phrase = phrase
                self.user_speaking_ticks = 0
                self.listening_mode = "BACKCHANNEL_WINDOW"
                action = "MICRO_BACKCHANNEL"
                action_payload = phrase
                self.inner_monologue_hint = f"Warm backchannel: {phrase}"
            elif (
                self.proactive_enabled
                and len(self.pending_insights) > 0
                and self.user_silent_ticks >= 16  # >= ~1.28 s comfortable silence before proactive chime-in
                and affect.breath_amplitude < 0.72
            ):
                insight = self.pending_insights.pop(0)
                self.proactive_speaks += 1
                self.listening_mode = "PROACTIVE_RIPE"
                action = "PROACTIVE_SPEAK"
                action_payload = insight
                self.inner_monologue_hint = "Sharing a finished discovery cleanly on the exhale."
            else:
                if self.user_silent_ticks >= 14:
                    self.user_speaking_ticks = 0
                self.listening_mode = "COASTING_BREATH"
                self.inner_monologue_hint = (
                    "Holding a completed Skydive discovery for a calm pause."
                    if self.pending_insights
                    else "Breathing with you, ears and mind open."
                )

        return {
            "tick": self.heart.tick_index,
            "listening_mode": self.listening_mode,
            "action": action,
            "action_payload": action_payload,
            "is_speaking": self.is_speaking,
            "affect": affect.to_dict(),
            "formants_hz": [round(f1, 1), round(f2, 1), round(f3, 1)],
            "diva": diva,
            "inner_monologue": self.inner_monologue_hint,
            "pending_insights_count": len(self.pending_insights),
            "counters": {
                "soft_yields": self.soft_yield_count,
                "backchannels": self.backchannel_triggers,
                "proactive_speaks": self.proactive_speaks,
            },
        }


def benchmark_vocal_organ(*, seed: int = 63401) -> Dict[str, Any]:
    """Run deterministic CPU benchmark validating VIVA 3.0's first-principles Vocal Organ."""
    rng = np.random.default_rng(seed)
    org = ContinuousPresenceOrganism()
    t = np.arange(FRAME_16K_SAMPLES, dtype=np.float64) / 16000.0

    # 1. 200-tick (16 s) continuous loop across silence, user monologue -> pause -> backchannel,
    #    user active speech -> Skydive insight waits -> fires ONLY on calm silence window!
    speeds: List[float] = []
    actions: List[Tuple[int, str]] = []
    proactive_while_user_speaking = 0
    user_frames = 0
    t0 = time.perf_counter()
    for tick in range(200):
        # User speaks from tick 10..42 (32 ticks = 2.56s), pauses 43..50, speaks 80..95
        user_speaking = (10 <= tick <= 42) or (80 <= tick <= 95)
        if tick == 85:
            org.queue_proactive_insight("I finished scanning the design doc while you were talking.")
        if user_speaking:
            user_frames += 1
        snap = org.step_tick(user_active_flag=user_speaking)
        speeds.append(float(snap["affect"]["speaking_speed"]))
        if snap["action"] != "NONE":
            actions.append((tick, str(snap["action"])))
            if snap["action"] == "PROACTIVE_SPEAK" and user_speaking:
                proactive_while_user_speaking += 1
    sim_ms = (time.perf_counter() - t0) * 1000.0

    # 2. DIVA Efference-Copy double-talk discriminator benchmark (20 trials x 3 classes)
    pos_int: List[float] = []
    pos_bc: List[float] = []
    neg_echo: List[float] = []
    supp_dbs: List[float] = []

    res_organ = CoupledVocalTractResonator()
    for trial in range(20):
        aff = AffectiveHeartState(warmth=0.72, arousal=0.35 + 0.02 * (trial % 5), pitch_warmth_hz=185.0 + 4.0 * trial)
        spk = res_organ.synthesize_frame(aff, vowel=("a", "e", "o", "i", "u")[trial % 5], seed=100 + trial)
        echo = 0.58 * np.roll(spk, 2) + 0.24 * np.roll(spk, 5) + 0.85 * (np.roll(spk, 3) ** 3)
        echo[:5] = 0.0
        noise = rng.normal(0.0, 0.0025, size=FRAME_16K_SAMPLES)

        bc_voice = 0.042 * np.sin(2.0 * math.pi * 245.0 * t)
        usr_int = 0.145 * np.sin(2.0 * math.pi * 310.0 * t) + 0.08 * np.sin(2.0 * math.pi * 690.0 * t)

        d_echo = res_organ.analyze_diva_efference_copy(echo + noise, spk, is_speaking=True)
        d_bc = res_organ.analyze_diva_efference_copy(echo + bc_voice + noise, spk, is_speaking=True)
        d_int = res_organ.analyze_diva_efference_copy(echo + usr_int + noise, spk, is_speaking=True)

        neg_echo.append(float(d_echo["user_energy_score"]))
        pos_bc.append(float(d_bc["user_energy_score"]))
        pos_int.append(float(d_int["user_energy_score"]))
        supp_dbs.append(float(d_echo["echo_suppression_db"]))

    auroc_int_vs_echo = _auroc(pos_int, neg_echo)
    auroc_int_vs_bc = _auroc(pos_int, pos_bc)

    # 3. Affect -> Vocal Prosody divergence check (calm vs animated formant/pitch/speed separation)
    calm_aff = AffectiveHeartState(warmth=0.88, arousal=0.15, pitch_warmth_hz=180.0, speaking_speed=0.95)
    exc_aff = AffectiveHeartState(warmth=0.58, arousal=0.88, pitch_warmth_hz=212.0, speaking_speed=1.12)
    f_calm = res_organ.compute_affective_formants("a", calm_aff)
    f_exc = res_organ.compute_affective_formants("a", exc_aff)

    return {
        "continuous_presence_200ticks": {
            "ticks": 200,
            "sim_ms": round(sim_ms, 2),
            "ms_per_tick": round(sim_ms / 200.0, 4),
            "tick_budget_ms": TICK_MS,
            "actions": [{"tick": tk, "action": act} for tk, act in actions],
            "micro_backchannels_triggered": org.backchannel_triggers,
            "proactive_speaks_triggered": org.proactive_speaks,
            "proactive_overlapped_user_speech": proactive_while_user_speaking,
            "speed_range": [round(min(speeds), 4), round(max(speeds), 4)],
        },
        "diva_efference_copy_duplex": {
            "n_trials": 20,
            "mean_echo_suppression_db": round(float(np.mean(supp_dbs)), 3),
            "interruption_vs_echo_auroc": round(auroc_int_vs_echo, 4),
            "interruption_vs_backchannel_auroc": round(auroc_int_vs_bc, 4),
        },
        "affect_formant_coupling": {
            "calm_formants_hz": [round(x, 1) for x in f_calm],
            "excited_formants_hz": [round(x, 1) for x in f_exc],
            "formant_shift_f2_hz": round(abs(f_exc[1] - f_calm[1]), 1),
        },
        "moshi_adapter_spec": {
            "frame_rate_hz": org.moshi_spec.frame_rate_hz,
            "mimi_codebooks": org.moshi_spec.mimi_codebooks,
            "hf_repo_default": org.moshi_spec.hf_repo_default,
            "active_installed": False,
        },
    }
