"""PROJECT VIVA 2.0 — Warm Neural Streaming Voice Engine (`Kokoro-82M` + Headless Fallback).

Uses cached `hexgrad/Kokoro-82M` (`voices/af_heart.pt` or selected voice) offline
at 24 kHz to produce warm, natural speech sentence-by-sentence in volatile RAM
(`0` audio persisted to disk), with immediate cancellation via `cancel_event` and
clean macOS `say` / synthetic formant fallback for CI environments without Kokoro.

Zero cross-repo imports, Python 3.9+ safe, `-W error` clean.
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from typing import Any, Dict, Optional
import wave

import numpy as np

from prime.viva.audio_duplex import VivaAudioDuplex


KOKORO_SAMPLE_RATE = 24000
DEFAULT_KOKORO_VOICE = "af_heart"


def _encode_pcm16_wav_b64(samples: np.ndarray, sample_rate: int = KOKORO_SAMPLE_RATE) -> tuple[str, int]:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -0.98, 0.98)
    pcm16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw)


class KokoroVoiceEngine:
    """Streaming 24 kHz neural TTS engine backed by cached `hexgrad/Kokoro-82M`."""

    def __init__(
        self,
        *,
        voice: str = DEFAULT_KOKORO_VOICE,
        use_headless_fallback: bool = False,
    ) -> None:
        self.voice = str(voice or DEFAULT_KOKORO_VOICE)
        self.use_headless_fallback = bool(use_headless_fallback)
        self._pipeline: Any = None
        self._checked = False
        self._available = False
        self._lock = threading.Lock()
        self._fallback = VivaAudioDuplex(tts_voice="Samantha")
        self.load_seconds = 0.0

    def ensure_loaded(self) -> bool:
        if self.use_headless_fallback:
            return False
        if self._checked:
            return self._available
        with self._lock:
            if self._checked:
                return self._available
            self._checked = True
            try:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                t0 = time.perf_counter()
                from kokoro import KPipeline  # type: ignore

                self._pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
                self._available = True
                self.load_seconds = round(time.perf_counter() - t0, 3)
            except Exception:
                self._pipeline = None
                self._available = False
            return self._available

    def synthesize_sentence(
        self,
        sentence: str,
        *,
        voice: Optional[str] = None,
        speed: float = 1.03,
        cancel_event: Optional[threading.Event] = None,
        allow_system_fallback: bool = False,
    ) -> Dict[str, Any]:
        """Synthesize one natural spoken sentence to in-RAM base64 WAV + RTF telemetry."""
        t0 = time.perf_counter()
        clean = " ".join(str(sentence or "").strip().split())
        if not clean:
            return {"ok": False, "engine": "none", "wav_b64": "", "duration_ms": 0.0, "synth_ms": 0.0, "rtf": 0.0}

        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "engine": "cancelled", "wav_b64": "", "duration_ms": 0.0, "synth_ms": 0.0, "rtf": 0.0}

        if self.ensure_loaded() and self._pipeline is not None:
            v_name = str(voice or self.voice)
            chunks = []
            with self._lock:
                for _gs, _ps, audio in self._pipeline(clean, voice=v_name, speed=float(speed)):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    chunks.append(np.asarray(audio, dtype=np.float32))
            if cancel_event is not None and cancel_event.is_set():
                return {"ok": False, "engine": "cancelled", "wav_b64": "", "duration_ms": 0.0, "synth_ms": 0.0, "rtf": 0.0}
            if chunks:
                pcm = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
                wav_b64, wav_bytes = _encode_pcm16_wav_b64(pcm, sample_rate=KOKORO_SAMPLE_RATE)
                synth_s = time.perf_counter() - t0
                audio_s = float(pcm.size) / float(KOKORO_SAMPLE_RATE)
                return {
                    "ok": True,
                    "engine": f"kokoro-82m:{v_name}",
                    "provenance": "A_external_pretrained_weights",
                    "sample_rate": KOKORO_SAMPLE_RATE,
                    "duration_ms": round(audio_s * 1000.0, 1),
                    "synth_ms": round(synth_s * 1000.0, 1),
                    "rtf": round(synth_s / max(1e-6, audio_s), 3),
                    "wav_bytes": wav_bytes,
                    "wav_b64": wav_b64,
                }

        # Clean fallback ONLY in headless CI when Kokoro is omitted
        fb = self._fallback.synthesize_speech_wav_b64(clean, allow_system_tts=allow_system_fallback)
        fb["rtf"] = round(float(fb.get("synth_ms", 1.0)) / max(1.0, float(fb.get("duration_ms", 100.0))), 3)
        return fb
