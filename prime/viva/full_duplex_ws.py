"""PROJECT VIVA 3.0 — 12.5 Hz (80 ms) Full-Duplex WebSocket Living Loop (`full_duplex_ws.py`).

Connects Kin cleanly to `VivaLivingVoiceRuntime` over `ws://127.0.0.1:8773` with:
  - Continuous `12.5 Hz` (`80 ms`) breath, affect, formant, and DIVA exafference stream;
  - Real-time incoming mic PCM frame analysis even while PRIME is speaking;
  - Pre-cached warm `Kokoro-82M` micro-backchannels (`< 1 ms` trigger);
  - Affect-modulated `Kokoro-82M` speed + streaming `Qwen3` inner monologue & speech;
  - Asynchronous `SkydiveAsyncExecutor` notifications + breath-gated proactive speaking.

Loopback-only (`127.0.0.1`), zero cloud upload, zero raw audio saved to disk.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from typing import Any, Dict, Optional, Set

import numpy as np

from prime.viva.vocal_organ import MICRO_BACKCHANNEL_PHRASES, TICK_MS


class LivePresenceHub:
    """Thread-safe asyncio bridge driving 12.5 Hz WebSocket full-duplex presence."""

    def __init__(self, runtime: Any, *, host: str = "127.0.0.1", port: int = 8773) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"Full-duplex WebSocket is loopback-only; refusing {host!r}")
        self.rt = runtime
        self.host = host
        self.port = int(port)
        self._clients: Set[Any] = set()
        self._backchannel_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_warmed = False
        self._latest_mic_frame: Optional[np.ndarray] = None
        self._latest_ref_frame: Optional[np.ndarray] = None
        self._latest_user_flag: bool = False
        self._mic_pcm_accum: list[np.ndarray] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._turn_lock = threading.Lock()

        # Subscribe to background Skydive completion so PRIME wakes with ripe discoveries
        self.rt.skydive.subscribe(self._on_skydive_event)

    def warm_backchannel_cache(self) -> None:
        if self._cache_warmed:
            return
        self._cache_warmed = True
        for phrase in MICRO_BACKCHANNEL_PHRASES:
            res = self.rt.voice_engine.synthesize_sentence(phrase, speed=0.98)
            if res.get("ok") and res.get("wav_b64"):
                self._backchannel_cache[phrase] = {
                    "phrase": phrase,
                    "wav_b64": res["wav_b64"],
                    "sample_rate": res.get("sample_rate", 24000),
                    "duration_ms": res.get("duration_ms", 450.0),
                    "engine": res.get("engine", "kokoro-82m"),
                }

    def _on_skydive_event(self, task_dict: Dict[str, Any]) -> None:
        if task_dict.get("status") == "DONE" and task_dict.get("summary"):
            self.rt.vocal_organ.queue_proactive_insight(
                f"Earlier Skydive task {task_dict.get('tool')} on {task_dict.get('arg')} finished: {task_dict.get('summary')}"
            )
        if self._loop is not None and self._clients:
            msg = json.dumps({"type": "skydive_task", "task": task_dict}, separators=(",", ":"))
            asyncio.run_coroutine_threadsafe(self._broadcast_raw(msg), self._loop)

    async def _broadcast_raw(self, raw: str) -> None:
        dead = []
        for ws in list(self._clients):
            try:
                await ws.send(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def _run_chat_stream_sync(
        self,
        text: str,
        *,
        voice: Optional[str],
        loop: asyncio.AbstractEventLoop,
        enable_skydive: bool = True,
    ) -> None:
        with self._turn_lock:
            self.rt.vocal_organ.is_speaking = True
            try:
                for ev_name, payload in self.rt.stream_chat_turn(
                    text,
                    voice=voice,
                    speak=True,
                    enable_skydive=enable_skydive,
                    engine="ws_full_duplex",
                    allow_system_tts=False,
                ):
                    msg = json.dumps({"type": ev_name, **payload}, separators=(",", ":"))
                    asyncio.run_coroutine_threadsafe(self._broadcast_raw(msg), loop)
            finally:
                self.rt.vocal_organ.is_speaking = False

    def _run_audio_utterance_sync(
        self,
        wav_b64: str,
        *,
        voice: Optional[str],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        with self._turn_lock:
            self.rt.vocal_organ.is_speaking = True
            try:
                for ev_name, payload in self.rt.stream_audio_turn(
                    wav_b64,
                    voice=voice,
                    speak=True,
                    enable_skydive=True,
                    allow_system_tts=False,
                ):
                    msg = json.dumps({"type": ev_name, **payload}, separators=(",", ":"))
                    asyncio.run_coroutine_threadsafe(self._broadcast_raw(msg), loop)
            finally:
                self.rt.vocal_organ.is_speaking = False

    async def _handle_client(self, ws: Any) -> None:
        self._clients.add(ws)
        self.rt.vocal_organ.is_listening = True
        try:
            async for raw_msg in ws:
                try:
                    data = json.loads(raw_msg)
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                mtype = str(data.get("type", ""))
                if mtype == "mic_pcm":
                    b64 = str(data.get("pcm_f32_b64", ""))
                    if b64:
                        arr = np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(np.float64)
                        self._latest_mic_frame = arr
                        self._mic_pcm_accum.append(arr)
                        if len(self._mic_pcm_accum) > 150:
                            self._mic_pcm_accum = self._mic_pcm_accum[-150:]
                    self._latest_user_flag = bool(data.get("in_speech", False))
                elif mtype == "voice_activity":
                    self._latest_user_flag = bool(data.get("in_speech", False))
                    if self._latest_user_flag and self.rt.vocal_organ.is_speaking:
                        self.rt.barge_in(via="ws_full_duplex_vad")
                        self.rt.vocal_organ.is_speaking = False
                        await ws.send(json.dumps({"type": "yield_audio", "reason": "user_speaking"}))
                elif mtype == "proactive_toggle":
                    self.rt.vocal_organ.proactive_enabled = bool(data.get("enabled", True))
                elif mtype == "barge_in":
                    self.rt.barge_in(via=str(data.get("via", "ws_barge_in")))
                    self.rt.vocal_organ.is_speaking = False
                    await ws.send(json.dumps({"type": "yield_audio", "reason": "manual_barge_in"}))
                elif mtype == "chat_text":
                    txt = str(data.get("text", "")).strip()
                    voice = data.get("voice")
                    if txt and self._loop is not None:
                        threading.Thread(
                            target=self._run_chat_stream_sync,
                            args=(txt,),
                            kwargs={"voice": voice, "loop": self._loop, "enable_skydive": bool(data.get("enable_skydive", True))},
                            daemon=True,
                        ).start()
                elif mtype == "audio_wav":
                    wb64 = str(data.get("wav_b64", "")).strip()
                    voice = data.get("voice")
                    if wb64 and self._loop is not None:
                        threading.Thread(
                            target=self._run_audio_utterance_sync,
                            args=(wb64,),
                            kwargs={"voice": voice, "loop": self._loop},
                            daemon=True,
                        ).start()
        finally:
            self._clients.discard(ws)
            if not self._clients:
                self.rt.vocal_organ.is_listening = False

    async def _presence_ticker(self) -> None:
        interval = TICK_MS / 1000.0
        while self._stop_event is not None and not self._stop_event.is_set():
            snap = self.rt.vocal_organ.step_tick(
                mic_frame=self._latest_mic_frame,
                efference_ref_frame=self._latest_ref_frame,
                user_active_flag=self._latest_user_flag,
                backchannel_pcm_ready=len(self._backchannel_cache) > 0,
            )
            self._latest_mic_frame = None

            if self._clients:
                msg = json.dumps({"type": "presence_tick", **snap}, separators=(",", ":"))
                await self._broadcast_raw(msg)

                act = snap.get("action")
                payload = str(snap.get("action_payload", ""))
                if act == "YIELD_SOFTLY":
                    self.rt.barge_in(via="diva_interruption")
                    await self._broadcast_raw(json.dumps({"type": "yield_audio", "reason": "diva_interruption"}))
                elif act == "MICRO_BACKCHANNEL" and payload in self._backchannel_cache:
                    bc = self._backchannel_cache[payload]
                    await self._broadcast_raw(json.dumps({"type": "micro_backchannel", **bc}))
                elif act == "PROACTIVE_SPEAK" and payload and self._loop is not None:
                    # PRIME gently shares finished Skydive finding naturally via Qwen3 + Kokoro
                    prompt = (
                        f"You just finished a background Skydive check during a quiet pause: {payload}. "
                        "Mention what you found warmly in 1-2 short natural sentences without robotic preamble."
                    )
                    threading.Thread(
                        target=self._run_chat_stream_sync,
                        args=(prompt,),
                        kwargs={"voice": self.rt.voice_engine.voice, "loop": self._loop, "enable_skydive": False},
                        daemon=True,
                    ).start()

            await asyncio.sleep(interval)

    async def serve_async(self) -> None:
        import websockets  # type: ignore

        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        if self.rt.use_real_neural:
            threading.Thread(target=self.warm_backchannel_cache, daemon=True).start()

        async with websockets.serve(
            self._handle_client,
            self.host,
            self.port,
            max_size=4 * 1024 * 1024,
        ):
            await self._presence_ticker()

    def start_background_thread(self) -> threading.Thread:
        def _runner() -> None:
            asyncio.run(self.serve_async())

        th = threading.Thread(target=_runner, daemon=True, name="viva_ws_presence")
        th.start()
        return th
