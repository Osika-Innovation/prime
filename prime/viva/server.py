"""PROJECT VIVA — Lightweight Loopback HTTP Voice Server (`127.0.0.1:8772`).

Used both directly by Kin Vite/Web UI when Sovereign Node (`:47600`) has not been
restarted, AND as shared route dispatcher mounted into `prime.serve.daemon` (`:8770`).

Zero GPU, zero cloud upload, loopback-only (`127.0.0.1`).
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from prime.viva.runtime import VivaLivingVoiceRuntime


def dispatch_viva_get(rt: VivaLivingVoiceRuntime, path: str) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Handle GET /prime/viva/* routes; returns `(status, payload)` or `None` if unmatched."""
    if path == "/prime/viva/health":
        snap = rt.get_status_snapshot()
        return (
            HTTPStatus.OK,
            {
                "ok": True,
                "service": "prime-viva-runtime",
                "turn_count": snap["turn_count"],
                "tick_count": snap["tick_count"],
                "process_rss_mb": snap["process_rss_mb"],
                "coherence_equals_truth": False,
                "p_vs_np_claim": "NONE",
            },
        )
    if path == "/prime/viva/state":
        return HTTPStatus.OK, rt.get_status_snapshot()
    if path == "/prime/viva/skydive/tasks":
        return HTTPStatus.OK, {"ok": True, "tasks": rt.skydive.list_tasks(limit=20)}
    return None


def dispatch_viva_post(
    rt: VivaLivingVoiceRuntime,
    path: str,
    payload: Dict[str, Any],
) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Handle POST /prime/viva/* routes; returns `(status, payload)` or `None` if unmatched."""
    if path == "/prime/viva/turn":
        txt = str(payload.get("text", "")).strip()
        if not txt:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "text_required"}
        out = rt.process_turn(
            txt,
            engine=str(payload.get("engine", "text")),
            speak=bool(payload.get("speak", True)),
            allow_system_tts=bool(payload.get("allow_system_tts", True)),
        )
        return HTTPStatus.OK, out

    if path == "/prime/viva/audio-turn":
        wav_b64 = str(payload.get("wav_b64", "")).strip()
        if not wav_b64:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "wav_b64_required"}
        spk_b64 = payload.get("speaker_ref_b64")
        out = rt.process_audio_turn(
            wav_b64,
            speaker_ref_b64=None if not spk_b64 else str(spk_b64),
            speak=bool(payload.get("speak", True)),
            allow_system_tts=bool(payload.get("allow_system_tts", True)),
        )
        return HTTPStatus.OK, out

    if path == "/prime/viva/heartbeat":
        out = rt.step_heartbeat(
            audio_rms=float(payload.get("audio_rms", 0.0)),
            speaker_rms=float(payload.get("speaker_rms", 0.0)),
        )
        return HTTPStatus.OK, out

    if path == "/prime/viva/barge-in":
        out = rt.barge_in(via=str(payload.get("via", "api")))
        return HTTPStatus.OK, out

    if path == "/prime/viva/consent":
        if bool(payload.get("revoke_all", False)):
            rt.consent.revoke_all()
        else:
            if "microphone_enabled" in payload:
                rt.consent.microphone_enabled = bool(payload["microphone_enabled"])
            if "camera_enabled" in payload:
                rt.consent.camera_enabled = bool(payload["camera_enabled"])
            if "voice_output_enabled" in payload:
                rt.consent.voice_output_enabled = bool(payload["voice_output_enabled"])
        return HTTPStatus.OK, {"ok": True, "consent": rt.consent.to_dict()}

    if path == "/prime/viva/session/save":
        mode = str(payload.get("mode", "compact"))
        tok, ledger = rt.export_session_coordinate(mode=mode if mode in ("exact", "compact") else "compact")
        return HTTPStatus.OK, {"ok": True, "mode": mode, "coordinate": tok, "six_layer_ledger": ledger}

    if path == "/prime/viva/session/restore":
        tok = str(payload.get("coordinate", "")).strip()
        if not tok:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "coordinate_required"}
        try:
            out = rt.restore_from_coordinate(tok)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)}
        return HTTPStatus.OK, out

    if path == "/prime/viva/session/move":
        move = str(payload.get("move", "R")).strip()
        try:
            out = rt.apply_sandboxed_rubik_move(move)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)}
        return HTTPStatus.OK, out

    if path == "/prime/viva/consolidate":
        out = rt.consolidate(test_adversarial_overcompression=bool(payload.get("test_adversarial_overcompression", True)))
        return HTTPStatus.OK, {"ok": True, "consolidation": out, "state": rt.get_status_snapshot()}

    if path == "/prime/viva/rollback":
        return HTTPStatus.OK, rt.rollback_last_update()

    if path == "/prime/viva/causal/evolve":
        return HTTPStatus.OK, rt.evolve_causal_states()

    if path == "/prime/viva/skydive/run":
        tool = str(payload.get("tool", "search_workspace")).strip()
        arg = str(payload.get("arg", "")).strip()
        rec = rt.skydive.submit(tool, arg)
        return HTTPStatus.OK, {"ok": True, "task": rec.to_dict()}

    if path == "/prime/viva/model":
        model_id = str(payload.get("model_id", "")).strip()
        if not model_id:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "model_id_required"}
        return HTTPStatus.OK, rt.switch_neural_model(model_id)

    return None


def create_viva_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8772,
    state_dir: Optional[Path] = None,
    use_real_neural: bool = False,
) -> Tuple[ThreadingHTTPServer, VivaLivingVoiceRuntime]:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"PRIME VIVA server is loopback-only; refusing non-loopback host {host!r}")
    rt = VivaLivingVoiceRuntime(state_dir=state_dir, use_real_neural=use_real_neural)

    class VivaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_cors(self) -> None:
            origin = self.headers.get("Origin", "")
            if origin.startswith("http://127.0.0.1:") or origin.startswith("http://localhost:"):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, status: int, data: Dict[str, Any]) -> None:
            raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-store")
            self._send_cors()
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, events_iter: Any) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self._send_cors()
            self.end_headers()
            try:
                for ev_name, payload in events_iter:
                    frame = f"event: {ev_name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                rt.barge_in(via="sse_client_disconnect")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            res = dispatch_viva_get(rt, path)
            if res is not None:
                self._send_json(res[0], res[1])
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found", "path": path})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "bad_content_length"})
                return
            if n < 0 or n > 8 * 1024 * 1024:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "body_too_large"})
                return
            body = self.rfile.read(n) if n > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
                return
            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "json_object_required"})
                return
            if path == "/prime/viva/chat-stream":
                self._send_sse(
                    rt.stream_chat_turn(
                        str(payload.get("text", "")),
                        voice=payload.get("voice"),
                        speak=bool(payload.get("speak", True)),
                        enable_skydive=bool(payload.get("enable_skydive", True)),
                        engine=str(payload.get("engine", "chat_stream")),
                        allow_system_tts=bool(payload.get("allow_system_tts", False)),
                    )
                )
                return
            if path == "/prime/viva/audio-stream":
                self._send_sse(
                    rt.stream_audio_turn(
                        str(payload.get("wav_b64", "")),
                        speaker_ref_b64=payload.get("speaker_ref_b64"),
                        voice=payload.get("voice"),
                        speak=bool(payload.get("speak", True)),
                        enable_skydive=bool(payload.get("enable_skydive", True)),
                        allow_system_tts=bool(payload.get("allow_system_tts", False)),
                    )
                )
                return
            res = dispatch_viva_post(rt, path, payload)
            if res is not None:
                self._send_json(res[0], res[1])
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found", "path": path})

    srv = ThreadingHTTPServer((host, int(port)), VivaHandler)
    return srv, rt


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--state-dir", type=Path, default=Path.home() / ".prime-serve" / "viva_state")
    ap.add_argument("--ws-port", type=int, default=8773)
    ap.add_argument("--headless-mock", action="store_true", help="Disable real Kokoro/MLX neural weights")
    args = ap.parse_args(argv)
    srv, rt = create_viva_server(
        host=args.host,
        port=args.port,
        state_dir=args.state_dir,
        use_real_neural=not args.headless_mock,
    )
    if rt.use_real_neural:
        # Warm Kokoro-82M immediately in background so first spoken reply & backchannels have near-zero stall
        import threading as _th
        _th.Thread(target=rt.voice_engine.ensure_loaded, daemon=True).start()
    try:
        from prime.viva.full_duplex_ws import LivePresenceHub

        ws_hub = LivePresenceHub(rt, host=args.host, port=args.ws_port)
        ws_hub.start_background_thread()
        print(f"PRIME VIVA Full-Duplex WebSocket listening on ws://{args.host}:{args.ws_port}")
    except Exception:
        pass
    print(f"PRIME VIVA Voice Server listening on http://{args.host}:{args.port} (real_neural={rt.use_real_neural})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
