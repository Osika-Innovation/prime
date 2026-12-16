"""PROJECT VIVA 2.0 — Tests for Neural Plato Core, Kokoro Fallback, Async Skydive & SSE Streaming."""

from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import threading

import numpy as np

from prime.viva import (
    KokoroVoiceEngine,
    PlatoNeuralCore,
    PlatoSpectralFastWeightMemory,
    SkydiveAsyncExecutor,
    create_viva_server,
)
from prime.viva.neural_plato_core import extract_skydive_calls, sanitize_for_speech


def test_plato_spectral_fast_weight_growth_and_rollback() -> None:
    mem = PlatoSpectralFastWeightMemory(hidden_dim=32, max_rank=8, novelty_split_threshold=0.3)
    rng = np.random.default_rng(77)
    h1 = rng.normal(0.0, 1.0, size=32)
    h1 = h1 / np.linalg.norm(h1)
    h2 = rng.normal(0.0, 1.0, size=32)
    h2 = h2 / np.linalg.norm(h2)

    s1 = mem.observe_and_adapt(h1, h2, turn_id=1, user_text="alpha topic", assistant_text="alpha reply")
    assert s1["active_rank"] == 1
    assert s1["subspace_expanded"] is True
    mem.save_checkpoint()

    # Mutate with orthogonal direction and then roll back cleanly
    h3 = rng.normal(0.0, 1.0, size=32)
    h3 = h3 / np.linalg.norm(h3)
    s2 = mem.observe_and_adapt(h3, h3, turn_id=2, user_text="beta topic", assistant_text="beta reply")
    assert s2["active_rank"] >= 2
    assert mem.rollback_last() is True
    assert len(mem.basis) == 1
    assert len(mem.episodes) == 1

    hits = mem.retrieve_resonant_context(h1, top_k=2)
    assert len(hits) == 1
    assert hits[0].user_text == "alpha topic"


def test_speech_sanitization_and_skydive_tag_parsing() -> None:
    raw = (
        "<think>internal reasoning</think>\n"
        "Sure thing **friend**! 😊 I am reading `PROJECT_VIVA_SPEC.md` right now.\n"
        "[SKYDIVE:{\"tool\":\"read_file\",\"arg\":\"PROJECT_VIVA_SPEC.md\"}]"
    )
    calls = extract_skydive_calls(raw)
    assert len(calls) == 1
    assert calls[0]["tool"] == "read_file"
    assert calls[0]["arg"] == "PROJECT_VIVA_SPEC.md"
    spoken = sanitize_for_speech(raw)
    assert "internal reasoning" not in spoken
    assert "SKYDIVE" not in spoken
    assert "😊" not in spoken
    assert "**" not in spoken
    assert "Sure thing friend!" in spoken


def test_skydive_sandboxed_async_workspace_ops(tmp_path: Path) -> None:
    sample_doc = tmp_path / "docs_sample.md"
    sample_doc.write_text("# Plato Notes\nSpectral subspace chart works cleanly.\n", encoding="utf-8")

    sky = SkydiveAsyncExecutor(workspace_roots=[tmp_path], notes_dir=tmp_path / "viva_notes")
    try:
        r_search = sky.submit("search_workspace", "Spectral subspace")
        out_s = sky.wait_task(r_search.task_id, timeout=5.0)
        assert out_s is not None and out_s["status"] == "DONE"
        assert "docs_sample.md" in out_s["detail"]

        r_read = sky.submit("read_file", "docs_sample.md")
        out_r = sky.wait_task(r_read.task_id, timeout=5.0)
        assert out_r is not None and out_r["status"] == "DONE"
        assert "Spectral subspace" in out_r["detail"]

        r_write = sky.submit("write_note", "summary.md::Verified async note creation.")
        out_w = sky.wait_task(r_write.task_id, timeout=5.0)
        assert out_w is not None and out_w["status"] == "DONE"
        assert (tmp_path / "viva_notes" / "summary.md").exists()

        # Verify path traversal outside allowed roots is rejected/not read
        r_esc = sky.submit("read_file", "/etc/passwd")
        out_e = sky.wait_task(r_esc.task_id, timeout=5.0)
        assert out_e is not None and "Could not find readable file" in out_e["summary"]
    finally:
        sky.shutdown()


def test_sse_chat_stream_sentence_audio_and_skydive_events() -> None:
    srv, rt = create_viva_server(host="127.0.0.1", port=0, use_real_neural=False)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=8)
        conn.request(
            "POST",
            "/prime/viva/chat-stream",
            body=json.dumps({
                "text": "Can you read our PROJECT_VIVA_SPEC doc right now?",
                "speak": True,
                "enable_skydive": True,
                "allow_system_tts": False,
            }),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in resp.getheader("Content-Type", "")
        raw_sse = resp.read().decode("utf-8")

        events = []
        for block in raw_sse.strip().split("\n\n"):
            ev_name = ""
            data_line = ""
            for ln in block.splitlines():
                if ln.startswith("event:"):
                    ev_name = ln[6:].strip()
                elif ln.startswith("data:"):
                    data_line = ln[5:].strip()
            if ev_name and data_line:
                events.append((ev_name, json.loads(data_line)))

        names = [e[0] for e in events]
        assert "text_delta" in names
        assert "audio_chunk" in names
        assert "skydive_task" in names
        assert "plato_update" in names
        assert names[-1] == "done"
        done_payload = events[-1][1]
        assert done_payload["ok"] is True
        assert done_payload["chunks_emitted"] >= 1
        assert len(done_payload["skydive_spawned"]) >= 1
    finally:
        rt.skydive.shutdown()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_cancel_event_stops_streaming_immediately() -> None:
    core = PlatoNeuralCore(use_headless_mock=True)
    cancel = threading.Event()
    ev_iter = core.stream_turn_sentences("Tell me a calm story", cancel_event=cancel)
    first = next(ev_iter)
    assert first["event"] == "text_delta"
    cancel.set()
    tail = list(ev_iter)
    assert tail[-1]["event"] == "turn_complete"
    assert tail[-1]["metrics"]["cancelled"] is True
