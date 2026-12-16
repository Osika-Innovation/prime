"""PROJECT VIVA — Comprehensive Unit & Integration Verification Suite (`-W error` clean)."""

from __future__ import annotations

import base64
from http.client import HTTPConnection
import json
import math
import threading

import numpy as np

from prime.viva import (
    PROVENANCE_CATALOG,
    VivaAudioDuplex,
    VivaLivingVoiceRuntime,
    apply_group_move_to_phases,
    audit_plato_12port_voice_ssm,
    benchmark_audio_duplex_vs_baselines,
    benchmark_continual_learning,
    benchmark_session_geometry,
    create_viva_server,
    encode_session_coordinate,
    restore_session_coordinate,
)


def test_continuous_runtime_turns_barge_in_and_consent() -> None:
    rt = VivaLivingVoiceRuntime()
    snap0 = rt.get_status_snapshot()
    assert snap0["ok"] is True
    assert snap0["consent"]["camera_enabled"] is False
    assert snap0["consent"]["microphone_enabled"] is False
    assert snap0["consent"]["persist_raw_media"] is False
    assert snap0["p_vs_np_claim"] == "NONE"
    assert snap0["coherence_equals_truth"] is False
    assert len(PROVENANCE_CATALOG) >= 8

    t1 = rt.process_turn(
        "workflow_voice is verify mic consent -> chiral filter -> speak",
        speak=True,
        allow_system_tts=False,
    )
    assert t1["ok"] is True
    assert t1["tts"]["ok"] is True
    assert len(t1["tts"]["wav_b64"]) > 64
    assert rt.is_speaking is True

    bi = rt.barge_in(via="pytest_barge_in")
    assert bi["ok"] is True
    assert bi["is_speaking"] is False
    assert rt.is_speaking is False


def test_session_coordinate_6layer_and_lower_bound() -> None:
    res = benchmark_session_geometry(seed=20261216)
    assert res["rubik_conjugacy_max_phase_err"] < 1e-10
    assert res["lower_bound_audit"]["respects_entropy_lower_bound"] is True
    reps = res["representations"]
    assert reps["VIVA_SESSION_COORDINATE_EXACT"]["exact_state_restored"] is True
    assert reps["VIVA_SESSION_COORDINATE_EXACT"]["compression_vs_raw"] > 1.0
    assert reps["VIVA_SESSION_COORDINATE_COMPACT"]["serialized_bytes"] < reps["VECTOR_MEMORY_STORE"]["serialized_bytes"]

    # Direct group move + inverse roundtrip
    ph0 = [0.1 * i for i in range(12)]
    ph1 = apply_group_move_to_phases(ph0, "R")
    ph2 = apply_group_move_to_phases(ph1, "R_inv")
    assert max(abs(a - b) for a, b in zip(ph0, ph2)) < 1e-10

    state = {
        "heart_phases": ph0,
        "heart_mags": [0.25] * 12,
        "seam_position": 4,
        "arousal": 0.35,
        "prediction_error": 0.02,
        "turn_count": 3,
        "move_word": ["R", "U"],
        "learned_facts": [{"key": "k1", "value": "v1", "salience": 0.9}],
        "compiled_macros": [],
        "episodic_anchors": [],
    }
    tok, ledger = encode_session_coordinate(state, mode="exact", phase_bins=1024)
    restored = restore_session_coordinate(tok)
    assert restored["learned_facts"][0]["value"] == "v1"
    assert ledger.restoration_payload_bytes == len(tok.encode("utf-8"))


def test_continual_learning_mdl_and_adversarial_rollback() -> None:
    cl = benchmark_continual_learning()
    assert cl["final_retrieval_accuracy"] == 1.0
    assert cl["cumulative_mdl_bits_saved"] > 0
    assert cl["adversarial_overcompression_control"]["accepted"] is False
    assert cl["adversarial_overcompression_control"]["rolled_back"] is True
    assert cl["rare_event_preservation_after_rollback"] is True


def test_plato_12port_and_626_chiral_duplex() -> None:
    plato = audit_plato_12port_voice_ssm()
    p12 = plato["plato_12port_projection"]
    assert p12["real_state_dim"] == 12
    assert p12["io_rel_l2_err_fp64"] < 0.05
    assert p12["io_compression_vs_dense_fp64"] > 5.0
    assert plato["base_similarity_audit_summary"]["similarity_alone_compression_ratio"] == 1.0

    duplex = benchmark_audio_duplex_vs_baselines()
    assert duplex["vacuum_energy_extraction_claimed"] is False
    assert duplex["quantum_advantage_claimed"] is False
    assert duplex["chiral_beats_energy_vad"] is True
    assert duplex["methods"]["CHIRAL_SECOND_ORDER_626"]["barge_in_auroc"] >= 0.95


def test_loopback_viva_http_server_roundtrip() -> None:
    srv, rt = create_viva_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/prime/viva/health")
        r1 = conn.getresponse()
        assert r1.status == 200
        h = json.loads(r1.read().decode("utf-8"))
        assert h["ok"] is True

        conn.request(
            "POST",
            "/prime/viva/turn",
            body=json.dumps({"text": "define orbit_rule as check phase before cut", "speak": True, "allow_system_tts": False}),
            headers={"Content-Type": "application/json"},
        )
        r2 = conn.getresponse()
        assert r2.status == 200
        out = json.loads(r2.read().decode("utf-8"))
        assert out["ok"] is True
        assert out["ingest"]["learned_key"] == "orbit_rule"

        conn.request("POST", "/prime/viva/session/save", body=json.dumps({"mode": "exact"}), headers={"Content-Type": "application/json"})
        r3 = conn.getresponse()
        saved = json.loads(r3.read().decode("utf-8"))
        assert saved["coordinate"].startswith("VIVA1:")

        conn.request("POST", "/prime/viva/session/move", body=json.dumps({"move": "R"}), headers={"Content-Type": "application/json"})
        r4 = conn.getresponse()
        mv = json.loads(r4.read().decode("utf-8"))
        assert mv["preview_move_word"] == ["R"]
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)
