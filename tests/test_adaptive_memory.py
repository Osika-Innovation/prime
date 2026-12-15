"""Tests for PRIME Cleanroom 4-Layer Adaptive Resolution Memory (`prime.theseus.adaptive_memory`)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

from prime import (
    AdaptiveMemoryConfig,
    AdaptiveResolutionMemory,
    LiveHttpFrontierProvider,
    create_prime_server,
)
from prime.theseus.bench_adaptive_memory import run_adaptive_memory_benchmark


def test_adaptive_memory_four_layers_history_and_anti_monopoly(tmp_path: Path) -> None:
    mem = AdaptiveResolutionMemory(
        tmp_path / "mem.sqlite",
        AdaptiveMemoryConfig(working_window_size=6, semantic_slots=12),
    )
    mem.remember("Anchor: never conflate coherence with truth.", entity_key="anchor:truth", pinned_anchor=True)
    mem.remember("Initial budget is 1000 EUR for prototype run.", entity_key="budget:proto")
    for k in range(40):
        mem.remember(f"Routine heartbeat service-{k % 10} nominal thermal status.")
    mem.remember("Revised budget is 1450 EUR after test stand upgrade.", entity_key="budget:proto")

    # Latest active recall returns updated value (from Layer 1 while still in window, deduplicated from Layer 3!)
    r_latest = mem.recall("What is the revised budget?", entity_hint="budget:proto", include_history=False)
    l1_texts = [h["content"] for h in r_latest["layer1_working_hits"]]
    l3_texts = [h["content"] for h in r_latest["layer3_episodic_hits"]]
    assert any("1450 EUR" in t for t in l1_texts)
    assert not any("1000 EUR" in t for t in (l1_texts + l3_texts))

    # Push 10 routine turns so 1450 EUR leaves Layer 1 -> recalled directly from Layer 3 SQLite!
    for k in range(10):
        mem.remember(f"Routine heartbeat service-{k % 10} nominal thermal status.")
    r_after_evict = mem.recall("What is the revised budget?", entity_hint="budget:proto", include_history=False)
    l3_after = [h["content"] for h in r_after_evict["layer3_episodic_hits"]]
    assert any("1450 EUR" in t for t in l3_after)

    # Historical recall recovers BOTH superseded original value AND updated value cleanly!
    r_hist = mem.recall("What was the initial budget before revision?", entity_hint="budget:proto", include_history=True)
    hist_texts = [h["content"] for h in r_hist["layer3_episodic_hits"]]
    assert any("1000 EUR" in t for t in hist_texts)
    assert any("1450 EUR" in t for t in hist_texts)

    # CURVE S^15 geometry checks (3 distinct topics -> PR ~ 2.47 near max 3.0; anti-monopoly cap holds 6/9=0.667 vs uncapped 50/53=0.943!)
    geo = mem.semantic_geometry_metrics()
    assert geo["participation_ratio"] > 2.0
    assert geo["max_weight_share"] < 0.70

    # Bounded context for small local MLX / llama.cpp models respects max_chars cap
    ctx = mem.build_bounded_llm_context(
        "budget prototype",
        max_chars=900,
        bank1_tool_names=["invoice_vat_quote"],
        entity_hint="budget:proto",
    )
    assert len(ctx) <= 900
    assert "[ANCHORS]" in ctx
    assert "invoice_vat_quote" in ctx


def test_local_llm_provider_env_detection_mlx_llama_ollama(monkeypatch) -> None:
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "PRIME_LOCAL_LLM_URL", "MLX_LM_SERVER_URL", "LLAMA_SERVER_URL", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("MLX_LM_SERVER_URL", "http://127.0.0.1:8080")
    p_mlx = LiveHttpFrontierProvider()
    assert p_mlx.configured and p_mlx.provider == "mlx_lm_local"

    monkeypatch.delenv("MLX_LM_SERVER_URL")
    monkeypatch.setenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080")
    p_llama = LiveHttpFrontierProvider()
    assert p_llama.configured and p_llama.provider == "llama_cpp_local"

    monkeypatch.delenv("LLAMA_SERVER_URL")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    p_oll = LiveHttpFrontierProvider()
    assert p_oll.configured and p_oll.provider == "ollama_local"


def test_daemon_memory_endpoints(tmp_path: Path) -> None:
    srv, ctx = create_prime_server(host="127.0.0.1", port=0, state_dir=tmp_path)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    hdrs = {"Authorization": f"Bearer {ctx.auth_token}", "Content-Type": "application/json"}
    try:
        req1 = urllib.request.Request(
            f"{base}/prime/memory/remember",
            data=json.dumps({"content": "Approval code X-992 for optical bench.", "entity_key": "bench:code"}).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=3) as r:
            o1 = json.loads(r.read().decode("utf-8"))
        assert o1["ok"] is True and o1["record"]["stored_layer3_episodic"] is True

        req2 = urllib.request.Request(
            f"{base}/prime/memory/recall",
            data=json.dumps({"query": "optical bench approval code", "entity_hint": "bench:code"}).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=3) as r:
            o2 = json.loads(r.read().decode("utf-8"))
        assert o2["ok"] is True
        assert "X-992" in o2["bounded_llm_context"]

        req3 = urllib.request.Request(f"{base}/prime/memory/status", headers=hdrs, method="GET")
        with urllib.request.urlopen(req3, timeout=3) as r:
            o3 = json.loads(r.read().decode("utf-8"))
        assert o3["ok"] is True
        assert o3["memory"]["footprint"]["turns_ingested"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


def test_adaptive_memory_five_arm_benchmark(tmp_path: Path) -> None:
    receipt_p = tmp_path / "adaptive_mem_receipt.json"
    rep = run_adaptive_memory_benchmark(receipt_path=receipt_p)
    assert receipt_p.exists()
    assert rep["ip_and_epistemic_guardrails"]["p_vs_np_claim"] == "NONE"

    arms = {a["arm"]: a for a in rep["arms"]}
    a1 = arms["arm1_streaming_sliding_kv"]
    a2 = arms["arm2_h2o_heavy_hitter_kv"]
    a3 = arms["arm3_infini_recurrent_only"]
    a4 = arms["arm4_episodic_rag_unfiltered"]
    a5 = arms["arm5_prime_4layer_adaptive"]

    assert a5["overall_recall"] == 1.0
    assert a5["recall_by_category"]["out_of_window_rare_needle"] == 1.0
    assert a5["recall_by_category"]["fact_update_history"] == 1.0
    assert a2["recall_by_category"]["out_of_window_rare_needle"] < 0.2
    assert a1["recall_by_category"]["out_of_window_rare_needle"] == 0.0
    assert a3["recall_by_category"]["out_of_window_rare_needle"] == 0.0

    # Disk reduction vs unfiltered RAG + flat RAM + zero-token unseen compositions
    assert a5["disk_bytes"] < a4["disk_bytes"] * 0.5
    assert a5["resident_ram_bytes"] < 16384
    assert a5["unseen_compositions_solved_zero_tokens"] == 6
    assert a5["workflow_llm_tokens_simulated"] < a4["workflow_llm_tokens_simulated"] * 0.6

    # CURVE spherical packing + EML selective sensory resolution
    assert a5["semantic_geometry"]["participation_ratio"] > 5.0
    assert a5["semantic_geometry"]["min_pairwise_angle_deg"] > 30.0
    assert a5["semantic_geometry"]["max_weight_share"] < 0.35
    assert rep["eml_selective_sensory_resolution"]["episodic_write_compression_ratio"] > 0.90
    assert rep["eml_selective_sensory_resolution"]["event_detection_audit"]["recall"] == 1.0
    assert rep["eml_selective_sensory_resolution"]["raw_media_saved_to_disk"] is False


def test_hardened_monopoly_calibration_and_kv_schema_sentinel(tmp_path: Path) -> None:
    cfg = AdaptiveMemoryConfig()
    assert abs(cfg.monopoly_read_fraction_limit - 0.25) < 1e-12
    assert cfg.kv_schema_sentinel is True

    mem = AdaptiveResolutionMemory(tmp_path / "hardened.sqlite", cfg=cfg)
    needles = [
        ("needle_a", "vault_code=94821 alpha_tier"),
        ("needle_b", "mirror_offset_um=17.4 interferometer"),
        ("needle_c", "chvatal_tr4=472 tr5=440 unsat"),
    ]
    for ek, txt in needles:
        mem.remember(txt, entity_key=ek)

    # Routine chatter must NOT trigger the KV schema sentinel
    for k in range(200):
        out = mem.remember(f"routine_telemetry cluster_alpha tick_{k % 5} status nominal steady")
        assert out["kv_sentinel_triggered"] is False
    assert mem.kv_sentinel_triggers == 0

    # Flood reads on routine chatter -> calibrated 0.25 cap must actively release monopoly while keeping 100% rare-needle recall
    for _ in range(35):
        mem.recall("routine telemetry cluster_alpha status", top_k=3)
    assert mem.monopoly_releases > 0
    for ek, txt in needles:
        tok = txt.split()[0]
        rec = mem.recall(txt, top_k=4, entity_hint=ek)
        joined = " ".join([h["content"] for h in rec["layer1_working_hits"] + rec["layer3_episodic_hits"]])
        assert tok in joined

    # Stealth low-surprisal key=value mutation without explicit entity_key -> automatically caught & versioned!
    w_before = mem.episodic_writes
    stealth_v1 = mem.remember("heartbeat node_7 status nominal temp 36C wire_limit_mw=42")
    assert stealth_v1["kv_sentinel_triggered"] is True
    assert stealth_v1["entity_key"] == "wire_limit_mw"
    assert stealth_v1["stored_layer3_episodic"] is True
    assert mem.episodic_writes == w_before + 1

    for _ in range(30):
        r_ch = mem.remember("heartbeat node_7 status nominal temp 36C phase_lock stable")
        assert r_ch["kv_sentinel_triggered"] is False
    assert mem.episodic_writes == w_before + 1  # zero extra chatter writes!

    r_v1 = mem.recall("what is wire_limit_mw for node_7", top_k=4, entity_hint="wire_limit_mw")
    hits_v1 = " ".join([h["content"] for h in r_v1["layer1_working_hits"] + r_v1["layer3_episodic_hits"]])
    assert "wire_limit_mw=42" in hits_v1

    # Update same stealth key -> latest recall returns 35, history recall returns both 42 and 35!
    stealth_v2 = mem.remember("heartbeat node_7 status nominal temp 36C wire_limit_mw=35")
    assert stealth_v2["kv_sentinel_triggered"] is True
    assert stealth_v2["superseded_record_id"] is not None
    r_v2 = mem.recall("wire_limit_mw", top_k=4, entity_hint="wire_limit_mw", include_history=False)
    latest_texts = [h["content"] for h in r_v2["layer1_working_hits"] + r_v2["layer3_episodic_hits"]]
    assert any("wire_limit_mw=35" in t for t in latest_texts)
    assert not any("wire_limit_mw=42" in t for t in latest_texts)

    r_hist = mem.recall("wire_limit_mw", top_k=4, entity_hint="wire_limit_mw", include_history=True)
    hist_texts = [h["content"] for h in r_hist["layer3_episodic_hits"]]
    assert any("wire_limit_mw=42" in t for t in hist_texts)
    assert any("wire_limit_mw=35" in t for t in hist_texts)
    assert mem.footprint_metrics()["kv_sentinel_triggers"] == 2
