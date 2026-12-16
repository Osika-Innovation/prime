"""Standalone PRIME HTTP Daemon (`127.0.0.1:8770`) with Mode-0600 Bearer Auth.

Implements the canonical PRIME <-> KIN runtime boundary documented in
`docs/ECOSYSTEM_AND_INTERFACES.md`:
  - `GET  /prime/health`              — Unauthenticated liveness + version + gene count
  - `POST /prime/kernel/step`         — Authenticated multimodal / SSM / MovingObserver step
  - `POST /prime/live-eye/consent`    — Explicit opt-in / revoke-all webcam, mic, voice & sensory audio controls
  - `POST /prime/sensory/ingest`      — Low-power QUIET PersistentSensoryCortex + MovingObserver telemetry step
  - `POST /prime/theseus/run`         — Execute everyday Kin task through self-compiling Ship of Theseus loop
  - `POST /prime/theseus/compose`     — Execute CURVE CompositionContract-verified Bank-1 pipeline (`0` tokens)
  - `POST /prime/theseus/rollback`    — Roll back an active Bank-1 capability to previous verified version
  - `GET  /prime/theseus/crystallize` — Export verified Bank-1 tools as `kin.crystallized_bundle/v1`
  - `POST /prime/memory/remember`     — Ingest observation/fact into PRIME 4-layer adaptive memory
  - `POST /prime/memory/recall`       — Recall across Working (L1), Semantic (L2), Episodic (L3) & Bank-1 tools (L4)
  - `GET  /prime/memory/status`       — Inspect RAM, SQLite disk growth, S^15 geometry (PR/angle) & QUIET energy
  - `POST /prime/theseus/save-state`  — Persist lightweight organism + Live Eye state (< 32 KB, zero raw media)
  - `GET  /prime/foundry/siblings`    — Authenticated Zone A SiblingFoundry roster
  - `POST /prime/foundry/spawn`       — Authenticated Zone A child spawn with Bank-1 genes mounted
  - `GET  /prime/observatory/feed`    — Authenticated telemetry, Bank-1 genes, Live Eye, Sensory Cortex & Theseus feed

Zero third-party web frameworks (`http.server.ThreadingHTTPServer` stdlib only),
strictly bound to `127.0.0.1`, constant-time Bearer token verification (`hmac.compare_digest`),
and zero cross-repo imports.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import threading
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

from prime.embodiment.live_eye import LiveEyeEngine
from prime.genes.executable_gene_kernel import (
    ExecutableGeneStore,
    mount_inherited_genes_for_sibling,
)
from prime.genes.genesis_dna_runtime import SharedFernLogosRegistry
from prime.observer.moving_observer import MovingObserverConfig, MovingObserverOrganism
from prime.sandbox.sibling_foundry import SiblingFoundry
from prime.ssm.cracked_seam_ssm import DualTorusCrackedSeamSSM, PRESET_VARIANTS
from prime.theseus.free_will_discovery import get_prime_runtime_identity
from prime.theseus.runtime import ShipOfTheseusRuntime, WorkflowKind
from prime.viva.runtime import VivaLivingVoiceRuntime
from prime.viva.server import dispatch_viva_get, dispatch_viva_post

MAX_REQUEST_BYTES = 1_048_576  # 1 MiB safety cap


def _ensure_auth_token(
    state_dir: Path,
    explicit_token: Optional[str] = None,
    *,
    sync_kin_token: bool = False,
) -> str:
    tok: str = ""
    if explicit_token:
        tok = explicit_token.strip()
    elif os.environ.get("PRIME_AUTH_TOKEN", "").strip():
        tok = os.environ["PRIME_AUTH_TOKEN"].strip()
    else:
        state_dir.mkdir(parents=True, exist_ok=True)
        tok_path = state_dir / ".prime_daemon.token"
        kin_tok_path = Path.home() / ".prime-serve" / "token"
        if tok_path.exists():
            tok = tok_path.read_text(encoding="utf-8").strip()
        elif sync_kin_token and kin_tok_path.exists():
            tok = kin_tok_path.read_text(encoding="utf-8").strip()
        else:
            tok = secrets.token_urlsafe(32)
        fd = os.open(str(tok_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (tok + "\n").encode("utf-8"))
        finally:
            os.close(fd)
    if sync_kin_token and tok:
        kin_dir = Path.home() / ".prime-serve"
        kin_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        kin_tok = kin_dir / "token"
        fd_k = os.open(str(kin_tok), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd_k, (tok + "\n").encode("utf-8"))
        finally:
            os.close(fd_k)
    return tok


class PrimeRuntimeContext:
    """Thread-safe state container shared across PRIME daemon endpoints."""

    def __init__(
        self,
        state_dir: Path,
        auth_token: Optional[str] = None,
        *,
        strict_free_will_mode: bool = True,
        sync_kin_token: bool = False,
    ) -> None:
        self.state_dir = state_dir.resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "fern_dna.sqlite"
        self.foundry_dir = self.state_dir / "foundry"
        self.auth_token = _ensure_auth_token(self.state_dir, auth_token, sync_kin_token=sync_kin_token)
        self.lock = threading.Lock()
        self.live_eye = LiveEyeEngine()
        self.live_eye_state_path = self.state_dir / "live_eye_persistent_state.json"
        self.live_eye.load_lightweight_state(self.live_eye_state_path)
        self.theseus = ShipOfTheseusRuntime(
            self.state_dir / "theseus",
            strict_free_will_mode=strict_free_will_mode,
        )
        self.theseus.load_lightweight_state()
        self.observer = MovingObserverOrganism(
            MovingObserverConfig(name="prime_daemon_moving_observer")
        )
        self.ssm = DualTorusCrackedSeamSSM(
            PRESET_VARIANTS["prime_dual_torus_cracked_seam"], input_dim=4
        )
        self.viva = VivaLivingVoiceRuntime(state_dir=self.state_dir / "viva")
        # Seed canonical Bank-1 Moving Observer gene if empty so spawned siblings immediately inherit executable DNA
        with self.open_gene_store() as store:
            if len(store.load_bank1_genes()) == 0:
                store.publish_bank1_gene(self.observer.export_bank1_gene())

    @contextmanager
    def open_gene_store(self) -> Iterator[ExecutableGeneStore]:
        reg = SharedFernLogosRegistry(self.db_path)
        try:
            yield ExecutableGeneStore(reg)
        finally:
            reg.close()

    @contextmanager
    def open_foundry(self) -> Iterator[SiblingFoundry]:
        foundry = SiblingFoundry(self.foundry_dir)
        try:
            yield foundry
        finally:
            foundry.close()

    def check_bearer(self, header_value: Optional[str]) -> bool:
        if not header_value or not header_value.startswith("Bearer "):
            return False
        provided = header_value[7:].strip()
        return hmac.compare_digest(provided, self.auth_token)


def create_prime_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8770,
    state_dir: Optional[Path] = None,
    auth_token: Optional[str] = None,
    strict_free_will_mode: bool = False,
    sync_kin_token: bool = False,
) -> Tuple[ThreadingHTTPServer, PrimeRuntimeContext]:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"PRIME daemon is loopback-only; refusing non-loopback host {host!r}")
    sdir = state_dir or (Path.cwd() / ".prime_state")
    ctx = PrimeRuntimeContext(
        sdir,
        auth_token=auth_token,
        strict_free_will_mode=strict_free_will_mode,
        sync_kin_token=sync_kin_token,
    )

    class PrimeRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Quiet structured logs (zero stdout spam under tests)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
                return None
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body_too_large"})
                return None
            if length == 0:
                return {}
            body = self.rfile.read(length)
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "json_object_required"})
                return None
            return parsed

        def _require_auth(self) -> bool:
            if not ctx.check_bearer(self.headers.get("Authorization")):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized_bearer_required"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/prime/health":
                with ctx.lock, ctx.open_gene_store() as store, ctx.open_foundry() as foundry:
                    n_genes = len(store.load_bank1_genes())
                    lineage = foundry.list_lineage()
                    n_sibs = len(lineage.get("siblings", []))
                    prov_sum = ctx.theseus.provenance_summary()
                    n_caps = len([c for c in ctx.theseus.capabilities.values() if c.active])
                rt_id = get_prime_runtime_identity()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "prime-daemon",
                        "version": "0.2.0-free-will",
                        "runtime_identity": rt_id,
                        "git_commit": rt_id["git_commit"],
                        "git_dirty": rt_id["git_dirty"],
                        "pid": rt_id["pid"],
                        "strict_free_will_mode": ctx.theseus.strict_free_will_mode,
                        "gene_provenance_summary": prov_sum,
                        "theseus_capability_count": n_caps,
                        "p_vs_np_claim": "NONE",
                        "coherence_equals_truth": False,
                        "paper_only": True,
                        "bank1_gene_count": n_genes,
                        "sibling_count": n_sibs,
                    },
                )
                return

            if not self._require_auth():
                return

            if path == "/prime/foundry/siblings":
                with ctx.lock, ctx.open_foundry() as foundry:
                    lineage = foundry.list_lineage()
                self._send_json(HTTPStatus.OK, {"ok": True, "lineage": lineage})
                return

            if path == "/prime/theseus/crystallize":
                with ctx.lock:
                    bundle = ctx.theseus.export_kin_crystallized_bundle()
                self._send_json(HTTPStatus.OK, {"ok": True, "bundle": bundle})
                return

            if path == "/prime/memory/status":
                with ctx.lock:
                    mem_summary = ctx.theseus.memory.export_lightweight_summary()
                    mem_summary["layer4_bank1_capabilities"] = sorted(ctx.theseus.capabilities.keys())
                self._send_json(HTTPStatus.OK, {"ok": True, "memory": mem_summary})
                return

            if path == "/prime/pincer/status":
                with ctx.lock:
                    pincer_snap = ctx.theseus.pincer.operator.status_snapshot()
                    sadl_jepa = ctx.theseus.jepa.sadl_demand_supply_report()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "temporal_pincer": pincer_snap,
                        "sadl_jepa": sadl_jepa,
                    },
                )
                return

            if path == "/prime/telos/status":
                with ctx.lock:
                    theseus_snap = ctx.theseus.status_snapshot()
                    pincer_snap = ctx.theseus.pincer.operator.status_snapshot()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "schema": "prime.telos_status/1.0",
                        "capabilities_count": len(theseus_snap.get("bank1_capabilities", [])),
                        "quarantined_count": len(theseus_snap.get("bank2_quarantined", [])),
                        "temporal_pincer": pincer_snap,
                    },
                )
                return

            if path == "/prime/observatory/feed":
                with ctx.lock, ctx.open_gene_store() as store, ctx.open_foundry() as foundry:
                    genes = [
                        {
                            "gene_id": g.gene_id,
                            "family": g.family,
                            "reduced_rank": int(g.reduced_rank),
                            "rho_Q": round(float(g.rho_Q), 6),
                            "lean_anchor": g.lean_anchor,
                            "provenance_class": g.provenance_class,
                            "runtime_commit": g.runtime_commit,
                        }
                        for g in store.load_bank1_genes().values()
                    ]
                    eye = ctx.live_eye.status_snapshot()
                    theseus_snap = ctx.theseus.status_snapshot()
                    lineage = foundry.list_lineage()
                    n_sibs = len(lineage.get("siblings", []))
                rt_id = get_prime_runtime_identity()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "runtime_identity": rt_id,
                        "bank1_genes": genes,
                        "live_eye": eye,
                        "theseus": theseus_snap,
                        "moving_observer": {
                            "tick": ctx.observer.tick,
                            "state_memory_bytes": ctx.observer.state_memory_bytes,
                            "fast_seams_writes": ctx.observer.fast_seams.writes,
                            "topology_nodes": ctx.observer.topology.n_nodes,
                            "recommended_substrate": ctx.observer.recommend_substrate(population_k=1, can_fast_forward=True),
                        },
                        "sibling_count": n_sibs,
                    },
                )
                return

            if path.startswith("/prime/viva/"):
                with ctx.lock:
                    v_res = dispatch_viva_get(ctx.viva, path)
                if v_res is not None:
                    self._send_json(v_res[0], v_res[1])
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._require_auth():
                return
            payload = self._read_json_body()
            if payload is None:
                return

            if path == "/prime/kernel/step":
                with ctx.lock:
                    if "frame" in payload:
                        frame = np.asarray(payload["frame"], dtype=np.float64)
                        mic = None if "mic_pcm" not in payload else np.asarray(payload["mic_pcm"], dtype=np.float64)
                        ref = (
                            None
                            if "speaker_ref_pcm" not in payload
                            else np.asarray(payload["speaker_ref_pcm"], dtype=np.float64)
                        )
                        res = ctx.live_eye.observe(
                            frame,
                            mic_pcm=mic,
                            speaker_ref_pcm=ref,
                            is_speaking=bool(payload.get("is_speaking", False)),
                        )
                        ctx.live_eye.purge_ephemeral_buffers()
                        self._send_json(HTTPStatus.OK, {"ok": True, "mode": "live_eye", "result": res.to_dict()})
                        return
                    u = np.asarray(payload.get("u", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
                    if u.shape == (6,) or payload.get("mode") == "moving_observer":
                        kv_w = None
                        if "kv_write" in payload and isinstance(payload["kv_write"], list) and len(payload["kv_write"]) == 2:
                            kv_w = (np.asarray(payload["kv_write"][0], dtype=np.float64), np.asarray(payload["kv_write"][1], dtype=np.float64))
                        kv_q = None if "kv_query" not in payload else np.asarray(payload["kv_query"], dtype=np.float64)
                        feat, rep, kv_out = ctx.observer.step(u, kv_write=kv_w, kv_query=kv_q)
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "mode": "moving_observer",
                                "report": rep.to_dict(),
                                "kv_recalled": None if kv_out is None else [round(float(v), 6) for v in kv_out],
                                "feature_norm": round(float(np.linalg.norm(feat)), 6),
                            },
                        )
                        return
                    if u.shape != (4,):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "u_must_be_4d_or_6d_vector"})
                        return
                    feat, tel = ctx.ssm.step(u)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "mode": "dual_torus_ssm",
                            "telemetry": tel,
                            "feature_norm": round(float(np.linalg.norm(feat)), 6),
                        },
                    )
                    return

            if path == "/prime/live-eye/consent":
                with ctx.lock:
                    if bool(payload.get("revoke_all", False)):
                        pol = ctx.live_eye.revoke_all_consent()
                    else:
                        pol = ctx.live_eye.set_consent(
                            camera=payload.get("camera_enabled") if "camera_enabled" in payload else payload.get("camera"),
                            microphone=payload.get("microphone_enabled") if "microphone_enabled" in payload else payload.get("microphone"),
                            voice_output=payload.get("voice_output_enabled") if "voice_output_enabled" in payload else payload.get("voice_output"),
                        )
                    ctx.theseus.set_audio_consent(
                        bool(pol.get("microphone_enabled", False)),
                        camera_enabled=bool(pol.get("camera_enabled", False)),
                    )
                self._send_json(HTTPStatus.OK, {"ok": True, "consent": pol})
                return

            if path == "/prime/sensory/ingest":
                if "value" not in payload:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "value_required"})
                    return
                val = float(payload["value"])
                modality = str(payload.get("modality", "os_telemetry"))
                gt_ev = payload.get("ground_truth_event")
                with ctx.lock:
                    res_s = ctx.theseus.ingest_sensory_tick(
                        val,
                        modality=modality,
                        ground_truth_event=None if gt_ev is None else bool(gt_ev),
                    )
                self._send_json(HTTPStatus.OK, res_s)
                return

            if path == "/prime/theseus/run":
                fam = str(payload.get("family", "")).strip()
                if not fam or not isinstance(payload.get("payload"), dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "family_and_payload_dict_required"})
                    return
                try:
                    kind = WorkflowKind(str(payload.get("kind", WorkflowKind.DATA_TRANSFORM.value)))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_workflow_kind"})
                    return
                raw_probes = payload.get("verification_probes", [])
                probes = []
                if isinstance(raw_probes, list):
                    for pr in raw_probes:
                        if isinstance(pr, dict) and isinstance(pr.get("input"), dict) and "expected" in pr:
                            probes.append((pr["input"], pr["expected"]))
                with ctx.lock:
                    outcome = ctx.theseus.run_everyday_task(
                        family=fam,
                        kind=kind,
                        payload=payload["payload"],
                        task_description=str(payload.get("task_description", "")),
                        frontier_output=payload.get("frontier_output"),
                        verification_probes=probes,
                        simulated_frontier_cost=int(payload.get("simulated_frontier_cost", 750)),
                    )
                    costs = ctx.theseus.costs.to_dict()
                self._send_json(HTTPStatus.OK, {"ok": True, "outcome": outcome.to_dict(), "costs": costs})
                return

            if path == "/prime/theseus/compose":
                fams = payload.get("families", [])
                wire = payload.get("wire", [])
                task_payload = payload.get("payload", {})
                if not isinstance(fams, list) or not isinstance(task_payload, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "families_list_and_payload_dict_required"})
                    return
                with ctx.lock:
                    comp_res = ctx.theseus.compose_capabilities(
                        [str(f) for f in fams],
                        task_payload,
                        wire=[w for w in wire if isinstance(w, dict)] if isinstance(wire, list) else (),
                    )
                self._send_json(HTTPStatus.OK, comp_res)
                return

            if path == "/prime/theseus/rollback":
                fam = str(payload.get("family", "")).strip()
                reason = str(payload.get("reason", "operator_requested_rollback"))
                if not fam:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "family_required"})
                    return
                with ctx.lock:
                    ok_rb = ctx.theseus.rollback_capability(fam, reason=reason)
                    if ok_rb:
                        ctx.theseus.save_lightweight_state()
                    snap = ctx.theseus.status_snapshot()
                self._send_json(HTTPStatus.OK, {"ok": ok_rb, "family": fam, "status": snap})
                return

            if path == "/prime/memory/remember":
                content = str(payload.get("content", "")).strip()
                if not content:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "content_required"})
                    return
                with ctx.lock:
                    rec_out = ctx.theseus.memory.remember(
                        content,
                        entity_key=str(payload.get("entity_key", "")),
                        pinned_anchor=bool(payload.get("pinned_anchor", False)),
                        external_surprisal=None if "surprisal" not in payload else float(payload["surprisal"]),
                        metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
                        force_episodic=bool(payload.get("force_episodic", False)),
                    )
                self._send_json(HTTPStatus.OK, {"ok": True, "record": rec_out})
                return

            if path == "/prime/memory/recall":
                q = str(payload.get("query", "")).strip()
                if not q:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "query_required"})
                    return
                with ctx.lock:
                    rec_res = ctx.theseus.memory.recall(
                        q,
                        top_k=int(payload.get("top_k", 4)),
                        include_history=bool(payload.get("include_history", False)),
                        entity_hint=str(payload.get("entity_hint", "")),
                    )
                    ctx_str = ctx.theseus.memory.build_bounded_llm_context(
                        q,
                        max_chars=int(payload.get("max_chars", 2400)),
                        bank1_tool_names=list(ctx.theseus.capabilities.keys()),
                        entity_hint=str(payload.get("entity_hint", "")),
                    )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "recall": rec_res,
                        "bounded_llm_context": ctx_str,
                        "layer4_bank1_capabilities": sorted(ctx.theseus.capabilities.keys()),
                    },
                )
                return

            if path == "/prime/pincer/diagnose":
                raw_h = payload.get("H")
                raw_z = payload.get("Z")
                if not isinstance(raw_h, list) or not isinstance(raw_z, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "H_and_Z_2d_lists_required"})
                    return
                try:
                    H_arr = np.asarray(raw_h, dtype=np.float64)
                    Z_arr = np.asarray(raw_z, dtype=np.float64)
                    amb = float(payload.get("non_invertible_ambiguity", 0.0))
                    with ctx.lock:
                        rep = ctx.theseus.sadl_monitor.evaluate(
                            H_arr,
                            Z_arr,
                            non_invertible_ambiguity=amb,
                            forward_verify_failed=bool(payload.get("forward_verify_failed", False)),
                        )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "sadl": rep.to_dict()})
                return

            if path == "/prime/theseus/save-state":
                with ctx.lock:
                    t_path = ctx.theseus.save_lightweight_state()
                    e_path = ctx.live_eye.save_lightweight_state(ctx.live_eye_state_path)
                    t_bytes = t_path.stat().st_size
                    e_bytes = e_path.stat().st_size
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "theseus_state_bytes": t_bytes,
                        "live_eye_state_bytes": e_bytes,
                        "raw_media_persisted": False,
                    },
                )
                return

            if path == "/prime/foundry/spawn":
                name = str(payload.get("name", "prime-worker"))[:48]
                budget = float(payload.get("kondo_budget", 20.0))
                with ctx.lock, ctx.open_gene_store() as store, ctx.open_foundry() as foundry:
                    sib = foundry.spawn_sibling(name, kondo_budget=budget)
                    mount = mount_inherited_genes_for_sibling(store, foundry, sib["sibling_id"])
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "sibling_id": sib["sibling_id"],
                        "mounted_gene_count": mount["mounted_gene_count"],
                    },
                )
                return

            if path.startswith("/prime/viva/"):
                with ctx.lock:
                    v_res = dispatch_viva_post(ctx.viva, path, payload)
                if v_res is not None:
                    self._send_json(v_res[0], v_res[1])
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path})

    server = ThreadingHTTPServer((host, port), PrimeRequestHandler)
    return server, ctx


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--state-dir", type=Path, default=Path.home() / ".prime-serve" / "state")
    ap.add_argument("--allow-legacy-templates", action="store_true", help="Disable strict Free Will mode (for legacy mock tests only).")
    ap.add_argument("--no-sync-kin-token", action="store_true", help="Do not sync Bearer token to ~/.prime-serve/token.")
    ap.add_argument("--check-only", action="store_true", help="Bind ephemeral port, run self-check, exit.")
    args = ap.parse_args(argv)

    if args.check_only:
        srv, ctx = create_prime_server(
            host="127.0.0.1",
            port=0,
            state_dir=args.state_dir,
            strict_free_will_mode=not args.allow_legacy_templates,
            sync_kin_token=False,
        )
        actual_port = srv.server_address[1]
        with ctx.open_gene_store() as store:
            n_genes = len(store.load_bank1_genes())
        srv.server_close()
        print(
            json.dumps(
                {
                    "ok": True,
                    "check_only": True,
                    "bound_port": actual_port,
                    "bank1_genes": n_genes,
                    "runtime_identity": get_prime_runtime_identity(),
                }
            )
        )
        return 0

    srv, _ctx = create_prime_server(
        host=args.host,
        port=args.port,
        state_dir=args.state_dir,
        strict_free_will_mode=not args.allow_legacy_templates,
        sync_kin_token=not args.no_sync_kin_token,
    )
    print(f"PRIME daemon listening on http://{args.host}:{args.port} (Bearer auth active)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
