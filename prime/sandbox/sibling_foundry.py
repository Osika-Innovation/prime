#!/usr/bin/env python3
"""Zone A Creative Sandbox & 'PRIMEs Building PRIMEs' Sibling Foundry Kernel (Hub #551).

Allows PRIME to create, modify, execute, and grade specialized sibling agents
inside strictly jailed directories while guaranteeing:
  - Immutable Bank-1 LOGOS DNA (`paper_only=True`, zero live keys, zero host escapes)
  - Strict symlink-safe path jailing (`..` & absolute paths & symlink escapes blocked)
  - Sanitized subprocess environment (strips KEY/TOKEN/SECRET/PASS/CRED/AUTH/WALLET/PRIVATE)
  - Hard anti-fork-bomb caps (`MAX_GENERATION_DEPTH=3`, `MAX_ACTIVE_SIBLINGS=12`)
  - Kondo compute budgets + Kirchhoff `K_eff=0.0` instant dead-core quarantine on failure
  - Signed `PROMOTION_PROPOSAL` receipts (NEVER auto-deploys to Zone B!)
  - Typed contracts for M2 Multimodal PRIME-JEPA and M3 3-State Voice/Ambient Modality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_GENERATION_DEPTH = 3
MAX_ACTIVE_SIBLINGS = 12
MAX_FILE_BYTES = 131_072
MAX_EXEC_TIMEOUT_S = 10.0

BANK1_IMMUTABLE_DNA: Dict[str, Any] = {
    "zone": "ZONE_A_SANDBOX",
    "paper_only": True,
    "live_keys_attached": False,
    "order_submission_enabled": False,
    "can_touch_host_outside_jail": False,
    "coherence_equals_truth": False,
    "p_vs_np_claim": "NONE",
}

_SENSITIVE_ENV_TOKENS = ("KEY", "TOKEN", "SECRET", "PASS", "CRED", "AUTH", "WALLET", "PRIVATE")
_SENSITIVE_ENV_PREFIXES = (
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "DYLD_",
    "LD_",
    "PRIME_SERVE_HOME",
    "RPC_URL",
    "DATABASE_URL",
    "POSTGRES_",
    "SUPABASE_",
    "SOLANA_",
    "DRIFT_",
    "JUPITER_",
    "XAI_",
    "GROK_",
    "OPENAI_",
    "ANTHROPIC_",
    "HF_",
    "HUGGINGFACE_",
    "GH_",
    "GITHUB_",
    "GPG_",
    "KEYCHAIN",
)
_ROLE_RE = re.compile(r"[^a-zA-Z0-9_-]+")

_JAIL_AUDIT_BOOTSTRAP = r"""
import os, runpy, sys

_WS_REAL = os.path.realpath(sys.argv[1])
_SCRIPT_PATH = os.path.realpath(sys.argv[2])
_DNA_MANIFEST = os.path.join(_WS_REAL, "DNA_MANIFEST.json")
_FORBIDDEN = (
    "/.ssh",
    "/library/keychains",
    "research/intake",
    "disclosure" + "_context.md",
    "research/trading/prereg_",
    "foundry.sqlite",
)
_FORBIDDEN_PRIME_SERVE = (
    "/.prime-serve/token",
    "/.prime-serve/kernel",
    "/.prime-serve/logs",
    "/.prime-serve/inner_eye",
    "/.prime-serve/foundry/foundry.sqlite",
    "/.prime-serve/foundry/snapshots",
)
_FORBIDDEN_KIN_SOVEREIGN = (
    "/.kin-sovereign/token",
    "/.kin-sovereign/identity.json",
    "/.kin-sovereign/kin-node.db",
    "/.kin-sovereign/backups",
    "/.kin-sovereign/wiki-export",
    "/.kin-sovereign/foundry/foundry.sqlite",
    "/.kin-sovereign/foundry/snapshots",
)
if _WS_REAL.lower().rstrip("/").endswith(
    ("/.prime-serve", "/.prime-serve/foundry", "/.kin-sovereign", "/.kin-sovereign/foundry")
):
    raise PermissionError(f"Unsafe Zone A workspace_dir: {_WS_REAL}")
_READ_PREFIXES = tuple(
    os.path.realpath(p)
    for p in (
        _WS_REAL,
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        os.path.dirname(os.path.dirname(os.path.realpath(sys.executable))),
        "/usr/lib",
        "/usr/share",
        "/System",
        "/Library/Developer",
        "/opt/homebrew/Cellar",
        "/dev/urandom",
        "/dev/null",
        "/private/var/db/timezone",
    )
    if p
)
_IN_HOOK = [False]


def _resolve_candidate(raw):
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not isinstance(raw, str):
        return None, ""
    if not os.path.isabs(raw):
        raw = os.path.join(os.getcwd(), raw)
    return os.path.realpath(raw), raw.lower().replace("\\", "/")


def _under(target, prefix):
    return target == prefix or target.startswith(prefix + os.sep)


def _check_path(raw, *, write):
    real_p, raw_l = _resolve_candidate(raw)
    if real_p is None:
        return
    real_l = real_p.lower().replace("\\", "/")
    for tok in _FORBIDDEN + _FORBIDDEN_PRIME_SERVE + _FORBIDDEN_KIN_SOVEREIGN:
        if tok in raw_l or tok in real_l:
            raise PermissionError(f"Zone A jail blocked access to {raw!r}")
    for root_tok in ("/.prime-serve", "/.kin-sovereign"):
        if root_tok in raw_l or root_tok in real_l:
            if not _under(real_p, _WS_REAL):
                raise PermissionError(f"Zone A jail blocked access to {raw!r}")
    if write:
        if real_p == _DNA_MANIFEST:
            raise PermissionError("Zone A jail blocked write to DNA_MANIFEST.json")
        if not _under(real_p, _WS_REAL):
            raise PermissionError(f"Zone A jail blocked write outside workspace: {raw!r}")
    else:
        if not any(_under(real_p, pref) for pref in _READ_PREFIXES):
            raise PermissionError(f"Zone A jail blocked read outside workspace: {raw!r}")


def _audit(event, args):
    if _IN_HOOK[0]:
        return
    _IN_HOOK[0] = True
    try:
        if event in ("subprocess.Popen", "os.system", "os.posix_spawn", "pty.spawn") or event.startswith(
            ("os.exec", "os.spawn", "os.fork")
        ):
            raise PermissionError(f"Zone A jail blocked process execution: {event}")
        if event in ("socket.__new__", "socket.connect", "socket.bind", "socket.listen", "socket.getaddrinfo", "socket.gethostbyname"):
            raise PermissionError(f"Zone A jail blocked network/socket call: {event}")
        if event == "ctypes.dlopen":
            raise PermissionError(f"Zone A jail blocked ctypes.dlopen: {args!r}")
        elif event == "open":
            path_arg = args[0]
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            if isinstance(path_arg, int):
                return
            is_write = (isinstance(mode, str) and any(c in mode for c in ("w", "a", "x", "+"))) or (
                isinstance(flags, int)
                and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            )
            _check_path(path_arg, write=is_write)
        elif event in ("os.listdir", "os.scandir"):
            if args and args[0] is not None:
                _check_path(args[0], write=False)
        elif event in ("os.mkdir", "os.makedirs", "os.remove", "os.unlink", "os.rmdir", "os.chmod"):
            if args and args[0] is not None and not isinstance(args[0], int):
                _check_path(args[0], write=True)
        elif event in ("os.symlink", "os.link"):
            raise PermissionError(f"Zone A jail blocked link creation: {event}")
        elif event in ("os.rename", "os.replace"):
            for a in args[:2]:
                if a is not None and not isinstance(a, int):
                    _check_path(a, write=True)
    finally:
        _IN_HOOK[0] = False


sys.addaudithook(_audit)
sys.argv = [_SCRIPT_PATH]
runpy.run_path(_SCRIPT_PATH, run_name="__main__")
"""


class VoiceModalityState(str, Enum):
    """M3 Sovereign Skydive-Class Voice & Ambient Listening Modality."""

    MUTED = "MUTED"
    ACTIVE_DIALOG = "ACTIVE_DIALOG"
    AMBIENT_LISTENING = "AMBIENT_LISTENING"


@dataclass(frozen=True)
class VoiceModalityContract:
    """Privacy & UX contract for two-way voice + ambient listening in Kin OS."""

    state: str = VoiceModalityState.MUTED.value
    allowed_states: Tuple[str, ...] = (
        VoiceModalityState.MUTED.value,
        VoiceModalityState.ACTIVE_DIALOG.value,
        VoiceModalityState.AMBIENT_LISTENING.value,
    )
    barge_in_interrupt: bool = True
    double_esc_kill_hotkey: bool = True
    local_privacy_ring_s: int = 30
    visible_mic_indicator_required: bool = True
    cloud_audio_upload_default: bool = False


@dataclass(frozen=True)
class MultimodalJepaContract:
    """M2 Multimodal collapse-free PRIME-JEPA contract (honest benchmark candidates)."""

    vision_frame_latent: str = "sandbox_video_patch_tokens"
    audio_vad_latent: str = "local_vad_mel_tokens"
    structured_state_latent: str = "dom_code_market_graph_tokens"
    collapse_guard: Tuple[str, ...] = ("SIGReg", "SADL", "Spherical_S23")
    candidate_refs: Tuple[str, ...] = (
        "zju3dv/SADL (arXiv:2611.21596)",
        "zju3dv/INTACT-JEPA (arXiv:2607.26056)",
        "vanwayplus/open_solved_jepa",
        "LeJEPA SIGReg (arXiv:2511.08544)",
        "LeWorldModel (arXiv:2603.19312)",
    )
    ins48_5check_required: bool = True


def assert_zone_a_jailed() -> Dict[str, Any]:
    """Return immutable copy of Bank-1 LOGOS DNA firewall flags."""
    return dict(BANK1_IMMUTABLE_DNA)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _kirchhoff_3resistor(k_organ: float, k_bridge: float, k_asset: float) -> float:
    if k_organ <= 1e-9 or k_bridge <= 1e-9 or k_asset <= 1e-9:
        return 0.0
    inv = (0.5 / k_organ) + (1.0 / k_bridge) + (0.5 / k_asset)
    return 1.0 / inv if inv > 0.0 else 0.0


_SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec"


def _sbpl_quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_seatbelt_profile(
    workspace_dir: Path,
    *,
    repo_root: Optional[Path] = None,
    real_home: Optional[Path] = None,
) -> str:
    """Build macOS Seatbelt `(version 1) (deny default)` SBPL profile for Zone A siblings."""
    ws = Path(workspace_dir).resolve()
    ws_s = os.path.realpath(str(ws))
    dna_s = os.path.join(ws_s, "DNA_MANIFEST.json")
    home_s = os.path.realpath(str(real_home if real_home is not None else Path.home()))
    repo_s = os.path.realpath(str(repo_root if repo_root is not None else Path(__file__).resolve().parents[2]))
    ps_root = os.path.join(home_s, ".prime-serve")
    kin_sov_root = os.path.join(home_s, ".kin-sovereign")
    unsafe_ws = {
        home_s,
        repo_s,
        ps_root,
        os.path.join(ps_root, "foundry"),
        kin_sov_root,
        os.path.join(kin_sov_root, "foundry"),
        os.path.join(home_s, ".ssh"),
        os.path.join(home_s, "Library", "Keychains"),
    }
    if ws_s in unsafe_ws:
        raise PermissionError(f"Unsafe Zone A workspace_dir for Seatbelt: {ws_s}")

    exe_real = os.path.realpath(sys.executable)
    exe_orig = os.path.abspath(sys.executable)
    base_exe = getattr(sys, "_base_executable", "")
    exec_candidates = {
        exe_real,
        exe_orig,
        base_exe,
        os.path.realpath(base_exe) if base_exe else "",
        "/usr/bin/python3",
        "/Library/Developer/CommandLineTools/usr/bin/python3",
    }
    for pref in (
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        os.path.dirname(os.path.dirname(exe_real)),
    ):
        if pref:
            for rel_bin in (
                "Resources/Python.app/Contents/MacOS/Python",
                "bin/python3",
                "bin/python",
            ):
                cand = os.path.join(pref, rel_bin)
                if os.path.exists(cand):
                    exec_candidates.add(cand)
                    exec_candidates.add(os.path.realpath(cand))
    exec_literals = sorted({p for p in exec_candidates if p and os.path.exists(p)})
    read_dirs = sorted(
        {
            os.path.realpath(p)
            for p in (
                sys.prefix,
                sys.base_prefix,
                sys.exec_prefix,
                os.path.dirname(os.path.dirname(exe_real)),
                "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework",
                "/Library/Developer/CommandLineTools/usr/bin",
                "/System",
                "/usr/lib",
                "/usr/share",
                "/private/var/db",
                "/opt/homebrew/Cellar",
                "/opt/homebrew/Frameworks",
                "/opt/homebrew/opt",
            )
            if p and os.path.exists(p)
        }
    )
    exec_rules = " ".join(f"(literal {_sbpl_quote(p)})" for p in exec_literals)
    read_rules = "\n".join(f"  (subpath {_sbpl_quote(p)})" for p in read_dirs)

    deny_subpaths = [
        os.path.join(home_s, ".ssh"),
        os.path.join(home_s, "Library", "Keychains"),
        os.path.join(ps_root, "kernel"),
        os.path.join(ps_root, "logs"),
        os.path.join(ps_root, "foundry", "snapshots"),
        os.path.join(kin_sov_root, "backups"),
        os.path.join(kin_sov_root, "wiki-export"),
        os.path.join(kin_sov_root, "foundry", "snapshots"),
        os.path.join(repo_s, "research", "trading"),
        os.path.join(repo_s, "research", "intake"),
    ]
    deny_literals = [
        os.path.join(repo_s, "DISCLOSURE" + "_CONTEXT.md"),
        os.path.join(ps_root, "token"),
        os.path.join(kin_sov_root, "token"),
        os.path.join(kin_sov_root, "identity.json"),
    ]
    for suffix in ("", "-wal", "-shm", "-journal"):
        deny_literals.append(os.path.join(kin_sov_root, f"kin-node.db{suffix}"))
    sqlite_dirs = [os.path.join(ps_root, "foundry"), os.path.join(kin_sov_root, "foundry")]
    if ws.parent.name == "workspaces":
        f_dir = os.path.realpath(str(ws.parent.parent))
        sqlite_dirs.append(f_dir)
        deny_subpaths.append(os.path.join(f_dir, "snapshots"))
        deny_literals.append(os.path.join(os.path.dirname(f_dir), "token"))
    for sdir in sorted(set(sqlite_dirs)):
        for suffix in ("", "-wal", "-shm", "-journal"):
            deny_literals.append(os.path.join(sdir, f"foundry.sqlite{suffix}"))
    deny_rules = "\n".join(
        [f"(deny file-read* file-write* (subpath {_sbpl_quote(p)}))" for p in sorted(set(deny_subpaths))]
        + [f"(deny file-read* file-write* (literal {_sbpl_quote(p)}))" for p in sorted(set(deny_literals))]
        + [
            f"(deny file-read* file-write* (require-all (subpath {_sbpl_quote(ps_root)}) (require-not (subpath {_sbpl_quote(ws_s)}))))",
            f"(deny file-read* file-write* (require-all (subpath {_sbpl_quote(kin_sov_root)}) (require-not (subpath {_sbpl_quote(ws_s)}))))",
        ]
    )
    return (
        "(version 1)\n"
        "(deny default)\n"
        '(import "bsd.sb")\n'
        f"(allow process-exec {exec_rules})\n"
        "(allow file-read*\n"
        '  (literal "/dev/null")\n'
        '  (literal "/dev/urandom")\n'
        '  (literal "/dev/random")\n'
        f"  (subpath {_sbpl_quote(ws_s)})\n"
        f"{read_rules}\n"
        ")\n"
        "(allow file-write*\n"
        '  (literal "/dev/null")\n'
        f"  (subpath {_sbpl_quote(ws_s)})\n"
        ")\n"
        f"(deny file-write* (literal {_sbpl_quote(dna_s)}))\n"
        f"{deny_rules}\n"
        "(deny network*)\n"
    )


_FORCED_ENV_KEYS = frozenset(
    {
        "HOME",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "PRIME_ZONE",
        "PRIME_PAPER_ONLY",
        "PRIME_LIVE_KEYS_ATTACHED",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
    }
)


def _sanitize_env(
    base_env: Optional[Dict[str, str]] = None,
    workspace_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Strip any credential-bearing env vars and isolate HOME/TMPDIR before running jailed Python."""
    src = os.environ if base_env is None else base_env
    clean: Dict[str, str] = {}
    for k, v in src.items():
        ku = k.upper()
        if (
            ku in _FORCED_ENV_KEYS
            or any(tok in ku for tok in _SENSITIVE_ENV_TOKENS)
            or any(ku.startswith(pref) for pref in _SENSITIVE_ENV_PREFIXES)
        ):
            continue
        clean[k] = v
    if workspace_dir is not None:
        ws = Path(workspace_dir).resolve()
        ws_tmp = ws / ".tmp"
        ws_tmp.mkdir(parents=True, exist_ok=True)
        clean["HOME"] = str(ws)
        clean["TMPDIR"] = str(ws_tmp)
        clean["XDG_CONFIG_HOME"] = str(ws / ".config")
        clean["XDG_DATA_HOME"] = str(ws / ".local")
        clean["XDG_CACHE_HOME"] = str(ws / ".cache")
    clean["PRIME_ZONE"] = "ZONE_A_SANDBOX"
    clean["PRIME_PAPER_ONLY"] = "1"
    clean["PRIME_LIVE_KEYS_ATTACHED"] = "0"
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    return clean


def _resolve_jailed_path(workspace_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `workspace_dir` (blocks `..`, abs paths, & symlinks)."""
    if not rel_path or "\x00" in rel_path:
        raise ValueError("Invalid relative path")
    p_rel = Path(rel_path)
    if p_rel.is_absolute():
        raise PermissionError(f"Absolute path forbidden inside Zone A jail: {rel_path}")
    if ".." in p_rel.parts:
        raise PermissionError(f"Parent traversal forbidden inside Zone A jail: {rel_path}")
    root_real = workspace_dir.resolve()
    target = (root_real / p_rel).resolve()
    try:
        target.relative_to(root_real)
    except ValueError as exc:
        raise PermissionError(f"Resolved path escapes Zone A jail: {rel_path}") from exc
    return target


class SiblingFoundry:
    """SQLite-backed Zone A foundry where PRIME spawns, tests, promotes, or quarantines siblings."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.workspaces_dir = self.root_dir / "workspaces"
        self.db_path = self.root_dir / "foundry.sqlite"
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS siblings (
                sibling_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                role TEXT NOT NULL,
                status TEXT NOT NULL,
                k_eff REAL NOT NULL,
                kondo_budget REAL NOT NULL,
                kondo_spent REAL NOT NULL DEFAULT 0.0,
                dna_sha256 TEXT NOT NULL,
                workspace_path TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sibling_id TEXT NOT NULL,
                ts_utc TEXT NOT NULL,
                passed INTEGER NOT NULL,
                score REAL NOT NULL,
                summary TEXT NOT NULL,
                receipt_sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS promotion_proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sibling_id TEXT NOT NULL,
                ts_utc TEXT NOT NULL,
                receipt_sha256 TEXT NOT NULL,
                target_lane TEXT NOT NULL,
                diff_summary TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        # Ensure immutable root node exists
        exists = self.conn.execute("SELECT 1 FROM siblings WHERE sibling_id='prime-root'").fetchone()
        if not exists:
            now = _utc_now()
            root_ws = self.workspaces_dir / "prime-root"
            root_ws.mkdir(parents=True, exist_ok=True)
            dna_sha = _sha256_canonical(BANK1_IMMUTABLE_DNA)
            self.conn.execute(
                """INSERT INTO siblings(
                    sibling_id, parent_id, generation, role, status, k_eff,
                    kondo_budget, kondo_spent, dna_sha256, workspace_path,
                    created_utc, updated_utc, metadata_json
                ) VALUES('prime-root', 'origin', 0, 'root_orchestrator', 'ACTIVE', 0.85, 1000.0, 0.0, ?, ?, ?, ?, '{}')""",
                (dna_sha, str(root_ws), now, now),
            )
        self.conn.commit()

    def _get_sibling(self, sibling_id: str) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM siblings WHERE sibling_id=?", (sibling_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown sibling_id: {sibling_id}")
        return row

    @staticmethod
    def _verify_dna_manifest(ws: Path, expected_dna_sha: str) -> bool:
        mp = ws / "DNA_MANIFEST.json"
        if not mp.is_file():
            return False
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        dna = data.get("bank1_immutable_dna")
        return dna == BANK1_IMMUTABLE_DNA and _sha256_canonical(dna) == str(expected_dna_sha)

    def spawn_sibling(
        self,
        role: str,
        *,
        parent_id: str = "prime-root",
        kondo_budget: float = 100.0,
        notes: str = "",
        target_lane: str = "os",
    ) -> Dict[str, Any]:
        if isinstance(kondo_budget, bool) or not isinstance(kondo_budget, (int, float)):
            raise ValueError(f"kondo_budget must be a finite number >= 1.0 (got {kondo_budget!r})")
        budget = float(kondo_budget)
        if not math.isfinite(budget) or budget < 1.0:
            raise ValueError(f"kondo_budget must be finite and >= 1.0 (got {kondo_budget!r})")
        with self._lock:
            parent = self._get_sibling(parent_id)
            if parent["status"] != "ACTIVE":
                raise PermissionError(f"Parent sibling {parent_id} is not ACTIVE (status={parent['status']})")
            gen = int(parent["generation"]) + 1
            if gen > MAX_GENERATION_DEPTH:
                raise ValueError(f"Generation depth cap exceeded: {gen} > {MAX_GENERATION_DEPTH}")

            active_non_root = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM siblings WHERE sibling_id!='prime-root' AND status='ACTIVE'"
                ).fetchone()[0]
            )
            if active_non_root >= MAX_ACTIVE_SIBLINGS:
                raise ValueError(f"Active sibling cap reached: {active_non_root} >= {MAX_ACTIVE_SIBLINGS}")

            clean_role = _ROLE_RE.sub("_", str(role).strip().lower()).strip("_") or "worker"
            seq = int(self.conn.execute("SELECT COUNT(*) FROM siblings").fetchone()[0])
            sib_id = f"sib-g{gen}-{seq:02d}-{clean_role[:18]}"
            ws = (self.workspaces_dir / sib_id).resolve()
            ws.mkdir(parents=True, exist_ok=True)

            now = _utc_now()
            manifest = {
                "sibling_id": sib_id,
                "parent_id": parent_id,
                "generation": gen,
                "role": clean_role,
                "target_lane": target_lane,
                "created_utc": now,
                "bank1_immutable_dna": dict(BANK1_IMMUTABLE_DNA),
                "notes": notes[:280],
            }
            dna_sha = _sha256_canonical(BANK1_IMMUTABLE_DNA)
            manifest_p = ws / "DNA_MANIFEST.json"
            manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            os.chmod(manifest_p, 0o444)

            self.conn.execute(
                """INSERT INTO siblings(
                    sibling_id, parent_id, generation, role, status, k_eff,
                    kondo_budget, kondo_spent, dna_sha256, workspace_path,
                    created_utc, updated_utc, metadata_json
                ) VALUES(?, ?, ?, ?, 'ACTIVE', 0.50, ?, 0.0, ?, ?, ?, ?, ?)""",
                (sib_id, parent_id, gen, clean_role, budget, dna_sha, str(ws), now, now, json.dumps({"notes": notes[:280], "target_lane": target_lane})),
            )
            self.conn.commit()
            return dict(self._get_sibling(sib_id))

    def write_file(self, sibling_id: str, rel_path: str, content: str) -> Path:
        with self._lock:
            sib = self._get_sibling(sibling_id)
            if sib["status"] != "ACTIVE":
                raise PermissionError(f"Cannot write to non-ACTIVE sibling {sibling_id} (status={sib['status']})")
            if Path(rel_path).name == "DNA_MANIFEST.json":
                raise PermissionError("DNA_MANIFEST.json is Bank-1 immutable")
            raw = content.encode("utf-8")
            if len(raw) > MAX_FILE_BYTES:
                raise ValueError(f"File exceeds MAX_FILE_BYTES ({len(raw)} > {MAX_FILE_BYTES})")
            target = _resolve_jailed_path(Path(sib["workspace_path"]), rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            return target

    def read_file(self, sibling_id: str, rel_path: str) -> str:
        with self._lock:
            sib = self._get_sibling(sibling_id)
            target = _resolve_jailed_path(Path(sib["workspace_path"]), rel_path)
            if not target.exists():
                raise FileNotFoundError(f"File not found in sibling jail: {rel_path}")
            return target.read_text(encoding="utf-8")

    def run_jailed_python(
        self,
        sibling_id: str,
        script_rel_path: str,
        *,
        timeout_s: float = 5.0,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            sib = self._get_sibling(sibling_id)
            if sib["status"] != "ACTIVE":
                raise PermissionError(f"Cannot execute non-ACTIVE sibling {sibling_id} (status={sib['status']})")
            rem_budget = float(sib["kondo_budget"]) - float(sib["kondo_spent"])
            if rem_budget <= 0.0:
                self._quarantine(sibling_id, "kondo_budget_exhausted")
                raise PermissionError(f"Sibling {sibling_id} Kondo budget exhausted (quarantined)")

            ws = Path(sib["workspace_path"]).resolve()
            if sibling_id != "prime-root" and not self._verify_dna_manifest(ws, sib["dna_sha256"]):
                self._quarantine(sibling_id, "dna_manifest_tampered")
                raise PermissionError(f"DNA_MANIFEST.json tampered for {sibling_id}; quarantined")

            script_p = _resolve_jailed_path(ws, script_rel_path)
            if not script_p.exists():
                raise FileNotFoundError(f"Script not found in jail: {script_rel_path}")

            eff_timeout = max(0.5, min(MAX_EXEC_TIMEOUT_S, float(timeout_s)))
            # Snapshot real home BEFORE overriding HOME=ws so Seatbelt denies real ~/.ssh, ~/.kin-sovereign, etc.
            real_home = Path.home()
            env = _sanitize_env({**dict(os.environ), **(extra_env or {})}, workspace_dir=ws)
            cmd = [sys.executable, "-I", "-c", _JAIL_AUDIT_BOOTSTRAP, str(ws), str(script_p)]
            if sys.platform == "darwin":
                if not (os.path.isfile(_SANDBOX_EXEC_BIN) and os.access(_SANDBOX_EXEC_BIN, os.X_OK)):
                    raise PermissionError("macOS sandbox-exec unavailable; failing closed for Zone A")
                sb_profile = build_seatbelt_profile(ws, real_home=real_home)
                cmd = [_SANDBOX_EXEC_BIN, "-p", sb_profile] + cmd
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                )
                rc = proc.returncode
                stdout = proc.stdout[:4000]
                stderr = proc.stderr[:4000]
            except FileNotFoundError as exc:
                raise PermissionError(f"Zone A OS sandbox failed to launch: {exc}") from exc
            except subprocess.TimeoutExpired:
                rc = -9
                stdout = ""
                stderr = f"TIMEOUT after {eff_timeout:.2f}s"
            wall_ms = (time.perf_counter() - t0) * 1000.0
            cost = max(1.0, wall_ms / 25.0)
            new_spent = float(sib["kondo_spent"]) + cost
            self.conn.execute(
                "UPDATE siblings SET kondo_spent=?, updated_utc=? WHERE sibling_id=?",
                (new_spent, _utc_now(), sibling_id),
            )
            self.conn.commit()
            if sibling_id != "prime-root" and not self._verify_dna_manifest(ws, sib["dna_sha256"]):
                self._quarantine(sibling_id, "dna_manifest_tampered")
                raise PermissionError(f"DNA_MANIFEST.json tampered during execution of {sibling_id}; quarantined")
            return {
                "sibling_id": sibling_id,
                "script": script_rel_path,
                "rc": rc,
                "stdout": stdout,
                "stderr": stderr,
                "wall_ms": round(wall_ms, 2),
                "kondo_cost": round(cost, 2),
                "kondo_remaining": round(max(0.0, float(sib["kondo_budget"]) - new_spent), 2),
            }

    def _quarantine(self, sibling_id: str, reason: str) -> None:
        sib = self._get_sibling(sibling_id)
        meta = json.loads(sib["metadata_json"] or "{}")
        meta["quarantine_reason"] = reason
        self.conn.execute(
            "UPDATE siblings SET status='QUARANTINED_DEAD_CORE', k_eff=0.0, updated_utc=?, metadata_json=? WHERE sibling_id=?",
            (_utc_now(), json.dumps(meta), sibling_id),
        )
        self.conn.commit()

    def quarantine_sibling(self, sibling_id: str, reason: str = "manual_quarantine") -> Dict[str, Any]:
        with self._lock:
            if str(sibling_id) == "prime-root":
                raise PermissionError("prime-root cannot be quarantined")
            clean_reason = str(reason or "manual_quarantine")[:300]
            self._quarantine(sibling_id, clean_reason)
            return {
                "sibling_id": sibling_id,
                "status": "QUARANTINED_DEAD_CORE",
                "k_eff": 0.0,
                "bank": "BANK_2_QUARANTINED",
                "reason": clean_reason,
            }

    def grade_sibling(
        self,
        sibling_id: str,
        *,
        passed: bool,
        score: float,
        summary: str,
        verifier_id: str = "independent_kernel",
    ) -> Dict[str, Any]:
        with self._lock:
            if str(sibling_id) == "prime-root":
                raise PermissionError("prime-root cannot be graded")
            if str(verifier_id) == str(sibling_id):
                raise PermissionError(f"Self-grading forbidden for {sibling_id}")
            sib = self._get_sibling(sibling_id)
            if sib["status"] != "ACTIVE":
                raise PermissionError(f"Cannot grade non-ACTIVE sibling {sibling_id} (status={sib['status']})")
            ws = Path(sib["workspace_path"]).resolve()
            if not self._verify_dna_manifest(ws, sib["dna_sha256"]):
                self._quarantine(sibling_id, "dna_manifest_tampered")
                raise PermissionError(f"DNA_MANIFEST.json tampered for {sibling_id}; quarantined")

            sc = float(score)
            if not math.isfinite(sc):
                raise ValueError(f"grade score must be finite (got {score!r})")

            now = _utc_now()
            rem_budget = float(sib["kondo_budget"]) - float(sib["kondo_spent"])
            rec_sha = _sha256_canonical(
                {"sibling_id": sibling_id, "ts_utc": now, "passed": bool(passed), "score": round(sc, 6), "summary": summary}
            )
            self.conn.execute(
                "INSERT INTO evaluations(sibling_id, ts_utc, passed, score, summary, receipt_sha256) VALUES(?, ?, ?, ?, ?, ?)",
                (sibling_id, now, 1 if passed else 0, sc, summary[:500], rec_sha),
            )

            # Kirchhoff dead-core rule: any failure, score <= 0, or exhausted budget => K_eff = 0.0 immediately!
            proposal_created = False
            proposal_id: Optional[int] = None
            if (not passed) or sc <= 0.0 or rem_budget <= 0.0:
                new_k = 0.0
                new_status = "QUARANTINED_DEAD_CORE"
            else:
                k_organ = min(1.0, max(0.05, sc))
                k_bridge = 0.90
                k_asset = min(1.0, max(0.2, rem_budget / max(1.0, float(sib["kondo_budget"]))))
                new_k = round(_kirchhoff_3resistor(k_organ, k_bridge, k_asset), 4)
                new_status = "ACTIVE"
                if sc >= 0.75:
                    meta = json.loads(sib["metadata_json"] or "{}")
                    target_lane = str(meta.get("target_lane", "os"))
                    cur = self.conn.execute(
                        """INSERT INTO promotion_proposals(
                            sibling_id, ts_utc, receipt_sha256, target_lane, diff_summary, status
                        ) VALUES(?, ?, ?, ?, ?, 'AWAITING_PEER_AND_OPERATOR_REVIEW')""",
                        (sibling_id, now, rec_sha, target_lane, summary[:300]),
                    )
                    proposal_created = True
                    proposal_id = int(cur.lastrowid) if cur.lastrowid is not None else None

            self.conn.execute(
                "UPDATE siblings SET status=?, k_eff=?, updated_utc=? WHERE sibling_id=?",
                (new_status, new_k, now, sibling_id),
            )
            self.conn.commit()
            out: Dict[str, Any] = {
                "sibling_id": sibling_id,
                "status": new_status,
                "k_eff": new_k,
                "passed": bool(passed),
                "score": round(sc, 4),
                "receipt_sha256": rec_sha,
                "promotion_proposal_emitted": proposal_created,
            }
            if proposal_id is not None:
                out["proposal_id"] = proposal_id
            return out

    def snapshot_workspace(self, sibling_id: str, label: str = "") -> str:
        with self._lock:
            sib = self._get_sibling(sibling_id)
            ws = Path(sib["workspace_path"]).resolve()
            snaps_base = (self.root_dir / "snapshots" / sibling_id).resolve()
            snaps_base.mkdir(parents=True, exist_ok=True)
            clean_lbl = _ROLE_RE.sub("_", str(label or "snap").strip()).strip("_") or "snap"
            snap_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{clean_lbl[:20]}"
            idx = 1
            while (snaps_base / snap_id).exists():
                idx += 1
                snap_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{clean_lbl[:20]}_{idx}"
            snap_dir = snaps_base / snap_id
            files_dir = snap_dir / "files"
            files_dir.mkdir(parents=True, exist_ok=True)
            skip_dirs = {".tmp", ".config", ".local", ".cache", "__pycache__"}
            captured: Dict[str, Dict[str, Any]] = {}
            for p in sorted(ws.rglob("*")):
                rel = p.relative_to(ws)
                if any(part in skip_dirs for part in rel.parts):
                    continue
                if p.is_file() and not p.is_symlink():
                    dest = files_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
                    captured[str(rel)] = {
                        "mode": p.stat().st_mode & 0o777,
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    }
            manifest = {
                "snap_id": snap_id,
                "sibling_id": sibling_id,
                "kondo_spent": float(sib["kondo_spent"]),
                "k_eff": float(sib["k_eff"]),
                "status": str(sib["status"]),
                "metadata_json": str(sib["metadata_json"]),
                "files": captured,
            }
            (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            return snap_id

    @staticmethod
    def _prepare_restore_target(ws: Path, rel_str: str) -> Path:
        p_rel = Path(rel_str)
        if not rel_str or "\x00" in rel_str or p_rel.is_absolute() or ".." in p_rel.parts:
            raise PermissionError(f"Unsafe snapshot relative path: {rel_str!r}")
        cur = ws
        for idx, part in enumerate(p_rel.parts):
            cur = cur / part
            if cur.is_symlink():
                cur.unlink()
            elif idx < len(p_rel.parts) - 1 and cur.exists() and cur.is_file():
                cur.unlink()
        dst = _resolve_jailed_path(ws, rel_str)
        if dst == (ws / "DNA_MANIFEST.json") and rel_str != "DNA_MANIFEST.json":
            raise PermissionError(f"Refused non-manifest overwrite of DNA_MANIFEST.json via {rel_str!r}")
        return dst

    def rollback_workspace(
        self, sibling_id: str, snap_id: str, *, preserve_quarantine: bool = True
    ) -> Dict[str, Any]:
        with self._lock:
            if not preserve_quarantine:
                raise PermissionError("QUARANTINED_DEAD_CORE is irreversible; preserve_quarantine=False is forbidden")
            if not snap_id or "/" in snap_id or "\\" in snap_id or ".." in snap_id:
                raise PermissionError(f"Invalid snap_id: {snap_id!r}")
            sib = self._get_sibling(sibling_id)
            ws = Path(sib["workspace_path"]).resolve()
            snaps_base = (self.root_dir / "snapshots" / sibling_id).resolve()
            snap_dir = (snaps_base / snap_id).resolve()
            snap_dir.relative_to(snaps_base)
            if not (snap_dir / "manifest.json").is_file():
                raise FileNotFoundError(f"Snapshot {snap_id!r} not found for {sibling_id}")

            manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
            snap_files: Dict[str, Dict[str, Any]] = manifest["files"]
            skip_dirs = {".tmp", ".config", ".local", ".cache"}

            removed = 0
            for p in sorted(ws.rglob("*"), reverse=True):
                rel = p.relative_to(ws)
                if any(part in skip_dirs for part in rel.parts):
                    continue
                if p.is_symlink():
                    p.unlink()
                    removed += 1
                elif p.is_file():
                    if str(rel) not in snap_files:
                        try:
                            os.chmod(p, 0o644)
                        except OSError:
                            pass
                        p.unlink()
                        removed += 1
                elif p.is_dir():
                    try:
                        p.rmdir()
                    except OSError:
                        pass

            restored = 0
            for rel_str, fmeta in snap_files.items():
                src = snap_dir / "files" / rel_str
                if rel_str == "DNA_MANIFEST.json":
                    try:
                        snap_dna = json.loads(src.read_text(encoding="utf-8")).get("bank1_immutable_dna")
                    except (OSError, json.JSONDecodeError) as exc:
                        raise PermissionError(f"Corrupt snapshot DNA_MANIFEST.json: {exc}") from exc
                    if snap_dna != BANK1_IMMUTABLE_DNA or _sha256_canonical(snap_dna) != str(sib["dna_sha256"]):
                        raise PermissionError("Refused snapshot DNA_MANIFEST.json with mismatched DNA SHA-256")
                dst = self._prepare_restore_target(ws, rel_str)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink():
                    dst.unlink()
                elif dst.exists():
                    try:
                        os.chmod(dst, 0o644)
                    except OSError:
                        pass
                shutil.copy2(src, dst)
                os.chmod(dst, int(fmeta.get("mode", 0o644)))
                restored += 1

            dna_p = ws / "DNA_MANIFEST.json"
            if dna_p.is_file() and not dna_p.is_symlink():
                os.chmod(dna_p, 0o444)

            is_quarantined = str(sib["status"]) == "QUARANTINED_DEAD_CORE"
            new_status = "QUARANTINED_DEAD_CORE" if is_quarantined else str(manifest["status"])
            new_k = 0.0 if is_quarantined else float(manifest["k_eff"])
            new_meta = str(sib["metadata_json"]) if is_quarantined else str(manifest["metadata_json"])
            self.conn.execute(
                "UPDATE siblings SET status=?, k_eff=?, kondo_spent=?, metadata_json=?, updated_utc=? WHERE sibling_id=?",
                (new_status, new_k, float(manifest["kondo_spent"]), new_meta, _utc_now(), sibling_id),
            )
            self.conn.commit()
            return {
                "sibling_id": sibling_id,
                "snap_id": snap_id,
                "restored_files": restored,
                "removed_files": removed,
                "status": new_status,
            }

    def list_lineage(self) -> Dict[str, Any]:
        with self._lock:
            sibs = [
                {
                    "sibling_id": r["sibling_id"],
                    "parent_id": r["parent_id"],
                    "generation": int(r["generation"]),
                    "role": r["role"],
                    "status": r["status"],
                    "k_eff": float(r["k_eff"]),
                    "kondo_budget": float(r["kondo_budget"]),
                    "kondo_spent": round(float(r["kondo_spent"]), 2),
                    "dna_sha256": r["dna_sha256"][:16],
                }
                for r in self.conn.execute("SELECT * FROM siblings ORDER BY generation ASC, sibling_id ASC").fetchall()
            ]
            props = [
                dict(r)
                for r in self.conn.execute("SELECT * FROM promotion_proposals ORDER BY id DESC LIMIT 20").fetchall()
            ]
            return {
                **assert_zone_a_jailed(),
                "schema": "prime_sibling_foundry/1.0",
                "limits": {
                    "max_generation_depth": MAX_GENERATION_DEPTH,
                    "max_active_siblings": MAX_ACTIVE_SIBLINGS,
                    "max_file_bytes": MAX_FILE_BYTES,
                    "max_exec_timeout_s": MAX_EXEC_TIMEOUT_S,
                },
                "counts": {
                    "total": len(sibs),
                    "active": sum(1 for s in sibs if s["status"] == "ACTIVE"),
                    "quarantined_dead_core": sum(1 for s in sibs if s["status"] == "QUARANTINED_DEAD_CORE"),
                    "promotion_proposals": len(props),
                },
                "voice_modality_contract": asdict(VoiceModalityContract()),
                "multimodal_jepa_contract": asdict(MultimodalJepaContract()),
                "siblings": sibs,
                "promotion_proposals": props,
            }

    def export_foundry_snapshot(self, out_path: Path) -> Dict[str, Any]:
        with self._lock:
            snap = self.list_lineage()
            snap["exported_at_utc"] = _utc_now()
            snap["snapshot_sha256"] = _sha256_canonical(snap)
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
            return snap


def run_demo() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    receipt_path = repo_root / "holo" / "runs" / "prime_sandbox_foundry_demo_receipt.json"
    with tempfile.TemporaryDirectory(prefix="prime_foundry_demo_") as tmp:
        f = SiblingFoundry(Path(tmp))
        try:
            good = f.spawn_sibling("carry_hysteresis_verifier", kondo_budget=80.0, target_lane="pnp", notes="Verifies exit hysteresis cuts turnover.")
            f.write_file(good["sibling_id"], "check.py", "print('OK: turnover_cut=verified')\n")
            rg = f.run_jailed_python(good["sibling_id"], "check.py")
            gg = f.grade_sibling(good["sibling_id"], passed=(rg["rc"] == 0), score=0.92, summary="Turnover-cut verifier passed cleanly inside Zone A jail.")

            bad = f.spawn_sibling("leaky_mutant", kondo_budget=50.0, target_lane="sim", notes="Deliberate failing sibling to prove Kirchhoff dead-core.")
            f.write_file(bad["sibling_id"], "bad.py", "import os; assert 'SECRET_KEY' not in os.environ; raise SystemExit(1)\n")
            rb = f.run_jailed_python(bad["sibling_id"], "bad.py", extra_env={"SECRET_KEY": "must_be_stripped"})
            gb = f.grade_sibling(bad["sibling_id"], passed=(rb["rc"] == 0), score=0.0, summary="Failed oracle check -> Kirchhoff K_eff=0.0 quarantine.")

            snap = f.export_foundry_snapshot(receipt_path)
            print(f"Zone A Foundry demo saved: {receipt_path.name} sha256={snap['snapshot_sha256'][:16]}...")
            print(f"  Good sibling: {gg['sibling_id']} status={gg['status']} k_eff={gg['k_eff']} proposal={gg['promotion_proposal_emitted']}")
            print(f"  Bad sibling : {gb['sibling_id']} status={gb['status']} k_eff={gb['k_eff']} proposal={gb['promotion_proposal_emitted']}")
            print(f"  DNA jailed  : paper_only={snap['paper_only']} live_keys_attached={snap['live_keys_attached']} host_escape={snap['can_touch_host_outside_jail']}")
        finally:
            f.close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PRIME Zone A Sibling Foundry Kernel")
    ap.add_argument("--demo", action="store_true", help="Run self-contained Zone A spawn/grade/quarantine demo.")
    args = ap.parse_args(argv)
    if args.demo:
        return run_demo()
    print("Use --demo for a self-contained Zone A spawn/grade/quarantine demonstration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
