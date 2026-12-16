"""PROJECT VIVA 2.0 — Async *Skydive* Agent Executor (`skydive_agent.py`).

Lets PRIME execute real documentation reading, workspace search, note writing,
Kin Sovereign queries, and web/arXiv text fetching asynchronously in background
worker threads while continuing uninterrupted voice dialogue.

Security & Sandbox Hygiene:
  - File reads/searches are constrained strictly to configured workspace roots
    using resolved Path containment (zero directory traversal escape).
  - File writes (`write_note`) are restricted solely to a dedicated `viva_notes/`
    subdirectory under the primary notes/state directory — never modifying code
    or deleting files.
  - Zero cross-repo hardcoded `/Users/` literals inside source code.

Python 3.9+ safe, `-W error` safe.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import html
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import urllib.request


_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "dist", "build", ".lake"})


def discover_default_workspace_roots() -> List[Path]:
    """Discover sibling workspace directories relative to this file cleanly."""
    prime_repo = Path(__file__).resolve().parents[2]
    parent = prime_repo.parent
    roots: List[Path] = []
    for cand in (prime_repo, parent / "replicator", parent / "kin"):
        if cand.exists() and cand.is_dir():
            roots.append(cand.resolve())
    return roots or [prime_repo.resolve()]


@dataclass
class SkydiveTaskRecord:
    task_id: str
    tool: str
    arg: str
    status: str = "QUEUED"  # QUEUED | RUNNING | DONE | ERROR
    created_ts: float = field(default_factory=time.time)
    finished_ts: float = 0.0
    duration_ms: float = 0.0
    summary: str = ""
    detail: str = ""
    artifacts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "tool": self.tool,
            "arg": self.arg,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 1),
            "summary": self.summary,
            "detail": self.detail,
            "artifacts": list(self.artifacts),
        }


class SkydiveAsyncExecutor:
    """Non-blocking background Skydive tool runner for voice-concurrent agent execution."""

    def __init__(
        self,
        *,
        workspace_roots: Optional[Sequence[Path]] = None,
        notes_dir: Optional[Path] = None,
        kin_base_url: str = "http://127.0.0.1:47600",
        max_workers: int = 2,
    ) -> None:
        self.roots: List[Path] = [Path(r).resolve() for r in (workspace_roots or discover_default_workspace_roots())]
        self.notes_dir = (notes_dir or (self.roots[0] / "viva_notes")).resolve()
        self.kin_base_url = str(kin_base_url).rstrip("/")
        self._pool = ThreadPoolExecutor(max_workers=int(max_workers), thread_name_prefix="viva_skydive")
        self._lock = threading.RLock()
        self._tasks: Dict[str, SkydiveTaskRecord] = {}
        self._order: List[str] = []
        self._futures: Dict[str, Future[Any]] = {}
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        self._counter = 0

    def subscribe(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def unsubscribe(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners = [fn for fn in self._listeners if fn is not cb]

    def _notify(self, rec: SkydiveTaskRecord) -> None:
        snap = rec.to_dict()
        with self._lock:
            cbs = list(self._listeners)
        for fn in cbs:
            try:
                fn(snap)
            except Exception:
                pass

    def _resolve_safe_read_path(self, raw_path: str) -> Optional[Path]:
        clean = str(raw_path or "").strip()
        if not clean:
            return None
        cand = Path(clean)
        if cand.is_absolute():
            resolved = cand.resolve()
            if any(resolved == r or r in resolved.parents for r in self.roots):
                return resolved if resolved.exists() else None
            return None
        for root in self.roots:
            joined = (root / cand).resolve()
            if (joined == root or root in joined.parents) and joined.exists():
                return joined
        return None

    def _exec_search_workspace(self, query: str) -> tuple[str, str, List[str]]:
        q = str(query or "").strip()
        if not q:
            return "No query provided.", "", []
        ql = q.lower()
        name_hits: List[str] = []
        content_hits: List[str] = []
        scanned_files = 0
        for root in self.roots:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for fname in filenames:
                    if not fname.endswith((".md", ".py", ".ts", ".tsx", ".json", ".txt", ".html")):
                        continue
                    fpath = Path(dirpath) / fname
                    rel = f"{root.name}/{fpath.relative_to(root)}"
                    if ql in fname.lower() or ql in rel.lower():
                        name_hits.append(rel)
                    scanned_files += 1
                    if scanned_files <= 350 and fpath.stat().st_size < 180_000:
                        try:
                            txt = fpath.read_text(encoding="utf-8", errors="ignore")
                            idx = txt.lower().find(ql)
                            if idx >= 0 and len(content_hits) < 6:
                                snippet = " ".join(txt[max(0, idx - 60) : idx + 140].split())
                                content_hits.append(f"{rel}: ...{snippet}...")
                        except Exception:
                            pass
                    if len(name_hits) >= 8 and len(content_hits) >= 6:
                        dirnames.clear()
                        break
                    if scanned_files >= 500:
                        dirnames.clear()
                        break
            if scanned_files >= 500 or (len(name_hits) >= 8 and len(content_hits) >= 6):
                break
        summary = f"Found {len(name_hits)} matching files and {len(content_hits)} content matches for '{q}' across {scanned_files} scanned docs."
        detail = "\n".join(name_hits[:6] + content_hits[:5])
        return summary, detail, name_hits[:6]

    def _exec_read_file(self, raw_path: str) -> tuple[str, str, List[str]]:
        p = self._resolve_safe_read_path(raw_path)
        if p is None or not p.is_file():
            # Fallback to filename search if caller gave only basename
            sum_s, det_s, hits = self._exec_search_workspace(raw_path)
            if hits:
                p = self._resolve_safe_read_path(hits[0].split("/", 1)[1])
        if p is None or not p.is_file():
            return f"Could not find readable file '{raw_path}' inside allowed workspaces.", "", []
        text = p.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        excerpt = "\n".join(lines[:45])
        return f"Read {p.name} ({len(lines)} lines). First section captured.", excerpt[:2400], [p.name]

    def _exec_write_note(self, arg: str) -> tuple[str, str, List[str]]:
        # Supports `"filename.md::content"` or plain markdown content
        if "::" in arg:
            raw_name, content = arg.split("::", 1)
        else:
            raw_name, content = f"viva_note_{int(time.time())}.md", arg
        safe_name = re.sub(r"[^a-zA-Z0-9_.\-]", "_", Path(raw_name.strip()).name) or "note.md"
        if not safe_name.endswith(".md"):
            safe_name += ".md"
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        out_path = (self.notes_dir / safe_name).resolve()
        if self.notes_dir not in out_path.parents:
            raise ValueError("Refusing path outside viva_notes/")
        out_path.write_text(str(content).strip() + "\n", encoding="utf-8")
        return f"Wrote note {out_path.name} ({len(content)} chars).", str(content)[:800], [out_path.name]

    def _exec_list_files(self, subdir: str) -> tuple[str, str, List[str]]:
        clean = str(subdir or "").strip()
        items: List[str] = []
        for root in self.roots:
            base = root / clean if clean else root
            if base.exists() and base.is_dir() and (base == root or root in base.parents):
                for child in sorted(base.iterdir())[:24]:
                    if child.name not in _SKIP_DIRS:
                        items.append(f"{root.name}/{child.relative_to(root)}")
        return f"Listed {len(items)} items.", "\n".join(items[:24]), items[:12]

    def _exec_kin_status(self, _arg: str) -> tuple[str, str, List[str]]:
        try:
            with urllib.request.urlopen(f"{self.kin_base_url}/health", timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return (
                f"Kin Sovereign Node online (protocol {data.get('protocol', 'unknown')}, {data.get('event_count', 0)} events).",
                json.dumps(data, indent=2)[:1200],
                [],
            )
        except Exception as exc:
            return f"Kin Sovereign Node check: {exc}", "", []

    def _exec_web_research(self, url_or_query: str) -> tuple[str, str, List[str]]:
        target = str(url_or_query or "").strip()
        if not (target.startswith("http://") or target.startswith("https://")):
            return self._exec_search_workspace(target)
        req = urllib.request.Request(target, headers={"User-Agent": "PRIME-VIVA-Skydive/2.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            raw = resp.read(120_000).decode("utf-8", errors="ignore")
        no_script = re.sub(r"<(script|style).*?>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        plain = html.unescape(re.sub(r"<[^>]+>", " ", no_script))
        clean = " ".join(plain.split())
        return f"Fetched {target} ({len(clean)} chars extracted).", clean[:2000], [target]

    def _run_tool_sync(self, rec: SkydiveTaskRecord) -> None:
        t0 = time.perf_counter()
        rec.status = "RUNNING"
        self._notify(rec)
        try:
            dispatch = {
                "search_workspace": self._exec_search_workspace,
                "read_file": self._exec_read_file,
                "write_note": self._exec_write_note,
                "list_files": self._exec_list_files,
                "kin_status": self._exec_kin_status,
                "web_research": self._exec_web_research,
            }
            fn = dispatch.get(rec.tool, self._exec_search_workspace)
            summary, detail, artifacts = fn(rec.arg)
            rec.summary = summary
            rec.detail = detail
            rec.artifacts = artifacts
            rec.status = "DONE"
        except Exception as exc:
            rec.status = "ERROR"
            rec.summary = f"Skydive tool '{rec.tool}' error: {exc}"
        finally:
            rec.finished_ts = time.time()
            rec.duration_ms = (time.perf_counter() - t0) * 1000.0
            self._notify(rec)

    def submit(self, tool: str, arg: str = "") -> SkydiveTaskRecord:
        with self._lock:
            self._counter += 1
            tid = f"sky_{self._counter}"
            rec = SkydiveTaskRecord(task_id=tid, tool=str(tool), arg=str(arg))
            self._tasks[tid] = rec
            self._order.append(tid)
            if len(self._order) > 40:
                drop = self._order.pop(0)
                self._tasks.pop(drop, None)
                self._futures.pop(drop, None)
            self._notify(rec)
            fut = self._pool.submit(self._run_tool_sync, rec)
            self._futures[tid] = fut
            return rec

    def wait_task(self, task_id: str, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
        fut = self._futures.get(task_id)
        if fut is not None:
            fut.result(timeout=timeout)
        rec = self._tasks.get(task_id)
        return None if rec is None else rec.to_dict()

    def list_tasks(self, limit: int = 12) -> List[Dict[str, Any]]:
        with self._lock:
            ids = self._order[-int(limit) :]
            return [self._tasks[tid].to_dict() for tid in reversed(ids) if tid in self._tasks]

    def recent_findings_context(self, limit: int = 3) -> str:
        done = [t for t in self.list_tasks(limit=12) if t["status"] == "DONE" and t["summary"]]
        lines = []
        for t in done[:limit]:
            lines.append(f"[{t['tool']}({t['arg']})] {t['summary']}\n{t['detail'][:500]}")
        return "\n\n".join(lines)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
