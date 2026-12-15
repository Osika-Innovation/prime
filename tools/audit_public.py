#!/usr/bin/env python3
"""Public Website & Repository Release Gate for PRIME (`_site/` + source tree).

Fails non-zero on ANY secret token, local workstation path, private disclosure reference,
cross-repo circular import, or broken relative HTML link/asset.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "_site"

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai-sk-key", re.compile(r"\bsk-(?:proj|live|test)-[A-Za-z0-9_-]{12,}")),
    ("anthropic-sk-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}")),
    ("github-pat", re.compile(r"\bgh[opusr]_[A-Za-z0-9]{20,}")),
    ("raw-jwt-token", re.compile(r"eyJhbGciOi[A-Za-z0-9._-]+")),
    ("local-workstation-path", re.compile("/" + "Users/[A-Za-z0-9._-]+")),
    ("private-intake-dir", re.compile("research/" + "intake/")),
    ("private-disclosure-doc", re.compile("DISCLOSURE_" + r"CONTEXT\.md")),
)

TEXT_EXTS = {".html", ".md", ".json", ".txt", ".css", ".js", ".svg", ".py", ".lean", ".yml", ".toml"}


def main() -> int:
    if not OUT_DIR.is_dir():
        sys.stderr.write("_site/ does not exist. Run `python3 tools/build_site.py` first.\n")
        return 1

    for req in ("index.html", "search-index.json", "llms.txt", ".nojekyll", "atlases/index.html"):
        if not (OUT_DIR / req).exists():
            sys.stderr.write(f"Missing required build output: _site/{req}\n")
            return 1

    idx = json.loads((OUT_DIR / "search-index.json").read_text(encoding="utf-8"))
    if not isinstance(idx, list) or len(idx) < 6:
        sys.stderr.write("search-index.json has fewer than 6 entries.\n")
        return 1

    failures: list[str] = []
    checked_links = 0

    # 1. Scan generated _site/ for leaks and broken links
    for fp in sorted(OUT_DIR.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in TEXT_EXTS:
            continue
        rel = str(fp.relative_to(OUT_DIR))
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(txt):
                failures.append(f"[LEAK:{label}] _site/{rel}")

        if fp.suffix.lower() == ".html":
            for m in re.finditer(r'\b(?:href|src)="([^"]+)"', txt, re.I):
                ref = m.group(1).strip()
                if not ref or re.match(r"^(https?:|mailto:|data:|#|javascript:)", ref, re.I):
                    continue
                clean_ref = ref.split("#", 1)[0].split("?", 1)[0]
                if not clean_ref:
                    continue
                checked_links += 1
                target = (fp.parent / clean_ref).resolve()
                if not str(target).startswith(str(OUT_DIR.resolve())) or not target.exists():
                    failures.append(f"[BROKEN_REF] _site/{rel} -> {ref!r}")

    # 2. Scan prime/ Python package for forbidden circular cross-repo imports
    for py_fp in sorted((ROOT / "prime").rglob("*.py")):
        rel = str(py_fp.relative_to(ROOT))
        tree = ast.parse(py_fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
            for mod in mods:
                if mod.startswith(("holo.", "twin.", "cad.", "kin.")):
                    failures.append(f"[CIRCULAR_IMPORT] {rel} imports {mod}")

    if failures:
        sys.stderr.write("PRIME public audit FAILED:\n")
        for f in failures:
            sys.stderr.write(f"  {f}\n")
        return 1

    print(f"PRIME public audit PASSED (0 leaks, 0 circular imports, {checked_links} relative links verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
