#!/usr/bin/env python3
"""Zero-duplication bridge to the shared Grand Temporal Pincer Hub (`hub.py`).

Enforces ONE canonical coordination database across PRIME, KIN, Replicator, and Karma
when co-located in a multi-repo workspace (`PRIME_HUB_SCRIPT` or `../replicator/tools/hub.py`),
while degrading cleanly with an informative message for standalone external contributors.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def resolve_hub_script() -> Path | None:
    env_script = os.environ.get("PRIME_HUB_SCRIPT")
    if env_script and Path(env_script).is_file():
        return Path(env_script).resolve()
    sibling_script = Path(__file__).resolve().parents[2] / "replicator" / "tools" / "hub.py"
    if sibling_script.is_file():
        return sibling_script
    return None


def main() -> int:
    hub = resolve_hub_script()
    if hub is None:
        sys.stderr.write(
            "Standalone PRIME checkout detected (no local sibling ../replicator/tools/hub.py).\n"
            "External contributors do not need the internal multi-agent Hub; run `pytest` directly.\n"
        )
        return 0
    res = subprocess.run([sys.executable, str(hub), *sys.argv[1:]], check=False)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
