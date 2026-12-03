# SPDX-License-Identifier: Apache-2.0
"""Keep the controller server on the head of dairlib's ``eric/LLM_C3`` branch.

Before a run, :func:`ensure_current` asks GitHub for the branch head and
compares it with the commit the server was built from
(``controllers/build/server.json``). Under ``auto`` it rebuilds when they
differ (``controllers/build.sh``, incremental after the first build); under
``check`` it only says so. A server built from a local checkout
(``DAIRLIB_DIR=... build.sh``) is left as it is. The server never changes
during a run: this runs before the first iteration.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

__all__ = ["branch_head", "ensure_current"]

CONTROLLERS = Path(__file__).resolve().parents[2] / "controllers"


def branch_head() -> tuple[str, str, str]:
    """``(remote, branch, head commit)``; the commit is empty when GitHub cannot be reached."""
    remote, branch = (CONTROLLERS / "DAIRLIB_BRANCH").read_text().split()[:2]
    try:
        out = subprocess.run(["git", "ls-remote", remote, f"refs/heads/{branch}"], capture_output=True,
                             text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    return remote, branch, (out.split() or [""])[0]


def ensure_current(policy: str, record: Path | None, log: Path) -> str:
    """Bring the server to the branch head (``auto``), or report how it stands; returns a one-line status."""
    if policy == "off":
        return "controllers: update check off"
    path = Path(record) if record else CONTROLLERS / "build" / "server.json"
    info = json.loads(path.read_text()) if path.is_file() else {}
    if str(info.get("source", "")).startswith("local:"):
        return f"controllers: built from a local checkout ({info['source'][6:]}) at {info['dairlib_commit'][:9]}; not updated"
    _, branch, head = branch_head()
    built = str(info.get("dairlib_commit", ""))
    if not head:
        return f"controllers: could not reach GitHub; running the server built from {built[:9] or 'nothing'}"
    if head == built:
        return f"controllers: {branch} @ {head[:9]} (current)"
    if policy == "check" or record:
        return f"controllers: {branch} is at {head[:9]} but the server was built from {built[:9] or 'nothing'}"
    with Path(log).open("w") as handle:
        proc = subprocess.run([str(CONTROLLERS / "build.sh")], stdout=handle, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rebuilding the controller server for {branch} @ {head[:9]} failed; see {log}")
    return f"controllers: rebuilt for {branch} @ {head[:9]} (was {built[:9] or 'unbuilt'})"
