# SPDX-License-Identifier: Apache-2.0
"""The live episode viewers on this machine: a registry ``asl-watch`` reads.

A visualized episode's controller server runs a Meshcat (Drake's browser
viewer) on a free localhost port. While the episode runs, the batch runner
keeps a small JSON entry for it in ``$ASL_VIEWER_DIR`` (default
``~/.cache/asl/viewers``): its URL, task, batch and episode. The entry goes
when the episode ends; an entry whose process died is ignored.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

__all__ = ["live_viewers", "register", "registry_dir", "unregister"]


def registry_dir() -> Path:
    path = Path(os.environ.get("ASL_VIEWER_DIR") or Path.home() / ".cache" / "asl" / "viewers")
    path.mkdir(parents=True, exist_ok=True)
    return path


def register(entry: dict[str, Any]) -> Path:
    """Record a live viewer; returns the entry's file (pass it to :func:`unregister`)."""
    entry = {**entry, "pid": os.getpid(), "started": time.time()}
    path = registry_dir() / f"{os.getpid()}-{entry.get('episode', 0)}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry))
    tmp.replace(path)
    return path


def unregister(path: Path | None) -> None:
    if path is not None:
        Path(path).unlink(missing_ok=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live_viewers() -> list[dict[str, Any]]:
    """Every registered viewer whose process is still running, oldest first; stale entries are removed."""
    out = []
    for path in registry_dir().glob("*.json"):
        try:
            entry = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not _alive(int(entry.get("pid", -1))):
            path.unlink(missing_ok=True)
            continue
        entry["id"] = path.stem
        out.append(entry)
    return sorted(out, key=lambda e: (e.get("started", 0), e.get("episode", 0)))
