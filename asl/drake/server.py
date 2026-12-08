# SPDX-License-Identifier: Apache-2.0
"""The controller server: one process per episode, JSON lines on stdin/stdout.

``controllers/build.sh`` builds ``asl_c3_server`` and writes
``controllers/build/server.json`` (where the binary is, the dairlib checkout it
must run from, and its hash). :func:`server_info` reads that record and checks
the binary against the hash, so a rebuilt or altered server is noticed before
a batch runs on it.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

from ..lifetime import die_with_parent

__all__ = ["ControllerServer", "ServerError", "server_info"]

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RECORD = REPO / "controllers" / "build" / "server.json"


class ServerError(RuntimeError):
    """The server reported an error for a call, or stopped answering."""


def server_info(record: str | Path | None = None, *, verify: bool = True) -> dict[str, Any]:
    """The build record (``$ASL_C3_SERVER_RECORD`` or ``controllers/build/server.json``)."""
    path = Path(record or os.environ.get("ASL_C3_SERVER_RECORD") or DEFAULT_RECORD)
    if not path.is_file():
        raise FileNotFoundError(f"no controller server build record at {path}; run controllers/build.sh")
    info = json.loads(path.read_text())
    binary = Path(info["binary"])
    if not binary.is_file():
        raise FileNotFoundError(f"the controller server {binary} is missing; run controllers/build.sh")
    if verify:
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        if digest != info["sha256"]:
            raise RuntimeError(
                f"the controller server {binary} does not match its build record "
                f"(sha256 {digest[:12]} != {info['sha256'][:12]}); rebuild with controllers/build.sh"
            )
    return info


class ControllerServer:
    """One running ``asl_c3_server``; :meth:`call` sends a request and waits for its answer."""

    def __init__(self, task: str, *, info: dict[str, Any] | None = None, log: Path | None = None,
                 timeout_s: float = 300.0, meshcat: bool = False, c3_latency: str = "measured") -> None:
        self.info = info or server_info()
        self.task = task
        self.timeout_s = float(timeout_s)
        self._log = open(log, "w") if log else subprocess.DEVNULL  # noqa: SIM115 - closed in close()
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "4")
        self._proc = subprocess.Popen(
            [self.info["binary"], "--task", task, "--c3-latency", str(c3_latency),
             *(["--meshcat"] if meshcat else [])],
            cwd=self.info["cwd"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            bufsize=1,
            env=env,
            preexec_fn=die_with_parent,
        )
        self._next = 0
        hello = self._read()
        if not hello.get("ok"):
            raise ServerError(f"the controller server did not start: {hello.get('error')}")
        self.meshcat_url: str | None = (hello.get("result") or {}).get("meshcat")
        """The episode's live viewer, when started with ``meshcat``."""

    def _read(self) -> dict[str, Any]:
        line: list[str] = []

        def reader() -> None:
            line.append(self._proc.stdout.readline())

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        thread.join(self.timeout_s)
        if thread.is_alive():
            self.close(kill=True)
            raise ServerError(f"the controller server did not answer within {self.timeout_s:.0f} s")
        if not line or not line[0]:
            code = self._proc.poll()
            raise ServerError(f"the controller server exited (code {code})")
        return json.loads(line[0])

    def call(self, method: str, **args: Any) -> Any:
        self._next += 1
        request = {"id": self._next, "method": method, "args": args}
        try:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ServerError(f"the controller server is gone ({exc})") from exc
        reply = self._read()
        if not reply.get("ok"):
            raise ServerError(str(reply.get("error")))
        return reply.get("result")

    def close(self, *, kill: bool = False) -> None:
        if self._proc.poll() is None:
            if not kill:
                try:
                    self._proc.stdin.write(json.dumps({"id": 0, "method": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
        if self._log is not subprocess.DEVNULL:
            self._log.close()

    def __enter__(self) -> ControllerServer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def validate_params(task: str, kind: str, path: Path, *, info: dict[str, Any] | None = None,
                    timeout_s: float = 120.0) -> str | None:
    """Run the server's own loader on a parameter file; the problem, or ``None`` when it loads.

    The check runs the compiled server (the controllers' own YAML structs and
    a trial solve), never the policy's code.
    """
    info = info or server_info()
    try:
        proc = subprocess.run(
            [info["binary"], "--task", task, "--validate", kind, str(Path(path).resolve())],
            cwd=info["cwd"], capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired:
        return f"checking {path.name} took over {timeout_s:.0f} s"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        return f"the server could not check {path.name}: {proc.stderr.strip()[-300:]}"
    reply = json.loads(lines[-1])
    if reply.get("ok"):
        result = reply.get("result") or {}
        if result.get("finite") is False:
            return f"{path.name} loads, but a trial C3 solve with it returned non-finite values"
        return None
    return str(reply.get("error"))
