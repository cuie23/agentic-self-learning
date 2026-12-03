# SPDX-License-Identifier: Apache-2.0
"""Child processes that do not outlive the run.

Ctrl+C reaches every process in the terminal's group, but a run killed any
other way would leave its batch runner, the runner's workers, the controller
servers and the agent's CLI call running (the last one still using the
account). On Linux each of them asks the kernel for SIGTERM when its parent
dies; elsewhere this does nothing.
"""

from __future__ import annotations

import ctypes
import signal
import sys

__all__ = ["die_with_parent"]

_PR_SET_PDEATHSIG = 1


def die_with_parent() -> None:
    """Call in a child (``preexec_fn``, a pool initializer): SIGTERM when the parent exits."""
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except OSError:
        pass
