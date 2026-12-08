# SPDX-License-Identifier: Apache-2.0
"""The GaP connector for a Drake episode: its tools, over one controller server.

Every tool is a thin wrapper: arguments are checked and parameter-file paths
resolved here, and the server does the work. The controllers are the
server's compiled code; a policy reaches them only through these tools and
changes them only through the parameter files it passes.

Parameter files are named relative to the policy directory
(``params/c3.yaml``), or as ``defaults/<file>`` for the task's reference
files. A path that leaves either directory is refused.

The tools that advance the simulation (``osc.track``, ``sim.advance``) are
recorded as spans with the graph node that called them, for the feedback. The
episode has a simulated-time budget: a call is cut at the budget, and every
call after it raises :class:`EpisodeTimeUp`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gap_core.tools import ToolRegistry

from .server import ControllerServer
from .spec import EpisodeDraw, TaskSpec

__all__ = ["DrakeConnector", "EpisodeTimeUp", "ObjectLost", "Span"]


class EpisodeTimeUp(RuntimeError):
    """The episode's simulated time is spent."""


class ObjectLost(RuntimeError):
    """An object fell below the task's floor: the episode is over."""


@dataclass
class Span:
    tool: str
    node: str
    t_start: float
    t_end: float
    wall_start: float
    wall_end: float
    request: dict[str, Any]
    result: dict[str, Any] | None
    status: str
    error: str | None = None
    calls: int = 1


@dataclass
class Recorder:
    spans: list[Span] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    c3_failures: int = 0


def _node(ctx: Any) -> str:
    return str(getattr(ctx, "_node_id", None) or "")


def _brief(result: Any) -> dict[str, Any] | None:
    """What a span keeps of a stepping tool's result: where things ended up."""
    if not isinstance(result, dict):
        return None
    keep = {k: result[k] for k in ("t", "objects", "end_effector", "fingertips", "joints") if k in result}
    return keep or None


class DrakeConnector:
    """``tool_registry`` for ``gap.execute``; no observation stream (every read is a tool)."""

    def __init__(self, server: ControllerServer, spec: TaskSpec, draw: EpisodeDraw, *,
                 policy_dir: Path, defaults_dir: Path | None) -> None:
        self.server = server
        self.spec = spec
        self.draw = draw
        self.policy_dir = Path(policy_dir).resolve()
        self.defaults_dir = Path(defaults_dir).resolve() if defaults_dir else None
        self.recorder = Recorder()
        self.time_up = False
        self.lost: str | None = None
        self._lock = threading.Lock()
        self.tool_registry = ToolRegistry()
        self._register()

    # ------------------------------------------------------------------ plumbing
    def _call(self, method: str, **args: Any) -> Any:
        with self._lock:
            return self.server.call(method, **args)

    def _count(self, name: str) -> None:
        self.recorder.calls[name] = self.recorder.calls.get(name, 0) + 1

    def params_path(self, path: str | None, what: str) -> str:
        """An absolute path for a parameter file the policy names."""
        if not isinstance(path, str) or not path:
            raise ValueError(f"{what} must name a parameter file, e.g. 'params/c3.yaml' or 'defaults/c3.yaml'")
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"{what} {path!r}: name it relative to the policy directory, without '..'")
        if rel.parts[0] == "defaults":
            if self.defaults_dir is None:
                raise ValueError("this task has no default parameter files")
            base, rest = self.defaults_dir, Path(*rel.parts[1:]) if len(rel.parts) > 1 else Path()
        else:
            base, rest = self.policy_dir, rel
        full = (base / rest).resolve()
        if not full.is_relative_to(base) or not full.is_file():
            raise ValueError(f"{what} {path!r} is not a file in the policy (or defaults/)")
        return str(full)

    def remaining(self) -> float:
        return max(0.0, self.spec.episode_seconds - self._now())

    def _now(self) -> float:
        return float(self._call("sim.get_state").get("t", 0.0))

    def _step(self, ctx: Any, tool: str, method: str, duration: float, request: dict[str, Any],
              **args: Any) -> dict[str, Any]:
        """A call that advances the simulation, cut at the episode budget, recorded as a span."""
        if self.time_up:
            raise EpisodeTimeUp(f"the episode's {self.spec.episode_seconds:.0f} s of simulated time are spent")
        if self.lost:
            raise ObjectLost(f"{self.lost} fell off; the episode is over")
        if not (duration >= 0):
            raise ValueError("duration must be a non-negative number of seconds")
        t0 = self._now()
        left = self.spec.episode_seconds - t0
        cut = duration > left
        w0 = time.time()
        span = Span(tool=tool, node=_node(ctx), t_start=t0, t_end=t0, wall_start=w0, wall_end=w0,
                    request=request, result=None, status="ok")
        try:
            result = self._call(method, duration=min(duration, max(0.0, left)), **args)
        except Exception as exc:
            span.status, span.error = "error", str(exc)
            span.t_end, span.wall_end = self._now(), time.time()
            self.recorder.spans.append(span)
            raise
        span.t_end, span.wall_end = float(result.get("t", t0)), time.time()
        span.result = _brief(result)
        self.recorder.spans.append(span)
        floor = self.spec.object_floor_z
        if floor is not None:
            for name, obj in (result.get("objects") or {}).items():
                if obj["q"][6] < floor:
                    self.lost = name
                    raise ObjectLost(f"{name} fell below z = {floor} m (it fell off); the episode is over")
        if cut:
            self.time_up = True
            raise EpisodeTimeUp(f"the episode's {self.spec.episode_seconds:.0f} s of simulated time are spent")
        return result

    def _timed(self, ctx: Any, tool: str, request: dict[str, Any], call: Any) -> dict[str, Any]:
        """A call that may advance the simulation by an amount it decides (a C3 solve's latency)."""
        if self.time_up:
            raise EpisodeTimeUp(f"the episode's {self.spec.episode_seconds:.0f} s of simulated time are spent")
        if self.lost:
            raise ObjectLost(f"{self.lost} fell off; the episode is over")
        t0, w0 = self._now(), time.time()
        result = call()
        t1 = float(result.get("t", t0))
        if t1 > t0:
            self.recorder.spans.append(Span(tool=tool, node=_node(ctx), t_start=t0, t_end=t1, wall_start=w0,
                                            wall_end=time.time(), request=request, result=None, status="ok"))
        if t1 >= self.spec.episode_seconds:
            self.time_up = True
        return result

    # ------------------------------------------------------------------ tools
    def _register(self) -> None:
        reg = self.tool_registry.register_callable

        def sim_get_state(ctx: Any) -> dict:
            self._count("sim.get_state")
            state = self._call("sim.get_state")
            state["time_remaining_s"] = max(0.0, self.spec.episode_seconds - float(state["t"]))
            return state

        def sim_get_object_pose(ctx: Any, object: str = "") -> dict:  # noqa: A002 - the tool's own name
            self._count("sim.get_object_pose")
            objects = self._call("sim.get_state")["objects"]
            name = object or next(iter(objects))
            if name not in objects:
                raise ValueError(f"no object {name!r}; objects: {sorted(objects)}")
            return objects[name]

        def sim_advance(ctx: Any, duration: float = 0.0) -> dict:
            self._count("sim.advance")
            return self._step(ctx, "sim.advance", "sim.advance", float(duration), {"duration": duration})

        def task_get_goal(ctx: Any) -> dict:
            self._count("task.get_goal")
            objects = {}
            for name, q in self.draw.goals.items():
                objects[name] = {
                    "q": q,
                    "pose": {"position": dict(zip("xyz", q[4:], strict=True)),
                             "rotation": dict(zip("wxyz", q[:4], strict=True))},
                }
            return {"objects": objects,
                    "tolerance": self.spec.tolerance.model_dump(),
                    "time_limit_s": self.spec.episode_seconds}

        def scene_describe(ctx: Any) -> dict:
            self._count("scene.describe")
            return self._call("describe")

        def scene_signed_distance(ctx: Any, point: Any = None, joints: Any = None) -> dict:
            self._count("scene.signed_distance")
            if point is None and joints is None:
                raise ValueError("scene.signed_distance needs point (or, for the hand, joints)")
            args = {"point": point} if point is not None else {"joints": joints}
            return {"distances": self._call("scene.signed_distance", **args)}

        def lcs_make(ctx: Any, params: str = "", phase: str = "pose", state: Any = None) -> dict:
            self._count("lcs.make")
            args: dict[str, Any] = {"params": self.params_path(params, "params"), "phase": phase}
            if state is not None:
                args["state"] = state
            return self._call("lcs.make", **args)

        def c3_solve(ctx: Any, lcs_id: str = "", params: str = "", target: Any = None,
                     controller: str | None = None, constraints: Any = None,
                     return_plan: bool = False) -> dict:
            self._count("c3.solve")
            if not lcs_id or target is None:
                raise ValueError("c3.solve needs lcs_id (from lcs.make) and target")
            args: dict[str, Any] = {"lcs_id": lcs_id, "params": self.params_path(params, "params"),
                                    "target": target, "return_plan": bool(return_plan)}
            if controller:
                args["controller"] = self.params_path(controller, "controller")
            if constraints is not None:
                args["constraints"] = constraints
            # The solve takes simulated time (execution.c3_latency): the robot runs on meanwhile.
            result = self._timed(ctx, "c3.solve", {"lcs_id": lcs_id}, lambda: self._call("c3.solve", **args))
            if not result.get("finite", True):
                self.recorder.c3_failures += 1
            return result

        def osc_track(ctx: Any, duration: float = 0.0, params: str | None = None,
                      plan_id: str | None = None, waypoints: Any = None) -> dict:
            self._count("osc.track")
            args: dict[str, Any] = {}
            if params:
                args["params"] = self.params_path(params, "params")
            if plan_id:
                args["plan_id"] = plan_id
            elif waypoints is not None:
                args["waypoints"] = waypoints
            else:
                raise ValueError("osc.track needs plan_id (from c3.solve) or waypoints")
            request = {k: v for k, v in (("duration", duration), ("plan_id", plan_id),
                                          ("waypoints", waypoints)) if v is not None}
            return self._step(ctx, "osc.track", "osc.track", float(duration), request, **args)

        tools = [
            ("sim.get_state", sim_get_state, "The simulation state: time, q and v (Drake order), objects, actor, planning state."),
            ("sim.get_object_pose", sim_get_object_pose, "One object's pose and velocity."),
            ("sim.advance", sim_advance, "Run the simulation on with the current OSC target."),
            ("task.get_goal", task_get_goal, "This episode's goal pose per object and the tolerance."),
            ("scene.describe", scene_describe, "Names: state, planning state, contact group names and sizes."),
            ("scene.signed_distance", scene_signed_distance, "Signed distance from a point to each body."),
            ("lcs.make", lcs_make, "Linearize the contact dynamics about the current state (LCSFactory)."),
            ("c3.solve", c3_solve, "Solve C3 on an LCS toward a target; returns a plan for osc.track."),
            ("osc.track", osc_track, "Track a C3 plan or waypoints with the OSC for a duration."),
        ]
        for name, fn, summary in tools:
            reg(name, fn, summary=summary, tags=("drake",), requires_ctx=True)
