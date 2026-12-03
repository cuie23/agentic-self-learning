"""Receding-horizon C3 toward one target: lcs.make -> c3.solve -> osc.track, repeated.

Inputs
    target      {"objects": {name: pose or [qw,qx,qy,qz,x,y,z]}, plus the task's
                robot target if wanted ("end_effector", "fingertips" or "joints")}
    params      the C3 options file (e.g. "defaults/c3_options.yaml")
    osc_params  the OSC file ("" keeps the controller's current one)
    controller  the C3 controller file ("" for the task's defaults)
    duration    simulated seconds this node may spend
    replan_dt   simulated seconds of each plan to execute before replanning
    tolerance_m, tolerance_rad   when the objects count as there
    stall_s, stall_progress      give up after stall_s seconds with less than
                                 stall_progress of improvement in the error
    max_failures                 consecutive non-finite solves before giving up

Output: {"exit": "reached" | "stalled" | "timeout" | "solver_failed",
         "position_error_m", "angle_error_rad", "t", "solves"}
Route on "exit" (a router, or raise on the exits that should fail the stage).
"""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    exit: str
    position_error_m: float
    angle_error_rad: float
    t: float
    solves: int


def _q(pose):
    if isinstance(pose, dict):
        r, p = pose["rotation"], pose["position"]
        return [r["w"], r["x"], r["y"], r["z"], p["x"], p["y"], p["z"]]
    return list(pose)


def _errors(state, target):
    worst_pos = worst_ang = 0.0
    for name, goal in target["objects"].items():
        q, g = state["objects"][name]["q"], _q(goal)
        worst_pos = max(worst_pos, math.dist(q[4:], g[4:]))
        dot = abs(sum(a * b for a, b in zip(q[:4], g[:4], strict=True))) / (
            math.sqrt(sum(a * a for a in q[:4])) * math.sqrt(sum(b * b for b in g[:4])))
        worst_ang = max(worst_ang, 2 * math.acos(min(1.0, dot)))
    return worst_pos, worst_ang


def run(ctx: NodeContext, target: dict, params: str, osc_params: str = "", controller: str = "",
        duration: float = 5.0, replan_dt: float = 0.05, tolerance_m: float = 0.02,
        tolerance_rad: float = 0.1, stall_s: float = 1.5, stall_progress: float = 0.003,
        max_failures: int = 3) -> Output:
    state = ctx.tool("sim.get_state")
    t_end = state["t"] + duration
    best = float("inf")
    best_t = state["t"]
    failures = solves = 0
    pos, ang = _errors(state, target)
    exit_ = "timeout"
    while state["t"] < t_end - 1e-9:
        if pos <= tolerance_m and ang <= tolerance_rad:
            exit_ = "reached"
            break
        # A combined error in "tolerances", so position and angle both count.
        score = max(pos / tolerance_m, ang / tolerance_rad)
        if score < best - stall_progress / tolerance_m:
            best, best_t = score, state["t"]
        elif state["t"] - best_t > stall_s:
            exit_ = "stalled"
            break
        lcs = ctx.tool("lcs.make", params=params)
        solve_args = {"lcs_id": lcs["lcs_id"], "params": params, "target": target}
        if controller:
            solve_args["controller"] = controller
        plan = ctx.tool("c3.solve", **solve_args)
        solves += 1
        if plan["plan_id"] is None:
            failures += 1
            if failures >= max_failures:
                exit_ = "solver_failed"
                break
            # Hold the last command for one interval and try again from the new state.
            state = ctx.tool("sim.advance", duration=min(replan_dt, t_end - state["t"]))
            continue
        failures = 0
        step = min(replan_dt, t_end - state["t"])
        if osc_params:
            state = ctx.tool("osc.track", plan_id=plan["plan_id"], duration=step, params=osc_params)
        else:
            state = ctx.tool("osc.track", plan_id=plan["plan_id"], duration=step)
        pos, ang = _errors(state, target)
    return {"exit": exit_, "position_error_m": pos, "angle_error_rad": ang, "t": state["t"], "solves": solves}
