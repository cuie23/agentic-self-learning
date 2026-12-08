# SPDX-License-Identifier: Apache-2.0
"""Run a GaP policy on a batch of Drake episodes: ``python -m asl.drake.bench``.

The Drake counterpart of RoboSimStudio's ``scripts/bench_run.py``, with the
same batch layout, so the loop and the feedback read either:

    <out>/<name>/episode_results.jsonl   one row per episode (robosimstudio.episode.v1)
    <out>/<name>/<ep:04d>/               the capture (with --capture-state) and server.log
    <out>/<name>/traces/<ep:04d>/        GaP's trace and graph_result.json

Each episode starts its own controller server, draws its start from its id,
runs the graph until it ends or the simulated-time budget is spent, lets the
scene settle, and is scored by the task's evaluator on the settled scene. The
graph's own claim of success counts for nothing.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["main", "run_episode"]


def _episode_ids(spec: str) -> list[int]:
    from asl.runner import episode_ids

    return list(episode_ids(spec))


def _object_track(tape_dir: Path, names: list[str]) -> dict[str, np.ndarray]:
    meta = json.loads((tape_dir / "meta.json").read_text())
    q = np.load(tape_dir / "q.npy")
    position_names = meta["position_names"]
    starts = meta.get("object_q_start") or {}
    out = {}
    for name in names:
        first = int(starts[name]) if name in starts else position_names.index(f"{name}_qw")
        out[name] = q[:, first:first + 7]
    return out


def _metrics(spec: Any, draw: Any, tape_dir: Path, final: dict[str, list[float]], t: np.ndarray) -> dict[str, Any]:
    """The evaluator's metrics: per object, the settled errors and how close the episode came."""
    from .spec import angle_between

    score = spec.score(final, draw.goals)
    metrics: dict[str, Any] = {}
    track = _object_track(tape_dir, list(draw.goals))
    tol = spec.tolerance
    for i, (name, goal) in enumerate(draw.goals.items()):
        s = score[name]
        metrics[f"pose/{name}"] = bool(s["ok"])
        metrics[f"pose/{name}/position_error_m"] = round(s["position_error_m"], 5)
        metrics[f"pose/{name}/angle_error_rad"] = round(s["angle_error_rad"], 5)
        metrics[f"pose/{name}/target"] = [round(float(v), 6) for v in goal]
        poses = track[name]
        pos = np.linalg.norm(poses[:, 4:] - np.asarray(goal[4:]), axis=1)
        ang = np.array([angle_between(p[:4], goal[:4]) for p in poses])
        inside = (pos <= tol.position_m) & (ang <= tol.angle_rad)
        normalized = np.maximum(pos / tol.position_m, ang / tol.angle_rad)
        best = int(np.argmin(normalized))
        metrics[f"pose/{name}/closest_position_error_m"] = round(float(pos[best]), 5)
        metrics[f"pose/{name}/closest_angle_error_rad"] = round(float(ang[best]), 5)
        metrics[f"pose/{name}/closest_at_s"] = round(float(t[best]), 3)
        metrics[f"pose/{name}/start_position_error_m"] = round(float(pos[0]), 5)
        metrics[f"pose/{name}/start_angle_error_rad"] = round(float(ang[0]), 5)
        metrics[f"pose/{name}/first_reached_s"] = round(float(t[np.argmax(inside)]), 3) if inside.any() else None
        metrics[f"pose/{name}/reached_then_lost"] = bool(inside.any() and not s["ok"])
        metrics[f"goal.{i}"] = bool(s["ok"])
    metrics["goal"] = all(s["ok"] for s in score.values())
    metrics["tolerance/position_m"] = tol.position_m
    metrics["tolerance/angle_rad"] = tol.angle_rad
    return metrics


def run_episode(job: dict[str, Any]) -> dict[str, Any]:
    """One episode, in its own process; returns its result row."""
    import gap

    from .connector import DrakeConnector
    from .server import ControllerServer, server_info
    from .spec import load_spec
    from .viewers import register, unregister

    episode_id = int(job["episode_id"])
    out = Path(job["out"])
    ep_dir = out / f"{episode_id:04d}"
    trace_dir = out / "traces" / f"{episode_id:04d}"
    shutil.rmtree(ep_dir, ignore_errors=True)
    shutil.rmtree(trace_dir, ignore_errors=True)
    ep_dir.mkdir(parents=True)
    trace_dir.mkdir(parents=True)
    spec = load_spec(Path(job["task_root"]), job["task"])
    if job.get("seconds"):  # a trial (asl.drake.trial) may run for less than an episode
        spec = spec.model_copy(update={"episode_seconds": min(spec.episode_seconds, float(job["seconds"]))})
    draw = None
    row: dict[str, Any] = {
        "schema": "robosimstudio.episode.v1", "task": job["task"], "scene": spec.server_task,
        "embodiment": spec.server_task, "episode_id": episode_id, "seed": episode_id,
        "instruction": job.get("instruction", ""), "success": False, "reward": 0.0,
        "episode_length": 0, "close_kind": "runner_error", "termination_reason": "",
        "solution": "graph:<path>", "worker": job.get("worker"), "metrics": {},
    }
    w0 = time.time()
    graph_result: dict[str, Any] = {}
    server = None
    viewer = None
    try:
        server = ControllerServer(spec.server_task, info=server_info(job.get("server_record"), verify=False),
                                  log=ep_dir / "server.log", timeout_s=float(job.get("call_timeout_s", 300)),
                                  meshcat=bool(job.get("visualize")), c3_latency=job.get("c3_latency", "measured"))
        # Starts the document leaves out are the reference simulation's own.
        draw = spec.draw(episode_id, initial=server.call("describe").get("initial_objects"))
        row["sampled"] = {"objects": draw.objects, "mass_scale": draw.mass_scale,
                          "friction_scale": draw.friction_scale, "goals": draw.goals,
                          "pose_noise": draw.pose_noise_level, "pose_noise_std": draw.pose_noise}
        reset = draw.reset_args()
        if server.meshcat_url:
            sizes = {name: e.get("bbox") for name, e in (spec.capture.get("entities") or {}).items()}
            reset["goal_markers"] = [{"name": name, "pose": q, "size": sizes.get(name) or [0.04, 0.04, 0.04]}
                                     for name, q in draw.goals.items()]
            reset["record_replay"] = bool(job.get("record_replay"))
            out_dir = Path(job["out"])
            viewer = register({
                "url": server.meshcat_url, "task": job["task"], "batch": job.get("viewer_batch") or out_dir.name,
                "iteration": out_dir.parent.name if out_dir.parent.name.startswith("k") else "",
                "run": str(out_dir.parent.parent.parent.name) if out_dir.parent.name.startswith("k") else "",
                "episode": episode_id,
            })
            (ep_dir / "viewer.txt").write_text(server.meshcat_url + "\n")
        server.call("reset", **reset)
        conn = DrakeConnector(server, spec, draw, policy_dir=Path(job["graph"]), defaults_dir=spec.defaults_dir())
        result = gap.execute(str(Path(job["graph"]).resolve()), conn, skills=[], trace_dir=str(trace_dir),
                             checkpoints="off", inputs=job.get("inputs") or None)
        if conn.lost:
            close_kind = "object_lost"
        elif conn.time_up:
            close_kind = "truncated"
        elif result.error is not None:
            close_kind = "graph_error"
        elif result.exit_status == "success":
            close_kind = "graph_success"
        else:
            close_kind = "graph_failure"
        graph_result = {"graph_result": {"exit_status": result.exit_status, "close_kind": close_kind,
                                         "still_running_at_episode_end": conn.time_up}}
        if result.error is not None:
            graph_result["graph_error"] = f"{type(result.error).__name__}: {result.error}"
            graph_result["graph_traceback"] = "".join(traceback.format_exception(result.error))[-4000:]
        # The scene runs on with the last command before it is scored (not after an object fell off).
        if not conn.lost:
            server.call("sim.advance", duration=float(spec.settle_seconds))
        state = server.call("sim.get_state", true_state=True)  # scored on the scene, not the measurement
        final = {name: obj["q"] for name, obj in state["objects"].items()}
        tape = ep_dir / "tape"
        dump: dict[str, Any] = {"dir": str(tape)}
        if server.meshcat_url and job.get("record_replay"):
            dump["replay"] = str(ep_dir / "replay.html")
        server.call("tape.dump", **dump)
        t = np.load(tape / "t.npy")
        metrics = _metrics(spec, draw, tape, final, t)
        metrics["c3/solves"] = conn.recorder.calls.get("c3.solve", 0)
        metrics["c3/non_finite"] = conn.recorder.c3_failures
        latencies = [s.t_end - s.t_start for s in conn.recorder.spans if s.tool == "c3.solve"]
        if latencies:
            metrics["c3/latency_mean_s"] = round(float(np.mean(latencies)), 4)
            metrics["c3/latency_max_s"] = round(float(np.max(latencies)), 4)
        metrics["tools/calls"] = sum(conn.recorder.calls.values())
        success = bool(metrics["goal"])
        steps = len(t) - 1
        if job.get("capture"):
            from .capture import write_capture

            write_capture(tape, ep_dir, config=spec.capture, spans=conn.recorder.spans, task={
                "name": job["task"], "scene": spec.server_task, "embodiment": spec.server_task,
                "gripper": "", "instruction": job.get("instruction", ""), "episode_id": episode_id,
                "seed": episode_id, "sampled": row.get("sampled", {}),
            })
        if not job.get("keep_tape"):
            shutil.rmtree(tape, ignore_errors=True)
        row.update(success=success, reward=1.0 if success else 0.0, episode_length=steps, close_kind=close_kind,
                   metrics=metrics, sim_s=round(float(t[-1]), 3), captured_steps=steps + 1 if job.get("capture") else 0)
        graph_result["steps"] = steps
    except Exception as exc:  # noqa: BLE001 - one episode's failure is its row, not the batch's
        row["termination_reason"] = f"{type(exc).__name__}: {exc}"[:1000]
        graph_result.setdefault("graph_error", row["termination_reason"])
        graph_result.setdefault("graph_traceback", traceback.format_exc()[-4000:])
    finally:
        unregister(viewer)
        if server is not None:
            server.close()
    row["wall_s"] = round(time.time() - w0, 3)
    (trace_dir / "graph_result.json").write_text(json.dumps(graph_result, indent=2, default=str))
    _flatten_trace(trace_dir)
    return row


def _flatten_trace(trace_dir: Path) -> None:
    """GaP writes its trace in a run subdirectory; the feedback reads ``traces/<ep>/dag_trace.json``."""
    if (trace_dir / "dag_trace.json").is_file():
        return
    found = sorted(trace_dir.rglob("dag_trace.json"))
    if found:
        src = found[0].parent
        for item in src.iterdir():
            dest = trace_dir / item.name
            if not dest.exists():
                shutil.move(str(item), str(dest))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task-root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--instruction", default="")
    ap.add_argument("--capture-state", action="store_true")
    ap.add_argument("--keep-tape", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--server-record", default=None)
    ap.add_argument("--c3-latency", default="measured",
                    help="simulated time a C3 solve takes: measured (its wall-clock time), off, or seconds")
    ap.add_argument("--visualize", type=int, default=0,
                    help="draw this many episodes (the lowest ids) live in Meshcat; watch them with asl-watch")
    ap.add_argument("--record-replay", action="store_true",
                    help="save each visualized episode as <episode>/replay.html")
    args = ap.parse_args(argv)

    from .server import server_info

    server_info(args.server_record)  # checks the binary against its build record before anything runs
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    results = out / "episode_results.jsonl"
    results.unlink(missing_ok=True)
    ids = _episode_ids(args.episodes)
    jobs = [{"episode_id": ep, "out": str(out), "task_root": args.task_root, "task": args.task,
             "graph": args.graph, "instruction": args.instruction, "capture": args.capture_state,
             "keep_tape": args.keep_tape, "server_record": args.server_record, "worker": i % max(1, args.workers),
             "visualize": i < args.visualize, "record_replay": args.record_replay, "c3_latency": args.c3_latency}
            for i, ep in enumerate(ids)]
    rows: list[dict[str, Any]] = []
    workers = max(1, min(args.workers, len(jobs)))
    from ..lifetime import die_with_parent

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=die_with_parent) as pool:
        futures = {pool.submit(run_episode, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001 - a dead worker is that episode's failure
                row = {"schema": "robosimstudio.episode.v1", "task": args.task, "episode_id": job["episode_id"],
                       "success": False, "reward": 0.0, "episode_length": 0, "close_kind": "runner_error",
                       "termination_reason": f"{type(exc).__name__}: {exc}", "metrics": {}}
            rows.append(row)
            with results.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            print(f"[drake] episode {row['episode_id']}: success={row['success']} "
                  f"close={row['close_kind']} steps={row['episode_length']} wall={row.get('wall_s')}", flush=True)
    ok = sum(1 for r in rows if r.get("success"))
    print(f"[drake] {ok}/{len(rows)} episodes succeeded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
