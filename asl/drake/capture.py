# SPDX-License-Identifier: Apache-2.0
"""A Drake episode's tape, written as a ``robosimstudio.capture.v1`` capture.

The server records the plant at a fixed rate (every body's world pose and
twist, the joint vector, the contacts); this module writes that tape in the
format :mod:`asl.feedback.capture` reads, so every feedback condition works on
a Drake batch. A capture "step" is one tape record. A "shape" is a body: each
body's collision geometry counts as one shape, numbered by its body index.

Consecutive spans from the same graph node are merged into one: a
receding-horizon loop calls ``c3.solve`` and ``osc.track`` every few
hundredths of a second, and the feedback reads that loop as one motion of its
node.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .connector import Span

__all__ = ["CaptureConfig", "write_capture"]

SCHEMA = "robosimstudio.capture.v1"


class CaptureConfig(dict):
    """The task's ``capture`` block: which bodies are entities and which are the robot.

    entities: {name: {kind: object|static, body: <body name>, extra_bodies: [<welded body>...], bbox: [x, y, z]}}
    arms:     {name: {models: [<model instance>...], ee_body: <body name>, arm_coords: [...]}}
    surface_z: table height
    """


def _merge(spans: list[Span]) -> list[Span]:
    """Consecutive spans of one node become one; its tools are listed (``c3.solve+osc.track``)."""
    merged: list[Span] = []
    for span in spans:
        last = merged[-1] if merged else None
        if (last is not None and last.node == span.node
                and last.status == "ok" and span.status == "ok" and abs(span.t_start - last.t_end) < 1e-6):
            last.t_end, last.wall_end = span.t_end, span.wall_end
            last.result = span.result or last.result
            last.calls += 1
            tools = set(last.tool.split("+")) | {span.tool}
            last.tool = "+".join(sorted(tools))
            continue
        merged.append(Span(**{**span.__dict__}))
    return merged


def write_capture(tape_dir: Path, episode_dir: Path, *, config: dict[str, Any], spans: list[Span],
                  task: dict[str, Any]) -> dict[str, Any]:
    """Write ``capture.npz``, ``capture_manifest.json``, ``spans.jsonl``, ``events.jsonl``, ``contacts.jsonl``.

    Returns ``{"steps": last step, "record_hz": rate}``.
    """
    tape_dir, episode_dir = Path(tape_dir), Path(episode_dir)
    episode_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((tape_dir / "meta.json").read_text())
    t = np.load(tape_dir / "t.npy")
    q = np.load(tape_dir / "q.npy")
    body_q = np.load(tape_dir / "body_q.npy")
    body_qd = np.load(tape_dir / "body_qd.npy")
    contacts = json.loads((tape_dir / "contacts.json").read_text())
    n = len(t)
    nb = len(meta["bodies"])
    body_q = body_q.reshape(n, nb, 7)
    body_qd = body_qd.reshape(n, nb, 6)
    steps = np.arange(n, dtype=np.int64)
    np.savez_compressed(episode_dir / "capture.npz", step=steps, sim_time=t, wall_time=np.zeros(n),
                        body_q=body_q, body_qd=body_qd, joint_q=q)

    index = {b["name"]: int(b["index"]) for b in meta["bodies"]}
    entities: dict[str, Any] = {}
    for name, e in (config.get("entities") or {}).items():
        body = index[e["body"]]
        shapes = [body] + [index[b] for b in e.get("extra_bodies") or []]
        static = e.get("kind") == "static"
        entities[name] = {
            "kind": e.get("kind", "object"),
            "category": e.get("category", name),
            "asset_type": e.get("asset_type", name),
            "body": -1 if static else body,
            "bodies": [],
            "segment_radius": None,
            "coord_start": -1,
            "shapes": shapes,
            "collision_shapes": shapes,
            "visual_shapes": shapes,
            "static": static,
            "xform_xyzw": [float(v) for v in body_q[0, body]],
            "bbox": e.get("bbox"),
            "features": e.get("features") or {},
        }
    arms: dict[str, Any] = {}
    for arm_id, (name, a) in enumerate((config.get("arms") or {}).items()):
        models = set(a.get("models") or [])
        shapes = [int(b["index"]) for b in meta["bodies"] if b["model"] in models]
        arms[name] = {
            "arm_id": arm_id,
            "role": "work",
            "arm_coords": list(a.get("arm_coords") or []),
            "arm_dofs": list(a.get("arm_coords") or []),
            "gripper_coords": [],
            "gripper_dofs": [],
            "ee_body": index[a["ee_body"]],
            "base_body": shapes[0] if shapes else -1,
            "ee_offset": [0.0, 0.0, 0.0],
            "ee_offset_rot_xyzw": [0.0, 0.0, 0.0, 1.0],
            "approach_axis": [0.0, 0.0, -1.0],
            "close_axis": [1.0, 0.0, 0.0],
            "gripper_span": 0.0,
            "finger_groups": [],
            "finger_shapes": [],
            "shapes": shapes,
        }
    record_hz = 1.0 / float(meta.get("record_every_s", 0.01))
    manifest = {
        "schema": SCHEMA,
        "task": {**task, "control_hz": record_hz},
        "surface_z": float(config.get("surface_z", 0.0)),
        "entities": entities,
        "arms": arms,
        "cloths": {},
        "regions": {},
        "robot_shapes": sorted({s for a in arms.values() for s in a["shapes"]}),
        "segmentation_names": {},
        "position_names": meta.get("position_names", []),
    }
    (episode_dir / "capture_manifest.json").write_text(json.dumps(manifest, indent=1))

    with (episode_dir / "contacts.jsonl").open("w") as f:
        for step, record in enumerate(contacts):
            pairs = [
                {"shape_a": int(p["index_a"]), "shape_b": int(p["index_b"]),
                 "impulse": [float(v) * 1e-3 for v in p["force_on_b"]],
                 "distance": -float(p["depth"]) if p.get("depth") is not None else 0.0}
                for p in record.get("pairs") or [] if p.get("index_a", -1) >= 0 and p.get("index_b", -1) >= 0
            ]
            f.write(json.dumps({"step": step, "pairs": pairs}) + "\n")

    def step_at(time: float, *, end: bool) -> int:
        i = int(np.searchsorted(t, time + 1e-9, side="right")) - 1
        return int(min(max(i, 0), n - 1))

    episode_id = int(task.get("episode_id", 0))
    with (episode_dir / "spans.jsonl").open("w") as f:
        for span_id, span in enumerate(_merge(spans)):
            start = step_at(span.t_start, end=False)
            end = max(start, step_at(span.t_end, end=True))
            f.write(json.dumps({
                "schema": SCHEMA, "span_id": span_id, "episode_id": episode_id, "kind": "tool",
                "tool": span.tool, "node": span.node, "arm_id": 0,
                "start_step": start, "started_at": span.wall_start, "request": span.request,
                "end_step": end, "finished_at": span.wall_end, "status": span.status,
                "result": span.result, "error": span.error, "calls": span.calls,
            }, default=float) + "\n")
    with (episode_dir / "events.jsonl").open("w") as f:
        f.write(json.dumps({"schema": SCHEMA, "event": "episode_start", "step": 0, "sim_time": float(t[0])}) + "\n")
        f.write(json.dumps({"schema": SCHEMA, "event": "episode_end", "step": n - 1, "sim_time": float(t[-1])}) + "\n")
    return {"steps": n - 1, "record_hz": record_hz}
