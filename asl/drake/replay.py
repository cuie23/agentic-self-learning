# SPDX-License-Identifier: Apache-2.0
"""``asl-replay``: play recorded Wuji episodes back in one Meshcat, after the fact.

    uv run --with drake asl-replay outputs/wuji/<timestamp>             # the delivered iterate's held-out episodes
    uv run --with drake asl-replay outputs/wuji/<timestamp>/iterations/k003/train
    uv run --with drake asl-replay outputs/rollout/wuji --episode 22    # one episode of an asl-rollout batch
    uv run --with drake asl-replay <episode dir> --html replay.html     # also save a standalone page

Every Drake episode leaves a ``capture.npz`` (the plant's positions at 100 Hz,
see :mod:`asl.drake.capture`). This rebuilds the plant in pydrake from the
same models the controller server loads, plays the episode as a Meshcat
animation (scrub and change speed under Animations in Meshcat's control panel),
and draws the goal pose (a translucent green box and an x/y/z triad) and the
cube's path. With several episodes, the "Next episode" and "Previous episode"
buttons in the control panel switch between them.

One Meshcat on one port (7000 by default) that stays up until Ctrl-C, so a
single SSH forward (``-L 7000:127.0.0.1:7000``) is all a remote machine needs.
pydrake is not a dependency of this package: run it with ``uv run --with drake``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# Wuji's camera, from controllers/src/wuji_task.cc (CameraView): eye, target.
CAMERA = ((0.10, 0.24, 0.15), (0.0, 0.10, 0.04))


@dataclass
class Episode:
    path: Path
    episode_id: int
    sim_time: np.ndarray  # (n,)
    joint_q: np.ndarray  # (n, 27): the twenty hand joints, then the cube's qw qx qy qz x y z
    body_q: np.ndarray  # (n, bodies, 7): x y z qx qy qz qw
    goal: list[float] | None  # qw qx qy qz x y z
    cube_size: list[float]
    result: dict[str, Any]

    def summary(self) -> str:
        r = self.result
        if not r:
            return f"episode {self.episode_id}: {self.sim_time[-1]:.1f} s (no result recorded)"
        m = r.get("metrics") or {}
        parts = [f"episode {self.episode_id}: {'SUCCESS' if r.get('success') else 'failed'}",
                 f"{self.sim_time[-1]:.1f} s"]
        if r.get("close_kind"):
            parts.append(f"ended by {r['close_kind']}")
        if "pose/cube/position_error_m" in m:
            parts.append(f"final error {m['pose/cube/position_error_m'] * 100:.1f} cm / "
                         f"{np.degrees(m['pose/cube/angle_error_rad']):.0f} deg")
        if m.get("pose/cube/closest_angle_error_rad") is not None:
            parts.append(f"closest {m['pose/cube/closest_position_error_m'] * 100:.1f} cm / "
                         f"{np.degrees(m['pose/cube/closest_angle_error_rad']):.0f} deg "
                         f"at {m.get('pose/cube/closest_at_s')} s")
        return ", ".join(parts)


def find_episodes(path: Path) -> list[Path]:
    """Episode directories under ``path``: an episode, a batch, an iteration, or a run (its delivered iterate)."""
    path = path.resolve()
    if (path / "capture.npz").exists():
        return [path]
    report = path / "report.json"
    if report.exists():  # a run: the delivered iterate's training batch (held-out batches are not captured)
        k = json.loads(report.read_text()).get("best_by_train")
        if k is None:
            raise SystemExit(f"{report} names no delivered iterate yet; give an iteration or batch directory")
        path = path / "iterations" / f"k{int(k):03d}" / "train"
        print(f"delivered iterate k{int(k):03d}, training episodes: {path}")
    found = sorted({p.parent for p in path.rglob("capture.npz")}, key=lambda p: (str(p.parent), p.name))
    if not found:
        raise SystemExit(f"no capture.npz under {path}: is it a Drake episode, batch, iteration or run directory?")
    return found


def _result(episode_dir: Path, episode_id: int) -> dict[str, Any]:
    results = episode_dir.parent / "episode_results.jsonl"
    if not results.exists():
        return {}
    for line in results.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if int(row.get("episode_id", -1)) == episode_id:
                return row
    return {}


def load_episode(episode_dir: Path) -> Episode:
    data = np.load(episode_dir / "capture.npz")
    manifest = json.loads((episode_dir / "capture_manifest.json").read_text())
    task = manifest.get("task") or {}
    if task.get("scene") != "wuji":
        raise SystemExit(f"{episode_dir} is a {task.get('scene')!r} episode; asl-replay draws Wuji episodes only")
    episode_id = int(task.get("episode_id", int(episode_dir.name) if episode_dir.name.isdigit() else 0))
    goals = (task.get("sampled") or {}).get("goals") or {}
    cube = (manifest.get("entities") or {}).get("cube") or {}
    return Episode(path=episode_dir, episode_id=episode_id, sim_time=data["sim_time"], joint_q=data["joint_q"],
                   body_q=data["body_q"], goal=goals.get("cube"), cube_size=cube.get("bbox") or [0.04] * 3,
                   result=_result(episode_dir, episode_id))


def dairlib_dir(explicit: Path | None) -> Path:
    """The dairlib checkout the controller server was built in: it holds the hand's visual meshes."""
    if explicit:
        return explicit
    record = REPO / "controllers" / "build" / "server.json"
    if record.exists():
        cwd = json.loads(record.read_text()).get("cwd")
        if cwd and Path(cwd).is_dir():
            return Path(cwd)
    return REPO / "controllers" / ".dairlib"


class Viewer:
    """The hand and cube in a Meshcat, rebuilt as the server builds them, with recordings to play."""

    def __init__(self, dairlib: Path, port: int, mount_pose: np.ndarray):
        from pydrake.common.eigen_geometry import Quaternion
        from pydrake.geometry import Meshcat, MeshcatParams, MeshcatVisualizer, MeshcatVisualizerParams, Role
        from pydrake.math import RigidTransform
        from pydrake.multibody.parsing import Parser
        from pydrake.multibody.plant import AddMultibodyPlantSceneGraph
        from pydrake.systems.framework import DiagramBuilder

        urdf = dairlib / "examples/wuji/urdf/wuji/urdf/right.urdf"
        sdf = dairlib / "examples/wuji/urdf/cube/cube.sdf"
        for f in (urdf, sdf):
            if not f.exists():
                raise SystemExit(f"{f} is missing: build the controllers (controllers/build.sh) or pass --dairlib")
        self.meshcat = Meshcat(MeshcatParams(port=port))
        builder = DiagramBuilder()
        self.plant, scene_graph = AddMultibodyPlantSceneGraph(builder, 0.0)
        hand = Parser(self.plant).AddModels(str(urdf))[0]
        Parser(self.plant).AddModels(str(sdf))
        # The server welds the mount where the hand's calibration puts it; the capture recorded that pose.
        mount = self.plant.get_body(self.plant.GetBodyIndices(hand)[0])
        x, y, z, qx, qy, qz, qw = mount_pose
        self.plant.WeldFrames(self.plant.world_frame(), mount.body_frame(),
                              RigidTransform(Quaternion(qw, qx, qy, qz), [x, y, z]))
        self.plant.Finalize()
        self.visualizer = MeshcatVisualizer.AddToBuilder(
            builder, scene_graph, self.meshcat, MeshcatVisualizerParams(role=Role.kIllustration))
        self.diagram = builder.Build()
        self.context = self.diagram.CreateDefaultContext()
        self.plant_context = self.plant.GetMyContextFromRoot(self.context)
        self.meshcat.SetCameraPose(np.array(CAMERA[0]), np.array(CAMERA[1]))
        self._RigidTransform, self._Quaternion = RigidTransform, Quaternion

    def show(self, ep: Episode, speed: float) -> None:
        from pydrake.geometry import Box, Rgba

        if ep.joint_q.shape[1] != self.plant.num_positions():
            raise SystemExit(f"{ep.path}: {ep.joint_q.shape[1]} positions recorded, the plant has {self.plant.num_positions()}")
        self.meshcat.Delete("goal")
        if ep.goal:
            qw, qx, qy, qz, x, y, z = ep.goal
            size = np.array(ep.cube_size, dtype=float)
            self.meshcat.SetObject("goal/box", Box(*size), Rgba(0.1, 0.8, 0.2, 0.3))
            length, width = 0.75 * size.max(), 0.03 * size.max()
            for axis, color in enumerate((Rgba(1, 0, 0, 0.8), Rgba(0, 1, 0, 0.8), Rgba(0, 0, 1, 0.8))):
                dims, offset = np.full(3, width), np.zeros(3)
                dims[axis], offset[axis] = length, length / 2
                self.meshcat.SetObject(f"goal/axis_{'xyz'[axis]}", Box(*dims), color)
                self.meshcat.SetTransform(f"goal/axis_{'xyz'[axis]}", self._RigidTransform(offset))
            self.meshcat.SetTransform("goal", self._RigidTransform(self._Quaternion(qw, qx, qy, qz), [x, y, z]))
        self.meshcat.SetLine("cube_path", ep.joint_q[:, 24:27].T.copy(), 2.0, Rgba(0.9, 0.5, 0.1, 1.0))

        # One recorded frame per sample; Meshcat interpolates at its own frame rate.
        self.visualizer.DeleteRecording()
        self.visualizer.StartRecording(set_transforms_while_recording=False)
        t0 = float(ep.sim_time[0])
        for t, q in zip(ep.sim_time, ep.joint_q, strict=True):
            self.context.SetTime((float(t) - t0) / speed)
            self.plant.SetPositions(self.plant_context, q)
            self.diagram.ForcedPublish(self.context)
        self.visualizer.StopRecording()
        self.visualizer.PublishRecording()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asl-replay", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="an episode, batch, iteration or run directory")
    parser.add_argument("--episode", type=int, action="append", default=[], help="only these episode ids (repeatable)")
    parser.add_argument("--port", type=int, default=7000, help="Meshcat's port (default 7000)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed relative to simulated time")
    parser.add_argument("--html", type=Path, default=None,
                        help="save the first episode as a standalone page, then exit (with several, one page each: <stem>_<id>.html)")
    parser.add_argument("--dairlib", type=Path, default=None, help="the dairlib checkout holding the Wuji models")
    args = parser.parse_args(argv)
    try:
        import pydrake  # noqa: F401
    except ImportError:
        print("asl-replay needs pydrake: run it as `uv run --with drake asl-replay ...`", file=sys.stderr)
        return 2

    dirs = find_episodes(args.path)
    episodes = [load_episode(d) for d in dirs]
    if args.episode:
        episodes = [e for e in episodes if e.episode_id in set(args.episode)]
        if not episodes:
            raise SystemExit(f"none of episodes {args.episode} under {args.path}")
    viewer = Viewer(dairlib_dir(args.dairlib), args.port, episodes[0].body_q[0, 1])  # body 1: the hand's mount, the first body after the world

    if args.html:
        for ep in episodes:
            out = args.html if len(episodes) == 1 else args.html.with_name(f"{args.html.stem}_{ep.episode_id}.html")
            viewer.show(ep, args.speed)
            out.write_text(viewer.meshcat.StaticHtml())
            print(f"{ep.summary()}\n  -> {out}")
        return 0

    for ep in episodes:
        print(f"  {ep.summary()}")
    print(f"\nMeshcat: {viewer.meshcat.web_url()}   (remote: ssh -N -L {args.port}:127.0.0.1:{args.port} ...)")
    print("Play/scrub under Animations in the control panel. Ctrl-C to stop.", flush=True)
    if len(episodes) > 1:
        viewer.meshcat.AddButton("Next episode")
        viewer.meshcat.AddButton("Previous episode")
    i, clicks = 0, {"Next episode": 0, "Previous episode": 0}
    viewer.show(episodes[i], args.speed)
    print(f"showing {episodes[i].summary()}", flush=True)
    try:
        while True:
            time.sleep(0.1)
            if len(episodes) < 2:
                continue
            step = 0
            for name, delta in (("Next episode", 1), ("Previous episode", -1)):
                n = viewer.meshcat.GetButtonClicks(name)
                step += delta * (n - clicks[name])
                clicks[name] = n
            if step:
                i = (i + step) % len(episodes)
                viewer.show(episodes[i], args.speed)
                print(f"showing {episodes[i].summary()}", flush=True)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
