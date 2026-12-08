# SPDX-License-Identifier: Apache-2.0
"""A Drake task: its server task, episode sampler, goal and evaluator.

``<task_root>/<suite>/<variant>.yaml`` (the config's ``task`` names it, as for
RoboSimStudio). The sampler draws each episode's start from its id, so an
episode id means the same start in every run. The evaluator scores the
settled scene: every object within the position and angle tolerance of its
goal pose. The agent never reads this file; it reads the task's brief.

    server_task: block_ramp
    episode_seconds: 45          # simulated time the policy has
    settle_seconds: 1.0          # the scene runs on before it is scored
    record_hz: 100
    seed_salt: 0
    robot_q: [..]                # optional start joint configuration
    objects:
      cube:
        start: {position: [x, y, z], quaternion: [w, x, y, z]}   # omit: the reference's start (the server's)
        jitter: {xy_m: 0.02, yaw_deg: 15}
        mass_scale: [0.85, 1.15]       # uniform, times the model's own mass; omit to keep it
        friction_scale: [0.85, 1.15]   # likewise for its friction
    pose_noise:                  # measurement noise on object poses, one level drawn per episode
      none: null
      low: {position_std: 0.002, orientation_std_deg: 2.0}
      high: {position_std: 0.005, orientation_std_deg: 4.0}
    goal:
      cube:
        position: [x, y, z]      # or "start"
        orientation: start       # or [w, x, y, z]; or choices: [[w,x,y,z], ...]
        yaw_deg: [lo, hi]        # optional world-yaw draw applied to the orientation
        xy_box: [[xlo, xhi], [ylo, yhi]]   # optional: draw the goal's x, y
    tolerance: {position_m: 0.02, angle_rad: 0.1}
    defaults: ../../defaults     # reference parameter files, read as defaults/<file>
    capture: {...}               # see asl.drake.capture
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, Field

__all__ = ["EpisodeDraw", "TaskSpec", "angle_between", "load_spec", "quat_mul", "yaw_quat"]


class Tolerance(BaseModel):
    position_m: float = 0.02
    angle_rad: float = 0.1


class ObjectStart(BaseModel):
    position: list[float]
    quaternion: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])


class Jitter(BaseModel):
    xy_m: float = 0.0
    yaw_deg: float = 0.0


class ObjectSpec(BaseModel):
    start: ObjectStart | None = None
    """``None``: the reference simulation's start, as the server reports it (``initial_objects``)."""
    jitter: Jitter = Field(default_factory=Jitter)
    mass_scale: list[float] | None = None
    friction_scale: list[float] | None = None


class NoiseLevel(BaseModel):
    """Gaussian measurement noise on object poses (dairlib's ObjectPoseNoise::FromStd)."""

    position_std: float = Field(ge=0)
    """Metres, on each of x, y and z."""
    orientation_std_deg: float = Field(ge=0)
    """Degrees, on each of roll, pitch and yaw (a small rotation composed onto the true orientation)."""


class GoalSpec(BaseModel):
    position: list[float] | str = "start"
    orientation: list[float] | str = "start"
    choices: list[list[float]] | None = None
    yaw_deg: list[float] | None = None
    xy_box: list[list[float]] | None = None


class TaskSpec(BaseModel):
    server_task: str
    episode_seconds: float = 45.0
    settle_seconds: float = 1.0
    record_hz: float = 100.0
    seed_salt: int = 0
    robot_q: list[float] | None = None
    objects: dict[str, ObjectSpec]
    goal: dict[str, GoalSpec]
    tolerance: Tolerance = Field(default_factory=Tolerance)
    pose_noise: dict[str, NoiseLevel | None] = Field(default_factory=dict)
    """Measurement noise levels by name (``null``: none), one drawn uniformly per episode. The noise
    is on the object poses the policy reads and C3 starts from, never on the simulation or scoring."""
    object_floor_z: float | None = None
    """An object below this height is lost (it fell off): the episode ends there."""
    defaults: str | None = None
    """The task's reference parameter files, relative to this document (tools read ``defaults/<file>``)."""
    capture: dict[str, Any] = Field(default_factory=dict)
    """Which bodies are entities and which the robot, for the feedback's capture (:mod:`asl.drake.capture`)."""
    name: str = ""
    directory: str = ""

    def defaults_dir(self) -> Path | None:
        return (Path(self.directory) / self.defaults).resolve() if self.defaults else None

    def draw(self, episode_id: int, initial: dict[str, list[float]] | None = None) -> EpisodeDraw:
        """This episode's start, physical parameters and goal.

        *initial* is the reference's start per object (``[qw, qx, qy, qz, x, y, z]``),
        for objects whose start the document leaves out.
        """
        rng = np.random.default_rng([int(episode_id), int(self.seed_salt), 9137])
        starts: dict[str, list[float]] = {}
        mass: dict[str, float] = {}
        friction: dict[str, float] = {}
        for name, obj in self.objects.items():
            if obj.start is not None:
                q = np.asarray(obj.start.quaternion, dtype=float)
                p = np.asarray(obj.start.position, dtype=float).copy()
            elif initial and name in initial:
                q = np.asarray(initial[name][:4], dtype=float)
                p = np.asarray(initial[name][4:], dtype=float).copy()
            else:
                raise ValueError(f"{name} has no start in the task document and none from the server")
            if obj.jitter.xy_m:
                p[:2] += rng.uniform(-obj.jitter.xy_m, obj.jitter.xy_m, size=2)
            if obj.jitter.yaw_deg:
                q = quat_mul(yaw_quat(math.radians(rng.uniform(-obj.jitter.yaw_deg, obj.jitter.yaw_deg))), q)
            starts[name] = [*map(float, q / np.linalg.norm(q)), *map(float, p)]
            if obj.mass_scale:
                mass[name] = float(rng.uniform(*obj.mass_scale))
            if obj.friction_scale:
                friction[name] = float(rng.uniform(*obj.friction_scale))
        goals: dict[str, list[float]] = {}
        for name, g in self.goal.items():
            start = starts[name]
            position = np.asarray(start[4:] if g.position == "start" else g.position, dtype=float).copy()
            if g.xy_box:
                position[0] = rng.uniform(*g.xy_box[0])
                position[1] = rng.uniform(*g.xy_box[1])
            if g.choices:
                q = np.asarray(g.choices[int(rng.integers(len(g.choices)))], dtype=float)
            elif g.orientation == "start":
                q = np.asarray(start[:4], dtype=float)
            else:
                q = np.asarray(g.orientation, dtype=float)
            if g.yaw_deg:
                q = quat_mul(yaw_quat(math.radians(rng.uniform(*g.yaw_deg))), q)
            goals[name] = [*map(float, q / np.linalg.norm(q)), *map(float, position)]
        # Drawn last, so adding noise levels leaves every other draw of an episode as it was.
        noise_level, noise = None, None
        if self.pose_noise:
            names = list(self.pose_noise)
            noise_level = names[int(rng.integers(len(names)))]
            seed = int(rng.integers(2**31))
            level = self.pose_noise[noise_level]
            if level is not None and (level.position_std or level.orientation_std_deg):
                noise = {**level.model_dump(), "seed": seed}
        return EpisodeDraw(episode_id=int(episode_id), objects=starts, mass_scale=mass, friction_scale=friction,
                           goals=goals, robot_q=self.robot_q, pose_noise_level=noise_level, pose_noise=noise)

    def score(self, object_q: dict[str, list[float]], goals: dict[str, list[float]]) -> dict[str, Any]:
        """Per object: position and angle error, and whether both are within tolerance."""
        out: dict[str, Any] = {}
        for name, goal in goals.items():
            q = object_q[name]
            pos = float(np.linalg.norm(np.asarray(q[4:]) - np.asarray(goal[4:])))
            ang = angle_between(q[:4], goal[:4])
            out[name] = {"position_error_m": pos, "angle_error_rad": ang,
                         "ok": pos <= self.tolerance.position_m and ang <= self.tolerance.angle_rad}
        return out


class EpisodeDraw(BaseModel):
    episode_id: int
    objects: dict[str, list[float]]
    mass_scale: dict[str, float]
    friction_scale: dict[str, float]
    goals: dict[str, list[float]]
    robot_q: list[float] | None = None
    pose_noise_level: str | None = None
    """The drawn level's name (``None`` when the task has no levels)."""
    pose_noise: dict[str, Any] | None = None
    """``{position_std, orientation_std_deg, seed}`` for the server, or ``None`` for no noise."""

    def reset_args(self) -> dict[str, Any]:
        args: dict[str, Any] = {"objects": self.objects, "mass_scale": self.mass_scale,
                                "friction_scale": self.friction_scale}
        if self.pose_noise:
            args["pose_noise"] = self.pose_noise
        if self.robot_q is not None:
            args["robot_q"] = self.robot_q
        return args


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of [w, x, y, z] quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def yaw_quat(theta: float) -> np.ndarray:
    return np.array([math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2)])


def angle_between(q1: list[float] | np.ndarray, q2: list[float] | np.ndarray) -> float:
    """2 acos(|<q1, q2>|): the reference's completion metric."""
    a = np.asarray(q1, dtype=float)
    b = np.asarray(q2, dtype=float)
    d = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return 2.0 * math.acos(min(1.0, max(0.0, d)))


def load_spec(task_root: Path, task: str) -> TaskSpec:
    path = Path(task_root) / f"{task}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no Drake task document at {path}")
    spec = TaskSpec.model_validate(yaml.safe_load(path.read_text()))
    spec.name = task
    spec.directory = str(path.parent.resolve())
    return spec
