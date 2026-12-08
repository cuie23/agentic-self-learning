# SPDX-License-Identifier: Apache-2.0
"""The Drake backend's Python side, without Drake, a server or an agent."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from asl.check import check_workflow, load_tools
from asl.config import load_config
from asl.drake.capture import write_capture
from asl.drake.connector import Span
from asl.drake.spec import TaskSpec, angle_between, load_spec, quat_mul, yaw_quat
from asl.feedback.capture import EpisodeCapture
from asl.feedback.goals import POSE
from asl.runner import build_command
from asl.tasklog import write_log

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


# ------------------------------------------------------------------ the task document
INITIAL = {"block_ramp": {"cube": [1, 0, 0, 0, 0.355, 0.20, 0.011]},
           "jack": {"jack": [0.88047623921714, 0.279848142333121, -0.364705199631, -0.115916895959295,
                             0, 0, 0.04072292788290108]},
           "wuji": {"cube": [1, 0, 0, 0, -0.0029, 0.108, 0.048]}}


@pytest.mark.parametrize("task", ["block_ramp", "jack", "wuji"])
def test_every_example_task_document_loads_and_draws_the_same_episode_twice(task):
    spec = load_spec(EXAMPLES / task / "task", f"{task}/base")
    assert spec.defaults_dir() == REPO / "controllers" / "build" / "tasks" / task / "defaults"
    first, again, other = (spec.draw(ep, initial=INITIAL[task]) for ep in (3, 3, 4))
    assert first == again
    assert first != other
    for q in [*first.objects.values(), *first.goals.values()]:
        assert len(q) == 7 and math.isclose(np.linalg.norm(q[:4]), 1.0, rel_tol=1e-9)


def test_jitter_and_physical_draws_stay_in_their_ranges():
    spec = load_spec(EXAMPLES / "block_ramp" / "task", "block_ramp/base")
    for ep in range(40):
        d = spec.draw(ep, initial=INITIAL["block_ramp"])
        q = d.objects["cube"]
        assert abs(q[4] - 0.355) <= 0.02 + 1e-12 and abs(q[5] - 0.20) <= 0.02 + 1e-12
        assert angle_between(q[:4], [1, 0, 0, 0]) <= math.radians(15) + 1e-9
        assert 0.85 <= d.mass_scale["cube"] <= 1.15 and 0.85 <= d.friction_scale["cube"] <= 1.15
        # The goal keeps the start orientation, on the platform.
        assert d.goals["cube"][:4] == q[:4] and d.goals["cube"][4:] == [0.53, -0.28, 0.178870757]


def test_the_wuji_goal_is_the_start_turned_half_a_turn():
    spec = load_spec(EXAMPLES / "wuji" / "task", "wuji/base")
    d = spec.draw(0, initial=INITIAL["wuji"])
    assert d.goals["cube"][4:] == d.objects["cube"][4:]
    assert math.isclose(angle_between(d.objects["cube"][:4], d.goals["cube"][:4]), math.pi, abs_tol=1e-9)


def test_jack_goals_are_drawn_from_the_choices_with_a_yaw():
    spec = load_spec(EXAMPLES / "jack" / "task", "jack/base")
    choices = [np.asarray(c) for c in spec.goal["jack"].choices]
    for ep in range(10):
        g = spec.draw(ep, initial=INITIAL["jack"]).goals["jack"]
        assert abs(g[4]) <= 0.03 and abs(g[5]) <= 0.03 and math.isclose(g[6], 0.04072292788290108)
        # Some choice, turned about world z, is this goal.
        assert any(min(angle_between(quat_mul(yaw_quat(a), c), g[:4]) for a in np.linspace(0, 2 * math.pi, 3601)) < 0.01
                   for c in choices)


def test_a_start_must_come_from_the_document_or_the_server():
    spec = load_spec(EXAMPLES / "jack" / "task", "jack/base")
    with pytest.raises(ValueError, match="no start"):
        spec.draw(0)


def test_score_uses_the_completion_metric():
    spec = TaskSpec.model_validate({"server_task": "x", "objects": {"o": {"start": {"position": [0, 0, 0]}}},
                                    "goal": {"o": {}}, "tolerance": {"position_m": 0.02, "angle_rad": 0.1}})
    turned = [*yaw_quat(0.05), 0.01, 0, 0]
    s = spec.score({"o": turned}, {"o": [1, 0, 0, 0, 0, 0, 0]})["o"]
    assert s["ok"] and math.isclose(s["angle_error_rad"], 0.05, rel_tol=1e-6)
    s = spec.score({"o": [*yaw_quat(0.2), 0, 0, 0]}, {"o": [1, 0, 0, 0, 0, 0, 0]})["o"]
    assert not s["ok"]


# ------------------------------------------------------------------ the capture
def _tape(tmp_path: Path, n: int = 30) -> Path:
    tape = tmp_path / "tape"
    tape.mkdir()
    bodies = [{"index": 0, "name": "world", "model": "WorldModelInstance", "floating": False},
              {"index": 1, "name": "link", "model": "robot", "floating": False},
              {"index": 2, "name": "tip", "model": "robot", "floating": False},
              {"index": 3, "name": "ground", "model": "ground", "floating": False},
              {"index": 4, "name": "cube", "model": "cube", "floating": True}]
    t = np.arange(n) * 0.01
    body_q = np.zeros((n, 5, 7))
    body_q[:, :, 6] = 1.0
    body_q[:, 4, 0] = np.linspace(0.0, 0.1, n)  # the cube slides 10 cm in x
    q = np.zeros((n, 8))
    q[:, 1] = 1.0
    q[:, 5] = np.linspace(0.0, 0.1, n)
    np.save(tape / "t.npy", t)
    np.save(tape / "q.npy", q)
    np.save(tape / "body_q.npy", body_q.reshape(n, -1))
    np.save(tape / "body_qd.npy", np.zeros((n, 30)))
    contacts = [{"t": float(ti), "pairs": [{"index_a": 3, "index_b": 4, "force_on_b": [0, 0, 1.0], "depth": 1e-4,
                                           "body_a": "ground", "body_b": "cube", "point": [0, 0, 0]}]} for ti in t]
    (tape / "contacts.json").write_text(json.dumps(contacts))
    (tape / "meta.json").write_text(json.dumps({
        "bodies": bodies, "record_every_s": 0.01, "object_q_start": {"cube": 1},
        "position_names": ["j", "cube_qw", "cube_qx", "cube_qy", "cube_qz", "cube_x", "cube_y", "cube_z"]}))
    return tape


def test_a_tape_becomes_a_capture_the_feedback_reads(tmp_path):
    tape = _tape(tmp_path)
    spans = [Span("osc.track", "push_sg.loop", 0.0 + 0.03 * i, 0.03 * (i + 1), 0, 0, {"duration": 0.03}, None, "ok")
             for i in range(5)]
    spans.append(Span("sim.advance", "push_sg.wait", 0.15, 0.25, 0, 0, {"duration": 0.1}, None, "ok"))
    config = {"surface_z": 0.0,
              "entities": {"cube": {"kind": "object", "body": "cube", "bbox": [0.04] * 3},
                           "ground": {"kind": "static", "body": "ground"}},
              "arms": {"robot": {"models": ["robot"], "ee_body": "tip", "arm_coords": [0]}}}
    out = write_capture(tape, tmp_path / "0000", config=config, spans=spans, task={"name": "x", "episode_id": 0})
    assert out["steps"] == 29
    capture = EpisodeCapture(tmp_path / "0000")
    assert [s.metadata["calls"] for s in capture.iter_spans()] == [5, 1]  # the loop's calls merge into one span
    first, last = capture.point(event="episode_start"), capture.point(event="episode_end")
    assert last.arrays["body_q"][4][0] == pytest.approx(0.1)
    assert capture.manifest["entities"]["cube"]["shapes"] == [4]
    assert capture.manifest["arms"]["robot"]["shapes"] == [1, 2]
    assert first.contacts and first.contacts[0]["shape_b"] == 4


# ------------------------------------------------------------------ the pose goal
def test_the_pose_family_grades_and_tracks_a_goal_pose():
    metrics = {"pose/cube": False, "pose/cube/position_error_m": 0.05, "pose/cube/angle_error_rad": 0.3,
               "pose/cube/start_position_error_m": 0.2, "pose/cube/start_angle_error_rad": 0.0,
               "pose/cube/target": [1, 0, 0, 0, 0.1, 0, 0], "tolerance/position_m": 0.02, "tolerance/angle_rad": 0.1}
    goals = POSE.parse(metrics)
    assert len(goals) == 1
    row = POSE.derive(None, goals, None, None, None, metrics)[0]
    assert row.family == "pose" and row.xy_distance_end_m == 0.05 and row.target_at == [0.1, 0, 0]
    tape = np.zeros((3, 1, 7))
    tape[:, 0, 6] = 1.0
    tape[:, 0, 0] = [0.0, 0.09, 0.2]
    manifest = {"entities": {"cube": {"body": 0}}}
    dist, ok = POSE.track(row, manifest, tape)
    assert dist.tolist() == pytest.approx([0.1, 0.01, 0.1])
    assert ok.tolist() == [False, True, False]


# ------------------------------------------------------------------ the check
def _policy(tmp_path: Path, script: str) -> Path:
    wf = tmp_path / "workflow"
    (wf / "scripts").mkdir(parents=True)
    (wf / "workflow.json").write_text(json.dumps({
        "version": 3, "meta": {"name": "t", "description": "t"},
        "nodes": {"s": {"type": "subgraph", "ref": "s_sg"}, "done": {"type": "end", "status": "success"},
                  "abort": {"type": "end", "status": "failure"}},
        "edges": [["START", "s"]],
        "conditional_edges": {"s": {"router_field": "exit", "mapping": {"ok": "done", "failed": "abort"}}},
        "subgraphs": {"s_sg": {"skill": "generated", "inputs": {}, "outputs": {},
                               "nodes": {"a": {"type": "script", "script": "scripts/a.py", "inputs": {}},
                                         "ok": {"type": "noop"}},
                               "edges": [["START", "a"], ["a", "ok"], ["ok", "END"]], "conditional_edges": {},
                               "exit": {"router_field": None, "success_values": ["ok"]}, "on_error": "failed"}}}))
    (wf / "scripts" / "a.py").write_text(script)
    return wf


HEADER = "from typing import TypedDict\nfrom gap import NodeContext\n\nclass Output(TypedDict):\n    t: float\n\n"


def test_forbidden_imports_are_refused(tmp_path):
    tools = EXAMPLES / "block_ramp" / "tools.json"
    wf = _policy(tmp_path, "import pydrake\n" + HEADER + "def run(ctx: NodeContext) -> Output:\n    return {'t': 0.0}\n")
    errors = check_workflow(wf, load_tools(tools), tools_file=tools, options={"forbidden_imports": ["pydrake"]})
    assert any("pydrake" in e for e in errors)
    wf2 = _policy(tmp_path / "b", "import importlib\n" + HEADER + "def run(ctx: NodeContext) -> Output:\n    return {'t': 0.0}\n")
    assert any("importlib" in e for e in check_workflow(wf2, load_tools(tools), tools_file=tools,
                                                          options={"forbidden_imports": ["pydrake"]}))


def test_parameter_paths_must_stay_in_the_policy(tmp_path):
    tools = EXAMPLES / "block_ramp" / "tools.json"
    body = HEADER + ("def run(ctx: NodeContext) -> Output:\n"
                     "    ctx.tool('lcs.make', params='../outside.yaml')\n"
                     "    ctx.tool('osc.track', duration=1.0, params='params/missing.yaml', waypoints=[])\n"
                     "    return {'t': 0.0}\n")
    wf = _policy(tmp_path, body)
    options = {"params": {"task": "block_ramp", "defaults": str(EXAMPLES / "block_ramp" / "defaults")}}
    errors = check_workflow(wf, load_tools(tools), tools_file=tools, options=options)
    assert any("without '..'" in e for e in errors)
    assert any("params/missing.yaml" in e and "not a file" in e for e in errors)


# ------------------------------------------------------------------ the loop's plumbing
def test_the_drake_runner_command(tmp_path):
    cfg = load_config(EXAMPLES / "jack" / "config.yaml")
    cmd = build_command(cfg, tmp_path, "0:2", tmp_path / "out", "train")
    assert cmd[1:3] == ["-m", "asl.drake.bench"]
    assert "--capture-state" in cmd and cmd[cmd.index("--workers") + 1] == "6"
    assert cmd[cmd.index("--task") + 1] == "jack/base"


def test_the_drake_backend_refuses_the_visual_form():
    with pytest.raises(ValueError, match="video"):
        load_config(EXAMPLES / "jack" / "config.yaml", ["feedback.form=[visual]"])


def test_workspace_files_resolve_against_the_config():
    cfg = load_config(EXAMPLES / "wuji" / "config.yaml")
    names = {f.name: Path(f.path) for f in cfg.workspace_files}
    assert names["TASK.md"] == EXAMPLES / "wuji" / "TASK.md"
    assert names["models"] == REPO / "controllers" / "build" / "tasks" / "wuji" / "models"
    assert names["controllers_src"] == REPO / "controllers" / "build" / "source" / "wuji"


def test_staged_files_are_read_only_to_the_agent(tmp_path):
    from asl.agent import Agent

    cfg = load_config(EXAMPLES / "cube_in_tray" / "config.yaml", [f"workspace_root={tmp_path}"])
    cfg.workspace_files = [type(cfg).model_fields["workspace_files"].annotation.__args__[0](
        path=EXAMPLES / "block_ramp" / "TASK.md", note="the task")]
    run = tmp_path / "run"
    run.mkdir()
    agent = Agent(cfg, run)
    agent.prepare(None, "brief", None)
    assert (agent.workspace / "TASK.md").is_file()
    deny = json.loads((agent.workspace / ".claude" / "settings.json").read_text())["permissions"]["deny"]
    assert any(d.startswith("Edit(") and d.endswith("TASK.md)") for d in deny)
    assert "`TASK.md`: the task (read-only)." in (agent.workspace / "INSTRUCTIONS.md").read_text()


def test_the_training_log_reports_metrics_and_the_agents_diagnosis(tmp_path):
    run = tmp_path / "run"
    for k, summary in ((0, ""), (1, "Diagnosis: the push missed the face.\n\nChange: moved the start.")):
        it = run / "iterations" / f"k{k:03d}"
        (it / "train").mkdir(parents=True)
        row = {"episode_id": 0, "success": k == 1, "close_kind": "graph_success", "sim_s": 9.5,
               "metrics": {"pose/cube": k == 1, "pose/cube/position_error_m": 0.3 - 0.29 * k,
                           "pose/cube/angle_error_rad": 0.05, "c3/solves": 40}}
        (it / "train" / "episode_results.jsonl").write_text(json.dumps(row) + "\n")
        if summary:
            (it / "agent" / "round0").mkdir(parents=True)
            (it / "agent" / "round0" / "summary.md").write_text(summary)
    (run / "report.json").write_text(json.dumps({"iterations": [{"k": 0, "eval": {"successes": 0, "n": 2}}, {"k": 1}]}))
    text = write_log(run).read_text()
    assert "## k=0: train 0/1, held-out 0/2" in text
    assert "the push missed the face." in text and "moved the start." in text
    assert (run / "training_log.jsonl").read_text().count("\n") == 2


# ------------------------------------------------------------------ live viewers
def test_live_viewers_register_list_and_expire(tmp_path, monkeypatch):
    from asl.drake import viewers

    monkeypatch.setenv("ASL_VIEWER_DIR", str(tmp_path))
    path = viewers.register({"url": "http://localhost:7000", "task": "jack/base", "batch": "train", "episode": 3})
    (tmp_path / "999999999-1.json").write_text(json.dumps({"pid": 999999999, "url": "x", "episode": 1}))
    live = viewers.live_viewers()
    assert [v["episode"] for v in live] == [3] and live[0]["url"] == "http://localhost:7000"
    assert not (tmp_path / "999999999-1.json").exists()  # a dead process's entry is dropped
    viewers.unregister(path)
    assert viewers.live_viewers() == []


def test_the_watch_page_serves_the_registry(tmp_path, monkeypatch):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from asl.drake import viewers, watch

    monkeypatch.setenv("ASL_VIEWER_DIR", str(tmp_path))
    viewers.register({"url": "http://localhost:7001", "task": "wuji/base", "batch": "eval", "episode": 0})
    server = ThreadingHTTPServer(("localhost", 0), watch._Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://localhost:{server.server_address[1]}"
    try:
        assert "asl-watch" in urllib.request.urlopen(base + "/").read().decode()
        listed = json.loads(urllib.request.urlopen(base + "/viewers.json").read())
        assert [v["task"] for v in listed] == ["wuji/base"]
    finally:
        server.shutdown()


def test_visualize_reaches_the_drake_runner(tmp_path):
    cfg = load_config(EXAMPLES / "jack" / "config.yaml", ["execution.record_replay=true"])
    cmd = build_command(cfg, tmp_path, "0:6", tmp_path / "out", "train")
    assert cmd[cmd.index("--visualize") + 1] == "6" and "--record-replay" in cmd


@pytest.mark.parametrize("task", ["block_ramp", "jack", "wuji"])
def test_the_no_skill_variant_differs_only_in_the_skill(task, tmp_path):
    from asl.agent import Agent

    full = load_config(EXAMPLES / task / "config.yaml")
    base = load_config(EXAMPLES / task / "configs" / "no_skill.yaml", [f"workspace_root={tmp_path}"])
    assert full.skills.mode == "full" and base.skills.mode == "none"
    assert base.name == f"{task}_no_skill"
    same = ("task", "task_root", "instruction", "tools", "train_episodes", "eval_episodes", "workspace_files",
            "forbidden_imports", "agent", "feedback", "loop")
    assert all(getattr(base, k) == getattr(full, k) for k in same)
    assert base.execution.model_dump(exclude={"server_record"}) == full.execution.model_dump(exclude={"server_record"})
    run = tmp_path / "run"
    run.mkdir()
    agent = Agent(base, run)
    agent.prepare(None, "brief", None)
    assert not (agent.workspace / "SKILLS.md").exists() and not (agent.workspace / "skills").exists()


def test_c3_latency_is_measured_by_default_and_reaches_the_server(tmp_path):
    cfg = load_config(EXAMPLES / "block_ramp" / "config.yaml")
    assert cfg.execution.c3_latency == "measured"
    cmd = build_command(cfg, tmp_path, "0:2", tmp_path / "out", "train")
    assert cmd[cmd.index("--c3-latency") + 1] == "measured"
    assert load_config(EXAMPLES / "block_ramp" / "config.yaml", ["execution.c3_latency=0.05"]).execution.c3_latency == "0.05"
    with pytest.raises(ValueError, match="c3_latency"):
        load_config(EXAMPLES / "block_ramp" / "config.yaml", ["execution.c3_latency=sometimes"])


def test_a_c3_loop_merges_into_one_span_per_node():
    from asl.drake.capture import _merge

    spans = []
    t = 0.0
    for _ in range(3):
        spans.append(Span("c3.solve", "push_sg.loop", t, t + 0.02, 0, 0, {}, None, "ok"))
        spans.append(Span("osc.track", "push_sg.loop", t + 0.02, t + 0.03, 0, 0, {}, None, "ok"))
        t += 0.03
    spans.append(Span("osc.track", "push_sg.retreat", t, t + 1.0, 0, 0, {}, None, "ok"))
    merged = _merge(spans)
    assert [(s.tool, s.node, s.calls) for s in merged] == [
        ("c3.solve+osc.track", "push_sg.loop", 6), ("osc.track", "push_sg.retreat", 1)]


def test_each_episode_draws_a_pose_noise_level_without_changing_its_other_draws():
    spec = load_spec(EXAMPLES / "block_ramp" / "task", "block_ramp/base")
    quiet = spec.model_copy(update={"pose_noise": {}})
    initial = {"cube": [1.0, 0.0, 0.0, 0.0, 0.35, 0.2, 0.011]}
    levels = set()
    for ep in range(30):
        draw, plain = spec.draw(ep, initial=initial), quiet.draw(ep, initial=initial)
        assert (draw.objects, draw.goals, draw.mass_scale) == (plain.objects, plain.goals, plain.mass_scale)
        assert draw == spec.draw(ep, initial=initial)  # an episode id means the same noise level and seed
        levels.add(draw.pose_noise_level)
        args = draw.reset_args()
        if draw.pose_noise_level == "none":
            assert draw.pose_noise is None and "pose_noise" not in args
        else:
            assert args["pose_noise"]["position_std"] == {"low": 0.002, "high": 0.005}[draw.pose_noise_level]
            assert isinstance(args["pose_noise"]["seed"], int)
        assert plain.pose_noise_level is None and "pose_noise" not in plain.reset_args()
    assert levels == {"none", "low", "high"}


@pytest.mark.parametrize("task", ["block_ramp", "jack", "wuji"])
def test_no_tool_hands_the_policy_contact_pairs(task):
    tools = {t["name"]: t for t in json.loads((EXAMPLES / task / "tools.json").read_text())["tools"]}
    assert "sim.get_contacts" not in tools
    for name in ("sim.advance", "osc.track", "lcs.make"):
        assert '"contacts"' not in tools[name]["returns"], name
    assert "geometry_a" not in tools["c3.solve"]["returns"]
    assert "candidates" not in tools["scene.describe"]["returns"]
