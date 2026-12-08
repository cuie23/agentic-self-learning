# SPDX-License-Identifier: Apache-2.0
import json
import os
import stat

import pytest

from asl.agent import Agent
from asl.config import load_config
from asl.drake.trial import TrialError, build_chain, run_trial

from .conftest import ROOT

FAKE = """#!/usr/bin/env python3
import json, pathlib, sys
log = pathlib.Path(__file__).with_suffix(".calls")
calls = json.loads(log.read_text()) if log.exists() else []
calls.append(sys.argv[1:])
log.write_text(json.dumps(calls))
print(json.dumps({"result": "ok", "total_cost_usd": 0.1, "num_turns": 1, "session_id": "s-1"}))
"""


def _sg(inputs=None, outputs=None, labels=("ok",)):
    return {"skill": "generated", "inputs": inputs or {}, "outputs": outputs or {},
            "nodes": {label: {"type": "noop"} for label in labels}, "edges": [], "conditional_edges": {},
            "exit": {"router_field": None, "success_values": list(labels)}, "on_error": "failed"}


DOC = {
    "version": 3,
    "nodes": {
        "locate": {"type": "subgraph", "ref": "locate_sg"},
        "push": {"type": "subgraph", "ref": "push_sg", "inputs": {"goal": {"$ref": "locate.goal"}, "gain": 2.0}},
        "check": {"type": "subgraph", "ref": "check_sg", "inputs": {"goal": {"$ref": "locate.goal"}}},
        "done": {"type": "end", "status": "success"},
    },
    "subgraphs": {
        "locate_sg": _sg(outputs={"goal": {"$ref": "read.goal"}}),
        "push_sg": _sg(inputs={"goal": "Pose", "gain": "float"}),
        "check_sg": _sg(inputs={"goal": "Pose"}, labels=("ok", "missed")),
    },
}


def test_a_chain_binds_inputs_from_earlier_subgraphs_and_routes_every_exit_on():
    graph = build_chain(DOC, ["locate", "push", "check"], {})
    nodes = graph["nodes"]
    assert nodes["push"]["inputs"] == {"goal": {"$ref": "locate.goal"}, "gain": 2.0}
    assert graph["edges"] == [["START", "locate"]]
    assert graph["conditional_edges"]["locate"]["mapping"] == {"ok": "push", "failed": "error_locate"}
    # The last subgraph's labels end the run at nodes named for them, so the trial can report which.
    assert graph["conditional_edges"]["check"]["mapping"] == {
        "ok": "exit_ok", "missed": "exit_missed", "failed": "error_check"}
    assert nodes["exit_missed"] == {"type": "end", "status": "success"}
    assert nodes["error_push"] == {"type": "end", "status": "failure"}
    assert set(graph["subgraphs"]) == {"locate_sg", "push_sg", "check_sg"}


def test_a_subgraph_alone_takes_its_inputs_from_the_command():
    graph = build_chain(DOC, ["push_sg"], {"goal": {"position": {}}, "gain": 1.0})
    assert graph["nodes"]["push_sg"]["inputs"] == {"goal": {"$ref": "in.goal"}, "gain": {"$ref": "in.gain"}}
    assert set(graph["subgraphs"]) == {"push_sg"}


def test_an_unbound_input_or_unknown_name_is_refused_with_what_to_do():
    with pytest.raises(TrialError, match="--inputs"):
        build_chain(DOC, ["push"], {})
    with pytest.raises(TrialError, match="locate"):
        build_chain(DOC, ["nowhere"], {})
    with pytest.raises(TrialError):
        build_chain(DOC, [], {})


def test_the_same_subgraph_twice_gets_two_nodes():
    graph = build_chain(DOC, ["locate", "push", "push"], {})
    assert graph["conditional_edges"]["push"]["mapping"]["ok"] == "push_2"
    assert graph["nodes"]["push_2"]["inputs"]["goal"] == {"$ref": "locate.goal"}


def test_trials_need_the_drake_backend_and_claude_code():
    with pytest.raises(ValueError, match="trials"):
        load_config(ROOT / "examples" / "cube_in_tray" / "config.yaml", ["agent.trials=3"])
    assert load_config(ROOT / "examples" / "block_ramp" / "config.yaml").agent.trials == 20


def _drake_agent(tmp_path, *extra):
    fake = tmp_path / "claude"
    fake.write_text(FAKE)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    cfg = load_config(ROOT / "examples" / "block_ramp" / "config.yaml", [
        f"agent.claude_binary={fake}", f"workspace_root={tmp_path / 'ws'}", f"out_root={tmp_path / 'out'}", *extra])
    run_dir = tmp_path / "out" / "run"
    run_dir.mkdir(parents=True)
    return Agent(cfg, run_dir), fake


def test_the_session_gets_try_sh_its_budget_and_permission_but_cannot_rewrite_it(tmp_path):
    agent, fake = _drake_agent(tmp_path)
    agent.prepare(None, "write it", None)
    ws = agent.workspace
    script = (ws / "try.sh").read_text()
    assert os.access(ws / "try.sh", os.X_OK)
    assert "-u ANTHROPIC_API_KEY" in script and "asl.drake.trial" in script
    assert str(agent.trial_settings_path()) in script and agent.trial_settings_path().is_relative_to(agent.run_dir)
    text = (ws / "INSTRUCTIONS.md").read_text()
    assert "./try.sh <subgraph>" in text and "20 trials this round" in text
    deny = json.loads((ws / ".claude" / "settings.json").read_text())["permissions"]["deny"]
    assert f"Edit(//{str((ws / 'try.sh').resolve()).lstrip('/')})" in deny
    round_dir = tmp_path / "k000" / "agent" / "round0"
    agent.call(round_dir)
    call = json.loads(fake.with_suffix(".calls").read_text())[0]
    assert call[call.index("--allowedTools") + 1].endswith(",Bash(./try.sh:*)")
    settings = json.loads(agent.trial_settings_path().read_text())
    assert settings["out"] == str((round_dir / "trials").resolve()) and settings["max_trials"] == 20
    assert settings["workflow"] == str((ws / "workflow").resolve())


def test_without_trials_there_is_no_try_sh(tmp_path):
    agent, fake = _drake_agent(tmp_path, "agent.trials=0")
    agent.prepare(None, "write it", None)
    assert not (agent.workspace / "try.sh").exists()
    assert "Do not\nrun the simulator" in (agent.workspace / "INSTRUCTIONS.md").read_text()
    agent.call(tmp_path / "r0")
    call = json.loads(fake.with_suffix(".calls").read_text())[0]
    assert "try.sh" not in call[call.index("--allowedTools") + 1]


def test_a_spent_budget_runs_nothing(tmp_path):
    out = tmp_path / "trials"
    for n in range(2):
        (out / f"{n:03d}").mkdir(parents=True)
    with pytest.raises(TrialError, match="all 2 trials"):
        run_trial({"out": str(out), "max_trials": 2, "workflow": str(tmp_path)}, ["x"], {}, None, None)


def test_encourage_c3_is_a_drake_flag_and_its_configs_turn_it_on():
    for task in ("block_ramp", "jack", "wuji"):
        cfg = load_config(ROOT / "examples" / task / "configs" / "encourage_c3.yaml")
        assert cfg.agent.encourage_c3 and cfg.agent.trials == 20 and cfg.skills.mode == "full"
        assert cfg.name == f"{task}_encourage_c3"
    assert not load_config(ROOT / "examples" / "block_ramp" / "config.yaml").agent.encourage_c3
    with pytest.raises(ValueError, match="encourage_c3"):
        load_config(ROOT / "examples" / "cube_in_tray" / "config.yaml", ["agent.encourage_c3=true"])
