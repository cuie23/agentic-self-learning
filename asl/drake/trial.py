# SPDX-License-Identifier: Apache-2.0
"""``./try.sh``: run part of the policy in Drake while the agent is still writing it.

    ./try.sh <subgraph> [<subgraph> ...] [--inputs JSON] [--episode N] [--seconds S]

The named subgraphs (top-level node names or subgraph names from
``workflow.json``) run in that order, alone, on one trial episode: an episode
drawn by the task's own sampler, with an id outside the training and held-out
sets (:data:`TRIAL_OFFSET` + N). Each subgraph's inputs come from ``--inputs``,
else from its top-level binding when the node it reads ran earlier in the
chain, else from an earlier subgraph's output of the same name. Every exit
of one subgraph goes on to the next; the last one's exit label is reported.

What it prints is the run's own feedback condition rendered for that one
episode (what ``FEEDBACK.md`` would say about it), plus the C3 solve
statistics, the subgraph's exit, the error and traceback if a node raised,
and the tail of what the policy's scripts printed.

The loop writes the settings (``agent.trials``) to the run directory before
each agent round; the agent's file tools may not touch them. A trial is
checked like a batch (:mod:`asl.check`) before any of it runs, runs with no
credentials in its environment, and is kept under the round's ``trials/``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import logging
import os
import re
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

__all__ = ["TRIAL_OFFSET", "build_chain", "main"]

TRIAL_OFFSET = 100_000
"""Trial episode N is episode id TRIAL_OFFSET + N: drawn like any other, never a training or held-out one."""

PRINT_TAIL = 4000


class TrialError(RuntimeError):
    """The request cannot be run; the message says why."""


def _ref_node(value: Any) -> str | None:
    if isinstance(value, dict) and isinstance(value.get("$ref"), str):
        return value["$ref"].split(".", 1)[0]
    return None


def build_chain(doc: dict[str, Any], names: list[str], inputs: dict[str, Any]) -> dict[str, Any]:
    """A workflow that runs the named subgraphs of *doc* in order and nothing else.

    *inputs* become the run's top-level inputs (``in.<name>``).
    """
    subgraphs = doc.get("subgraphs") or {}
    top = doc.get("nodes") or {}
    if not names:
        raise TrialError("name at least one subgraph to run")
    chain: list[tuple[str, str, dict[str, Any]]] = []  # (node id, subgraph, top-level bindings)
    for name in names:
        if name in top and top[name].get("type") == "subgraph":
            node_id, ref, bindings = name, top[name].get("ref"), dict(top[name].get("inputs") or {})
        elif name in subgraphs:
            node_id, ref, bindings = name, name, {}
        else:
            known = sorted({n for n, v in top.items() if v.get("type") == "subgraph"} | set(subgraphs))
            raise TrialError(f"no subgraph or subgraph node {name!r}; there are {known}")
        if ref not in subgraphs:
            raise TrialError(f"node {name!r} refers to subgraph {ref!r}, which workflow.json does not define")
        if any(node_id == c[0] for c in chain):
            node_id = f"{node_id}_{len(chain)}"
        chain.append((node_id, ref, bindings))

    nodes: dict[str, Any] = {}
    edges = [["START", chain[0][0]]]
    conditional: dict[str, Any] = {}
    produced: list[tuple[str, str, set[str]]] = []  # (node id, original name, output names)
    for i, (node_id, ref, bindings) in enumerate(chain):
        sg = subgraphs[ref]
        bound: dict[str, Any] = {}
        for input_name in sg.get("inputs") or {}:
            original = bindings.get(input_name)
            earlier = {orig: nid for nid, orig, _ in produced}
            if input_name in inputs:
                bound[input_name] = {"$ref": f"in.{input_name}"}
            elif original is not None and _ref_node(original) is None:
                bound[input_name] = original  # a literal binding
            elif _ref_node(original) in earlier:
                field = original["$ref"].split(".", 1)[1]
                bound[input_name] = {"$ref": f"{earlier[_ref_node(original)]}.{field}"}
            else:
                source = next((nid for nid, _, outs in reversed(produced) if input_name in outs), None)
                if source is None:
                    raise TrialError(
                        f"input {input_name!r} of {names[i]} is not bound: run the subgraph that produces it "
                        f"first, or pass it with --inputs '{{\"{input_name}\": ...}}'"
                    )
                bound[input_name] = {"$ref": f"{source}.{input_name}"}
        nodes[node_id] = {"type": "subgraph", "ref": ref, **({"inputs": bound} if bound else {})}
        exit_spec = sg.get("exit") or {}
        labels = list(exit_spec.get("success_values") or [])
        on_error = sg.get("on_error")
        mapping: dict[str, str] = {}
        last = i == len(chain) - 1
        for label in labels:
            if last:
                end = f"exit_{label}"
                nodes[end] = {"type": "end", "status": "success"}
                mapping[label] = end
            else:
                mapping[label] = chain[i + 1][0]
        if on_error:
            end = f"error_{node_id}"
            nodes[end] = {"type": "end", "status": "failure"}
            mapping[on_error] = end
        conditional[node_id] = {"router_field": "exit", "mapping": mapping}
        produced.append((node_id, names[i], set((sg.get("outputs") or {}).keys())))

    used = {chain_ref for _, chain_ref, _ in chain}
    return {
        "version": doc.get("version", 3),
        "meta": {"name": "trial", "description": "try.sh: " + " -> ".join(names)},
        "nodes": nodes,
        "edges": edges,
        "conditional_edges": conditional,
        "subgraphs": {name: sg for name, sg in subgraphs.items() if name in used},
    }


class _EndNode(logging.Handler):
    """Catches the end node GaP's executor reports reaching (it logs success, raises failure)."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.node: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if str(record.msg).startswith("Workflow terminated at end node") and record.args:
            self.node = str(record.args[0])


def _ended_at(caught: _EndNode, graph_error: str | None) -> str | None:
    if caught.node:
        return caught.node
    found = re.search(r"end node '([^']+)'", graph_error or "")
    return found.group(1) if found else None


def _c3_lines(row: dict[str, Any]) -> list[str]:
    m = row.get("metrics") or {}
    solves = m.get("c3/solves", 0)
    if not solves:
        return ["C3: not called."]
    line = f"C3: {solves} solve(s), {m.get('c3/non_finite', 0)} non-finite"
    if m.get("c3/latency_mean_s") is not None:
        line += (f"; simulated time per solve (the robot ran on with its previous command meanwhile): "
                 f"mean {m['c3/latency_mean_s'] * 1000:.0f} ms, max {m['c3/latency_max_s'] * 1000:.0f} ms")
    return [line + "."]


def _count(trials_dir: Path) -> int:
    return sum(1 for p in trials_dir.iterdir() if p.is_dir() and p.name.isdigit()) if trials_dir.is_dir() else 0


def run_trial(settings: dict[str, Any], names: list[str], inputs: dict[str, Any], episode: int | None,
              seconds: float | None) -> str:
    """Run one trial; return what to print."""
    from ..check import check_workflow, load_tools
    from ..config import FeedbackConfig
    from ..feedback import render
    from ..feedback.extract import build_packet
    from .bench import run_episode
    from .spec import load_spec

    trials_dir = Path(settings["out"])
    trials_dir.mkdir(parents=True, exist_ok=True)
    limit = int(settings["max_trials"])
    used = _count(trials_dir)
    if used >= limit:
        raise TrialError(f"all {limit} trials of this round are used; the next training batch is the way to test now")
    workflow = Path(settings["workflow"])
    errors = check_workflow(workflow, load_tools(Path(settings["tools"])), tools_file=Path(settings["tools"]),
                            options=settings.get("check_options"))
    if errors:
        raise TrialError("the policy does not pass ./validate.sh, so it cannot run:\n- " + "\n- ".join(errors))
    doc = json.loads((workflow / "workflow.json").read_text())
    graph = build_chain(doc, names, inputs)

    n = used
    trial_dir = trials_dir / f"{n:03d}"
    policy = trial_dir / "policy"
    shutil.copytree(workflow, policy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (policy / "workflow.json").write_text(json.dumps(graph, indent=2) + "\n")
    spec = load_spec(Path(settings["task_root"]), settings["task"])
    cap = float(settings.get("max_seconds") or spec.episode_seconds)
    seconds = min(cap, float(seconds)) if seconds else cap
    episode = n if episode is None else int(episode)
    if episode < 0:
        raise TrialError("--episode must be 0 or more")
    episode_id = TRIAL_OFFSET + episode
    request = {"subgraphs": names, "inputs": inputs, "episode": episode, "seconds": seconds}
    (trial_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n")

    batch = trial_dir / "batch"
    job = {"episode_id": episode_id, "out": str(batch), "task_root": settings["task_root"], "task": settings["task"],
           "graph": str(policy), "instruction": settings.get("instruction", ""), "capture": True,
           "keep_tape": False, "server_record": settings.get("server_record"), "worker": 0,
           "visualize": bool(settings.get("visualize")), "record_replay": False,
           "c3_latency": settings.get("c3_latency", "measured"), "seconds": seconds,
           "inputs": inputs, "viewer_batch": f"trial {n:03d}"}
    printed = io.StringIO()
    caught = _EndNode()
    executor_log = logging.getLogger("gap.runtime.executor")
    executor_log.addHandler(caught)
    level = executor_log.level
    if not executor_log.isEnabledFor(logging.INFO):
        executor_log.setLevel(logging.INFO)
    try:
        with contextlib.redirect_stdout(printed):
            row = run_episode(job)
    finally:
        executor_log.removeHandler(caught)
        executor_log.setLevel(level)
    batch.mkdir(parents=True, exist_ok=True)
    (batch / "episode_results.jsonl").write_text(json.dumps(row, default=str) + "\n")
    (trial_dir / "printed.txt").write_text(printed.getvalue())

    trace_dir = batch / "traces" / f"{episode_id:04d}"
    graph_result = {}
    if (trace_dir / "graph_result.json").is_file():
        graph_result = json.loads((trace_dir / "graph_result.json").read_text())
    end = _ended_at(caught, graph_result.get("graph_error"))
    lines = [f"# Trial {n + 1} of {limit}: {' -> '.join(names)}", "",
             f"Trial episode {episode} (drawn like a training episode; not one of them), "
             f"at most {seconds:g} s of simulated time.", ""]
    if end and end.startswith("exit_"):
        lines.append(f"Exit: {names[-1]} ended with `{end[5:]}`.")
    elif end and end.startswith("error_"):
        lines.append(f"Exit: {end[6:]} took its on_error exit.")
    close = row.get("close_kind")
    lines.append(f"Ended: {close}" + (f" after {row['sim_s']} s simulated" if row.get("sim_s") is not None else "")
                 + (f" ({row['wall_s']:.1f} s wall-clock)" if row.get("wall_s") is not None else "")
                 + ". (The task's goal is judged as in a batch, though a trial runs only part of the policy.)")
    lines += _c3_lines(row)
    if row.get("termination_reason"):
        lines.append(f"Runner error: {row['termination_reason']}")
    if graph_result.get("graph_error"):
        lines += ["", "## Error", "", "```", graph_result["graph_error"], "",
                  graph_result.get("graph_traceback", "")[-2500:].rstrip(), "```"]
    text = printed.getvalue()
    if text.strip():
        tail = text[-PRINT_TAIL:]
        lines += ["", "## What the scripts printed" + (" (the end)" if len(text) > PRINT_TAIL else ""), "",
                  "```", tail.rstrip(), "```"]
    feedback = FeedbackConfig(**settings.get("feedback", {}))
    try:
        packet = build_packet(batch, [row], iteration=0, task=settings["task"],
                              instruction=settings.get("instruction", ""), feedback=feedback)
        account = render(packet, feedback).strip().splitlines()
        if account and account[0].startswith("# "):
            account = account[1:]  # the batch heading ("iteration 0") does not fit a trial
        account = [line.replace("**Train result:", "**Result:") for line in account]
        lines += ["", "## What happened", "", "\n".join(account).strip()]
    except Exception as exc:  # noqa: BLE001 - the trial still reports what it has
        lines += ["", f"(No episode account: {type(exc).__name__}: {exc})"]
    report = "\n".join(lines) + "\n"
    (trial_dir / "report.md").write_text(report)
    return report


def main(argv: list[str] | None = None) -> int:
    from ..config import CREDENTIAL_VARIABLES

    for key in CREDENTIAL_VARIABLES:  # the policy runs here; it gets no credentials
        os.environ.pop(key, None)
    parser = argparse.ArgumentParser(
        prog="./try.sh", description="Run subgraphs of workflow/ alone, in order, on one trial episode.")
    parser.add_argument("subgraphs", nargs="*", help="top-level subgraph node names or subgraph names, in order")
    parser.add_argument("--inputs", default="{}", help="JSON object of subgraph inputs, or @file holding one")
    parser.add_argument("--episode", type=int, default=None,
                        help="which trial episode (0, 1, ...); default: a new one each trial")
    parser.add_argument("--seconds", type=float, default=None, help="cap on simulated seconds (default: the episode's)")
    parser.add_argument("--settings", required=True, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    settings = json.loads(Path(args.settings).read_text())
    if not args.subgraphs:
        doc = json.loads((Path(settings["workflow"]) / "workflow.json").read_text())
        names = [n for n, v in (doc.get("nodes") or {}).items() if v.get("type") == "subgraph"]
        print(f"name the subgraph(s) to run, in order; this policy's subgraph nodes are {names}", file=sys.stderr)
        return 2
    try:
        raw = args.inputs
        if raw.startswith("@"):
            raw = (Path(settings["workflow"]).parent / raw[1:]).read_text()
        inputs = json.loads(raw)
        if not isinstance(inputs, dict):
            raise TrialError("--inputs must be a JSON object")
    except (json.JSONDecodeError, OSError) as exc:
        print(f"--inputs: {exc}", file=sys.stderr)
        return 2
    out = Path(settings["out"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another trial is running; trials run one at a time", file=sys.stderr)
            return 2
        try:
            report = run_trial(settings, args.subgraphs, inputs, args.episode, args.seconds)
        except TrialError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except Exception:  # noqa: BLE001 - say what broke, briefly
            print("the trial could not run:\n" + traceback.format_exc()[-2000:], file=sys.stderr)
            return 1
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
