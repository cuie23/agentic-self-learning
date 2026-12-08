# SPDX-License-Identifier: Apache-2.0
"""The coding agent: one headless session per run, resumed every iteration.

The session works in a workspace outside the run directory. Before each call
the loop rewrites the workspace: the current policy in ``workflow/``, the
brief in ``INSTRUCTIONS.md``, the latest ``FEEDBACK.md`` (and its stills in
``frames/`` under the visual form), and the skill library when the run has
one. The session edits ``workflow/`` and checks it with ``./validate.sh``; the
loop reads it back.

The session may not read the run directory (held-out results live there) or
the task's source. For Claude Code, deny rules in the workspace's
``.claude/settings.json`` hold its file tools to this, and keep them from
rewriting ``validate.sh`` or the settings; ``./validate.sh`` reads the policy
without running any of it (see :mod:`asl.check`). The rules bind those tools
and nothing else. The read-only shell commands Claude Code approves on its
own, and every batch of the policy, run with this process's privileges and
can read whatever it can; only a container or VM around the run holds a
session that tries to look. The Codex backend (:mod:`asl.codex`) states the
same rules in ``AGENTS.md`` and audits the session afterwards.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import CREDENTIAL_VARIABLES, KEY_VARIABLES, Config, api_key_file
from .lifetime import die_with_parent
from .skills import stage_skills

__all__ = ["Agent", "AgentError", "AgentResult", "UsageLimitError", "make_agent", "tools_markdown"]

PROMPTS = Path(__file__).resolve().parent / "prompts"

TOKEN_KEYS = ("input", "cache_creation_input", "cache_read_input", "output")
"""The token counts kept from each ``claude -p`` call's ``usage``, as ``<key>_tokens``."""

FIRST_PROMPT = "Follow INSTRUCTIONS.md in this directory."
RESUME_PROMPT = (
    "The workspace was rewritten for the next round: INSTRUCTIONS.md is new, and so is FEEDBACK.md "
    "when it is there. Follow INSTRUCTIONS.md."
)

MECHANICS = """

# Workspace

Everything you need is in this directory.

- `WORKFLOW_FORMAT.md`: the workflow format.
- `TOOLS.md`: every tool the policy may call, with its arguments and what it returns.
- `FEEDBACK.md`: what the last run did (absent before the first run).{extra}
- `workflow/`: the policy. {action}

{shell}
To retire a script, stop referencing it from `workflow.json`.

{closing}
"""

SHELL_PLAIN = """The only shell command you need is `./validate.sh`. Run it exactly as written,
from this directory, before you finish, and fix every error it reports. Do not
run the simulator, install anything, or edit anything outside `workflow/`."""

SHELL_TRIALS = """You have two shell commands; run them exactly as written, from this directory.

- `./validate.sh` checks the policy. Run it before you finish and fix every error it reports.
- `./try.sh <subgraph> [<subgraph> ...] [--inputs JSON] [--episode N] [--seconds S]` runs the named
  subgraphs of `workflow/` (top-level node names or subgraph names), alone and in that order, in the
  simulator, and prints what happened: the same account `FEEDBACK.md` gives, for that one episode, plus
  the subgraph's exit, any error with its traceback, C3 solve statistics, and what your scripts print.
  Each input comes from `--inputs` (a JSON object, or `@file` in this directory), else from an earlier
  subgraph in the same command. Trials run on trial episodes (`--episode`, by default a new one each
  time), drawn like the training episodes but never one of them, for at most {seconds} of simulated
  time. Use them to get a feel for a controller and find working parameters before the training batch
  runs the whole policy. You have {trials} trials this round; one runs at a time.

Do not run the simulator any other way, install anything, or edit anything outside `workflow/`."""

CLOSING_PLAIN = "When the check is clean, stop and say in a few sentences what you changed and why."
CLOSING_DIAGNOSIS = (
    "When the check is clean, stop and end with two short paragraphs. `Diagnosis:` what you think\n"
    "went wrong in the last run and what needs to change (for a first policy: what you expect to be\n"
    "hard). `Change:` what you changed and why."
)


def tools_markdown(tools_file: Path) -> str:
    """TOOLS.md, written from the tools file the check reads."""
    doc = json.loads(Path(tools_file).read_text())
    preamble = doc.get("preamble") or (
        "The complete list of tools a policy may call. Poses are world frame, metres,\n"
        'as `{"position": {"x","y","z"}, "rotation": {"w","x","y","z"}}`. OBB extents\n'
        "are half-extents. `arm_id` 0 is the arm that does the work."
    )
    lines = ["# Tools", "", preamble, ""]
    for tool in doc["tools"]:
        params = ", ".join(p["name"] + ("" if p.get("required") else "?") for p in tool.get("params") or [])
        lines += [f"## `{tool['name']}({params})`", "", tool["summary"], "", f"Returns: {tool['returns']}.", ""]
    lines.append("An argument marked `?` is optional.")
    return "\n".join(lines) + "\n"


def digest(directory: Path) -> str:
    """A hash of every file under *directory*, to tell whether the agent changed anything."""
    h = hashlib.sha256()
    if Path(directory).is_dir():
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                h.update(str(path.relative_to(directory)).encode())
                h.update(path.read_bytes())
    return h.hexdigest()


def session_env(cfg: Config) -> dict[str, str]:
    """The environment a session starts in: this process's, plus ``agent.env`` with ``$VAR`` expanded.

    Under ``agent.auth: subscription`` (the default) every credential and endpoint variable is
    removed, so the CLI can only use its own login; the key file is not read. Under ``api_key`` the
    key comes from ``agent.env`` or, failing that, the key file, and only into this environment.
    """
    env = {k: v for k, v in os.environ.items() if k not in CREDENTIAL_VARIABLES}
    for key, value in (cfg.agent.env or {}).items():
        env[str(key)] = os.path.expandvars(str(value))
    if cfg.agent.kind == "claude_code" and cfg.agent.auth == "api_key":
        if not any(env.get(k) for k in KEY_VARIABLES):
            env.update(read_api_key(api_key_file(cfg.agent)))
    return env


def read_api_key(path: Path) -> dict[str, str]:
    """``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` from a dotenv file; nothing else in it is read."""
    if not Path(path).is_file():
        raise AgentError(f"agent.auth is api_key but there is no key file at {path}")
    found: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        if sep and key.strip() in KEY_VARIABLES:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if value:
                found[key.strip()] = value
    if not found:
        raise AgentError(f"agent.auth is api_key but {path} sets neither {' nor '.join(KEY_VARIABLES)}")
    return found


class AgentError(RuntimeError):
    """A session call that timed out, ended with no result to read, or reported an error."""


class UsageLimitError(AgentError):
    """The CLI refused the call: the account's usage limit is reached. The run stops and can resume."""


USAGE_LIMIT = re.compile(
    r"usage limit|limit reached|hit your [\w -]{0,30}limit|rate[ _-]?limit|out of (extra )?usage|quota|"
    r"(session|weekly|daily|hourly|\d+-hour) limit|resets? (at |in )?\d|try again (later|at|in)",
    re.IGNORECASE,
)
"""How the CLI words a refusal for an exhausted plan (or a throttled key)."""


def output_text(value: str | bytes | None) -> str:
    """What a process wrote, as text: a timed-out ``subprocess.run`` hands it over as bytes."""
    return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")


@dataclass
class AgentResult:
    summary: str
    usd: float
    turns: int
    changed: bool
    tokens: dict[str, int] | None = None
    """This call's token counts, when the backend reports them."""


class Agent:
    """The workspace, and a resumed Claude Code session over it."""

    def __init__(self, cfg: Config, run_dir: Path) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self._state_path = self.run_dir / "agent_session.json"
        state = json.loads(self._state_path.read_text()) if self._state_path.is_file() else {}
        # One workspace per run directory, and the same one when the run is picked up again.
        root = Path(cfg.workspace_root) if cfg.workspace_root else Path(tempfile.gettempdir())
        tag = hashlib.sha256(str(self.run_dir.resolve()).encode()).hexdigest()[:10]
        self.workspace = Path(state.get("workspace") or root / f"asl-{self.run_dir.name}-{tag}")
        self.session_id: str = state.get("session_id", "")
        self.reported_usd: float = float(state.get("reported_usd", 0.0))
        """The session's cumulative cost as last reported. A resumed ``claude -p``
        reports the whole session's total, so each call costs the difference."""

    # ------------------------------------------------------------ workspace
    def off_limits(self) -> list[Path]:
        """Paths the session may not read."""
        paths = [self.run_dir, Path(self.cfg.task_root), Path(self.cfg.out_root), *self.cfg.off_limits]
        paths.append(api_key_file(self.cfg.agent))  # the API key, in every mode
        if self.cfg.skills.mode == "listed" and self.cfg.skills.path is not None:
            paths.append(Path(self.cfg.skills.path))
        if self.cfg.execution.backend == "drake":
            # The dairlib checkout also holds the reference's LLM prompts (stage and subgoal
            # advice); the controllers' code the agent may read is copied into its workspace.
            try:
                from .drake.server import server_info

                paths.append(Path(server_info(self.cfg.execution.server_record, verify=False)["cwd"]))
            except (OSError, RuntimeError, KeyError):
                pass
        return paths

    def read_only(self) -> list[Path]:
        """Paths the session may read but not change: the staged task material and, for the
        Drake backend, the controllers (their source, their build, the tools that wrap them).
        The policy changes a controller only through the parameter files it passes."""
        paths = [self.workspace / f.name for f in self.cfg.workspace_files]
        if self.cfg.execution.backend == "drake":
            repo = Path(__file__).resolve().parent.parent
            paths += [repo / "asl", repo / "controllers"]
            try:
                from .drake.server import server_info

                info = server_info(self.cfg.execution.server_record, verify=False)
            except (OSError, RuntimeError, KeyError):
                info = None
            if info:
                paths.append(Path(info["cwd"]))
                binary = Path(info["binary"])
                if "execroot" in binary.parts:  # Bazel's output base: Drake, c3 and the build
                    paths.append(Path(*binary.parts[: binary.parts.index("execroot")]))
        return paths

    def check_options(self) -> dict:
        """What ``asl.check`` needs beyond the tools file: forbidden imports, and how to check parameter files."""
        options: dict = {"forbidden_imports": list(self.cfg.forbidden_imports)}
        if self.cfg.execution.backend == "drake":
            from .drake.spec import load_spec

            spec = load_spec(Path(self.cfg.task_root), self.cfg.task)
            defaults = spec.defaults_dir()
            options["params"] = {
                "task": spec.server_task,
                "defaults": str(defaults) if defaults else None,
                "server_record": str(self.cfg.execution.server_record) if self.cfg.execution.server_record else None,
            }
        return options

    def prepare(
        self,
        workflow: Path | None,
        instructions: str,
        feedback: str | None,
        frames: Path | None = None,
    ) -> None:
        ws = self.workspace
        ws.mkdir(parents=True, exist_ok=True)
        target = ws / "workflow"
        if target.exists():
            shutil.rmtree(target)
        if workflow is not None and Path(workflow).is_dir():
            shutil.copytree(workflow, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            target.mkdir()
        if feedback is not None:
            action = "Edit it in place; read `FEEDBACK.md` first."
        elif any(target.iterdir()):
            action = "It holds the policy the check refused: fix it in place."
        else:
            action = "It is empty: write `workflow/workflow.json` and `workflow/scripts/...`."
        tools = json.loads(Path(self.cfg.tools).read_text())
        allowed = {t["name"] for t in tools["tools"]}
        offered = stage_skills(self.cfg.skills.path, self.cfg.skills.mode, allowed, ws)
        extra = ""
        if offered:
            extra += "\n- `SKILLS.md`: skills you may build on" + (
                ", with their source in `skills/`." if self.cfg.skills.mode == "full" else "."
            )
        for item in self.cfg.workspace_files:
            dest = ws / item.name
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink(missing_ok=True)
            if Path(item.path).is_dir():
                shutil.copytree(item.path, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copyfile(item.path, dest)
            extra += f"\n- `{item.name}`: {item.note or 'task material'} (read-only)."
        shutil.rmtree(ws / "frames", ignore_errors=True)
        if feedback is not None and frames is not None and Path(frames).is_dir() and any(Path(frames).iterdir()):
            shutil.copytree(frames, ws / "frames")
            extra += "\n- `frames/`: the stills `FEEDBACK.md` cites. Open them."
        closing = CLOSING_DIAGNOSIS if self.cfg.agent.diagnosis else CLOSING_PLAIN
        (ws / "INSTRUCTIONS.md").write_text(
            instructions.rstrip() + MECHANICS.format(action=action, extra=extra, closing=closing, shell=self._shell())
        )
        shutil.copyfile(PROMPTS / "workflow_format.md", ws / "WORKFLOW_FORMAT.md")
        (ws / "TOOLS.md").write_text(tools_markdown(self.cfg.tools))
        shutil.copyfile(self.cfg.tools, ws / "tools.json")
        if feedback is None:
            (ws / "FEEDBACK.md").unlink(missing_ok=True)
        else:
            (ws / "FEEDBACK.md").write_text(feedback)
        package = Path(__file__).resolve().parent.parent
        validate = ws / "validate.sh"
        validate.write_text(
            "#!/usr/bin/env bash\n"
            f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="{package}${{PYTHONPATH:+:$PYTHONPATH}}" exec "{sys.executable}" '
            # -P: the workspace is not put on the import path, so a file the session writes cannot stand in for a module.
            "-P -m asl.check workflow --tools tools.json --options check.json\n"
        )
        (ws / "check.json").write_text(json.dumps(self.check_options(), indent=2) + "\n")
        validate.chmod(0o755)
        trial = ws / "try.sh"
        trial.unlink(missing_ok=True)
        if self.trials_enabled():
            strip = " ".join(f"-u {name}" for name in CREDENTIAL_VARIABLES)
            trial.write_text(
                "#!/usr/bin/env bash\n"
                f'exec env {strip} PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="{package}" "{sys.executable}" '
                f'-P -m asl.drake.trial --settings "{self.trial_settings_path()}" "$@"\n'
            )
            trial.chmod(0o755)
        deny = [
            f"{tool}({_pattern(p)})" for p in self.off_limits() for tool in ("Read", "Grep", "Glob", "Edit", "Write")
        ]
        # The check and the rules themselves are not the session's to rewrite, nor is the read-only material.
        fixed = [validate, trial, ws / "check.json", ws / ".claude", *self.read_only()]
        deny += [f"{tool}({_pattern(p)})" for p in fixed for tool in ("Edit", "Write")]
        (ws / ".claude").mkdir(exist_ok=True)
        (ws / ".claude" / "settings.json").write_text(json.dumps({"permissions": {"deny": deny}}, indent=2) + "\n")

    # ------------------------------------------------------------ trials
    def trials_enabled(self) -> bool:
        return bool(self.cfg.agent.trials) and self.cfg.execution.backend == "drake"

    def trial_settings_path(self) -> Path:
        """Where ``./try.sh`` reads its settings: the run directory, out of the session's reach."""
        return (self.run_dir / "trial_settings.json").resolve()

    def _shell(self) -> str:
        if not self.trials_enabled():
            return SHELL_PLAIN
        seconds = self.cfg.agent.trial_seconds
        if not seconds:
            from .drake.spec import load_spec

            seconds = load_spec(Path(self.cfg.task_root), self.cfg.task).episode_seconds
        return SHELL_TRIALS.format(trials=self.cfg.agent.trials, seconds=f"{seconds:g} s")

    def _write_trial_settings(self, out_dir: Path) -> None:
        """Point ``./try.sh`` at this round: its budget, and where its trials are kept."""
        if not self.trials_enabled():
            return
        cfg = self.cfg
        settings = {
            "out": str((Path(out_dir) / "trials").resolve()),
            "max_trials": int(cfg.agent.trials),
            "max_seconds": float(cfg.agent.trial_seconds),
            "workflow": str((self.workspace / "workflow").resolve()),
            "tools": str(Path(cfg.tools).resolve()),
            "check_options": self.check_options(),
            "task_root": str(Path(cfg.task_root).resolve()),
            "task": cfg.task,
            "instruction": cfg.instruction,
            "feedback": cfg.feedback.model_dump(mode="json"),
            "server_record": str(cfg.execution.server_record) if cfg.execution.server_record else None,
            "c3_latency": str(cfg.execution.c3_latency),
            "visualize": bool(cfg.execution.visualize),
        }
        self.trial_settings_path().write_text(json.dumps(settings, indent=2) + "\n")

    def _save_state(self, **extra: object) -> None:
        state = {"session_id": self.session_id, "reported_usd": self.reported_usd, "workspace": str(self.workspace)}
        state.update(extra)
        self._state_path.write_text(json.dumps(state, indent=2) + "\n")

    # ------------------------------------------------------------ the call
    def call(self, out_dir: Path) -> AgentResult:
        """One turn of the session over the prepared workspace.

        ``claude -p`` prints only the call's final result, which goes to
        *out_dir* (``stdout.json``); the turn-by-turn transcript stays in
        Claude Code's own session log. Raises :class:`AgentError` when the call
        times out or ends with no result.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        agent = self.cfg.agent
        self._write_trial_settings(out_dir)
        before = digest(self.workspace / "workflow")
        if self.session_id:
            session_args, prompt = ["--resume", self.session_id], RESUME_PROMPT
        else:
            self.session_id = str(uuid.uuid4())
            session_args, prompt = ["--session-id", self.session_id], FIRST_PROMPT
        cmd = [
            claude_binary(agent.claude_binary),
            "-p",
            prompt,
            *session_args,
            "--output-format",
            "json",
            "--max-turns",
            str(int(agent.max_turns)),
            "--allowedTools",
            agent.allowed_tools + (",Bash(./try.sh:*)" if self.trials_enabled() else ""),
        ]
        if agent.model:
            cmd += ["--model", agent.model]
        env = session_env(self.cfg)
        if agent.thinking_tokens:
            env["MAX_THINKING_TOKENS"] = str(int(agent.thinking_tokens))
        try:
            proc = subprocess.run(
                cmd,
                preexec_fn=die_with_parent,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                env=env,
                timeout=agent.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            (out_dir / "stdout.json").write_text(output_text(exc.stdout))
            (out_dir / "stderr.log").write_text(output_text(exc.stderr))
            raise AgentError(f"claude did not finish in {agent.timeout_s:.0f} s; see {out_dir}") from exc
        (out_dir / "stdout.json").write_text(proc.stdout or "")
        (out_dir / "stderr.log").write_text(proc.stderr or "")
        try:
            doc = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        except (json.JSONDecodeError, IndexError):
            doc = {}
        if proc.returncode != 0 and not doc:
            raise AgentError(f"claude exited {proc.returncode}; see {out_dir / 'stderr.log'}")
        total = float(doc.get("total_cost_usd") or 0.0)
        usd = total - self.reported_usd if total >= self.reported_usd else total
        self.reported_usd = total
        self.session_id = str(doc.get("session_id") or self.session_id)
        self._save_state()
        # A call the CLI marks as an error made no turn of the agent's: stop rather than run on.
        # Running out of turns is not one; the agent may still have edited the policy.
        if (doc.get("is_error") or proc.returncode != 0) and doc.get("subtype") != "error_max_turns":
            message = " ".join(str(doc.get("result") or "").split()) or (proc.stderr or "").strip()[-500:]
            if USAGE_LIMIT.search(message) or USAGE_LIMIT.search(proc.stderr or ""):
                raise UsageLimitError(f"the Claude CLI hit a usage limit: {message[:300]}")
            raise AgentError(f"claude reported an error: {message[:300]}; see {out_dir}")
        # ``usage`` is this call's; ``modelUsage`` is the session's running total, like the cost.
        usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else None
        return AgentResult(
            summary=str(doc.get("result") or ""),
            usd=usd,
            turns=int(doc.get("num_turns") or 0),
            changed=digest(self.workspace / "workflow") != before,
            tokens={key: int(usage.get(f"{key}_tokens") or 0) for key in TOKEN_KEYS} if usage else None,
        )

    def archive(self, out_dir: Path) -> None:
        """Keep a copy of what the session was shown and wrote, beside its result."""
        target = Path(out_dir) / "workspace"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            self.workspace, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".claude", "skills", "frames")
        )


def claude_binary(name: str) -> str:
    """The Claude Code CLI: *name* on PATH, else ``~/.local/bin/<name>``, else *name* as given."""
    found = shutil.which(name)
    if found:
        return found
    local = Path.home() / ".local" / "bin" / name
    return str(local) if local.is_file() else name


def _pattern(path: Path) -> str:
    """A permission rule's absolute path: the file itself, or everything under a directory."""
    path = Path(path).resolve()
    return f"//{str(path).lstrip('/')}" + ("" if path.is_file() else "/**")


def make_agent(cfg: Config, run_dir: Path) -> Agent:
    """The session for ``cfg.agent.kind``."""
    if cfg.agent.kind == "codex":
        from .codex import CodexAgent  # noqa: PLC0415

        return CodexAgent(cfg, run_dir)
    return Agent(cfg, run_dir)
