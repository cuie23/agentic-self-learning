# SPDX-License-Identifier: Apache-2.0
"""One run, as one YAML document.

Relative paths in the document are read against the document's own directory,
so an example's config can name its task root and tool file beside it. A
document may name a ``base`` document, which it overlays key by key; paths in
each document are read against that document's directory.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

__all__ = [
    "AgentConfig",
    "WorkspaceFile",
    "Config",
    "ExecutionConfig",
    "FeedbackConfig",
    "LoopConfig",
    "SkillsConfig",
    "load_config",
]

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"

CREDENTIAL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
)
"""Environment that would send Claude Code anywhere but the CLI's own login: removed from every
subscription session and from every simulation batch."""
KEY_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
"""What ``auth: api_key`` reads from the key file, and nothing else in it."""


class AgentConfig(BaseModel):
    """The coding agent: one headless session, resumed across iterations."""

    kind: Literal["claude_code", "codex"] = "claude_code"
    """``claude_code`` runs ``claude -p``; ``codex`` runs ``codex exec``. Both work in the same workspace."""
    model: str = ""
    """Empty means Claude Opus 5.5 for ``claude_code`` and the CLI's own default for ``codex``."""
    max_turns: int = 80
    """``claude_code`` only."""
    thinking_tokens: int = 0
    """``claude_code`` only: ``MAX_THINKING_TOKENS`` for the session; 0 leaves the CLI's default."""
    reasoning_effort: str = ""
    """``codex`` only: ``model_reasoning_effort`` (``low``, ``medium``, ``high``, ``xhigh``); empty leaves the CLI's."""
    auth: Literal["subscription", "api_key"] = "subscription"
    """``claude_code`` only. ``subscription`` (the default): the CLI's own login (a Claude plan's usage
    limits); the session starts with every API-key and endpoint variable removed, the key file is never
    read, and ``env`` may not set them. ``api_key``: bill an API key, loaded from ``api_key_file`` (or
    given in ``env``) for the session only. Simulation batches never see either."""
    api_key_file: Path | None = None
    """``auth: api_key`` only: a dotenv file holding ``ANTHROPIC_API_KEY`` (or ``ANTHROPIC_AUTH_TOKEN``);
    defaults to ``.env`` at the repository root. Off limits to the agent's file tools in every mode."""
    env: dict[str, str] = Field(default_factory=dict)
    """Extra environment for the session, ``$VAR`` expanded when it starts and recorded unexpanded.
    With ``auth: api_key``, for example an Anthropic-compatible endpoint: ``ANTHROPIC_BASE_URL`` and
    ``ANTHROPIC_AUTH_TOKEN: $MY_KEY``."""
    claude_binary: str = "claude"
    """Found on PATH, else in ~/.local/bin (where the Claude Code installer puts it)."""
    codex_binary: str = "codex"
    codex_sandbox: Literal["read-only", "workspace-write", "danger-full-access"] = "workspace-write"
    """``codex`` only: the session's sandbox. ``workspace-write`` limits writes, not reads; see docs/guide/agents.md."""
    allowed_tools: str = "Read,Edit,Write,Grep,Glob,Bash(./validate.sh:*)"
    """``claude_code`` only: what the session may use. File work needs no shell; the one command is the validator.
    Claude Code also runs read-only shell commands (``ls``, ``cat``, ``grep``, ...) without asking."""
    timeout_s: float = 7200.0
    trials: int = Field(default=0, ge=0)
    """Drake backend, ``claude_code`` only: how many times per round the session may run part of its
    policy in the simulator with ``./try.sh`` (named subgraphs, alone, on a trial episode that is
    neither a training nor a held-out one) before the training batch. 0 offers no ``./try.sh``.
    Each trial is kept under the round's ``trials/``."""
    trial_seconds: float = Field(default=0.0, ge=0.0)
    """Cap on one trial's simulated seconds; 0 means the task's episode length."""
    encourage_c3: bool = False
    """Drake backend only: add a paragraph to every round's brief asking the agent to plan the
    contact-rich part of the task with C3 (``lcs.make`` and ``c3.solve``) instead of the OSC alone
    (``asl/prompts/encourage_c3.md``)."""
    diagnosis: bool = False
    """End each round's summary with ``Diagnosis:`` (what the agent thinks went wrong and must change)
    and ``Change:`` (what it changed), for the training log (``asl-log``)."""

    @model_validator(mode="after")
    def _subscription_sets_no_key(self) -> AgentConfig:
        if self.auth == "subscription":
            named = sorted(set(self.env) & set(CREDENTIAL_VARIABLES))
            if named:
                raise ValueError(
                    f"agent.env sets {named}, which would bypass the CLI's subscription login; "
                    "set agent.auth: api_key to use an API key or another endpoint"
                )
        return self

    @model_validator(mode="after")
    def _default_model(self) -> AgentConfig:
        if not self.model and self.kind == "claude_code":
            self.model = DEFAULT_CLAUDE_MODEL
        return self


class FeedbackConfig(BaseModel):
    """What the agent reads after each training batch: one feedback condition.

    The default is the condition the paper found most useful. ``form`` is what
    simulation feedback the agent gets beyond the outcome (always shown:
    success, steps, how each episode ended, the error the graph raised):
    ``visual`` stills, ``state`` numbers, ``relations`` predicates; ``[]`` is
    the outcome only. ``spatial`` is how space is written: ``positions`` (world
    xyz of whole objects), ``frames`` (+ orientations and object-own axes),
    ``parts`` (+ the assets' declared parts). ``granularity`` is when: once
    per ``episode``, per ``motion`` (every tool call that stepped the
    simulation) or per ``semantic`` step (each node of the agent's workflow,
    under its own names). See docs/guide/feedback.md.
    """

    form: list[Literal["visual", "state", "relations"]] = Field(default_factory=lambda: ["state", "relations"])
    spatial: Literal["positions", "frames", "parts"] = "parts"
    granularity: Literal["episode", "motion", "semantic"] = "semantic"
    max_episodes: int = 6
    """Episodes rendered in full: one per distinct way the batch failed, then one success."""
    max_frames: int = 16
    """``visual`` only: stills per batch, across all cameras, spent around the first failure."""
    cameras: list[str] = Field(default_factory=list)
    """``visual`` only: cameras the stills come from; empty picks a scene camera and a wrist camera."""

    @field_validator("form")
    @classmethod
    def _unique_forms(cls, v: list[str]) -> list[str]:
        return [f for f in ("visual", "state", "relations") if f in set(v)]


class SkillsConfig(BaseModel):
    """A library of skills in the Agent Skills format the agent may build on.

    ``path`` holds ``skills/<name>/SKILL.md`` (for example a clone of
    open-robot-skills). A skill is offered only when every tool its scripts
    call is in the task's tools file. ``listed`` gives the agent each skill's
    name, description and tools without its source; ``full`` also copies each
    skill into the workspace as ``skills/<name>/``. See docs/guide/skills.md.
    """

    path: Path | None = None
    mode: Literal["none", "listed", "full"] = "none"

    @model_validator(mode="after")
    def _needs_a_path(self) -> SkillsConfig:
        if self.mode != "none" and self.path is None:
            raise ValueError(f"skills.mode {self.mode!r} needs skills.path")
        return self


class LoopConfig(BaseModel):
    iterations: int = 4
    """Policies scored on train, counting the first one the agent writes."""
    eval_every: int = 2
    """Score the held-out episodes every this many iterations, and always at the first and the last."""
    perfect_streak: int = 2
    """Stop after this many train batches in a row with every episode a success."""
    max_usd: float = 15.0
    """Stop before an iteration once the agent has cost this much. A Codex session reports no dollars."""
    fix_rounds: int = 2
    """Times a rejected policy goes back to the agent with the errors before the round gives up."""


class ExecutionConfig(BaseModel):
    """How the graph is run: by RoboSimStudio, or in Drake with the C3 controllers (:mod:`asl.drake`)."""

    backend: Literal["robosimstudio", "drake"] = "robosimstudio"
    """``drake``: the task root holds Drake task documents and the controller server runs each episode."""
    workers: int = 4
    """``drake`` only: episodes run in parallel, one server process each."""
    server_record: Path | None = None
    """``drake`` only: the controller server's build record; defaults to ``controllers/build/server.json``."""
    c3_latency: str = "measured"
    """``drake`` only: how long a C3 solve takes in simulated time. ``measured`` (the default, as
    dairlib's controller runs on the robot): the linearization's and the solve's wall-clock time,
    during which the simulation runs on with the previous target, and plans are timed with the
    filtered solve time (and, with ``use_predicted_x0_c3``, start from the predicted state).
    ``off``: the simulation waits for every solve. A number: that many seconds per solve
    (reproducible across machines)."""
    @field_validator("c3_latency", mode="before")
    @classmethod
    def _seconds_as_text(cls, v: object) -> object:
        """``c3_latency: 0.05`` in YAML (or ``--set``) reads as a number."""
        return str(v) if isinstance(v, int | float) and not isinstance(v, bool) else v

    visualize: int = 0
    """``drake`` only: draw this many episodes of every batch (the lowest ids) live in Meshcat,
    Drake's browser viewer, with the goal pose marked; ``asl-watch`` shows them side by side."""
    record_replay: bool = False
    """``drake`` only: save each visualized episode as ``<episode>/replay.html``, a standalone page
    to scrub through afterwards (a few MB each)."""
    controllers_update: Literal["auto", "check", "off"] = "auto"
    """``drake`` only, before a run: ``auto`` rebuilds the server when dairlib's branch head has moved since
    it was built; ``check`` only reports it; ``off`` does neither. A server built from a local checkout is
    never rebuilt."""
    device: str = "cuda:0"
    gpu: int | None = None
    """Sets CUDA_VISIBLE_DEVICES for the runner; ``None`` leaves it alone."""
    perception: str = "oracle"
    motion: str = "osc"
    settle_steps: int = 60
    """Control steps the simulation keeps running after the graph finishes, so the evaluator scores a settled scene."""
    max_steps: int = 0
    """Control steps per episode; 0 is the task's own budget."""
    renderer: str = "tiled"
    """Camera renderer for recorded video (``asl-rollout``, and training batches under the visual form)."""
    bus_timeout: float = 900.0
    timeout_s: float = 3600.0
    """Wall-clock limit for one batch of episodes."""


class WorkspaceFile(BaseModel):
    """One file or directory staged into the workspace (``as`` names it there; default: its own name)."""

    path: Path
    as_: str | None = Field(default=None, alias="as")
    note: str = ""

    model_config = {"populate_by_name": True}

    @property
    def name(self) -> str:
        return self.as_ or Path(self.path).name


REPO_ROOT = Path(__file__).resolve().parent.parent


def api_key_file(agent: AgentConfig) -> Path:
    """The key file: ``agent.api_key_file``, else the repository's ``.env``."""
    return Path(agent.api_key_file) if agent.api_key_file else REPO_ROOT / ".env"


class Config(BaseModel):
    name: str
    task: str
    """``suite/variant`` of the task document."""
    task_root: Path
    instruction: str
    train_episodes: str = "0:6"
    eval_episodes: str = "20:26"
    """Held-out episode ids. Scored, recorded, never shown to the agent."""
    tools: Path
    """JSON list of the tools the policy may call, with their parameters."""
    rss_repo: Path | None = None
    """RoboSimStudio checkout holding ``scripts/bench_run.py``; defaults to ``$ROBOSIMSTUDIO_REPO``."""
    out_root: Path = Path("outputs")
    off_limits: list[Path] = Field(default_factory=list)
    """More paths the agent's file tools may not read, beside the run directory, the task root and the output root.
    A rule for the agent, not a sandbox: see docs/guide/agents.md."""
    workspace_root: Path | None = None
    """Where the agent's workspace is made; defaults to the system temp directory."""
    workspace_files: list[WorkspaceFile] = Field(default_factory=list)
    """Task material copied into the agent's workspace, read-only: a brief, models, default parameter files."""
    forbidden_imports: list[str] = Field(default_factory=list)
    """Modules a policy script may not import (the controllers are reached through tools only)."""
    agent: AgentConfig = Field(default_factory=AgentConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @field_validator("train_episodes", "eval_episodes", mode="before")
    @classmethod
    def _one_episode(cls, v: object) -> object:
        """A single episode id written bare (``train_episodes: 3``) reads as a number."""
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v

    @field_validator("execution")
    @classmethod
    def _latency(cls, ex: ExecutionConfig) -> ExecutionConfig:
        if ex.c3_latency not in ("measured", "off"):
            try:
                value = float(ex.c3_latency)
            except ValueError as exc:
                raise ValueError("execution.c3_latency is 'measured', 'off' or a number of seconds") from exc
            if not 0 <= value < 1:
                raise ValueError("execution.c3_latency seconds must be in [0, 1)")
        return ex

    @model_validator(mode="after")
    def _backend_conditions(self) -> Config:
        if self.execution.backend == "drake" and "visual" in self.feedback.form:
            raise ValueError("the drake backend records no video: drop 'visual' from feedback.form")
        if self.agent.trials and (self.execution.backend != "drake" or self.agent.kind != "claude_code"):
            raise ValueError("agent.trials (./try.sh) needs execution.backend: drake and agent.kind: claude_code")
        if self.agent.encourage_c3 and self.execution.backend != "drake":
            raise ValueError("agent.encourage_c3 needs execution.backend: drake (the C3 tools)")
        return self

    def rss(self) -> Path:
        repo = self.rss_repo or (
            Path(os.environ["ROBOSIMSTUDIO_REPO"]) if os.environ.get("ROBOSIMSTUDIO_REPO") else None
        )
        if repo is None:
            raise ValueError("set rss_repo in the config or ROBOSIMSTUDIO_REPO to a RoboSimStudio checkout")
        runner = Path(repo) / "scripts" / "bench_run.py"
        if not runner.is_file():
            raise FileNotFoundError(f"no RoboSimStudio runner at {runner}")

        return Path(repo).resolve()


class _Loader(yaml.SafeLoader):
    """YAML without 1.1's base-60 numbers, so an episode spec such as ``20:26`` stays a string, not 1226."""


_NUMBERS = ("tag:yaml.org,2002:int", "tag:yaml.org,2002:float")
_Loader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag not in _NUMBERS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
# PyYAML's own patterns, less the sexagesimal branch of each.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(r"^(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+)$"),
    list("-+0123456789"),
)
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9_]+(?:[eE][-+][0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-+0123456789."),
)


def _yaml(text: str) -> object:
    return yaml.load(text, Loader=_Loader)


PATH_FIELDS = (
    ("task_root",), ("tools",), ("rss_repo",), ("out_root",), ("workspace_root",), ("skills", "path"),
    ("agent", "api_key_file"),
    ("execution", "server_record"),
)


def _resolve_paths(doc: dict, base: Path) -> dict:
    """*doc* with its relative paths made absolute against *base*, the directory of the document that wrote them."""
    for keys in PATH_FIELDS:
        node = doc
        for key in keys[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict) and node.get(keys[-1]) is not None and not Path(node[keys[-1]]).is_absolute():
            node[keys[-1]] = str((base / node[keys[-1]]).resolve())
    if isinstance(doc.get("off_limits"), list):
        doc["off_limits"] = [p if Path(p).is_absolute() else str((base / p).resolve()) for p in doc["off_limits"]]
    for item in doc.get("workspace_files") or []:
        if isinstance(item, dict) and item.get("path") is not None and not Path(item["path"]).is_absolute():
            item["path"] = str((base / item["path"]).resolve())
    return doc


def _merge(under: dict, over: dict) -> dict:
    out = dict(under)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    """One document with its ``base`` chain merged under it, every path already absolute."""
    if path in seen:
        raise ValueError(f"config base cycle: {' -> '.join(str(p) for p in (*seen, path))}")
    doc = _resolve_paths(_yaml(path.read_text()) or {}, path.parent)
    base = doc.pop("base", None)
    if base is None:
        return doc
    base_path = Path(base) if Path(base).is_absolute() else (path.parent / base).resolve()
    return _merge(_read(base_path, (*seen, path)), doc)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Read *path* (and its ``base`` chain), then apply ``key.sub=value`` overrides."""
    path = Path(path).resolve()
    doc = _read(path)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = doc
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _yaml(raw)
    # An override names paths relative to where the command runs.
    cfg = Config.model_validate(_resolve_paths(doc, Path.cwd()))
    # A default left relative (``out_root``) is read against the config's directory.
    if not cfg.out_root.is_absolute():
        cfg.out_root = (path.parent / cfg.out_root).resolve()
    return cfg
