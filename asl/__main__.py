# SPDX-License-Identifier: Apache-2.0
"""Command line.

asl-run   --config CONFIG [--set key=value ...]            run the loop
asl-rollout --config CONFIG --graph DIR [--episodes SPEC]  run one policy, recording video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asl-run",
        description="Run the self-learning loop on one task. Rerunning the same experiment after Ctrl+C, "
        "a crash, an agent error or the agent's usage limit resumes its latest run from the last finished "
        "iteration; --fresh starts a new one.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    parser.add_argument("--run-dir", type=Path, default=None, help="this run directory (resumed if it holds a run)")
    parser.add_argument("--fresh", action="store_true", help="start a new run instead of resuming the latest one")
    args = parser.parse_args(argv)
    from .loop import Loop, RunInUse, config_changes, find_resumable

    cfg = load_config(args.config, args.set)
    run_dir = args.run_dir
    if run_dir is not None:
        resume = (Path(run_dir) / "config.yaml").is_file()
    else:
        run_dir = None if args.fresh else find_resumable(cfg)
        resume = run_dir is not None
    if resume:
        print(f"[asl] resuming {run_dir} (start a new run instead with --fresh)", flush=True)
        changed = config_changes(cfg, Path(run_dir))
        if changed:
            print(f"[asl] note: the config differs from the one this run started with in: {', '.join(changed)}; "
                  "the current config is used from here on", flush=True)
    try:
        loop = Loop(cfg, run_dir=run_dir, resume=resume)
    except RunInUse as exc:
        print(f"[asl] {exc}: it is still going. Wait for it, stop it (Ctrl+C) and rerun to resume, "
              "or start a separate run with --fresh.", file=sys.stderr)
        return 1
    report = loop.run()
    print(json.dumps({k: report[k] for k in ("train_curve", "eval_curve", "best_by_train", "agent_usd", "stopped")}))
    if report["stopped"] in ("interrupted", "usage_limit"):
        why = "interrupted" if report["stopped"] == "interrupted" else "stopped at the agent's usage limit"
        print(f"[asl] {why}; run the same command again to resume from the last finished iteration", flush=True)
        return 130 if report["stopped"] == "interrupted" else 3
    return 0


def rollout(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asl-rollout", description="Run one policy on a set of episodes, recording video."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--graph", required=True, type=Path, help="the policy directory (workflow.json + scripts/)")
    parser.add_argument("--episodes", default="", help="episode ids; defaults to the config's held-out episodes")
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/rollout"), help="where the batch goes; an earlier rollout there is replaced"
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    from .runner import run_batch

    cfg = load_config(args.config, args.set)
    if cfg.execution.backend == "drake":
        from .drake.update import ensure_current

        args.out.mkdir(parents=True, exist_ok=True)
        print(ensure_current(cfg.execution.controllers_update, cfg.execution.server_record,
                             args.out / "controllers_build.log"))
    batch = run_batch(cfg, args.graph, args.episodes or cfg.eval_episodes, args.out, "rollout", record=True)
    print(f"{batch.successes}/{batch.n} succeeded -> {batch.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
