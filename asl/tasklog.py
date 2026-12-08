# SPDX-License-Identifier: Apache-2.0
"""A brief log of a run's training episodes: ``asl-log RUN_DIR``.

For each iteration: how the policy did (train and, when scored, held-out
success; per training episode the outcome, the final and closest errors to
the goal, when the goal was first reached, controller statistics, and the
episode's wall-clock seconds), and
what the agent thought needed to change, from its own summary of the edit it
made after reading that iteration's feedback (``Diagnosis:`` / ``Change:``
when ``agent.diagnosis`` is on).

Writes ``training_log.md`` and ``training_log.jsonl`` in the run directory.
The loop writes them after every iteration; the command rewrites them from a
finished (or running) run.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

__all__ = ["main", "write_log"]


def _rows(batch: Path) -> list[dict[str, Any]]:
    path = batch / "episode_results.jsonl"
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: int(r.get("episode_id", 0)))


def _split_summary(text: str) -> dict[str, str]:
    """``Diagnosis:`` and ``Change:`` sections of an agent summary; the whole text as ``change`` otherwise."""
    text = (text or "").strip()
    match = re.search(r"(?is)\**diagnosis\**\s*:\s*(.*?)(?:\n\s*\**change\**\s*:\s*(.*))?$", text)
    if match:
        return {"diagnosis": match.group(1).strip(), "change": (match.group(2) or "").strip()}
    return {"diagnosis": "", "change": text}


def _last_summary(it_dir: Path) -> str:
    rounds = sorted((it_dir / "agent").glob("round*/summary.md"), key=lambda p: int(p.parent.name[5:]))
    return rounds[-1].read_text().strip() if rounds else ""


def _episode(row: dict[str, Any]) -> dict[str, Any]:
    m = row.get("metrics") or {}
    out: dict[str, Any] = {
        "episode": int(row.get("episode_id", 0)),
        "success": bool(row.get("success")),
        "ended": row.get("close_kind", ""),
        "sim_s": row.get("sim_s"),
        "wall_s": row.get("wall_s"),
    }
    noise = (row.get("sampled") or {}).get("pose_noise")
    if noise is not None:
        out["pose_noise"] = noise
    for key, value in m.items():
        if key.startswith("pose/") and key.count("/") == 2:
            _, obj, field = key.split("/")
            if field in ("position_error_m", "angle_error_rad", "closest_position_error_m", "first_reached_s"):
                out[f"{obj}.{field}"] = value
    for key in ("c3/solves", "c3/non_finite"):
        if key in m:
            out[key] = m[key]
    if row.get("termination_reason"):
        out["error"] = str(row["termination_reason"])[:200]
    return out


def collect(run_dir: Path) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text()) if (run_dir / "report.json").is_file() else {}
    records = {int(it["k"]): it for it in report.get("iterations") or []}
    out = []
    for it_dir in sorted((run_dir / "iterations").glob("k[0-9][0-9][0-9]")):
        k = int(it_dir.name[1:])
        train = _rows(it_dir / "train")
        if not train:
            continue
        episodes = [_episode(r) for r in train]
        record = records.get(k, {})
        nxt = run_dir / "iterations" / f"k{k + 1:03d}"
        summary = _split_summary(_last_summary(nxt)) if nxt.is_dir() else {"diagnosis": "", "change": ""}
        errors = [e[key] for e in episodes for key in e if key.endswith(".position_error_m") and e[key] is not None]
        walls = [float(e["wall_s"]) for e in episodes if e.get("wall_s") is not None]
        out.append({
            "k": k,
            "train": {"successes": sum(e["success"] for e in episodes), "n": len(episodes)},
            "eval": record.get("eval"),
            "rejected": bool(record.get("rejected")),
            "median_final_position_error_m": round(statistics.median(errors), 4) if errors else None,
            "wall_s": {"median": round(statistics.median(walls), 1), "max": round(max(walls), 1),
                       "total": round(sum(walls), 1)} if walls else None,
            "episodes": episodes,
            "agent_after": summary,
            "agent_usd": record.get("agent_usd"),
        })
    return out


def _md(run_dir: Path, items: list[dict[str, Any]]) -> str:
    lines = [f"# Training log: {Path(run_dir).name}", ""]
    for it in items:
        t = it["train"]
        head = f"## k={it['k']}: train {t['successes']}/{t['n']}"
        if it.get("eval"):
            head += f", held-out {it['eval']['successes']}/{it['eval']['n']}"
        if it.get("rejected"):
            head += " (the agent's edit was rejected; the previous policy ran)"
        lines += [head, ""]
        if it.get("median_final_position_error_m") is not None:
            lines.append(f"Median final position error: {it['median_final_position_error_m']:.3f} m.")
            lines.append("")
        if it.get("wall_s"):
            w = it["wall_s"]
            lines.append(f"Episode wall-clock: median {w['median']:.1f} s, longest {w['max']:.1f} s "
                         f"({w['total']:.1f} s summed over the batch's episodes).")
            lines.append("")
        keys = [k for k in it["episodes"][0] if k not in ("episode", "success", "ended", "error")] if it["episodes"] else []
        lines.append("| ep | ok | ended | " + " | ".join(keys) + " |")
        lines.append("|---" * (3 + len(keys)) + "|")
        for e in it["episodes"]:
            cells = []
            for key in keys:
                v = e.get(key)
                cells.append("—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
            lines.append(f"| {e['episode']} | {'yes' if e['success'] else 'no'} | {e['ended']} | " + " | ".join(cells) + " |")
        errs = [e for e in it["episodes"] if e.get("error")]
        for e in errs[:3]:
            lines.append(f"- episode {e['episode']}: {e['error']}")
        after = it["agent_after"]
        if after.get("diagnosis") or after.get("change"):
            lines.append("")
            if after.get("diagnosis"):
                lines.append(f"**What the agent thinks needs to change:** {after['diagnosis']}")
            if after.get("change"):
                lines.append(f"**What it changed:** {after['change']}")
        lines.append("")
    return "\n".join(lines)


def write_log(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    items = collect(run_dir)
    (run_dir / "training_log.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    path = run_dir / "training_log.md"
    path.write_text(_md(run_dir, items))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asl-log", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    print(write_log(args.run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
