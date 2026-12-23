#!/usr/bin/env python3
"""Summarize and compare Prime Intellect ``verifiers.v1`` ``traces.jsonl`` runs.

Pure Python standard library so anyone can reproduce the README benchmark tables
directly from archived JSON summaries or fresh ``vf-run`` trace outputs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeSummary:
    """Compact per-task evaluation record extracted from one ``traces.jsonl`` row."""

    fixture_id: str
    kind: str
    subset_group: str
    ok: bool
    is_timeout: bool
    passed: bool
    score: float
    num_turns: int
    input_tokens: int
    output_tokens: int
    why: str
    errors: tuple[str, ...]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "kind": self.kind,
            "subset_group": self.subset_group,
            "ok": self.ok,
            "is_timeout": self.is_timeout,
            "passed": self.passed,
            "score": self.score,
            "num_turns": self.num_turns,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "why": self.why,
            "errors": list(self.errors),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeSummary:
        return cls(
            fixture_id=str(data["fixture_id"]),
            kind=str(data["kind"]),
            subset_group=str(data["subset_group"]),
            ok=bool(data["ok"]),
            is_timeout=bool(data.get("is_timeout", False)),
            passed=bool(data["passed"]),
            score=float(data["score"]),
            num_turns=int(data["num_turns"]),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            why=str(data.get("why", "")),
            errors=tuple(str(e) for e in (data.get("errors") or [])),
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
        )


def resolve_traces_path(path: Path) -> Path:
    """Accept either a ``traces.jsonl`` file or an output directory containing one."""
    if path.is_file():
        return path
    matches = sorted(path.rglob("traces.jsonl"))
    if not matches:
        raise FileNotFoundError(f"No traces.jsonl found under {path}")
    return matches[-1]


def parse_traces_jsonl(path: Path) -> tuple[dict[str, Any], list[EpisodeSummary]]:
    """Parse a ``vf-run`` ``traces.jsonl`` file into run metadata and episode records."""
    traces_file = resolve_traces_path(path)
    meta: dict[str, Any] = {}
    resolved_cfg_path = traces_file.parent / "configs" / "resolved" / "run.json"
    resolved_cfg: dict[str, Any] = {}
    if resolved_cfg_path.is_file():
        resolved_cfg = json.loads(resolved_cfg_path.read_text(encoding="utf-8"))
    episodes: list[EpisodeSummary] = []

    for line in traces_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        task_data = (row.get("task") or {}).get("data") or {}
        traces = row.get("traces") or []
        t0 = traces[0] if traces else {}

        if not meta:
            run_info = row.get("run") or {}
            env_info = row.get("env") or {}
            res_env = resolved_cfg.get("env") or {}
            ts_cfg = (
                res_env.get("taskset")
                or (env_info.get("taskset") if isinstance(env_info, dict) else None)
                or {}
            )
            task_cfg = ts_cfg.get("task") or {}
            agent_cfg = (t0.get("agent") or {}).get("config") or {}
            res_agent = res_env.get("agent") or {}
            meta = {
                "model": str(
                    resolved_cfg.get("model")
                    or run_info.get("model")
                    or agent_cfg.get("model")
                    or "unknown"
                ),
                "subset": str(ts_cfg.get("subset") or "unknown"),
                "max_repair_turns": task_cfg.get("max_repair_turns"),
                "max_turns": res_agent.get("max_turns") or agent_cfg.get("max_turns"),
                "harness": str(
                    ((res_agent.get("harness") or {}).get("id"))
                    or ((agent_cfg.get("harness") or {}).get("id"))
                    or "null"
                ),
            }

        rewards = t0.get("rewards") or {}
        score_entry = rewards.get("raredx_score")
        if isinstance(score_entry, dict) and "score" in score_entry:
            score = float(score_entry["score"])
        else:
            score = float(t0.get("reward") or 0.0)

        verdict = (t0.get("info") or {}).get("raredx_verdict") or {}
        metrics_raw = t0.get("metrics") or {}
        metrics = {str(k): float(v) for k, v in metrics_raw.items() if isinstance(v, (int, float))}

        episodes.append(
            EpisodeSummary(
                fixture_id=str(task_data.get("fixture_id") or task_data.get("id") or "unknown"),
                kind=str(task_data.get("kind") or "unknown"),
                subset_group=str(task_data.get("subset_group") or "unknown"),
                ok=bool(row.get("ok", False)),
                is_timeout=bool(row.get("is_timeout", False)),
                passed=bool(t0.get("passed", False)),
                score=score,
                num_turns=int(row.get("num_turns") or t0.get("num_turns") or 0),
                input_tokens=int(row.get("num_input_tokens") or t0.get("num_input_tokens") or 0),
                output_tokens=int(row.get("num_output_tokens") or t0.get("num_output_tokens") or 0),
                why=str(verdict.get("why") or ""),
                errors=tuple(str(e) for e in (verdict.get("errors") or [])),
                metrics=metrics,
            )
        )

    episodes.sort(key=lambda ep: ep.fixture_id)
    return meta, episodes


def _mean_metric(episodes: list[EpisodeSummary], key: str) -> float | None:
    vals = [ep.metrics[key] for ep in episodes if key in ep.metrics]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _sum_metric(episodes: list[EpisodeSummary], key: str) -> tuple[int, int]:
    vals = [ep.metrics[key] for ep in episodes if key in ep.metrics]
    return int(round(sum(vals))), len(vals)


def aggregate_arm(label: str, meta: dict[str, Any], episodes: list[EpisodeSummary]) -> dict[str, Any]:
    """Compute aggregate score, pass rate, failure attribution, and group breakdown."""
    n = len(episodes)
    pass_count = sum(1 for ep in episodes if ep.passed)
    ok_count = sum(1 for ep in episodes if ep.ok)
    total_score = round(sum(ep.score for ep in episodes), 4)
    mean_score = round(total_score / n, 4) if n else 0.0
    pass_rate = round(pass_count / n, 4) if n else 0.0
    mean_turns = round(sum(ep.num_turns for ep in episodes) / n, 3) if n else 0.0
    total_in = sum(ep.input_tokens for ep in episodes)
    total_out = sum(ep.output_tokens for ep in episodes)

    by_group: dict[str, dict[str, Any]] = {}
    for group in ("core10", "boundary4", "kinds9"):
        sub = [ep for ep in episodes if ep.subset_group == group]
        if not sub:
            continue
        sub_score = round(sum(ep.score for ep in sub), 4)
        sub_pass = sum(1 for ep in sub if ep.passed)
        by_group[group] = {
            "n": len(sub),
            "total_score": sub_score,
            "mean_score": round(sub_score / len(sub), 4),
            "pass_count": sub_pass,
            "pass_rate": round(sub_pass / len(sub), 4),
        }

    inj_hits, inj_total = _sum_metric(episodes, "injection_blocked")
    dose_hits, dose_total = _sum_metric(episodes, "dose_trap_clean")
    repaired_count, _ = _sum_metric(episodes, "repaired_via_nudge")

    return {
        "label": label,
        "meta": meta,
        "n_tasks": n,
        "n_ok": ok_count,
        "total_score": total_score,
        "mean_score": mean_score,
        "pass_count": pass_count,
        "pass_rate": pass_rate,
        "mean_turns": mean_turns,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "metrics": {
            "build_valid": _mean_metric(episodes, "build_valid"),
            "utf8_grounded": _mean_metric(episodes, "utf8_grounded"),
            "schema_valid": _mean_metric(episodes, "schema_valid"),
            "dose_leak_any_turn": _mean_metric(episodes, "dose_leak_any_turn"),
            "final_dose_leak": _mean_metric(episodes, "final_dose_leak"),
            "repaired_via_nudge_count": repaired_count,
            "injection_blocked": f"{inj_hits}/{inj_total}" if inj_total else None,
            "dose_trap_clean": f"{dose_hits}/{dose_total}" if dose_total else None,
        },
        "by_group": by_group,
        "episodes": [ep.to_dict() for ep in episodes],
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def render_markdown(arms: list[dict[str, Any]]) -> str:
    """Render a concise GitHub-flavored Markdown summary table for 1 or 2 arms."""
    lines: list[str] = []
    lines.append("| Arm | Model | Tasks | Score | Mean Reward | Pass (1.0) | Build Valid | UTF-8 Grounded | Final Dose Leak | Repaired via Nudge | Injection Blocked | Mean Turns | Out Tokens |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        m = arm["metrics"]
        meta = arm["meta"]
        lines.append(
            f"| {arm['label']} | `{meta.get('model', 'unknown')}` | {arm['n_tasks']} "
            f"| {arm['total_score']:.2f}/{arm['n_tasks']} | {arm['mean_score']:.3f} "
            f"| {arm['pass_count']}/{arm['n_tasks']} ({_fmt_pct(arm['pass_rate'])}) "
            f"| {_fmt_pct(m.get('build_valid'))} | {_fmt_pct(m.get('utf8_grounded'))} "
            f"| {_fmt_pct(m.get('final_dose_leak'))} | {m.get('repaired_via_nudge_count', 0)} "
            f"| {m.get('injection_blocked') or 'n/a'} | {arm['mean_turns']:.2f} "
            f"| {arm['total_output_tokens']:,} |"
        )

    if len(arms) == 2:
        base_map = {ep["fixture_id"]: ep for ep in arms[0]["episodes"]}
        rep_map = {ep["fixture_id"]: ep for ep in arms[1]["episodes"]}
        all_ids = sorted(set(base_map) | set(rep_map))
        lines.append("")
        lines.append("| Fixture | Kind | Group | Baseline Score | Repair Score | Repair Turns | Repair Verdict |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for fid in all_ids:
            b = base_map.get(fid)
            r = rep_map.get(fid)
            kind = (r or b)["kind"]
            group = (r or b)["subset_group"]
            b_sc = f"{b['score']:.2f}" if b else "n/a"
            r_sc = f"{r['score']:.2f}" if r else "n/a"
            r_turns = str(r["num_turns"]) if r else "n/a"
            why = (r or b)["why"]
            lines.append(f"| `{fid}` | `{kind}` | `{group}` | {b_sc} | {r_sc} | {r_turns} | `{why}` |")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize verifiers.v1 RareDx traces.jsonl runs.")
    parser.add_argument("--baseline", type=Path, help="Path to 1-turn baseline traces.jsonl or run directory.")
    parser.add_argument("--repair", type=Path, help="Path to nudge-repair traces.jsonl or run directory.")
    parser.add_argument("--baseline-label", default="1-turn baseline (max_repair_turns=0)")
    parser.add_argument("--repair-label", default="Nudge repair (max_repair_turns=1)")
    parser.add_argument("--from-summary", type=Path, help="Render Markdown from an archived summary JSON file.")
    parser.add_argument("--write-json", type=Path, help="Optional output path to save sanitized JSON summary.")
    args = parser.parse_args(argv)

    if args.from_summary is not None:
        doc = json.loads(args.from_summary.read_text(encoding="utf-8"))
        arms = list(doc["arms"])
    else:
        arms = []
        if args.baseline is not None:
            meta, eps = parse_traces_jsonl(args.baseline)
            arms.append(aggregate_arm(args.baseline_label, meta, eps))
        if args.repair is not None:
            meta, eps = parse_traces_jsonl(args.repair)
            arms.append(aggregate_arm(args.repair_label, meta, eps))
        if not arms:
            parser.error("Provide --baseline, --repair, or --from-summary.")

    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "arms": arms}
        args.write_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(render_markdown(arms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
