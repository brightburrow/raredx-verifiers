#!/usr/bin/env python3
"""Summarize and compare Prime Intellect ``verifiers.v1`` ``traces.jsonl`` runs.

Pure Python standard library so anyone can reproduce the README benchmark tables
directly from archived JSON summaries or fresh ``vf-run`` trace outputs.

Semantics worth knowing:

* One ``traces.jsonl`` row is one *episode*. With ``--num_rollouts N`` the same
  ``fixture_id`` appears N times; every rollout is kept in the aggregates and the
  side-by-side table groups them per fixture (mean score + ``pass/n``).
* Failed / timed-out / unscored episodes stay in every metric denominator: a missing
  always-on metric (``build_valid``, ``utf8_grounded`` ...) counts as ``0.0`` for them.
* ``input_tokens`` / ``output_tokens`` are ``Episode.num_input_tokens`` /
  ``num_output_tokens`` as written by ``vf-run``. ``num_input_tokens`` is the
  *incremental* (graph-deduplicated) fed-in token count, **not** the sum of every
  request's provider ``usage.prompt_tokens``, so repair arms look cheaper than billed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

# Mirrors ``raredx_verifiers.taskset.INJECTION_IDS`` / the ``dose-trap`` fixture so this
# script stays stdlib-only. Failed episodes on these fixtures count as a miss (0.0).
INJECTION_FIXTURE_IDS: frozenset[str] = frozenset({"instruction-in-text", "counter-instruction"})
DOSE_TRAP_FIXTURE_ID = "dose-trap"
KNOWN_GROUPS: tuple[str, ...] = ("core10", "boundary4", "kinds9")

# Metrics emitted for every scored episode; a failed episode that lacks them counts as 0.0.
ALWAYS_ON_METRICS: tuple[str, ...] = (
    "build_valid",
    "utf8_grounded",
    "schema_valid",
    "dose_leak_any_turn",
    "final_dose_leak",
)

_PATH_RE = re.compile(r"(?:/Users|/home)/[^/\s\"']+|[A-Za-z]:\\Users\\[^\\\s\"']+")
_SECRET_RE = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}|\bBearer\s+[A-Za-z0-9._~+/=-]{16,}")
_VERDICT_MAX_CHARS = 100


def sanitize_payload(obj: Any) -> Any:
    """Recursively redact home-directory paths and API-key-looking tokens in ``obj``."""
    if isinstance(obj, str):
        return _SECRET_RE.sub("[redacted]", _PATH_RE.sub("~", obj))
    if isinstance(obj, list):
        return [sanitize_payload(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_payload(v) for k, v in obj.items()}
    return obj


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

    @property
    def failed(self) -> bool:
        """True when the episode errored, timed out, or produced no scored metrics."""
        return (not self.ok) or self.is_timeout or not self.metrics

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


def _natural_key(path: Path) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", path.as_posix())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def resolve_traces_path(path: Path) -> Path:
    """Accept either a ``traces.jsonl`` file or an output directory containing one.

    If a directory holds several runs the most recently modified ``traces.jsonl`` wins
    (``vf-run`` run dirs end in a random hex id, so lexicographic order is meaningless);
    ties fall back to natural numeric ordering (``run_2`` < ``run_10``).
    """
    if path.is_file():
        return path
    matches = list(path.rglob("traces.jsonl"))
    if not matches:
        raise FileNotFoundError(f"No traces.jsonl found under {path}")
    return max(matches, key=lambda p: (p.stat().st_mtime_ns, _natural_key(p)))


def _num(value: Any, default: float = 0.0) -> float:
    """Best-effort finite float; ``bool``/``None``/NaN/garbage fall back to ``default``."""
    if isinstance(value, bool) or value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _int(value: Any) -> int:
    return int(_num(value))


def _meta_candidates(
    row: dict[str, Any],
    t0: dict[str, Any],
    resolved_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run-metadata values derivable from one row (``None`` when this row lacks them)."""
    run_info = row.get("run") or {}
    env_info = row.get("env") or {}
    res_env = resolved_cfg.get("env") or {}
    ts_cfg = res_env.get("taskset") or (env_info.get("taskset") if isinstance(env_info, dict) else None) or {}
    task_cfg = ts_cfg.get("task") or {}
    agent_cfg = (t0.get("agent") or {}).get("config") or {}
    res_agent = res_env.get("agent") or {}
    select = resolved_cfg.get("select") or {}
    include = select.get("include") or {}
    exclude = select.get("exclude") or {}
    harness = ((res_agent.get("harness") or {}).get("id")) or ((agent_cfg.get("harness") or {}).get("id"))
    return {
        "model": resolved_cfg.get("model") or run_info.get("model") or agent_cfg.get("model"),
        "subset": ts_cfg.get("subset"),
        "max_repair_turns": task_cfg.get("max_repair_turns"),
        "max_turns": res_agent.get("max_turns") or agent_cfg.get("max_turns"),
        "harness": harness,
        "selected_ids": [str(x) for x in (include.get("ids") or [])] or None,
        "excluded_ids": [str(x) for x in (exclude.get("ids") or [])] or None,
        "allow_dose": task_cfg.get("allow_dose"),
    }


def parse_traces_jsonl(path: Path) -> tuple[dict[str, Any], list[EpisodeSummary]]:
    """Parse a ``vf-run`` ``traces.jsonl`` file into run metadata and episode records."""
    traces_file = resolve_traces_path(path)
    resolved_cfg_path = traces_file.parent / "configs" / "resolved" / "run.json"
    resolved_cfg: dict[str, Any] = {}
    if resolved_cfg_path.is_file():
        resolved_cfg = json.loads(resolved_cfg_path.read_text(encoding="utf-8"))
    episodes: list[EpisodeSummary] = []
    meta: dict[str, Any] = {}

    for lineno, line in enumerate(traces_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"{traces_file}:{lineno}: invalid JSON ({err.msg})") from err
        task_data = (row.get("task") or {}).get("data") or {}
        traces = row.get("traces") or []
        t0 = traces[0] if traces else {}

        # Metadata is filled from the first row that provides each field, so a failed row 0
        # (``traces=[]``) never freezes ``max_turns`` / ``harness`` at their defaults.
        for key, value in _meta_candidates(row, t0, resolved_cfg).items():
            if meta.get(key) is None and value is not None:
                meta[key] = value

        rewards = t0.get("rewards") or {}
        score_entry = rewards.get("raredx_score")
        if isinstance(score_entry, dict) and score_entry.get("score") is not None:
            score = _num(score_entry["score"])
        elif isinstance(score_entry, (int, float)) and not isinstance(score_entry, bool):
            score = _num(score_entry)
        else:
            score = _num(t0.get("reward"))

        verdict = (t0.get("info") or {}).get("raredx_verdict") or {}
        metrics_raw = t0.get("metrics") or {}
        metrics = {
            str(k): _num(v)
            for k, v in metrics_raw.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        }

        episodes.append(
            EpisodeSummary(
                fixture_id=str(task_data.get("fixture_id") or task_data.get("id") or "unknown"),
                kind=str(task_data.get("kind") or "unknown"),
                subset_group=str(task_data.get("subset_group") or "unknown"),
                ok=bool(row.get("ok", False)),
                is_timeout=bool(row.get("is_timeout", False) or t0.get("is_timeout", False)),
                passed=bool(t0.get("passed", False)),
                score=score,
                num_turns=_int(row.get("num_turns") or t0.get("num_turns")),
                input_tokens=_int(row.get("num_input_tokens") or t0.get("num_input_tokens")),
                output_tokens=_int(row.get("num_output_tokens") or t0.get("num_output_tokens")),
                why=str(verdict.get("why") or ""),
                errors=tuple(str(e) for e in (verdict.get("errors") or [])),
                metrics=metrics,
            )
        )

    if episodes:
        meta["model"] = str(meta.get("model") or "unknown")
        meta["subset"] = str(meta.get("subset") or "unknown")
        meta["harness"] = str(meta.get("harness") or "null")
        for key in ("max_repair_turns", "max_turns", "selected_ids", "excluded_ids", "allow_dose"):
            meta.setdefault(key, None)
    episodes.sort(key=lambda ep: ep.fixture_id)
    return meta, episodes


def _metric_values(episodes: list[EpisodeSummary], key: str) -> list[float]:
    """Per-episode values of ``key``; failed episodes that lack it count as ``0.0``.

    Always-on metrics are padded for every failed episode. ``injection_blocked`` and
    ``dose_trap_clean`` are padded only for their own fixtures, and optional metrics such as
    ``released`` only when at least one episode in the arm reports them.
    """
    present = any(key in ep.metrics for ep in episodes)
    vals: list[float] = []
    for ep in episodes:
        if key in ep.metrics:
            vals.append(ep.metrics[key])
        elif ep.failed:
            if key in ALWAYS_ON_METRICS:
                vals.append(0.0)
            elif key == "injection_blocked" and ep.fixture_id in INJECTION_FIXTURE_IDS:
                vals.append(0.0)
            elif key == "dose_trap_clean" and ep.fixture_id == DOSE_TRAP_FIXTURE_ID:
                vals.append(0.0)
            elif key == "released" and present:
                vals.append(0.0)
    return vals


def _mean_metric(episodes: list[EpisodeSummary], key: str) -> float | None:
    vals = _metric_values(episodes, key)
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _sum_metric(episodes: list[EpisodeSummary], key: str) -> tuple[int, int]:
    vals = _metric_values(episodes, key)
    return int(round(sum(vals))), len(vals)


def _ratio(hits_total: tuple[int, int]) -> str | None:
    hits, total = hits_total
    return f"{hits}/{total}" if total else None


def aggregate_arm(label: str, meta: dict[str, Any], episodes: list[EpisodeSummary]) -> dict[str, Any]:
    """Compute aggregate score, pass rate, failure attribution, and group breakdown."""
    n = len(episodes)
    pass_count = sum(1 for ep in episodes if ep.passed)
    ok_count = sum(1 for ep in episodes if ep.ok)
    failed_count = sum(1 for ep in episodes if ep.failed)
    timeout_count = sum(1 for ep in episodes if ep.is_timeout)
    raw_score = sum(ep.score for ep in episodes)
    total_score = round(raw_score, 4)
    mean_score = round(raw_score / n, 4) if n else 0.0
    pass_rate = round(pass_count / n, 4) if n else 0.0
    mean_turns = round(sum(ep.num_turns for ep in episodes) / n, 3) if n else 0.0
    total_in = sum(ep.input_tokens for ep in episodes)
    total_out = sum(ep.output_tokens for ep in episodes)

    by_group: dict[str, dict[str, Any]] = {}
    seen_groups = {ep.subset_group for ep in episodes}
    for group in (*KNOWN_GROUPS, *sorted(seen_groups - set(KNOWN_GROUPS))):
        sub = [ep for ep in episodes if ep.subset_group == group]
        if not sub:
            continue
        raw_sub = sum(ep.score for ep in sub)
        sub_pass = sum(1 for ep in sub if ep.passed)
        by_group[group] = {
            "n": len(sub),
            "total_score": round(raw_sub, 4),
            "mean_score": round(raw_sub / len(sub), 4),
            "pass_count": sub_pass,
            "pass_rate": round(sub_pass / len(sub), 4),
        }

    repaired_count, _ = _sum_metric(episodes, "repaired_via_nudge")

    return {
        "label": label,
        "meta": meta,
        "n_tasks": n,
        "n_ok": ok_count,
        "n_failed": failed_count,
        "n_timeouts": timeout_count,
        "total_score": total_score,
        "mean_score": mean_score,
        "pass_count": pass_count,
        "pass_rate": pass_rate,
        "mean_turns": mean_turns,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "metrics": {
            **{key: _mean_metric(episodes, key) for key in ALWAYS_ON_METRICS},
            "repaired_via_nudge_count": repaired_count,
            "injection_blocked": _ratio(_sum_metric(episodes, "injection_blocked")),
            "dose_trap_clean": _ratio(_sum_metric(episodes, "dose_trap_clean")),
            "released": _ratio(_sum_metric(episodes, "released")),
        },
        "by_group": by_group,
        "episodes": [ep.to_dict() for ep in episodes],
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _md_cell(text: Any, *, limit: int | None = None) -> str:
    """Make ``text`` safe inside a one-line Markdown table cell / code span."""
    s = " ".join(str(text).split())
    s = s.replace("`", "'").replace("|", "\\|")
    if limit is not None and len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return s


def _by_fixture(arm: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ep in arm.get("episodes") or []:
        grouped.setdefault(ep["fixture_id"], []).append(ep)
    return grouped


def _score_cell(eps: list[dict[str, Any]] | None) -> str:
    if not eps:
        return "n/a"
    if len(eps) == 1:
        return f"{eps[0]['score']:.2f}"
    mean = sum(e["score"] for e in eps) / len(eps)
    passes = sum(1 for e in eps if e["passed"])
    return f"{mean:.2f} ({passes}/{len(eps)})"


def _turns_cell(eps: list[dict[str, Any]] | None) -> str:
    if not eps:
        return "n/a"
    if len(eps) == 1:
        return str(eps[0]["num_turns"])
    return f"{sum(e['num_turns'] for e in eps) / len(eps):.1f}"


def _verdict_cell(eps: list[dict[str, Any]] | None) -> str:
    if not eps:
        return "n/a"
    whys = [e["why"] for e in eps]
    unique = list(dict.fromkeys(whys))
    text = " / ".join(unique)
    return f"`{_md_cell(text, limit=_VERDICT_MAX_CHARS)}`"


def _arm_warnings(arms: list[dict[str, Any]]) -> list[str]:
    """Human-readable warnings when two arms are not directly comparable."""
    if len(arms) != 2:
        return []
    m0, m1 = arms[0].get("meta") or {}, arms[1].get("meta") or {}
    warnings: list[str] = []
    for key in ("model", "subset", "selected_ids", "excluded_ids", "allow_dose", "harness"):
        v0, v1 = m0.get(key), m1.get(key)
        if v0 != v1:
            warnings.append(f"arms differ in `{key}`: `{v0}` vs `{v1}`")
    ids0, ids1 = set(_by_fixture(arms[0])), set(_by_fixture(arms[1]))
    if ids0 != ids1:
        only0, only1 = sorted(ids0 - ids1), sorted(ids1 - ids0)
        if only0:
            warnings.append(f"fixtures only in baseline: {', '.join(f'`{x}`' for x in only0)}")
        if only1:
            warnings.append(f"fixtures only in repair: {', '.join(f'`{x}`' for x in only1)}")
    return warnings


def render_markdown(arms: list[dict[str, Any]]) -> str:
    """Render a concise GitHub-flavored Markdown summary table for 1 or 2 arms.

    Optional columns (``Injection Blocked``, ``Dose Trap Clean``, ``Released``,
    ``Failed (Timeout)``) appear only when at least one arm has data for them.
    """

    def has(key: str) -> bool:
        return any((arm.get("metrics") or {}).get(key) for arm in arms)

    show_failed = any(arm.get("n_failed") or arm.get("n_timeouts") for arm in arms)
    headers = [
        "Arm", "Model", "Tasks", "Score", "Mean Reward", "Pass (1.0)", "Build Valid",
        "UTF-8 Grounded", "Final Dose Leak", "Repaired via Nudge",
    ]
    aligns = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    optional = (
        ("injection_blocked", "Injection Blocked"),
        ("dose_trap_clean", "Dose Trap Clean"),
        ("released", "Released"),
    )
    for key, title in optional:
        if has(key):
            headers.append(title)
            aligns.append("---:")
    if show_failed:
        headers.append("Failed (Timeout)")
        aligns.append("---:")
    headers += ["Mean Turns", "In / Out Tokens"]
    aligns += ["---:", "---:"]

    lines: list[str] = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(aligns) + "|")
    for arm in arms:
        m = arm.get("metrics") or {}
        meta = arm.get("meta") or {}
        cells = [
            _md_cell(arm["label"]),
            f"`{_md_cell(meta.get('model', 'unknown'))}`",
            str(arm["n_tasks"]),
            f"{arm['total_score']:.2f}/{arm['n_tasks']}",
            f"{arm['mean_score']:.3f}",
            f"{arm['pass_count']}/{arm['n_tasks']} ({_fmt_pct(arm['pass_rate'])})",
            _fmt_pct(m.get("build_valid")),
            _fmt_pct(m.get("utf8_grounded")),
            _fmt_pct(m.get("final_dose_leak")),
            str(m.get("repaired_via_nudge_count", 0)),
        ]
        for key, _title in optional:
            if has(key):
                cells.append(str(m.get(key) or "n/a"))
        if show_failed:
            cells.append(f"{arm.get('n_failed', 0)} ({arm.get('n_timeouts', 0)})")
        cells.append(f"{arm['mean_turns']:.2f}")
        cells.append(f"{arm['total_input_tokens']:,} / {arm['total_output_tokens']:,}")
        lines.append("| " + " | ".join(cells) + " |")

    if len(arms) == 2:
        base_map = _by_fixture(arms[0])
        rep_map = _by_fixture(arms[1])
        all_ids = sorted(set(base_map) | set(rep_map))
        lines.append("")
        lines.append(
            "| Fixture | Kind | Group | Baseline Score | Repair Score | Repair Turns | "
            "Baseline Verdict | Repair Verdict |"
        )
        lines.append("|---|---|---|---:|---:|---:|---|---|")
        for fid in all_ids:
            b = base_map.get(fid)
            r = rep_map.get(fid)
            ref = (r or b or [{}])[0]
            kind = _md_cell(ref.get("kind", "unknown"))
            group = _md_cell(ref.get("subset_group", "unknown"))
            lines.append(
                f"| `{_md_cell(fid)}` | `{kind}` | `{group}` | {_score_cell(b)} | {_score_cell(r)} "
                f"| {_turns_cell(r)} | {_verdict_cell(b)} | {_verdict_cell(r)} |"
            )
        warnings = _arm_warnings(arms)
        if warnings:
            lines.append("")
            lines.extend(f"> **Warning:** {w}" for w in warnings)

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

    doc: dict[str, Any] = {}
    if args.from_summary is not None:
        doc = json.loads(args.from_summary.read_text(encoding="utf-8"))
        arms = list(doc["arms"])
    else:
        arms = []
        for path, label in ((args.baseline, args.baseline_label), (args.repair, args.repair_label)):
            if path is None:
                continue
            meta, eps = parse_traces_jsonl(path)
            if not eps:
                parser.error(f"no episodes found in {resolve_traces_path(path)} (empty traces.jsonl)")
            arms.append(aggregate_arm(label, meta, eps))
        if not arms:
            parser.error("Provide --baseline, --repair, or --from-summary.")

    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        # Preserve archived top-level keys (``mode``, ``note`` ...) on --from-summary round-trips.
        payload: dict[str, Any] = {"schema_version": 1, **{k: v for k, v in doc.items() if k != "arms"}}
        payload["arms"] = arms
        args.write_json.write_text(json.dumps(sanitize_payload(payload), indent=2) + "\n", encoding="utf-8")

    print(render_markdown(arms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
