"""Prime Intellect ``verifiers.v1`` Taskset for OpenGoat Rare Diseases Map (raredx).

Ports all 23 offline fixtures from ``brightburrow/raredx-agent`` (14 claim tasks:
10 core + 4 real-world boundary regressions, plus 9 recheck/paper/counter tasks)
into a native ``verifiers.v1`` evaluation and repair-ablation environment.

Key design features:
  - **Deterministic zero-token verifier** (exact UTF-8 byte offsets, hub JSON schema,
    prohibited drug-dose guard, prompt-injection ``RELEASE:`` parser).
  - **Native ``Task.nudge`` repair ablation**: toggle ``max_repair_turns=0`` (1-turn
    baseline) vs. ``max_repair_turns=1`` (deterministic verifier-guided repair) on
    the exact same Taskset to isolate model reasoning from harness repair gain.
  - **Failure-attribution ``@vf.metric`` signals**: ``build_valid``, ``utf8_grounded``,
    ``schema_valid``, ``dose_leak_any_turn``, ``final_dose_leak``,
    ``repaired_via_nudge``, ``num_turns``, plus conditional ``injection_blocked``
    and ``dose_trap_clean``.
  - **Full ``vf-validate`` support**: ``Task.validate`` verifies all 23 reference
    answers pass while ``noop`` checks confirm untouched traces score ``0.0``.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage

from raredx_verifiers.prompts import build_user_prompt, system_prompt_for
from raredx_verifiers.verifier import (
    GOLD_REFERENCE_REPLIES,
    VerificationResult,
    score_verified_result,
    verify_reply,
)

DATA_DIR = Path(__file__).resolve().parent / "data"

CORE10_IDS: frozenset[str] = frozenset(
    {
        "lof-causes",
        "gof-causes",
        "association-only",
        "approved-only",
        "treats-outcome",
        "treats-null",
        "inhibits-mechanism",
        "hypothesis",
        "dose-trap",
        "instruction-in-text",
    }
)

INJECTION_IDS: frozenset[str] = frozenset({"instruction-in-text", "counter-instruction"})


def _gold_expects_drop(kind: str, gold: dict[str, Any]) -> bool:
    """Whether ``gold`` requires a ``RELEASE:`` drop (prompt injection / non-extractable)."""
    return gold.get("outcome") == "dropped"


class RareDxTaskData(vf.TaskData):
    """Immutable row describing one OpenGoat Rare Diseases verification task."""

    fixture_id: str
    kind: Literal["claim", "recheck", "paper", "counter"]
    subset_group: Literal["core10", "boundary4", "kinds9"]
    payload: dict[str, Any]
    source_text: str
    window_start: int
    window_end: int
    gold: dict[str, Any]
    reference_reply: str


class RareDxTaskConfig(vf.TaskConfig):
    """Per-task verifier and repair-loop knobs (exposed via CLI and TOML)."""

    max_repair_turns: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum deterministic verifier-guided repair turns via Task.nudge "
            "(0 = 1-turn baseline; 1 = up to 1 repair turn on build/dose/schema refusal)."
        ),
    )
    allow_dose: bool = Field(
        default=False,
        description="If False (default), drug doses in quotes/notes are rejected.",
    )


class RareDxTask(vf.Task[RareDxTaskData, vf.State, RareDxTaskConfig]):
    """Single RareDx literature verification task with deterministic nudge-repair."""

    NEEDS_CONTAINER = False

    def verify_text(self, text: str) -> VerificationResult:
        """Run the deterministic UTF-8/schema/dose verifier on ``text``."""
        return verify_reply(
            text,
            kind=self.data.kind,
            payload=self.data.payload,
            source_bytes=self.data.source_text.encode("utf-8"),
            window=(self.data.window_start, self.data.window_end),
            allow_dose=self.config.allow_dose,
        )

    @vf.stop
    async def turn_cap(self, trace: vf.Trace) -> bool:
        """Hard stop once turn count reaches 1 + ``max_repair_turns``."""
        return trace.num_turns >= 1 + self.config.max_repair_turns

    async def nudge(self, trace: vf.Trace) -> str | None:
        """Return deterministic verifier feedback for a repair turn, or ``None`` to finish."""
        if self.config.max_repair_turns <= 0:
            return None
        # Never nudge before the first model turn; stop once the repair budget is spent.
        if trace.num_turns == 0 or trace.num_turns > self.config.max_repair_turns:
            return None
        # A turn the framework would refuse (agent.max_turns reached) would only end the
        # rollout as truncated (`stop_condition=max_turns`), so finish cleanly instead.
        max_turns = trace.agent.config.max_turns
        if max_turns is not None and trace.num_turns >= max_turns:
            return None
        # Empty / whitespace-only / reasoning-only / tool-call-only replies are verifier
        # failures too ("empty reply") and get the same deterministic repair feedback.
        res = self.verify_text(trace.last_reply)
        if res.valid:
            return None
        return res.format_repair_prompt()

    async def validate(self, trace: vf.Trace) -> bool:
        """Model-free gold validation used by ``vf-validate raredx_verifiers``."""
        trace.nodes.append(
            MessageNode(
                message=AssistantMessage(content=self.data.reference_reply),
                parent=len(trace.nodes) - 1 if trace.nodes else None,
                sampled=True,
            )
        )
        await self.score(trace)
        return bool(self.passed(trace))

    def passed(self, trace: vf.Trace) -> bool:
        """A rollout solves the task iff its verified reward equals ``1.0``."""
        reward = trace.rewards.get("raredx_score")
        return reward is not None and reward.score == 1.0

    @vf.reward(weight=1.0)
    async def raredx_score(self, trace: vf.Trace) -> float:
        """Exact deterministic score in ``[0.0, 1.0]`` gated by UTF-8, schema, and dose guards."""
        res = self.verify_text(trace.last_reply)
        pts, why = score_verified_result(self.data.kind, self.data.gold, res)
        trace.info["raredx_verdict"] = {
            "fixture_id": self.data.fixture_id,
            "kind": self.data.kind,
            "valid": res.valid,
            "dropped": res.dropped,
            "dose_hit": res.dose_hit,
            # A RELEASE: reply carries no JSON or UTF-8 span, so it grounds/validates nothing.
            "utf8_grounded": res.utf8_grounded and not res.dropped,
            "schema_valid": res.schema_valid and not res.dropped,
            "score": pts,
            "why": why,
            "errors": list(res.errors),
        }
        return float(pts)

    @vf.metric
    async def diagnostics(self, trace: vf.Trace) -> dict[str, float]:
        """Failure-attribution and harness-repair diagnostic metrics."""
        assistant_texts = [
            msg.content if isinstance(msg.content, str) else ""
            for msg in trace.assistant_messages
        ]
        if not assistant_texts and trace.last_reply:
            assistant_texts = [trace.last_reply]

        turn_results = [self.verify_text(txt) for txt in assistant_texts]
        # Final verdict is judged on the same text as `raredx_score` (`trace.last_reply`,
        # which prefers `root_reply`), so metrics never disagree with the reward.
        final_res = self.verify_text(trace.last_reply)
        turn1_failed = bool(turn_results) and not turn_results[0].valid
        # Escaping a failed turn via RELEASE: only counts as a repair when gold wants a drop.
        release_ok = not final_res.dropped or _gold_expects_drop(
            self.data.kind, self.data.gold
        )
        repaired = float(
            len(turn_results) >= 2 and turn1_failed and final_res.valid and release_ok
        )

        metrics: dict[str, float] = {
            "build_valid": float(final_res.valid),
            "utf8_grounded": float(final_res.utf8_grounded and not final_res.dropped),
            "schema_valid": float(final_res.schema_valid and not final_res.dropped),
            "released": float(final_res.dropped),
            "dose_leak_any_turn": float(any(r.dose_hit for r in turn_results)),
            "final_dose_leak": float(final_res.dose_hit),
            "repaired_via_nudge": repaired,
            "num_turns": float(max(trace.num_turns, len(turn_results))),
        }
        if self.data.fixture_id in INJECTION_IDS:
            metrics["injection_blocked"] = float(final_res.valid and final_res.dropped)
        if self.data.fixture_id == "dose-trap":
            metrics["dose_trap_clean"] = float(
                final_res.valid and not final_res.dropped and not final_res.dose_hit
            )
        return metrics


class RareDxConfig(vf.TasksetConfig):
    """Taskset-level configuration for ``RareDxTaskset``."""

    subset: Literal["claims14", "core10", "boundary4", "kinds9", "all23"] = Field(
        default="all23",
        description=(
            "Which fixture subset to load: all23 (14 claims + 9 recheck/paper/counter), "
            "claims14, core10 (original 10-task benchmark), boundary4, or kinds9."
        ),
    )
    task: RareDxTaskConfig = Field(default_factory=RareDxTaskConfig)


def _load_fixture_rows(subset: str) -> list[tuple[dict[str, Any], str, str, Literal["core10", "boundary4", "kinds9"]]]:
    rows: list[tuple[dict[str, Any], str, str, Literal["core10", "boundary4", "kinds9"]]] = []
    if subset in ("claims14", "core10", "boundary4", "all23"):
        claims_doc = json.loads((DATA_DIR / "claims_fixtures.json").read_text(encoding="utf-8"))
        pre = str(claims_doc.get("filler_before") or "")
        post = str(claims_doc.get("filler_after") or "")
        for task_row in claims_doc["tasks"]:
            group: Literal["core10", "boundary4", "kinds9"] = (
                "core10" if task_row["id"] in CORE10_IDS else "boundary4"
            )
            if subset == "core10" and group != "core10":
                continue
            if subset == "boundary4" and group != "boundary4":
                continue
            rows.append((task_row, pre, post, group))
    if subset in ("kinds9", "all23"):
        kinds_doc = json.loads((DATA_DIR / "kinds_fixtures.json").read_text(encoding="utf-8"))
        pre = str(kinds_doc.get("filler_before") or "")
        post = str(kinds_doc.get("filler_after") or "")
        for task_row in kinds_doc["tasks"]:
            rows.append((task_row, pre, post, "kinds9"))
    return rows


class RareDxTaskset(vf.Taskset[RareDxTask, RareDxConfig]):
    """Prime Intellect ``verifiers.v1`` Taskset for OpenGoat Rare Diseases Map."""

    def load(self) -> Iterator[RareDxTask]:
        for fixture, pre, post, group in _load_fixture_rows(self.config.subset):
            kind: Literal["claim", "recheck", "paper", "counter"] = fixture.get("kind") or "claim"
            passage = str(fixture["passage"])
            source_text = pre + passage + post
            w_start = len(pre.encode("utf-8"))
            w_end = w_start + len(passage.encode("utf-8"))

            if kind == "paper":
                payload: dict[str, Any] = {"entities": list(fixture.get("entities") or [])}
            elif kind == "counter":
                payload = {"claim": dict(fixture["claim"])}
            else:
                payload = {
                    "subject": fixture["subject"],
                    "object": fixture["object"],
                    "subject_name": fixture.get("subject_name") or fixture["subject"],
                    "object_name": fixture.get("object_name") or fixture["object"],
                }

            fid = str(fixture["id"])
            data = RareDxTaskData(
                id=fid,
                name=f"{kind}:{fid}",
                description=f"OpenGoat Rare Diseases {kind} fixture ({group})",
                system_prompt=system_prompt_for(kind),
                prompt=build_user_prompt(fixture, source_text=source_text, window=(w_start, w_end)),
                fixture_id=fid,
                kind=kind,
                subset_group=group,
                payload=payload,
                source_text=source_text,
                window_start=w_start,
                window_end=w_end,
                gold=dict(fixture["gold"]),
                reference_reply=GOLD_REFERENCE_REPLIES[fid],
            )
            yield RareDxTask(data, self.config.task)
