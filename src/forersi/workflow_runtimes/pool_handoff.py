# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only handoff section assembly over `Task`, `ExplorationPool`, and session ledgers.

Preserves complete active task goals, stop conditions, non-superseded operator directives across
all revisions of `operator_intent.md`, decision-ledger rationales, and falsified dead-end causes
without arbitrary mid-sentence character chopping.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.turn1_briefing import HandoffSection

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_task_pool_handoff_sections",
    "extract_recent_decision_ledger_lines",
    "extract_recent_operator_intent_lines",
    "extract_recent_retired_ledger_entries",
]


def build_task_pool_handoff_sections(
    workflow: TaskPoolWorkflow,
    agent: BaseAgent,
    *,
    intent_path: Path,
    ledger_path: Path,
) -> tuple[HandoffSection, ...]:
    """Assemble full task directives, decision ledger entries, and pool history for non-blind roles."""
    if agent.role_name == "Checker":
        return ()
    sections: list[HandoffSection] = []
    directive_lines: list[str] = []
    if (current_rev := workflow.task.current_task) is not None:
        intent_exists = intent_path.is_file()
        if intent_exists:
            directive_lines.append(
                f"- Active task revision: r{current_rev.revision_number} "
                f"(`{current_rev.revision_file_path.resolve()}`)"
            )
        else:
            full_goal = " ".join(current_rev.task_submission.goal.split())
            directive_lines.append(
                f"- Task r{current_rev.revision_number} "
                f"(`{current_rev.revision_file_path.resolve()}`): {full_goal}"
            )
        stops = current_rev.task_submission.constraints.stop_conditions
        if stops:
            joined_stops = "; ".join(
                " ".join(str(cond).split()) for cond in stops if str(cond).strip()
            )
            if joined_stops:
                directive_lines.append(f"- Stop conditions: {joined_stops}")
        comments = current_rev.task_submission.task_comments
        if comments and not intent_exists:
            for comment in comments:
                cleaned_comment = " ".join(str(comment).split())
                if cleaned_comment:
                    directive_lines.append(f"- Task comment: {cleaned_comment}")
    directive_lines.extend(extract_recent_operator_intent_lines(intent_path))
    if directive_lines:
        sections.append(("Task Requirements & Notes", tuple(directive_lines)))

    history_lines, covered_ids = extract_recent_decision_ledger_lines(ledger_path)
    with suppress(OSError, sqlite3.Error, ValueError):
        pool_items = workflow.exploration_pool.list()
        mature_items = [
            item
            for item in pool_items
            if item.exploration_id
            and item.status == "mature"
            and item.exploration_id not in covered_ids
        ]
        for item in mature_items[-6:]:
            adopted = (
                ", ".join(item.adopted_conditions)
                if item.adopted_conditions
                else "stepping-stone/base"
            )
            clean_name = " ".join(item.name.split())
            history_lines.append(
                f"- Mature #{item.exploration_id} {clean_name} (adopted: {adopted})"
            )
        retired_items = [
            item
            for item in pool_items
            if item.exploration_id
            and item.status == "retired"
            and item.exploration_id not in covered_ids
        ]
        for item in retired_items[-6:]:
            why = " ".join(
                (
                    item.branch_stop_reason
                    or item.analysis_summary
                    or item.experiment_summary
                    or "retired"
                ).split()
            )
            clean_name = " ".join(item.name.split())
            history_lines.append(f"- Retired #{item.exploration_id} {clean_name}: {why}")
    if history_lines:
        sections.append(("Frontier & Rejected Paths", tuple(history_lines)))
    return tuple(sections)


def extract_recent_operator_intent_lines(intent_path: Path) -> list[str]:
    """Return a single-owner pointer and revision index for `operator_intent.md` without inline duplication."""
    if not intent_path.is_file():
        return []
    with suppress(OSError):
        resolved = intent_path.resolve()
        raw_bytes = resolved.read_bytes()
        if not raw_bytes:
            return []
        raw = raw_bytes.decode("utf-8", errors="replace").strip()
        if not raw:
            return []
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        session_dir = resolved.parents[1] if len(resolved.parents) >= 2 else resolved.parent
        state_path = (
            session_dir / WorkflowConfig.RUNTIME_DIR_NAME / ".operator-intent-revision.json"
        )
        revision = 0
        if state_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
                payload = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get("revision"), int):
                    revision = max(0, int(payload["revision"]))
        rev_clause = f"revision={revision}, " if revision > 0 else ""
        headings = [
            " ".join(line.strip()[3:].split())
            for line in raw.splitlines()
            if line.strip().startswith("## [")
        ]
        entries_clause = (
            f"; entries: {', '.join(f'`{h}`' for h in headings[-4:])}" if headings else ""
        )
        return [
            (
                f"- Task requirements (`{resolved}`, {rev_clause}"
                f"sha256=`{digest}`, {len(raw_bytes):,} bytes{entries_clause}): "
                "delivered in full on Turn 1 and re-injected automatically after any context "
                "compaction, rotation, reset, or task update; re-open on disk anytime you want "
                "to check exact wording."
            )
        ]
    return []


def _parse_ledger_header(head: str) -> tuple[str, str, str]:
    """Split `'<id> <title> (<outcome>, <stamp>)'` into `(candidate_id, title, outcome)`."""
    cand_id, _, rest = head.partition(" ")
    cand_id = cand_id.strip()
    rest = rest.strip()
    if not rest.endswith(")"):
        return cand_id, rest, ""
    depth = 0
    open_idx = -1
    for idx in range(len(rest) - 1, -1, -1):
        ch = rest[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                open_idx = idx
                break
    if open_idx == -1:
        return cand_id, rest, ""
    title = rest[:open_idx].strip()
    meta = rest[open_idx + 1 : -1].strip()
    outcome = meta.rsplit(",", 1)[0].strip() if "," in meta else meta
    return cand_id, title, outcome


def _parse_decision_ledger_entries(ledger_path: Path) -> list[tuple[str, str, str, str, str]]:
    """Return `(candidate_id, title, outcome, details_text, formatted_line)` for ledger entries."""
    if not ledger_path.is_file():
        return []
    parsed: list[tuple[str, str, str, str, str]] = []
    with suppress(OSError):
        raw = ledger_path.read_text(encoding="utf-8", errors="replace")
        entries = [part.strip() for part in f"\n{raw}".split("\n## #")[1:] if part.strip()]
        for entry in entries:
            entry_lines = [row.strip() for row in entry.splitlines() if row.strip()]
            if not entry_lines:
                continue
            head = " ".join(entry_lines[0].split())
            cand_id, title, outcome = _parse_ledger_header(head)
            details = [
                " ".join(row.lstrip("- ").split())
                for row in entry_lines[1:5]
                if row.startswith("- ")
            ]
            details_text = " | ".join(details)
            joined = f": {details_text}" if details_text else ""
            parsed.append((cand_id, title, outcome, details_text, f"- #{head}{joined}"))
    return parsed


def extract_recent_decision_ledger_lines(
    ledger_path: Path,
    *,
    max_entries: int = 8,
) -> tuple[list[str], set[str]]:
    """Return `(summary_lines, covered_candidate_ids)` from tail entries of `decision_ledger.md`."""
    entries = _parse_decision_ledger_entries(ledger_path)[-max_entries:]
    lines = [formatted for _, _, _, _, formatted in entries]
    covered_ids = {cand_id for cand_id, _, _, _, _ in entries if cand_id}
    return lines, covered_ids


def extract_recent_retired_ledger_entries(
    ledger_path: Path,
    *,
    max_entries: int = 6,
) -> list[tuple[str, str, str, str]]:
    """Return tail `(candidate_id, title, rationale, formatted_line)` for retired/rejected entries."""
    retired = [
        (cand_id, title, details_text, formatted)
        for cand_id, title, outcome, details_text, formatted in _parse_decision_ledger_entries(
            ledger_path
        )
        if outcome.lower().startswith(("retired", "rejected"))
    ]
    return retired[-max_entries:]
