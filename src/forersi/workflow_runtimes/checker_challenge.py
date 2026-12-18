# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared workflow-neutral pre-edit Socratic challenge contract across all ForeRSI layers.

Provides a single Pydantic schema (`SocraticChallengeDecision`), pure file-path-only prompt
context builder (`build_challenge_prompt_context`), deterministic validation
(`validate_socratic_challenge`), and non-intrusive feedback formatter (`format_challenge_injection`)
so Layer 1, Layer 2, and Layer 3 `Checker` agents challenge any role at key lifecycle inflections
without injecting truncated transcript excerpts or introducing a new resident polling role.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.types import RequiredText

__all__ = [
    "MAX_CHALLENGE_QUESTIONS",
    "SOCRATIC_CHALLENGE_TEMPLATE",
    "SocraticChallengeDecision",
    "build_challenge_prompt_context",
    "format_challenge_injection",
    "validate_socratic_challenge",
]

MAX_CHALLENGE_QUESTIONS = 3
SOCRATIC_CHALLENGE_TEMPLATE = "principles/socratic_challenge.j2"


class SocraticChallengeDecision(BaseModel):
    """Structured submission for a fresh-context pre-edit Socratic challenge turn."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_socratic_challenge"

    inspected_paths: list[str] = Field(
        default_factory=list,
        description="Real on-disk primary files read during this challenge.",
    )
    questions: list[str] = Field(
        default_factory=list,
        description=(
            "Zero to three concise, premise-testing questions for the target worker. "
            "Return `[]` when the work is sound and needs no interruption."
        ),
    )
    focus_summary: RequiredText = Field(
        description="Single-line summary explaining why silence (`[]`) or these questions were chosen."
    )


def build_challenge_prompt_context(
    *,
    target_member: str,
    trigger_reason: str,
    task_file: Path | None = None,
    operator_intent_path: Path | None = None,
    operator_intent_paths: Sequence[Path | str] = (),
    principle_paths: Sequence[Path | str] = (),
    transcript_paths: Sequence[Path | str] = (),
    artifact_paths: Sequence[Path | str] = (),
) -> dict[str, object]:
    """Assemble strictly file-path-only context for `principles/socratic_challenge.j2`.

    Never reads or truncates transcript contents; passes only existing resolved paths so the
    challenging agent inspects primary evidence directly with its own file tools.
    """
    resolved_intents = normalize_existing_paths(
        (
            *(
                (operator_intent_path,)
                if operator_intent_path is not None
                else ()
            ),
            *operator_intent_paths,
        )
    )
    return {
        "target_member": target_member.strip() or "worker",
        "trigger_reason": trigger_reason.strip(),
        "task_file": str(task_file.resolve())
        if task_file is not None and task_file.is_file()
        else None,
        "operator_intent_path": resolved_intents[0] if resolved_intents else None,
        "operator_intent_paths": resolved_intents,
        "principle_paths": normalize_existing_paths(principle_paths),
        "transcript_paths": normalize_existing_paths(transcript_paths),
        "artifact_paths": normalize_existing_paths(artifact_paths),
        "step_tool": SocraticChallengeDecision.tool_name,
    }


def validate_socratic_challenge(
    decision: SocraticChallengeDecision,
    *,
    base_directory: Path | None = None,
    max_questions: int = MAX_CHALLENGE_QUESTIONS,
) -> SocraticChallengeDecision:
    """Validate bounded question count (`0..max_questions`) and real inspected file paths."""
    cleaned_questions = [item.strip() for item in decision.questions if item and item.strip()]
    if len(cleaned_questions) > max_questions:
        raise ToolError(
            f"Submit at most {max_questions} sharp challenge questions (got {len(cleaned_questions)}); "
            "keep only the highest-leverage premise or blind-spot checks."
        )
    verified_paths: list[str] = []
    for raw_path in decision.inspected_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate = Path(cleaned).expanduser()
        if not candidate.is_absolute() and base_directory is not None:
            candidate = base_directory / candidate
        if candidate.exists():
            verified_paths.append(str(candidate.resolve()))
    if not verified_paths:
        raise ToolError(
            "Inspect at least one real primary file on disk (transcript, task file, diff, or "
            "artifact) and list its path in `inspected_paths` before submitting."
        )
    return decision.model_copy(
        update={
            "inspected_paths": verified_paths,
            "questions": cleaned_questions,
            "focus_summary": decision.focus_summary.strip(),
        }
    )


def format_challenge_injection(
    decision: SocraticChallengeDecision,
    *,
    challenger_label: str = "Checker",
) -> str | None:
    """Format non-empty challenge questions as a concise worker message, or `None` when silent."""
    if not decision.questions:
        return None
    lines = [
        f"[{challenger_label} Socratic check] Before continuing, verify these premise questions "
        "against primary evidence (answer briefly or adjust course where warranted):"
    ]
    for index, question in enumerate(decision.questions, start=1):
        lines.append(f"{index}. {question}")
    return "\n".join(lines)


def normalize_existing_paths(raw_paths: Sequence[Path | str]) -> list[str]:
    """Return deduplicated resolved strings for paths that currently exist on disk."""
    resolved_paths: list[str] = []
    seen: set[str] = set()
    for entry in raw_paths:
        raw_text = str(entry).strip()
        if not raw_text:
            continue
        candidate = Path(raw_text).expanduser()
        if candidate.exists():
            normalized = str(candidate.resolve())
            if normalized not in seen:
                seen.add(normalized)
                resolved_paths.append(normalized)
    return resolved_paths
