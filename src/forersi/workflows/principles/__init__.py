# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-source two-tier principle library packaged across all ForeRSI workflow layers.

Tier 1 (`core_principles.j2`) provides the compact always-on core included by workflow prompt
templates via `{% include "principles/core_principles.j2" %}`. Tier 2 provides standalone topic
principle files resolved strictly by disk path (`resolve_principle_paths`) so agents read only
the standards relevant to their current task without inflating prompts.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

__all__ = [
    "PRINCIPLES_DIR",
    "PrincipleTopic",
    "resolve_principle_paths",
]

PRINCIPLES_DIR = Path(__file__).resolve().parent

type PrincipleTopic = Literal[
    "core",
    "eval",
    "oversight",
    "ui_copy",
    "code_style",
    "code_review",
    "decisions",
]

WHEEL_TOPIC_FILENAMES: dict[PrincipleTopic, str] = {
    "core": "core_principles.j2",
    "eval": "eval_and_velocity.md",
    "oversight": "oversight_and_hygiene.md",
    "ui_copy": "ui_and_copy.md",
    "code_style": "code_quality.md",
    "code_review": "blind_review.md",
}

REPO_DOC_OVERRIDES: dict[PrincipleTopic, str] = {
    "code_style": "docs/code-style.md",
    "code_review": "docs/code-review.md",
    "decisions": "docs/architecture-decisions.md",
}


def resolve_principle_paths(
    topics: Sequence[PrincipleTopic],
    *,
    repository_root: Path | None = None,
) -> tuple[Path, ...]:
    """Return deduplicated on-disk paths for `topics`, preferring repo `docs/` when available.

    Called by workflow agents and Socratic challenge builders so every layer references the
    exact same standalone standard files without copying prose into prompts.
    """
    resolved_root = repository_root.expanduser().resolve() if repository_root is not None else None
    paths: list[Path] = []
    seen: set[Path] = set()
    for topic in topics:
        candidate: Path | None = None
        if resolved_root is not None and topic in REPO_DOC_OVERRIDES:
            repo_doc = (resolved_root / REPO_DOC_OVERRIDES[topic]).resolve()
            if repo_doc.is_file():
                candidate = repo_doc
        if candidate is None and topic in WHEEL_TOPIC_FILENAMES:
            fallback = (PRINCIPLES_DIR / WHEEL_TOPIC_FILENAMES[topic]).resolve()
            if fallback.is_file():
                candidate = fallback
        if candidate is not None and candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)
    return tuple(paths)
