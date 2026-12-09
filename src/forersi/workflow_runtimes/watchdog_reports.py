# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped store and ordered publication index for Watchdog Markdown reports."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

from forersi.utils.paths import write_private_text

WATCHDOG_DIR_NAME = "watchdog"


class WatchdogReports:
    """Own flat review Markdown files and `<session>/watchdog/published.json`.

    Publication lifecycle:
        start_review(member_name, number) --> allocate `<session>/watchdog/<member>-review-<number>.md`
            --> Watchdog writes Markdown report at its assigned path
            --> publish(report_path, review_target) --> validate & append to `published.json`
            --> list() --> return existing `.md` reports in publication order for viewers & future reviews
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind `<session_directory>/watchdog` without touching disk on construction.

        Instantiated by `WatchdogAgent` for writing and by `WorkProgressApp` for read-only
        inspection so opening a session viewer never creates directories in saved sessions.
        """
        self.directory = session_directory.resolve() / WATCHDOG_DIR_NAME
        self.index = self.directory / "published.json"

    def start_review(self, member_name: str, number: int) -> Path:
        """Allocate and return `<session>/watchdog/<member_name>-review-<number>.md` for one review turn.

        Called by `WatchdogAgent.review_progress` before prompting the Watchdog; rejects
        names that traverse outside `self.directory` and reuses an unpublished path if an
        earlier run interrupted mid-review.
        """
        report_path = self.directory / f"{member_name}-review-{number}.md"
        if report_path.resolve() != report_path or report_path.parent != self.directory:
            raise ValueError(f"Invalid Watchdog review path: {report_path}")
        published = set(self.published_names())
        if report_path.name in published:
            raise FileExistsError(
                f"Watchdog review #{number} for {member_name} has already been published: {report_path}"
            )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return report_path

    def publish(self, report_path: Path, review_target: Path | None = None) -> Path:
        """Validate a non-empty Markdown report inside `self.directory` and record it in `published.json`.

        Called by the `submit_watchdog_report` MCP tool and returns the resolved report path.
        """
        # Stage 1: Verify `report_path` is an absolute, non-empty `.md` file matching `review_target`.
        if not report_path.is_absolute():
            raise ValueError("Submit the absolute path of the report you wrote.")
        path = report_path.resolve()
        target_matches = review_target is None or path == review_target.resolve()
        if not (
            target_matches
            and path.is_relative_to(self.directory)
            and path.suffix.lower() == ".md"
            and path.is_file()
        ):
            expected = review_target if review_target is not None else self.directory
            raise ValueError(f"Write the Markdown report at {expected} before submitting its path.")
        if not path.read_text(encoding="utf-8").strip():
            raise ValueError("Write the review findings before submitting an empty report.")

        # Stage 2: Append the relative POSIX path once to `published.json`.
        names = self.published_names()
        name = path.relative_to(self.directory).as_posix()
        if name in names:
            raise ValueError("This report has already been published.")
        names.append(name)
        write_private_text(self.index, json.dumps(names, ensure_ascii=False, indent=2) + "\n")
        return path

    def list(self) -> list[Path]:
        """Return resolved paths of published `.md` reports in submission order, skipping missing/linked files.

        Consumed by `WatchdogAgent.review_progress` (prior review context) and `WorkProgressApp`.
        """
        paths = (self.directory / name for name in self.published_names())
        return [
            path
            for path in paths
            if path.is_relative_to(self.directory)
            and path.resolve() == path
            and path.suffix.lower() == ".md"
            and path.is_file()
        ]

    def published_names(self) -> builtins.list[str]:
        """Read relative report paths from `published.json`, returning `[]` before the first report."""
        if self.index.resolve().parent != self.directory:
            raise ValueError("The report index must belong to this session's watchdog directory.")
        try:
            loaded = json.loads(self.index.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        if not isinstance(loaded, list) or not all(isinstance(item, str) for item in loaded):
            raise ValueError(f"Watchdog report index must be a list of strings: {self.index}")
        return loaded
