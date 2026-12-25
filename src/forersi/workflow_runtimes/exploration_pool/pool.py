# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional SQLite and Markdown exploration lineage store (`ExplorationPool`).

`ExplorationPool` owns `<session>/explorations/lineage.sqlite3` and each item's `<id>-<label>/`
directory (`record.md` and `progress.md`). Active workflows open the pool in read-write mode to
register items, record reviews and measurements, and publish team slot occupancy; viewers such as
`WorkProgressApp` and `write_task_report` read consistent snapshots without mutating saved sessions.
"""

from __future__ import annotations

import builtins
import json
import math
import re
import sqlite3
import threading
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager, suppress
from os.path import samestat
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from loguru import logger

from forersi.utils.paths import remove_directory_tree, replace_path, write_private_text
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    StageEvaluationRecord,
)
from forersi.workflow_runtimes.exploration_pool.lineage_queries import build_comparison_catalog
from forersi.workflow_runtimes.exploration_pool.models import (
    EXPLORATION_DB_FILENAME,
    EXPLORATION_RECORD_FILENAME,
    EXPLORATIONS_DIR_NAME,
    PROGRESS_FILENAME,
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationItemStatus,
    SessionProgress,
    claim_uncovered_active_work_window,
    latest_closed_overlap_end,
    merge_closed_active_work_interval,
    progress_markdown,
)
from forersi.workflow_runtimes.exploration_pool.sqlite_store import (
    ADDITIVE_EXPLORATION_COLUMNS,
    CREATE_EXPLORATIONS_TABLE_SQL,
    INSERT_EXPLORATION_SQL,
    SQLITE_BUSY_TIMEOUT_SECONDS,
    UPDATE_EXPLORATION_SQL,
    allocate_item_workspace,
    ancestor_ids_for_parents,
    append_record_file,
    database_commit_token,
    downgrade_measurements_to_failed,
    item_from_row,
    next_evaluation_step,
    read_items,
    row_values,
    sync_progress_file,
    sync_report_json_measurements,
    validate_exploration_schema,
    validate_parent_links,
)
from forersi.workflow_runtimes.task_state import ReferenceLandmark, read_reference_landmarks
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = ["ExplorationPool"]


class ExplorationPool:
    """Own durable exploration lineage in SQLite and synchronized per-item Markdown records.

    Item lifecycle in the pool:
        add() [pending_confirmation | mature]
            --> update(status="approved" | "rejected")
            --> update(status="exploring")
            --> update(status="queued_for_experiment") --> update(status="experimenting")
            --> update(status="mature" | "retired")

    Every graph write executes inside `BEGIN IMMEDIATE` and pairs filesystem mutations
    (`record.md`, `progress.md`, directory renames) with an `ExitStack` rollback log so SQLite
    rows and item files stay consistent on failure.
    """

    next_evaluation_step = staticmethod(next_evaluation_step)
    read_items = staticmethod(read_items)
    append_record_file = staticmethod(append_record_file)

    def __init__(
        self,
        workspace: Path,
        *,
        read_only: bool = False,
        elapsed_clock: Callable[[], float] | None = None,
    ) -> None:
        """Bind `<workspace>/explorations`, initializing SQLite tables unless `read_only` is True.

        Called in read-write mode by `TaskPoolWorkflow` / `LeadCheckerPoolWorkflow` and in
        read-only mode by `WorkProgressApp` so inspecting a session never mutates disk.
        """
        self.workspace = workspace.resolve()
        self.directory = self.workspace / EXPLORATIONS_DIR_NAME
        self.database_path = self.directory / EXPLORATION_DB_FILENAME
        self.read_only = read_only
        self.elapsed_clock = elapsed_clock
        self.on_update: Callable[[], None] | None = None
        self.on_settled: Callable[[], None] | None = None
        self.cache_lock = threading.RLock()
        self.cached_token: tuple[object, ...] | None = None
        self.cached_all_items: tuple[ExplorationItem, ...] = ()
        self.cached_items_by_id: dict[str, ExplorationItem] = {}
        self.cached_catalog: tuple[dict[str, object], ...] | None = None
        self.cached_catalog_landmarks: tuple[ReferenceLandmark, ...] | None = None
        self.active_work_span_counts: dict[str, int] = {}
        self.closed_active_work_spans: dict[str, list[tuple[float, float]]] = {}
        self.progress_field_cache: dict[str, tuple[object, tuple[object, ...] | None]] = {}
        if not read_only:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.initialize_schema()

    # ------------------------------------------------------------------
    # Read-only queries, snapshot views, and path resolvers
    # ------------------------------------------------------------------

    def get(self, exploration_id: str) -> ExplorationItem:
        """Fetch one registered `ExplorationItem` by ID, raising `FileNotFoundError` if absent."""
        with self.cache_lock:
            self.refresh_snapshot_cache(require_db=True)
            cached = self.cached_items_by_id.get(exploration_id)
            if cached is None:
                raise FileNotFoundError(
                    f"Exploration {exploration_id!r} not found in {self.directory}"
                )
            return cached.model_copy(deep=True)

    def list(
        self,
        task_revision_number: int | None = None,
        *,
        statuses: Collection[ExplorationItemStatus] | None = None,
    ) -> builtins.list[ExplorationItem]:
        """Return matching exploration items in numeric-then-lexical ID order, or `[]` if no DB exists yet."""
        with self.cache_lock:
            try:
                items = self.refresh_snapshot_cache(require_db=False)
            except FileNotFoundError:
                return []
            return [
                item.model_copy(deep=True)
                for item in items
                if (
                    task_revision_number is None
                    or item.task_revision_number == task_revision_number
                )
                and (statuses is None or item.status in statuses)
            ]

    def is_empty(self) -> bool:
        """Return True when no exploration items (including baseline `#0`) have been registered yet."""
        with self.cache_lock:
            return len(self.refresh_snapshot_cache(require_db=False)) == 0

    def ancestor_ids(self, exploration_id: str) -> set[str]:
        """Return all direct and transitive ancestor IDs of `exploration_id` in this pool."""
        with self.cache_lock:
            self.refresh_snapshot_cache(require_db=True)
            item = self.cached_items_by_id.get(exploration_id)
            if item is None:
                raise FileNotFoundError(
                    f"Exploration {exploration_id!r} not found in {self.directory}"
                )
            ancestors: set[str] = set()
            frontier = list(item.parent_exploration_ids)
            while frontier:
                current = frontier.pop()
                if current in ancestors:
                    continue
                ancestors.add(current)
                parent_item = self.cached_items_by_id.get(current)
                if parent_item is not None:
                    frontier.extend(parent_item.parent_exploration_ids)
            return ancestors

    def comparison_catalog(
        self,
        landmarks: Sequence[ReferenceLandmark] | None = None,
    ) -> builtins.list[dict[str, object]]:
        """Return canonical comparison keys with `#0` baseline, strongest node, and external landmark gaps."""
        resolved_landmarks = (
            tuple(landmarks) if landmarks is not None else read_reference_landmarks(self.workspace)
        )
        with self.cache_lock:
            try:
                items = list(self.refresh_snapshot_cache(require_db=False))
            except FileNotFoundError:
                return []
            if not items:
                return []
            if self.cached_catalog is None or self.cached_catalog_landmarks != resolved_landmarks:
                self.cached_catalog = build_comparison_catalog(
                    items,
                    landmarks=resolved_landmarks,
                )
                self.cached_catalog_landmarks = resolved_landmarks
            return [dict(row) for row in self.cached_catalog]

    def read_progress(self) -> tuple[builtins.list[ExplorationItem], SessionProgress]:
        """Read a single transactional snapshot of all items and team scheduling metadata."""
        try:
            with self.connection() as database, database:
                database.execute("BEGIN")
                validate_exploration_schema(database)
                items = read_items(database, session_directory=self.directory.parent)
                row = database.execute("SELECT * FROM session_progress").fetchone()
                slots = (
                    None
                    if row["explorer_quota"] is None
                    else (row["active_explorers"], row["explorer_quota"])
                )
                return items, SessionProgress(
                    slots,
                    row["experiment_blocker"],
                    frozenset(json.loads(row["blocked_experiments"])),
                )
        except FileNotFoundError:
            return [], SessionProgress()

    def changes(self) -> Generator[bool]:
        """Yield True whenever another connection commits to the SQLite pool, or False if unchanged.

        Polling flow:
            stat DB file --> open connection --> poll `PRAGMA data_version` while inode matches
                +-- version changed     --> yield True
                +-- inode replaced      --> reopen connection against the new session DB
                +-- DB missing          --> yield True once on disappearance, then False
                +-- transient lock err  --> close, yield False, and resync on next poll
        """
        previous = None
        while True:
            try:
                identity = self.database_path.stat()
                # Invariant: SQLite `PRAGMA data_version` is connection-local; keep one connection
                # open across polls and reconnect only if a recreated session replaces the file inode.
                with self.connection(check_same_thread=False) as database:
                    previous = None
                    while samestat(identity, self.database_path.stat()):
                        version = database.execute("PRAGMA data_version").fetchone()[0]
                        changed = version != previous
                        previous = version
                        yield changed
            except FileNotFoundError:
                changed = previous is not None
                previous = None
                yield changed
            except sqlite3.OperationalError:
                yield False

    def archived_attempt_count(
        self,
        exploration_id: str,
        *,
        name: str | None = None,
    ) -> int:
        """Return the number of archived failed `experiment_report.attempt-*.json` files for `exploration_id`."""
        item_name = name if name is not None else self.get(exploration_id).name
        item_dir = self.item_directory(exploration_id, item_name)
        if not item_dir.is_dir():
            return 0
        return sum(1 for _ in item_dir.glob("experiment_report.attempt-*.json"))

    def sample_elapsed_seconds(self) -> float | None:
        """Return current active session runtime in seconds when a task clock or `elapsed.json` exists."""
        if self.elapsed_clock is not None:
            return max(0.0, float(self.elapsed_clock()))
        elapsed_file = self.workspace / "runtime" / "task" / "elapsed.json"
        try:
            data = json.loads(elapsed_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        raw = data.get("elapsed_seconds")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
            return float(raw)
        return None

    def item_directory(self, exploration_id: str, name: str) -> Path:
        """Return `<pool>/<encoded-id>-<sanitized-name>` for an exploration item's working files."""
        key = quote(exploration_id, safe="").replace(".", "%2E").replace("-", "%2D")
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]|[ .]+$', "-", name)
        return self.directory / f"{key}-{label}"

    def item_file(self, exploration_id: str, filename: str, *, name: str | None = None) -> Path:
        """Return the absolute path of `filename` inside `exploration_id`'s directory without following symlinks."""
        resolved_name = name if name is not None else self.get(exploration_id).name
        return (self.item_directory(exploration_id, resolved_name) / filename).absolute()

    def exploration_record_path(self, exploration_id: str, *, name: str | None = None) -> Path:
        """Return the absolute path to `exploration_id`'s `record.md` file."""
        return self.item_file(exploration_id, EXPLORATION_RECORD_FILENAME, name=name)

    # ------------------------------------------------------------------
    # Transactional graph & record mutations
    # ------------------------------------------------------------------

    def add(
        self,
        exploration: ExplorationItem,
        *,
        task_revision_number: int,
        record_entry: str = "",
        workspace_root: Path | None = None,
    ) -> str:
        """Register a new exploration node, write its Markdown files, and return its assigned ID.

        Called by `submit_exploration_item` when registering baseline `#0` or a candidate proposal.
        When `exploration.code_workspace_path` is `None` and `workspace_root` is supplied, allocates
        a matching `<workspace_root>/<id>-<name>/` directory atomically inside the same transaction.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> allocate next numeric ID (or check explicit ID uniqueness)
                --> validate acyclic parent links --> [optional] allocate `<workspace_root>/<id>-<name>`
                --> stamp active-runtime timing & evaluation step --> INSERT row into `explorations`
                --> create `<id>-<name>/` with `record.md` and `progress.md`
                --> COMMIT (or unwind created files via `ExitStack`) --> fire `on_update`
        """
        with self.write_transaction() as (database, undo):
            exploration_id = exploration.exploration_id
            if exploration_id is None:
                last = database.execute(
                    """SELECT exploration_id FROM explorations
                    WHERE exploration_id NOT GLOB '*[^0-9]*'
                    ORDER BY length(ltrim(exploration_id, '0')) DESC, ltrim(exploration_id, '0') DESC
                    LIMIT 1"""
                ).fetchone()
                exploration_id = str(int(last[0]) + 1) if last else "0"
            elif database.execute(
                "SELECT 1 FROM explorations WHERE exploration_id = ?",
                (exploration_id,),
            ).fetchone():
                raise FileExistsError(f"Exploration {exploration_id!r} already exists.")

            validate_parent_links(database, exploration_id, exploration.parent_exploration_ids)
            directory = self.item_directory(exploration_id, exploration.name)
            updates: dict[str, object] = {"exploration_id": exploration_id}
            if exploration.code_workspace_path is None and workspace_root is not None:
                allocated_ws = allocate_item_workspace(workspace_root, directory.name, undo)
                updates["code_workspace_path"] = str(allocated_ws)

            now = self.sample_elapsed_seconds()
            is_prior_settled_reuse = (
                bool(exploration.reused_from) and exploration.status in SETTLED_EXPLORATION_STATUSES
            )
            if (
                exploration.started_at_seconds is None
                and not is_prior_settled_reuse
                and now is not None
            ):
                updates["started_at_seconds"] = round(now, 3)
            if (
                exploration.measurements or exploration.experiment_result is not None
            ) and not is_prior_settled_reuse:
                raw_start = updates.get("started_at_seconds", exploration.started_at_seconds)
                start_ref = float(raw_start) if isinstance(raw_start, int | float) else 0.0
                if exploration.measured_at_seconds is None and now is not None:
                    updates["measured_at_seconds"] = round(max(now, start_ref), 3)
                if (
                    exploration.evaluation_step is None
                    and exploration.measurements
                    and exploration_id != BASELINE_ID
                ):
                    updates["evaluation_step"] = next_evaluation_step(database)
            if (
                exploration.status in SETTLED_EXPLORATION_STATUSES
                and exploration.completed_at_seconds is None
                and not is_prior_settled_reuse
                and now is not None
            ):
                raw_start = updates.get("started_at_seconds", exploration.started_at_seconds)
                raw_meas = updates.get("measured_at_seconds", exploration.measured_at_seconds)
                start_ref = float(raw_start) if isinstance(raw_start, int | float) else 0.0
                meas_ref = float(raw_meas) if isinstance(raw_meas, int | float) else 0.0
                updates["completed_at_seconds"] = round(max(now, meas_ref, start_ref), 3)

            item = exploration.model_copy(update=updates)
            item.task_revision_number = task_revision_number
            database.execute(INSERT_EXPLORATION_SQL, row_values(item))

            directory.mkdir(mode=0o700)
            undo.callback(directory.rmdir)
            record = directory / EXPLORATION_RECORD_FILENAME
            write_private_text(record, record_entry.rstrip("\n") + "\n" if record_entry else "")
            undo.callback(record.unlink)
            progress = directory / PROGRESS_FILENAME
            write_private_text(progress, progress_markdown(item))
            undo.callback(progress.unlink)

        exploration.exploration_id = exploration_id
        exploration.task_revision_number = task_revision_number
        if item.code_workspace_path is not None:
            exploration.code_workspace_path = item.code_workspace_path
        exploration.started_at_seconds = item.started_at_seconds
        exploration.measured_at_seconds = item.measured_at_seconds
        exploration.completed_at_seconds = item.completed_at_seconds
        exploration.active_work_seconds = item.active_work_seconds
        exploration.active_work_started_at_seconds = item.active_work_started_at_seconds
        exploration.evaluation_step = item.evaluation_step
        is_settled_insert = item.status in SETTLED_EXPLORATION_STATUSES and not item.cleanup_pending
        if is_settled_insert and self.on_settled is not None:
            with logger.catch(message="Exploration settled but settlement notification failed"):
                self.on_settled()
        return exploration_id

    def update(
        self,
        exploration_id: str,
        changes: Mapping[str, object] | None = None,
        *,
        reset_experiment: Literal["retry", "advance"] | None = None,
        record_entry: str | None = None,
        parent_entries: Mapping[str, str] | None = None,
        **fields: object,
    ) -> ExplorationItem:
        """Update an exploration node, refresh `progress.md`, and append optional item/parent records.

        Pass `reset_experiment="advance"` to archive the completed stage into
        `prior_stage_evaluations` and `experiment_report.stage-<k>-<tag>.{json,md}`, or
        `reset_experiment="retry"` to archive the superseded attempt as
        `experiment_report.attempt-<n>.{json,md}` while resetting current-round evaluation fields.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> merge & validate `ExplorationItem` --> recheck parent DAG & ancestors
                --> stamp evaluation completion / node settlement timing --> UPDATE `explorations` row
                --> rename item directory if `name` changed --> rewrite `progress.md` if changed
                --> append `record_entry` and attributed follow-ups on ancestor items
                --> COMMIT (or truncate/restore files via `ExitStack`) --> fire `on_update`
        """
        if not (changes or fields or record_entry or parent_entries or reset_experiment):
            return self.get(exploration_id)
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            merged_changes: dict[str, object] = {}
            if reset_experiment is not None:
                merged_changes.update(self._reset_experiment_round(item, reset_experiment, undo))
            merged_changes.update({**(changes or {}), **fields})
            now = self.sample_elapsed_seconds()
            is_prior_settled_reuse = (
                bool(merged_changes.get("reused_from", item.reused_from))
                and item.status in SETTLED_EXPLORATION_STATUSES
            )
            if (
                item.started_at_seconds is None
                and "started_at_seconds" not in merged_changes
                and not is_prior_settled_reuse
                and now is not None
            ):
                merged_changes["started_at_seconds"] = round(now, 3)

            candidate = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    **merged_changes,
                    "exploration_id": exploration_id,
                }
            )
            recording_eval = (
                ("measurements" in merged_changes or "experiment_result" in merged_changes)
                and bool(candidate.measurements or candidate.experiment_result)
                and (
                    candidate.measurements != item.measurements
                    or candidate.experiment_result != item.experiment_result
                )
            )
            timing_patches: dict[str, object] = {}
            if recording_eval and not is_prior_settled_reuse:
                if "measured_at_seconds" not in merged_changes and now is not None:
                    timing_patches["measured_at_seconds"] = round(
                        max(now, candidate.started_at_seconds or 0.0), 3
                    )
                if (
                    "evaluation_step" not in merged_changes
                    and candidate.measurements
                    and exploration_id != BASELINE_ID
                ):
                    timing_patches["evaluation_step"] = next_evaluation_step(database)
            timing_patches.update(
                self._settle_candidate_timing_and_spans(
                    exploration_id,
                    item=item,
                    candidate=candidate,
                    merged_changes=merged_changes,
                    now=now,
                    is_prior_settled_reuse=is_prior_settled_reuse,
                    measured_at_override=timing_patches.get("measured_at_seconds"),
                    undo=undo,
                )
            )

            updated = candidate.model_copy(update=timing_patches) if timing_patches else candidate
            parents = self.resolve_validated_parent_entries(
                database,
                exploration_id=exploration_id,
                previous_parents=item.parent_exploration_ids,
                updated_parents=updated.parent_exploration_ids,
                parent_entries=parent_entries,
            )
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            previous_dir = self.item_directory(exploration_id, item.name)
            directory = self.item_directory(exploration_id, updated.name)
            if directory != previous_dir:
                replace_path(previous_dir, directory)
                undo.callback(replace_path, directory, previous_dir)
            sync_progress_file(directory, item, updated, undo)
            if record_entry:
                append_record_file(directory / EXPLORATION_RECORD_FILENAME, record_entry, undo)
            self.append_parent_followups(exploration_id, directory, parents, undo)
        became_reclaimable = (
            updated.status in SETTLED_EXPLORATION_STATUSES
            and not updated.cleanup_pending
            and (item.status not in SETTLED_EXPLORATION_STATUSES or item.cleanup_pending)
        )
        if became_reclaimable and self.on_settled is not None:
            with logger.catch(message="Exploration settled but settlement notification failed"):
                self.on_settled()
        return updated

    def _reset_experiment_round(
        self,
        item: ExplorationItem,
        mode: Literal["retry", "advance"],
        undo: ExitStack,
    ) -> dict[str, object]:
        """Archive active `experiment_report.{json,md}` and reset current-round fields under the write lock."""
        if item.cleanup_pending:
            raise ValueError(
                "Confirm experiment resource cleanup before starting another evaluation round."
            )
        if item.status != "exploring":
            raise ValueError(
                f"Can only {mode} an 'exploring' node (got status={item.status!r} on #{item.exploration_id})."
            )

        assert item.exploration_id is not None
        directory = self.item_directory(item.exploration_id, item.name)
        report_json = directory / EXPERIMENT_REPORT_FILENAME
        report_md = directory / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        has_report_files = report_json.is_file() or report_md.is_file()
        had_evaluation = bool(
            item.experiment_result
            or item.measurements
            or item.experiment_duration_seconds is not None
            or item.execution_mode is not None
            or has_report_files
        )

        changes: dict[str, object] = {
            "status": "exploring",
            "experiment_result": None,
            "experiment_summary": None,
            "measurements": [],
            "measured_at_seconds": None,
            "evaluation_step": None,
            "experiment_duration_seconds": None,
            "experiment_unit_seconds": None,
            "execution_mode": None,
            "startup_load_seconds": None,
            "active_eval_seconds": None,
            "profile_paths": [],
            "experiment_commands": [],
            "estimated_seconds": None,
            "verified_workspace_fingerprint": None,
            "analysis_summary": None,
            "adopted_conditions": [],
        }

        archive_stem: str | None = None
        if mode == "advance":
            if had_evaluation:
                history = item.prior_stage_evaluations
                stage_number = history[-1].stage + 1 if history else 1
                duration_secs = max(0, item.experiment_duration_seconds or 0)
                unit_secs = (
                    max(0, item.experiment_unit_seconds)
                    if item.experiment_unit_seconds is not None
                    else (
                        duration_secs * max(1, item.required_units) if duration_secs > 0 else None
                    )
                )
                stage = StageEvaluationRecord(
                    stage=stage_number,
                    duration_seconds=duration_secs,
                    unit_seconds=unit_secs,
                    measured_at_seconds=item.measured_at_seconds,
                    evaluation_step=item.evaluation_step,
                    execution_mode=item.execution_mode,
                    startup_load_seconds=item.startup_load_seconds,
                    active_eval_seconds=item.active_eval_seconds,
                    profile_paths=list(item.profile_paths),
                    measurements=list(item.measurements),
                )
                changes["prior_stage_evaluations"] = [*history, stage]
                if has_report_files:
                    tag = f"{stage.duration_seconds}s" if stage.duration_seconds else "exploratory"
                    base_stem = f"experiment_report.stage-{stage.stage}-{tag}"
                    archive_stem = base_stem
                    collision_idx = 2
                    while (directory / f"{archive_stem}.json").exists() or (
                        directory / f"{archive_stem}.md"
                    ).exists():
                        archive_stem = f"{base_stem}-{collision_idx}"
                        collision_idx += 1
        elif has_report_files:
            attempt = 1
            while (directory / f"experiment_report.attempt-{attempt}.json").exists() or (
                directory / f"experiment_report.attempt-{attempt}.md"
            ).exists():
                attempt += 1
            archive_stem = f"experiment_report.attempt-{attempt}"

        if archive_stem is not None:
            for report in (report_json, report_md):
                if report.is_file():
                    archive = directory / f"{archive_stem}{report.suffix}"
                    replace_path(report, archive)
                    undo.callback(replace_path, archive, report)

        return changes

    def append_record(self, exploration_id: str, record_entry: str) -> None:
        """Append Markdown working notes to `record.md` under SQLite's write lock."""
        with self.write_transaction(notify=False, invalidate_items=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            path = self.item_directory(exploration_id, item.name) / EXPLORATION_RECORD_FILENAME
            append_record_file(path, record_entry, undo)

    def remove_unsettled_baseline(self) -> bool:
        """Delete an unsettled `#0` row when zero derived nodes exist so a new team can recreate `#0`."""
        if self.read_only or not self.database_path.is_file():
            return False
        removed_dir: Path | None = None
        with self.write_transaction() as (database, _undo):
            try:
                baseline = self.fetch_item(database, BASELINE_ID)
            except FileNotFoundError:
                return False
            if baseline.status in SETTLED_EXPLORATION_STATUSES:
                return False
            has_other = (
                database.execute(
                    "SELECT 1 FROM explorations WHERE exploration_id != ? LIMIT 1",
                    (BASELINE_ID,),
                ).fetchone()
                is not None
            )
            if has_other:
                return False
            database.execute(
                "DELETE FROM explorations WHERE exploration_id = ?",
                (BASELINE_ID,),
            )
            self.active_work_span_counts.pop(BASELINE_ID, None)
            self.closed_active_work_spans.pop(BASELINE_ID, None)
            removed_dir = self.item_directory(BASELINE_ID, baseline.name)
        if removed_dir is not None and removed_dir.is_dir():
            remove_directory_tree(removed_dir, ignore_errors=True)
        return True

    def invalidate_measurements(
        self,
        exploration_id: str,
        reason: str,
        *,
        conditions: Collection[str] | None = None,
        retire: bool = False,
        pending_analysis_summary: str | None = None,
        pending_reusable_contributions: Sequence[str] | None = None,
        checker_name: str | None = None,
        checker_model: str | None = None,
    ) -> builtins.list[str]:
        """Mark distorted `"valid"` or `"reference"` measurements on `exploration_id` as `"failed"`.

        When no `"valid"` or `"reference"` measurement remains on `exploration_id` across active or
        prior stages, archives unverified `analysis_summary`, `experiment_summary`, and
        `reusable_contributions` into `record.md` and clears those promotional fields atomically so
        both `Checker` and `Watchdog` invalidation paths leave identical failed-trace lineage without
        leaking invalidated performance claims into `frontier_brief.md` or `report.md`.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> rewrite matching `"valid"`/`"reference"` rows to `status="failed", value=None`
                --> strip invalidated conditions from `adopted_conditions` (retiring non-`#0` nodes when
                    `retire=True` or when a `mature` node is left without valid metrics/adopted conditions)
                --> archive & clear unverified claims when zero `"valid"`/`"reference"` rows remain
                --> rewrite `experiment_report*.json`, append note to `record.md`, & sync `progress.md`
                --> COMMIT --> fire `on_update`
        """
        clean_reason = " ".join(reason.split()).strip()
        if not clean_reason:
            raise ValueError("Measurement invalidation requires a non-empty reason.")
        target_conds = (
            {c.strip() for c in conditions if c and c.strip()} if conditions is not None else None
        )

        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            (
                new_measurements,
                new_prior_evals,
                affected_conditions,
                active_changed,
                prior_changed,
            ) = downgrade_measurements_to_failed(
                item.measurements,
                item.prior_stage_evaluations,
                tag_prefix="invalidated",
                reason=clean_reason,
                target_conditions=target_conds,
            )
            has_remaining_active_valid = any(m.status == "valid" for m in new_measurements)
            has_remaining_active_usable = any(
                m.status in ("valid", "reference") for m in new_measurements
            )
            has_remaining_prior_usable = any(
                m.status in ("valid", "reference")
                for stage in new_prior_evals
                for m in stage.measurements
            )
            all_usable_gone = not has_remaining_active_usable and not has_remaining_prior_usable

            orig_analysis = (
                pending_analysis_summary
                if pending_analysis_summary is not None
                else (item.analysis_summary or "")
            ).strip()
            orig_exp_summary = (item.experiment_summary or "").strip()
            orig_stop_reason = (item.branch_stop_reason or "").strip()
            raw_contributions = (
                pending_reusable_contributions
                if pending_reusable_contributions is not None
                else item.reusable_contributions
            )
            orig_contributions = [
                " ".join(entry.split()) for entry in raw_contributions if str(entry).strip()
            ]
            needs_claim_scrub = all_usable_gone and bool(
                orig_analysis or orig_exp_summary or orig_contributions
            )
            needs_status_or_checker = (
                (retire and exploration_id != BASELINE_ID)
                or checker_name is not None
                or checker_model is not None
            )
            if (
                not active_changed
                and not prior_changed
                and not needs_claim_scrub
                and not needs_status_or_checker
            ):
                return []

            affected_set = set(affected_conditions)
            remaining_adopted = (
                []
                if (all_usable_gone or not has_remaining_active_valid)
                else [c for c in item.adopted_conditions if c not in affected_set]
            )
            remaining_verified_fp = (
                item.verified_workspace_fingerprint if has_remaining_active_usable else None
            )
            new_status = item.status
            new_stop_reason = item.branch_stop_reason
            if exploration_id != BASELINE_ID:
                if retire:
                    new_status = "retired"
                    new_stop_reason = clean_reason
                elif (
                    item.status == "mature"
                    and not remaining_adopted
                    and not has_remaining_active_valid
                ):
                    new_status = "retired"
                    new_stop_reason = (
                        f"Demoted after all valid measurements were invalidated: {clean_reason}"
                    )
                elif all_usable_gone and new_status in SETTLED_EXPLORATION_STATUSES:
                    new_stop_reason = clean_reason

            new_analysis_summary = (
                orig_analysis or None
                if pending_analysis_summary is not None
                else item.analysis_summary
            )
            new_experiment_summary = item.experiment_summary
            new_reusable_contributions = (
                orig_contributions
                if pending_reusable_contributions is not None
                else list(item.reusable_contributions)
            )
            if all_usable_gone:
                new_analysis_summary = None
                new_experiment_summary = None
                new_reusable_contributions = []

            candidate = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    "exploration_id": exploration_id,
                    "status": new_status,
                    "branch_stop_reason": new_stop_reason,
                    "measurements": new_measurements,
                    "prior_stage_evaluations": new_prior_evals,
                    "adopted_conditions": remaining_adopted,
                    "verified_workspace_fingerprint": remaining_verified_fp,
                    "analysis_summary": new_analysis_summary,
                    "experiment_summary": new_experiment_summary,
                    "reusable_contributions": new_reusable_contributions,
                    "checker_name": (
                        checker_name if checker_name is not None else item.checker_name
                    ),
                    "checker_model": (
                        checker_model if checker_model is not None else item.checker_model
                    ),
                }
            )
            now = self.sample_elapsed_seconds()
            is_prior_settled_reuse = (
                bool(item.reused_from) and item.status in SETTLED_EXPLORATION_STATUSES
            )
            timing_patches = self._settle_candidate_timing_and_spans(
                exploration_id,
                item=item,
                candidate=candidate,
                merged_changes={},
                now=now,
                is_prior_settled_reuse=is_prior_settled_reuse,
                measured_at_override=None,
                undo=undo,
            )
            updated = candidate.model_copy(update=timing_patches) if timing_patches else candidate
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            directory = self.item_directory(exploration_id, updated.name)
            sync_report_json_measurements(
                directory,
                new_measurements,
                new_prior_evals,
                active_changed=active_changed,
                prior_changed=prior_changed,
                undo=undo,
            )
            cond_clause = (
                f" ({', '.join(f'`{c}`' for c in affected_conditions)})"
                if affected_conditions
                else ""
            )
            note_sections = [
                f"Measurements invalidated to `failed`{cond_clause}: {clean_reason}",
            ]
            if all_usable_gone:
                if orig_analysis:
                    note_sections.append(f"Original analysis: {orig_analysis}")
                if orig_exp_summary and orig_exp_summary != orig_analysis:
                    note_sections.append(f"Original experiment summary: {orig_exp_summary}")
                if orig_stop_reason and orig_stop_reason not in (
                    orig_analysis,
                    orig_exp_summary,
                    clean_reason,
                    new_stop_reason or "",
                ):
                    note_sections.append(f"Original stop note: {orig_stop_reason}")
                if orig_contributions:
                    note_sections.append(
                        "Unverified contributions:\n"
                        + "\n".join(f"- {c}" for c in orig_contributions)
                    )
            append_record_file(
                directory / EXPLORATION_RECORD_FILENAME,
                "\n" + "\n\n".join(note_sections) + "\n",
                undo,
            )
            sync_progress_file(directory, item, updated, undo)
        became_reclaimable = (
            updated.status in SETTLED_EXPLORATION_STATUSES
            and not updated.cleanup_pending
            and (item.status not in SETTLED_EXPLORATION_STATUSES or item.cleanup_pending)
        )
        if became_reclaimable and self.on_settled is not None:
            with logger.catch(message="Exploration settled but settlement notification failed"):
                self.on_settled()
        return affected_conditions

    def _settle_candidate_timing_and_spans(
        self,
        exploration_id: str,
        *,
        item: ExplorationItem,
        candidate: ExplorationItem,
        merged_changes: Mapping[str, object],
        now: float | None,
        is_prior_settled_reuse: bool,
        measured_at_override: object,
        undo: ExitStack,
    ) -> dict[str, object]:
        """Stamp `completed_at_seconds` and fold any open 1D active-work span when `candidate` settles."""
        if candidate.status not in SETTLED_EXPLORATION_STATUSES:
            return {}
        timing_patches: dict[str, object] = {}
        if (
            item.status not in SETTLED_EXPLORATION_STATUSES
            and "completed_at_seconds" not in merged_changes
            and not is_prior_settled_reuse
            and now is not None
        ):
            raw_meas = (
                measured_at_override
                if measured_at_override is not None
                else candidate.measured_at_seconds
            )
            meas_ref = float(raw_meas) if isinstance(raw_meas, int | float) else 0.0
            timing_patches["completed_at_seconds"] = round(
                max(now, meas_ref, candidate.started_at_seconds or 0.0), 3
            )
        previous_span_count = self.active_work_span_counts.get(exploration_id, 0)
        previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
        if candidate.active_work_started_at_seconds is not None:
            span_start = float(candidate.active_work_started_at_seconds)
            span_delta = 0.0
            if now is not None and math.isfinite(now):
                end_val = round(max(span_start, now), 3)
                span_delta, merged_intervals = claim_uncovered_active_work_window(
                    previous_intervals,
                    span_start,
                    end_val,
                )
                self.closed_active_work_spans[exploration_id] = merged_intervals
            if (
                now is not None
                and math.isfinite(now)
                and "active_work_seconds" not in merged_changes
            ):
                timing_patches["active_work_seconds"] = round(
                    float(candidate.active_work_seconds or 0.0) + span_delta, 3
                )
            timing_patches["active_work_started_at_seconds"] = None
        self.active_work_span_counts.pop(exploration_id, None)

        def restore_settle_spans() -> None:
            if previous_span_count > 0:
                self.active_work_span_counts[exploration_id] = previous_span_count
            self.restore_closed_active_work_spans(exploration_id, previous_intervals)

        undo.callback(restore_settle_spans)
        return timing_patches

    # ------------------------------------------------------------------
    # 1D active-work span tracking and session progress mutations
    # ------------------------------------------------------------------

    def clear_open_active_work_spans(self) -> None:
        """Fold any open active-work spans from a prior process or pause into `active_work_seconds`."""
        if self.read_only:
            return
        self.active_work_span_counts.clear()
        self.closed_active_work_spans.clear()
        if not any(item.active_work_started_at_seconds is not None for item in self.list()):
            return
        now = self.sample_elapsed_seconds()
        with self.write_transaction(notify=False) as (database, undo):
            open_rows = database.execute(
                "SELECT exploration_id FROM explorations "
                "WHERE active_work_started_at_seconds IS NOT NULL"
            ).fetchall()
            for row in open_rows:
                exploration_id = str(row["exploration_id"])
                item = self.fetch_item(database, exploration_id)
                span_start = item.active_work_started_at_seconds
                if span_start is None:
                    continue
                updates: dict[str, object] = {"active_work_started_at_seconds": None}
                if now is not None and math.isfinite(now):
                    end_cap = (
                        min(now, float(item.completed_at_seconds))
                        if exploration_id != BASELINE_ID
                        and item.status in SETTLED_EXPLORATION_STATUSES
                        and item.completed_at_seconds is not None
                        and float(item.completed_at_seconds) >= float(span_start)
                        else now
                    )
                    delta = max(0.0, end_cap - float(span_start))
                    updates["active_work_seconds"] = round(
                        float(item.active_work_seconds or 0.0) + delta, 3
                    )
                self.persist_active_work_updates(database, undo, exploration_id, item, updates)

    def begin_active_work_span(
        self,
        exploration_id: str | None,
        *,
        started_at_elapsed: float | None = None,
        allow_settled: bool = False,
    ) -> None:
        """Open or reference-count a 1D active-work span on `exploration_id` on the session clock."""
        if not exploration_id or self.read_only:
            return
        previous_count = self.active_work_span_counts.get(exploration_id, 0)
        start_ts = (
            float(started_at_elapsed)
            if started_at_elapsed is not None
            else self.sample_elapsed_seconds()
        )
        if previous_count > 0:
            if started_at_elapsed is not None and start_ts is not None and math.isfinite(start_ts):
                self.extend_active_work_span_start(
                    exploration_id,
                    start_ts,
                    allow_settled=allow_settled,
                )
            self.active_work_span_counts[exploration_id] = previous_count + 1
            return
        with suppress(FileNotFoundError), self.write_transaction(notify=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if not allow_settled and item.status in SETTLED_EXPLORATION_STATUSES:
                return
            previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            self.active_work_span_counts[exploration_id] = 1

            def restore_begin_state() -> None:
                self.active_work_span_counts.pop(exploration_id, None)
                self.restore_closed_active_work_spans(exploration_id, previous_intervals)

            undo.callback(restore_begin_state)
            if start_ts is not None and math.isfinite(start_ts):
                requested_start = round(max(0.0, start_ts), 3)
                overlap_end = latest_closed_overlap_end(previous_intervals, requested_start)
                open_start = (
                    max(requested_start, overlap_end)
                    if overlap_end is not None
                    else requested_start
                )
                pre_credit = 0.0
                if open_start > requested_start:
                    pre_credit, merged_intervals = claim_uncovered_active_work_window(
                        previous_intervals,
                        requested_start,
                        open_start,
                    )
                    self.closed_active_work_spans[exploration_id] = merged_intervals
                updates: dict[str, object] = {}
                if item.active_work_started_at_seconds is None:
                    updates["active_work_started_at_seconds"] = open_start
                if pre_credit > 0.0:
                    updates["active_work_seconds"] = round(
                        float(item.active_work_seconds or 0.0) + pre_credit, 3
                    )
                if (backdated := self.backdated_started_at(item, requested_start)) is not None:
                    updates["started_at_seconds"] = backdated
                if updates:
                    self.persist_active_work_updates(
                        database,
                        undo,
                        exploration_id,
                        item,
                        updates,
                        sync_progress=pre_credit > 0.0,
                    )

    def extend_active_work_span_start(
        self,
        exploration_id: str | None,
        started_at_elapsed: float,
        *,
        allow_settled: bool = False,
    ) -> None:
        """Widen an already-open 1D active-work span start backward to `started_at_elapsed`."""
        if not exploration_id or self.read_only or not math.isfinite(started_at_elapsed):
            return
        requested_start = round(max(0.0, float(started_at_elapsed)), 3)
        with suppress(FileNotFoundError), self.write_transaction(notify=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if (
                not allow_settled and item.status in SETTLED_EXPLORATION_STATUSES
            ) or item.active_work_started_at_seconds is None:
                return
            current_open = float(item.active_work_started_at_seconds)
            if requested_start >= current_open:
                return
            previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            undo.callback(self.restore_closed_active_work_spans, exploration_id, previous_intervals)
            overlap_end = latest_closed_overlap_end(
                previous_intervals,
                requested_start,
                upper_bound=current_open,
            )
            new_open = min(
                current_open,
                max(requested_start, overlap_end) if overlap_end is not None else requested_start,
            )
            pre_credit = 0.0
            if new_open > requested_start:
                pre_credit, merged_intervals = claim_uncovered_active_work_window(
                    previous_intervals,
                    requested_start,
                    new_open,
                )
                self.closed_active_work_spans[exploration_id] = merged_intervals
            updates: dict[str, object] = {"active_work_started_at_seconds": new_open}
            if pre_credit > 0.0:
                updates["active_work_seconds"] = round(
                    float(item.active_work_seconds or 0.0) + pre_credit, 3
                )
            if (backdated := self.backdated_started_at(item, requested_start)) is not None:
                updates["started_at_seconds"] = backdated
            self.persist_active_work_updates(
                database,
                undo,
                exploration_id,
                item,
                updates,
                sync_progress=pre_credit > 0.0,
                require_open_span=True,
            )

    def end_active_work_span(
        self,
        exploration_id: str | None,
        *,
        ended_at_elapsed: float | None = None,
    ) -> None:
        """Close one reference on `exploration_id`'s 1D active-work span; credit only on `1 -> 0`."""
        if not exploration_id or self.read_only:
            return
        current_count = self.active_work_span_counts.get(exploration_id, 0)
        remaining = max(0, current_count - 1)
        if remaining > 0:
            self.active_work_span_counts[exploration_id] = remaining
            return
        end_ts = (
            float(ended_at_elapsed)
            if ended_at_elapsed is not None
            else self.sample_elapsed_seconds()
        )
        previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
        self.active_work_span_counts.pop(exploration_id, None)

        def restore_span_state() -> None:
            if current_count > 0:
                self.active_work_span_counts[exploration_id] = current_count
            self.restore_closed_active_work_spans(exploration_id, previous_intervals)

        with suppress(FileNotFoundError), self.write_transaction() as (database, undo):
            undo.callback(restore_span_state)
            item = self.fetch_item(database, exploration_id)
            span_start = item.active_work_started_at_seconds
            if span_start is None:
                return
            updates: dict[str, object] = {"active_work_started_at_seconds": None}
            if end_ts is not None and math.isfinite(end_ts):
                end_val = round(max(float(span_start), end_ts), 3)
                claimed, merged_intervals = claim_uncovered_active_work_window(
                    previous_intervals,
                    float(span_start),
                    end_val,
                )
                self.closed_active_work_spans[exploration_id] = merged_intervals
                updates["active_work_seconds"] = round(
                    float(item.active_work_seconds or 0.0) + claimed, 3
                )
            self.persist_active_work_updates(database, undo, exploration_id, item, updates)

    def claim_active_work_segment(
        self,
        exploration_id: str,
        started_clock: float,
        ended_clock: float,
        *,
        max_seconds: float | None = None,
        earliest_started_at: float | None = None,
        notify: bool = True,
    ) -> float:
        """Claim uncovered 1D active-work seconds on `exploration_id` within `[started_clock, ended_clock]`."""
        if (
            not exploration_id
            or self.read_only
            or not math.isfinite(started_clock)
            or not math.isfinite(ended_clock)
        ):
            return 0.0
        segment_start = max(0.0, float(started_clock))
        segment_end = float(ended_clock)
        if segment_end <= segment_start:
            return 0.0
        with suppress(FileNotFoundError), self.write_transaction(notify=notify) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if exploration_id != BASELINE_ID and item.status in SETTLED_EXPLORATION_STATUSES:
                if (
                    item.completed_at_seconds is None
                    or float(item.completed_at_seconds) <= segment_start
                ):
                    return 0.0
                segment_end = min(segment_end, float(item.completed_at_seconds))
                if segment_end <= segment_start:
                    return 0.0
            previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            effective_intervals = previous_intervals
            if item.active_work_started_at_seconds is not None:
                open_start = float(item.active_work_started_at_seconds)
                if open_start < segment_end:
                    effective_intervals = merge_closed_active_work_interval(
                        previous_intervals,
                        open_start,
                        segment_end,
                    )
            claimed, _ = claim_uncovered_active_work_window(
                effective_intervals,
                segment_start,
                segment_end,
                max_seconds=max_seconds,
            )
            if claimed <= 0.0:
                return 0.0
            closed_cap = (
                min(segment_end, float(item.active_work_started_at_seconds))
                if item.active_work_started_at_seconds is not None
                else segment_end
            )
            _, new_closed = claim_uncovered_active_work_window(
                previous_intervals,
                segment_start,
                closed_cap,
                max_seconds=claimed,
            )
            self.closed_active_work_spans[exploration_id] = new_closed
            undo.callback(self.restore_closed_active_work_spans, exploration_id, previous_intervals)
            updates: dict[str, object] = {
                "active_work_seconds": round(float(item.active_work_seconds or 0.0) + claimed, 3)
            }
            backdate_ref = (
                float(earliest_started_at)
                if earliest_started_at is not None and math.isfinite(earliest_started_at)
                else segment_start
            )
            if (backdated := self.backdated_started_at(item, backdate_ref)) is not None:
                updates["started_at_seconds"] = backdated
            self.persist_active_work_updates(database, undo, exploration_id, item, updates)
            return claimed
        return 0.0

    def set_experiment_blocker(
        self,
        reason: str | None,
        blocked_items: Collection[str] = (),
    ) -> None:
        """Publish or clear a team-wide exploration/experiment blocker in `session_progress`."""
        if self.read_only:
            return
        normalized_reason = reason.strip() if reason and reason.strip() else None
        if normalized_reason is None and not self.database_path.is_file():
            return
        if not self.database_path.exists():
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.initialize_schema()
        normalized_blocked = (
            tuple(sorted({eid.strip() for eid in blocked_items if eid and eid.strip()}))
            if normalized_reason is not None
            else ()
        )
        expected = (normalized_reason, normalized_blocked)
        if self.progress_field_unchanged("experiment_blocker", expected):
            return
        with self.write_transaction(
            notify=False,
            invalidate_items=False,
            progress_field="experiment_blocker",
            progress_value=expected,
        ) as (database, _undo):
            database.execute(
                "UPDATE session_progress SET experiment_blocker = ?, blocked_experiments = ? WHERE id = 1",
                (normalized_reason, json.dumps(list(normalized_blocked))),
            )

    @staticmethod
    def backdated_started_at(
        item: ExplorationItem,
        candidate_start: float | None,
    ) -> float | None:
        """Return a clamped earlier `started_at_seconds` when `item` is eligible for backdating."""
        if (
            candidate_start is None
            or not math.isfinite(candidate_start)
            or (item.reused_from is not None and item.status in SETTLED_EXPLORATION_STATUSES)
            or item.started_at_seconds is None
        ):
            return None
        clamped = round(max(0.0, float(candidate_start)), 3)
        return clamped if clamped < float(item.started_at_seconds) else None

    def persist_active_work_updates(
        self,
        database: sqlite3.Connection,
        undo: ExitStack,
        exploration_id: str,
        item: ExplorationItem,
        updates: Mapping[str, object],
        *,
        sync_progress: bool = True,
        require_open_span: bool = False,
    ) -> None:
        """Write active-work timing fields onto `explorations` and optionally refresh `progress.md`."""
        updated = item.model_copy(update=dict(updates))
        where_clause = (
            "WHERE exploration_id = ? AND active_work_started_at_seconds IS NOT NULL"
            if require_open_span
            else "WHERE exploration_id = ?"
        )
        database.execute(
            f"UPDATE explorations SET "
            f"active_work_seconds = ?, active_work_started_at_seconds = ?, started_at_seconds = ? "
            f"{where_clause}",
            (
                updated.active_work_seconds,
                updated.active_work_started_at_seconds,
                updated.started_at_seconds,
                exploration_id,
            ),
        )
        if sync_progress:
            directory = self.item_directory(exploration_id, updated.name)
            sync_progress_file(directory, item, updated, undo, only_if_exists=True)

    def restore_closed_active_work_spans(
        self,
        exploration_id: str,
        previous_intervals: builtins.list[tuple[float, float]],
    ) -> None:
        """Restore `closed_active_work_spans[exploration_id]` when a SQLite transaction rolls back."""
        if previous_intervals:
            self.closed_active_work_spans[exploration_id] = previous_intervals
        else:
            self.closed_active_work_spans.pop(exploration_id, None)

    def progress_field_unchanged(self, field_name: str, expected_value: object) -> bool:
        """Return True when `session_progress` already holds `expected_value` at the current commit token."""
        with self.cache_lock:
            cached = self.progress_field_cache.get(field_name)
            return (
                cached is not None
                and cached[0] == expected_value
                and cached[1] is not None
                and database_commit_token(self.database_path) == cached[1]
            )

    # ------------------------------------------------------------------
    # SQLite connections, write transactions, caching, and schema setup
    # ------------------------------------------------------------------

    @contextmanager
    def connection(self, *, check_same_thread: bool = True) -> Generator[sqlite3.Connection]:
        """Open a SQLite connection (`ro` for viewers, `rwc` for workflow writers) and close on exit."""
        mode = "ro" if self.read_only else "rwc"
        uri = f"{self.database_path.resolve().as_uri()}?mode={mode}"
        try:
            connection = sqlite3.connect(
                uri,
                uri=True,
                timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
                check_same_thread=check_same_thread,
            )
        except sqlite3.OperationalError as error:
            if self.read_only and not self.database_path.exists():
                raise FileNotFoundError(self.database_path) from error
            raise
        with closing(connection) as database:
            database.row_factory = sqlite3.Row
            yield database

    @contextmanager
    def write_transaction(
        self,
        *,
        notify: bool = True,
        invalidate_items: bool = True,
        progress_field: Literal["explorer_slots", "experiment_blocker"] | None = None,
        progress_value: object = None,
    ) -> Generator[tuple[sqlite3.Connection, ExitStack]]:
        """Run a `BEGIN IMMEDIATE` transaction paired with an `ExitStack` that rolls back file edits on error."""
        if self.read_only:
            raise PermissionError("Cannot modify a read-only exploration pool.")
        pre_token: tuple[object, ...] | None = None
        post_token: tuple[object, ...] | None = None
        external_write_seen = False
        with self.connection() as database, ExitStack() as undo:
            database.execute("BEGIN IMMEDIATE")
            pre_data_version: int | None = None
            if not invalidate_items:
                pre_token = database_commit_token(self.database_path)
                pre_data_version = int(database.execute("PRAGMA data_version").fetchone()[0])
            yield database, undo
            database.commit()
            undo.pop_all()
            if not invalidate_items:
                # Non-blocking WAL truncate (`busy_timeout = 0`) keeps `post_token` aligned with
                # post-close disk state when idle without ever blocking on concurrent readers.
                try:
                    database.execute("PRAGMA busy_timeout = 0")
                    with suppress(sqlite3.OperationalError):
                        database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                finally:
                    with suppress(sqlite3.OperationalError):
                        database.execute(
                            f"PRAGMA busy_timeout = {int(SQLITE_BUSY_TIMEOUT_SECONDS * 1000)}"
                        )
                post_token = database_commit_token(self.database_path)
                post_data_version = int(database.execute("PRAGMA data_version").fetchone()[0])
                external_write_seen = (
                    pre_data_version is None or post_data_version != pre_data_version
                )
        with self.cache_lock:
            if invalidate_items or external_write_seen:
                self.cached_token = None
                self.cached_catalog = None
                self.cached_catalog_landmarks = None
                self.progress_field_cache.clear()
            else:
                if (
                    self.cached_token is not None
                    and pre_token is not None
                    and self.cached_token == pre_token
                    and post_token is not None
                ):
                    self.cached_token = post_token
                for field_key in ("explorer_slots", "experiment_blocker"):
                    if progress_field == field_key:
                        self.progress_field_cache[field_key] = (progress_value, post_token)
                    else:
                        prior = self.progress_field_cache.get(field_key)
                        if (
                            prior is not None
                            and pre_token is not None
                            and prior[1] == pre_token
                            and post_token is not None
                        ):
                            self.progress_field_cache[field_key] = (prior[0], post_token)
                        elif prior is not None:
                            self.progress_field_cache[field_key] = (prior[0], None)
        if notify and self.on_update is not None:
            # Error Kernel: a report hook runs after COMMIT and must never trigger caller rollback.
            with logger.catch(message="Exploration committed but update notification failed"):
                self.on_update()

    def refresh_snapshot_cache(self, *, require_db: bool) -> tuple[ExplorationItem, ...]:
        """Refresh `cached_all_items` and `cached_items_by_id` when the SQLite/WAL commit token changes."""
        token = database_commit_token(self.database_path)
        if token is None and not self.database_path.exists():
            self.cached_token = None
            self.cached_all_items = ()
            self.cached_items_by_id = {}
            self.cached_catalog = None
            self.cached_catalog_landmarks = None
            if require_db and self.read_only:
                raise FileNotFoundError(self.database_path)
            if not self.read_only:
                with self.connection() as database:
                    items = tuple(read_items(database, session_directory=self.directory.parent))
                self.cached_all_items = items
                self.cached_items_by_id = {
                    item.exploration_id: item for item in items if item.exploration_id is not None
                }
                self.cached_catalog = None
                self.cached_catalog_landmarks = None
                self.cached_token = database_commit_token(self.database_path)
                return self.cached_all_items
            return ()
        if token is not None and token == self.cached_token:
            return self.cached_all_items
        with self.connection() as database:
            items = tuple(read_items(database, session_directory=self.directory.parent))
            post_token = database_commit_token(self.database_path)
        self.cached_all_items = items
        self.cached_items_by_id = {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        self.cached_catalog = None
        self.cached_catalog_landmarks = None
        self.cached_token = post_token if post_token == token else None
        return self.cached_all_items

    def fetch_item(self, database: sqlite3.Connection, exploration_id: str) -> ExplorationItem:
        """Decode one `ExplorationItem` inside `database`'s active transaction."""
        row = database.execute(
            "SELECT * FROM explorations WHERE exploration_id = ?",
            (exploration_id,),
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Exploration {exploration_id!r} not found in {self.directory}")
        return item_from_row(row, session_directory=self.directory.parent)

    def resolve_validated_parent_entries(
        self,
        database: sqlite3.Connection,
        *,
        exploration_id: str,
        previous_parents: builtins.list[str],
        updated_parents: builtins.list[str],
        parent_entries: Mapping[str, str] | None,
    ) -> dict[str, tuple[ExplorationItem, str]]:
        """Validate changed `parent_exploration_ids` and resolve ancestor rows for `parent_entries`."""
        if updated_parents != previous_parents:
            validate_parent_links(database, exploration_id, updated_parents)
        resolved: dict[str, tuple[ExplorationItem, str]] = {}
        if parent_entries:
            ancestors = ancestor_ids_for_parents(database, updated_parents)
            for parent_id, entry in parent_entries.items():
                if parent_id not in ancestors:
                    raise ValueError(
                        f"Exploration {parent_id!r} is not an ancestor of {exploration_id!r}."
                    )
                resolved[parent_id] = (self.fetch_item(database, parent_id), entry)
        return resolved

    def append_parent_followups(
        self,
        exploration_id: str,
        child_directory: Path,
        parents: Mapping[str, tuple[ExplorationItem, str]],
        undo: ExitStack,
    ) -> None:
        """Append attributed follow-up comparison notes onto ancestor `record.md` files."""
        for parent_id, (parent, entry) in parents.items():
            parent_directory = self.item_directory(parent_id, parent.name)
            link = f"../{quote(child_directory.name)}/{EXPLORATION_RECORD_FILENAME}"
            append_record_file(
                parent_directory / EXPLORATION_RECORD_FILENAME,
                f"\n**Follow-up from [exploration #{exploration_id}]({link}):**\n\n{entry}\n",
                undo,
            )

    def initialize_schema(self) -> None:
        """Create SQLite tables, indexes, and missing `progress.md` summaries on writable startup."""
        with self.connection() as database, database:
            with suppress(sqlite3.OperationalError):
                database.execute("PRAGMA journal_mode=WAL")
                database.execute("PRAGMA synchronous=NORMAL")
            database.execute("BEGIN IMMEDIATE")
            database.execute(CREATE_EXPLORATIONS_TABLE_SQL)
            existing_cols = {
                row["name"]
                for row in database.execute("PRAGMA table_info(explorations)").fetchall()
            }
            added_active_work_col = "active_work_seconds" not in existing_cols
            for col_name, col_def in ADDITIVE_EXPLORATION_COLUMNS.items():
                if col_name not in existing_cols:
                    database.execute(f"ALTER TABLE explorations ADD COLUMN {col_name} {col_def}")
            if added_active_work_col:
                now = self.sample_elapsed_seconds()
                if now is not None:
                    database.execute(
                        "UPDATE explorations "
                        "SET active_work_seconds = ROUND(MAX(0.0, ? - started_at_seconds), 3) "
                        "WHERE active_work_seconds IS NULL "
                        "AND reused_from IS NULL "
                        "AND started_at_seconds IS NOT NULL "
                        "AND status NOT IN ('mature', 'retired', 'rejected')",
                        (now,),
                    )
            validate_exploration_schema(database)
            database.execute(
                """CREATE TABLE IF NOT EXISTS session_progress (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_explorers INTEGER,
                    explorer_quota NUMERIC,
                    experiment_blocker TEXT,
                    blocked_experiments TEXT NOT NULL DEFAULT '[]'
                )"""
            )
            database.execute("INSERT OR IGNORE INTO session_progress (id) VALUES (1)")
            database.execute(
                """CREATE INDEX IF NOT EXISTS numeric_exploration_ids ON explorations
                (length(ltrim(exploration_id, '0')), ltrim(exploration_id, '0'))
                WHERE exploration_id NOT GLOB '*[^0-9]*'"""
            )
            for row in database.execute("SELECT * FROM explorations"):
                path = self.item_directory(row["exploration_id"], row["name"]) / PROGRESS_FILENAME
                text = progress_markdown(item_from_row(row))
                if not path.exists() or path.read_text(encoding="utf-8") != text:
                    write_private_text(path, text)
