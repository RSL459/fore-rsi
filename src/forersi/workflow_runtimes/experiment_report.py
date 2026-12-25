# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured experiment report models and local evidence citation verification.

Experimenters and external operators write structured metrics, profiling artifact paths, and
executed commands directly to `experiment_report.json` (`ExperimentReportSubmission`), with
`experiment_report.md` optional (auto-synthesizing a concise factual receipt when omitted).
`ExperimentLeaseTable` validates them into an `ExperimentReport` before persisting rows into
`ExplorationPool`, where `write_task_report` and `WorkProgressApp` compare candidates against
baseline `#0` and ancestor explorations.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    model_validator,
)

from forersi.workflow_runtimes.types import RequiredText, SingleLineText

__all__ = [
    "EXPERIMENT_REPORT_FILENAME",
    "EXPERIMENT_REPORT_MARKDOWN_FILENAME",
    "ExecutionMode",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "MetricTarget",
    "ParentMetricValue",
    "StageEvaluationRecord",
]

type ExecutionMode = Literal["hot_reload", "warm_reuse", "cold_start"]
type NonNegativeSeconds = Annotated[FiniteFloat, Field(ge=0)]

EXPERIMENT_REPORT_FILENAME = "experiment_report.json"
EXPERIMENT_REPORT_MARKDOWN_FILENAME = "experiment_report.md"
MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES = 1024 * 1024


class MetricTarget(BaseModel):
    """Canonical `(condition, metric, unit, direction)` key and optional expected target value."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    condition: SingleLineText = Field(
        description="Canonical workload, sample size, and concurrency condition name."
    )
    metric: SingleLineText = Field(
        description="Canonical metric name, including the statistic when relevant."
    )
    unit: SingleLineText
    direction: Literal["higher", "lower"]
    expected_value: FiniteFloat | None = Field(
        default=None,
        description=(
            "Optional pre-run predicted metric outcome for this specific candidate node on the "
            "condition actually requested for evaluation (`evaluation_mode='screen'` aligns to "
            "the fast-screen `reference` baseline; `evaluation_mode='full'` aligns to canonical "
            "full baselines), bounded by the targeted sub-component's measured cost or loss share "
            "in `target_profile.md`, diagnostic outputs (`shared/findings.json`), or `<5-15s` "
            "probes (omit on baseline #0; bugfix, parity-decoupling, or first-generation "
            "higher-ceiling / blind-spot-complementary stepping-stone nodes state honest expected "
            "post-fix, parity, or initial global values alongside the slice/activation gain to "
            "verify in artifacts/)."
        ),
    )

    def comparison_key(self) -> tuple[str, str, str, str]:
        """Return the 4-tuple comparison key shared with `reporting.comparison_key`."""
        return self.condition, self.metric, self.unit, self.direction


class ParentMetricValue(BaseModel):
    """Measured reference value for an ancestor exploration under the same condition and metric."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    exploration_id: RequiredText
    value: FiniteFloat
    evidence: RequiredText = Field(
        description="Source file or log reference for this parent value."
    )


class ExperimentMetricResult(BaseModel):
    """Single quantitative metric observation (or failed attempt) under one named condition."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        json_schema_extra={
            "examples": [
                {
                    "condition": "random workload, 32 requests, concurrency 1",
                    "metric": "output token throughput",
                    "unit": "tok/s",
                    "direction": "higher",
                    "status": "valid",
                    "value": 120.5,
                    "evidence": "example/candidate/metrics.json#output_throughput",
                    "parents": [
                        {
                            "exploration_id": "0",
                            "value": 100.2,
                            "evidence": "example/initial/metrics.json#output_throughput",
                        }
                    ],
                }
            ]
        },
    )

    condition: SingleLineText = Field(
        description=(
            "Name the dataset or workload, sample and execution conditions. Distinguish an exploratory "
            "slice from the canonical evaluation; reuse the exact name across comparable runs."
        )
    )
    metric: SingleLineText = Field(
        description="Metric name, including the statistic when relevant."
    )
    unit: SingleLineText
    direction: Literal["higher", "lower"]
    status: Literal["valid", "reference", "failed"] = Field(
        description="Comparable and meets task constraints, reference only, or a failed attempt, respectively.",
    )
    value: FiniteFloat | None = Field(
        default=None, description="Measured value; required for valid and absent for failed."
    )
    evidence: RequiredText = Field(
        description="Source file or log reference for the value or failed attempt."
    )
    parents: list[ParentMetricValue] = Field(
        default_factory=list,
        description="Ancestor configurations (such as baseline #0 or direct parents) actually measured under this row's condition, metric and unit.",
    )

    @model_validator(mode="after")
    def check_value(self) -> Self:
        """Enforce that `valid` rows carry a finite number and `failed` rows omit `value`."""
        if self.status == "valid" and self.value is None:
            raise ValueError("A valid measurement requires a value.")
        if self.status == "failed" and self.value is not None:
            raise ValueError("A failed measurement cannot have a value.")
        return self


class StageEvaluationRecord(BaseModel):
    """Archived measurements and completion timing from an earlier `advance_experiment` stage."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    stage: PositiveInt
    duration_seconds: int = Field(default=0, ge=0)
    unit_seconds: int | None = Field(default=None, ge=0)
    measured_at_seconds: FiniteFloat | None = Field(default=None, ge=0)
    evaluation_step: PositiveInt | None = None
    execution_mode: ExecutionMode | None = None
    startup_load_seconds: NonNegativeSeconds | None = None
    active_eval_seconds: NonNegativeSeconds | None = None
    profile_paths: list[RequiredText] = Field(default_factory=list)
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)


@dataclass(frozen=True)
class ExperimentReport:
    """Validated runtime representation of one exploration item's measurement outcome and cleanup status."""

    text: str
    summary: str | None
    resources_released: bool
    measurements: list[ExperimentMetricResult] = field(default_factory=list)
    experiment_commands: list[str] = field(default_factory=list)
    estimated_seconds: int | None = None
    execution_mode: ExecutionMode | None = None
    startup_load_seconds: float | None = None
    active_eval_seconds: float | None = None
    profile_paths: list[str] = field(default_factory=list)

    def validate_measurements(
        self,
        ancestor_ids: Collection[str],
        *,
        local_roots: Sequence[Path] = (),
        relative_base: Path | None = None,
    ) -> None:
        """Verify unique `(condition, metric)` keys, ancestor references, and local evidence paths.

        Called by `ExperimentSubflow.read_experiment_report` before accepting a report.

        Validation pipeline per `ExperimentMetricResult`:
            check unique (condition, metric) --> check unique & valid ancestor `parents` IDs
                --> verify candidate `evidence` path --> verify each parent's `evidence` path
        """
        seen: set[tuple[str, str]] = set()
        for measurement in self.measurements:
            # Stage 1: Reject duplicate metric rows within the same report.
            key = measurement.condition, measurement.metric
            if key in seen:
                raise ValueError(
                    f"Duplicate measurement for condition {measurement.condition!r} and metric {measurement.metric!r}."
                )
            seen.add(key)

            # Stage 2: Ensure parent comparisons reference distinct ancestors of this item.
            ids = [parent.exploration_id for parent in measurement.parents]
            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"Repeated parent comparison for condition {key[0]!r} and metric {key[1]!r}."
                )
            if unrelated := set(ids).difference(ancestor_ids):
                raise ValueError(
                    f"Not ancestors for {key[0]!r} / {key[1]!r}: {', '.join(sorted(unrelated))}."
                )

            # Stage 3: Verify any local session or workspace file paths cited as evidence exist on disk.
            validate_local_evidence(
                measurement.evidence, local_roots=local_roots, relative_base=relative_base
            )
            for parent in measurement.parents:
                validate_local_evidence(
                    parent.evidence, local_roots=local_roots, relative_base=relative_base
                )
        for profile_path in self.profile_paths:
            validate_local_profile_path(
                profile_path,
                local_roots=local_roots,
                relative_base=relative_base,
            )

    def parent_record_entries(self) -> dict[str, str]:
        """Format measured parent observations as attributed Markdown bullets keyed by `parent_id`.

        Passed to `ExplorationPool.update(parent_entries=...)` by `ExperimentSubflow.finish_measurement`
        so parent records link follow-up comparisons without altering parent `measurements`.
        """
        entries: dict[str, list[str]] = {}
        for measurement in self.measurements:
            for parent in measurement.parents:
                entries.setdefault(parent.exploration_id, []).append(
                    f"- {measurement.condition} / {measurement.metric}: {parent.value} "
                    f"{measurement.unit} — {parent.evidence}"
                )
        return {parent_id: "\n".join(lines) for parent_id, lines in entries.items()}


class ExperimentReportSubmission(BaseModel):
    """JSON schema for `experiment_report.json` (with optional companion `experiment_report.md`)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Concrete shell commands actually executed (or adjusted) for this experiment, in execution order.",
    )
    estimated_seconds: PositiveInt | None = Field(
        default=None,
        description="Pre-run wall-clock estimate in seconds determined by the Experimenter.",
    )
    execution_mode: ExecutionMode | None = Field(
        default=None,
        description=(
            "How this benchmark run launched: 'hot_reload' (in-place operator, hook, or weight "
            "hot-swap on a live resident service), 'warm_reuse' (back-to-back evaluation reusing "
            "an already-loaded resident service/container without cold reload), or 'cold_start' "
            "(full process launch and cold model/asset initialization)."
        ),
    )
    startup_load_seconds: NonNegativeSeconds | None = Field(
        default=None,
        description=(
            "Wall-clock seconds spent starting processes, compiling, or loading weights/assets "
            "before active benchmark scoring began (0.0 when already resident)."
        ),
    )
    active_eval_seconds: NonNegativeSeconds | None = Field(
        default=None,
        description=(
            "Wall-clock seconds spent in active benchmark workload execution after startup/load."
        ),
    )
    profile_paths: list[RequiredText] = Field(
        default_factory=list,
        description=(
            "Optional paths to profiling, trace, or diagnostic artifacts produced or updated "
            "during this evaluation (such as `artifacts/...` or `shared/findings.json`)."
        ),
    )
    experiment_summary: SingleLineText
    resources_released: bool
    measurements: list[ExperimentMetricResult]

    def synthesize_report_text(self) -> str:
        """Format a concise factual receipt when `experiment_report.md` is omitted or empty."""
        lines: list[str] = [self.experiment_summary.strip()]
        exec_bits: list[str] = []
        if self.execution_mode:
            exec_bits.append(f"mode `{self.execution_mode}`")
        if self.startup_load_seconds is not None:
            exec_bits.append(f"startup/load {float(self.startup_load_seconds):g}s")
        if self.active_eval_seconds is not None:
            exec_bits.append(f"active eval {float(self.active_eval_seconds):g}s")
        if exec_bits:
            lines.append("- Execution: " + ", ".join(exec_bits))
        if self.profile_paths:
            lines.append(
                "- Profile & diagnostic artifacts: "
                + ", ".join(f"`{p}`" for p in self.profile_paths)
            )
        if self.experiment_commands:
            lines.append(
                "- Executed commands: " + "; ".join(f"`{cmd}`" for cmd in self.experiment_commands)
            )
        for row in self.measurements:
            val_txt = "failed" if row.value is None else f"{row.value} {row.unit}".strip()
            lines.append(
                f"- `{row.condition} / {row.metric}`: {val_txt} "
                f"(`{row.status}`, evidence: `{row.evidence}`)"
            )
        return "\n".join(lines)

    def report_for(
        self,
        exploration_id: str,
        *,
        report_markdown_path: Path | None = None,
    ) -> ExperimentReport:
        """Convert this JSON submission (plus optional `experiment_report.md`) into an `ExperimentReport`."""
        if self.exploration_id != exploration_id:
            raise ValueError(
                f"This file must describe exploration {exploration_id!r}, not {self.exploration_id!r}."
            )
        report_text = ""
        if report_markdown_path is not None:
            if report_markdown_path.is_symlink():
                raise ValueError(f"Expected a regular file, not a symlink: {report_markdown_path}")
            if report_markdown_path.is_file():
                size = report_markdown_path.stat().st_size
                if size > MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES:
                    raise ValueError(
                        f"{report_markdown_path.name} ({size} bytes) exceeds the 1 MiB limit; "
                        "keep raw logs in artifacts/ or remote storage."
                    )
                report_text = report_markdown_path.read_text(encoding="utf-8").strip()
        if not report_text:
            report_text = self.synthesize_report_text()
        return ExperimentReport(
            report_text,
            self.experiment_summary,
            self.resources_released,
            self.measurements,
            self.experiment_commands,
            self.estimated_seconds,
            self.execution_mode,
            float(self.startup_load_seconds) if self.startup_load_seconds is not None else None,
            float(self.active_eval_seconds) if self.active_eval_seconds is not None else None,
            list(self.profile_paths),
        )


def validate_local_evidence(
    evidence: str,
    *,
    local_roots: Sequence[Path],
    relative_base: Path | None = None,
) -> None:
    """Verify that explicit local file citations under `local_roots` or `artifacts/` exist on disk.

    Called by `ExperimentReport.validate_measurements` and `submit_exploration_update`.
    Absolute paths outside `local_roots` (for example remote cluster logs) and free-form
    prose notes are left to human/Checker review; paths under `local_roots` or relative
    `artifacts/...` paths under `relative_base` must resolve within bounds and exist.
    """
    resolved_roots = tuple(root.resolve() for root in local_roots)
    resolved_base = relative_base.resolve() if relative_base is not None else None
    missing: Path | None = None

    for reference in evidence_path_candidates(evidence):
        path = Path(strip_evidence_locator(reference))
        try:
            if path.is_absolute():
                candidate = path.resolve()
                if not any(candidate.is_relative_to(root) for root in resolved_roots):
                    continue
            elif resolved_base is not None and path.parts and path.parts[0] == "artifacts":
                candidate = (resolved_base / path).resolve()
                if not candidate.is_relative_to(resolved_base):
                    raise ValueError(f"Evidence path escapes the item directory: {reference}")
            else:
                continue
            if candidate.exists():
                return
            missing = candidate
        except OSError:
            continue

    if missing is not None:
        raise ValueError(f"Evidence path does not exist: {missing}")


REMOTE_LOCATOR_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|[A-Za-z0-9._@-]{2,}:(?![\\/]))")


def validate_local_profile_path(
    profile_path: str,
    *,
    local_roots: Sequence[Path],
    relative_base: Path | None = None,
) -> None:
    """Verify that local `profile_paths` entries (`artifacts/...`, `shared/...`, or local roots) exist."""
    raw = strip_evidence_locator(profile_path.strip().strip("`\"'"))
    if not raw or REMOTE_LOCATOR_RE.match(raw):
        return
    resolved_roots = tuple(root.resolve() for root in local_roots)
    resolved_base = relative_base.resolve() if relative_base is not None else None
    path = Path(raw)
    if path.is_absolute():
        candidate = path.resolve()
        if (
            any(candidate.is_relative_to(root) for root in resolved_roots)
            and not candidate.exists()
        ):
            raise ValueError(f"Profile path does not exist: {candidate}")
        return

    allowed_bases: list[Path] = []
    if resolved_base is not None:
        allowed_bases.append(resolved_base)
    for root in resolved_roots:
        if root not in allowed_bases:
            allowed_bases.append(root)
    if not allowed_bases:
        return

    if resolved_base is not None and path.parts and path.parts[0] == "artifacts":
        candidate = (resolved_base / path).resolve()
        if not candidate.is_relative_to(resolved_base):
            raise ValueError(f"Profile path escapes the item directory: {profile_path}")
        if not candidate.exists():
            raise ValueError(f"Profile path does not exist: {candidate}")
        return

    in_bounds_candidates: list[Path] = []
    for base in allowed_bases:
        candidate = (base / path).resolve()
        if any(candidate.is_relative_to(b) for b in allowed_bases):
            if candidate.exists():
                return
            in_bounds_candidates.append(candidate)
    if not in_bounds_candidates:
        raise ValueError(f"Profile path escapes session directories: {profile_path}")
    raise ValueError(f"Profile path does not exist: {in_bounds_candidates[0]}")


# ------------------------------------------------------------------
# Evidence string parsing helpers
# ------------------------------------------------------------------


def evidence_path_candidates(evidence: str) -> list[str]:
    """Extract candidate leading file paths from `evidence`, handling quotes/backticks and trailing prose."""
    text = evidence.strip()
    if not text:
        return []
    if text[0] in "`\"'":
        reference, closing, _ = text[1:].partition(text[0])
        return [reference] if closing else []
    # Check the full string first (paths may contain spaces), then delimiter-trimmed prefixes and the leading token.
    candidates = [text]
    for sep in ("; ", " — ", " (", ", "):
        if sep in text:
            head = text.partition(sep)[0].strip().rstrip(",;:)")
            if head and head not in candidates:
                candidates.append(head)
    if len(words := text.split(maxsplit=1)) == 2:
        token = words[0].rstrip(",;:)")
        if token and token not in candidates:
            candidates.append(token)
    return candidates


def strip_evidence_locator(reference: str) -> str:
    """Strip trailing `#json_pointer` fragments and `:line[:col]` suffixes from a file citation."""
    without_fragment = reference.partition("#")[0].rstrip()
    return re.sub(r":\d+(?::\d+)?$", "", without_fragment).rstrip(":")
