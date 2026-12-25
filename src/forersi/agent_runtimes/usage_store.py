# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared token-usage value models, incremental JSONL ledgers, and append-only transcript mirroring.

Provides harness-neutral building blocks (`TokenUsage`, `PromptTokenTrace`, `MemberUsage`,
`MemberAccumulator`, `IncrementalFileLedger`, `update_incremental_jsonl_ledger`,
`mirror_transcript_file`, and stat-keyed `MEMBER_USAGE_CACHE`) consumed by per-adapter usage
and runtime modules (`pi/`, `claude_code/`, `codex/`, `antigravity/`) and aggregated by
`forersi.agent_runtimes.usage`.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from forersi.agent_runtimes.pricing import (
    ModelPricing,
    estimate_call_cost,
    float_field,
    int_field,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import replace_path
from forersi.workflow_runtimes.session_location import owns_native_harness_storage
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

type LedgerRecordApplier = Callable[["IncrementalFileLedger", dict[str, object]], None]

__all__ = [
    "AGENT_NUMBER_SUFFIX_RE",
    "COMPACTION_DROP_RATIO",
    "COMPACTION_PEAK_FLOOR_TOKENS",
    "JSONL_CACHE_LOCK",
    "MEMBER_USAGE_CACHE",
    "FileUsageSnapshot",
    "IncrementalFileLedger",
    "MemberAccumulator",
    "MemberUsage",
    "PromptTokenTrace",
    "TokenUsage",
    "can_use_claude_transcript_link",
    "decode_member_entry",
    "encode_member_stem",
    "infer_role_name",
    "lookup_cached_member",
    "merge_codex_rollout_files",
    "mirror_transcript_file",
    "next_seat_member_name",
    "normalize_harness_usage_map",
    "parse_member_seat_and_generation",
    "parse_usage_map",
    "read_binding_text_strict",
    "read_checkpoint_retired_records",
    "sort_usage_map",
    "stat_sig",
    "store_cached_member",
    "update_incremental_jsonl_ledger",
    "workgroup_rank",
]

MEMBER_ENTRY_RE = re.compile(r"^member-([0-9a-f]+)-([0-9a-f]+)(?:\.(.+))?$")
AGENT_NUMBER_SUFFIX_RE = re.compile(r"-(\d+)(?:-(\d+))?$")
COMPACTION_PEAK_FLOOR_TOKENS = 60_000
COMPACTION_DROP_RATIO = 0.65
MIRROR_PREFIX_CHECK_BYTES = 4096
MIRROR_CHUNK_BYTES = 262_144
BUILTIN_ROLE_NAMES: dict[str, str] = {
    "coordinator": "Coordinator",
    "supervisor": "Supervisor",
    "maintainer": "Maintainer",
    "auditor": "Auditor",
    "verifier": "Verifier",
    "curator": "Curator",
    "explorer": "Explorer",
    "checker": "Checker",
    "experimenter": "Experimenter",
    "watchdog": "Watchdog",
}

MAX_CACHED_TRANSCRIPTS = 16_384
JSONL_CACHE_LOCK = threading.Lock()
FILE_STATE_LOCKS: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))
MIRROR_TARGET_LOCKS: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))
INCREMENTAL_FILE_STATE_CACHE: OrderedDict[
    tuple[Path, tuple[object, ...]],
    tuple[int, int, int, IncrementalFileLedger, FileUsageSnapshot],
] = OrderedDict()
MEMBER_USAGE_CACHE: OrderedDict[tuple[object, ...], MemberUsage | None] = OrderedDict()


@dataclass(frozen=True, slots=True)
class PromptTokenTrace:
    """Single-call prompt-token progression and compaction count for one active conversation."""

    call_count: int = 0
    latest_prompt_tokens: int = 0
    peak_prompt_tokens: int = 0
    compaction_events: int = 0
    conversation_key: str = ""
    root_model: str | None = None


@dataclass(frozen=True, slots=True)
class FileUsageSnapshot:
    """Immutable per-file incremental usage, prompt trace, and descendant-subagent summary."""

    by_model: dict[str, TokenUsage] = field(default_factory=dict)
    model_order: tuple[str, ...] = ()
    prompt_trace: PromptTokenTrace = field(default_factory=PromptTokenTrace)
    subagent_ids: tuple[str, ...] = ()
    current_model: str | None = None
    seen_events: frozenset[tuple[str, int]] = frozenset()


@dataclass(frozen=True)
class TokenUsage:
    """Accumulated LLM call counts, normalized token categories, and USD cost estimate."""

    turns: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    priced_tokens: int = 0
    unpriced_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """Return total prompt tokens (`input_tokens + cache_read_tokens + cache_write_tokens`)."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        """Return total prompt and completion tokens across all calls."""
        return self.total_input_tokens + self.output_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """Return `cache_read_tokens / total_input_tokens` in `[0.0, 1.0]`, or `None` when zero input."""
        total_in = self.total_input_tokens
        return (self.cache_read_tokens / total_in) if total_in > 0 else None

    @property
    def has_cost(self) -> bool:
        """Return whether at least one token call matched a USD pricing rule or provider cost."""
        return self.priced_tokens > 0 or self.cost_usd > 0.0

    @property
    def fully_priced(self) -> bool:
        """Return whether every recorded token belonged to a priced model."""
        return self.total_tokens > 0 and self.unpriced_tokens == 0

    def add(self, other: TokenUsage) -> TokenUsage:
        """Return the component-wise sum of `self` and `other`."""
        return TokenUsage(
            turns=self.turns + other.turns,
            input_tokens=self.input_tokens + other.input_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            priced_tokens=self.priced_tokens + other.priced_tokens,
            unpriced_tokens=self.unpriced_tokens + other.unpriced_tokens,
        )

    def subtract(self, earlier: TokenUsage) -> TokenUsage:
        """Return the non-negative component-wise delta `self - earlier`."""
        return TokenUsage(
            turns=max(0, self.turns - earlier.turns),
            input_tokens=max(0, self.input_tokens - earlier.input_tokens),
            cache_read_tokens=max(0, self.cache_read_tokens - earlier.cache_read_tokens),
            cache_write_tokens=max(0, self.cache_write_tokens - earlier.cache_write_tokens),
            output_tokens=max(0, self.output_tokens - earlier.output_tokens),
            cost_usd=max(0.0, self.cost_usd - earlier.cost_usd),
            priced_tokens=max(0, self.priced_tokens - earlier.priced_tokens),
            unpriced_tokens=max(0, self.unpriced_tokens - earlier.unpriced_tokens),
        )

    def merge_max(self, other: TokenUsage) -> TokenUsage:
        """Return the monotonic maximum of `self` and `other`, allowing unpriced->priced reclassification."""
        self_rank = (
            self.total_tokens,
            self.priced_tokens,
            self.cost_usd,
            self.output_tokens + self.cache_read_tokens + self.cache_write_tokens,
            self.turns,
        )
        other_rank = (
            other.total_tokens,
            other.priced_tokens,
            other.cost_usd,
            other.output_tokens + other.cache_read_tokens + other.cache_write_tokens,
            other.turns,
        )
        primary = other if other_rank > self_rank else self
        merged_total = primary.total_tokens
        merged_priced = min(merged_total, max(self.priced_tokens, other.priced_tokens))
        merged_unpriced = min(
            max(self.unpriced_tokens, other.unpriced_tokens),
            max(0, merged_total - merged_priced),
        )
        return TokenUsage(
            turns=max(self.turns, other.turns),
            input_tokens=primary.input_tokens,
            cache_read_tokens=primary.cache_read_tokens,
            cache_write_tokens=primary.cache_write_tokens,
            output_tokens=primary.output_tokens,
            cost_usd=max(self.cost_usd, other.cost_usd),
            priced_tokens=merged_priced,
            unpriced_tokens=merged_unpriced,
        )

    def split(self, parts: int) -> list[TokenUsage]:
        """Partition `self` into `parts` shares whose component-wise sum equals `self`."""
        if parts <= 1:
            return [self]

        def share_int(total: int, index: int) -> int:
            quotient, remainder = divmod(total, parts)
            return quotient + (1 if index < remainder else 0)

        cost_share = self.cost_usd / parts
        return [
            TokenUsage(
                turns=share_int(self.turns, idx),
                input_tokens=share_int(self.input_tokens, idx),
                cache_read_tokens=share_int(self.cache_read_tokens, idx),
                cache_write_tokens=share_int(self.cache_write_tokens, idx),
                output_tokens=share_int(self.output_tokens, idx),
                cost_usd=cost_share,
                priced_tokens=share_int(self.priced_tokens, idx),
                unpriced_tokens=share_int(self.unpriced_tokens, idx),
            )
            for idx in range(parts)
        ]

    def to_dict(self) -> dict[str, object]:
        """Serialize token counts and USD cost for `runtime/usage.json`."""
        return {
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "priced_tokens": self.priced_tokens,
            "unpriced_tokens": self.unpriced_tokens,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TokenUsage:
        """Deserialize a `TokenUsage` dictionary saved in `runtime/usage.json`."""
        return cls(
            turns=max(0, int_field(raw, "turns")),
            input_tokens=max(0, int_field(raw, "input_tokens")),
            cache_read_tokens=max(0, int_field(raw, "cache_read_tokens")),
            cache_write_tokens=max(0, int_field(raw, "cache_write_tokens")),
            output_tokens=max(0, int_field(raw, "output_tokens")),
            cost_usd=max(0.0, float_field(raw, "cost_usd")),
            priced_tokens=max(0, int_field(raw, "priced_tokens")),
            unpriced_tokens=max(0, int_field(raw, "unpriced_tokens")),
        )


@dataclass(frozen=True)
class MemberUsage:
    """Aggregated token usage and USD cost for one `(workgroup, agent, harness)` runtime record."""

    workgroup: str
    agent: str
    role: str
    harness: str
    models: tuple[str, ...]
    usage: TokenUsage
    by_model: dict[str, TokenUsage] = field(default_factory=dict)
    active_prompt_trace: PromptTokenTrace | None = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, object]:
        """Serialize member usage for `runtime/usage.json`."""
        return {
            "workgroup": self.workgroup,
            "agent": self.agent,
            "role": self.role,
            "harness": self.harness,
            "models": list(self.models),
            "usage": self.usage.to_dict(),
            "by_model": {model: usage.to_dict() for model, usage in self.by_model.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MemberUsage:
        """Deserialize a `MemberUsage` entry from `runtime/usage.json`."""
        raw_models = raw.get("models")
        models = (
            tuple(str(item) for item in raw_models if isinstance(item, str) and item)
            if isinstance(raw_models, list)
            else ()
        )
        raw_usage = raw.get("usage")
        usage = TokenUsage.from_dict(raw_usage) if isinstance(raw_usage, Mapping) else TokenUsage()
        raw_harness = str(raw.get("harness") or "").strip()
        harness = "agy" if raw_harness == "antigravity" else raw_harness
        return cls(
            workgroup=str(raw.get("workgroup") or ""),
            agent=str(raw.get("agent") or ""),
            role=str(raw.get("role") or ""),
            harness=harness,
            models=models,
            usage=usage,
            by_model=parse_usage_map(raw.get("by_model")),
        )


class MemberAccumulator:
    """Accumulate normalized model calls into an immutable `MemberUsage` snapshot."""

    def __init__(self, workgroup: str, agent: str, role: str, harness: str) -> None:
        """Initialize per-model token accumulators for `(workgroup, agent)` on `harness`."""
        self.workgroup = workgroup
        self.agent = agent
        self.role = role
        self.harness = harness
        self.by_model: dict[str, TokenUsage] = defaultdict(TokenUsage)
        self.model_order: list[str] = []

    def merge_model_usage(
        self,
        by_model: Mapping[str, TokenUsage],
        model_order: Sequence[str] = (),
    ) -> None:
        """Merge pre-aggregated per-model `TokenUsage` maps in O(models) instead of replaying calls."""
        ordered_labels = list(model_order)
        for label in by_model:
            if label not in ordered_labels:
                ordered_labels.append(label)
        for label in ordered_labels:
            usage = by_model.get(label)
            if usage is None or (usage.total_tokens == 0 and usage.cost_usd <= 0.0):
                continue
            if label not in self.by_model:
                self.model_order.append(label)
            self.by_model[label] = self.by_model[label].add(usage)

    def build(self, *, active_prompt_trace: PromptTokenTrace | None = None) -> MemberUsage:
        """Finalize accumulated calls into a `MemberUsage`."""
        total = TokenUsage()
        for usage in self.by_model.values():
            total = total.add(usage)
        return MemberUsage(
            workgroup=self.workgroup,
            agent=self.agent,
            role=self.role,
            harness=self.harness,
            models=tuple(self.model_order),
            usage=total,
            by_model=dict(self.by_model),
            active_prompt_trace=active_prompt_trace,
        )


class IncrementalFileLedger:
    """Per-transcript incremental state updated strictly on newly appended JSONL lines."""

    def __init__(
        self,
        harness: str,
        pricing_overrides: Mapping[str, ModelPricing],
        *,
        initial_model: str | None = None,
        conversation_key: str = "",
    ) -> None:
        """Initialize incremental per-file token, prompt-trace, and subagent accumulators."""
        self.harness = harness
        self.pricing_overrides = pricing_overrides
        self.conversation_key = conversation_key
        self.by_model: dict[str, TokenUsage] = {}
        self.model_order: list[str] = []
        self.calls_by_key: dict[object, tuple[str, TokenUsage]] = {}
        self.prompt_tracker = PromptTracker()
        self.subagent_ids: list[str] = []
        self.subagent_id_set: set[str] = set()
        self.current_model: str | None = initial_model
        self.prev_counts: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
        self.seen_events: set[tuple[str, int]] = set()
        self.frozen_seen_events: frozenset[tuple[str, int]] = frozenset()
        self.frozen_seen_events_len: int = 0
        self.line_index: int = 0

    def upsert_call(
        self,
        call_key: object,
        model: str | None,
        *,
        input_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int,
        provider_cost_usd: float | None = None,
        prompt_tokens: int = 0,
        track_root_model: bool = True,
    ) -> None:
        """Insert or replace one streaming API call in O(1), adjusting per-model totals in place."""
        if prompt_tokens > 0:
            self.prompt_tracker.record_call(call_key, prompt_tokens)
        built = build_normalized_call_usage(
            self.harness,
            model,
            input_tokens=input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            provider_cost_usd=provider_cost_usd,
            pricing_overrides=self.pricing_overrides,
        )
        if built is None:
            return
        if (
            track_root_model
            and (clean_model := (model.strip() if model and model.strip() else None))
            and not (clean_model.startswith("<") and clean_model.endswith(">"))
        ):
            self.current_model = clean_model
        prior = self.calls_by_key.get(call_key)
        if prior == built:
            return
        if prior is not None:
            prior_label, prior_usage = prior
            remaining = self.by_model[prior_label].subtract(prior_usage)
            if remaining.turns == 0 and remaining.total_tokens == 0 and remaining.cost_usd <= 1e-12:
                del self.by_model[prior_label]
                if prior_label in self.model_order:
                    self.model_order.remove(prior_label)
            else:
                self.by_model[prior_label] = remaining
        label, call_usage = built
        self.calls_by_key[call_key] = built
        if label not in self.by_model:
            self.model_order.append(label)
            self.by_model[label] = call_usage
        else:
            self.by_model[label] = self.by_model[label].add(call_usage)

    def append_call(
        self,
        model: str | None,
        *,
        input_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int,
        provider_cost_usd: float | None = None,
        prompt_tokens: int = 0,
        call_id: object | None = None,
    ) -> None:
        """Append one unique sequential API call (Codex cumulative deltas) in O(1)."""
        resolved_call_id = self.line_index if call_id is None else call_id
        if prompt_tokens > 0:
            self.prompt_tracker.record_call(resolved_call_id, prompt_tokens)
        built = build_normalized_call_usage(
            self.harness,
            model,
            input_tokens=input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            provider_cost_usd=provider_cost_usd,
            pricing_overrides=self.pricing_overrides,
        )
        if built is None:
            return
        if (clean_model := (model.strip() if model and model.strip() else None)) and not (
            clean_model.startswith("<") and clean_model.endswith(">")
        ):
            self.current_model = clean_model
        label, call_usage = built
        if label not in self.by_model:
            self.model_order.append(label)
            self.by_model[label] = call_usage
        else:
            self.by_model[label] = self.by_model[label].add(call_usage)

    def add_subagent_ids(self, raw_ids: Sequence[str]) -> None:
        """Record unique lowercase descendant subagent conversation IDs discovered in this file."""
        for raw_id in raw_ids:
            norm = raw_id.strip().lower()
            if norm and norm not in self.subagent_id_set:
                self.subagent_id_set.add(norm)
                self.subagent_ids.append(norm)

    def snapshot(self) -> FileUsageSnapshot:
        """Return an immutable `FileUsageSnapshot` of all committed records in this ledger."""
        if len(self.seen_events) != self.frozen_seen_events_len:
            self.frozen_seen_events = frozenset(self.seen_events)
            self.frozen_seen_events_len = len(self.seen_events)
        return FileUsageSnapshot(
            by_model=dict(self.by_model),
            model_order=tuple(self.model_order),
            prompt_trace=self.prompt_tracker.snapshot(
                conversation_key=self.conversation_key,
                root_model=self.current_model,
            ),
            subagent_ids=tuple(self.subagent_ids),
            current_model=self.current_model,
            seen_events=self.frozen_seen_events,
        )

    def clone_for_transient_tail(self) -> IncrementalFileLedger:
        """Clone ledger state when folding a non-newline-terminated EOF line without mutating cache."""
        copied = IncrementalFileLedger(
            self.harness,
            self.pricing_overrides,
            initial_model=self.current_model,
            conversation_key=self.conversation_key,
        )
        copied.by_model = dict(self.by_model)
        copied.model_order = list(self.model_order)
        copied.calls_by_key = dict(self.calls_by_key)
        copied.prompt_tracker = self.prompt_tracker.clone()
        copied.subagent_ids = list(self.subagent_ids)
        copied.subagent_id_set = set(self.subagent_id_set)
        copied.prev_counts = self.prev_counts
        copied.seen_events = set(self.seen_events)
        copied.line_index = self.line_index
        return copied


class PromptTracker:
    """Track single-call prompt-token watermarks without masking intra-step drops via averaging."""

    def __init__(self) -> None:
        """Initialize an empty prompt-token compaction state machine."""
        self.call_count: int = 0
        self.committed_peak: int = 0
        self.committed_compactions: int = 0
        self.active_call_id: object | None = None
        self.active_prompt_tokens: int = 0
        self.seen_call_ids: set[object] = set()
        self.explicit_compaction_pending: bool = False

    def record_call(self, call_id: object, prompt_tokens: int) -> None:
        """Record one API call's prompt size; repeated streaming chunks for `call_id` update in place."""
        if prompt_tokens <= 0:
            return
        if self.active_call_id is not None and call_id == self.active_call_id:
            self.active_prompt_tokens = prompt_tokens
            self.explicit_compaction_pending = False
            return
        if call_id in self.seen_call_ids:
            return
        self.explicit_compaction_pending = False
        if self.active_call_id is not None:
            self.commit_active()
        self.active_call_id = call_id
        self.active_prompt_tokens = prompt_tokens
        self.seen_call_ids.add(call_id)
        self.call_count += 1

    def record_compaction(self, event_id: object | None = None) -> None:
        """Record an explicit transcript compaction marker and clear pre-compaction watermarks."""
        if event_id is not None:
            if event_id in self.seen_call_ids:
                return
            self.seen_call_ids.add(event_id)
        if self.explicit_compaction_pending:
            return
        compactions_before = self.committed_compactions
        self.commit_active()
        if self.committed_compactions == compactions_before:
            self.committed_compactions += 1
        self.committed_peak = 0
        self.active_call_id = None
        self.active_prompt_tokens = 0
        self.explicit_compaction_pending = True

    def commit_active(self) -> None:
        """Fold `active_prompt_tokens` into `(committed_peak, committed_compactions)`."""
        prompt = self.active_prompt_tokens
        if prompt <= 0:
            return
        if self.committed_peak >= COMPACTION_PEAK_FLOOR_TOKENS and prompt < int(
            self.committed_peak * COMPACTION_DROP_RATIO
        ):
            self.committed_compactions += 1
            self.committed_peak = prompt
        elif prompt > self.committed_peak:
            self.committed_peak = prompt

    def snapshot(
        self, *, conversation_key: str = "", root_model: str | None = None
    ) -> PromptTokenTrace:
        """Return an immutable `PromptTokenTrace` reflecting all recorded calls including the active one."""
        peak = self.committed_peak
        compactions = self.committed_compactions
        active_prompt = self.active_prompt_tokens
        if active_prompt > 0:
            if peak >= COMPACTION_PEAK_FLOOR_TOKENS and active_prompt < int(
                peak * COMPACTION_DROP_RATIO
            ):
                compactions += 1
                peak = active_prompt
            elif active_prompt > peak:
                peak = active_prompt
        return PromptTokenTrace(
            call_count=self.call_count,
            latest_prompt_tokens=max(0, active_prompt),
            peak_prompt_tokens=max(0, peak),
            compaction_events=compactions,
            conversation_key=conversation_key,
            root_model=root_model,
        )

    def clone(self) -> PromptTracker:
        """Return a shallow copy used only when folding an incomplete non-newline-terminated EOF line."""
        copied = PromptTracker()
        copied.call_count = self.call_count
        copied.committed_peak = self.committed_peak
        copied.committed_compactions = self.committed_compactions
        copied.active_call_id = self.active_call_id
        copied.active_prompt_tokens = self.active_prompt_tokens
        copied.seen_call_ids = set(self.seen_call_ids)
        copied.explicit_compaction_pending = self.explicit_compaction_pending
        return copied


def update_incremental_jsonl_ledger(
    path: Path,
    *,
    state_key: tuple[object, ...],
    harness: str,
    pricing_overrides: Mapping[str, ModelPricing],
    apply_record: LedgerRecordApplier,
    initial_model: str | None = None,
    conversation_key: str = "",
    strict_io: bool = False,
) -> FileUsageSnapshot:
    """Incrementally fold only newly appended bytes of `path` into a cached `FileUsageSnapshot`.

    Read & cache flow:
        stat(path) --> O(1) cache hit when `(ino, mtime_ns, size)` matches committed offset
            |
            v (on growth / new inode / truncation)
        striped per-file lock --> seek committed offset --> parse complete lines only
            --> fold into `IncrementalFileLedger` in O(delta) --> store immutable snapshot
            --> fold any non-newline-terminated EOF JSON line onto a transient clone
    """
    try:
        resolved = path.resolve()
        file_stat = resolved.stat()
    except OSError:
        if strict_io:
            raise
        return FileUsageSnapshot()

    cache_key = (resolved, state_key)
    with JSONL_CACHE_LOCK:
        cached = INCREMENTAL_FILE_STATE_CACHE.get(cache_key)
        if (
            cached is not None
            and cached[0] == file_stat.st_ino
            and cached[1] == file_stat.st_mtime_ns
            and cached[2] == file_stat.st_size
        ):
            INCREMENTAL_FILE_STATE_CACHE.move_to_end(cache_key)
            return cached[4]

    file_lock = FILE_STATE_LOCKS[hash(cache_key) % len(FILE_STATE_LOCKS)]
    with file_lock:
        try:
            with resolved.open("rb") as stream:
                file_stat = os.fstat(stream.fileno())
                with JSONL_CACHE_LOCK:
                    cached = INCREMENTAL_FILE_STATE_CACHE.get(cache_key)
                    if (
                        cached is not None
                        and cached[0] == file_stat.st_ino
                        and cached[1] == file_stat.st_mtime_ns
                        and cached[2] == file_stat.st_size
                    ):
                        INCREMENTAL_FILE_STATE_CACHE.move_to_end(cache_key)
                        return cached[4]

                if (
                    cached is not None
                    and file_stat.st_ino != 0
                    and cached[0] == file_stat.st_ino
                    and file_stat.st_size > cached[2]
                ):
                    start_offset = cached[2]
                    ledger = cached[3]
                else:
                    start_offset = 0
                    ledger = IncrementalFileLedger(
                        harness,
                        pricing_overrides,
                        initial_model=initial_model,
                        conversation_key=conversation_key or f"{harness}:{file_stat.st_ino}",
                    )

                if start_offset > 0:
                    stream.seek(start_offset)
                chunk = stream.read()
                end_stat = os.fstat(stream.fileno())
                if end_stat.st_size < start_offset:
                    start_offset = 0
                    ledger = IncrementalFileLedger(
                        harness,
                        pricing_overrides,
                        initial_model=initial_model,
                        conversation_key=conversation_key or f"{harness}:{end_stat.st_ino}",
                    )
                    stream.seek(0)
                    chunk = stream.read()
                    end_stat = os.fstat(stream.fileno())
        except OSError:
            if strict_io:
                raise
            return FileUsageSnapshot()

        if not chunk:
            snapshot = ledger.snapshot()
            with JSONL_CACHE_LOCK:
                INCREMENTAL_FILE_STATE_CACHE[cache_key] = (
                    end_stat.st_ino,
                    end_stat.st_mtime_ns,
                    start_offset,
                    ledger,
                    snapshot,
                )
                INCREMENTAL_FILE_STATE_CACHE.move_to_end(cache_key)
                while len(INCREMENTAL_FILE_STATE_CACHE) > MAX_CACHED_TRANSCRIPTS:
                    INCREMENTAL_FILE_STATE_CACHE.popitem(last=False)
            return snapshot

        last_newline = chunk.rfind(b"\n")
        if last_newline >= 0:
            complete_bytes = chunk[: last_newline + 1]
            new_offset = start_offset + len(complete_bytes)
            for raw_line in complete_bytes.decode("utf-8", errors="replace").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    ledger.line_index += 1
                    apply_record(ledger, parsed)
            committed_snapshot = ledger.snapshot()
            with JSONL_CACHE_LOCK:
                INCREMENTAL_FILE_STATE_CACHE[cache_key] = (
                    end_stat.st_ino,
                    end_stat.st_mtime_ns,
                    new_offset,
                    ledger,
                    committed_snapshot,
                )
                INCREMENTAL_FILE_STATE_CACHE.move_to_end(cache_key)
                while len(INCREMENTAL_FILE_STATE_CACHE) > MAX_CACHED_TRANSCRIPTS:
                    INCREMENTAL_FILE_STATE_CACHE.popitem(last=False)
            tail = chunk[last_newline + 1 :].strip()
        else:
            committed_snapshot = ledger.snapshot()
            tail = chunk.strip()

        if tail:
            try:
                tail_parsed = json.loads(tail.decode("utf-8", errors="replace"))
            except ValueError:
                tail_parsed = None
            if isinstance(tail_parsed, dict):
                transient = ledger.clone_for_transient_tail()
                transient.line_index += 1
                apply_record(transient, tail_parsed)
                return transient.snapshot()
        return committed_snapshot


def mirror_transcript_file(source: Path, target: Path) -> bool:
    """Mirror append-only transcript `source` into `target`, serialized per target with atomic fallback.

    Returns `True` when `target` bytes were written and `False` when `target` was already current.
    """
    try:
        resolved_target = target.resolve(strict=False)
    except OSError:
        resolved_target = target.absolute()
    target_lock = MIRROR_TARGET_LOCKS[hash(resolved_target) % len(MIRROR_TARGET_LOCKS)]
    with target_lock:
        try:
            src_stat = source.stat()
        except OSError:
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            tgt_stat = target.stat()
        except OSError:
            tgt_stat = None

        if tgt_stat is not None:
            if os.path.samestat(src_stat, tgt_stat):
                return False
            if (
                tgt_stat.st_size == src_stat.st_size
                and tgt_stat.st_mtime_ns == src_stat.st_mtime_ns
            ):
                return False
            if 0 < tgt_stat.st_size < src_stat.st_size:
                try:
                    written = 0
                    did_append = False
                    appended_utime: tuple[int, int] | None = None
                    with source.open("rb") as src_fh, target.open("r+b") as tgt_fh:
                        open_src_stat = os.fstat(src_fh.fileno())
                        open_tgt_stat = os.fstat(tgt_fh.fileno())
                        if (
                            open_src_stat.st_ino == src_stat.st_ino
                            and 0 < open_tgt_stat.st_size < open_src_stat.st_size
                            and handles_match_strict_prefix(src_fh, tgt_fh, open_tgt_stat.st_size)
                        ):
                            src_fh.seek(open_tgt_stat.st_size)
                            tgt_fh.seek(open_tgt_stat.st_size)
                            tgt_fh.truncate(open_tgt_stat.st_size)
                            while buf := src_fh.read(MIRROR_CHUNK_BYTES):
                                tgt_fh.write(buf)
                                written += len(buf)
                            tgt_fh.flush()
                            end_stat = os.fstat(src_fh.fileno())
                            if open_tgt_stat.st_size + written == end_stat.st_size:
                                appended_utime = (end_stat.st_atime_ns, end_stat.st_mtime_ns)
                            did_append = True
                    if did_append:
                        # Update mtime strictly after closing `tgt_fh` so Windows NTFS does not
                        # overwrite `LastWriteTime` with handle-close time on exit from `with`.
                        if appended_utime is not None:
                            with suppress(OSError):
                                os.utime(target, ns=appended_utime)
                        return written > 0
                except OSError:
                    pass
            if (
                tgt_stat.st_size == src_stat.st_size
                and 0 < tgt_stat.st_size <= MIRROR_PREFIX_CHECK_BYTES * 2
                and target_is_strict_prefix(source, target, tgt_stat.st_size)
            ):
                with suppress(OSError):
                    os.utime(target, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
                return False

        temp_target = target.with_name(
            f".{target.name}.mirror-{os.getpid()}-{threading.get_ident()}-{secrets.token_hex(4)}.tmp"
        )
        try:
            shutil.copy2(source, temp_target)
            replace_path(temp_target, target)
        except OSError:
            with suppress(OSError):
                temp_target.unlink(missing_ok=True)
            return False
        return True


def stat_sig(path: Path) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path`, or `None` when absent."""
    try:
        file_stat = path.stat()
    except OSError:
        return None
    return (file_stat.st_mtime_ns, file_stat.st_size)


def read_binding_text_strict(path: Path) -> tuple[str | None, tuple[int, int] | None]:
    """Read optional UTF-8 binding `path` without masking locks or mid-replace races.

    Returns `(None, None)` only when `path` is genuinely absent on disk (`FileNotFoundError` and
    `stat_sig(path) is None`). Propagates `PermissionError` and any transient `OSError` when an
    existing file is locked or concurrently replaced so usage collectors defer caching instead of
    poisoning `(mtime_ns, size)` caches with partial member state.
    """
    try:
        with path.open("rb") as handle:
            file_stat = os.fstat(handle.fileno())
            raw = handle.read()
        return raw.decode("utf-8", errors="replace"), (file_stat.st_mtime_ns, file_stat.st_size)
    except FileNotFoundError:
        if stat_sig(path) is not None:
            raise
        return None, None


def lookup_cached_member(key: tuple[object, ...]) -> tuple[bool, MemberUsage | None]:
    """Look up a previously computed `MemberUsage` snapshot by file-stat signature."""
    with JSONL_CACHE_LOCK:
        if key in MEMBER_USAGE_CACHE:
            MEMBER_USAGE_CACHE.move_to_end(key)
            return True, MEMBER_USAGE_CACHE[key]
    return False, None


def store_cached_member(key: tuple[object, ...], member: MemberUsage | None) -> None:
    """Store a computed `MemberUsage` snapshot in the bounded LRU cache."""
    with JSONL_CACHE_LOCK:
        MEMBER_USAGE_CACHE[key] = member
        MEMBER_USAGE_CACHE.move_to_end(key)
        while len(MEMBER_USAGE_CACHE) > MAX_CACHED_TRANSCRIPTS:
            MEMBER_USAGE_CACHE.popitem(last=False)


def encode_member_stem(workgroup: str, agent: str) -> str:
    """Encode `(workgroup, agent)` into `member-<workgroup_hex>-<agent_hex>`."""
    return f"member-{workgroup.encode('utf-8').hex()}-{agent.encode('utf-8').hex()}"


def decode_member_entry(filename: str) -> tuple[str, str, str | None] | None:
    """Decode `member-<workgroup_hex>-<agent_hex>[.<ext>]` into `(workgroup, agent, ext)`."""
    match = MEMBER_ENTRY_RE.match(filename)
    if match is None:
        return None
    try:
        workgroup = bytes.fromhex(match[1]).decode("utf-8")
        agent = bytes.fromhex(match[2]).decode("utf-8")
    except ValueError:
        return None
    return (workgroup, agent, match[3])


def parse_member_seat_and_generation(agent_name: str) -> tuple[str, int, int]:
    """Parse `agent_name` into `(role_prefix, seat_number, generation)` (`explorer-9-2` -> `('explorer', 9, 2)`)."""
    cleaned = agent_name.strip()
    parts = cleaned.split("-")
    if len(parts) >= 3 and parts[-2].isdecimal() and parts[-1].isdecimal():
        prefix = "-".join(parts[:-2])
        if prefix:
            return (prefix, int(parts[-2]), int(parts[-1]))
    if len(parts) >= 2 and parts[-1].isdecimal():
        prefix = "-".join(parts[:-1])
        if prefix:
            return (prefix, int(parts[-1]), 1)
    return (cleaned, 0, 1)


def next_seat_member_name(
    prior_name: str,
    occupied_names: Collection[str] = (),
) -> str:
    """Allocate the next generation name inheriting `prior_name`'s seat (`explorer-9` -> `explorer-9-2`)."""
    prefix, seat, gen = parse_member_seat_and_generation(prior_name)
    occupied = set(occupied_names)
    occupied.add(prior_name.strip())
    next_gen = max(2, gen + 1)
    if seat > 0:
        while (candidate := f"{prefix}-{seat}-{next_gen}") in occupied:
            next_gen += 1
        return candidate
    while (candidate := f"{prefix}-{next_gen}") in occupied:
        next_gen += 1
    return candidate


def infer_role_name(agent_name: str, role_lookup: Mapping[str, str]) -> str:
    """Resolve `agent_name` (`explorer-1`, `coordinator`) to its canonical role title (`Explorer`)."""
    stem = AGENT_NUMBER_SUFFIX_RE.sub("", agent_name.strip())
    lowered = stem.lower()
    if lowered in role_lookup:
        return role_lookup[lowered]
    if lowered in BUILTIN_ROLE_NAMES:
        return BUILTIN_ROLE_NAMES[lowered]
    return stem.replace("_", " ").replace("-", " ").title() or agent_name


def workgroup_rank(workgroup_name: str) -> int:
    """Order `global` (`0`), oversight (`1`), lead/author (`2`), review (`3`), and evaluation (`4`) workgroups."""
    if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME:
        return 0
    if workgroup_name in ("supervisors", "maintainers", "watchdogs", "auditors"):
        return 1
    if workgroup_name in ("explorers", "curators", "verifiers"):
        return 2
    if workgroup_name == "checkers":
        return 3
    if workgroup_name == "experimenters":
        return 4
    return 999_999


def parse_usage_map(raw: object) -> dict[str, TokenUsage]:
    """Parse a JSON mapping of `{label: TokenUsage}` entries."""
    if not isinstance(raw, Mapping):
        return {}
    return {
        key: TokenUsage.from_dict(val)
        for key, val in raw.items()
        if isinstance(key, str) and isinstance(val, Mapping)
    }


def sort_usage_map(mapping: Mapping[str, TokenUsage]) -> dict[str, TokenUsage]:
    """Return `mapping` ordered by descending total tokens, then key."""
    return dict(sorted(mapping.items(), key=lambda pair: (-pair[1].total_tokens, pair[0])))


def normalize_harness_usage_map(by_harness: Mapping[str, TokenUsage]) -> dict[str, TokenUsage]:
    """Sum `by_harness` entries under canonical keys (`agy` -> `antigravity`, `claude_code` -> `claude`)."""
    aggregated: dict[str, TokenUsage] = defaultdict(TokenUsage)
    for raw_key, usage in by_harness.items():
        if raw_key.startswith("ephemeral:"):
            continue
        canonical = normalize_budget_harness_key(raw_key)
        aggregated[canonical] = aggregated[canonical].add(usage)
    return sort_usage_map(aggregated)


def can_use_claude_transcript_link(link_path: Path, *, claude_dir: Path) -> bool:
    """Return whether `link_path` belongs to `claude_dir` rather than a foreign copied session."""
    resolved_claude_dir = claude_dir.resolve()
    session_root = resolved_claude_dir.parent.parent.parent
    if not owns_native_harness_storage(session_root):
        return False
    try:
        if link_path.is_symlink() or link_path.exists():
            resolved_link = link_path.resolve()
            normalized = str(resolved_link).replace("\\", "/")
            claude_harness_marker = (
                f"/{WorkflowConfig.RUNTIME_DIR_NAME}/{WorkflowConfig.HARNESSES_DIR_NAME}/claude/"
            )
            if claude_harness_marker in normalized and not resolved_link.is_relative_to(
                resolved_claude_dir
            ):
                return False
    except OSError:
        return False
    return True


def merge_codex_rollout_files(
    native_files: Sequence[Path],
    mirrored_files: Sequence[Path],
) -> list[Path]:
    """Deduplicate native `$CODEX_HOME` and mirrored `runtime/harnesses/codex/sessions/` rollouts by filename."""
    by_logical_name: OrderedDict[str, Path] = OrderedDict()
    for candidate in (*native_files, *mirrored_files):
        if not candidate.is_file():
            continue
        logical_name = candidate.name.removesuffix(".zst")
        existing = by_logical_name.get(logical_name)
        if existing is None:
            by_logical_name[logical_name] = candidate
            continue
        existing_uncompressed = existing.suffix != ".zst"
        candidate_uncompressed = candidate.suffix != ".zst"
        if candidate_uncompressed and not existing_uncompressed:
            by_logical_name[logical_name] = candidate
            continue
        if existing_uncompressed and not candidate_uncompressed:
            continue
        with suppress(OSError):
            if candidate.stat().st_size > existing.stat().st_size:
                by_logical_name[logical_name] = candidate
    return list(by_logical_name.values())


def read_checkpoint_retired_records(session_directory: Path) -> dict[str, tuple[str, ...]]:
    """Read `retired_records` (`member_key -> raw_paths`) from `runtime/workflow/checkpoint.json`."""
    checkpoint_path = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if not checkpoint_path.is_file():
        return {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        raw_checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        retired = (
            raw_checkpoint.get("retired_records") if isinstance(raw_checkpoint, dict) else None
        )
        if isinstance(retired, dict):
            return {
                str(member_key): tuple(
                    str(path) for path in paths if isinstance(path, str) and path
                )
                for member_key, paths in retired.items()
                if isinstance(member_key, str) and isinstance(paths, list)
            }
    return {}


def build_normalized_call_usage(
    harness: str,
    model: str | None,
    *,
    input_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int,
    provider_cost_usd: float | None = None,
    pricing_overrides: Mapping[str, ModelPricing],
) -> tuple[str, TokenUsage] | None:
    """Normalize and price one unique LLM API call, returning `(model_label, TokenUsage)` or `None`."""
    clamped_input = max(0, input_tokens)
    clamped_cache_read = max(0, cache_read_tokens)
    clamped_cache_write = max(0, cache_write_tokens)
    clamped_output = max(0, output_tokens)
    total_tokens = clamped_input + clamped_cache_read + clamped_cache_write + clamped_output
    if total_tokens == 0 and not (provider_cost_usd and provider_cost_usd > 0.0):
        return None
    raw_model = model.strip() if model and model.strip() else None
    clean_model = (
        None if raw_model and raw_model.startswith("<") and raw_model.endswith(">") else raw_model
    )
    label = clean_model or f"{harness}:default"
    cost, is_priced = estimate_call_cost(
        clean_model,
        input_tokens=clamped_input,
        cache_read_tokens=clamped_cache_read,
        cache_write_tokens=clamped_cache_write,
        output_tokens=clamped_output,
        provider_cost_usd=provider_cost_usd,
        custom_pricing=pricing_overrides,
    )
    return (
        label,
        TokenUsage(
            turns=1,
            input_tokens=clamped_input,
            cache_read_tokens=clamped_cache_read,
            cache_write_tokens=clamped_cache_write,
            output_tokens=clamped_output,
            cost_usd=cost,
            priced_tokens=total_tokens if is_priced else 0,
            unpriced_tokens=0 if is_priced else total_tokens,
        ),
    )


def handles_match_strict_prefix(
    src_fh: BinaryIO,
    tgt_fh: BinaryIO,
    target_size: int,
) -> bool:
    """Verify the head and tail windows (`<= 4 KB` each) match byte-for-byte on already-open FDs."""
    if target_size <= 0:
        return False
    check_len = min(target_size, MIRROR_PREFIX_CHECK_BYTES)
    try:
        src_fh.seek(0)
        tgt_fh.seek(0)
        if src_fh.read(check_len) != tgt_fh.read(check_len):
            return False
        if target_size > check_len:
            tail_offset = target_size - check_len
            src_fh.seek(tail_offset)
            tgt_fh.seek(tail_offset)
            if src_fh.read(check_len) != tgt_fh.read(check_len):
                return False
    except OSError:
        return False
    return True


def target_is_strict_prefix(source: Path, target: Path, target_size: int) -> bool:
    """Verify the head and tail windows (`<= 4 KB` each) of `target` match `source` byte-for-byte."""
    if target_size <= 0:
        return False
    try:
        with source.open("rb") as src_fh, target.open("rb") as tgt_fh:
            return handles_match_strict_prefix(src_fh, tgt_fh, target_size)
    except OSError:
        return False
