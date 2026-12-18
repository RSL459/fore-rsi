# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared token-usage value models, member-stem encoding, and incremental JSONL/member LRU caches.

Provides harness-neutral building blocks (`TokenUsage`, `MemberUsage`, `MemberAccumulator`,
`iter_jsonl_dicts`, and stat-keyed `MEMBER_USAGE_CACHE`) consumed by per-adapter usage modules
(`pi/usage.py`, `claude_code/usage.py`, `codex/usage.py`, `antigravity/usage.py`) and aggregated
by `forersi.agent_runtimes.usage`.
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from forersi.agent_runtimes.pricing import (
    ModelPricing,
    estimate_call_cost,
    float_field,
    int_field,
)
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

type JsonRecordSlimmer = Callable[[dict[str, object]], dict[str, object] | None]

__all__ = [
    "AGENT_NUMBER_SUFFIX_RE",
    "JSONL_CACHE_LOCK",
    "MEMBER_USAGE_CACHE",
    "MemberAccumulator",
    "MemberUsage",
    "QuotaAmount",
    "QuotaObservation",
    "QuotaReading",
    "SubscriptionWindow",
    "TokenUsage",
    "can_use_claude_transcript_link",
    "decode_member_entry",
    "encode_member_stem",
    "infer_role_name",
    "iter_jsonl_dicts",
    "latest_subscription_windows",
    "lookup_cached_member",
    "merge_codex_rollout_files",
    "parse_usage_map",
    "quota_event_time",
    "sort_usage_map",
    "stat_sig",
    "store_cached_member",
    "workgroup_rank",
]

MEMBER_ENTRY_RE = re.compile(r"^member-([0-9a-f]+)-([0-9a-f]+)(?:\.(.+))?$")
AGENT_NUMBER_SUFFIX_RE = re.compile(r"-(\d+)$")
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
JSONL_USAGE_CACHE: OrderedDict[
    tuple[Path, JsonRecordSlimmer], tuple[int, int, list[dict[str, object]]]
] = OrderedDict()
MEMBER_USAGE_CACHE: OrderedDict[tuple[object, ...], MemberUsage | None] = OrderedDict()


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


def quota_event_time(value: object) -> float | None:
    """Read a timezone-aware transcript timestamp, preserving fractional seconds."""
    if isinstance(value, str):
        with suppress(ValueError, OSError, OverflowError):
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                return stamp.timestamp()
    return None


class QuotaObservation(BaseModel, frozen=True, strict=True):
    """One provider observation. All timestamps use Unix seconds, independent of task clocks."""

    source: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    limit_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    observed_at: float = Field(gt=0)
    resets_at: int | None = Field(default=None, gt=0)

    @field_validator("observed_at", "resets_at")
    @classmethod
    def validate_local_timestamp(cls, value: int | float | None) -> int | float | None:
        """Reject timestamps outside the local platform's supported calendar range."""
        if value is not None:
            try:
                datetime.fromtimestamp(value)
            except (OSError, OverflowError, ValueError) as error:
                raise ValueError("Unsupported subscription timestamp") from error
        return value

    @property
    def harness(self) -> str:
        """Return the backend prefix of the native source field."""
        return self.source.partition(".")[0]

    @staticmethod
    def read_saved(raw: object) -> tuple[QuotaReading, ...]:
        """Discard malformed entries without losing the member's token accounting."""
        windows: list[QuotaReading] = []
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                try:
                    model = QuotaAmount if "unit" in entry else SubscriptionWindow
                    windows.append(model.model_validate(entry))
                except ValidationError:
                    continue
        return latest_subscription_windows(windows)


class SubscriptionWindow(QuotaObservation):
    """An observed percentage for a rolling subscription window."""

    window_minutes: int = Field(gt=0)
    remaining_percent: float = Field(ge=0, le=100)

    @classmethod
    def from_rate_limits(cls, source: str, limits: object, timestamp: object) -> tuple[Self, ...]:
        """Read the rolling limits shared by Codex events and Pi's Codex response headers."""
        observed_at = quota_event_time(timestamp)
        if not isinstance(limits, dict) or observed_at is None:
            return ()
        windows = []
        for key in ("primary", "secondary"):
            window = limits.get(key)
            if not isinstance(window, dict):
                continue
            used = window.get("used_percent")
            if type(used) not in (float, int) or not 0 <= used <= 100:
                continue
            with suppress(ValidationError):
                windows.append(
                    cls(
                        source=source,
                        limit_id=limits.get("limit_id") or "codex",
                        window_minutes=window.get("window_minutes"),
                        remaining_percent=100 - used,
                        observed_at=observed_at,
                        resets_at=window.get("resets_at"),
                    )
                )
        return tuple(windows)

    def expired(self, now: float) -> bool:
        """Never carry a reading across a reset or beyond a full window if reset is absent."""
        if self.resets_at is not None:
            return now >= self.resets_at
        return now - self.observed_at >= self.window_minutes * 60


class QuotaAmount(QuotaObservation):
    """An absolute provider balance, plan allowance or short-lived request limit."""

    kind: Literal["balance", "key", "organization", "rate", "plan"]
    unit: str = Field(
        pattern=r"^(?:[A-Z]{3}|requests|tokens|input-tokens|output-tokens|credits|percent)$"
    )
    remaining: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_unit(self) -> Self:
        """Keep throughput counters separate from money and subscription percentages."""
        if self.kind == "rate":
            if (
                self.unit not in ("requests", "tokens", "input-tokens", "output-tokens")
                or self.remaining < 0
                or not self.remaining.is_integer()
            ):
                raise ValueError("Expected a non-negative integer rate limit")
        elif self.kind == "plan":
            if (
                self.remaining < 0
                or self.unit not in ("credits", "percent", "requests", "tokens")
                or (self.unit == "percent" and self.remaining > 100)
            ):
                raise ValueError("Invalid plan allowance")
        elif not self.unit.isupper():
            raise ValueError("Expected an account currency")
        return self

    def expired(self, now: float) -> bool:
        """Expire counters promptly even if a provider omits the reset time."""
        lifetime = 60 if self.kind == "rate" else 300
        return (
            self.resets_at is not None and now >= self.resets_at
        ) or now - self.observed_at >= lifetime


type QuotaReading = SubscriptionWindow | QuotaAmount


def latest_subscription_windows[Reading: QuotaReading](
    observations: Iterable[Reading],
) -> tuple[Reading, ...]:
    """Keep one reading per provider, pool and unit across roles and subworkflows."""
    latest: dict[tuple[str, str, int, str], Reading] = {}
    for window in observations:
        if isinstance(window, SubscriptionWindow):
            key = (window.source, window.limit_id, window.window_minutes, "")
        else:
            key = (window.source, window.limit_id, 0, f"{window.kind}.{window.unit}")
        prior = latest.get(key)
        if prior is None or window.observed_at >= prior.observed_at:
            latest[key] = window
    return tuple(latest[key] for key in sorted(latest))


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
    subscription_windows: tuple[QuotaReading, ...] = ()

    @staticmethod
    def reconcile(live: MemberUsage | None, saved: MemberUsage | None) -> MemberUsage | None:
        """Choose monotonic token totals and latest quota readings independently."""
        if live is None:
            return saved
        if saved is not None and live.usage.total_tokens < saved.usage.total_tokens:
            return saved.merge_observations(live)
        return live.with_saved_observations(saved)

    def with_saved_observations(self, saved: MemberUsage | None) -> MemberUsage:
        """Prefer current pricing unless the transcript contains only quota observations."""
        if saved is not None and self.usage.total_tokens == 0 and self.usage.cost_usd == 0:
            return saved.merge_observations(self)
        return self.merge_observations(saved)

    def merge_observations(self, other: MemberUsage | None) -> MemberUsage:
        """Preserve recent quota readings even when the richer token history is older."""
        if other is None or not other.subscription_windows:
            return self
        windows = latest_subscription_windows(
            (*other.subscription_windows, *self.subscription_windows)
        )
        return (
            self
            if windows == self.subscription_windows
            else replace(self, subscription_windows=windows)
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize member usage for `runtime/usage.json`."""
        payload: dict[str, object] = {
            "workgroup": self.workgroup,
            "agent": self.agent,
            "role": self.role,
            "harness": self.harness,
            "models": list(self.models),
            "usage": self.usage.to_dict(),
            "by_model": {model: usage.to_dict() for model, usage in self.by_model.items()},
        }

        if self.subscription_windows:
            payload["subscription_windows"] = [
                window.model_dump() for window in self.subscription_windows
            ]
        return payload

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
            subscription_windows=tuple(
                window
                for window in QuotaObservation.read_saved(raw.get("subscription_windows"))
                if window.harness == harness
                and (
                    (
                        isinstance(window, SubscriptionWindow)
                        and window.source in ("codex.rate_limits", "pi.codex_headers")
                    )
                    or (
                        isinstance(window, QuotaAmount)
                        and window.source == "pi.rate_headers"
                        and window.kind == "rate"
                    )
                )
            ),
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

    def add_call(
        self,
        model: str | None,
        *,
        input_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int,
        provider_cost_usd: float | None = None,
        pricing_overrides: Mapping[str, ModelPricing],
    ) -> None:
        """Record one unique model call if it consumed tokens or reported positive cost."""
        clamped_input = max(0, input_tokens)
        clamped_cache_read = max(0, cache_read_tokens)
        clamped_cache_write = max(0, cache_write_tokens)
        clamped_output = max(0, output_tokens)
        total_tokens = clamped_input + clamped_cache_read + clamped_cache_write + clamped_output
        if total_tokens == 0 and not (provider_cost_usd and provider_cost_usd > 0.0):
            return
        clean_model = model.strip() if model and model.strip() else None
        label = clean_model or f"{self.harness}:default"
        cost, is_priced = estimate_call_cost(
            clean_model,
            input_tokens=clamped_input,
            cache_read_tokens=clamped_cache_read,
            cache_write_tokens=clamped_cache_write,
            output_tokens=clamped_output,
            provider_cost_usd=provider_cost_usd,
            custom_pricing=pricing_overrides,
        )
        call_usage = TokenUsage(
            turns=1,
            input_tokens=clamped_input,
            cache_read_tokens=clamped_cache_read,
            cache_write_tokens=clamped_cache_write,
            output_tokens=clamped_output,
            cost_usd=cost,
            priced_tokens=total_tokens if is_priced else 0,
            unpriced_tokens=0 if is_priced else total_tokens,
        )
        if label not in self.by_model:
            self.model_order.append(label)
        self.by_model[label] = self.by_model[label].add(call_usage)

    def build(self, *, subscription_windows: tuple[QuotaReading, ...] = ()) -> MemberUsage:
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
            subscription_windows=subscription_windows,
            usage=total,
            by_model=dict(self.by_model),
        )


def iter_jsonl_dicts(
    path: Path,
    slimmer: JsonRecordSlimmer,
) -> Sequence[dict[str, object]]:
    """Return slimmed JSON object rows from `path`, incrementally reading only newly appended bytes."""
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except OSError:
        return ()

    cache_key = (resolved, slimmer)
    with JSONL_CACHE_LOCK:
        cached = JSONL_USAGE_CACHE.get(cache_key)
        if cached is not None and cached[0] == stat.st_ino and cached[1] == stat.st_size:
            JSONL_USAGE_CACHE.move_to_end(cache_key)
            return cached[2]

    start_offset = 0
    prior_rows: list[dict[str, object]] = []
    if cached is not None and cached[0] == stat.st_ino and stat.st_size > cached[1]:
        start_offset = cached[1]
        prior_rows = list(cached[2])

    try:
        with resolved.open("rb") as stream:
            if start_offset > 0:
                stream.seek(start_offset)
            chunk = stream.read()
    except OSError:
        return prior_rows

    if not chunk:
        return prior_rows

    last_newline = chunk.rfind(b"\n")
    if last_newline == -1:
        # Avoid advancing past a partial line still being flushed by a live CLI process.
        try:
            parsed = json.loads(chunk.decode("utf-8", errors="replace").strip())
        except ValueError:
            return prior_rows
        if isinstance(parsed, dict) and (slim := slimmer(parsed)) is not None:
            return [*prior_rows, slim]
        return prior_rows

    complete_bytes = chunk[: last_newline + 1]
    new_offset = start_offset + len(complete_bytes)
    new_rows = prior_rows
    for raw_line in complete_bytes.decode("utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(parsed, dict) and (slim := slimmer(parsed)) is not None:
            new_rows.append(slim)

    tail = chunk[last_newline + 1 :].strip()
    transient_tail: list[dict[str, object]] = []
    if tail:
        try:
            tail_parsed = json.loads(tail.decode("utf-8", errors="replace"))
        except ValueError:
            tail_parsed = None
        if isinstance(tail_parsed, dict) and (slim_tail := slimmer(tail_parsed)) is not None:
            transient_tail.append(slim_tail)

    with JSONL_CACHE_LOCK:
        JSONL_USAGE_CACHE[cache_key] = (stat.st_ino, new_offset, new_rows)
        JSONL_USAGE_CACHE.move_to_end(cache_key)
        while len(JSONL_USAGE_CACHE) > MAX_CACHED_TRANSCRIPTS:
            JSONL_USAGE_CACHE.popitem(last=False)
    return [*new_rows, *transient_tail] if transient_tail else new_rows


def stat_sig(path: Path) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path`, or `None` when absent."""
    try:
        file_stat = path.stat()
    except OSError:
        return None
    return (file_stat.st_mtime_ns, file_stat.st_size)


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
