# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, model labels, and English/Chinese UI translations."""

import json
import re
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.saved_transcript import normalize_model_and_effort
from forersi.agent_runtimes.usage_store import infer_role_name
from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_key,
    improvement_percent,
    relative_improvement_percent,
)
from forersi.sessions.manager import resolve_session_storage
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
)
from forersi.workflow_runtimes.quota_recovery import (
    AUTH_STOP_KEYWORDS,
    DEFAULT_QUOTA_FALLBACK_RESET_SECONDS,
    QUOTA_AUTO_RESUME_GRACE_SECONDS,
    QUOTA_RESET_ETA_RE,
    ROLLING_QUOTA_KEYWORDS,
    compact_reset_eta,
    format_compact_eta_seconds,
    parse_quota_stop_actor_and_model,
    parse_reset_eta_seconds,
)

__all__ = [
    "ACTIVE_STATUSES",
    "COLOR_AMBER",
    "COLOR_BLUE",
    "COLOR_GREEN",
    "COLOR_LAVENDER",
    "COLOR_LIME",
    "COLOR_ROSE",
    "COLOR_SKY",
    "STATUS_STYLES",
    "DisplayStatus",
    "GainTier",
    "PauseDiagnostic",
    "classify_measurement_gain",
    "compact_metric_unit",
    "compact_node_owner_badge",
    "display_harness_badge",
    "format_model_effort_badge",
    "localize_knowledge_category",
    "localize_role_noun",
    "localize_system_summary",
    "localize_workgroup_name",
    "measurement_parent_gains",
    "resolve_node_agent_role",
    "resolve_node_display_color",
    "resolve_node_role_model",
    "summarize_pause_reason",
    "translate",
]

type DisplayStatus = ExplorationItemStatus | Literal["blocked"]
type GainTier = Literal["parent", "baseline_only", "parent_only", "regressed", "neutral"]
type PauseKind = Literal[
    "quota",
    "auth",
    "budget",
    "deadline",
    "condition",
    "operator",
    "fault",
    "completed",
]


@dataclass(frozen=True)
class PauseDiagnostic:
    """Human-readable diagnosis and recovery guidance when a session is paused or stopped."""

    kind: PauseKind
    sidebar_token: str
    short_masthead: str
    title: str
    detail: str
    toast: str
    exhausted_model: str | None = None
    reset_eta: str | None = None
    quota_reset_due: bool = False
    auto_resume_ready: bool = False


COLOR_BLUE = "#2f6fed"
COLOR_SKY = "#0891b2"
COLOR_GREEN = "#16a34a"
COLOR_LIME = "#65a30d"
COLOR_AMBER = "#c27803"
COLOR_ROSE = "#e11d48"
COLOR_LAVENDER = "#7c3aed"

ACTIVE_STATUSES: frozenset[DisplayStatus] = frozenset(
    {
        "pending_confirmation",
        "approved",
        "exploring",
        "experimenting",
    }
)

STATUS_STYLES: dict[DisplayStatus, tuple[str, str]] = {
    "pending_confirmation": ("Pending confirmation", "default"),
    "approved": ("Approved", COLOR_GREEN),
    "rejected": ("Rejected", COLOR_ROSE),
    "exploring": ("Exploring", COLOR_BLUE),
    "queued_for_experiment": ("Queued for experiment", COLOR_AMBER),
    "experimenting": ("Experimenting", COLOR_SKY),
    "blocked": ("Blocked", COLOR_LAVENDER),
    "retired": ("Not adopted", "default"),
    "mature": ("Mature", COLOR_GREEN),
}


def measurement_parent_gains(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> list[float]:
    """Return percentage deltas comparing `measurement` against the nearest measured ancestor on each parent branch."""
    key = comparison_key(measurement)
    gains: list[float] = []
    seen_roots: set[str] = set()
    for direct_pid in dict.fromkeys(item.parent_exploration_ids):
        control = next((c for c in measurement.parents if c.exploration_id == direct_pid), None)
        if control is not None:
            delta = relative_improvement_percent(measurement, control.value)
            if delta is not None:
                gains.append(delta)
            continue
        queue = [direct_pid]
        visited: set[str] = set()
        while queue:
            pid = queue.pop(0)
            if pid in visited:
                continue
            visited.add(pid)
            ref_value: float | None = None
            if pid == BASELINE_ID:
                if (base := baselines.get(key)) is not None:
                    ref_value = base.value
            elif (anc_item := items_by_id.get(pid)) is not None:
                valid_match = next(
                    (
                        m
                        for m in anc_item.measurements
                        if comparison_key(m) == key and m.status == "valid" and m.value is not None
                    ),
                    None,
                )
                if valid_match is not None:
                    ref_value = valid_match.value
                else:
                    queue.extend(anc_item.parent_exploration_ids)
            if ref_value is not None and pid not in seen_roots:
                seen_roots.add(pid)
                delta = relative_improvement_percent(measurement, ref_value)
                if delta is not None:
                    gains.append(delta)
    return gains


def classify_measurement_gain(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> GainTier:
    """Distinguish genuine forward gain over parent(s) (`COLOR_GREEN`) from baseline-only gain (`COLOR_LIME`)."""
    if (
        item.exploration_id == BASELINE_ID
        or measurement.status != "valid"
        or measurement.value is None
    ):
        return "neutral"
    key = comparison_key(measurement)
    base_gain = improvement_percent(measurement, baselines.get(key))
    parent_gains = measurement_parent_gains(
        item, measurement, baselines=baselines, items_by_id=items_by_id
    )
    beat_base = base_gain is not None and base_gain > 0.05
    lost_base = base_gain is not None and base_gain < -0.05
    beat_parents = (bool(parent_gains) and min(parent_gains) > 0.05) or (
        not parent_gains and beat_base
    )
    lost_parents = bool(parent_gains) and min(parent_gains) < -0.05

    if beat_parents and not lost_base:
        return "parent"
    if beat_base and not beat_parents:
        return "baseline_only"
    if beat_parents and lost_base:
        return "parent_only"
    if (lost_base and not beat_parents) or (base_gain is None and lost_parents):
        return "regressed"
    return "neutral"


def resolve_node_display_color(
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
) -> str:
    """Resolve card/badge color: `COLOR_GREEN` when advancing over parent(s), `COLOR_LIME` when baseline-only."""
    if item is None or status is None:
        return "default"
    if item.exploration_id == BASELINE_ID and status in ("mature", "approved"):
        return "default"
    if status not in ("mature", "approved", "retired"):
        return STATUS_STYLES[status][1]

    valid_all = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    if not valid_all:
        return COLOR_GREEN if status in ("mature", "approved") else "default"

    adopted = set(item.adopted_conditions)
    scoped = [m for m in valid_all if not adopted or m.condition in adopted]
    candidates = scoped or valid_all
    tiers = {
        classify_measurement_gain(item, m, baselines=baselines, items_by_id=items_by_id)
        for m in candidates
    }
    if "parent" in tiers:
        return COLOR_GREEN
    if "baseline_only" in tiers or "parent_only" in tiers:
        return COLOR_LIME
    return "default"


def translate(text: str, language: UiLanguage) -> str:
    """Return the localized UI string for `text` in `language` (`"en"` or `"zh"`).

    Called via `WorkProgressApp.tr()` across `app`, `details`, and `exploration_graph`. English
    keys serve as the canonical source text and pass through unchanged when `language == "en"` or
    when a key is not present in `ZH_TRANSLATIONS`.
    """
    if language == "zh":
        return ZH_TRANSLATIONS.get(text, text)
    return text


def compact_metric_unit(unit: str) -> str:
    """Shorten verbose unit strings (`tokens/s` -> `tok/s`, `ms/token` -> `ms/tok`) for compact UI."""
    return (
        unit.strip()
        .replace("tokens/s", "tok/s")
        .replace("token/s", "tok/s")
        .replace("ms/token", "ms/tok")
    )


def format_model_effort_badge(
    raw_model: str | None,
    raw_effort: str | None = None,
    *,
    max_cells: int | None = None,
) -> str:
    """Format `model · effort` without duplicate effort tokens, compacting cleanly when tight."""
    model, effort = normalize_model_and_effort(raw_model, raw_effort)
    if not model and not effort:
        return ""
    if not model:
        return effort
    full = f"{model} · {effort}" if effort else model
    if max_cells is None or len(full) <= max_cells:
        return full
    short_model = compact_model_badge(model, max_cells=max_cells)
    compact = f"{short_model} · {effort}" if effort else short_model
    if len(compact) <= max_cells:
        return compact
    if max_cells <= 1:
        return "…"
    return compact[: max_cells - 1] + "…"


ROLE_NOUNS_ZH: dict[str, str] = {
    "Coordinator": "协调者",
    "Explorer": "探索者",
    "Experimenter": "实验者",
    "Checker": "审查者",
    "Watchdog": "巡检者",
    "Auditor": "稽核者",
    "Verifier": "核验者",
    "Supervisor": "监督者",
    "Maintainer": "维护者",
    "Curator": "编纂者",
    "Designer": "设计者",
}


WORKGROUP_NAMES_ZH: dict[str, str] = {
    "global": "全局",
    "explorers": "探索组",
    "experimenters": "实验组",
    "checkers": "审查组",
    "watchdogs": "巡检组",
    "auditors": "稽核组",
    "verifiers": "核验组",
    "supervisors": "监督组",
    "maintainers": "维护组",
    "curators": "编纂组",
    "designers": "设计组",
}


def localize_workgroup_name(workgroup: str, language: UiLanguage) -> str:
    """Return a clean human workgroup label (`探索组` in Chinese, `Explorers` in English)."""
    cleaned = workgroup.strip()
    if not cleaned:
        return ""
    if "/" in cleaned:
        prefix, tail = cleaned.rsplit("/", 1)
        return f"{prefix}/{localize_workgroup_name(tail, language)}"
    lower = cleaned.lower()
    if language == "zh":
        if zh := WORKGROUP_NAMES_ZH.get(lower):
            return zh
        role = infer_role_name(lower.rstrip("s"), {})
        tr_role = translate(role, language)
        if tr_role != role:
            return f"{tr_role}组"
        return cleaned
    builtin_en = {
        "global": "Global",
        "explorers": "Explorers",
        "experimenters": "Experimenters",
        "checkers": "Checkers",
        "watchdogs": "Watchdogs",
        "auditors": "Auditors",
        "verifiers": "Verifiers",
        "supervisors": "Supervisors",
        "maintainers": "Maintainers",
        "curators": "Curators",
        "designers": "Designers",
    }
    return builtin_en.get(lower, cleaned)


def localize_role_noun(role: str, language: UiLanguage) -> str:
    """Return natural role nouns (`探索者`, `实验者`, `监督者`) in Chinese, or `role` in English."""
    if language != "zh":
        return role
    if noun := ROLE_NOUNS_ZH.get(role):
        return noun
    translated = translate(role, language)
    if translated != role and not translated.endswith("者"):
        return f"{translated}者"
    return translated


KNOWLEDGE_CATEGORIES_ZH: dict[str, str] = {
    "evaluation": "评测与实验基建",
    "speculative decoding": "投机解码",
    "speculative-decoding": "投机解码",
    "engineering": "工程与代码演进",
    "architecture": "架构设计",
    "kernels": "算子与内核",
    "workflow": "工作流机制",
    "optimization": "性能优化",
    "algorithms": "算法与数学结构",
    "systems": "系统与运行时",
}

BASELINE_SNAPSHOT_SUMMARY_RE = re.compile(r"^Baseline workflow snapshot \((.+)\)\.?$")
DEPLOYED_INNER_SUMMARY_RE = re.compile(r"^Deployed onto inner session `?([^`.]+?)`?\.?$")
AUDITING_NODES_SUMMARY_RE = re.compile(r"^Auditing (\d+) node\(s\) in `?([^`.]+?)`?\.?$")


def localize_knowledge_category(category_title: str, language: UiLanguage) -> str:
    """Localize common English `knowledge_base/` category folder titles in Chinese UI."""
    cleaned = category_title.strip()
    if language != "zh" or not cleaned:
        return cleaned
    return KNOWLEDGE_CATEGORIES_ZH.get(cleaned.lower(), cleaned)


def localize_system_summary(text: str, language: UiLanguage) -> str:
    """Localize built-in runtime node summaries (`Baseline workflow snapshot`, `Deployed onto...`)."""
    if language != "zh" or not text:
        return text
    stripped = text.strip()
    if stripped == "Registered starting workflow baseline #0.":
        return "已登记初始工作流基线 #0。"
    if match := BASELINE_SNAPSHOT_SUMMARY_RE.match(stripped):
        return f"基线工作流快照（{match.group(1)}）。"
    if match := DEPLOYED_INNER_SUMMARY_RE.match(stripped):
        return f"已部署至内层会话 `{match.group(1)}`。"
    if match := AUDITING_NODES_SUMMARY_RE.match(stripped):
        return f"正在审查 `{match.group(2)}` 中的 {match.group(1)} 个节点。"
    return text


def compact_node_owner_badge(
    app: Any,
    item: ExplorationItem | None,
    *,
    max_cells: int = 28,
) -> str:
    """Format a workflow-neutral `author · model` badge (`explorer-1 · neon`, `supervisor · gpt-5.4`)."""
    author = resolve_node_author_name(item)
    raw_model = resolve_node_role_model(app, item, "explorer")
    model_tag = compact_model_badge(raw_model, max_cells=min(16, max(6, max_cells)))
    if author and model_tag:
        full = f"{author} · {model_tag}"
        if len(full) <= max_cells:
            return full
        if max_cells >= 11:
            model_budget = min(len(model_tag), max(6, (max_cells - 3) // 2))
            short_model = compact_model_badge(raw_model, max_cells=model_budget)
            author_budget = max(4, max_cells - 3 - len(short_model))
            short_author = compact_author_badge(author, max_cells=author_budget)
            return f"{short_author} · {short_model}"
        return compact_author_badge(author, max_cells=max_cells)
    if author:
        return compact_author_badge(author, max_cells=max_cells)
    if model_tag:
        return compact_model_badge(raw_model, max_cells=max_cells)
    return ""


def resolve_node_role_model(
    app: Any,
    item: ExplorationItem | None,
    role: Literal["explorer", "checker", "experimenter"],
) -> str:
    """Resolve the model used by `item`'s `explorer`, `checker`, or `experimenter`."""
    if item is None:
        return ""
    direct = {
        "explorer": item.explorer_model,
        "checker": item.checker_model,
        "experimenter": item.experimenter_model,
    }[role]
    if direct:
        return clean_model_label(direct)

    if role == "explorer" and item.reused_from:
        return resolve_cached_reference_model(app, item.reused_from)

    agent_name = {
        "explorer": item.explorer_name,
        "checker": item.checker_name,
        "experimenter": item.experimenter_name,
    }[role]
    if not agent_name:
        return ""
    expected_workgroup = {
        "explorer": item.workgroup_name or "explorers",
        "checker": "checkers",
        "experimenter": "experimenters",
    }[role]

    team_snapshot = getattr(app, "team_snapshot", None)
    if team_snapshot is not None:
        fallback_model = ""
        for member in team_snapshot.members:
            if member.agent == agent_name and member.model:
                if not expected_workgroup or member.workgroup == expected_workgroup:
                    return clean_model_label(member.model)
                if not fallback_model:
                    fallback_model = clean_model_label(member.model)
        if fallback_model:
            return fallback_model

    usage_summary = getattr(app, "usage_summary", None)
    if usage_summary is not None:
        fallback_usage_model = ""
        for member in usage_summary.members:
            if member.agent != agent_name:
                continue
            candidate_model = ""
            if member.by_model:
                best = max(member.by_model.items(), key=lambda kv: kv[1].total_tokens)[0]
                candidate_model = clean_model_label(best)
            elif member.models:
                candidate_model = clean_model_label(member.models[0])
            if not candidate_model:
                continue
            if not expected_workgroup or member.workgroup == expected_workgroup:
                return candidate_model
            if not fallback_usage_model:
                fallback_usage_model = candidate_model
        if fallback_usage_model:
            return fallback_usage_model
    return ""


def resolve_node_agent_role(
    app: Any,
    agent_name: str | None,
    workgroup_name: str | None,
    fallback_role: str,
) -> str:
    """Resolve `agent_name`'s declared role dynamically across any built-in or custom workflow."""
    if not agent_name:
        return fallback_role
    team_snapshot = getattr(app, "team_snapshot", None)
    if team_snapshot is not None:
        fallback_match = ""
        for member in team_snapshot.members:
            if member.agent == agent_name and member.role:
                if not workgroup_name or member.workgroup == workgroup_name:
                    return member.role
                if not fallback_match:
                    fallback_match = member.role
        if fallback_match:
            return fallback_match
    usage_summary = getattr(app, "usage_summary", None)
    if usage_summary is not None:
        for member in usage_summary.members:
            if member.agent == agent_name and member.role:
                return member.role
    return infer_role_name(agent_name, {}) or fallback_role


ZH_TRANSLATIONS: dict[str, str] = {
    "No explorations to display": "暂无可显示的探索节点",
    "No team members to display": "暂无可显示的团队成员",
    "No measured metrics to plot yet": "暂无可绘制的实验指标",
    "Zoom out (-)": "缩小进展图 (-)",
    "Reset zoom (0)": "重置进展图缩放 (0)",
    "Zoom in (+)": "放大进展图 (+)",
    "Waiting for task submission…": "等待提交任务…",
    "New explorations are paused.": "新探索已暂停。",
    "Exploration is paused.": "探索已暂停。",
    "Waiting for baseline #0 to be registered…": "等待登记基线 #0…",
    "Overview": "概览",
    "Goal": "优化目标",
    "Open →": "进入 →",
    "{total} nodes ({mature} mature)": "{total} 节点（{mature} 已成熟）",
    "{total} nodes": "{total} 节点",
    "Show full goal": "展开全文",
    "Collapse goal": "收起",
    "Explorations": "探索进展",
    "Unadopted": "未采纳",
    "Unadopted ({count})": "未采纳（{count}）",
    "Benchmark comparison": "实验对比",
    "Subworkflows": "子工作流",
    "{count} runs": "共 {count} 个",
    "{count} articles": "{count} 篇知识",
    "Details →": "详情 →",
    "{count} nodes": "共 {count} 个",
    "Node": "节点",
    "Adopted {conditions}": "已采纳：{conditions}",
    "control #{source}": "对照 #{source}",
    "Experiment cleanup unconfirmed": "待确认资源清理",
    "Verify jobs stopped before reusing resources: {nodes}": (
        "复用设备前请核实作业已停止并释放资源：{nodes}"
    ),
    "Cost & usage": "成本与用量",
    "Message space": "消息空间",
    "Message space ({count})": "消息空间（{count} 条）",
    "Global shared": "全局共享",
    "Global messages": "全局消息",
    "Workgroup · {name}": "同组可见 · {name}",
    "Direct messages": "定向消息",
    "Shared benchmarks": "基准与验证",
    "Shared profiles": "性能画像",
    "Shared tools": "共享工具",
    "Shared simulators": "模拟与重放",
    "Shared scripts": "运行脚本",
    "Shared fixtures": "测试样本",
    "Shared module · {name}": "共享模块 · {name}",
    "Team broadcast": "全局广播",
    "Group channel": "组内频道",
    "{count} msgs": "{count} 条消息",
    "latest {time}": "最新 {time}",
    "Global shared ({count})": "全局共享（{count} 项）",
    "Global messages ({count})": "全局消息（{count} 频道）",
    "Workgroup · {name} ({count})": "同组可见 · {name}（{count} 项）",
    "Direct messages ({count})": "定向消息（{count} 频道）",
    "Shared benchmarks ({count})": "基准与验证（{count} 项）",
    "Shared profiles ({count})": "性能画像（{count} 项）",
    "Shared tools ({count})": "共享工具（{count} 项）",
    "Shared simulators ({count})": "模拟与重放（{count} 项）",
    "Shared scripts ({count})": "运行脚本（{count} 项）",
    "Shared fixtures ({count})": "测试样本（{count} 项）",
    "Shared folder · {name} ({count})": "{name}（{count} 项）",
    "No messages in message space yet": "消息空间暂无内容",
    "Task knowledge": "任务知识库",
    "Domain knowledge": "领域知识",
    "Meta-knowledge": "元知识",
    "Domain knowledge ({count})": "知识（{count} 篇）",
    "Meta-knowledge ({count})": "元知识（{count} 篇）",
    "+{count} files": "+{count} 个文件",
    "Companion files ({count})": "配套文件（{count}）",
    "No knowledge entries yet": "暂无知识条目",
    "No token or experiment usage recorded yet": "暂无模型 Token 或实验算力记录",
    "Estimated cost": "估算成本",
    "Unpriced": "未定价",
    "Total tokens": "总 Token",
    "Cache hit": "缓存命中率",
    "cache": "缓存",
    "Active runtime": "活跃运行时长",
    "Experiment compute": "实验算力耗时",
    "{wall} ({units} unit-time)": "{wall}（设备单元时长 {units}）",
    "Unpriced models": "未定价模型",
    "{models} (set rates in ~/.config/forersi/pricing.toml)": (
        "{models}（可在 ~/.config/forersi/pricing.toml 配置单价）"
    ),
    "By role": "按角色查看",
    "By model": "按模型查看",
    "By node": "按节点查看",
    "By member": "按成员查看",
    "($/1M: in/cache/out, ↑ tiered)": "（单价 $/1M：输入/缓存/输出，↑ 含长上下文阶梯）",
    "Role": "角色",
    "Model": "模型",
    "Session overhead": "会话公共开销",
    "Cost": "成本",
    "Rate ($/1M)": "单价 ($/1M)",
    "Share": "占比",
    "Calls": "调用",
    "Input (cached)": "输入（缓存率）",
    "{turns} calls": "{turns} 次调用",
    "Output": "输出",
    "Total": "合计",
    "Est. cost": "估算成本",
    "Members": "按成员查看",
    "Member": "成员",
    "Harness": "运行后端",
    "{tokens} tok": "{tokens} Token",
    "Click for cost & usage details": "点击查看成本与用量明细",
    "Proposal": "节点方案",
    "Proposal summary": "方案说明",
    "Experiments": "实验数据",
    "Watchdog report": "巡查报告",
    "Watchdog #{number}": "巡查报告 #{number}",
    "Review #{number}": "第 {number} 次巡查",
    "Cannot read file": "无法读取文件",
    "Loading report…": "正在读取报告…",
    "Parents": "父节点",
    "base #{parent_id}": "起点 #{parent_id}",
    "fallback base #{parent_id}": "回退起点 #{parent_id}",
    "running": "运行中",
    "Outcome": "实验结论",
    "Experiment details": "实验记录",
    "Experiment running…": "评测运行中…",
    "Duration": "耗时",
    "estimated {duration}": "预计 {duration}",
    "actual {duration}": "实际 {duration}",
    "prior stages: {stages}": "前序阶段：{stages}",
    "prior stages: {count}": "已完成 {count} 个前序阶段",
    "Adopted conditions": "采纳工况",
    "Exploration graph": "探索图",
    "Agent team": "团队",
    "Progress charts": "进展曲线",
    "Milestones": "里程碑演进",
    "Search trajectory": "探索轨迹",
    "X-axis": "横轴",
    "Time": "时间",
    "Step": "步次",
    "Tokens": "Token",
    "Compute": "算力",
    "PNG ↗": "高清图 ↗",
    "Milestones chart": "里程碑图",
    "Trajectory chart": "轨迹图",
    "Opened {name}": "已打开 {name}",
    "Rendering chart PNG…": "正在生成高清图表…",
    "{valid} valid": "{valid} 有效",
    "{screen} screen": "{screen} 快筛",
    "{failed} failed": "{failed} 失败",
    "Control": "全局",
    "Control & oversight": "全局与巡检",
    "Oversight pool": "巡检池",
    "Review pool": "审查池",
    "Experiment pool": "实验池",
    "Exploration pool": "探索池",
    "Workflow roles": "工作流角色",
    "To conclude": "待结项",
    "Pending explorers (×{count})": "待启动探索者（×{count}）",
    "Starts once baseline #0 is registered": "基线 #0 登记通过后启动",
    "Parsing task…": "解析任务需求…",
    "Handling escalation…": "处理巡查上报…",
    "Confirming resume plan…": "确认恢复方案…",
    "Preparing cluster & runbook…": "准备集群环境与实验手册…",
    "Auditing codebase & eval rules…": "摸底代码架构与评测基准…",
    "Studying framework…": "熟悉代码库与评估规范…",
    "Preparing #0 baseline…": "准备 #0 基线…",
    "Selecting direction…": "拟定新探索方向…",
    "Implementing {item}…": "代码实现 {item}…",
    "Implementing…": "代码实现中…",
    "Running {item}…": "运行 {item} 实验…",
    "Running experiment…": "实验运行中…",
    "Checking running experiments…": "巡检后台实验中…",
    "Concluding {item}…": "分析 {item} 实验结果…",
    "Analyzing results…": "分析实验结果…",
    "Auditing {item} publication…": "终审 {item} 发布…",
    "Auditing publication batch…": "批量终审候选发布…",
    "Auditing workflow…": "终审候选工作流…",
    "Cross-branch review…": "跨分支巡检与总结…",
    "Supervising {item}…": "监督 {item}…",
    "Supervising inner run…": "监督内层运行…",
    "Running…": "运行中…",
    "sub {active}/{limit}": "子代理 {active}/{limit}",
    "sub {active}": "子代理 {active}",
    "Queued {item} for experiment": "{item} 排队待测",
    "Waiting on {item} experiment": "等待 {item} 实验结果",
    "Monitoring {item}": "监控 {item} 实验",
    "Ready": "就绪",
    "Queued": "排队中",
    "Sign in required": "需登录",
    "Sign in required ({harnesses})": "需登录（{harnesses}）",
    "Idle": "休眠",
    "Finished": "已结束",
    "{count} reviews": "已发 {count} 份报告",
    "Team": "负责组",
    "Coordinator": "协调",
    "Explorer": "探索",
    "Supervisor": "监督",
    "Maintainer": "维护",
    "Auditor": "稽核",
    "Verifier": "核验",
    "Curator": "编纂",
    "Designer": "设计",
    "Watchdog": "巡检",
    "Checker": "审查",
    "Experimenter": "实验",
    "Design & iteration log": "方案与推进记录",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实验对照",
    "Measurements": "测量指标",
    "Default config OOM (see child control)": "默认参数显存不足（由子分支补测基线）",
    "Baseline failed ({count})": "默认配置评测失败（{count}项）",
    "Evaluation failed ({count})": "评测失败（{count}项）",
    "Revising for retry": "修复重试实现中",
    "Screen": "快筛",
    "Running · est. {duration}": "评测中（预计 {duration}）",
    "Stage {stage} · implementing": "第 {stage} 阶段实现中",
    "Awaiting direction review": "等待方向审核",
    "Implementing & exploring": "方案探索与实现中",
    "Waiting in experiment queue": "排队等待评测资源",
    "Running evaluation…": "评测运行中…",
    "Verified & adopted": "已验证定稿",
    "Unadopted branch": "未采纳",
    "Published": "已发布",
    "Metric": "指标",
    "Measured value": "实验值",
    "Baseline": "基线",
    "vs #{id}": "较 #{id}",
    "Control baseline": "对照基线",
    "Failed": "失败",
    "Improved": "有效提升",
    "Screen reference": "快筛参考",
    "Regressed / failed": "回退/失败",
    "Screening / partial": "快筛/局部",
    "Branch stop reason": "分支停止原因",
    "Paused": "已暂停",
    "Running": "运行中",
    "Completed": "已完成",
    "Interrupted": "已中断",
    "Best vs #0": "当前最优",
    "new": "本轮",
    "Release divider to fit chart": "松开分隔条后自动适配图表",
    "Expand upper pane to view chart": "拉高上方区域以查看图表",
    "{count} messages": "消息 {count} 条",
    "{count} shared files": "共享基建 {count} 项",
    "{count} knowledge articles": "知识条目 {count} 篇",
    "Doc": "文档",
    "Config": "配置",
    "Data": "数据",
    "Registered starting workflow baseline #0.": "已登记初始工作流基线 #0。",
    "New explorations paused": "新探索已暂停",
    "Stopped": "已停止",
    "{phase} ({state})": "{phase}（{state}）",
    "Experiment team blocked": "实验团队受阻",
    "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.": (
        "资源分配失败。请让协调者重新提交任务以重试。"
    ),
    "Experiment cleanup is unconfirmed.": "实验资源清理尚未确认。",
    "Verify cleanup and notify the Coordinator.": "请核实清理后通知协调者。",
    "Check that jobs stopped and resources were released.": "请核实作业是否结束、资源是否释放。",
    "No experiment result yet": "暂无实验数据",
    "External reference": "外部引用",
    "Reused": "复用",
    "Reused {source}": "复用 {source}",
    "Resuming workflow…": "正在恢复工作流…",
    "Terminating task…": "正在终止任务…",
    "Pending confirmation": "待确认",
    "Reviewing reference adoption…": "审核历史引用迁移…",
    "Approved": "已批准",
    "Rejected": "已拒绝",
    "Exploring": "探索中",
    "Queued for experiment": "实验排队中",
    "Experimenting": "实验中",
    "Blocked": "受阻",
    "Not adopted": "未采纳",
    "Mature": "已成熟",
    "ref": "快筛",
    "Subscriptions & budgets": "账号与预算",
    "Accounts & budgets": "账号与预算",
    "Models & budgets": "账号与预算",
    "Retry resume": "立即重试恢复",
    "By harness & budget": "按后端统计",
    "Cap": "分项上限",
    "Unlimited": "不限",
    "Healthy": "正常",
    "Quota out": "额度用尽",
    "Cap reached": "已达上限",
    "Partial quota": "部分模型限流",
    "Failover active": "已自动接力",
    "Click any member card to open its terminal": "点击成员卡片可直达对话终端",
    "Compute slots": "实验资源",
    "{online} online · {busy} in use ({total} total)": "已申请 {online} · 使用中 {busy}（共 {total}）",
    "{online} online · {busy} in use": "已申请 {online} · 使用中 {busy}",
    "Local host": "本机资源",
    "{cores} cores{ram} · {free:.1f} GiB free": "{cores} 核{ram} · 磁盘可用 {free:.1f} GiB",
    "Compute & local resources": "实验与本机资源",
    "Local machine": "本机环境",
    "{cores} CPU cores": "{cores} 核 CPU",
    "{ram:.0f} GiB RAM": "{ram:.0f} GiB 内存",
    "load {load:.1f}": "负载 {load:.1f}",
    "Disk {free:.1f} / {total:.1f} GiB free ({used:.0f}% used)": (
        "磁盘可用 {free:.1f} / {total:.1f} GiB（已用 {used:.0f}%）"
    ),
    "Target environment": "目标环境",
    "Resource slot": "资源槽位",
    "Status": "状态",
    "Active lease": "当前占用",
    "Specification": "规格说明",
    "In use": "使用中",
    "Standby": "待申请",
    "Live experiments": "实验实时进展",
    "{mature} mature / {total} nodes": "{mature} 已成熟 / 共 {total} 节点",
    "Active workflow #{cid}": "当前工作流 #{cid}",
    "{count} mature": "{count} 已成熟",
    "{count} running": "{count} 实验中",
    "{count} awaiting review": "{count} 待复核",
    "{count} queued": "{count} 排队",
    "Open experiments →": "进入实验详情 →",
    "Condition / Metric": "条件 / 指标",
    "#0 Baseline": "#0 基线",
    "Best valid": "当前最优",
    "Change": "提升",
    "awaiting review": "待复核",
    "Awaiting review": "已测待审",
    "Slots {busy}/{online} ({total})": "槽位 {busy}/{online}（共 {total}）",
    "Slots {busy}/{online}": "槽位 {busy}/{online}",
    "Inner experiments · {name}": "内层实验 ({name})",
}


def display_harness_badge(harness_name: str) -> str:
    """Format canonical harness names into concise operator labels (`antigravity` -> `agy`)."""
    cleaned = harness_name.strip().lower()
    if cleaned in ("antigravity", "agy"):
        return "agy"
    if cleaned in ("claude_code", "claude"):
        return "claude"
    return cleaned or "default"


def summarize_pause_reason(
    *,
    state_value: str | None,
    stop_reason: str | None,
    task_stop_cause: str | None,
    task_stop_reason: str | None,
    language: UiLanguage,
    paused_at_epoch: float | None = None,
    now_epoch: float | None = None,
    auto_resume_enabled: bool = False,
) -> PauseDiagnostic | None:
    """Classify and localize why a session is currently paused, stopped, or failed."""
    if state_value in (None, "running", "unknown"):
        return None
    is_zh = language == "zh"
    raw = " ".join((task_stop_reason or stop_reason or "").split()).strip()
    lower = raw.lower()
    clean_raw = strip_raw_json_diagnostics(raw)

    if task_stop_cause == "deadline":
        title = "运行时间已达上限" if is_zh else "Time budget reached"
        short = "运行时间已达上限" if is_zh else "Time budget reached"
        detail = (
            "已达到设定的运行时间上限。"
            if is_zh
            else (clean_raw or "Configured time limit reached.")
        )
        return PauseDiagnostic("deadline", "stopped_deadline", short, title, detail, detail)

    if task_stop_cause == "budget":
        title = "预算已达上限" if is_zh else "Cost / token budget reached"
        short = "预算已达上限" if is_zh else "Budget limit reached"
        detail = (
            "已达到设定的费用或 Token 上限。"
            if is_zh
            else (clean_raw or "Configured cost or token budget reached.")
        )
        return PauseDiagnostic("budget", "stopped_budget", short, title, detail, detail)

    if task_stop_cause == "condition":
        title = "已达标停止" if is_zh else "Stop condition met"
        return PauseDiagnostic(
            "condition", "stopped_condition", title, title, clean_raw or title, clean_raw or title
        )

    if state_value == "completed":
        title = "任务已完成" if is_zh else "Session completed"
        msg = (
            "工作流已正常结项。"
            if (is_zh and not contains_cjk(clean_raw))
            else (clean_raw or title)
        )
        return PauseDiagnostic("completed", "completed", title, title, msg, msg)

    if "per-harness budget reached" in lower or any(kw in lower for kw in ROLLING_QUOTA_KEYWORDS):
        member, model = parse_quota_stop_actor_and_model(raw)
        eta_m = QUOTA_RESET_ETA_RE.search(raw)
        raw_eta_str = eta_m.group(1) if eta_m else ""
        init_eta_secs = parse_reset_eta_seconds(raw_eta_str) if raw_eta_str else None
        reset_due = False
        auto_resume_ready = False
        is_user_harness_cap = "per-harness budget reached" in lower
        effective_eta_secs = (
            init_eta_secs
            if init_eta_secs is not None
            else (
                DEFAULT_QUOTA_FALLBACK_RESET_SECONDS
                if (
                    paused_at_epoch is not None
                    and paused_at_epoch > 0.0
                    and not is_user_harness_cap
                )
                else None
            )
        )
        if effective_eta_secs is not None and paused_at_epoch is not None and paused_at_epoch > 0.0:
            now_ts = time.time() if now_epoch is None else now_epoch
            elapsed = max(0.0, now_ts - paused_at_epoch)
            rem_secs = effective_eta_secs - elapsed
            if rem_secs <= 0.0:
                reset_due = True
                auto_resume_ready = (
                    (-rem_secs) >= QUOTA_AUTO_RESUME_GRACE_SECONDS if auto_resume_enabled else False
                )
                eta = None
            else:
                eta = format_compact_eta_seconds(rem_secs) if init_eta_secs is not None else None
        else:
            eta = compact_reset_eta(raw_eta_str) if raw_eta_str else None

        if reset_due:
            if is_zh:
                title = "模型额度重置时间已到"
                short = f"{model} 额度预计已重置" if model else "额度预计已重置"
                actor_zh = format_member_actor_zh(member)
                who = (
                    f"{actor_zh} 使用的 {model}" if (actor_zh and model) else (model or "当前模型")
                )
                if auto_resume_enabled:
                    detail = f"{who} 预计额度重置时间已到，正在自动尝试恢复…"
                    toast = f"{model or '当前模型'} 预计额度重置时间已到，正在从断点恢复运行…"
                else:
                    detail = f"{who} 预计额度重置时间已到。"
                    toast = f"{model or '当前模型'} 预计额度重置时间已到，可恢复运行。"
            else:
                title = "Quota reset window reached"
                short = f"{model} quota reset ready" if model else "Quota reset ready"
                who = f"{model} on {member}" if (member and model) else (model or "Active model")
                if auto_resume_enabled:
                    detail = f"{who} passed its quota reset window; auto-resuming…"
                    toast = f"{model or 'Active model'} quota reset window reached; resuming…"
                else:
                    detail = f"{who} passed its quota reset window."
                    toast = f"{model or 'Active model'} quota reset window reached."
            return PauseDiagnostic(
                "quota",
                "paused_quota_ready",
                short,
                title,
                detail,
                toast,
                exhausted_model=model or None,
                reset_eta=None,
                quota_reset_due=True,
                auto_resume_ready=auto_resume_ready,
            )

        if is_zh:
            title = "当前模型额度已用尽"
            eta_part = f"（约 {eta} 后重置）" if eta else ""
            short = f"{model} 额度已用尽{eta_part}" if model else f"当前模型额度已用尽{eta_part}"
            actor_zh = format_member_actor_zh(member)
            who = f"{actor_zh} 使用的 {model}" if (actor_zh and model) else (model or "当前模型")
            detail = f"{who} 达到额度上限{eta_part}。"
            toast = f"{model or '当前模型'} 额度尚未重置{eta_part}，可换号或切换模型。"
        else:
            title = "Model quota reached"
            eta_part = f" (resets in {eta})" if eta else ""
            short = (
                f"{model} quota reached{eta_part}" if model else f"Model quota reached{eta_part}"
            )
            who = f"{model} on {member}" if (member and model) else (model or "Active model")
            detail = f"{who} hit its quota limit{eta_part}."
            toast = f"Out of quota: {model or 'active model'}{eta_part}."
        return PauseDiagnostic(
            "quota",
            "paused_quota",
            short,
            title,
            detail,
            toast,
            exhausted_model=model or None,
            reset_eta=eta,
        )

    if any(kw in lower for kw in AUTH_STOP_KEYWORDS):
        title = "需要完成账号登录" if is_zh else "Sign-in required"
        detail = (
            "当前运行后端需要登录授权。" if is_zh else "The active backend requires authentication."
        )
        return PauseDiagnostic("auth", "paused_auth", title, title, detail, detail)

    if (
        task_stop_cause == "operator"
        or not raw
        or lower.startswith(("paused by ", "stopped by user", "paused from ui", "stopped from ui"))
    ):
        is_term = task_stop_cause == "operator"
        tok = "stopped" if is_term else "paused"
        if is_zh:
            title = "已手动终止" if is_term else "已暂停"
            detail = "会话已手动终止。" if is_term else "会话处于暂停待命状态。"
        else:
            title = "Terminated" if is_term else "Paused"
            detail = "Session terminated by operator." if is_term else "Session is paused."
        return PauseDiagnostic("operator", tok, title, title, detail, detail)

    if any(
        kw in lower
        for kw in (
            "server_not_running",
            "turn interrupted",
            "failed to submit",
            "connection reset",
            "broken pipe",
        )
    ):
        sidebar_tok = "interrupted" if state_value == "interrupted" else "paused_fault"
        if is_zh:
            title = "终端连接曾中断"
            detail = "终端重连期间中断了当前轮次，已完成节点与检查点均完好保留。"
        else:
            title = "Workspace connection interrupted"
            detail = "An in-flight agent turn was interrupted on terminal disconnect; checkpoints are intact."
        return PauseDiagnostic("fault", sidebar_tok, title, title, detail, detail)

    sidebar_tok = (
        "failed"
        if state_value == "failed"
        else ("interrupted" if state_value == "interrupted" else "paused_fault")
    )
    title = "运行异常暂停" if is_zh else "Paused on runtime error"
    short_raw = clean_raw if len(clean_raw) <= 56 else f"{clean_raw[:53]}..."
    short = (f"{title}：{short_raw}" if is_zh else f"{title}: {short_raw}") if short_raw else title
    if is_zh:
        if clean_raw and contains_cjk(clean_raw):
            detail = f"{clean_raw}（检查点已保存）。"
        elif clean_raw:
            detail = f"异常原因：{clean_raw}（检查点已保存）。"
        else:
            detail = "运行过程中遇到临时异常，检查点已保存。"
    else:
        detail = f"{clean_raw} (checkpoint saved)." if clean_raw else "Paused on runtime error."
    return PauseDiagnostic("fault", sidebar_tok, short, title, detail, detail)


# ------------------------------------------------------------------
# Internal badge, model-lookup, and diagnostic formatting helpers
# ------------------------------------------------------------------

MEMBER_INDEX_SUFFIX_RE = re.compile(r"^(.+?)([-_]\d+)$")


def clean_model_label(raw_model: str | None) -> str:
    """Normalize display or transcript model strings into clean canonical model IDs."""
    return normalize_model_and_effort(raw_model)[0]


def compact_model_badge(raw_model: str | None, *, max_cells: int = 14) -> str:
    """Shorten a model ID (`gemini-4-neon` -> `neon`, `claude-opus-4-6` -> `opus-4.6`) for cards."""
    cleaned = clean_model_label(raw_model)
    if not cleaned:
        return ""
    lower = cleaned.lower()
    aliases = {
        "gemini-4-neon": "neon",
        "gemini-4-hydrogen": "hydrogen",
        "gemini-4-carbon": "carbon",
        "claude-opus-4-6": "opus-4.6",
        "claude-4.6-opus": "opus-4.6",
        "claude-sonnet-4-6": "sonnet-4.6",
        "claude-4.6-sonnet": "sonnet-4.6",
        "claude-haiku-4-5": "haiku-4.5",
        "gemini-3.1-pro-preview": "gemini-3.1-pro",
        "gemini-3-flash-preview": "gemini-3-flash",
    }
    short = aliases.get(lower, cleaned)
    if len(short) > max_cells:
        return short[: max(1, max_cells - 1)] + "…"
    return short


def compact_author_badge(raw_author: str | None, *, max_cells: int = 16) -> str:
    """Shorten a node author member or workgroup name while preserving any trailing `-<N>` index."""
    if not raw_author:
        return ""
    cleaned = raw_author.strip()
    if len(cleaned) <= max_cells:
        return cleaned
    if max_cells <= 1:
        return "…"
    if (match := MEMBER_INDEX_SUFFIX_RE.match(cleaned)) is not None:
        stem, suffix = match.group(1), match.group(2)
        if len(suffix) + 2 <= max_cells:
            keep = max_cells - len(suffix) - 1
            return f"{stem[:keep]}…{suffix}"
    return cleaned[: max_cells - 1] + "…"


def resolve_node_author_name(item: ExplorationItem | None) -> str:
    """Return the workflow-neutral member (or workgroup fallback) that authored `item` in this session."""
    if item is None or item.reused_from:
        return ""
    if item.explorer_name and (member := item.explorer_name.strip()):
        return member
    if (
        item.workgroup_name
        and (workgroup_name := item.workgroup_name.strip())
        and workgroup_name != "global"
    ):
        return workgroup_name
    return ""


def resolve_cached_reference_model(app: Any, reused_from: str) -> str:
    """Look up a reused node's original creator model from sibling `<output_dir>/<ref_session>` once."""
    cache: dict[str, str] | None = getattr(app, "reference_model_cache", None)
    if cache is None:
        cache = {}
        with suppress(AttributeError):
            app.reference_model_cache = cache
    if reused_from in cache:
        return cache[reused_from]

    result = ""
    session_dir: Path | None = getattr(app, "session_directory", None)
    if session_dir is not None:
        output_root = session_dir.parent
        current_reference = reused_from
        visited: set[str] = set()
        for _ in range(4):
            if current_reference in visited:
                break
            visited.add(current_reference)
            reference_session, separator, reference_id = current_reference.rpartition(" #")
            if not separator or not reference_session.strip() or not reference_id.strip():
                break
            reference_name = reference_session.strip()
            reference_dir = output_root / reference_name
            if not reference_dir.is_dir():
                with suppress(OSError):
                    reference_dir = (
                        resolve_session_storage(reference_name, output_root) / reference_name
                    )
            if not reference_dir.is_dir():
                break
            source_item: ExplorationItem | None = None
            with suppress(OSError, ValueError, FileNotFoundError):
                source_item = ExplorationPool(reference_dir, read_only=True).get(
                    reference_id.strip()
                )
            if source_item is None:
                break
            if source_item.explorer_model:
                result = clean_model_label(source_item.explorer_model)
                break
            if source_item.reused_from:
                current_reference = source_item.reused_from
                continue
            if source_item.explorer_name:
                result = read_saved_agent_model(
                    reference_dir, source_item.workgroup_name, source_item.explorer_name
                )
            break
    cache[reused_from] = result
    return result


def read_saved_agent_model(
    session_dir: Path,
    workgroup_name: str | None,
    agent_name: str,
) -> str:
    """Read `(workgroup_name, agent_name)`'s primary model from a saved session directory."""
    with suppress(OSError, ValueError):
        states = json.loads((session_dir / "runtime" / "agent_states.json").read_text("utf-8"))
        for entry in states.get("members", ()):
            if (
                isinstance(entry, dict)
                and entry.get("agent") == agent_name
                and (not workgroup_name or entry.get("workgroup") == workgroup_name)
                and (raw := str(entry.get("model") or "").strip())
            ):
                return clean_model_label(raw)
    with suppress(OSError, ValueError):
        usage = json.loads((session_dir / "runtime" / "usage.json").read_text("utf-8"))
        for entry in usage.get("members", ()):
            if (
                isinstance(entry, dict)
                and entry.get("agent") == agent_name
                and (not workgroup_name or entry.get("workgroup") == workgroup_name)
            ):
                by_model = entry.get("by_model")
                if isinstance(by_model, dict) and by_model:
                    best = max(
                        by_model.items(),
                        key=lambda kv: (
                            int(kv[1].get("total_tokens", 0)) if isinstance(kv[1], dict) else 0
                        ),
                    )[0]
                    if best:
                        return clean_model_label(str(best))
                models = entry.get("models")
                if isinstance(models, list) and models and models[0]:
                    return clean_model_label(str(models[0]))
    return ""


def format_member_actor_zh(raw_member: str) -> str:
    """Format `explorers/explorer-7` or `global/coordinator` into natural Chinese (`探索者 explorer-7`)."""
    cleaned = raw_member.strip()
    if not cleaned:
        return ""
    agent = cleaned.rsplit("/", 1)[-1]
    role_prefix = agent.split("-", 1)[0]
    role_zh = localize_role_noun(role_prefix, "zh")
    if role_zh and role_zh != role_prefix:
        return f"{role_zh} {agent}"
    return agent


def strip_raw_json_diagnostics(raw: str) -> str:
    """Remove raw JSON RPC payloads and ephemeral terminal pane IDs from user-facing messages."""
    no_json = re.sub(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", raw)
    no_term = re.sub(r"\bterm_[0-9_a-zA-Z]+\b", "", no_json)
    return " ".join(no_term.split()).strip(" :;,-")
