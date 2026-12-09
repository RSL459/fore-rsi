# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, model labels, and English/Chinese UI translations."""

import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.usage_store import infer_role_name
from forersi.config import UiLanguage
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

type DisplayStatus = ExplorationItemStatus | Literal["blocked"]

COLOR_BLUE = "#2f6fed"
COLOR_SKY = "#0891b2"
COLOR_GREEN = "#16a34a"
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


MODEL_EFFORT_PAREN_RE = re.compile(r"\s*\((?:low|medium|high|xhigh|max)\)\s*$", flags=re.IGNORECASE)
MODEL_EFFORT_SUFFIX_RE = re.compile(
    r"^(gemini-[0-9a-z.-]+?)-(?:low|medium|high|xhigh|max)$",
    flags=re.IGNORECASE,
)


def clean_model_label(raw_model: str | None) -> str:
    """Normalize display or transcript model strings into clean canonical model IDs."""
    if not raw_model:
        return ""
    cleaned = MODEL_EFFORT_PAREN_RE.sub("", raw_model.strip()).strip()
    lower = cleaned.lower()
    if lower in ("gemini 4 neon", "gemini-4-neon"):
        return "gemini-4-neon"
    if lower in ("gemini 4 hydrogen", "gemini-4-hydrogen"):
        return "gemini-4-hydrogen"
    if lower in ("gemini 4 carbon", "gemini-4-carbon"):
        return "gemini-4-carbon"
    if match := MODEL_EFFORT_SUFFIX_RE.match(cleaned):
        return match.group(1).lower()
    return cleaned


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
    expected_wg = {
        "explorer": item.workgroup_name or "explorers",
        "checker": "checkers",
        "experimenter": "experimenters",
    }[role]

    team_snapshot = getattr(app, "team_snapshot", None)
    if team_snapshot is not None:
        fallback_model = ""
        for member in team_snapshot.members:
            if member.agent == agent_name and member.model:
                if not expected_wg or member.workgroup == expected_wg:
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
            if not expected_wg or member.workgroup == expected_wg:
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
        current_ref = reused_from
        visited: set[str] = set()
        for _ in range(4):
            if current_ref in visited:
                break
            visited.add(current_ref)
            ref_session, sep, ref_id = current_ref.rpartition(" #")
            if not sep or not ref_session.strip() or not ref_id.strip():
                break
            ref_dir = output_root / ref_session.strip()
            if not ref_dir.is_dir():
                break
            src_item: ExplorationItem | None = None
            with suppress(OSError, ValueError, FileNotFoundError):
                src_item = ExplorationPool(ref_dir, read_only=True).get(ref_id.strip())
            if src_item is None:
                break
            if src_item.explorer_model:
                result = clean_model_label(src_item.explorer_model)
                break
            if src_item.reused_from:
                current_ref = src_item.reused_from
                continue
            if src_item.explorer_name:
                result = read_saved_agent_model(
                    ref_dir, src_item.workgroup_name, src_item.explorer_name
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
            if isinstance(entry, dict) and entry.get("agent") == agent_name and (
                not workgroup_name or entry.get("workgroup") == workgroup_name
            ):
                by_model = entry.get("by_model")
                if isinstance(by_model, dict) and by_model:
                    best = max(
                        by_model.items(),
                        key=lambda kv: int(kv[1].get("total_tokens", 0))
                        if isinstance(kv[1], dict)
                        else 0,
                    )[0]
                    if best:
                        return clean_model_label(str(best))
                models = entry.get("models")
                if isinstance(models, list) and models and models[0]:
                    return clean_model_label(str(models[0]))
    return ""


@dataclass(frozen=True, slots=True)
class NodeInnerSession:
    """Subordinate task session associated with an RSI workflow node."""

    name: str
    live: bool = False


def resolve_node_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
) -> dict[str, tuple[NodeInnerSession, ...]]:
    """Map workflow node `#ID`s to their subordinate task sessions (`live=True` first).

    Returns `{}` immediately for ordinary Layer-1 task sessions where nodes do not own
    workflow directories or inner-session bindings.
    """
    if not items:
        return {}
    session_root = session_directory.resolve()
    workspaces_root = (session_root / "workspaces").resolve()
    node_ids: set[str] = set()
    ws_path_to_id: dict[Path, str] = {}
    baseline_item: ExplorationItem | None = None
    for item in items:
        if not item.exploration_id:
            continue
        node_ids.add(item.exploration_id)
        if item.exploration_id == BASELINE_ID:
            baseline_item = item
        if item.code_workspace_path:
            with suppress(OSError):
                ws_path_to_id[Path(item.code_workspace_path).resolve()] = item.exploration_id

    has_rsi_ckpt = isinstance(raw_checkpoint, Mapping) and any(
        key in raw_checkpoint
        for key in (
            "candidate_inner_sessions",
            "managed_inner_sessions",
            "active_inner_session",
            "observing_candidate_id",
        )
    )
    has_workflow_workspace = any((ws / "workflow.py").is_file() for ws in ws_path_to_id)
    if not has_rsi_ckpt and not has_workflow_workspace:
        return {}

    def match_node_id(raw_wf_path: str | None) -> str | None:
        if not raw_wf_path or not raw_wf_path.strip():
            return None
        candidate = Path(raw_wf_path.strip()).expanduser()
        if candidate.name == "workflow.py":
            candidate = candidate.parent
        with suppress(OSError):
            resolved = candidate.resolve()
            if (direct := ws_path_to_id.get(resolved)) is not None:
                return direct
            if resolved.parent == workspaces_root:
                prefix, sep, _ = resolved.name.partition("-")
                if sep and prefix in node_ids:
                    return prefix
        return None

    output_root = session_root.parent.resolve()
    candidate_dirs: dict[str, Path] = {}

    def register_session_ref(raw_ref: str | None) -> str | None:
        if not raw_ref or not raw_ref.strip():
            return None
        cleaned = raw_ref.strip()
        p = Path(cleaned).expanduser()
        target_dir = (
            p.resolve()
            if (p.is_absolute() or len(p.parts) > 1)
            else (output_root / cleaned).resolve()
        )
        if target_dir == session_root or not target_dir.name:
            return None
        candidate_dirs.setdefault(target_dir.name, target_dir)
        return target_dir.name

    # Stage 1: Collect explicit per-node bindings from `checkpoint.json`.
    explicit_by_node: dict[str, list[str]] = {}
    reference_by_node: dict[str, list[str]] = {}
    if isinstance(raw_checkpoint, Mapping):
        raw_map = raw_checkpoint.get("candidate_inner_sessions")
        if isinstance(raw_map, Mapping):
            for raw_cid, raw_list in raw_map.items():
                cid = str(raw_cid).strip()
                if cid in node_ids and isinstance(raw_list, list):
                    for entry in raw_list:
                        if isinstance(entry, str) and (sname := register_session_ref(entry)):
                            explicit_by_node.setdefault(cid, []).append(sname)
        active_ref = raw_checkpoint.get("active_inner_session")
        active_name = register_session_ref(active_ref) if isinstance(active_ref, str) else None
        managed_list = raw_checkpoint.get("managed_inner_sessions")
        if isinstance(managed_list, list):
            for entry in managed_list:
                if isinstance(entry, str):
                    register_session_ref(entry)
        obs_cid = str(raw_checkpoint.get("observing_candidate_id") or "").strip()
        if obs_cid in node_ids and active_name:
            explicit_by_node.setdefault(obs_cid, []).append(active_name)

    # Stage 2: Scan sibling sessions in `output_root` for `workflow_spec` / `active_workflow.json` links.
    with suppress(OSError):
        for sib in sorted(output_root.iterdir()):
            if sib != session_root and (sib / "runtime" / "workflow.json").is_file():
                candidate_dirs.setdefault(sib.name, sib.resolve())

    def read_raw_workflow_record(target_dir: Path) -> dict[str, Any] | None:
        wf_path = target_dir / "runtime" / "workflow.json"
        if not wf_path.is_file():
            return None
        with suppress(OSError, ValueError):
            parsed = json.loads(wf_path.read_text("utf-8"))
            if isinstance(parsed, dict):
                return parsed
        return None

    # Stage 3: Check `--reference` sessions on `#0` when `#0` snapshots a matching workflow.
    outer_raw_wf = read_raw_workflow_record(session_root)
    if baseline_item is not None and isinstance(outer_raw_wf, Mapping):
        raw_refs = outer_raw_wf.get("references")
        base_source = (baseline_item.workflow_source or "").strip()
        if isinstance(raw_refs, list):
            for entry in raw_refs:
                if not isinstance(entry, Mapping):
                    continue
                ref_name = str(entry.get("name") or "").strip()
                ref_dir_raw = str(entry.get("directory") or "").strip()
                if not ref_name:
                    continue
                ref_dir = (
                    Path(ref_dir_raw).resolve()
                    if ref_dir_raw
                    else (output_root / ref_name).resolve()
                )
                if ref_dir == session_root:
                    continue
                ref_raw_wf = read_raw_workflow_record(ref_dir) if ref_dir.is_dir() else None
                if ref_raw_wf is not None:
                    ref_wf_name = str(ref_raw_wf.get("workflow_name") or "").strip()
                    ref_wf_spec = str(ref_raw_wf.get("workflow_spec") or "").strip()
                    if base_source and base_source not in (ref_wf_name, ref_wf_spec):
                        continue
                reference_by_node.setdefault(BASELINE_ID, []).append(ref_name)

    # Stage 4: Determine live vs historical node ownership across candidate inner session directories.
    live_by_node: dict[str, list[str]] = {}
    historical_by_node: dict[str, list[str]] = {}
    for sname, sdir in candidate_dirs.items():
        if not sdir.is_dir():
            continue
        wf_info: dict[str, Any] | None = None
        with suppress(OSError, ValueError, KeyError, TypeError):
            wf_info = WorkflowRunner.read_workflow_session(sdir)
        raw_inner_wf = read_raw_workflow_record(sdir)
        is_running = bool(wf_info and str(wf_info.get("state") or "") == "running")
        spec_cid = (
            match_node_id(str(raw_inner_wf.get("workflow_spec") or ""))
            if isinstance(raw_inner_wf, Mapping)
            else None
        )
        active_cid: str | None = None
        active_wf_file = sdir / "runtime" / "active_workflow.json"
        if active_wf_file.is_file():
            with suppress(OSError, ValueError):
                parsed_aw = json.loads(active_wf_file.read_text("utf-8"))
                if isinstance(parsed_aw, Mapping) and parsed_aw.get("status") == "active":
                    active_cid = match_node_id(str(parsed_aw.get("workflow_dir") or ""))

        current_cid = active_cid or spec_cid
        if current_cid is not None:
            target_bucket = live_by_node if is_running else historical_by_node
            target_bucket.setdefault(current_cid, []).append(sname)
            if spec_cid is not None and spec_cid != current_cid:
                historical_by_node.setdefault(spec_cid, []).append(sname)

        history_file = sdir / "runtime" / "workflow_archive" / "history.jsonl"
        if history_file.is_file():
            with suppress(OSError, ValueError):
                for line in history_file.read_text("utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if isinstance(row, Mapping):
                        for key in (
                            "previous_workflow_spec",
                            "previous_workflow_dir",
                            "next_workflow_dir",
                        ):
                            arch_cid = match_node_id(str(row.get(key) or ""))
                            if arch_cid is not None and arch_cid != current_cid:
                                historical_by_node.setdefault(arch_cid, []).append(sname)

    resolved_map: dict[str, tuple[NodeInnerSession, ...]] = {}
    for cid in node_ids:
        seen: set[str] = set()
        ordered: list[NodeInnerSession] = []
        for sname in live_by_node.get(cid, ()):
            if sname not in seen:
                seen.add(sname)
                ordered.append(NodeInnerSession(name=sname, live=True))
        for bucket in (
            historical_by_node.get(cid, ()),
            explicit_by_node.get(cid, ()),
            reference_by_node.get(cid, ()),
        ):
            for sname in bucket:
                if sname not in seen:
                    seen.add(sname)
                    ordered.append(NodeInnerSession(name=sname, live=False))
        if ordered:
            resolved_map[cid] = tuple(ordered)
    return resolved_map


ZH_TRANSLATIONS: dict[str, str] = {
    "No explorations to display": "暂无可显示的探索节点",
    "No team members to display": "暂无可显示的团队成员",
    "Zoom out (-)": "缩小进展图 (-)",
    "Reset zoom (0)": "重置进展图缩放 (0)",
    "Zoom in (+)": "放大进展图 (+)",
    "All explorations are hidden by the active status filter (click the filter dot above to show)": (
        "所有节点已被顶栏状态过滤隐藏（点击上方状态圆点可恢复显示）"
    ),
    "Waiting for task submission…": "等待提交任务…",
    "New explorations are paused.": "新探索已暂停。",
    "Exploration is paused.": "探索已暂停。",
    "Waiting for baseline #0 to be registered…": "等待登记基线 #0…",
    "Overview": "概览",
    "Goal": "优化目标",
    "Show full goal": "展开全文",
    "Collapse goal": "收起",
    "Explorations": "探索进展",
    "Benchmark comparison": "实测对比",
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
    "No messages in message space yet": "消息空间暂无内容",
    "Task knowledge": "任务知识库",
    "Domain knowledge ({count})": "知识（{count} 篇）",
    "Meta-knowledge ({count})": "元知识（{count} 篇）",
    "+{count} files": "+{count} 个文件",
    "Companion files ({count})": "配套文件（{count}）",
    "No knowledge entries yet": "暂无知识沉淀",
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
    "By role": "按角色拆分",
    "By model": "按模型拆分",
    "By node": "按节点拆分",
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
    "Members": "成员明细",
    "Member": "成员",
    "Harness": "后端",
    "{tokens} tok": "{tokens} Token",
    "Click for cost & usage details": "点击查看成本与用量明细",
    "Proposal": "节点方案",
    "Experiments": "实验数据",
    "Watchdog report": "巡查报告",
    "Watchdog #{number}": "巡查报告 #{number}",
    "Review #{number}": "第 {number} 次巡查",
    "Cannot read file": "无法读取文件",
    "Loading report…": "正在读取报告…",
    "Parents": "父节点",
    "Task sessions": "任务会话",
    "running": "运行中",
    "Outcome": "实验结论",
    "Experiment details": "实验记录",
    "Experiment running…": "评测运行中…",
    "Duration": "耗时",
    "estimated {duration}": "预计 {duration}",
    "actual {duration}": "实测 {duration}",
    "prior stages: {stages}": "前序阶段：{stages}",
    "prior stages: {count}": "已完成 {count} 个前序阶段",
    "Adopted conditions": "采纳工况",
    "Exploration graph": "探索图",
    "Agent team": "Agent 团队",
    "Control": "全局统筹",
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
    "Supervising {item}…": "实时监督与审校 {item}…",
    "Supervising inner run…": "实时监督内层运行…",
    "Running…": "运行中…",
    "sub {active}/{limit}": "子代理 {active}/{limit}",
    "sub {active}": "子代理 {active}",
    "Queued {item} for experiment": "{item} 排队待测",
    "Waiting on {item} experiment": "等待 {item} 实验结果",
    "Monitoring {item}": "监控 {item} 实验",
    "Ready": "就绪",
    "Queued": "排队中",
    "Idle": "休眠",
    "Finished": "已结束",
    "{count} reviews": "已发 {count} 份报告",
    "Team": "负责组",
    "Explorer": "探索",
    "Supervisor": "监督",
    "Checker": "审查",
    "Experimenter": "实验",
    "Design & iteration log": "方案与推进记录",
    "Conclusion": "方案结论",
    "Experiment request": "实验需求",
    "Commands": "执行命令",
    "Parent controls": "父节点实测对照",
    "Measurements": "测量指标",
    "Default config OOM (see child control)": "默认参数显存不足（由子分支补测基线）",
    "Baseline failed ({count})": "默认配置评测失败（{count}项）",
    "Evaluation failed ({count})": "评测失败（{count}项）",
    "Revising for retry": "修复重试实现中",
    "Screen": "快筛",
    "Running · est. {duration}": "评测中 · 预计 {duration}",
    "Stage {stage} · implementing": "第 {stage} 阶段 · 实现中",
    "Awaiting direction review": "等待方向审核",
    "Implementing & exploring": "方案探索与实现中",
    "Waiting in experiment queue": "排队等待评测资源",
    "Running evaluation…": "评测运行中…",
    "Verified & adopted": "已验证定稿",
    "Unadopted branch": "未采纳",
    "Published": "已发布",
    "Metric": "指标",
    "Measured value": "实测值",
    "Baseline": "基线",
    "vs #{id}": "较 #{id}",
    "Control baseline": "对照基线",
    "Failed": "失败",
    "Screening / partial": "快筛/局部",
    "Branch stop reason": "分支停止原因",
    "{count} consecutive rounds without progress": "连续 {count} 轮无实质进展",
    "Paused": "已暂停",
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
}
