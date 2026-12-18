<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Workflows and Custom Extensions

English | [简体中文](workflows_zh.md)

ForeRSI separates team orchestration from native agent CLIs and session storage. All workflows run on the same scheduling, exploration-graph, and knowledge-base engine, and partition cleanly into four orthogonal categories under `src/forersi/workflows/`, each self-declaring its `workflow_name`:

For task writing and day-to-day session operation, see the [User Guide](guide.md). For command-line flags and session management commands, see the [CLI Reference](cli.md).

## Four Workflow Categories: Task, RSI, Repository Maintenance, and Companion Sidecars

| Category | Optimization or audit target | Built-in & custom targets | Role team | Deliverable |
| --- | --- | --- | --- | --- |
| Task workflows (`workflows/task/`) | Concrete codebase, algorithm, or research objective | `--workflow task-default`, `--workflow task-inference`, `--workflow <dir>` | `Coordinator`, `Explorer`, `Experimenter` (with companion `Checker` and `Watchdog` sidecars) | Verified code solution, `report.md`, and domain `knowledge_base/` |
| RSI workflows (`workflows/rsi/`) | A task workflow itself (`workflow.py`, role prompts, validation hooks, and knowledge base) | `--workflow rsi-default` (and domain subclasses `rsi-<domain>`) | `Coordinator`, `Supervisor`, `Checker` | Verified reusable workflow directory loadable via `--workflow <dir>` or live hot-switch |
| Repository maintenance workflows (`workflows/maintain/`) | ForeRSI repository code consolidation, blank-slate refactoring, and blind PR review | `--workflow forersi-maintain` (paired with standalone `.agents/skills/forersi-maintain/SKILL.md` and `scripts/verify_local.py`) | `Coordinator`, `Maintainer`, `Checker` | Isolated Git worktree commits passing `scripts/verify_local.py`, blind review report, and optional user-authorized PR |
| Companion sidecar workflows (`workflows/sidecar/`) | Independent verification, trajectory supervision, or knowledge curation for a session | `--workflow sidecar-checker`, `--workflow sidecar-watchdog`, `--workflow sidecar-knowledge` | `Coordinator` + `Checker` (`sidecar-checker`), or `Coordinator` + lead (`Auditor` / `Curator`) + blind `Checker` | Verified node verdicts, Watchdog reviews/interventions, or validated `knowledge_base/` trees |

The four categories compose cleanly: task workflows execute concrete engineering work while delegating verification and oversight to single-owner companion sidecars (`<session>/subworkflows/sidecar-checker/` and `<session>/subworkflows/sidecar-watchdog/`, which can also run standalone via `--workflow sidecar-* --reference <session>`); when recurring workflow bottlenecks appear across runs, an RSI workflow takes that task workflow as baseline `#0` and produces a faster reusable workflow directory (coexisting with Layer-1 Watchdog as defense in depth, with Layer 2 exclusively owning `.workflow-switch`); and once discoveries are ready for upstream consolidation or pull-request review, `forersi-maintain` lands blank-slate repository changes inside isolated Git worktrees using `scripts/verify_local.py` and zero-poisoning blind verification.

## Runtime Architecture Overview

Every ForeRSI session coordinates three decoupled layers so workflow authors focus on Python orchestration logic:

| Layer | Core types and modules | Responsibility |
| --- | --- | --- |
| Workflow orchestration | `BaseWorkflow`, `TaskPoolWorkflow`, `BaseCoordinatorAgent`, `SharedCache`, `WorkflowRunner`, `Workgroups`, `AgentScheduler`, `BaseAgent` | Manages role registration, per-allocation backend/model quotas, workgroup lifecycles, standby/resume control, scoped team messaging, step-scoped MCP validation, and shared caches. |
| Native agent runtimes | `AgentRuntime` adapters (`pi`, `codex`, `claude`, `agy`), `ToolMcpHost`, `collect_session_usage` | Verifies CLI credentials, opens foreground entry panes and headless background turns in `forersi-terminal` with isolated loopback MCP endpoints, preserves continuous auto-compacted sessions, and tracks deduplicated token usage and cost. |
| Session storage and views | `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`, `Work progress` TUI | Persists the exploration graph, per-node records, scoped `shared/` docs and message channels (`global`, `workgroup`, and `member`), `knowledge_base/` entries, progress charts, and live `report.md` under `<output-dir>/<session>/`. |

### Lifecycle Ownership

`WorkflowRunner` owns the outer session lifecycle around a `BaseWorkflow` instance:

1. Validates the session output directory (`<output-dir>/<session>/`), binds the shared cache (`--cache-dir`), and writes `runtime/workflow.json` with `WorkflowState.RUNNING` and the host process identity.
2. Starts `workflow.tool_mcp_host.serve()`, opening an ephemeral loopback HTTP router on `127.0.0.1` that mounts a unique MCP endpoint per active agent.
3. Calls `await workflow.run(workspace_id)`, which runs `run_workflow(workspace_id)` inside `self.subflow_tasks`, invokes `close_workflow()`, and closes all workgroups on exit.
4. Persists the terminal `WorkflowState` (`completed`, `stopped`, or `failed`) in `runtime/workflow.json`.

Within a workflow, `AgentScheduler` tracks role quotas (`AgentAllocation`, including per-role `max_subagents` concurrency caps defaulting to `5`), balances active dispatch proportionally across multi-model allocations, assigns sequential member names (`explorer-1`, `checker-1`), and automatically fails over exhausted `(harness, model)` allocations onto remaining healthy active or `quota: 0` fallback models configured on the same role so team concurrency stays steady. Each `BaseAgent` binds its role-specific MCP tools alongside shared `list_team_members`, `send_team_message` (`scope="global" | "workgroup" | "member"`), and `delegate_subagent` tools and drives turns natively through its CLI adapter (`AgentRuntime`, executing unviewed background turns headlessly across `pi`, `codex`, `claude`, and `agy`), while `collect_session_usage` attributes parent turns, native subagents, and headless `delegate_subagent` runs (`agy`, `codex`, `claude`, `pi`) to the owning member, role, and exploration node.

## Task Workflows: Built-in `task-default` and `task-inference`

### General Task Workflow (`task-default`)

`TaskDefaultWorkflow` (`--workflow task-default`, located under `forersi/workflows/task/default/`) coordinates `Coordinator`, `Explorer`, and `Experimenter` directly while mounting `sidecar-checker` and `sidecar-watchdog` as single-owner companion subworkflows.

#### Roles and Pool Layout

| Role | Placement | Responsibilities | Role MCP tools |
| --- | --- | --- | --- |
| `Coordinator` | `global` entry workgroup | Converts `--task` or live user instructions into typed `TaskRevision` updates, manages quotas and budgets, and controls pause, stop, or resume. | `submit_task`, `resume_workflow`, `stop_workflow`, `request_exploration_direction`, `relay_experiment_result`, `confirm_experiment_cleanup` |
| `Explorer` | `explorers` pool | Establishes baseline `#0` (or imports compatible `--reference` frontier nodes), maintains one continuous auto-compacted conversation across nodes, implements one cohesive hypothesis per isolated worktree, analyzes async results in warm context, and submits metric or foundation milestones for `mature` review. | `announce_exploration_focus`, `submit_exploration_item`, `submit_reference_adoption`, `report_no_viable_direction`, `switch_primary_parent`, `submit_exploration_update`, `submit_next_action` |
| `Experimenter` | `experimenters` pool | Live-verifies shared locks, warm environments, progressive fast-screening, and `experiment_runbook.md` upfront and continuously evolves `shared/` fast screens, micro-probes, and evaluation harnesses across later waves as deeper bottlenecks emerge; independently assesses pre-run expected frontier gains and prunes low-ceiling/duplicate queue entries (including while execution resources are busy), claims top-ranked runs in a continuous conversation, fast-bounces pre-measurement startup faults, aborts clear early regressions, verifies cleanup, and submits structured metrics. | `assess_queued_experiment`, `claim_experiment`, `return_queued_experiment`, `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`, `list_experiments`, `confirm_experiment_cleanup`, `submit_experiment_report` |
| `Checker` (`sidecar-checker`) | `<session>/subworkflows/sidecar-checker/` | Runs 1-step fresh-context cross-family blind `Checker` audits for `--reference` imports, `#0` baseline, pre-edit Socratic challenges, and candidate `#1+` promotions (`publish=True` or `finish` run independently with an isolated CoW verification workspace provisioned directly for adversarial, holdout, and parity probes). | `submit_publication_check`, `submit_reference_check`, `submit_socratic_challenge` |
| `Watchdog` (`sidecar-watchdog`) | `<session>/subworkflows/sidecar-watchdog/` | Wakes reactively on progress deltas or anomalies in a continuous `Auditor` conversation, running a 2–3 step oversight state machine (`WatchdogInspectionAudit` -> conditional `WatchdogDeepIssueExcavation` when issues arise outside urgent incidents -> `WatchdogAuditDecision`); checks `task_file`, `operator_intent.md`, workload parity, all-role health, and on-demand external SOTA/ceilings (Wave 1 or plateaus); publishes `observe` reviews, peer nudges, and `requested_directions` directly; and stages `shared/` and single-writer `<session>/knowledge_base/` edits in an isolated staging copy (`staging/review-<N>/`) alongside pool mutations (`invalidate_measurements`, `demote_mature_nodes`, queue cancellations, quota rebalancing) for blind `Checker` verification before conflict-safe atomic commit. Never writes `.workflow-switch` (owned by Layer-2 `rsi-default`) or mutates candidate `workspaces/`. | `submit_watchdog_inspection`, `submit_watchdog_deep_issue_excavation`, `submit_watchdog_audit`, `submit_intervention_check` |

#### Execution Flow

```mermaid
flowchart TD
    Start["Coordinator publishes TaskRevision (submit_task)"] --> Seed["Lead Explorer adopts --reference frontier or distills target_profile.md and registers #0"]
    Seed -->|"Unmeasured #0"| BasePub{"Checker audits #0 publication"}
    Seed -->|"Experiment requested"| BaseExp["Head-queue #0 on experimenters pool"]
    BaseExp --> BaseConclude["Explorer analyzes #0 measurement"]
    BaseConclude -->|"In-node fix (retry / advance)"| Seed
    BaseConclude --> BasePub
    BasePub -->|"Rework"| Seed
    BasePub -->|"Approved"| OpenPool["Open explorers pool (explorer-1..K) in parallel"]
    OpenPool --> NextTask{"Ready conclusion in queue?"}
    NextTask -->|"Yes (FIFO after #0)"| Conclude["Author Explorer concludes results in its continuous warm session"]
    NextTask -->|"No"| Propose["Explorer selects, registers (#ID), implements, and submits in one turn"]
    Propose -->|"Queue async experiment"| ExpQueue["Experimenter leases units and runs (Explorer waits unless --elastic-slots)"]
    Propose -->|"Unmeasured foundation"| Conclude
    Propose -.->|"Fallback / rework"| Implement["Isolated checkout: edit, verify locally, and submit update"]
    Implement -->|"Queue async experiment"| ExpQueue
    ExpQueue -->|"Pre-measurement fault (retire=false)"| Implement
    ExpQueue --> ExpReport["Experimenter writes experiment_report.md + .json and releases units"]
    ExpReport --> ReadyQueue["Push #ID onto ready_to_conclude and refresh report.md + frontier_brief.md"]
    ReadyQueue --> NextTask
    Implement -->|"Unmeasured foundation"| Conclude
    Conclude -->|"In-node loop (retry / advance_experiment)"| Implement
    Conclude -->|"Self-checked retirement (publish=false)"| NextTask
    Conclude -->|"publish=true or finish"| PubCheck{"Concurrent Checker pool audits publication / finish"}
    PubCheck -->|"Rework"| Conclude
    PubCheck -->|"Approved"| Publish["Promote mature checkout or reclaim retired workspace"]
    Publish --> NextTask
    Start --> Watchdog["sidecar-watchdog audits deltas, requests syntheses, and compacts knowledge_base/"]
```

The default task workflow executes in four coordinated stages:

1. Task publication and live revisions: `Coordinator` publishes the initial `TaskRevision` and launches exploration, experiment, Watchdog, and reporting subflows concurrently. Requirement changes steer active turns immediately, while quota or budget updates queue cleanly without interrupting running benchmarks.
2. Baseline setup, continuous sessions, and asynchronous exploration: The lead `Explorer` adopts verified `--reference` nodes or registers `#0` and writes `shared/target_profile.md` while opening `explorers` concurrency. Each `Explorer` keeps one continuous auto-compacted conversation across nodes, implements one cohesive hypothesis per isolated worktree, and prioritizes concluding its own completed experiments in warm context before `Checker` audits `mature` promotions. By default (`--elastic-slots=False`), an `Explorer` waits on its queued experiment so unrequested extra LLM rounds are not spent; passing `--elastic-slots` frees the `Explorer` immediately to start another hypothesis while earlier runs execute asynchronously.
3. Live harness evolution, menu-based selection, and early abort: The lead `Experimenter` live-verifies atomic locks, warm reuse, and progressive fast-screening before Wave 1, continuously refines `shared/` fast screens, probes, and harnesses across later waves whenever new bottlenecks or rising evaluation latency emerge, and claims high-value runs from the pending menu in a continuous conversation. Duplicate ideas retire immediately, pre-measurement startup errors bounce back to the author `Explorer`, and clear early regressions abort early to free execution resources.
   A rejected return preserves the assignment for retry. The pool restores missing completion watchers and recovers validated reports for interrupted runs. Overdue checks never interrupt an active turn. After two consecutive stalls, an idle peer can take over the run and its exclusive leases between turns. Unverified resources stay reserved until an `Experimenter` confirms release. After ten minutes, the pool requests a `Watchdog` review without interrupting cleanup.
4. Live reporting and anomaly-driven oversight: Store updates refresh `report.md`, `frontier_brief.md`, and progress charts automatically. `Watchdog` wakes on milestones and anomalies, inspecting raw transcripts, `operator_intent.md`, `lineage.sqlite3`, and artifacts, sending targeted peer nudges and `requested_directions`, staging fixes to `shared/` scripts and single-writer `<session>/knowledge_base/` articles in an isolated staging copy, invalidating truncated measurements (`invalidate_measurements`), demoting tainted `mature` nodes (`demote_mature_nodes`), and rebalancing quotas after blind `Checker` review.

### Inference Optimization Task Workflow (`task-inference`)

`TaskInferenceWorkflow` (`--workflow task-inference`, located under `forersi/workflows/task/inference/`) subclasses `TaskDefaultWorkflow` to customize inference engines for a specific model, accelerator topology, and concurrency workload:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

It extends `TaskDefaultWorkflow` with three domain capabilities:

- Model, silicon, and workload profiling: Distills layer shapes, memory budgets, and roofline bounds into `shared/target_profile.md`, and live-verifies GPU topology, NUMA affinity, locks, and warm weight/server startup timings in `shared/experiment_runbook.md`.
- 18-category inference knowledge base: Ships structured guidance covering attention, MoE, speculative decoding, quantization, kernel fusion, CUDA Graphs, collectives, disaggregated serving, and KV scheduling under `forersi/workflows/task/inference/knowledge_base/`.
- Tiered warm screening and parity checks: Persists compiler and weight caches across runs, explores better quantized weights/mixed-precision recipes and speculative drafters alongside kernel/graph architectures within the task's quality floor, screens local edits in seconds (`status: "reference"`), verifies completed request/token workload parity against `#0` (`status: "valid"`), and merges orthogonal wins into one clean trunk.

## Companion Sidecar Workflows (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`)

Sidecar workflows under `forersi/workflows/sidecar/` encapsulate verification, oversight, and knowledge curation as modular subworkflows:

- `SidecarCheckerWorkflow` (`--workflow sidecar-checker` in `forersi/workflows/sidecar/checker/`): Lazily attached by `TaskDefaultWorkflow` under `<session>/subworkflows/sidecar-checker/`, or runnable standalone against saved `--reference` sessions to run 1-step isolated blind `Checker` audits without mutating target checkouts.
- `SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog` in `forersi/workflows/sidecar/watchdog/`): Lazily attached under `<session>/subworkflows/sidecar-watchdog/` (or standalone via `--reference`), running a 2–3 step `Auditor` oversight pipeline with isolated staging for `shared/` and single-writer `<session>/knowledge_base/` edits, combining direct `observe` nudges and directions with blind-`Checker`-verified conflict-safe `intervene` commits (leaving `.workflow-switch` strictly to Layer-2 `rsi-default`).
- `SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge` in `forersi/workflows/sidecar/knowledge/`): Coordinates `Coordinator`, `Curator`, and `Checker` on `LeadCheckerPoolWorkflow` to curate offline community research and consolidate empirical findings from prior sessions or evolved workflows into formal `knowledge_base/` trees:

```bash
forersi --session inference-kb \
  --workflow sidecar-knowledge \
  --reference sglang-round1
```

  - Baseline inventory and isolated batch workspaces: `#0` snapshots an existing formal workflow `knowledge_base/` (such as `task-inference` or `task-default`) or initializes clean empty indices under `workspaces/0-<slug>/knowledge_base/`, while derived nodes `#1..#K` curate cohesive thematic batches (`add`, `upgrade & merge`, and `prune`).
  - Primary-source horizon and blind verification: `Curator` verifies upstream source code, papers, and `--reference` trajectories while framing community baselines alongside their underlying assumptions and physical-limit gaps; `Checker` audits every entry diff across single- or multi-parent baselines in a fresh conversation before mirroring approved trees to `<session>/knowledge_base/` (and any authorized `sync_target_dir`).

## RSI Workflows: Built-in `rsi-default` and Directory Evolution

`RsiDefaultWorkflow` (`--workflow rsi-default`, located under `forersi/workflows/rsi/default/`) treats a task workflow directory as its `#0` codebase and coordinates three roles (`Coordinator`, `Supervisor`, `Checker`) to diagnose, author, and validate upgraded workflows:

```bash
# Diagnose prior task trajectories and evolve the task-inference workflow
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference.md

# Load any resulting mature workflow directory directly on new tasks
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

- Zero-idle-token monitoring and direct primary-source inspection: On turn 1, `Supervisor` snapshots an existing workflow (or creates a new `workspaces/0-<slug>/` directory from scratch) as `#0`. Between turns, `SessionMonitor` watches explicitly tracked inner sessions locally at zero token cost and wakes `Supervisor` on milestones, verified Watchdog interventions (`interventions.json`, ignoring routine `observe` pulses), or faults, providing direct paths to raw main and companion-subworkflow transcripts, SQLite lineage records, raw `artifacts/`, `shared/` evaluation scripts, candidate checkouts, and workflow source files.
- Streamlined workflow evolution, canary excavation, and 2-pass blind `Checker`: `Supervisor` runs a focused 2-to-5 step state machine (`EvidenceAndDynamicsReview` -> conditional `DeepIssueExcavation` across untouched collaborating roles and earlier inner records, which can confirm or retract the need to edit -> when editing, `WorkflowDesignPlan` with pre-edit Socratic `Checker` review on structural changes -> `WorkflowChangeExecution` verified via workflow-neutral `forersi.workflow_runtimes.hygiene.check_workflow_hygiene` -> `SupervisionTurnDecision` with post-edit full-module subtraction and optional `finalize_session=True` on `promote_candidate`). `Checker` wakes in a fresh blind conversation and executes two passes (`WorkflowCodeAndCraftAudit` -> `WorkflowCheckDecision` covering raw inner transcripts, workload parity, research velocity, and final verdict) before `mature` promotion or `finish`.
- Exclusive `.workflow-switch` ownership and standalone reuse: Layer-2 `Supervisor` exclusively owns `<inner>/runtime/.workflow-switch` (with automatic backup under `runtime/workflow_archive/` and instant fault rollback), coexisting cleanly alongside Layer-1 Watchdog without ownership locks, and publishes `<session>/shared/upstream_graduation.md` for Layer-3 consolidation. Every `mature` workflow directory runs identically via `forersi --workflow <dir>`.

## Repository Maintenance Workflows: Built-in `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`, located under `forersi/workflows/maintain/default/` and paired with `.agents/skills/forersi-maintain/SKILL.md` and `scripts/verify_local.py`) coordinates `Coordinator`, `Maintainer`, and `Checker` across four everyday Layer-3 missions: proactively discovering deep issues in `outputs/<session>` runs and the codebase (`audit` and `evolve`), polishing built-in workflows and prompt architecture, consolidating reusable `knowledge_base/` articles and diagnostic tools, refining ForeRSI full-stack runtime/TUI/terminal/docs code, and executing blind PR reviews (`review_pr`):

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

- Adaptive 3-stage worktree maintenance with git-history traceability: `Maintainer` runs three focused stages (`ScopeAndDesignPlan` verifying `git log -S/-L`, `docs/architecture-decisions.md`, 3-route comparison, and protected invariants -> brief cross-family pre-edit Socratic check on structural edits -> `WorktreeExecutionAndAudit` implementing inside isolated `workspaces/<id>-<slug>/`, cleaning dead code across full modules, and running `scripts/verify_local.py` -> `MaintenanceTurnDecision` promoting or retiring candidates and appending `shared/decision_ledger.md`).
- Zero-poisoning two-pass blind `Checker` and explicit PR authorization: `Checker` wakes in a fresh conversation with zero author persuasion narrative in `evolve` mode and executes two passes over primary worktree files, `git diff`/`git log`, decision ledgers, and raw artifacts (`BlindTechnicalReview` reconstructing changed behavior blindly and running an adversarial check -> `MaintenanceCheckDecision` verifying hygiene, clean worktree, real local verification commands, and zero blocking defects). Remote `git push` and `gh pr` commands remain blocked by default (`allow_remote_pr_actions=false`) unless explicitly authorized by the user.
- Same maintenance flow without launching `forersi`: Any coding agent working directly inside the `fore-rsi` repository in Antigravity, Codex, Claude Code, or Pi loads `.agents/skills/forersi-maintain/SKILL.md` on Turn 1 and follows the exact same 4-step workflow and `scripts/verify_local.py` checks as `--workflow forersi-maintain`.

## Build a Custom Workflow

Custom workflows use the same scheduling, terminal pane management, and MCP tool infrastructure as `TaskDefaultWorkflow`. Import the public SDK symbols directly from `forersi`.

### Complete Example: Iterative Code-Review Workflow

Save the following module as `review_workflow.py` in your project directory. It pairs an interactive `Author` entry agent with a `Reviewer` workgroup that checks workspace changes and requests revisions until approved or `--max-attempts` is exhausted.

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
    AgentConfig,
    BaseAgent,
    BaseWorkflow,
    ExpectedToolCalls,
    Workgroup,
    WorkflowConfig,
    WorkflowState,
    register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(
    approved: bool, summary: str, *, reviewer: "ReviewerAgent"
) -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(submit_draft, author=self)],
        )
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(
            prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"}))
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(submit_verdict, reviewer=self)],
        )
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(
            prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"}))
        )
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(
                f"Implement the task in {self.config.task} and call submit_draft."
            ):
                return WorkflowState.STOPPED
        else:
            await author.draft_ready.wait()

        for _ in range(self.config.max_attempts):
            verdict = await reviewer.review(author.latest_summary)
            if verdict is None:
                return WorkflowState.STOPPED
            approved, summary = verdict
            self.review_log.write_text(summary + "\n", encoding="utf-8")
            if approved:
                return None
            if not await author.revise(
                f"Address this review feedback and call submit_draft:\n\n{summary}"
            ):
                return WorkflowState.STOPPED
        return WorkflowState.STOPPED
```

### Step-by-Step Breakdown

#### 1. Define Async MCP Role Tools

Role tools are `async def` callables returning `dict[str, object]`. MCP derives the tool's JSON input schema from the function signature and docstring:

- Register MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, and shared session store writes; let agents use their native Bash, Python, and file tools directly for CLI execution, directory copies, file inspection, and local verification scripts.
- Accept model-supplied arguments as typed parameters (`approved: bool`, `summary: str`) and accept private runtime state as keyword-only parameters (`*, reviewer: "ReviewerAgent"`).
- Bind private dependencies per agent instance with `register_agent_tool(submit_verdict, reviewer=self)`. `register_agent_tool` strips bound parameter names from the exposed signature so models only see the public inputs.
- Call `agent.require_tool_submission("submit_verdict")` inside workflow-driven step tools to reject calls outside the active step or duplicate submissions within the same turn. For domain validation errors that the agent should fix and retry, raise `ToolError` from `mcp.server.mcpserver.exceptions`.
- When an entry agent can also invoke a tool during an unprompted human turn (like `submit_draft` when `--task` is omitted), check `if author.active_step_calls is not None:` before calling `require_tool_submission`.

#### 2. Subclass `BaseAgent`

Each role subclasses `BaseAgent` and sets a unique class-level `role_name`:

- Match the scheduler constructor contract: `AgentScheduler.create_agent` instantiates roles via `agent_class(agent_name, workgroup, config, workflow=workflow)`. Always accept `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)` in `__init__` and pass bound `tools` to `super().__init__(...)` (`BaseAgent` also binds `list_team_members`, `send_team_message`, and `delegate_subagent` automatically so members can inspect active teammates, broadcast across `global` / `workgroup` / `member` scopes, and delegate bounded helper tasks across any CLI harness).
- Assign `self.system_prompt` in `__init__`. The scheduler launches the native pane immediately after constructing the `BaseAgent` instance and passes `self.system_prompt` to `agent_runtime.start(...)`.
- For single-submission typed steps, declare Pydantic `BaseModel` schemas (`tool_name: ClassVar[str] = "submit_verdict"`) in `step_models = (VerdictDecision,)` on the `BaseAgent` subclass and call `decision = await self.ask(prompt, VerdictDecision, validate=...)` in one line. For multi-call or streaming tools within a turn, use `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))` (setting `require_all=False` when any one of several tools satisfies the step, and passing `retry_prompt` when retries should avoid repeating side effects).

#### 3. Subclass `BaseWorkflow`

Each workflow subclasses `BaseWorkflow`:

- Set a non-empty `workflow_name` string and declare every role class in `agent_roles = {Role.role_name: Role, ...}`. `BaseWorkflow.__init__` registers `agent_roles` with `AgentScheduler`, giving each declared role an initial default quota of `1` slot. To change quotas dynamically at runtime, use `async with self.agent_scheduler.role_quota_update(allocations):`.
- Separate user deliverables, internal checkpoints, and cross-session caches via the paths exposed on `BaseWorkflow` (`__init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None)`): write user-facing reports and artifacts under `self.session_directory` (`<output-dir>/<session>/`), place workflow checkpoints and scratch drafts under `self.workflow_runtime_directory` (`<session>/runtime/workflow/`), and store reusable cross-session repositories, compiler caches, environments, or workflow-scoped caches under `self.shared_cache` (`repos_dir`, `build_dir`, `envs_dir`, and `workflow_dir(self.workflow_name)`). `forersi delete --session <name>` removes `self.session_directory` while preserving `self.shared_cache`.
- Query live token usage and USD cost at any point with `self.collect_usage()` or persist `<session>/runtime/usage.json` via `self.flush_usage()` (`WorkflowRunner` also flushes `runtime/usage.json` automatically on exit) so custom workflows can enforce token/cost budgets or compare workflow designs across effectiveness, efficiency, and cost.
- Launch the primary user-facing agent with `await self.start_entry_agent(AuthorAgent, workspace_id)`, which applies CLI `--model` and `--effort` overrides and focuses its terminal pane.
- Launch additional role instances or multi-role teams with `await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))`, persisting shared context in files under `self.session_directory` or `self.shared_cache` so heterogeneous backends and clean conversation rotations share state without dragging chat transcripts across workgroups.
- Return `None` from `run_workflow` when the workflow completes normally (`WorkflowState.COMPLETED`), or return `WorkflowState.STOPPED` when stopping early due to an explicit stop condition or exhausted step limit. `BaseWorkflow.run` automatically awaits tasks spawned on `self.subflow_tasks` and closes all workgroups during teardown.

## Run and Package a Custom Workflow

ForeRSI loads workflows either directly by Python module path during development or by registered entry-point name when packaged.

### Run Directly from a Local Module

From the directory containing `review_workflow.py` (or the repository root), pass `module:ClassName` or `<path/to/file.py>:ClassName` to `--workflow`:

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow
```

ForeRSI adds the current working directory and Git project root to `sys.path`, verifies that `ReviewWorkflow` is a concrete `BaseWorkflow` subclass with a non-empty `workflow_name`, checks credentials for the selected `--harness`, and opens the terminal workspace. Supply `--task task.md` to start `AuthorAgent` immediately from a Markdown specification instead of waiting for interactive input.

### Distribute as an Installed Plugin

To expose a workflow by short name across projects, register it under the `forersi.workflows` entry-point group in your package's `pyproject.toml`:

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

Install the package into the same environment as `forersi` (for example, `uv tool install --python 3.13 --with ./my-package forersi`, or `pip install -e ./my-package` inside a shared virtual environment), then start sessions using the entry-point name:

```bash
forersi --session review-1 --workflow code-review
```

## Reuse Session Stores and TaskDefaultWorkflow

Custom workflows can reuse ForeRSI's built-in persistence, reporting, and default role implementations:

- Extend `TaskDefaultWorkflow`: Import `TaskDefaultWorkflow` from `forersi` and subclass it when you want the task exploration loop (with attached `sidecar-checker` and `sidecar-watchdog`) plus custom `agent_roles`, `effective_team_roles`, `extra_role_tools`, `effective_watchdog_interval_seconds`, layered `prompts_dirs` (using `{% extends "task-default/<role>/<step>.j2" %}` to override only domain `{% block %}`s), `knowledge_base_dirs`, `extra_prompt_context()` overrides, deterministic submission policy hooks (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`), or additional lifecycle hooks in `run_workflow` and `close_workflow`.
- Invoke subordinate workflows via `BaseWorkflow.run_subworkflow`: Any workflow can call `await self.run_subworkflow(workflow, task=..., node_id=...)` (passing a built-in workflow name such as `"sidecar-knowledge"`, a workflow directory path, or a `BaseWorkflow` subclass) to run a headless child workflow under `<session>/subworkflows/<name>/`. Subworkflows share the parent session's loopback `ToolMcpHost` and `SharedCache`, fold token and USD spend into the parent session and owning `node_id`, and appear directly in the `Subworkflows` section of the owning node's `Proposal` page for 1-click drill-down.
- Populate `Work progress` and `report.md` from a custom `BaseWorkflow`: Import `ExplorationPool`, `ExplorationItem`, `Task`, `ExperimentReport`, `WatchdogReports`, and `KnowledgeBase` from `forersi.workflow_runtimes`, and `write_task_report` from `forersi.reporting.task_report`. Because the built-in `Work progress` TUI reads `explorations/lineage.sqlite3`, `runtime/agent_states.json`, `runtime/task/stop.json`, `watchdog/published.json`, and `knowledge_base/` directly from `self.session_directory` (and lays out `Agent team` columns dynamically from active workgroups plus optional `BaseWorkflow.team_graph_metadata()` keys `pool_queues`, `active_links`, and `control_pools`), any custom workflow or meta-workflow automatically gains interactive lineage and team topology graphs, measurement comparisons, report browsing, and inline knowledge inspection without UI changes.
