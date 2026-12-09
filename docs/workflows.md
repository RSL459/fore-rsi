# Workflows and Custom Extensions

English | [简体中文](workflows_zh.md)

ForeRSI separates team orchestration from native agent CLIs and session storage. A workflow defines which agent roles participate, how workgroups collaborate, which MCP tools advance each stage, and when a run finishes. You can run the built-in `default` or `inference` task workflows (`forersi/task_workflows/`), run the built-in `rsi-default` RSI workflow (`forersi/rsi_workflows/default/`) to supervise and refine task workflows, load any custom or refined workflow directory via `--workflow <dir>`, or implement new workflows in Python using the `forersi` public SDK.

For task writing and day-to-day session operation, see the [User Guide](guide.md). For command-line flags and session management commands, see the [CLI Reference](cli.md).

## Architecture Overview

Every ForeRSI session coordinates three independent layers so workflow authors write Python control flow rather than CLI-specific process or transcript adapters.

| Layer | Core types and modules | Responsibility |
| --- | --- | --- |
| Workflow orchestration | `BaseWorkflow`, `SharedCache`, `WorkflowRunner`, `Workgroups`, `Workgroup`, `AgentScheduler`, `BaseAgent`, `ExpectedToolCalls`, `register_agent_tool` | Owns team roles, per-allocation backend/model/effort quotas, workgroup lifecycles, inter-agent messaging, step-scoped MCP tool submissions, shared reusable caches, and run outcomes. |
| Native agent runtimes | `AgentRuntime` implementations (`pi`, `codex`, `claude`, `agy`), `ToolMcpHost`, `collect_session_usage`, `TokenUsage`, `ModelPricing` | Installs and authenticates the selected CLI, opens a dedicated pane in the built-in terminal (`forersi-terminal`), serves each agent's isolated loopback MCP endpoint, dispatches queued or steering prompts, detects turn settlement, rotates bloated conversations cleanly, and aggregates deduplicated token usage and USD cost estimates. |
| Session storage and views | `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`, `write_task_report`, `Work progress` TUI | Persists `runtime/workflow.json`, `runtime/usage.json`, task revisions, the SQLite exploration graph store, per-item Markdown records, cross-node shared architecture/profiling documents (`shared/`), structured session `knowledge_base/` entries (`knowledge/` and `meta-knowledge/`), live `report.md` summaries, progress charts, and interactive TUI views under `<output-dir>/<session>/`, while sharing reusable repositories, build caches, and environments under `<cache-dir>/`. |

### Lifecycle Ownership

`WorkflowRunner` owns the outer session lifecycle around a `BaseWorkflow` instance:

1. Validates the session output directory (`<output-dir>/<session>/`), binds the shared cache (`--cache-dir`), and writes `runtime/workflow.json` with `WorkflowState.RUNNING` and the host process identity.
2. Starts `workflow.tool_mcp_host.serve()`, opening an ephemeral loopback HTTP router on `127.0.0.1` that mounts a unique MCP endpoint per active agent.
3. Calls `await workflow.run(workspace_id)`, which runs `run_workflow(workspace_id)` inside `self.subflow_tasks`, invokes `close_workflow()`, and closes all workgroups on exit.
4. Persists the terminal `WorkflowState` (`completed`, `stopped`, or `failed`) in `runtime/workflow.json`.

Within a workflow, `AgentScheduler` tracks role quotas (`AgentAllocation`, including per-role `max_subagents` concurrency caps defaulting to `5`), balances active dispatch proportionally across multi-model allocations, assigns sequential member names (`explorer-1`, `checker-1`), and automatically fails over exhausted `(harness, model)` allocations onto remaining healthy active or `quota: 0` fallback models configured on the same role so team concurrency stays steady. Each `BaseAgent` binds its role-specific MCP tools alongside shared `list_team_members` and `delegate_subagent` tools and drives turns natively through its CLI adapter (`AgentRuntime`, executing unviewed background turns headlessly across `pi`, `codex`, `claude`, and `agy`), while `collect_session_usage` attributes parent turns, native subagents, and headless `delegate_subagent` runs (`agy`, `codex`, `claude`, `pi`) to the owning member, role, and exploration node.

## Built-in Default Workflow

`DefaultWorkflow` (`workflow_name = "default"`) implements a general-purpose recursive self-improvement loop across five roles.

### Roles and Pool Layout

| Role | Pool placement | Responsibilities | Role MCP tools |
| --- | --- | --- | --- |
| `Coordinator` | `global` workgroup (entry agent, receives CLI `--model` and `--effort`) | Converts `--task` or live user conversation into typed `TaskSubmission` revisions, updates role quotas and resource budgets, pauses, stops, or resumes sessions, queues user-requested directions, and relays external experiment reports or cleanup confirmations. | `submit_task`, `resume_workflow`, `stop_workflow`, `request_exploration_direction`, `relay_experiment_result`, `confirm_experiment_cleanup` |
| `Explorer` | Shared `explorers` pool (`explorer-1..K`; lead `Explorer` prepares baseline `#0` first) | Adopts compatible `#0` and `mature` frontier nodes (plus `shared/` profile and runbook docs) from `--reference` sessions or distills `shared/target_profile.md` once and registers baseline `#0`; starts a fresh conversation per exploration node while stashing and resuming that node's warm conversation across asynchronous `experimenters` dispatches, pre-measurement fast-bounces, conclusions, and multi-stage in-node iterations, reads `explorations/frontier_brief.md`, `shared/`, and `knowledge_base/` on demand, isolates one cohesive mechanism per cold branch, self-checks routine screening and unpromising branch retirements (`publish=false`), and submits verified wins for `mature` publication. | `submit_exploration_item`, `submit_reference_adoption` (with `--reference`), `report_no_viable_direction`, `submit_exploration_update`, `submit_next_action`, `record_knowledge_entry` |
| `Checker` | Shared elastic `checkers` review pool | Spawns lazily within `Checker` quota (preferring cross-model-family reviewers when heterogeneous models are configured), wakes only for `--reference` adoption, `mature` publications (`publish=true`, including `#0` and clean zero-delta structural foundations), and branch/task `finish` claims, coalesces concurrent ready candidates into side-by-side review batches (up to 4 items) sharing one load of `target_profile.md`, `experiment_runbook.md`, and `frontier_brief.md`, audits ground-truth `experiment_commands`, wrapper scripts, and raw per-sample `artifacts/` (blocking flawed `#0` rulers or unverified code provenance), and resets conversations immediately after each batch. | `submit_publication_check`, `submit_reference_check` (with `--reference`) |
| `Experimenter` | Shared `experimenters` pool | Prepares `shared/experiment_runbook.md` and shared host environments/caches once when not already persisted, resets its conversation cleanly at the start of each idle experiment wave so previous benchmarks never pollute context, inspects the full pending candidate menu alongside metric progress (`#0` baseline and strongest node) and warm units to atomically claim high-value runs (`claim_experiment`), retire duplicate/already-falsified items, or fast-bounce pre-measurement build/import/startup faults straight back to the author Explorer's warm session (`return_queued_experiment` with `retire=false`), leases units dynamically from `experiment_resources.units` (including idle-unit parallel condition/ablation waves), estimates runtime (`estimated_seconds`), translates `experiment_spec` into concrete `experiment_commands` while verifying candidate workspace provenance and isolating warmup outside timed windows, monitors early trajectories, confirms cleanup, and writes `experiment_report.md` + `experiment_report.json`. | `claim_experiment`, `return_queued_experiment`, `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`, `list_experiments`, `confirm_experiment_cleanup`, `submit_experiment_report`, `record_knowledge_entry` |
| `Watchdog` | Shared `watchdogs` pool (`1..W` reviewers) | Wakes on meaningful pool deltas, milestone clusters, flat progress streaks, or periodic intervals (skipping unchanged timer ticks) from a fresh conversation per audit wave, scaling across `1..3` parallel audit shards on large sessions; runs live local/remote diagnostic checks and external literature/upstream searches directly (without mutating in-flight candidate workspaces), delivers targeted `nudges` to active teammates, retires duplicate or already-falsified queued experiments via `cancel_queued_experiments`, queues high-value synthesis or exploration directions via `requested_directions`, rebalances active `role_quotas` and `experiment_resource_units` live, publishes Markdown reviews, and curates `<session>/knowledge_base/` via `record_knowledge_entry` and `remove_knowledge_entry`. | `submit_watchdog_report`, `record_knowledge_entry`, `remove_knowledge_entry`, `inspect_session_trajectories` |

### Execution Flow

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
    NextTask -->|"Yes (FIFO after #0)"| Conclude["Author Explorer resumes warm node session to analyze results"]
    NextTask -->|"No"| Propose["Fresh Explorer reads frontier_brief.md and registers candidate (#ID)"]
    Propose --> Implement["Node-pinned session: implement, preflight, and write record/spec .md"]
    Implement -->|"Stash node session & queue async"| ExpQueue["Explorer freed immediately; Experimenter leases units and runs"]
    ExpQueue -->|"Pre-measurement fault (retire=false)"| Implement
    ExpQueue --> ExpReport["Experimenter writes experiment_report.md + .json and releases units"]
    ExpReport --> ReadyQueue["Push #ID onto ready_to_conclude and refresh report.md + frontier_brief.md"]
    ReadyQueue --> NextTask
    Implement -->|"Unmeasured foundation"| Conclude
    Conclude -->|"In-node loop (retry / advance_experiment)"| Implement
    Conclude -->|"Self-checked retirement (publish=false)"| NextTask
    Conclude -->|"publish=true or finish"| PubCheck{"Batch Checker audits publication / finish"}
    PubCheck -->|"Rework"| Conclude
    PubCheck -->|"Approved"| Publish["Promote mature checkout or reclaim retired workspace"]
    Publish --> NextTask
    Start --> Watchdog["Watchdogs pool audits deltas, requests syntheses, and compacts knowledge_base/"]
```

The default workflow executes in four coordinated stages:

1. Task publication and live revisions: `CoordinatorAgent` starts in the `global` workgroup. As soon as `submit_task` publishes the first `TaskRevision` (`runtime/task/revision_1.json`) and installs role quotas on `AgentScheduler`, the workflow launches exploration, experiment, Watchdog, and reporting subflows concurrently. Later revisions steer running agents immediately when task requirements change (`mode="steer"`), or queue inbox notices when only quotas, resource pools, or deadlines change.
2. Shared profiles, progressive ramp-up, and asynchronous exploration: `ExplorationSubflow` starts the lead `Explorer` in `explorers` while `CheckerPool` manages reviewers in `checkers`. When compatible `--reference` sessions are attached, the lead `Explorer` and `Checker` import `#0`, selected `mature` frontier nodes, and reusable `shared/` documents (`target_profile.md`, `experiment_runbook.md`, `profiles/`, `benchmarks/`); otherwise the lead `Explorer` writes `shared/target_profile.md` once and registers `#0` (opening at most two scout `Explorer`s while `#0` is measured and audited via `submit_publication_check`), then scales `explorers` up to the full configured `AgentAllocation` quota. Each `Explorer` starts a new node in a clean conversation—reading `explorations/frontier_brief.md` (budgets, progress against `#0` and the current best node, `mature` node summaries and paths, active branches, and the `Knowledge Base Digest`), `shared/`, and `knowledge_base/*/index.md` on demand—and provisions `<session>/workspaces/<id>-<name>` from its primary parent (including metric-leading nodes and fast-screened in-flight branches, stopping cold new branches near budget exhaustion so active work converges). Submitting an `experiment_spec` stashes the node conversation (`stash_conversation("node-<id>")`), queues the experiment for `experimenters`, and frees the `Explorer` immediately; when measurements finish, `ready_to_conclude` prefers the original author slot (`activate_conversation("node-<id>")`) to continue `conclude` or `retry_experiment` / `advance_experiment` rounds with warm context intact. `Explorer` self-checks routine `publish=false` retirements (archiving `workspace.patch` and reclaiming unreferenced checkouts while preserving any checkout still holding a `best_source` or unbeaten baseline-key `best_reference_source` record), whereas `publish=true` (`mature` promotions, audited from full modified/new files and untouched callers rather than diff hunks) and `finish` claims batch through `CheckerPool`.
3. Menu-based experiment selection, fast pre-measurement bounce, and early abort: `Explorer` declares what to evaluate (`experiment_spec`, `required_units`, `target_metrics`, and optional `evaluation_mode: "screen" | "full"`), while `Experimenter` owns selection, `estimated_seconds`, `experiment_commands`, warm caches/servers, and device/port isolation. An idle `Experimenter` starting a new wave resets its conversation so prior logs do not accumulate while keeping `shared/experiment_runbook.md` and `unit_warm_states`. After mandatory `#0` and resumed runs, idle `Experimenter`s inspect the full pending queue alongside metric progress and warm units: `return_queued_experiment(..., retire=true)` retires duplicates or falsified parents, `return_queued_experiment(..., retire=false, resources_released=true)` bounces pre-measurement build/startup failures straight back to the author `Explorer`'s stashed conversation, and `claim_experiment` claims high-value or warm-compatible runs (coalescing multi-unit runs via `track_experiment(..., state="waiting_for_capacity")` when needed). Detached runs wake `Experimenter` immediately on PID exit, `stalled_process_tree`, or `overran_estimate`, and clear early regressions against the strongest node are aborted early with concrete diagnostics.
4. File-based sharing, live reporting, and anomaly-driven Watchdog supervision: Updates to `ExplorationPool`, `KnowledgeBase`, or `WatchdogReports` refresh `<session>/report.md`, `explorations/frontier_brief.md`, and `report_assets/` charts, with full node records under `<session>/explorations/<id>-<name>/` and runnable `mature` checkouts under `<session>/workspaces/<id>-<name>/`. `WatchdogSubflow` runs an early check after `#0` and the first two nodes settle, then wakes on measurement anomalies (metric collisions, split-signal survivorship truncation, repeated preflight crashes, multi-round node churn, or `<40%` multi-unit utilization) and `Watchdog`'s own `next_review_after_seconds` / `wake_after_settled_nodes` schedule. Across `1..3` reviewers on larger pools, `Watchdog` reads full modified modules, callers, executed commands, and transcripts, runs live host/cluster diagnostics and external searches, purges truncated or wrong-provenance numbers via `invalidate_measurements` (`ExplorationPool.invalidate_measurements`, rewriting distorted rows to `status="failed"`, `value=None`), nudges `Experimenter`s and `Explorer`s (including recovering partial wins from retired branches), cancels stale queued runs (`cancel_queued_experiments`), posts `requested_directions`, rebalances `role_quotas` / `role_allocations` / `experiment_resource_units` from `explorer_model_yield` and `usage_summary.by_model`, and compacts `<session>/knowledge_base/`.

## Built-in Inference Workflow

`InferenceWorkflow` (`workflow_name = "inference"`, launched with `--workflow inference`) subclasses `DefaultWorkflow` around one thesis—one model × one chip × one specific cluster workload state, delivering one deeply customized inference codebase: instead of sweeping generic server flags, the team locks onto exact model tensor shapes, live silicon microarchitecture and interconnect topology, and concrete concurrency/workload regimes, strips away general-purpose dispatch and compatibility overhead across fused kernels, CUDA Graphs, KV/recurrent state pools, scheduling, and collectives, and converges verified branch wins into one deliverable inference codebase and launch configuration.

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput.md
```

`InferenceWorkflow` reuses all five role classes, dynamic GPU/resource leasing, `ExplorationPool` tracking, and `Work progress` reporting from `DefaultWorkflow` while layering domain-specific prompts, shared artifacts, and an on-demand inference knowledge base:

- Three-axis target lock (`Model x Chip x Cluster State`) and session message space: When not already reused from a compatible `--reference` session, the lead `Explorer` in `explorers` inspects `config.json` and engine hot paths to write `shared/target_profile.md` (exact layer shapes, VRAM footprint, hardware specs, generality overheads, physical roofline bounds, and open steady-state stage-share questions), and the first `Experimenter` in `experimenters` queries live GPU SKUs, `nvidia-smi topo -m` NVLink/PCIe interconnects, NUMA affinity, and warm weight/server startup timings into `shared/experiment_runbook.md`. Fresh per-node Explorers, batch Checkers, Experimenters, and Watchdogs consult those shared documents on demand alongside steady-state breakdowns (`shared/profiles/`) and reusable microbenchmarks (`shared/benchmarks/`), all browsable directly in `Work progress -> Message space`.
- Built-in inference knowledge base (`forersi/task_workflows/inference/knowledge_base/`): `InferenceWorkflow` layers 18 categories of inference `knowledge/` (covering attention and recurrent state, MoE execution, speculative decoding, quantization, multimodal generation, multi-model adapters, kernel design and fusion, compiler/graph runtime, parallelism and collectives, heterogeneous hardware, engine scheduling, KV caching, routing and admission, disaggregated serving, autoscaling and placement, model loading, host streaming, and measurement/simulation) plus inference `meta-knowledge/` (bespoke `(Model x Chip x Cluster State)` co-design, cross-layer serving architecture, upstream ecosystem/profiler navigation, and steady-state attribution / warm evaluation / anti-gaming practices) ahead of `default/knowledge_base/` in `KnowledgeBase` so agents consult relevant entries via `index.md` on demand and extend `<session>/knowledge_base/` via `record_knowledge_entry`.
- Fast warm evaluation and anti-gaming checks: Experimenters persist shared native host compiler and weight caches (`HF_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`) under `<cache-dir>/workflows/inference/`, screen kernel edits in 5–20s standalone 1-GPU numerical/latency harnesses (`status: "reference"`) before booting full servers, reuse warm model servers across sequential concurrencies via `/flush_cache`, verify zero request errors and output token length parity against `#0`, and synthesize orthogonal `mature` branches into one unified customized inference checkout.

## Built-in `rsi-default` Workflow (RSI Workflow Layer) and Directory Loading

`DefaultRsiWorkflow` (`workflow_name = "rsi-default"`, organized under `forersi/rsi_workflows/default/`, selected with `--workflow rsi-default`, and subclassable into domain-specialized `rsi-<domain>` workflows) implements ForeRSI's Layer-2 workflow creation, supervision, and refinement loop on the exact same `BaseWorkflow`, `ExplorationPool`, `WatchdogReports`, `SharedDocs`, and `KnowledgeBase` runtime stores. `rsi-default` runs a cohesive 3-role system (`Coordinator`, `Supervisor`, `Checker` under `agents/{coordinator,supervisor,checker}/` and `subflows/`) uniting diagnosis, workflow authoring, and inner-session lifecycle control in one persistent warm `Supervisor` while gating `mature` promotions and final `finish` claims on a lazy, fresh-context independent `Checker`:

```bash
# Supervise a live or newly launched Layer-1 session and refine the inference workflow
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-workflows/rsi-inference.md

# Run any resulting mature candidate workflow directory directly on new tasks
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput.md
```

- Cold-start or existing-workflow bootstrap and zero-idle-token inner supervision (`Supervisor`, `InnerSessionMonitor`, `register_baseline_workflow`, `save_workflow_candidate`): On turn 1, `Supervisor` either snapshots an existing workflow (`'inference'`, `'default'`, `'rsi-default'`, or a directory) as `#0` via `register_baseline_workflow` and writes `shared/workflow_profile.md`, or authors `v1` (`#0`) from scratch under `workspaces/` via `save_workflow_candidate(parent_exploration_ids=[], ...)` for a short trial before scaling. Between turns, `InnerSessionMonitor` watches inner session files at zero LLM token cost—waking `Supervisor` immediately (`0s` debounce) on `measurement_anomaly_detected`, `evolved_hook_error`, overlay rollbacks, or session exits and at debounced milestones on `#0` settlement, early transcripts, node completions, unbanked condition winners, or inner Watchdog reports—and injects per-member `agent_conversations` transcript paths alongside metric, ruler-anomaly, and utilization diagnostics so `Supervisor` inspects raw `transcript.jsonl` trajectories and source files directly.
- Persistent warm architect memory, automatic archival, `<3s` preflight, and lazy independent `Checker` audit (`Supervisor`, `Checker`, `archive_workflow_revision`, `preflight_workflow_directory`, `save_workflow_candidate`, `submit_workflow_check`): `Supervisor` maintains one continuous warm conversation across inner diagnosis and workflow revisions (rotating only when approaching `role_conversation_reset_tokens`), edits `workspaces/<id>-<name>/` directly via native file/Bash tools, and calls `save_workflow_candidate` to run `<3s` `preflight_workflow_directory` (`ruff` syntax/undefined names, `ty` attribute/signature checks, `knowledge_base/` validation, Jinja2 `{% extends %}` block names and `StrictUndefined` rendering, `per_role_prompt_deltas` vs `#0`, `WorkflowOverlay` mounting, and `replay_session_path` validation-hook replay on historical nodes) and automatically snapshot `explorations/<id>-<name>/archive/rev-<k>/` + `workspace.patch`. Failed drafts self-retire directly (`action='retire_candidate'`), whereas `action='promote_candidate'` and `action='finish'` wake `Checker` (preferentially a distinct model vendor, resetting its conversation before each audit) to verify complete candidate files, untouched callers/consumers, symmetric paths, absence of workspace AST-linter bloat, and survivorship-free inner `ExplorationPool` + `artifacts/` evidence before settling `mature` or completing the session.
- Unconfounded Bash-native inner lifecycle control with automatic prior-workflow backup: `Supervisor` operates inner sessions strictly at the session and workflow lifecycle boundary—starting detached inner runs via `forersi run --detach`, hot-switching preflight-verified candidates via `printf '%s\n' "<dir>" > <inner>/runtime/.workflow-switch` (automatically archiving the prior local inner workflow under `<inner>/runtime/workflow_archive/<seq>-<slug>/`, keeping in-flight nodes on their starting snapshot, and rolling back in `<1ms` on faults), reloading full workflow classes via `forersi stop` + `forersi resume --detach --workflow <dir>`, or stopping a ruler-poisoned inner session and launching a clean `--reference` session seeded only from verified nodes—without coaching inner agents out-of-band so every `mature` directory runs identically standalone via `forersi --workflow <dir>`. `Work progress` displays each workflow node's bound task sessions directly on the node.

## Build a Custom Workflow

Custom workflows use the same scheduling, terminal pane management, and MCP tool infrastructure as `DefaultWorkflow`. Import the public SDK symbols directly from `forersi`.

### Complete Example: Iterative Code-Review Workflow

Save the following module as `review_workflow.py` in your project directory. It pairs an interactive `Author` entry agent with a `Reviewer` workgroup that checks workspace changes and requests revisions until approved or `--max-attempts` is exhausted.

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
    AgentConfig, BaseAgent, BaseWorkflow, ExpectedToolCalls,
    Workgroup, WorkflowConfig, WorkflowState, register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(approved: bool, summary: str, *, reviewer: "ReviewerAgent") -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_draft, author=self)])
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"})))


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_verdict, reviewer=self)])
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(f"Implement the task in {self.config.task} and call submit_draft."):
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
            if not await author.revise(f"Address this review feedback and call submit_draft:\n\n{summary}"):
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

- Match the scheduler constructor contract: `AgentScheduler.create_agent` instantiates roles via `agent_class(agent_name, workgroup, config, workflow=workflow)`. Always accept `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)` in `__init__` and pass bound `tools` to `super().__init__(...)` (`BaseAgent` also binds a read-only `list_team_members` tool automatically so members can inspect active teammates, steps, node IDs, and `native_session_id` values for native CLI coordination).
- Assign `self.system_prompt` in `__init__`. The scheduler launches the native pane immediately after constructing the `BaseAgent` instance and passes `self.system_prompt` to `agent_runtime.start(...)`.
- Drive structured turns with `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))`. Set `require_all=False` on `ExpectedToolCalls` when any one of several tools (such as submitting a proposal or reporting no remaining work) satisfies the step, and pass `retry_prompt` when retries should avoid repeating side effects.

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

## Reuse Session Stores and DefaultWorkflow

Custom workflows can reuse ForeRSI's built-in persistence, reporting, and default role implementations:

- Extend `DefaultWorkflow`: Import `DefaultWorkflow` from `forersi` and subclass it when you want the five-role RSI loop with custom `agent_roles`, `effective_team_roles`, `extra_role_tools`, `role_conversation_reset_tokens`, `effective_watchdog_interval_seconds`, layered `prompts_dirs` (using `{% extends "default/<role>/<step>.j2" %}` to override only domain `{% block %}`s), `knowledge_base_dirs`, `extra_prompt_context()` overrides, deterministic submission policy hooks (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`), or additional lifecycle hooks in `run_workflow` and `close_workflow`.
- Populate `Work progress` and `report.md` from a custom `BaseWorkflow`: Import `ExplorationPool`, `ExplorationItem`, `Task`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `record_knowledge_entry`, and `remove_knowledge_entry` from `forersi.workflow_runtimes`, and `write_task_report` from `forersi.reporting.task_report`. Because the built-in `Work progress` TUI reads `explorations/lineage.sqlite3`, `runtime/agent_states.json`, `runtime/task/stop.json`, `watchdog/published.json`, and `knowledge_base/` directly from `self.session_directory`—and lays out `Agent team` columns dynamically from active workgroups plus optional `BaseWorkflow.team_graph_metadata()` (`pool_queues`, `active_links`, and `control_pools`)—any custom workflow or meta-workflow automatically gains interactive lineage and team topology graphs, measurement comparisons, report browsing, and inline knowledge inspection without UI changes.
