<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Custom Workflows

English | [简体中文](workflows_zh.md)

ForeRSI workflows are written in plain Python. You can run a built-in workflow directly from the CLI, or write a custom `BaseWorkflow` subclass to define your own roles and handoff loop.

For everyday session commands, see the [User Guide](guide.md) and [CLI Reference](cli.md).

## Built-in workflows

Omitting `--workflow` starts `rsi-default`, which launches a managed inner task session while an outer supervisor evolves workflow code and prompts when recurring process bottlenecks appear. Pass `--workflow task-default` or `--workflow task-inference` when you want a direct single-layer task run.

Each built-in workflow documents its own roles, directory conventions, and extension points in a `README.md` next to its `workflow.py` source:

| Layer | `--workflow` value | What it does | Guide |
| --- | --- | --- | --- |
| Workflow | `rsi-default` | Default entry workflow that supervises inner task runs and evolves a workflow directory live | [rsi/default/README.md](../src/forersi/workflows/rsi/default/README.md) |
| Task | `task-default` | Direct single-layer workflow for parallel exploration, benchmark runs, and blind verification | [task/default/README.md](../src/forersi/workflows/task/default/README.md) |
| Task | `task-inference` | Direct single-layer workflow that profiles GPU limits and optimizes LLM serving engines | [task/inference/README.md](../src/forersi/workflows/task/inference/README.md) |
| Infrastructure | `forersi-maintain` | Updates ForeRSI runtimes, terminal, workflows, and docs in Git worktrees | [maintain/default/README.md](../src/forersi/workflows/maintain/default/README.md) |
| Sidecar | `sidecar-checker` | Reviews baselines, imports, and candidate promotions in a fresh session | [sidecar/checker/README.md](../src/forersi/workflows/sidecar/checker/README.md) |
| Sidecar | `sidecar-watchdog` | Wakes on physical anomalies and self-tuned wakeup thresholds to steer or reset drifted workers | [sidecar/watchdog/README.md](../src/forersi/workflows/sidecar/watchdog/README.md) |
| Sidecar | `sidecar-knowledge` | Turns papers, repos, and past runs into `knowledge_base/` articles | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |

## How a workflow runs

Every workflow coordinates native CLI agents through three building blocks:

```text
BaseWorkflow (async Python loop)
  |-- agent.ask(prompt, DraftSubmission) --> BaseAgent in a Workgroup (shell & files)
  |<-- validated Pydantic object ----------- calls submit_draft MCP tool to end turn
```

- `BaseWorkflow`: Controls the loop in async Python, deciding when to start roles, what prompt to send next, and when the run finishes.
- `Workgroup`: Groups collaborating agent instances with terminal panes, `shared/messages/` team boards and point-to-point `scope="member"` inbox delivery, saved member identities and inboxes, and shared teardown (isolate code branches on disk with separate directories or `ExplorationPool` checkouts as needed).
- `step_models`: Pydantic schemas attached to a `BaseAgent`. ForeRSI exposes the active schema as a loopback MCP tool for that turn, validates the agent's submission, and returns the typed object to `await agent.ask(...)`.

## Write and run a workflow

Save the file below as `review_workflow.py`. It pairs an `Author` agent that edits code with a `Reviewer` agent that checks the workspace diff until the change is approved:

```python
from typing import ClassVar, Literal
from pydantic import BaseModel
from forersi import AgentConfig, BaseAgent, BaseWorkflow, Workgroup, WorkflowState


class DraftSubmission(BaseModel):
    tool_name: ClassVar[str] = "submit_draft"
    summary: str


class VerdictDecision(BaseModel):
    tool_name: ClassVar[str] = "submit_verdict"
    approved: bool
    summary: str


class AuthorAgent(BaseAgent):
    role_name = "Author"
    step_models = (DraftSubmission,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Implement the request or review feedback, then call submit_draft."
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"
    activity_kind = "reviewing"
    step_models = (VerdictDecision,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Inspect the workspace diff and tests, then call submit_verdict."
        )


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {
        AuthorAgent.role_name: AuthorAgent,
        ReviewerAgent.role_name: ReviewerAgent,
    }

    async def run_workflow(
        self, workspace_id: str
    ) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        task_text = self.config.task or "the user request"
        prompt = f"Implement {task_text} and call submit_draft."
        review_log = self.session_directory / "latest_review.md"

        for _ in range(self.config.max_attempts):
            draft = await author.ask(prompt, DraftSubmission, allow_incomplete=True)
            if draft is None:
                return WorkflowState.STOPPED
            verdict = await reviewer.ask(
                f"Review the workspace changes.\n\nAuthor summary:\n{draft.summary}",
                VerdictDecision,
                allow_incomplete=True,
            )
            if verdict is None:
                return WorkflowState.STOPPED
            review_log.write_text(verdict.summary + "\n", encoding="utf-8")
            if verdict.approved:
                return None
            prompt = (
                "Address this review feedback and call submit_draft:\n\n"
                f"{verdict.summary}"
            )
        return WorkflowState.STOPPED
```

Launch it from the same directory by passing `module:ClassName` (or a file path) to `--workflow`:

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow --task task.md
```

ForeRSI opens the terminal workspace focused on Author, runs the implementation turn, and wakes Reviewer in the background with the draft summary. Once Reviewer approves, `run_workflow` returns `None` and the session finishes as completed. Returning `WorkflowState.STOPPED` instead saves the checkpoint so you can continue later with `forersi resume`.

Each `BaseAgent` subclass can also set `activity_kind` (default `"working"`) so active-runtime progress charts order and color member activity lanes without hardcoding role names:

| `activity_kind` | Typical role responsibility |
| --- | --- |
| `coordinating` | Task intake, team setup, and final wrap-up |
| `supervising` | Outer workflow diagnosis and live overlay evolution |
| `working` | Implementation, exploration, and drafting (default) |
| `measuring` | Benchmark execution and evaluation windows |
| `reviewing` | Blind verification and promotion checks |
| `oversight` | Anomaly-triggered health checks and circuit-breaker interventions |

## Add custom MCP tools

Agents already have native shell and file tools for editing code and running tests. Add MCP tools only when an agent needs to submit structured decisions or update shared workflow state during a turn.

While `step_models` handle single turn-ending submissions, `register_agent_tool` binds an async Python handler that an agent can call one or more times within a turn:

```python
from forersi import register_agent_tool
from mcp.server.mcpserver.exceptions import ToolError


async def record_note(note: str, *, author: AuthorAgent) -> dict[str, object]:
    if not note.strip():
        raise ToolError("Provide a non-empty note.")
    author.notes.append(note.strip())
    return {"recorded": True, "count": len(author.notes)}


# Inside AuthorAgent.__init__:
self.notes: list[str] = []
super().__init__(
    name,
    workgroup,
    config,
    workflow=workflow,
    tools=[register_agent_tool(record_note, author=self)],
)
```

Keyword-only parameters bound in `register_agent_tool` (`author=self`) stay in Python, so the model sees only `note: str` in the MCP tool schema. Raising `ToolError` asks the agent to fix its arguments and retry in the same turn, and standard validation, lookup, or OS errors raised inside `register_agent_tool` convert automatically with their exception class and message intact.

## Where to write files

`BaseWorkflow` exposes three directories with distinct cleanup lifetimes:

- `self.session_directory`: User-facing deliverables and reports under `<output-dir>/<session>/`.
- `self.workflow_runtime_directory`: Internal workflow checkpoints under `<session>/runtime/workflow/`.
- `self.shared_cache`: Cloned repositories (`SharedCache.repos_dir`), unpacked full-text papers (`SharedCache.literature_dir`), weights, and build caches shared across sessions. Running `forersi delete` removes the session directory and isolated session working directory while keeping `self.shared_cache`.

By default, agent panes start in an isolated `self.agent_working_directory` inside the ForeRSI state directory so parent repositories' `AGENTS.md` or `CLAUDE.md` instructions do not leak into task runs, while `self.working_directory` points to the host launch directory for relative path resolution and workspace provisioning. Set `binds_launch_repository_cwd = True` on a `BaseWorkflow` subclass only when agents are meant to work directly inside the launch repository and inherit its instructions, as `forersi-maintain` does.

When passing large artifacts or evaluations between workgroups, write them to files on disk and pass the file path in the next prompt rather than pasting long transcripts into chat history. Once a unit of work settles, call `await author.rotate_conversation_if_needed()` to hand off cleanly before context compactions accumulate.

## Extend `TaskDefaultWorkflow`

If your domain fits parallel exploration, benchmark evaluation, and blind promotion, subclass `TaskDefaultWorkflow` instead of writing worker pools from scratch. Subclasses inherit `complete_primary_study` persistence into `shared/research_corpus.md` and `shared/reference_landmarks.json` (pairing native harness search and shell tools with `SharedCache`), asynchronous multi-candidate co-leasing and `<5s` `experiment_report.json` settlement, `shared/` capability-probe conventions, and reflection hooks, and can layer domain Jinja2 prompt blocks, built-in knowledge articles, and submission checks in a small package:

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow, WorkflowValidationError
from forersi.workflow_runtimes import ExperimentReport, ExplorationItem

PACKAGE_DIR = Path(__file__).resolve().parent


class KernelTaskWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-kernel"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "prompts",
        *TaskDefaultWorkflow.prompts_dirs,
    )
    knowledge_bases: ClassVar[tuple[str | Path, ...]] = (
        *TaskDefaultWorkflow.knowledge_bases,
    )
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "knowledge_base",
        *TaskDefaultWorkflow.knowledge_base_dirs,
    )
    skills: ClassVar[tuple[str | Path, ...]] = ()

    def extra_prompt_context(self) -> dict[str, object]:
        return {
            **super().extra_prompt_context(),
            "kernel_cache_dir": str(self.shared_cache.root),
        }

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        super().validate_experiment_report(item, report)
        if any(m.status == "valid" for m in report.measurements) and not report.summary:
            raise WorkflowValidationError("Include a concise measured outcome summary.")
```

Templates in `PACKAGE_DIR / "prompts"` can override named blocks from `task-default` via `{% extends "task-default/explorer/exploration.j2" %}`. Built-in situational briefings summarize cumulative frontier line-count changes against `#0`, largest modified module growth, live active-slot `+added/-removed` line deltas, active search-tree synthesis and restudy thresholds (`TaskConstraints.max_inflight_syntheses`, `min_non_merge_nodes_between_syntheses`, and `impasse_restudy_streak`, tunable live by `Coordinator` and `Watchdog`), and direct `actual vs pre-run expected` metric comparisons. Stepping-stone promotions (`adopted_conditions=[]`) keep verified correctness or evaluation-fidelity `fix bug` repairs, reusable diagnostic/evaluation tooling, behavior-preserving subtractive decoupling, and clean first-generation foundations of higher-ceiling solver paradigms in the `mature` lineage (`[stepping-stone: adopted=[]]` in `explorations/frontier_brief.md`) without overwriting canonical condition score leaders, while multi-unit `Experimenter` seats saturate parallel hardware groups fairly first and co-lease queued surpluses onto their already-held units. Each exploration item also records approach diversity, external primary citations, and reusable assets from both promoted and retired branches (such as low-level C/CUDA/Rust rewrites, alternative formulations, clean modules, pipelines, or diagnostic scripts) in `reusable_contributions` so `explorations/frontier_brief.md` surfaces them across the full session history. Base submission hooks verify parent anchors, released hardware resources, non-empty `artifacts/` directories on `"valid"` measurements, and `"valid"`-backed adopted conditions before calling your subclass overrides. Call `super()` first and raise `WorkflowValidationError` to reject invalid agent arguments without rolling back a live-switched workflow overlay; unexpected runtime exceptions, including accidental `ValueError` or `json.JSONDecodeError` parse errors, roll back to the previous verified workflow in under 1 ms.

To bundle optional Agent Skills or read-only knowledge packages on any `BaseWorkflow` subclass, declare names or relative directories in `skills` and `knowledge_bases` on the class (keeping `knowledge_base_dirs` available for package-local `knowledge_base/` overlays), or mount them per run from the CLI with `--skill` and `--knowledge`. Packages under `knowledge/` and `local/knowledge/` are reusable read-only inputs; ForeRSI snapshots mounted packages into `<session>/runtime/knowledge/`, keeping them separate from each session's writable `<session>/knowledge_base/` output folder. ForeRSI searches explicit paths, project-private `local/skills/` and `local/knowledge/`, project `skills/` and `knowledge/`, user config folders, and packaged built-in directories, and carries snapshotted assets forward across `--reference` continuations (plus managed inner runs for skills and extra non-`rsi-default` knowledge packages). Inside team allocations, the Coordinator can mount extra discoverable knowledge packages dynamically via `submit_task` and assign per-seat `skills` and `knowledge_bases` subsets so `Experimenter` mounts evaluation, warm-environment or live-reload, and diagnostic playbooks across leased evaluation units while specialized Explorer tracks focus on matching skill and knowledge subsets (preserved across `-2` and `-3` seat rotations). Screen-1 situational briefings list each role's mounted skills and knowledge packages alongside on-disk `shared/` diagnostic outputs and session warm-reuse/hot-reload versus cold-start run counts, whereas blind `Checker` reviews and `forersi check` walkthroughs stay unmounted. When an in-process Watchdog or Checker attaches under `subworkflows/`, `send_team_message` routes messages across attached sidecar members and attached sidecars inherit read-only inspection tools from `extra_role_tools`.

To publish global deliverables only after blind review approves a candidate, place a script at `<session>/shared/on_mature_promoted.py` or override `async def on_mature_promoted(self, item: ExplorationItem) -> Path | None` on your `TaskDefaultWorkflow` subclass. Once `Checker` approves promotion and `status="mature"` is committed to `lineage.sqlite3`, the default hook runs `python <session>/shared/on_mature_promoted.py --session-dir <session_dir> --exploration-id <id> --workspace <workspace>` with `FRSI_SESSION_DIR`, `FRSI_EXPLORATION_ID`, `FRSI_WORKSPACE`, and `FRSI_ADOPTED_CONDITIONS` set, writing combined output to `<session>/runtime/hooks/on_mature_promoted-<id>.log`. Mid-run promotions run this hook serialized in the background so `Explorer` slots keep moving without stalling on long clean-room rebuilds, whereas final `finish` promotions wait for it to finish before recording session completion. Pure stepping-stone promotions (`adopted_conditions=[]`) skip this global deliverable export once the pool already has a condition-adopting `mature` leader, while open-ended tasks without scalar conditions run the hook on every promotion. Non-zero exits keep the `mature` promotion intact while alerting `Watchdog` and `Experimenter`. See `TaskDefaultWorkflow` in `src/forersi/workflows/task/default/workflow.py` for the full set of overridable hooks.

## Run a subworkflow

Any workflow can invoke a built-in sidecar or another workflow inside `<session>/subworkflows/<name>/` with `self.run_subworkflow(...)`:

```python
result = await self.run_subworkflow(
    "sidecar-knowledge",
    task="Turn verified kernel findings from this session into knowledge articles.",
    node_id="3",
)
```

Token usage and cost roll up into the parent session automatically, and the child run appears on node `#3` in `Work progress`.

## Check workflow contracts

Before starting a multi-hour session, verify your workflow package, task file, and any `--reference` sessions with `forersi check`. Layer 1 runs in about a second with zero LLM tokens: it checks package structure, `StateGraph` reachability and liveness, companion supervisory sidecars (`Checker` and `Watchdog`), FastMCP tool and parameter parity, Python call-site to Jinja2 variable bindings, multi-turn prompt growth, checkpoint flag closure, slot-capacity functions, and blocking I/O calls inside `async def` paths. When `--reference` is passed, Layer 1 also checks Python syntax across `shared/*.py` and inspects sandbox copies of the exploration databases without modifying a single byte or timestamp in the referenced directories. Layer 2 mounts a read-only (`0o400`) snapshot of the workflow Python and Jinja2 source, inherited base workflows, imported runtime helpers, unfolded prompt cross-sections, `prompt_growth.md`, and `--reference` context files alongside a compact `INDEX.md` source map (pairing `rsi-default` automatically with its inner task workflow) so a read-only reviewer can inspect real implementation lines with `read`, `grep`, `find`, and `ls`.

Open the interactive TUI inspector to browse the gate report, `StateGraph` steps, static check tables, MCP signatures, `INDEX.md`, and full unfolded prompts while Layer 2 runs in the background:

```bash
forersi check --workflow ./my_workflow --task task.md
```

Use `--static-only` in CI hooks or `--detach` for headless plain-text output with token and USD cost estimates. Add `--timeout` to cap wall-clock seconds, `--budget` on `pi` to cap estimated USD spend, or `--allow-risk` after reviewing conditional `RISK` findings:

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --detach --timeout 600 --budget 0.50
forersi check --workflow ./my_workflow --task task.md --detach --allow-risk
```

The Layer 2 report opens with a three-pillar gate table rating `Pillar 1`, `Pillar 2`, and `Pillar 3` as `READY`, `RISK`, or `BLOCKED`, with every `RISK` and `BLOCKED` finding verified against exact `path.py:line` ranges in the read-only mount. All three pillars `READY` exits with code `0`. Conditional throughput bubbles, cold-start serialization, or herding risks that do not corrupt deliverables mark the affected pillar `RISK` and exit with code `3` (or `0` when `--allow-risk` is passed). Any `BLOCKED` pillar, fabricated or out-of-range source citation, or missing three-pillar table prints `Workflow pre-flight check BLOCKED` above and below the report and exits with code `1`. Every full report is saved under `check-reports/` in the ForeRSI state directory (`$XDG_STATE_HOME/forersi`, `~/.local/state/forersi`, or `%LOCALAPPDATA%\forersi`), leaving `--output-dir` and `--reference` untouched.

## Package as a plugin

To make a custom workflow runnable by short name across projects, register an entry point under `forersi.workflows` in `pyproject.toml`:

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

Install the plugin alongside `forersi` and invoke it by name:

```bash
uv tool install --python 3.13 --with ./my-package forersi
forersi --session review-1 --workflow code-review
```
