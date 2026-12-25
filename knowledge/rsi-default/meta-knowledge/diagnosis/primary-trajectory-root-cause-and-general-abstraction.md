<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Trace Inner Root Causes in Primary Transcripts and Abstract General Workflow Mechanisms

Full Task-layer sessions are expensive and scarce, often allowing only one to three live inner runs per default two-layer `rsi-default` session. Diagnose inner bottlenecks directly from complete raw conversation trajectories, source checkouts, and raw evaluation outputs, then resolve upstream causes through owning-module Python mechanics, concise principle-level prompts, and autonomous self-repair rather than static workspace linters or single-incident constants.

## Motivation

Reading only high-level `report.md` tables, or skimming only the tail lines of agent logs, hides the true structural causes of conservative, low-density inner runs. Summary tables cannot reveal whether `Explorer` agents treated community baselines as an upper ceiling and spun on single-file `<5%` tweaks instead of inventing new algorithms and execution/deployment topologies toward physical limits, whether stateful roles suffered silent conversation resets (`stateful_role_resets`) forcing repeated codebase re-reads, whether `Experimenter` left setup scripts untested at minute 0 and burned hours on cold startup or duplicate per-node wrappers instead of reusable `--workspace`-parameterized `shared/` modules, or whether timeout-truncated runs polluted `best_value` via survivorship bias. Worse, reacting to one inner bug by stacking a workspace AST/regex linter, magic word/second/retry caps, or a multi-paragraph `DO NOT` wall bloats prompt tokens, constrains model judgment across tasks, and leaves the workflow's conservative incentive intact.

Observable warning signs show immediately when upstream diagnosis or abstraction is off track:
- Inner branches spin on repetitive low-yield parameter tweaks, skip fast probes, or leave slow startup/evaluation bottlenecks unfixed while outer supervision merely logs `action='observe'`.
- Stateful inner working roles (`Explorer`, `Experimenter`, `Watchdog`) show `unexpected_reset_count > 0` in `agent_conversations` (`stateful_role_resets` non-empty, as distinct from planned boundary rotations in `planned_context_rotations`), or duplicate per-item probe/harness scripts proliferate across workspaces instead of clean capability-named modules in `shared/` and `shared_cache`.
- Candidate workflow diffs consist of custom regex/AST source scanners, hardcoded engine/model flags, or cautionary prompt checklists rather than clean owning-module hooks and concise decision-point principles.

## Principles and Judgment

1. Complete primary-trajectory diagnosis: full `runtime/harnesses/` conversation arcs (`all_transcript_paths`), `nodes_summary`, `lineage.sqlite3`, `shared/`, candidate `workspaces/`, and raw `artifacts/` expose *why* capable models defaulted to timid choices or leaked wall-clock minutes and tokens.
2. Three-way ownership split and single-concept coherence:
   - Fix deterministic coordination, team/resource sizing, and state contracts in `TaskDefaultWorkflow` Python hooks (`effective_team_roles`, `explorer_quota_cap`, `extra_role_tools`, `compaction_reanchor_paths`, `handoff_sections`, concise `validate_*` invariants), preserving continuous conversations across active node/cycle work with clean boundary handoffs only on accumulated degradation (`stateful_role_resets` empty).
   - Keep `.j2` prompts compact, principle-level, and internally coherent across roles: rewrite any revised contract from zero as one unified statement across `Explorer`, `Experimenter`, `Checker`, and `Watchdog` rather than appending exception clauses that clash with earlier sentences. Treat the community ecosystem as a launchpad rather than the ceiling, welcome both metric breakthroughs (`adopted_conditions=[...]`) and verified architectural/component/turnaround stepping stones (`adopted_conditions=[]`) into `mature` while bouncing fixable regressions (`approved=false`), route standardized `"reference"` screens and `"valid"` benchmarks asynchronously through `Experimenter`, scope negative findings strictly to tested design assumptions, and keep `knowledge_base/` curation clean via blind Checker-verified `KnowledgeNote` submissions and `sidecar-knowledge` consolidation without Watchdog ghostwriting.
   - Empower inner roles (`Experimenter`, `Explorer`, `Watchdog`) to diagnose and upgrade shared evaluation infrastructure, bottleneck profiles, and team quotas during execution so the workflow heals and accelerates itself live.
3. Adversarial forward simulation before deployment: before deploying any candidate workflow, step through the full multi-hour multi-agent timeline and ask what new conservative incentives or bottlenecks appear if inner agents follow the draft literally, subtracting stacked rules until the design is minimal and open.

## Practice

1. Audit `#0` and Wave-1 inner inflection points directly on disk:
   - Query `lineage.sqlite3` and raw `artifacts/` to confirm `#0` completed full request/sample/token workloads without truncation or artificial numeric target caps, and verify `Experimenter` debugged host locks, warm-reuse services, and progressive screening live during startup (`study_environment`) alongside `Explorer`'s primary survey (`study_primary`).
   - Trace full Turn-1+ transcripts across `Explorer`, `Experimenter`, `Checker`, and `Watchdog` alongside `nodes_summary`, `stateful_role_resets`, and `usage` role/node breakdowns.
2. Design the smallest general upstream upgrade from a blank slate and verify locally:
   - Check `git log` and parent `record.md` rationale, implement owning-module hook overrides and concise block-inherited `.j2` cues, and verify `load_workflow_class_from_directory`, `validate_knowledge_tree`, representative `render_role_prompt` calls, `ruff`, and `ty` directly in Bash.
3. Deploy at the matched lifecycle boundary and record quantitative Workflow-layer measurements:
   - Deploy via `.workflow-switch`, `stop` + `resume --workflow`, or a clean `--reference` relaunch when `#0` is poisoned, and record quantitative inner frontier and velocity `measurements` on `#0` and promoted `mature` nodes so the Workflow layer tracks causal gains objectively.

## Boundaries and Exceptions

Domain-specific workflows (such as `task-inference`) legitimately encode domain physics and invariants (such as Roofline bounds, warm-service cache resets, and output-token parity) in their overlay templates and `knowledge_base/`. Keep those domain contracts architectural and model-agnostic rather than hard-coding one checkpoint's layer count, one benchmark's timeout constant, or one cluster's hostnames.

## Examples and References

Across multi-hour serving optimization sessions, full-transcript audits exposed three high-leverage workflow gaps: `Explorer`s resetting conversations across directions or skipping external frontier surveys to iterate on `<3%` single-file tweaks, `Experimenter`s leaving `485s` of cold weight-loading overhead unamortized on every `1,100s` run instead of debugging warm reuse live at minute 0, and `2` `Experimenter` slots under-driving a `4`-GPU pool. Fixing session continuity and GPU-matched quotas in workflow Python while anchoring prompts on external-floor / physical-ceiling invention, minute-0 live harness bring-up, and capability-named `shared/` reuse unlocked multi-wave breakthroughs without constraining architectural creativity, whereas an earlier outer candidate that stacked workspace `ImportFrom` AST scanners added brittle maintenance overhead without raising frontier ambition and was retired.
