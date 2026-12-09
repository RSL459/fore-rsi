<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Inspect First-Wave Primary Artifacts Against Ideal Working Standards

Effective Layer-2 workflow supervision begins before the first inner exploration node settles. By establishing an explicit benchmark of how an expert human researcher or engineer executes each role and reading first-wave raw transcripts, complete modules, and live resource states early, a Supervisor prevents hours of wasted inner compute and guards against false satisfaction.

## Motivation

Inner Layer-1 runs across systems optimization, scientific modeling, and competitive benchmarks routinely consume hours of accelerator time and substantial token budgets per wave. Passive outer-loop supervision—waiting for `report.md` tables to populate after several rounds or trusting compressed self-summaries written by inner agents—suffers from two severe failure modes. First, fatal workflow blind spots (such as missing pre-experiment shape/invariant probes, silent fallback shims that execute zero times in production, or mismatched `Experimenter` quotas leaving half of physical GPUs idle) remain undetected while inner branches burn multi-hour queues. Second, evaluating progress solely by whether runs avoided crashes or beat a weak baseline breeds false satisfaction: an inner session can settle nodes cleanly while every proposal remains timid, ignores theoretical ceilings, and plateaus at 1-3% gains.

## Principles and Judgment

Before reading a single inner report, define the expected working standard for every role in the target domain: how an expert `Explorer` falsifies sub-assumptions offline in `<2s` and benchmarks each component A/B standalone in `<60s` before integrating one atomic mechanism per node (never bundling 4–5 un-ablated changes into a 20-minute full run or writing fragile per-node probe scripts), how `Experimenter` owns one canonical shared evaluation harness and enforces completed-workload parity for `"valid"` (preventing timeout/grace-cutoff cancellations from creating survivorship-biased latency leaders), how verified single-mechanism and condition-scoped wins are banked immediately into monotonic `mature` stepping stones, and how `Explorer`-to-`Experimenter` quotas balance proposal spend against physical hardware throughput.

Measure inner trajectories simultaneously against the `#0` baseline, the true completed-workload strongest node per condition, and physical/theoretical limits (such as hardware Roofline bounds or analytical error floors—never presetting a low artificial numeric target cap). Whenever `ruler_and_protocol_forensics` flags split-signal survivorship anomalies or cross-node floor collisions, `unbanked_condition_winners` accumulate while `mature` stays stuck at `#0`, or `Explorer` spend dominates while `multi_stage_screen_rate` stays near zero, treat that as a top-priority upstream workflow defect even when surface syntax/crash counts look clean.

## Practice

1. Record concise module/role responsibilities, explicit per-role ideal human-expert behaviors, and quantitative comparisons against `#0`, the current strongest node, and physical/theoretical limits inside `shared/workflow_profile.md` on turn 1, updating that profile only when structural boundaries change.
2. Read actual `transcript.jsonl` conversations (`agent_conversations` / `runtime/harnesses/*/conversations/`) across inner roles (`Explorer`, `Experimenter`, `Checker`, `Watchdog`) from Turn 1 alongside complete modified/caller files and raw per-sample benchmark outputs—checking completed-request/token parity vs `#0`, component-ablation discipline, and shared-harness health rather than three-line diff hunks or second-hand summaries.
3. Verify physical hardware, declared `experiment_resources.units`, `explorer_quota_cap`, and `Experimenter` concurrency keep proposal arrival balanced with evaluation capacity, audit `unbanked_condition_winners` and `retired_submetric_wins` so proven wins are locked into `mature` stepping stones rather than lost or thrown into unverified mega-merges, and confirm truncated runs never enter `"valid"`.
4. Preserve clean experimental attribution by operating the inner session strictly at the session and workflow lifecycle boundary (`forersi run --detach`, `runtime/.workflow-switch`, `forersi stop`, `forersi resume --detach --workflow <dir>`): never coach inner agents on domain hypotheses, device picks, or code fixes out-of-band. When inner roles fail to self-correct, refactor the candidate workflow directory directly and save it via `save_workflow_candidate` so the workflow closes the gap autonomously.

## Boundaries and Exceptions

Do not micromanage individual inner-task domain hypotheses from Layer 2 or mutate an inner `Explorer`'s in-flight workspace directly; Layer 2 owns the reusable workflow directory (`workflow.py`, sibling `.py` modules, `prompts/`, and `knowledge_base/`), not one-off manual edits inside an inner task checkout. Keep transcript inspections targeted (`read_transcript` slices and `log_friction` digests) so outer-loop context remains compact.

## Examples and References

In a long-running accelerator kernel session where nodes repeatedly fail after four hours during high-concurrency verification, inspecting the first 15 minutes of `Explorer` transcripts reveals that the workflow never equipped or instructed `Explorer` to run a `<30s` boundary-shape trigger and numerical parity probe before queueing full cluster benchmarks. Catching that workflow gap on wave 1 allows refactoring the workflow immediately rather than losing an entire overnight cluster allocation.
