<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Match Workflow Deployment to Change Depth Across Hot-Switch, Resume, and Clean Relaunch

Deploy candidate workflow directories onto inner sessions using the lightest lifecycle action that preserves evaluation integrity. Use zero-downtime `runtime/.workflow-switch` overlays for hook, prompt, and `knowledge_base/` upgrades on a clean inner pool, `stop` plus `resume --workflow` for structural class changes, and a fresh inner launch (seeding `#0` via `--reference` from the last verified clean node when available) whenever a broken `#0` baseline has polluted the inner `ExplorationPool`.

## Motivation

Treating every outer-loop workflow edit the same creates one of two costly errors. Restarting an inner session from scratch on every prompt or validator refinement throws away warm shared harnesses, completed `#0` measurements, and in-flight experiments, burning hours of scarce outer-loop budget on repeated cold starts. On the other hand, hot-switching an updated workflow overlay onto an inner session whose `#0` baseline or `best_value` leaderboard was already corrupted by timeout-truncated or wrong-provenance numbers leaves every subsequent branch comparing against a corrupted baseline.

Observable warning signs show when the wrong lifecycle action was chosen:
- Outer sessions launch three or four cold inner sessions that each spend 30–45 minutes redoing repository setup and `#0` benchmarking instead of advancing the frontier.
- Post-switch inner nodes still fail promotion or chase bogus latency targets because an earlier truncated `#0` or non-`#0` record remains the active comparison baseline in `lineage.sqlite3`.
- Custom `run_workflow` or `agent_roles` edits written into `runtime/.workflow-switch` appear to have no effect because live overlays only delegate `TaskDefaultWorkflow` policy and validation hooks.

## Principles and Judgment

Choose among the three deployment boundaries using two criteria: whether the inner `#0` baseline is clean, and whether the candidate modifies only `WorkflowOverlay`-delegated hooks:

1. Live overlay hot-switch (`echo "<abs-candidate-dir>" > <inner-session>/runtime/.workflow-switch`): best when the inner `#0` baseline is accurate (any isolated distorted non-`#0` items can be cleared via `invalidate_measurements`) and changes stay within `TaskDefaultWorkflow` hooks (`effective_team_roles`, `explorer_quota_cap`, `extra_role_tools`, `compaction_reanchor_paths`, `handoff_sections`, `validate_*`, `extra_prompt_context`), `prompts/`, and `knowledge_base/`. In-flight nodes finish cleanly on their starting snapshot, new MCP tools reconnect without wiping conversations, and unhandled hook/template faults roll back automatically in `<1ms`.
2. Structural stop-and-resume (`forersi stop --session <inner>` then `forersi resume --detach --session <inner> --workflow <abs-candidate-dir>`): required when the inner pool and `#0` baseline are clean, but the candidate alters `agent_roles`, `run_workflow`, or custom subflow state outside `WorkflowOverlay` delegation.
3. Clean inner relaunch (`forersi run --detach --session <new-inner> --workflow <abs-candidate-dir>`, pairing `--reference <prior-clean-session>` to seed `#0` directly from the strongest verified node while omitting `knowledge_sessions` if the prior session's `knowledge_base/` accumulated overstated negative walls): mandatory whenever `#0` itself was mismeasured, widespread baseline corruption makes in-place lineage recovery unreliable, or polluted session chat/knowledge baggage is holding back a paused inner run.

## Practice

1. Check baseline health and hook scope before deploying:
   - Inspect `#0` measurements in `<inner>/explorations/lineage.sqlite3` and raw `artifacts/` to verify full workload completion, and diff `<candidate-dir>` against `#0` (`diff -ru`) to confirm whether changes stay within `TaskDefaultWorkflow` overlay hooks.
2. Execute the matched deployment and verify activation immediately:
   - For a live hot-switch, write the absolute candidate directory path to `<inner>/runtime/.workflow-switch` and read `<inner>/runtime/active_workflow.json` to confirm `"status": "active"` (with `"error": null`).
   - For a structural reload or clean relaunch, confirm `<inner>/runtime/workflow.json` transitions to `"state": "running"` with `"workflow_spec"` pointing to the candidate directory.
3. Sleep at zero idle tokens and evaluate causally:
   - Set `next_check_after_seconds` to match one inner evaluation wave (`SessionMonitor` wakes immediately in `0s` on overlay rollback faults or inner session stops).
   - Compare pre-switch and post-switch primary transcripts and settled nodes: promote (`promote_candidate`) only when targeted upstream defects disappear in practice and net verified `mature` gain per hour and per dollar improves; otherwise roll back or `retire_candidate`.

## Boundaries and Exceptions

Never edit an active inner session's candidate checkouts, `shared/` scripts, or agent panes manually from the Workflow layer to "help" a candidate workflow look good. Any intervention that lives outside `<candidate-dir>` breaks standalone reproducibility when a user runs `forersi --workflow <candidate-dir>` on a new session.

## Examples and References

On a live multi-GPU inner session with a clean `#0` baseline where `Experimenter` quota (`2`) lagged available GPUs (`4`) and `Explorer`s left orthogonal single-regime `mature` wins unmerged, hot-switching a candidate workflow via `runtime/.workflow-switch` immediately expanded active `Experimenter` slots to `4` and guided the next round into a dual-regime `mature` synthesis without interrupting two running 18-minute benchmarks. Conversely, in an earlier session where `#0` dropped tail requests under an aggressive grace timeout, stopping the poisoned session and relaunching cleanly on the fixed workflow prevented hours of wasted comparisons against an invalid baseline.
