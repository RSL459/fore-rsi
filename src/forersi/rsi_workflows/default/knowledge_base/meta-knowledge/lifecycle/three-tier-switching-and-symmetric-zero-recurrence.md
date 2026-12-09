<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Choose the Right Switch Tier and Verify Zero Recurrence Across Symmetric Paths

Delivering a reliable evolved workflow requires pairing minimal-disruption inner-session cutover (`hot_switch`, `resume_reload`, or `new_session`) with post-switch empirical auditing across both primary and symmetric execution paths until targeted root-cause defects reach verified zero recurrence.

## Motivation

Restarting an entire Layer-1 session from scratch on every workflow refinement discards warm compiler/model caches, kills healthy in-flight experiments, and burns scarce full-run evaluation budget. Conversely, attempting an in-memory overlay hot-switch when a candidate alters non-delegated `BaseWorkflow` orchestration or leaves polluted `#0` task framing in place produces hybrid state that obscures attribution. Even after a clean cutover, declaring victory as soon as the single observed crash disappears frequently leaves sibling states—such as `resume` versus fresh `run`, warm-server versus cold-start paths, or secondary workload conditions—broken on the very next run.

## Principles and Judgment

Match inner-session deployment commands in Bash to the structural depth of the workflow change and `preflight_workflow_directory`'s `compatible_switch_tiers`:
- `hot_switch` (`printf '%s\n' "<abs-dir>" > outputs/<inner>/runtime/.workflow-switch` live `WorkflowOverlay` mount, automatically archiving the prior inner workflow under `<inner>/runtime/workflow_archive/`): zero-downtime activation for `DefaultWorkflow` subclasses that refine prompts, `knowledge_base/`, team quota normalization, reset thresholds, extra tools, or submission validation hooks. In-flight nodes finish cleanly on their starting snapshot while newly dispatched turns adopt the overlay immediately (with `<1ms` automatic rollback on unhandled hook or template faults).
- `resume_reload` (drain active GPU leases, then `forersi stop --session <inner>` + `forersi resume --detach --session <inner> --workflow <dir>`): same-session process reload preserving accumulated `ExplorationPool` lineage, `shared/` profiles, and warm caches while activating deeper `DefaultWorkflow` class changes.
- `new_session` (`forersi run --detach --session <new> --reference <old> --workflow <dir>`): selective-inheritance cutover used when polluted lineage requires starting fresh from the strongest proven node while carrying curated `knowledge_base/` and `shared/` assets forward.

## Practice

1. Check `compatible_switch_tiers` from `preflight_workflow_directory` and select the lightest tier that cleanly exercises the upgraded mechanism.
2. After cutover, monitor the first post-switch inner wave (`early_first_wave_activity`, `active_workflow.json`, and `workflow_cohorts`) to confirm the overlay or reloaded class stayed active without `rolled_back` faults and verify full-condition non-regression against both immediate parent and historical best.
3. Sweep symmetric paths explicitly across `run`/`resume`/`standby`, warm/cold service, multi-condition regimes, and sibling roles, and compact durable lessons by topic into `knowledge_base/` (merging or retiring superseded entries rather than append-only logging) before calling `submit_supervision_turn(action='promote_candidate', ...)` for independent `Checker` verification.

## Boundaries and Exceptions

When evolving a workflow purely from attached `--reference` postmortems or cold-start authoring without authorized live cluster execution, verify the candidate via `preflight_workflow_directory` and trace-driven flow walkthroughs, clearly documenting in `record.md` which behaviors were verified deterministically offline versus live before submitting `promote_candidate` to `Checker`.

## Examples and References

Upgrading `explorer/exploration.j2`, `validate_exploration_submission`, and `knowledge_base/` in an `InferenceWorkflow` candidate qualifies for `hot_switch`, preserving two in-flight GPU benchmarks without interruption while ensuring the very next `Explorer` round adopts the new fast-probe contract immediately.
