<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Refactor Upstream Mechanisms Instead of Stacking Downstream Prompt Prohibitions

When a Layer-1 workflow exhibits recurring defects, fix the upstream mechanism, ownership boundary, or missing fast capability that produced the behavior rather than appending downstream `DO NOT` prompt walls, post-hoc gates, or rigid heuristic scoring formulas. Cohesive upstream refactoring improves agent reasoning while keeping resident system prompts compact.

## Motivation

The most common failure mode in automated prompt and workflow iteration is reactive patch stacking. After observing an inner agent swallow an exception, hardcode a narrow workaround, or mis-prioritize an experiment queue, a naive meta-agent appends a new paragraph of prohibitions (`CRITICAL RULE 14: NEVER DO X`) or adds a rigid Python dispatch formula to force queue ordering. Over three or four iterations, resident system prompts balloon by thousands of tokens, competing instructions contradict one another, prompt-cache efficiency degrades, and downstream models become timid rule-checkers paralyzed by edge-case checklists while the underlying structural gap remains untouched.

## Principles and Judgment

Every recurring inner-session failure or multi-hour `0`-`mature` stall traces back to one of four upstream causes:
1. Broken evaluation ruler or missing fast ablation loop (grace/timeout cutoffs truncating heavy samples and polluting `"valid"` metrics via survivorship bias, per-node bespoke probe scripts aborting healthy runs, or 3–5 un-ablated changes bundled straight into 20-minute runs without `<2s` offline trace checks and `<60s` standalone component A/B micro-benchmarks);
2. Misaligned role topology, `explorer_quota_cap` vs `Experimenter` concurrency ratio, or conversation reset cadence (for example, 7 parallel `Explorer`s burning most of the budget in cold divergence from `#0` while `Experimenter` slots lag, or premature context resets dropping warm state);
3. Missing monotonic `mature` stepping-stone discipline (allowing `Explorer`s to self-retire or overwrite verified condition-dominant winners instead of banking them into `mature` before layering syntheses);
4. Misplaced responsibility between deterministic Python code and model judgment—including the AST-linter trap, where a meta-workflow piles up sprawling regex/AST workspace scanners on `validate_exploration_submission` (false-positiving on valid language idioms or multi-parent inherited files) instead of fixing ruler parity, component-ablation workflows, canonical harness ownership, and role flow balance.

Apply a strict deletion and outcome test on every candidate workflow edit: judge changes by inner `mature` breakthrough rate and measurement fidelity rather than rule count, and delete superseded prose or ad-hoc checks so `resident_prompt_delta_chars` in `preflight_workflow_directory` stays near zero or negative.

## Practice

1. Abstract concrete inner failures up to their structural mechanism class before editing `prompts/*.j2` or `workflow.py`—never copy a single incident's variable names or narrow trick catalog into resident prompts as universal rules.
2. Consult internal history (`knowledge_base/`, node records, `shared/workflow_profile.md`) and external state of the art (papers and mature open-source tools), trace live upstream callers and downstream consumers (impact analysis), and reuse existing ForeRSI hooks/stores or battle-tested open-source utilities instead of reinventing custom parsers or parallel state machines.
3. Expose deterministic safety and fast pre-screening through clean hooks (`validate_*_submission`, `extra_role_tools`, `effective_team_roles`, `role_conversation_reset_tokens`) while preserving model autonomy over direction invention and `Experimenter` menu self-selection, and consolidate duplicated helpers across sibling modules into one authoritative source.
4. Run `preflight_workflow_directory` (with `replay_session_path` when historical trajectories exist) against `#0` on every candidate to verify `ruff`/`ty` safety, `StrictUndefined` template rendering, `per_role_prompt_deltas`, and `historical_replay` hook compatibility when `save_workflow_candidate` archives `archive/rev-<k>/` + `workspace.patch` ahead of inner deployment and independent `Checker` promotion.

## Boundaries and Exceptions

Concise domain invariants that genuinely apply to every node in a specialized workflow (such as numerical accuracy tolerances or zero-fallback kernel contracts) belong in clean, first-principles prose or `knowledge_base/` entries read on demand. Avoid moving large reference tables into resident `system.j2` templates when indexing them under `knowledge_base/` provides full detail at zero idle prompt cost.

## Examples and References

When inner `Experimenter` turns repeatedly serialize across four independent accelerators, adding prompt exhortations telling `Experimenter` to "work faster" accomplishes nothing; aligning `Experimenter` quota `1:1` with `experiment_resources.units` in `effective_team_roles` and preserving warm-instance menu selection eliminates the idle-hardware bubble structurally in a few lines of code.
