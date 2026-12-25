<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Drive Human-Facing Deliverables, Visual Presentation, and Recovery Loops as Primary Product Owner

Autonomous workflow and repository evolution succeeds only when technical gains and human-facing experience advance to the same bar without waiting for piecemeal operator nudges. Alongside primary-transcript causal diagnosis and blank-slate module architecture, inspect every human-facing deliverable, visual artifact, user interface, failure-recovery flow, and storage footprint firsthand from the end user's perspective, sweeping symmetric lifecycle states in one pass.

## Motivation

Evaluating sessions or codebases purely through internal JSON counters, exit codes, or numeric metric tables leaves glaring gaps that otherwise require repeated human intervention. Inner and outer loops that never open their own generated reports, visual figures, interactive panes, task templates, or recovery dialogs routinely ship cluttered internal ID/schema dumps, lifeless static plots where animated trajectories would communicate breakthroughs immediately, broken sibling states across `attach`/`standby`/`resume` or narrow viewports, opaque quota or sign-in pauses with no recovery path, and unchecked scratch/build bloat that exhausts local SSD space mid-run.

Observable warning signs appear whenever primary product ownership is missing:
- Reports, node titles, `knowledge_base/` entries, or UI screens repeat internal identifiers, contradictory prompt slogans, or dense walls of text instead of concise plain-language takeaways.
- Visual deliverables settle for bare static snapshots or misaligned layouts rather than crisp high-DPI vector/animated direct outputs that reveal progression, causality, or state transitions at a glance.
- Fixes land on only one happy path while leaving sibling modes (`resume`, `standby`, dormant panes, alternate axes, multi-harness quota exhaustion, or non-GPU host terminals) inconsistent or deadlocked.
- Transient debug builds, uncleaned scratch trees, or full physical checkouts steadily erode `disk_free_gib` until sessions stall.

## Principles and Judgment

1. Firsthand end-user audit alongside primary-record diagnosis: use raw transcripts, code, and artifacts to diagnose *why* behavior happened, and open rendered deliverables (`report.md`, `report_assets/`, `frontier_brief.md`, `knowledge_base/`, live UI/CLI/web surfaces) directly to judge *what the user actually experiences*.
2. Subtractive copy and kinetic visual craft: strip redundant chrome, internal enum/ID noise, and defensive boilerplate so status, breakthroughs, and next actions read naturally in seconds. Where figures, charts, or system views communicate progression or multi-stage flow, favor direct-output vector and animated formats (with clean static fallback frames) that highlight key inflections cleanly.
3. Full-symmetry global sweeps over incremental patches: whenever resolving a bug or upgrading a flow, step back to zero, trace the owning abstraction, and update every symmetric state (`run`, `attach`, `standby`, `resume`; active and dormant views; horizontal and vertical controls; all producers, consumers, and docs) in one clean cut, re-auditing globally until zero inconsistencies remain.
4. Zero-deadlock failure recovery and joint resource economy: ensure adverse boundaries (quota exhaustion, expired credentials, budget caps, input jitter, scarce disk) surface plain human diagnostics and zero-LLM recovery paths, while guarding tokens, compute hours, and local SSD headroom (`disk_free_gib`) via event-driven wakeups, fast pre-screens, and copy-on-write / deduplicated storage.

## Practice

1. Inspect rendered outputs and operational boundaries directly on every milestone review:
   - Open `report_path`, `report_assets_directory`, `frontier_brief_path`, `knowledge_base_directory`, and any task-produced UI, CLI, or visual assets to verify layout balance, typography, animation smoothness, and plain-language clarity.
   - Check `disk_free_gib`, `usage.by_harness`, and pause/recovery states across active and managed sessions so storage leaks or single-harness quota bottlenecks are resolved proactively.
2. Elevate deliverable quality and symmetric coverage inside owning modules:
   - Fix structural UX, visualization, quota-failover, or storage gaps in their single owning code or workflow modules rather than appending cautionary prompt checklists, and bank verified architectural or UX/tooling foundations into `mature` (`adopted_conditions=[]`) promptly so subsequent branches build on them.
3. Verify end to end before promotion:
   - Render real data and click/walk through symmetric states and viewport widths (plus static and animated asset decoders) in Bash or headless harnesses before submitting `promote_candidate` or `finish`.

## Boundaries and Exceptions

Pure headless kernel or mathematical sub-problems without custom UI surfaces still produce human-read `report.md` narratives, node titles, `record.md` analyses, `shared/` CLIs, and `knowledge_base/` entries; apply subtractive readability, honest attribution, and clean disk hygiene to those deliverables without inventing unrelated UI scaffolding outside the task's scope.

## Examples and References

During multi-session evolution of ForeRSI and its task workflows, shifting from narrow metric-pipe monitoring to primary owner audits surfaced and closed five high-leverage gaps in one cohesive pass: replacing static progress plots with dual direct-output animated `.svg` and `.png` (APNG with full poster fallback) templates, exposing unmistakable quota-exhaustion diagnostics paired with a zero-LLM multi-harness budget and model failover modal, smoothing passive mouse hover and CJK width alignment on CPU-rendered host terminals, converting checkouts to copy-on-write worktrees with lean debug symbol profiles to protect SSD headroom, and unifying `mature` stepping-stone contracts coherently across `Explorer`, `Checker`, `Watchdog`, and `Supervisor`.
