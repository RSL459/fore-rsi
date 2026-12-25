<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Search Upstream Code, Issues, and Primary Literature Before Reinventing

Combine local commit history, upstream issue and pull-request diffs, design RFCs, and primary research literature before designing complex optimizations from scratch. Verifying what upstream maintainers and researchers already tried (including merged implementations, reverted attempts, and review critiques) broadens candidate mechanisms while preventing repeated dead ends.

## Motivation

When an agent or researcher encounters a stubborn performance bottleneck, numerical edge case, or algorithmic limitation, relying solely on parametric memory or reading only the file immediately in front of them creates two opposite failure modes. First, branches spend hours hand-crafting fragile workarounds for mechanisms that already exist in an adjacent module, a recent upstream pull request, or a companion library, or rediscover hardware/numerical traps already diagnosed in closed issues. Second, branches cite a paper abstract or merged PR title from memory without inspecting the pinned target version's actual code, assuming a feature is active when the current release restricts it to specific shapes, disables it on the active backend, or reverted part of the change after a subtle regression.

Early warning signs show up in transcripts and proposals: agents propose generic textbook ideas without checking `git log` or upstream trackers for prior attempts; branches hit unexpected fallback paths that a two-minute code search (`rg`) or commit-history lookup (`git log -G`) would have exposed; or teams adopt claims from a preprint without checking OpenReview critiques, author code repositories, or reproduction conditions.

## Principles and Judgment

Treat external and historical sources as a hierarchy of verifiable evidence rather than interchangeable summaries:

1. Target-checkout source code and commit history (`git log -G`, `git show`) establish what actually executes today and why invariants, guards, or fallbacks were introduced.
2. Upstream pull requests, review threads, and closed/unmerged PRs reveal concrete implementation diffs, benchmark commands, reviewer objections, and subtle failure modes that polished documentation omits. A merged PR discussion must still be reconciled against the actual code in the pinned checkout.
3. Primary papers, OpenReview rebuttals, forward/backward citation trails, and artifact-evaluation supplements explain mathematical mechanisms, baseline assumptions, and later reevaluations that expose workload or hardware boundaries.

Match search depth to novelty and bottleneck weight: spend minutes checking local code and history for routine changes, and invest deeper upstream/literature search when tackling a dominant bottleneck (`f >= 20%`), an unfamiliar domain mechanism, or a plateau where straightforward parameter and local-code tweaks have stalled.

## Practice

1. Search local code, tests, benchmarks, and Git history first to understand existing fast paths and past fixes:

```bash
rg -n -i '<mechanism_or_operator>' src python tests benchmarks
git log -G '<symbol_or_pattern>' -p -n 5 -- <path>
```

2. Query upstream repositories across open and closed issues, merged and unmerged PR diffs, and RFC discussions using concrete operator names, error strings, model architectures, and metrics:

```bash
gh issue list --repo <org>/<repo> --state all --search '"<operator>" "<metric_or_symptom>"'
gh pr view <number> --repo <org>/<repo> --comments
gh pr diff <number> --repo <org>/<repo>
```

3. Trace primary literature and independent reproductions when designing algorithmic or systems changes:
   - Search [arXiv](https://arxiv.org/search/advanced) (`cs.DC`, `cs.PF`, `cs.AR`, `cs.LG`), [DBLP](https://dblp.org/), and [Semantic Scholar](https://www.semanticscholar.org/) citation graphs to find foundational mechanisms, subsequent improvements, and contrary reevaluations.
   - Read [OpenReview](https://openreview.net/) public reviews and author responses alongside linked GitHub implementations and conference artifact supplements (`MLSys`, `OSDI`, `SOSP`, `ASPLOS`, `ISCA`, `PPoPP`, `SC`, `NeurIPS`, `ICML`, `ICLR`) to check exact baselines, ablations, and hardware prerequisites.
4. Reconcile external findings with the live target system before proposing edits: check tensor shapes, precision, runtime versions, and call-graph ownership, and record verified non-obvious mechanisms or constraints in `shared/target_profile.md` or your node `record.md` with pinned commit or paper citations (and share urgent findings via team messages) so sibling workgroups do not repeat the same search, attaching a structured `KnowledgeNote` on verified breakthroughs for blind `Checker` co-verification into `<session>/knowledge_base/`.

## Boundaries and Exceptions

Do not let open-ended literature browsing substitute for baseline attribution or decisive focused experiments; once search identifies one or two high-ceiling mechanisms compatible with the target codebase, move promptly to a minimal verification probe. Never copy upstream snippets blindly across mismatched major versions or hardware backends without checking symbol contracts, memory lifetimes, and numerical tolerances in the local checkout.

## Examples and References

Checking upstream PR history before tuning speculative decoding in vLLM immediately surfaces issues such as duplicate BOS token injection (`vLLM PR #25916`) that artificially collapses EAGLE3 acceptance rates in benchmark scripts, saving branches from debugging model weights when chat-template preprocessing was at fault. Likewise, reading both the original disaggregated-inference papers and subsequent workload/interconnect reevaluations prevents teams from deploying cross-node stage separation on PCIe/TCP links where transfer stalls outweigh compute isolation.
