<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Meta-Knowledge Index

## Literature, Upstream Code, and Evidence Search

- [Search Upstream Code, Issues, and Primary Literature Before Reinventing](research/upstream-code-issue-and-literature-search.md): Inspect local commit history, upstream issues, merged and unmerged PR diffs, and primary research literature before designing complex changes from scratch, reconciling external claims against actual target-version code.

## Bottleneck and Hypothesis Attribution

- [Attribute Bottlenecks and Estimate Ceilings Before Modifying Systems or Models](attribution/bottleneck-and-ceiling-attribution.md): Decompose end-to-end cost, error, or loss before proposing changes so effort targets dominant factors rather than low-ceiling micro-tweaks.

## Code Architecture and Plain-Language Clarity

- [Keep Multi-Generation Code Cohesive, Verify Active Execution, and Explain Changes in Plain Words](engineering/cohesive-code-evolution-and-active-path-verification.md): Read full modules and callers, refactor by subtraction without silent fallbacks, reuse parameterized `shared/` probes instead of per-node scratch scripts, confirm active path execution, and write plain-language summaries.

## Experimental Design and Fidelity

- [Screen Hypotheses Progressively Without Double-Boot Overhead or Proxy Drift](evaluation/staged-screening-and-proxy-fidelity.md): Screen ideas with cheap standalone probes and single-boot post-warmup gates that abort losers early while promoting survivors directly into full valid evaluations, verifying that proxy gains hold on the true objective.
- [Enforce Complete Workload Parity, Isolate Host Noise, and Cut Non-Timed Turnaround](evaluation/evaluation-completeness-noise-isolation-and-turnaround.md): Require full workload completion against survivorship bias, separate shared-host contention from code effects, leverage saved primary outputs for offline estimation, and streamline non-timed harness setup and warmup overhead.

## Frontier Convergence and Synthesis

- [Advance Leading Frontier Nodes and Synthesize Orthogonal Gains](convergence/frontier-advancement-and-orthogonal-synthesis.md): Merge compatible proven gains on the strongest compatible mature parent while keeping earlier clean ancestors and `#0` open for distinct representations when a trunk crowds or saturates.

## Knowledge Distillation

- [Distill Verified Findings and Falsified Hypotheses into Reusable Knowledge](learning/distilling-verified-mechanisms-and-process-lessons.md): Turn confirmed mechanisms, diagnosed negative results, and recurring team bottlenecks into self-contained entries while keeping raw guesses in item records.
