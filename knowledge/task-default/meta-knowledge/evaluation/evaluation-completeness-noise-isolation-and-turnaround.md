<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Enforce Complete Workload Parity, Isolate Host Noise, and Cut Non-Timed Turnaround

Trustworthy, high-velocity experimentation requires protecting measurement truth while removing non-measurement waiting time. Require full workload completion against baseline `#0` so truncated runs never masquerade as improvements, handle shared-host variance without stalling parallel progress, and compress non-timed startup, compile, load, and warmup overhead alongside offline analysis on saved artifacts.

## Motivation

Three recurring evaluation pitfalls routinely mislead or stall multi-hour research runs. First, when a heavy tail request, batch, or solver trajectory hits a timeout or runtime error and aborts early, surviving shorter items finish with artificially low tail latency and inflated throughput, corrupting `best_value` through survivorship bias if recorded as `valid`. Second, on shared multi-tenant servers where external workloads run for hours alongside parallel internal slots, ambient contention on runtime-sensitive benchmarks can shift absolute timings by 10-30%, either retiring a genuinely faster branch as a false regression or stalling exploration if workers wait idly for an empty machine. Third, teams often treat a slow evaluation wrapper (where half of every run goes to cold setup, redundant compilation, or untimed warmup) as fixed boilerplate while running full hardware suites for parameter checks that saved artifacts could answer offline in seconds.

Observable warning signs show up clearly in experiment reports and session telemetry:
- Completed request, sample, or token counts drop below `#0`, or a run finishes right on a timeout cap with sudden tail-latency "improvements."
- Untouched baseline stages swing noticeably across hosts or time windows on runtime-sensitive benchmarks.
- `experiment_duration_seconds` is two to three times longer than the active measurement window itself, leaving `Explorer` branches queued behind non-timed startup waits.

## Principles and Judgment

1. Baseline, strongest-node, and ceiling comparison with non-truncated completion: judge every measurement against `#0` baseline (invariants and non-truncated completion), the strongest node per metric, and theoretical bounds. Record `status="valid"` only when the canonical workload completes with zero fatal errors or timeout cancellations, `status="reference"` for intentional fast screens, and `status="failed"` (`value: null`) for truncated or errored canonical runs.
2. Matching noise handling to task properties and shared/parallel execution: tasks scored purely on accuracy, count, error, or quality are unaffected by host speed and need zero timing rituals. On runtime-sensitive benchmarks over shared servers, never pause parallel slots or wait idly for external jobs to exit: check load-invariant deterministic work observables plus untouched-stage sentinels, and confirm close relative gains under matched ambient load conditions (banking verified matched-load wins that sit below an older unloaded absolute record as `adopted_conditions=[]` stepping stones so child branches continue advancing).
3. Offline estimation plus non-timed turnaround ownership: saved per-sample outputs and traces from `#0` and early nodes allow fast analytical checks before full runs, while `Experimenter` owns streamlining non-timed setup, persistent caching, loading, and warmup inside `shared/` without altering declared evaluation rules.

## Practice

1. Audit raw completion parity before reporting: inspect raw evaluator outputs (`artifacts/*.json` or logs) on every run to confirm zero fatal errors and full request/sample/token parity against `#0`, clearing any previously distorted non-`#0` records via `invalidate_measurements`.
2. Measure and compress non-timed overhead in `shared/experiment_runbook.md`: separate `setup + build/JIT + load + warmup` from `timed_window`, reuse native virtualenvs, persistent compiler/asset caches, and warm services with explicit state resets between conditions, and run independent slots in parallel across isolated free units.
3. Attribute shared-host shifts without idle waiting: record host load and untouched-stage sentinels alongside runtime-sensitive benchmarks; when ambient load depresses absolute throughput, compare candidate and baseline under the same current load window proportional to startup cost rather than stalling for an empty host or discarding a real improvement.

## Boundaries and Exceptions

Never shorten declared measurement windows, allow cold compilation to spill into timed windows, or relax quality checks in the name of turnaround speed. Likewise, do not use offline replay to claim final gains on effects governed by live hardware execution or numerical precision; use offline checks to prune bad options fast, then confirm survivors on full `valid` runs.

## Examples and References

During a 300-second serving benchmark with a 330-second drain cap, a batch-2 decode slowdown pushed one 26k-token request past `330s`; cancelling that tail request dropped total generated tokens from `76k` to `48k` while making P95 interactivity look better on surviving short requests, so checking token parity caught the survivorship bias immediately. On the same shared cluster, checking an untouched stage sentinel (`8,320` vs `6,680 tok/s`) showed that an apparent `-20%` drop came from external host contention rather than the candidate edit, allowing a quick matched-load relative check instead of falsely retiring the branch or waiting hours for an idle server.
