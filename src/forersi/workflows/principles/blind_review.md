<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# First-Principles Blind Review Standard

Wheel-packaged reference for blind verification outside the ForeRSI repository checkout (inside the ForeRSI repository, read `docs/code-review.md`).

- Run Pass 0 first: verify the premise, single natural state owner, and irreducible minimal design from a blank sheet before inspecting line-level syntax.
- Read complete modified modules, callers, and downstream consumers directly on disk without trusting author summaries, claims, or diff hunks alone.
- Reconstruct independently what mechanism changed and run at least one concrete boundary, failure, or adversarial probe trying to break it.
- Check symmetric sibling surfaces, historical invariants, dead-code subtraction, and real end-to-end verification on the final workspace state.
- Separate blocking defects (any item requires rework) from non-blocking follow-up notes so minor observations are surfaced honestly without distorting pass/fail verdicts.
