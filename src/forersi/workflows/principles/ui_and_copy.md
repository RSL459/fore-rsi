<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Visual Craft, UI Ergonomics, and Natural Human Copy

This reference governs user-facing interfaces, reports, documentation, and site deliverables across ForeRSI and software/UI tasks.

## Plain, Natural Copy Readable in 10 Seconds

- Use direct, everyday sentences that a newcomer grasps on first reading without explaining internal implementation mechanics.
- Eliminate defensive micro-print, redundant parenthetical hints, duplicate titles or banners, internal IDs or hashes on user screens, and Q&A diary narration in standalone docs.
- Avoid formatting crutches in prose: no `**` bold emphasis walls in repository Markdown docs, no chained middle dots (`·` at most between two compact peer stats), no decorative arrows, no em-dash or `--` prose breaks, and no insider buzzwords (`实验` instead of `实测`).
- Keep AI node titles short (`6-16` Chinese characters or `3-8` English words with Arabic digits) and causal summaries to `1-2` plain sentences.
- Keep paired English `*.md` and Simplified Chinese `*_zh.md` pages synchronized with natural idiomatic phrasing in each language.

## Visual Hierarchy and Real-Screenshot Verification

- Encode visual state once per scope, lock conditional action column widths against layout shift, and keep `:hover`/`:focus` states theme-matched without contrast flashes.
- Surface global quota, auth, or pause alerts with co-located one-click recovery without duplicating banners across nested panes.
- For web UI, landing pages, or visual products, benchmark against real flagship screenshots captured in a live browser and inspect rendered desktop, split, and mobile screenshots directly via file inspection; never rely on HTTP 200 or text summaries as visual proof.
