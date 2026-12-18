---
name: forersi-maintain
description: Default interactive maintenance skill for coding agents working directly in the `fore-rsi` repository (`agy`, `codex`, `claude`, `pi`), sharing `scripts/verify_local.py` and standalone topic standards with `--workflow forersi-maintain`. Activate on Turn 1 for ForeRSI code, workflow, prompt, TUI, terminal, CI, doc, or PR tasks (skip inside `outputs/<session>` runs on external tasks).
---

# ForeRSI Repository Maintenance Skill

Work fast, accurately, and steadily as ForeRSI's long-term owner. Batch independent reads, `rg` searches, and disjoint edits in parallel. Interactive coding sessions (`agy` / `codex` / `claude` / `pi` + this skill) and `--workflow forersi-maintain` follow the exact same 4-step workflow and `scripts/verify_local.py` checks so both deliver the same bar.

## Standing References (Read Only What Applies)

- Core architecture and principles: [AGENTS.md](../../../AGENTS.md)
- Code quality, module boundaries, naming, docstrings, bilingual docs: [docs/code-style.md](../../../docs/code-style.md)
- Pass-0 premise check, 4-pass self-review, and PR review workflow: [docs/code-review.md](../../../docs/code-review.md)
- Historical architecture decisions and why past fixes exist: [docs/architecture-decisions.md](../../../docs/architecture-decisions.md)
- UI craft, visual benchmarking, and natural copy: [ui_and_copy.md](../../../src/forersi/workflows/principles/ui_and_copy.md)

## Shared 4-Step Flow (Interactive Skill and `--workflow forersi-maintain`)

1. Read primary history and full modules before designing: read complete owning modules, real callers/readers, `git log -S/-L`, `docs/architecture-decisions.md`, and (when consolidating sessions) raw transcripts, `shared/operator_intent.md`, `shared/decision_ledger.md`, `shared/upstream_graduation.md`, and `artifacts/`. Expand terse prompts across all implied sibling surfaces (`run`/`attach`/`standby`/`resume`, 4 harnesses, 3 OSes, packaging manifests, EN/ZH docs) and compare Route A (upstream simplification), Route B (causal agent autonomy), and Route C (deterministic boundary).
2. Brief pre-edit fresh sanity check on structural edits (`>2` files or touching `workflow_runtimes/`, `workflows/`, `agent_runtimes/`, `sessions/`, `cli/`, `terminal/`, `.j2`, or packaging): pass ONLY the verbatim goal, repo path, relevant principle file paths, and candidate file paths to a fresh read-only subagent for 0 to 3 premise-testing questions before editing (skip on small isolated 1-2 file fixes or read-only PR reviews).
3. Implement, subtract dead code, and verify locally in one cut: edit cleanly (using an isolated Git worktree if the main checkout has unrelated work), read every modified/owning module end to end, run repo-wide `rg` to delete dead helpers, unread attributes, stale `__all__` exports, and retired prose, and run `uv run --no-sync python scripts/verify_local.py` (runs `pre-commit --all-files` across 3 OSes, repo hygiene, clean-room wheel build + `twine check --strict`, isolated `/tmp` `scripts/verify_e2e.py`, and deletes `dist/`, `build/`, `_site/`, `*.egg-info`).
4. Zero-poisoning blind review on structural changes or PR delivery: launch a fresh read-only reviewer passing ONLY the verbatim user request, repo/worktree path, `git_base` (e.g. `origin/main` or starting commit), and relevant principle file paths — zero author rationale, design pitch, or feature checklist. Fix every blocking defect and re-run `scripts/verify_local.py` to green.

## Remote Authorization Boundary

- Never run `git push` or `gh pr` unless explicitly instructed. Use `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`), bracket titles (`[Feat] [Workflows] ...`), and zero `Co-Authored-By` trailers.
