<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge`

`SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge`) distills upstream repositories, full-text papers, and empirical findings from prior sessions into deduplicated, topic-indexed `knowledge_base/` articles verified by blind review. `Curator` works through focused thematic batches in isolated workspaces while merging overlapping notes and pruning stale entries, and a fresh `Checker` verifies primary-source grounding before syncing approved batches.

Run `sidecar-knowledge` standalone offline (with `--reference` to consolidate past runs, or without `--reference` for literature and repository curation), or invoke it from any workflow via `self.run_subworkflow("sidecar-knowledge", ...)`.

## Launch and subworkflow invocation

Consolidate empirical findings and primary sources from a saved session:

```bash
forersi --session inference-kb \
  --workflow sidecar-knowledge \
  --reference sglang-round1
```

Call from a parent workflow to curate a specific node or topic under `<session>/subworkflows/sidecar-knowledge/`:

```python
result = await self.run_subworkflow(
    "sidecar-knowledge",
    task="Distill verified optimization mechanisms from this run into knowledge_base/.",
    node_id="3",
)
```

When invoked via `run_subworkflow`, the parent session binds automatically as the read-only reference target and token spend rolls up into the parent report.

## Inputs and outputs

- Inputs: A curation goal (`--task` or Coordinator chat), optional `--reference` sessions (`explorations/lineage.sqlite3`, candidate workspaces, raw `artifacts/`, and transcripts), an optional `source_knowledge` baseline (accepting a built-in workflow name, a 5-tier knowledge package name from `local/knowledge/` or `knowledge/`, or an explicit directory path), and an optional `sync_target_dir` when authorized to write back to an external workflow, knowledge package, or repository tree.
- Knowledge tree output: Validated `knowledge_base/knowledge/` (domain mechanisms) and `knowledge_base/meta-knowledge/` (research, evaluation, and engineering methodology) articles with synchronized `index.md` links inside the session directory and any approved `sync_target_dir`.
- Review ledger: Batch progression tracked in `explorations/lineage.sqlite3`, `report.md`, and `Checker` audit notes.

## Operating boundaries

- Offline curation design: `sidecar-knowledge` runs offline or on demand rather than inside the critical exploration loop (breakthrough notes during live task runs are proposed by `Explorer` and co-verified by `Checker` on node promotion).
- Blind-review and anti-bloat discipline: `Curator` sees live consecutive unsettled batch turns alongside net article and `+added / -removed` line deltas relative to the latest `mature` tree so consolidation stays subtractive, while `Checker` runs isolated from team-messaging channels with only neutral batch scope metadata and objective on-disk file diffs.
- Primary-source grounding: Every article must be verified against unpacked full papers, cloned upstream code, or raw `--reference` `artifacts/` rather than derived `report.md` or `record.md` summaries, and negative findings must stay scoped strictly to tested representations and assumptions.
