<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Knowledge Packages

English | [简体中文](README_zh.md)

ForeRSI stores reusable read-only knowledge packages under `knowledge/` and Git-ignored `local/knowledge/`. Passing `--knowledge` snapshots mounted packages into `<session>/runtime/knowledge/`. Each session writes its own newly promoted findings to `<output-dir>/<session>/knowledge_base/` instead, so reusable inputs and per-run outputs stay separate. Any directory containing `knowledge/index.md` or `meta-knowledge/index.md` counts as a leaf knowledge package, and packages can live under nested category folders of any depth.

## Public and private knowledge locations

ForeRSI searches five locations in priority order when resolving `--knowledge`, `BaseWorkflow.knowledge_bases`, or `Coordinator` `submit_task` requests:

1. Explicit filesystem directory path (`./my-kb` or `/abs/path/to/my-kb`)
2. Workspace or repository private packages under `local/knowledge/` (ignored by Git, overriding same-named public or built-in packages)
3. Workspace or repository public packages under `knowledge/`
4. User-level private packages under `~/.config/forersi/knowledge/` (or `%APPDATA%\forersi\knowledge` on Windows)
5. Packaged built-in knowledge packages bundled with ForeRSI under `knowledge/` (installed into `share/forersi/knowledge/`)

## Knowledge package layout

Each leaf knowledge package follows the two-branch five-section Markdown layout validated by `validate_knowledge_tree`:

```text
local/knowledge/
└── hardware/
    └── sm90-serving/
        ├── knowledge/
        │   ├── index.md
        │   └── kernels/
        │       └── wgmma-register-bounds.md
        └── meta-knowledge/
            ├── index.md
            └── evaluation/
                └── steady-state-trace-gates.md
```

Domain `knowledge/` articles use the five level-2 sections `Motivation`, `Principles and Analysis`, `Method`, `Results and Boundaries`, and `References` (or their Chinese equivalents), while process `meta-knowledge/` articles use `Motivation`, `Principles and Judgment`, `Practice`, `Boundaries and Exceptions`, and `Examples and References`.

## Mount knowledge packages via CLI, workflow class, or seat allocation

Mount knowledge packages from the command line with repeatable `--knowledge` flags, declare defaults on a `BaseWorkflow` subclass via `knowledge_bases = ("my-kb", "task-default")`, or let the Coordinator mount discoverable packages dynamically through `submit_task(extra_knowledge_bases=[...])` and shard subsets across `Explorer` or `Experimenter` seats via `AgentAllocation.knowledge_bases`:

```bash
forersi --session sglang-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput.md \
  --knowledge sm90-serving
```

```bash
forersi --session custom-run \
  --workflow task-default \
  --knowledge hardware \
  --knowledge ./project-kb
```

Active sessions snapshot mounted packages into `<session>/runtime/knowledge/<slug>/` alongside `manifest.json`, and `--reference` continuations inherit snapshotted knowledge packages automatically so detached hosts, `forersi resume`, `--ssh` mirrors, relocated directories, `Work progress`, and `report.md` stay self-contained. When `AgentAllocation.knowledge_bases` is omitted or empty, a working seat sees all session-mounted knowledge indexes; listing specific package names restricts that seat's built-in index view to only those assigned packages plus the session's shared writable `<session>/knowledge_base/` (blind `Checker` reviews stay unmounted).

## Built-in knowledge packages

ForeRSI ships four built-in knowledge packages under `knowledge/`, mounted automatically by their matching workflows and available to `sidecar-knowledge` via `--source` / `source_knowledge`:

| Package | Mounted by default on | Focus |
| --- | --- | --- |
| `task-default` | `task-default`, `task-inference` | Primary-source code and literature search, fast capability probes, hypothesis selection, evaluation fidelity, and session knowledge distillation |
| `task-inference` | `task-inference` | LLM and multimodal serving Roofline bounds, attention/MoE/quantization kernels, live multi-rank hot-rebinding, KV/prefix scheduling, speculative decoding, and multi-node collectives |
| `rsi-default` | `rsi-default` | Primary trajectory diagnosis, delta-only workflow package contracts, live `.workflow-switch` vs relaunch boundaries, and autonomous deliverable craft |
| `forersi-maintain` | `forersi-maintain` | Infrastructure-layer root-cause routing, single-owner deep-module refactoring, and clean-room repository verification |
