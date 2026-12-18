<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Documentation

English | [简体中文](README_zh.md)

Use the guides below to install ForeRSI, run and steer agent teams, look up command-line flags, or build custom workflows.

| Guide | Purpose |
| --- | --- |
| [Quick Start](../README.md#quick-start) | Install `forersi`, launch your first task, detach from the workspace, and stop or delete a session |
| [User Guide](guide.md) | Author effective tasks, configure `pi`, `codex`, `claude`, and `agy` backends, steer a running team through the Coordinator, and inspect `Work progress` and `report.md` |
| [CLI Reference](cli.md) | Command synopsis, `list` state tables, session, workflow, and logging options, exit codes, and session directory layout |
| [Custom Workflows](workflows.md) | Implement and register custom RSI workflows, agent roles, scheduling subflows, and MCP tools |
| [Example Tasks](../tasks/README.md) | Runnable tasks covering Kaggle House Prices tabular modeling, SGLang GPU inference optimization, and RSI workflow evolution |
| [Contributing](../CONTRIBUTING.md) | Editable source installation, pre-commit checks, distribution builds, and pull request workflow |
| [Code and Documentation Style](code-style.md) | Package boundaries, core-logic-first ordering, function docstrings, ASCII workflow diagrams, and documentation rules |
| [Code and PR Review](code-review.md) | First-principles Pass 0 scope check and four-pass self-review and pull request review workflow |
| [Architecture Decisions](architecture-decisions.md) | Living ledger explaining why key ForeRSI mechanisms exist and which past regressions they prevent |
| [Testing, CI, and CD](ci-cd.md) | End-to-end session verification (`verify_e2e.py`), single-job CI check, and multi-platform wheel/sdist CD pipeline |
