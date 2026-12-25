<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Security Policy

## Supported Versions

Security fixes land on `main` and ship in the next release on the active `0.1.x` line.

| Version | Supported |
| --- | --- |
| `main` / `0.1.x` | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Do not open a public GitHub issue, discussion, or pull request for security vulnerabilities.

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/shiweijiezero/fore-rsi/security/advisories/new) with:

- The affected component (CLI, workflow runtime, agent harness adapter, `--ssh` mirroring, built-in terminal server, or workflow package) and a clear description of the flaw.
- Minimal reproduction steps or a proof of concept.
- Expected impact and any suggested fix if known.

Maintainers aim to acknowledge private reports within 3 business days and coordinate a fix and disclosure timeline with the reporter once validated.

## Operational Security Boundaries

ForeRSI coordinates local coding agent CLIs (`pi`, `codex`, `claude`, `agy`) that read files, edit workspaces, and run shell commands for real evaluations. Keep these boundaries in mind:

- Treat untrusted `--task` files and third-party `--workflow` directories or Python modules as executable code, and inspect them before running on hosts with sensitive data or credentials.
- Keep API keys, tokens, private SSH keys, and secrets out of task files, checked-in repositories, and session directories you plan to share or copy across machines.
- When using `--ssh`, connect only to trusted hosts and inspect remote session outputs before running copied scripts locally.
- ForeRSI creates session directories and atomic metadata files with owner-only permissions (`0700` / `0600`) where supported and keeps loopback MCP and IPC tokens out of process `argv`. It does not scan or scrub secrets written into agent workspaces, Git commits, or external CLI stores.
- Repository workflows running under `pull_request_target` read configuration from `main` via the GitHub API and never check out or execute untrusted fork pull request code.
