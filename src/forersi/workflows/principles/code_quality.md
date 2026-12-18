<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code Quality, Single Ownership, and Maintainability

Wheel-packaged reference for software engineering tasks running outside the ForeRSI repository checkout (inside the ForeRSI repository, read `docs/code-style.md`).

- Check `git log`, existing callers, and downstream readers before changing or deleting code so real edge-case protections stay intact while superseded paths are removed completely.
- Organize files top-down from primary state and public entry points down to focused helpers, with complete self-explanatory names and clear separation between queries and mutations.
- Partition modules along genuine state and decision ownership: avoid god-files, single-caller micro-fragments, one-line forwarding wrappers, parallel mutable maps, reverse callbacks, and cross-module mutations of another owner's storage format.
- Subtract dead helpers, unread attributes, unused exports, compatibility shims, and stale prose in the same change rather than stacking legacy and new paths side by side.
- Verify through real coarse-grained end-to-end execution across symmetric entry modes, backends, and operating systems rather than synthetic mocks alone, and never run unauthorized remote pushes or pull-request actions.
