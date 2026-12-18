#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-command local verification and repo-hygiene script for ForeRSI (shared by SKILL.md and `--workflow forersi-maintain`).

Usage:
    uv run --no-sync python scripts/verify_local.py                  # full pre-commit + wheel + twine + isolated E2E
    uv run --no-sync python scripts/verify_local.py --skip-wheel-e2e # pre-commit only (fast check)
    uv run --no-sync python scripts/verify_local.py --hygiene-only   # pre-commit repo hygiene hook
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS  # noqa: E402
from forersi.workflow_runtimes.hygiene import (  # noqa: E402
    check_workflow_hygiene,
    find_stray_build_artifacts,
    has_excluded_directory,
)

MAX_AGENTS_MD_BYTES = 23_500
SPDX_MARKER = "SPDX-License-Identifier: Apache-2.0"


def check_repo_hygiene(root_directory: Path) -> list[str]:
    """Run workflow-neutral hygiene plus ForeRSI-repo mechanical checks (SPDX, AGENTS.md size, EN/ZH pairs)."""
    resolved_root = root_directory.expanduser().resolve()
    violations: list[str] = []

    python_and_template_targets = [
        target for rel in ("src/forersi", "scripts") if (target := (resolved_root / rel)).exists()
    ]
    hygiene_report = check_workflow_hygiene(
        resolved_root,
        target_paths=python_and_template_targets,
        knowledge_source="builtin",
    )
    violations.extend(hygiene_report.violations)

    agents_guide = resolved_root / "AGENTS.md"
    if agents_guide.is_file():
        agents_bytes = agents_guide.stat().st_size
        if agents_bytes > MAX_AGENTS_MD_BYTES:
            violations.append(
                f"`AGENTS.md` is {agents_bytes} bytes (>{MAX_AGENTS_MD_BYTES}-byte harness "
                "Turn-1 rule-injection limit); keep deep standards in linked `docs/` files."
            )

    violations.extend(check_spdx_headers(resolved_root))
    violations.extend(check_bilingual_counterparts(resolved_root))
    return violations


def check_spdx_headers(resolved_root: Path) -> list[str]:
    """Verify Apache-2.0 SPDX headers on ForeRSI-owned Python, Rust, and documentation files."""
    violations: list[str] = []
    scan_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("src/forersi", (".py",)),
        ("scripts", (".py",)),
        ("docs", (".md",)),
        ("src/forersi/workflows/principles", (".md",)),
        ("terminal/src/client/shell/sidebar_fore_rsi", (".rs",)),
    )
    for rel_dir, suffixes in scan_specs:
        base_dir = resolved_root / rel_dir
        if not base_dir.is_dir():
            continue
        for file_path in sorted(base_dir.rglob("*")):
            if (
                not file_path.is_file()
                or file_path.suffix not in suffixes
                or file_path.name.endswith(".local.md")
                or has_excluded_directory(file_path, relative_to=resolved_root)
            ):
                continue
            rel_path = file_path.relative_to(resolved_root).as_posix()
            if "/vendor/" in f"/{rel_path}" or rel_path.startswith("terminal/vendor/"):
                continue
            try:
                head = "\n".join(file_path.read_text(encoding="utf-8").splitlines()[:8])
            except (OSError, UnicodeDecodeError):
                continue
            if SPDX_MARKER not in head:
                violations.append(f"`{rel_path}` is missing `{SPDX_MARKER}` header.")
    return violations


def check_bilingual_counterparts(resolved_root: Path) -> list[str]:
    """Verify every tracked `docs/*.md` or `tasks/**/*.md` file has its `_zh.md` / `.md` pair."""
    violations: list[str] = []
    for rel_dir in ("docs", "tasks"):
        base_dir = resolved_root / rel_dir
        if not base_dir.is_dir():
            continue
        for md_file in sorted(base_dir.rglob("*.md")):
            if not md_file.is_file() or md_file.name.endswith(".local.md"):
                continue
            rel_path = md_file.relative_to(resolved_root).as_posix()
            if rel_path.startswith("tasks/local/") or has_excluded_directory(
                md_file, relative_to=resolved_root
            ):
                continue
            if md_file.name.endswith("_zh.md"):
                counterpart = md_file.with_name(f"{md_file.name.removesuffix('_zh.md')}.md")
            else:
                counterpart = md_file.with_name(f"{md_file.stem}_zh.md")
            if not counterpart.is_file():
                rel_counterpart = counterpart.relative_to(resolved_root).as_posix()
                violations.append(
                    f"`{rel_path}` is missing its bilingual counterpart `{rel_counterpart}`."
                )
    return list(dict.fromkeys(violations))


def cleanup_temporary_build_dirs(repository_root: Path) -> None:
    """Remove transient `dist/`, `build/`, `_site/`, and `*.egg-info` directories."""
    for folder_name in ("dist", "build", "_site"):
        target = repository_root / folder_name
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    for egg_dir in (
        *repository_root.glob("*.egg-info"),
        *(repository_root / "src").glob("*.egg-info"),
    ):
        if egg_dir.exists():
            shutil.rmtree(egg_dir, ignore_errors=True)


def run_step(label: str, command: Sequence[str], *, cwd: Path) -> bool:
    """Run one verification command streaming output directly to stdout/stderr."""
    sys.stdout.write(f"\n==> [{label}] {' '.join(command)}\n")
    sys.stdout.flush()
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if completed.returncode != 0:
        sys.stderr.write(f"FAILED [{label}] (exit code {completed.returncode})\n")
        return False
    return True


def run_full_local_verification(repository_root: Path, *, skip_wheel_e2e: bool = False) -> int:
    """Run `pre-commit --all-files`, clean-room wheel build + `twine check`, and isolated E2E."""
    resolved_root = repository_root.expanduser().resolve()
    if not run_step(
        "pre-commit",
        ("uvx", "pre-commit", "run", "--all-files", "--show-diff-on-failure"),
        cwd=resolved_root,
    ):
        return 1

    if not skip_wheel_e2e:
        with tempfile.TemporaryDirectory(prefix="forersi-wheel-verify-") as wheel_out_dir:
            dist_dir = Path(wheel_out_dir).resolve()
            try:
                if not run_step(
                    "wheel-build",
                    ("uv", "build", "--wheel", "--out-dir", str(dist_dir)),
                    cwd=resolved_root,
                ):
                    return 1
                wheels = sorted(dist_dir.glob("*.whl"))
                if not wheels:
                    sys.stderr.write("FAILED [wheel-build] no .whl produced\n")
                    return 1
                if not run_step(
                    "twine-check",
                    ("uvx", "twine", "check", "--strict", *(str(w) for w in wheels)),
                    cwd=resolved_root,
                ):
                    return 1
                if not run_step(
                    "verify-e2e",
                    (
                        "uv",
                        "run",
                        "--isolated",
                        "--no-project",
                        "--reinstall-package",
                        "forersi",
                        "--python",
                        "3.13",
                        "--with",
                        str(wheels[0].resolve()),
                        "python",
                        "-P",
                        str((resolved_root / "scripts" / "verify_e2e.py").resolve()),
                    ),
                    cwd=Path(tempfile.gettempdir()),
                ):
                    return 1
            finally:
                cleanup_temporary_build_dirs(resolved_root)

    stray = find_stray_build_artifacts(resolved_root)
    if stray:
        sys.stderr.write(f"FAILED [clean-tree] leftover build artifacts: {stray}\n")
        return 1
    sys.stdout.write("\nAll local verification checks passed.\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run repo hygiene or full local verification."""
    parser = argparse.ArgumentParser(
        prog="verify_local",
        description="Run ForeRSI repo hygiene or full local verification (pre-commit + wheel + E2E).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: enclosing ForeRSI repo).",
    )
    parser.add_argument(
        "--hygiene-only",
        action="store_true",
        help="Run only exact repo hygiene checks (used by pre-commit).",
    )
    parser.add_argument(
        "--skip-wheel-e2e",
        action="store_true",
        help="Run pre-commit checks without rebuilding the wheel or running isolated verify_e2e.py.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.hygiene_only:
        violations = check_repo_hygiene(args.root)
        if violations:
            sys.stderr.write(f"Repo hygiene failed ({len(violations)} violation(s)):\n")
            for violation in violations[:40]:
                sys.stderr.write(f"  - {violation}\n")
            return 1
        sys.stdout.write("Repo hygiene checks passed.\n")
        return 0
    return run_full_local_verification(args.root, skip_wheel_e2e=args.skip_wheel_e2e)


if __name__ == "__main__":
    raise SystemExit(main())
