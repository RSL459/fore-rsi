# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Validate CLI subcommand and option combinations before session execution."""

import math
import sys
from collections.abc import Sequence
from pathlib import Path

from forersi.config import Config

NEW_SESSION_ONLY_OPTIONS = frozenset(
    {
        "--task",
        "--harness",
        "--reference",
    }
)

RESUME_OVERRIDE_OPTIONS = frozenset(
    {
        "--workflow",
        "--skill",
        "--knowledge",
        "--cache-dir",
        "--model",
        "--effort",
        "--max-attempts",
        "--elastic-slots",
        "--no-elastic-slots",
        "--auto-resume-on-quota-reset",
        "--no-auto-resume-on-quota-reset",
    }
)

CHECK_REJECTED_OPTIONS = frozenset(
    {
        "--session",
        "--ssh",
        "--max-attempts",
        "--elastic-slots",
        "--no-elastic-slots",
        "--auto-resume-on-quota-reset",
        "--no-auto-resume-on-quota-reset",
    }
)

RUN_ONLY_OPTIONS = NEW_SESSION_ONLY_OPTIONS | RESUME_OVERRIDE_OPTIONS

__all__ = [
    "RESUME_OVERRIDE_OPTIONS",
    "supplied_option_names",
    "validate_config",
]


def validate_config(config: Config, arguments: Sequence[str]) -> None:
    """Validate cross-option constraints on `config`, exiting with status 2 on usage errors.

    Called by `forersi.cli.parser.parse_args`. Preserves `session_action = None` when the
    positional command is omitted so `main` can reopen an existing session when re-running its
    matching launch command while rejecting conflicting `--workflow` / `--task` / `--harness` flags.
    """
    supplied_options = supplied_option_names(arguments)
    run_options = supplied_options & RUN_ONLY_OPTIONS
    new_only_options = supplied_options & NEW_SESSION_ONLY_OPTIONS

    # Stage 1: check subcommand vs flag compatibility and session name syntax.
    if "--static-only" in supplied_options and config.session_action != "check":
        print("forersi: --static-only is only valid with 'forersi check'.", file=sys.stderr)
        raise SystemExit(2)
    if (
        "--allow-risk" in supplied_options or config.allow_risk
    ) and config.session_action != "check":
        print("forersi: --allow-risk is only valid with 'forersi check'.", file=sys.stderr)
        raise SystemExit(2)
    if (
        "--timeout" in supplied_options or config.timeout is not None
    ) and config.session_action != "check":
        print("forersi: --timeout is only valid with 'forersi check'.", file=sys.stderr)
        raise SystemExit(2)
    if config.timeout is not None and (not math.isfinite(config.timeout) or config.timeout <= 0):
        print("forersi: --timeout must be a positive number of seconds.", file=sys.stderr)
        raise SystemExit(2)
    if (
        "--budget" in supplied_options or config.budget is not None
    ) and config.session_action != "check":
        print("forersi: --budget is only valid with 'forersi check'.", file=sys.stderr)
        raise SystemExit(2)
    if config.budget is not None and (not math.isfinite(config.budget) or config.budget <= 0):
        print("forersi: --budget must be a positive USD amount.", file=sys.stderr)
        raise SystemExit(2)
    if config.session_action == "check":
        rejected_check = sorted(
            (supplied_options & CHECK_REJECTED_OPTIONS)
            | ({"--session"} if config.session is not None else set())
            | ({"--ssh"} if config.ssh is not None else set())
        )
        if rejected_check:
            options_list = ", ".join(rejected_check)
            print(f"forersi: check does not accept {options_list}.", file=sys.stderr)
            raise SystemExit(2)
    if config.session_action == "resume" and new_only_options:
        options_list = ", ".join(sorted(new_only_options))
        print(f"forersi: resume does not accept {options_list}.", file=sys.stderr)
        raise SystemExit(2)
    if config.session_action not in (None, "run", "resume", "check") and (
        run_options or "--detach" in supplied_options
    ):
        rejected = sorted(run_options | ({"--detach"} & supplied_options))
        options_list = ", ".join(rejected)
        print(f"forersi: {config.session_action} does not accept {options_list}.", file=sys.stderr)
        raise SystemExit(2)

    if config.session_action == "list" and config.session is not None:
        print("forersi: list does not accept --session.", file=sys.stderr)
        raise SystemExit(2)

    if config.session_action in {"stop", "delete"} and config.session is None:
        target_hint = "NAME" if config.ssh is not None else "NAME | DIR"
        print(
            f"forersi: {config.session_action} requires --session {target_hint}.", file=sys.stderr
        )
        raise SystemExit(2)

    if config.ssh is not None:
        cleaned_ssh = config.ssh.strip()
        if not cleaned_ssh or cleaned_ssh.startswith("-"):
            print("forersi: --ssh requires a valid host target.", file=sys.stderr)
            raise SystemExit(2)
        config.ssh = cleaned_ssh
        if config.session_action in {"run", "delete"}:
            print(
                f"forersi: {config.session_action} does not accept --ssh.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if run_options:
            options_list = ", ".join(sorted(run_options))
            print(f"forersi: --ssh does not accept {options_list}.", file=sys.stderr)
            raise SystemExit(2)
        if config.detach and config.session_action != "resume":
            print("forersi: --ssh only accepts --detach with 'resume'.", file=sys.stderr)
            raise SystemExit(2)
        if config.session is not None:
            # Lazy import to keep `--help`/`--version` CLI startup lightweight.
            from forersi.workflow_runtimes.session_location import (
                is_valid_terminal_session_name,
            )

            trimmed_remote_session = config.session.strip().rstrip("/\\")
            if (
                trimmed_remote_session in {"", ".", ".."}
                or Path(trimmed_remote_session).name != trimmed_remote_session
                or not is_valid_terminal_session_name(trimmed_remote_session)
            ):
                print(
                    "forersi: --session with --ssh must be a valid single remote session name "
                    "(1-64 ASCII letters, numbers, '.', '_', or '-').",
                    file=sys.stderr,
                )
                raise SystemExit(2)
            config.session = trimmed_remote_session

    if config.ssh is None and config.session is not None:
        # Lazy import to keep `--help`/`--version` CLI startup lightweight.
        from forersi.workflow_runtimes.session_location import is_valid_terminal_session_name

        cleaned_session = config.session.strip()
        if not cleaned_session:
            print("forersi: --session cannot be empty.", file=sys.stderr)
            raise SystemExit(2)
        expanded_session = Path(cleaned_session).expanduser()
        leaf_session_name = expanded_session.resolve().name
        if not leaf_session_name:
            print(
                f"forersi: Invalid --session path: {config.session!r}.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        is_explicit_session_path = (
            "/" in cleaned_session
            or "\\" in cleaned_session
            or cleaned_session in {".", ".."}
            or expanded_session.is_absolute()
        )
        if not is_explicit_session_path and not is_valid_terminal_session_name(cleaned_session):
            print(
                f"forersi: Session name {cleaned_session!r} may only contain ASCII letters, "
                "numbers, '.', '_', and '-' (1-64 characters, excluding 'help').",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if (
            is_explicit_session_path
            and config.session_action in (None, "run", "resume")
            and not is_valid_terminal_session_name(leaf_session_name)
        ):
            print(
                f"forersi: Directory name {leaf_session_name!r} is not a valid ForeRSI session name "
                "(use 1-64 ASCII letters, numbers, '.', '_', or '-', excluding 'help'; "
                f"rename {expanded_session} first).",
                file=sys.stderr,
            )
            raise SystemExit(2)
        config.session = cleaned_session

    if config.workflow.references:
        # Lazy imports to keep CLI startup fast when `--reference` is not supplied.
        from forersi.sessions.manager import read_session_bindings
        from forersi.utils.paths import resolve_project_path
        from forersi.workflow_runtimes.session_portability import inspect_cli_session_target

        bindings = read_session_bindings()
        explicit_output_dir = "--output-dir" in supplied_options
        resolved_output_dir = resolve_project_path(config.output_dir)
        target_inspected = None
        if config.session_action != "check":
            try:
                target_inspected = inspect_cli_session_target(
                    config.session,
                    resolved_output_dir,
                    bindings=bindings,
                    explicit_output_dir=explicit_output_dir,
                    allow_new_directory=config.session_action in (None, "run"),
                )
            except (OSError, ValueError) as error:
                print(f"forersi: {error}", file=sys.stderr)
                raise SystemExit(2) from None
        for reference_name in config.workflow.references:
            cleaned_reference = reference_name.strip()
            if not cleaned_reference or not Path(cleaned_reference).expanduser().resolve().name:
                print(
                    f"forersi: Invalid --reference session target {reference_name!r}.",
                    file=sys.stderr,
                )
                raise SystemExit(2)
            try:
                inspected_reference = inspect_cli_session_target(
                    cleaned_reference,
                    resolved_output_dir,
                    bindings=bindings,
                    explicit_output_dir=explicit_output_dir,
                    allow_new_directory=False,
                    bind_storage=False,
                    allow_bound_fallback=True,
                )
            except (OSError, ValueError) as error:
                print(f"forersi: {error}", file=sys.stderr)
                raise SystemExit(2) from None
            if (
                target_inspected is not None
                and inspected_reference.session_directory == target_inspected.session_directory
            ):
                print(
                    f"forersi: --reference cannot point to the current session {reference_name!r}.",
                    file=sys.stderr,
                )
                raise SystemExit(2)

    # Stage 2: verify task file existence and pluggable workflow / harness names early.
    if config.workflow.task is not None:
        # Lazy import to keep `--help`/`--version` CLI startup lightweight.
        from forersi.workflow_runtimes.starter_tasks import (
            available_builtin_task_names,
            resolve_task_path,
        )

        resolved_task = resolve_task_path(config.workflow.task)
        if resolved_task is None:
            builtin_names = available_builtin_task_names()
            builtin_hint = (
                f" (built-in starter tasks: {', '.join(builtin_names)})" if builtin_names else ""
            )
            print(
                f"forersi: Task file not found: {config.workflow.task}{builtin_hint}",
                file=sys.stderr,
            )
            raise SystemExit(2)
        config.workflow.task = resolved_task

    if "--workflow" in supplied_options:
        # Lazy import to avoid scanning workflow plugins during fast CLI parsing.
        from forersi.workflow_runtimes.loader import (
            canonicalize_workflow_spec,
            validate_workflow_spec,
        )

        try:
            config.workflow.workflow_name = canonicalize_workflow_spec(
                config.workflow.workflow_name
            )
            validate_workflow_spec(config.workflow.workflow_name)
        except ValueError as error:
            print(f"forersi: {error}", file=sys.stderr)
            raise SystemExit(2) from None

    if config.workflow.skills:
        # Lazy import to keep `--help`/`--version` CLI startup lightweight when `--skill` is omitted.
        from forersi.workflow_runtimes.skills import resolve_skill_specs

        try:
            resolved_skills = resolve_skill_specs(
                config.workflow.skills,
                working_directory=Path.cwd(),
            )
            config.workflow.skills = tuple(str(skill.source_directory) for skill in resolved_skills)
        except (OSError, ValueError) as error:
            print(f"forersi: {error}", file=sys.stderr)
            raise SystemExit(2) from None

    if config.workflow.knowledge_bases:
        # Lazy import to keep `--help`/`--version` CLI startup lightweight when `--knowledge` is omitted.
        from forersi.workflow_runtimes.knowledge import resolve_knowledge_base_specs

        try:
            resolved_kbs = resolve_knowledge_base_specs(
                config.workflow.knowledge_bases,
                working_directory=Path.cwd(),
            )
            config.workflow.knowledge_bases = tuple(str(kb.source_directory) for kb in resolved_kbs)
        except (OSError, ValueError) as error:
            print(f"forersi: {error}", file=sys.stderr)
            raise SystemExit(2) from None

    if config.workflow.harness is not None:
        # Lazy import to keep CLI validation lightweight when `--harness` is omitted.
        from forersi.agent_runtimes import canonical_harness_name

        try:
            canonical_harness_name(config.workflow.harness)
        except ValueError as error:
            print(f"forersi: {error}", file=sys.stderr)
            raise SystemExit(2) from None


def supplied_option_names(arguments: Sequence[str]) -> set[str]:
    """Return normalized `--flag` names supplied in `arguments` before `--`."""
    names: set[str] = set()
    for argument in arguments:
        if argument == "--":
            break
        if argument.startswith("-"):
            names.add(argument.partition("=")[0].replace("_", "-"))
    return names
