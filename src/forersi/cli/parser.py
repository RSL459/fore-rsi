# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Parse `forersi` command-line arguments into a validated `Config` instance."""

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, cast

from forersi.cli.validation import validate_config
from forersi.config import Config

__all__ = [
    "parse_args",
    "try_fast_parse_args",
]

SessionActionLiteral = Literal["run", "resume", "check", "list", "stop", "delete"]
SESSION_ACTIONS: frozenset[str] = frozenset({"run", "resume", "check", "list", "stop", "delete"})


def parse_args(args: Sequence[str] | None = None) -> Config:
    """Parse CLI tokens, handle `--help` / `--version`, and return a validated `Config`.

    Called by `forersi.main.main`.
    Exits with status 0 for `--help` or `--version`, and status 2 for invalid flag combinations.
    """
    arguments = coalesce_repeated_option(
        list(args) if args is not None else sys.argv[1:],
        "--reference",
    )
    arguments = coalesce_repeated_option(arguments, "--skill")
    arguments = coalesce_repeated_option(arguments, "--knowledge")
    if arguments == ["--version"]:
        print(f"forersi {version('forersi')}")
        raise SystemExit(0)
    if (fast_options := try_fast_parse_args(arguments)) is not None:
        validate_config(fast_options, arguments)
        return fast_options

    import tyro

    import forersi.config as config_module

    config_module.Positional = tyro.conf.Positional  # type: ignore[attr-defined]
    config_module.arg = tyro.conf.arg  # type: ignore[attr-defined]

    @dataclass
    class CommandLineOptions:
        """Top-level Tyro CLI schema wrapping `--version` alongside `Config`."""

        # Show the installed ForeRSI version and exit.
        version: Annotated[bool, tyro.conf.arg(help_behavior_hint="")] = False
        options: Annotated[Config, tyro.conf.arg(name="")] = field(default_factory=Config)

    command_line = tyro.cli(
        CommandLineOptions,
        prog="forersi",
        description="Run agent teams with feedback-driven workflows.",
        args=arguments,
        config=(tyro.conf.DisallowNone, tyro.conf.FlagCreatePairsOff),
    )
    if command_line.version:
        print(f"forersi {version('forersi')}")
        raise SystemExit(0)

    validate_config(command_line.options, arguments)
    return command_line.options


def try_fast_parse_args(arguments: list[str]) -> Config | None:
    """Parse common session-management invocations without importing `tyro` (~75 ms).

    Handles zero-flag and basic `--session` / `--output-dir` / `--cache-dir` / `--timeout` /
    `--budget` invocations for `forersi`, `forersi list`, `forersi resume`, `forersi check`,
    `forersi stop`, and `forersi delete`, returning `None` whenever unfamiliar flags, `--help`,
    or workflow overrides require full Tyro parsing.
    """
    config = Config()
    action_seen = False
    idx = 0
    limit = len(arguments)
    while idx < limit:
        token = arguments[idx]
        if not token.startswith("-"):
            if action_seen or token not in SESSION_ACTIONS:
                return None
            config.session_action = cast(SessionActionLiteral, token)
            action_seen = True
            idx += 1
            continue
        option, has_eq, inline_value = token.partition("=")
        normalized = option.replace("_", "-")
        if normalized == "--detach" and not has_eq:
            config.detach = True
            idx += 1
            continue
        if normalized == "--static-only" and not has_eq:
            config.static_only = True
            idx += 1
            continue
        if normalized == "--allow-risk" and not has_eq:
            config.allow_risk = True
            idx += 1
            continue
        if normalized not in (
            "--session",
            "--ssh",
            "--workflow",
            "--output-dir",
            "--cache-dir",
            "--timeout",
            "--budget",
        ):
            return None
        if has_eq:
            if not inline_value:
                return None
            value = inline_value
            idx += 1
        else:
            if idx + 1 >= limit or arguments[idx + 1].startswith("-"):
                return None
            value = arguments[idx + 1]
            idx += 2
        if normalized == "--session":
            config.session = value
        elif normalized == "--ssh":
            config.ssh = value
        elif normalized == "--workflow":
            config.workflow.workflow_name = value
        elif normalized == "--output-dir":
            config.output_dir = Path(value)
        elif normalized == "--cache-dir":
            config.cache_dir = Path(value)
        elif normalized == "--timeout":
            try:
                config.timeout = float(value)
            except ValueError:
                return None
        else:
            try:
                config.budget = float(value)
            except ValueError:
                return None
    return config


def coalesce_repeated_option(arguments: list[str], option_name: str) -> list[str]:
    """Merge repeated multi-value `option_name` occurrences so both `--reference a b` and `--reference a --reference b` work."""
    passthrough_cutoff = arguments.index("--") if "--" in arguments else len(arguments)
    if any(token in ("-h", "--help") for token in arguments[:passthrough_cutoff]):
        return arguments
    normalized_target = option_name.replace("_", "-")
    groups: list[tuple[int, int, list[str]]] = []
    index = 0
    limit = len(arguments)
    while index < limit:
        token = arguments[index]
        if token == "--":
            break
        option, separator, inline_value = token.partition("=")
        start = index
        index += 1
        if option.replace("_", "-") != normalized_target:
            continue
        if separator:
            values = [inline_value]
        else:
            while index < limit and not arguments[index].startswith("-"):
                index += 1
            values = arguments[start + 1 : index]
        if not any(part.strip() for value in values for part in value.split(",")):
            target_noun = "session name" if normalized_target == "--reference" else "value"
            print(f"forersi: {option_name} requires at least one {target_noun}.", file=sys.stderr)
            raise SystemExit(2)
        groups.append((start, index, values))

    if len(groups) <= 1:
        return arguments

    merged_values = [value for _, _, values in groups for value in values]
    first_start = groups[0][0]
    span_by_start = {start: end for start, end, _ in groups}
    result: list[str] = []
    cursor = 0
    while cursor < limit:
        if cursor in span_by_start:
            if cursor == first_start:
                result.append(f"{option_name}={','.join(merged_values)}")
            cursor = span_by_start[cursor]
        else:
            result.append(arguments[cursor])
            cursor += 1
    return result
