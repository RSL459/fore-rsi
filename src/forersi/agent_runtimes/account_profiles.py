# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Local multi-subscription profile snapshots (`0o600`) and fast account-identity readers.

Backends divide into two credential storage models:
- File-backed credentials (`codex` via `$CODEX_HOME/auth.json`, `pi` via `$PI_CODING_AGENT_DIR/auth.json`):
  multiple subscriptions can be snapshotted into `<user_state_dir>/account_profiles/<harness>/` and
  swapped in 1 click without re-running browser OAuth flows.
- System-keyring credentials (`antigravity`, `claude`): the OS Keychain holds one active OAuth token
  per OS user account, switched in place via the CLI's native interactive login flow.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.installation import find_installed_cli
from forersi.config import user_state_dir
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

__all__ = [
    "AUTH_PROBE_CACHE_FILENAME",
    "FILE_PROFILE_HARNESSES",
    "PI_AMBIENT_KEY_ENV_VARS",
    "LocalHarnessAccountSnapshot",
    "SavedAccountProfile",
    "account_key",
    "activate_account_profile",
    "active_credential_file",
    "auto_snapshot_current_profile",
    "claude_account_path",
    "delete_account_profile",
    "find_pi_cli",
    "has_local_pi_credentials",
    "inspect_local_harness_account",
    "list_account_profiles",
    "profile_config",
    "read_agy_account_email",
    "read_codex_account_email",
    "read_json_dict",
    "read_pi_provider_summary",
    "save_current_account_profile",
]

AUTH_PROBE_CACHE_FILENAME = "auth_probe_cache.json"
FILE_PROFILE_HARNESSES: frozenset[str] = frozenset({"codex", "pi"})
PI_AMBIENT_KEY_ENV_VARS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "MOONSHOT_API_KEY",
)
SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._@-]+")
EMAIL_TOKEN_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AGY_CLI_OAUTH_EMAIL_RE = re.compile(
    r"(?:applyAuthResult:\s*email=|authenticated successfully as\s+)"
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)


@dataclass(frozen=True, slots=True)
class SavedAccountProfile:
    """Metadata for one saved local subscription snapshot."""

    harness: str
    profile_id: str
    label: str
    saved_at: float
    is_active: bool = False


@dataclass(frozen=True, slots=True)
class LocalHarnessAccountSnapshot:
    """Fast local CLI installation and credential state for one agent backend."""

    harness: str
    cli_installed: bool
    signed_in: bool
    has_oauth: bool
    has_api_key: bool
    identity: str


def inspect_local_harness_account(
    harness_key: str,
    *,
    home: Path | None = None,
) -> LocalHarnessAccountSnapshot:
    """Inspect local CLI binary and credential files in `<3ms` without spawning subprocesses."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    resolved_home = home or Path.home()
    state_directory = user_state_dir()

    if normalized_harness == "antigravity":
        from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

        installed = (
            AntigravityAgentRuntime.default_installed_path()
            if home is None
            else home / ".local" / "bin" / ("agy.cmd" if os.name == "nt" else "agy")
        )
        executable = find_installed_cli("agy", installed)
        agy_email = read_agy_account_email(resolved_home)
        agy_stamp = read_json_dict(state_directory / "agy_headless_auth.json")
        probe_cache = read_json_dict(state_directory / AUTH_PROBE_CACHE_FILENAME)
        has_stamp_ok = any(
            isinstance(entry, Mapping) and entry.get("status") == "ok"
            for entry in agy_stamp.values()
        )
        has_unauthenticated = any(
            isinstance(entry, Mapping) and entry.get("status") == "unauthenticated"
            for entry in agy_stamp.values()
        )
        has_cache_ok = any(str(cache_key).startswith("agy:") for cache_key in probe_cache)
        has_cli_state = bool(agy_email) or any(
            path.is_file() for path in agy_state_files(resolved_home)
        )
        has_oauth = (has_stamp_ok or has_cache_ok or has_cli_state) and not has_unauthenticated
        has_api_key = bool(
            os.environ.get("AGY_ADC_AUTH", "").lower() == "true" or os.environ.get("GEMINI_API_KEY")
        )
        cli_installed = executable is not None
        signed_in = cli_installed and (has_oauth or has_api_key)
        return LocalHarnessAccountSnapshot(
            harness=normalized_harness,
            cli_installed=cli_installed,
            signed_in=signed_in,
            has_oauth=has_oauth,
            has_api_key=has_api_key,
            identity=agy_email if has_oauth else "",
        )

    if normalized_harness == "codex":
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        executable = (
            CodexAgentRuntime.find_executable()
            if home is None or os.environ.get("CODEX_INSTALL_DIR")
            else find_installed_cli(
                "codex", home / ".local" / "bin" / ("codex.exe" if os.name == "nt" else "codex")
            )
        )
        codex_home = Path(os.environ.get("CODEX_HOME") or (resolved_home / ".codex")).expanduser()
        auth_data = read_json_dict(codex_home / "auth.json")
        auth_mode = str(auth_data.get("auth_mode") or "").strip().lower()
        tokens = auth_data.get("tokens")
        has_oauth = auth_mode == "chatgpt" or (isinstance(tokens, Mapping) and bool(tokens))
        has_api_key = bool(auth_data.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        return LocalHarnessAccountSnapshot(
            harness=normalized_harness,
            cli_installed=executable is not None,
            signed_in=has_oauth or has_api_key,
            has_oauth=has_oauth,
            has_api_key=has_api_key,
            identity=read_codex_account_email(auth_data) if has_oauth else "",
        )

    if normalized_harness == "claude":
        executable = find_installed_cli(
            "claude",
            resolved_home / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
        )
        oauth_account = read_claude_oauth_account(resolved_home)
        has_oauth = any(
            str(oauth_account.get(key) or "").strip() for key in ("accountUuid", "emailAddress")
        )
        has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
        email_address = str(oauth_account.get("emailAddress") or "").strip()
        return LocalHarnessAccountSnapshot(
            harness=normalized_harness,
            cli_installed=executable is not None,
            signed_in=has_oauth or has_api_key,
            has_oauth=has_oauth,
            has_api_key=has_api_key,
            identity=email_address,
        )

    executable = find_pi_cli(resolved_home)
    cli_installed = executable is not None
    has_credentials = has_local_pi_credentials({}, home=resolved_home)
    providers_summary = read_pi_provider_summary(resolved_home)
    has_api_key = any(os.environ.get(name, "").strip() for name in PI_AMBIENT_KEY_ENV_VARS)
    signed_in = cli_installed and has_credentials
    return LocalHarnessAccountSnapshot(
        harness="pi",
        cli_installed=cli_installed,
        signed_in=signed_in,
        has_oauth=bool(providers_summary),
        has_api_key=has_api_key,
        identity=providers_summary if signed_in else "",
    )


def list_account_profiles(
    harness_key: str,
    *,
    home: Path | None = None,
) -> tuple[SavedAccountProfile, ...]:
    """List saved subscription snapshots for `harness_key`, marking whichever matches disk as active."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    if normalized_harness not in FILE_PROFILE_HARNESSES:
        return ()
    profile_directory = profiles_directory(normalized_harness)
    if not profile_directory.is_dir():
        return ()
    credential_file = active_credential_file(normalized_harness, home=home)
    active_normalized = ""
    if credential_file is not None and credential_file.is_file():
        with suppress(OSError, UnicodeError):
            active_normalized = normalize_canonical_json(
                credential_file.read_text(encoding="utf-8")
            )

    profiles: list[SavedAccountProfile] = []
    for entry_path in sorted(profile_directory.glob("*.profile.json")):
        try:
            wrapper = json.loads(entry_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(wrapper, Mapping):
            continue
        profile_id = str(
            wrapper.get("profile_id") or entry_path.stem.removesuffix(".profile")
        ).strip()
        label = str(wrapper.get("label") or profile_id).strip()
        saved_at = float(wrapper.get("saved_at") or 0.0)
        credential_payload = wrapper.get("credentials")
        credential_normalized = (
            json.dumps(credential_payload, sort_keys=True, separators=(",", ":"))
            if credential_payload is not None
            else ""
        )
        is_active = bool(
            active_normalized
            and credential_normalized
            and active_normalized == credential_normalized
        )
        profiles.append(
            SavedAccountProfile(
                harness=normalized_harness,
                profile_id=profile_id,
                label=label,
                saved_at=saved_at,
                is_active=is_active,
            )
        )
    return tuple(profiles)


def save_current_account_profile(
    harness_key: str,
    *,
    custom_label: str | None = None,
    home: Path | None = None,
) -> SavedAccountProfile | None:
    """Snapshot the currently signed-in `auth.json` for `harness_key` under `0o600` permissions.

    Snapshot flow:
        read `active_credential_file(harness_key)`
          --> reuse matching `is_active` profile when `custom_label` is omitted
          --> infer human label + collision-free `<slug>[-N].profile.json`
          --> `write_private_text` (`0o600`) under `<user_state_dir>/account_profiles/<harness>/`
    """
    normalized_harness = normalize_budget_harness_key(harness_key)
    if normalized_harness not in FILE_PROFILE_HARNESSES:
        return None
    credential_file = active_credential_file(normalized_harness, home=home)
    if credential_file is None or not credential_file.is_file():
        return None
    try:
        raw_text = credential_file.read_text(encoding="utf-8")
        credentials = json.loads(raw_text)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(credentials, Mapping) or not credentials:
        return None

    existing_profiles = list_account_profiles(normalized_harness, home=home)
    for existing_profile in existing_profiles:
        if existing_profile.is_active and not custom_label:
            return existing_profile

    inferred_label = (custom_label or "").strip() or infer_profile_label(
        normalized_harness, raw_text
    )
    if not inferred_label or inferred_label in ("account", "chatgpt"):
        inferred_label = f"acct-{len(existing_profiles) + 1}"
    slug_base = (
        SAFE_SLUG_RE.sub("-", inferred_label.lower()).strip("-")
        or f"acct-{len(existing_profiles) + 1}"
    )
    profile_directory = profiles_directory(normalized_harness)
    profile_directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    profile_id = slug_base
    target_path = profile_directory / f"{profile_id}.profile.json"
    if target_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            existing_wrapper = json.loads(target_path.read_text(encoding="utf-8"))
            existing_credentials = (
                existing_wrapper.get("credentials")
                if isinstance(existing_wrapper, Mapping)
                else None
            )
            if existing_credentials is not None and normalize_canonical_json(
                json.dumps(existing_credentials)
            ) != normalize_canonical_json(raw_text):
                suffix = 2
                while (profile_directory / f"{slug_base}-{suffix}.profile.json").is_file():
                    suffix += 1
                profile_id = f"{slug_base}-{suffix}"
                target_path = profile_directory / f"{profile_id}.profile.json"

    saved_timestamp = time.time()
    wrapper = {
        "harness": normalized_harness,
        "profile_id": profile_id,
        "label": inferred_label,
        "saved_at": saved_timestamp,
        "credentials": credentials,
    }
    write_private_text(target_path, json.dumps(wrapper, indent=2, ensure_ascii=False) + "\n")
    return SavedAccountProfile(
        harness=normalized_harness,
        profile_id=profile_id,
        label=inferred_label,
        saved_at=saved_timestamp,
        is_active=True,
    )


def activate_account_profile(
    harness_key: str,
    profile_id: str,
    *,
    home: Path | None = None,
) -> bool:
    """Atomically swap `profile_id`'s credentials into `auth.json` and invalidate auth probe caches.

    Activation flow:
        `auto_snapshot_current_profile` (preserving current login for 1-click return)
          --> validate `<profile_id>.profile.json`
          --> `write_private_text` (`0o600`) into `active_credential_file` + clear `auth_probe_cache`
    """
    normalized_harness = normalize_budget_harness_key(harness_key)
    if normalized_harness not in FILE_PROFILE_HARNESSES:
        return False
    auto_snapshot_current_profile(normalized_harness, home=home)
    source_path = profiles_directory(normalized_harness) / f"{profile_id}.profile.json"
    credential_file = active_credential_file(normalized_harness, home=home)
    if credential_file is None or not source_path.is_file():
        return False
    try:
        wrapper = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(wrapper, Mapping) or not isinstance(wrapper.get("credentials"), Mapping):
        return False
    credential_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        credential_file,
        json.dumps(wrapper["credentials"], indent=2, ensure_ascii=False) + "\n",
    )
    with suppress(OSError):
        (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)
    return True


def delete_account_profile(harness_key: str, profile_id: str) -> bool:
    """Remove a saved subscription snapshot from `<user_state_dir>/account_profiles/<harness>/`."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    target_path = profiles_directory(normalized_harness) / f"{profile_id}.profile.json"
    if not target_path.is_file():
        return False
    with suppress(OSError):
        target_path.unlink(missing_ok=True)
    return True


def auto_snapshot_current_profile(harness_key: str, *, home: Path | None = None) -> None:
    """Record the active credential snapshot when identifiable so switching back is 1 click."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    if normalized_harness not in FILE_PROFILE_HARNESSES:
        return
    credential_file = active_credential_file(normalized_harness, home=home)
    if credential_file is None or not credential_file.is_file():
        return
    with suppress(OSError, UnicodeError):
        raw_text = credential_file.read_text(encoding="utf-8")
        if infer_profile_label(normalized_harness, raw_text):
            save_current_account_profile(normalized_harness, home=home)


def active_credential_file(harness_key: str, *, home: Path | None = None) -> Path | None:
    """Return the active JSON credential file path for file-backed harnesses, or `None`."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    resolved_home = home or Path.home()
    if normalized_harness == "codex":
        codex_home = Path(os.environ.get("CODEX_HOME") or (resolved_home / ".codex")).expanduser()
        return codex_home / "auth.json"
    if normalized_harness == "pi":
        pi_directory = Path(
            os.environ.get("PI_CODING_AGENT_DIR") or (resolved_home / ".pi" / "agent")
        ).expanduser()
        return pi_directory / "auth.json"
    return None


def agy_state_files(home: Path) -> tuple[Path, ...]:
    """Return local OAuth state files in preference order."""
    gemini = home / ".gemini"
    return (
        gemini / "jetski-standalone-oauth-token-unified",
        gemini / "antigravity-cli" / "antigravity_state.pbtxt",
        gemini / "antigravity" / "antigravity_state.pbtxt",
    )


def read_agy_account_email(home: Path) -> str:
    """Extract the active Google Antigravity (`agy`) signed-in email in `<1ms` without subprocesses."""
    jetski_path = home / ".gemini" / "jetski-standalone-oauth-token-unified"
    jetski_mtime = -1
    jetski_email = ""
    if jetski_path.is_file():
        with suppress(OSError):
            jetski_mtime = jetski_path.stat().st_mtime_ns
        jetski_data = read_json_dict(jetski_path)
        for key in ("id_token_email", "email", "user_email"):
            email_candidate = str(jetski_data.get(key) or "").strip()
            if "@" in email_candidate:
                jetski_email = email_candidate
                break

    for log_path in collect_agy_cli_logs(home):
        try:
            log_mtime = log_path.stat().st_mtime_ns
            if jetski_email and jetski_mtime > log_mtime:
                return jetski_email
            excerpt = read_log_head_and_tail(log_path)
        except OSError:
            continue
        auth_matches = list(AGY_CLI_OAUTH_EMAIL_RE.finditer(excerpt))
        last_logged_out_position = excerpt.rfind("You are not logged into Antigravity")
        if not auth_matches:
            if last_logged_out_position >= 0:
                return ""
            continue
        last_auth = auth_matches[-1]
        if last_logged_out_position > last_auth.end():
            return ""
        return last_auth.group(1)

    if jetski_email:
        return jetski_email
    for state_pbtxt in agy_state_files(home)[1:]:
        if not state_pbtxt.is_file():
            continue
        try:
            raw_state = state_pbtxt.read_text(encoding="utf-8", errors="ignore")[:16384]
        except OSError:
            continue
        if (email_match := EMAIL_TOKEN_RE.search(raw_state)) is not None:
            return email_match.group(0)
    return ""


def claude_account_path(home: Path) -> Path:
    """Keep reads and sign-out on the same profile, including Claude's default home file."""
    override = os.environ.get("CLAUDE_CONFIG_DIR")
    if override:
        profile = Path(override).expanduser()
        path = profile / ".claude.json"
        if path.is_file() or profile.resolve() != (home / ".claude").resolve():
            return path
    return home / ".claude.json"


def read_claude_oauth_account(home: Path | None = None) -> dict[str, object]:
    """Read the OAuth account from the active Claude Code profile."""
    account = read_json_dict(claude_account_path(home or Path.home())).get("oauthAccount")
    return account if isinstance(account, dict) else {}


def claude_uses_gateway() -> bool:
    """Avoid calling /usage through a launcher, API helper or cloud backend."""
    profile = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude").expanduser()
    settings = profile_config(profile / "settings.json")
    if settings is None or any(
        settings.get(name) for name in ("apiKeyHelper", "awsAuthRefresh", "gcpAuthRefresh")
    ):
        return True
    configured = settings.get("env", {})
    if not isinstance(configured, dict):
        return True
    for env in (os.environ, configured):
        for name in (
            "FORERSI_CLAUDE_EXECUTABLE",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "ANTHROPIC_OAUTH_TOKEN",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
        ):
            if str(env.get(name) or "").strip():
                return True
        for name in (
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
            "CLAUDE_CODE_USE_FOUNDRY",
        ):
            if str(env.get(name) or "").strip().lower() not in ("", "0", "false", "no", "off"):
                return True
    return False


def account_key(harness: str) -> str:
    """Invalidate cached observations when the native login or active account changes."""
    snapshot = inspect_local_harness_account(harness)
    if not snapshot.cli_installed or not snapshot.has_oauth:
        return ""
    if harness == "codex":
        path = active_credential_file("codex")
        tokens = read_json_dict(path).get("tokens") if path else None
        if not isinstance(tokens, dict):
            return ""
        workspace = tokens.get("account_id")
        access = tokens.get("access_token")
        if not isinstance(access, str) or not access.strip():
            return ""
        identity = json.dumps([workspace, access])
    elif harness == "claude":
        if claude_uses_gateway():
            return ""
        account = read_claude_oauth_account()
        user = str(account.get("accountUuid") or account.get("emailAddress") or "").strip()
        if not user:
            return ""
        identity = json.dumps([account.get("organizationUuid"), user])
    elif harness == "antigravity":
        identity = snapshot.identity.strip()
        if not identity:
            # Some OAuth installations expose local state but never print an email.
            for path in agy_state_files(Path.home()):
                if path.is_file():
                    return sha256(path.read_bytes()).hexdigest()
            return ""
    else:
        return ""
    return sha256(identity.encode()).hexdigest()


def read_codex_account_email(auth_data: Mapping[str, object]) -> str:
    """Decode optional `email` claim from `~/.codex/auth.json` OAuth `id_token` JWT payload."""
    tokens = auth_data.get("tokens")
    if not isinstance(tokens, Mapping):
        return ""
    id_token = str(tokens.get("id_token") or "").strip()
    token_parts = id_token.split(".")
    if len(token_parts) < 2:
        return ""
    padded_payload = token_parts[1] + ("=" * (-len(token_parts[1]) % 4))
    try:
        claims = json.loads(base64.urlsafe_b64decode(padded_payload).decode("utf-8"))
    except (ValueError, UnicodeError):
        return ""
    if isinstance(claims, Mapping):
        email = str(claims.get("email") or "").strip()
        if "@" in email:
            return email
    return ""


def find_pi_cli(home: Path) -> Path | None:
    """Check for Pi without reading its credential files."""
    credentials = active_credential_file("pi", home=home)
    if credentials is None:
        return None
    return find_installed_cli(
        "pi", credentials.parent / "bin" / ("pi.cmd" if os.name == "nt" else "pi")
    )


def read_pi_provider_summary(home: Path | None = None) -> str:
    """Return comma-separated provider names configured in Pi's `auth.json` without reading secrets."""
    credential_path = active_credential_file("pi", home=home)
    if credential_path is None or not credential_path.is_file():
        return ""
    parsed = read_json_dict(credential_path)
    providers = [
        str(provider_name).strip()
        for provider_name, provider_value in parsed.items()
        if str(provider_name).strip() and bool(provider_value)
    ]
    return ", ".join(providers[:3])


def has_local_pi_credentials(
    environment: Mapping[str, str],
    *,
    home: Path | None = None,
) -> bool:
    """Return `True` when Pi's `auth.json` or standard provider env vars already hold credentials."""
    merged_environment = os.environ | dict(environment)
    if any(merged_environment.get(name, "").strip() for name in PI_AMBIENT_KEY_ENV_VARS):
        return True
    override = merged_environment.get("PI_CODING_AGENT_DIR")
    resolved_home = home or Path.home()
    profile_directory = (
        Path(override).expanduser().absolute() if override else resolved_home / ".pi" / "agent"
    )
    auth_file = profile_directory / "auth.json"
    parsed = read_json_dict(auth_file)
    return any(
        (isinstance(value, str) and bool(value.strip()))
        or (isinstance(value, dict) and any(bool(item) for item in value.values()))
        for value in parsed.values()
    )


def profile_config(path: Path) -> dict[str, Any] | None:
    """Only an absent profile file permits defaults. Unreadable overrides disable active queries."""
    try:
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None if path.is_symlink() else {}
    except (OSError, ValueError, RecursionError):
        return None
    return profile if isinstance(profile, dict) else None


def read_json_dict(path: Path) -> dict[str, object]:
    """Read `path` as a JSON object, returning `{}` when absent or malformed."""
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def profiles_directory(harness_key: str) -> Path:
    """Return `<user_state_dir>/account_profiles/<harness>` (`0o700`)."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    return user_state_dir() / "account_profiles" / normalized_harness


def extract_codex_identity(payload: Mapping[str, object]) -> str:
    """Extract account email or auth mode label from a Codex `auth.json` dictionary."""
    if email := read_codex_account_email(payload):
        return email
    if payload.get("OPENAI_API_KEY"):
        return "api-key"
    auth_mode = str(payload.get("auth_mode") or "").strip()
    return auth_mode or "account"


def infer_profile_label(harness_key: str, raw_text: str) -> str:
    """Infer a concise human label (email or provider summary) from `auth.json` text."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, Mapping) or not parsed:
        return ""
    if normalized_harness == "codex":
        return extract_codex_identity(parsed)
    if normalized_harness == "pi":
        providers = [
            str(provider_name).strip()
            for provider_name, provider_value in parsed.items()
            if str(provider_name).strip() and bool(provider_value)
        ]
        return "+".join(providers[:2]) if providers else ""
    return ""


def normalize_canonical_json(raw_text: str) -> str:
    """Return deterministic compact JSON for equality checks between active and saved profiles."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text.strip()
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"))


def read_log_head_and_tail(
    log_path: Path,
    *,
    head_bytes: int = 32768,
    tail_bytes: int = 65536,
) -> str:
    """Read both startup header and recent tail slices so startup auth lines survive large logs."""
    with log_path.open("rb") as file_handle:
        file_handle.seek(0, os.SEEK_END)
        file_size = file_handle.tell()
        if file_size <= head_bytes + tail_bytes:
            file_handle.seek(0, os.SEEK_SET)
            return file_handle.read().decode("utf-8", errors="ignore")
        file_handle.seek(0, os.SEEK_SET)
        header_chunk = file_handle.read(head_bytes).decode("utf-8", errors="ignore")
        file_handle.seek(max(head_bytes, file_size - tail_bytes), os.SEEK_SET)
        tail_chunk = file_handle.read().decode("utf-8", errors="ignore")
        return f"{header_chunk}\n{tail_chunk}"


def collect_agy_cli_logs(home: Path) -> list[Path]:
    """Return the most recent Antigravity CLI log files across `antigravity-cli` and `antigravity`."""
    candidates: list[tuple[int, Path]] = []
    seen_resolved: set[Path] = set()
    for store_name in ("antigravity-cli", "antigravity"):
        store_directory = home / ".gemini" / store_name
        direct_log = store_directory / "cli.log"
        if direct_log.is_file():
            with suppress(OSError):
                resolved_direct = direct_log.resolve()
                seen_resolved.add(resolved_direct)
                candidates.append((direct_log.stat().st_mtime_ns, direct_log))
        rotated_log_directory = store_directory / "log"
        if rotated_log_directory.is_dir():
            with suppress(OSError):
                recent_logs = sorted(
                    (entry for entry in rotated_log_directory.glob("cli-*.log") if entry.is_file()),
                    key=lambda entry: entry.stat().st_mtime_ns,
                    reverse=True,
                )[:3]
                for log_entry in recent_logs:
                    resolved_entry = log_entry.resolve()
                    if resolved_entry not in seen_resolved:
                        seen_resolved.add(resolved_entry)
                        candidates.append((log_entry.stat().st_mtime_ns, log_entry))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return [log_path for _, log_path in candidates[:5]]
