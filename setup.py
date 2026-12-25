# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Build ForeRSI's private terminal as part of its Python distribution."""

import os
import platform
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools_rust import Binding, RustExtension
from setuptools_rust.build import build_rust

REPO_URL = "https://github.com/shiweijiezero/fore-rsi"
RAW_REPO_URL = "https://raw.githubusercontent.com/shiweijiezero/fore-rsi"


class DataDistribution(Distribution):
    """Expose installed data to setuptools' editable-wheel command."""

    def has_data(self) -> bool:
        """Bridge editable_wheel's has_data probe to the standard data-files predicate."""
        return self.has_data_files()


class BuildTerminalData(build_rust):
    """Install the native executable as wheel data, including in editable mode."""

    def install_extension(
        self,
        ext: RustExtension,
        dylib_paths: Sequence[tuple[str, str]],
        build_artifact_dir: Path | None,
    ) -> None:
        """Give Cargo's executable to the standard installer without copying into src."""
        self.distribution.data_files.append(
            (f"libexec/{self.distribution.get_name()}", [path for _, path in dylib_paths])
        )


class PlatformWheel(bdist_wheel):
    """Keep the native platform tag without imposing a CPython ABI on the executable."""

    def get_tag(self) -> tuple[str, str, str]:
        """Return the platform-specific, Python-ABI-independent wheel tag."""
        _, _, wheel_platform = super().get_tag()
        if wheel_platform.endswith("_universal2"):
            # Cargo builds `forersi-terminal` for a single target CPU, never a fat universal2
            # Mach-O binary, even when invoked under a universal2 CPython interpreter.
            cargo_target = os.environ.get("CARGO_BUILD_TARGET", "").lower()
            if cargo_target.startswith("x86_64-"):
                target_arch = "x86_64"
            elif cargo_target.startswith("aarch64-"):
                target_arch = "arm64"
            else:
                host_arch = platform.machine().lower()
                target_arch = "arm64" if host_arch in ("arm64", "aarch64") else host_arch
            if target_arch in ("arm64", "x86_64"):
                wheel_platform = f"{wheel_platform.removesuffix('_universal2')}_{target_arch}"
        return "py3", "none", wheel_platform


def build_pypi_readme(readme_path: Path, version: str) -> str:
    """Resolve relative repository asset and document links in `README.md` for PyPI rendering."""
    ref = f"v{version}"
    text = readme_path.read_text(encoding="utf-8")
    text = re.sub(
        r'(\b(?:src|srcset)=")(?!https?://|/|#)([^"]+)',
        rf"\1{RAW_REPO_URL}/{ref}/\2",
        text,
    )
    text = re.sub(
        r'(\bhref=")(?!https?://|mailto:|#)([^"]+)',
        rf"\1{REPO_URL}/blob/{ref}/\2",
        text,
    )
    text = re.sub(
        r"(!\[[^\]]*\]\()(?!https?://|/|#)([^)\s]+)(\))",
        rf"\1{RAW_REPO_URL}/{ref}/\2\3",
        text,
    )
    return re.sub(
        r"((?<!!)\[[^\]]+\]\()(?!https?://|mailto:|#)([^)\s]+)(\))",
        rf"\1{REPO_URL}/blob/{ref}/\2\3",
        text,
    )


def local_shared_build_env(project_root: Path) -> dict[str, str]:
    """Share one TCC-free Cargo/Zig cache and cap Cargo jobs inside local Git checkouts."""
    if (
        os.environ.get("CI")
        or os.environ.get("GITHUB_ACTIONS") == "true"
        or not (project_root / ".git").exists()
    ):
        return {}
    if os.name == "nt":
        cache_base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        cache_root = cache_base / "forersi" / "Cache" / "worktree-build"
    elif platform.system() == "Darwin":
        cache_root = Path.home() / "Library" / "Caches" / "forersi" / "worktree-build"
    else:
        cache_base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
        cache_root = cache_base / "forersi" / "worktree-build"
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return {}
    overrides: dict[str, str] = {}
    if not os.environ.get("CARGO_TARGET_DIR"):
        overrides["CARGO_TARGET_DIR"] = str(cache_root / "cargo-target")
    if not os.environ.get("ZIG_LOCAL_CACHE_DIR"):
        overrides["ZIG_LOCAL_CACHE_DIR"] = str(cache_root / "zig-cache")
    if not os.environ.get("CARGO_BUILD_JOBS"):
        overrides["CARGO_BUILD_JOBS"] = "2"
    return overrides


def collect_packaged_tree_data_files(
    project_root: Path,
    source_subdir: str,
    install_prefix: str,
) -> list[tuple[str, list[str]]]:
    """Collect relative files under `source_subdir/` grouped by target directory under `install_prefix`."""
    tree_root = project_root / source_subdir
    if not tree_root.is_dir():
        return []
    grouped: dict[str, list[str]] = {}
    for file_path in sorted(tree_root.rglob("*")):
        if (
            not file_path.is_file()
            or file_path.is_symlink()
            or file_path.name.startswith(".")
            or file_path.name.endswith((".pyc", ".pyo", ".local.md"))
            or "__pycache__" in file_path.relative_to(tree_root).parts
        ):
            continue
        rel_file = file_path.relative_to(project_root).as_posix()
        rel_parent = file_path.parent.relative_to(tree_root).as_posix()
        install_dir = install_prefix if rel_parent == "." else f"{install_prefix}/{rel_parent}"
        grouped.setdefault(install_dir, []).append(rel_file)
    return list(grouped.items())


def collect_packaged_skills_data_files(project_root: Path) -> list[tuple[str, list[str]]]:
    """Collect relative files under `skills/` grouped by target directory under `share/forersi/skills`."""
    return collect_packaged_tree_data_files(project_root, "skills", "share/forersi/skills")


def collect_packaged_knowledge_data_files(project_root: Path) -> list[tuple[str, list[str]]]:
    """Collect relative files under `knowledge/` grouped under `share/forersi/knowledge`."""
    return collect_packaged_tree_data_files(
        project_root,
        "knowledge",
        "share/forersi/knowledge",
    )


root = Path(__file__).parent
with (root / "pyproject.toml").open("rb") as source:
    project = tomllib.load(source)["project"]
with (root / "terminal/rust-toolchain.toml").open("rb") as source:
    toolchain = tomllib.load(source)["toolchain"]["channel"]

# Cargo owns compilation; wheel data installs the private executable in both
# regular and editable environments. Only project.scripts adds a PATH command.
setup(
    distclass=DataDistribution,
    long_description=build_pypi_readme(root / "README.md", project["version"]),
    long_description_content_type="text/markdown",
    data_files=[
        (
            "libexec/forersi",
            [
                "terminal/src/integration/assets/pi/herdr-agent-state.ts",
                # Companion runtime scripts mirrored by `stage_runtime_asset` with `libexec/` fallback.
                "src/forersi/agent_runtimes/pi/tool_mcp.ts",
                "src/forersi/agent_runtimes/pi/ipc.ts",
                "src/forersi/agent_runtimes/pi/context_window.ts",
                "src/forersi/agent_runtimes/pi/login.ts",
                "src/forersi/agent_runtimes/tool_stdio.py",
                "src/forersi/agent_runtimes/antigravity/agy_launch.py",
                "src/forersi/agent_runtimes/antigravity/native_status.py",
                "src/forersi/agent_runtimes/antigravity/turn_events.py",
            ],
        ),
        (
            "share/forersi/tasks/kaggle",
            [
                "tasks/kaggle/house-prices-cpu.md",
                "tasks/kaggle/house-prices-cpu_zh.md",
            ],
        ),
        (
            "share/forersi/tasks/kaggle/data",
            [
                "tasks/kaggle/data/ames_housing.csv.gz",
                "tasks/kaggle/data/LICENSE-MODELDATA-MIT.txt",
            ],
        ),
        *collect_packaged_skills_data_files(root),
        *collect_packaged_knowledge_data_files(root),
    ],
    rust_extensions=[
        RustExtension(
            target="forersi-terminal",
            path=str(root / "terminal/Cargo.toml"),
            binding=Binding.Exec,
            cargo_manifest_args=[
                "--locked",
                "--config",
                str(root / "terminal/.cargo/config.toml"),
            ],
            env={
                **os.environ,
                **local_shared_build_env(root),
                "RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN") or toolchain,
                "FORERSI_VERSION": project["version"],
            },
        ),
    ],
    cmdclass={"bdist_wheel": PlatformWheel, "build_rust": BuildTerminalData},
)
