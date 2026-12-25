# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral knowledge base store, entry templates, and Markdown validation.

`KnowledgeBase` pairs read-only built-in workflow roots (`builtin_roots`, such as
`default/knowledge_base/` plus any domain workflow overlay) with a writable per-session
`<session>/knowledge_base/` directory sharing the identical two-branch layout:

    knowledge_base/
    ├── knowledge/
    │   ├── index.md
    │   └── <category>/<slug>.md
    └── meta-knowledge/
        ├── index.md
        └── <category>/<slug>.md

Agents create, edit, merge, and delete `<session>/knowledge_base/<kind>/<category>/<slug>.md` and
`<kind>/index.md` directly on disk with native file tools, while humans or outer-loop RSI workflows
can promote high-value entries straight into built-in baselines.
"""

import json
import re
import shutil
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.text import contains_cjk

__all__ = [
    "INDEX_FILENAME",
    "KNOWLEDGE_BASE_DIR_NAME",
    "KNOWLEDGE_KIND",
    "META_KNOWLEDGE_KIND",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "discover_persisted_session_knowledge_roots",
    "import_reference_knowledge",
    "infer_knowledge_package_name",
    "knowledge_template_path",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]

KNOWLEDGE_BASE_DIR_NAME = "knowledge_base"
KNOWLEDGE_KIND: Literal["knowledge"] = "knowledge"
META_KNOWLEDGE_KIND: Literal["meta-knowledge"] = "meta-knowledge"
INDEX_FILENAME = "index.md"
TEMPLATES_DIR = (Path(__file__).resolve().parent / "templates" / KNOWLEDGE_BASE_DIR_NAME).resolve()

type KnowledgeKind = Literal["knowledge", "meta-knowledge"]
KNOWLEDGE_KINDS: tuple[KnowledgeKind, KnowledgeKind] = (KNOWLEDGE_KIND, META_KNOWLEDGE_KIND)

KNOWLEDGE_SECTIONS_EN: tuple[str, ...] = (
    "Motivation",
    "Principles and Analysis",
    "Method",
    "Results and Boundaries",
    "References",
)
KNOWLEDGE_SECTIONS_ZH: tuple[str, ...] = (
    "动机",
    "原理与分析",
    "方法",
    "效果与边界",
    "参考",
)
META_KNOWLEDGE_SECTIONS_EN: tuple[str, ...] = (
    "Motivation",
    "Principles and Judgment",
    "Practice",
    "Boundaries and Exceptions",
    "Examples and References",
)
META_KNOWLEDGE_SECTIONS_ZH: tuple[str, ...] = (
    "动机",
    "原理与判断",
    "具体做法",
    "边界与例外",
    "实例与参考",
)

SLUG_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LOG_STYLE_SLUG_RE = re.compile(
    r"^(?:item|exp|experiment|exploration|review|watchdog|round|note|step|attempt|run)-\d+$"
)
INDEX_TOP_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$")
INDEX_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
INDEX_BULLET_RE = re.compile(
    r"^-\s+\[(.+)\]\(([a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md)\)\s*[:：]\s*(.+?)\s*$"
)
SESSION_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md)\)"
    r"(?:\s*(?:[:：—–]|\s-\s)\s*(.+?))?\s*$"
)
FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

MIN_LEAD_CHARS_ZH = 15
MIN_LEAD_CHARS_EN = 30
MIN_MOTIVATION_CHARS_ZH = 80
MIN_MOTIVATION_CHARS_EN = 180
MIN_SUMMARY_CHARS = 10
MAX_SUMMARY_CHARS = 320
MAX_KNOWLEDGE_ASSET_FILE_BYTES = 4 * 1024 * 1024
MAX_KNOWLEDGE_ENTRY_ASSETS_BYTES = 16 * 1024 * 1024
IGNORED_KNOWLEDGE_ASSET_NAMES = frozenset(
    {".DS_Store", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)


@dataclass(frozen=True)
class KnowledgeEntry:
    """Metadata and resolved file path for one indexed `knowledge` or `meta-knowledge` entry."""

    kind: KnowledgeKind
    category: str
    category_title: str
    slug: str
    title: str
    summary: str
    path: Path
    source: Literal["session", "builtin"]
    package_name: str = ""

    @property
    def relative_path(self) -> str:
        """Return `<category>/<slug>.md` relative to its `<kind>/` directory."""
        return f"{self.category}/{self.slug}.md"

    @property
    def unique_key(self) -> str:
        """Return a collision-free disclosure key across session and multi-package entries."""
        scope = f"{self.source}:{self.package_name}" if self.package_name else self.source
        return f"{scope}:{self.kind}/{self.relative_path}"

    @property
    def assets_directory(self) -> Path:
        """Return the optional companion `<category>/<slug>/` asset directory beside `self.path`."""
        return self.path.with_suffix("")

    def list_asset_files(self) -> tuple[Path, ...]:
        """Return sorted regular, symlink-free companion files under `self.assets_directory`."""
        assets_dir = self.assets_directory
        try:
            if assets_dir.is_symlink() or not assets_dir.is_dir():
                return ()
            resolved_assets = assets_dir.resolve(strict=True)
        except OSError:
            return ()
        files: list[Path] = []
        for candidate in sorted(resolved_assets.rglob("*")):
            rel_parts = candidate.relative_to(resolved_assets).parts
            if is_ignored_knowledge_asset_parts(rel_parts):
                continue
            if candidate.is_symlink() or not candidate.is_file():
                continue
            files.append(candidate)
        return tuple(files)


class KnowledgeBase:
    """Own session-writable `<session>/knowledge_base/` and read-only `builtin_roots` views.

    Instantiated by workflows (`TaskDefaultWorkflow` and domain subclasses) for reading and MCP
    publication, and by `write_task_report` / `WorkProgressApp` for read-only rendering. Does
    not create directories on construction so inspecting a saved session never mutates disk.

    Publication lifecycle (`record`):
        resolve `<category>/<slug>.md` under `<session>/knowledge_base/<kind>/`
            --> verify symlink-free containment & topic-oriented kebab-case naming
            --> `validate_knowledge_markdown`: check `# <Title>`, opening lead paragraph,
                detailed `## Motivation`, and all 5 canonical sections in order
            --> merge entry into `<session>/knowledge_base/<kind>/index.md` & write atomically
            --> invoke `on_update()` to refresh live `report.md`
    """

    def __init__(
        self,
        session_directory: Path,
        *,
        builtin_roots: Sequence[Path] | None = None,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        """Bind `<session_directory>/knowledge_base` and read-only `builtin_roots` (auto-discovered from `<session>/runtime/knowledge/` when `None`)."""
        self.session_directory = session_directory.resolve()
        self.directory = self.session_directory / KNOWLEDGE_BASE_DIR_NAME
        resolved_roots = (
            discover_persisted_session_knowledge_roots(self.session_directory)
            if builtin_roots is None
            else builtin_roots
        )
        self.builtin_roots = tuple(dict.fromkeys(Path(root).resolve() for root in resolved_roots))
        self.on_update = on_update

    def kind_directory(self, kind: KnowledgeKind) -> Path:
        """Return `<session>/knowledge_base/<kind>` for `kind` (`knowledge` or `meta-knowledge`)."""
        validate_kind(kind)
        return self.directory / kind

    def template_path(
        self,
        kind: KnowledgeKind,
        *,
        language: Literal["en", "zh"] = "en",
    ) -> Path:
        """Return the canonical packaged Markdown template path for `kind`."""
        return knowledge_template_path(kind, language=language)

    def session_index_path(self, kind: KnowledgeKind) -> Path:
        """Return `<session>/knowledge_base/<kind>/index.md`."""
        return self.kind_directory(kind) / INDEX_FILENAME

    def active_builtin_index_paths(self, kind: KnowledgeKind) -> list[Path]:
        """Return built-in `<root>/<kind>/index.md` paths that contain at least one entry."""
        validate_kind(kind)
        return [
            root / kind / INDEX_FILENAME
            for root in self.builtin_roots
            if read_indexed_entries(root / kind, kind, source="builtin")
        ]

    def active_session_index_path(self, kind: KnowledgeKind) -> Path | None:
        """Return `<session>/knowledge_base/<kind>/index.md` when non-empty, else `None`."""
        validate_kind(kind)
        if self.list_session(kind):
            return self.session_index_path(kind)
        return None

    def session_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic `(rel_path, mtime_ns, size)` signature of session knowledge files."""
        return (
            *session_kind_signature(self.kind_directory(KNOWLEDGE_KIND), prefix=KNOWLEDGE_KIND),
            *session_kind_signature(
                self.kind_directory(META_KNOWLEDGE_KIND), prefix=META_KNOWLEDGE_KIND
            ),
        )

    def combined_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic signature covering `<session>/knowledge_base/` and mounted `builtin_roots`."""
        rows: list[tuple[str, int, int]] = list(self.session_signature())
        for root in self.builtin_roots:
            pkg = infer_knowledge_package_name(root)
            for kind in KNOWLEDGE_KINDS:
                index_file = root / kind / INDEX_FILENAME
                try:
                    if not index_file.is_symlink() and index_file.is_file():
                        st = index_file.stat()
                        rows.append(
                            (f"builtin:{pkg}:{kind}/{INDEX_FILENAME}", st.st_mtime_ns, st.st_size)
                        )
                except OSError:
                    continue
        return tuple(rows)

    def record(
        self,
        kind: KnowledgeKind,
        entry_path: str | Path,
        summary: str,
        *,
        category_title: str | None = None,
    ) -> KnowledgeEntry:
        """Validate a Markdown entry under `<session>/knowledge_base/<kind>/` and update `index.md`."""
        validate_kind(kind)
        kind_dir = self.kind_directory(kind)
        category, slug, resolved_path = resolve_session_entry_path(kind_dir, entry_path)
        clean_summary = normalize_summary(summary)

        content = resolved_path.read_text(encoding="utf-8")
        title = validate_knowledge_markdown(content, kind)
        validate_entry_assets_directory(resolved_path.with_suffix(""))

        existing = self.list_session(kind)
        existing_headings = {entry.category: entry.category_title for entry in existing}
        resolved_category_title = normalize_category_title(
            category,
            category_title=category_title,
            existing_title=existing_headings.get(category),
        )
        updated_entry = KnowledgeEntry(
            kind=kind,
            category=category,
            category_title=resolved_category_title,
            slug=slug,
            title=title,
            summary=clean_summary,
            path=resolved_path,
            source="session",
        )

        merged: list[KnowledgeEntry] = []
        replaced = False
        for item in existing:
            if item.relative_path == updated_entry.relative_path:
                merged.append(updated_entry)
                replaced = True
            elif item.category == category and category_title is not None:
                merged.append(
                    KnowledgeEntry(
                        kind=item.kind,
                        category=item.category,
                        category_title=resolved_category_title,
                        slug=item.slug,
                        title=item.title,
                        summary=item.summary,
                        path=item.path,
                        source=item.source,
                    )
                )
            else:
                merged.append(item)
        if not replaced:
            merged.append(updated_entry)

        index_text = render_index_markdown(kind, merged)
        write_private_text(self.session_index_path(kind), index_text)
        if self.on_update is not None:
            self.on_update()
        return updated_entry

    def remove(
        self,
        kind: KnowledgeKind,
        entry_path: str | Path,
    ) -> str:
        """Remove a superseded or merged session knowledge entry and update `index.md` atomically."""
        validate_kind(kind)
        kind_dir = self.kind_directory(kind)
        category, slug, _ = resolve_session_entry_path(kind_dir, entry_path, require_file=False)
        rel_path = f"{category}/{slug}.md"
        existing = self.list_session(kind)
        remaining = [item for item in existing if item.relative_path != rel_path]
        target_md = kind_dir / category / f"{slug}.md"
        target_assets = kind_dir / category / slug
        if (
            len(remaining) == len(existing)
            and not target_md.exists()
            and not target_assets.exists()
        ):
            raise ValueError(f"Session {kind} entry {rel_path!r} does not exist.")
        if target_md.is_symlink() or target_assets.is_symlink():
            raise ValueError(f"Refusing to remove symlinked path under {kind_dir}.")
        target_md.unlink(missing_ok=True)
        if target_assets.is_dir():
            remove_directory_tree(target_assets)
        category_dir = kind_dir / category
        if category_dir.is_dir() and not any(category_dir.iterdir()):
            category_dir.rmdir()
        index_path = self.session_index_path(kind)
        if remaining:
            write_private_text(index_path, render_index_markdown(kind, remaining))
        else:
            index_path.unlink(missing_ok=True)
        if self.on_update is not None:
            self.on_update()
        return rel_path

    def list_session(self, kind: KnowledgeKind) -> list[KnowledgeEntry]:
        """Return published session `KnowledgeEntry` items for `kind` in `index.md` order."""
        validate_kind(kind)
        return read_indexed_entries(self.kind_directory(kind), kind, source="session")

    def list_builtin(self, kind: KnowledgeKind) -> list[KnowledgeEntry]:
        """Return built-in `KnowledgeEntry` items across `self.builtin_roots`, first-root wins on slug collision."""
        validate_kind(kind)
        seen: set[str] = set()
        entries: list[KnowledgeEntry] = []
        for root in self.builtin_roots:
            for entry in read_indexed_entries(root / kind, kind, source="builtin"):
                if entry.relative_path not in seen:
                    seen.add(entry.relative_path)
                    entries.append(entry)
        return entries

    def list_all(self, kind: KnowledgeKind) -> list[KnowledgeEntry]:
        """Return session entries followed by mounted built-in/snapshotted entries for `kind`."""
        validate_kind(kind)
        session_entries = self.list_session(kind)
        seen_paths = {entry.path for entry in session_entries}
        combined = list(session_entries)
        for root in self.builtin_roots:
            for entry in read_indexed_entries(root / kind, kind, source="builtin"):
                if entry.path not in seen_paths:
                    seen_paths.add(entry.path)
                    combined.append(entry)
        return combined


def knowledge_template_path(
    kind: KnowledgeKind,
    *,
    language: Literal["en", "zh"] = "en",
) -> Path:
    """Return the packaged Markdown template file path for `kind` in `"en"` or `"zh"`."""
    validate_kind(kind)
    if language not in ("en", "zh"):
        raise ValueError(f"Invalid template language {language!r}; expected 'en' or 'zh'.")
    suffix = "_zh" if language == "zh" else ""
    return TEMPLATES_DIR / f"{kind}{suffix}.md"


def validate_knowledge_tree(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
) -> dict[KnowledgeKind, list[KnowledgeEntry]]:
    """Strictly validate an entire `knowledge_base/` root across `knowledge/` and `meta-knowledge/`.

    Verifies directory containment, symlink-free regular files, strict `<kind>/index.md` syntax,
    non-empty `# <Title>` parity between `index.md` links and target Markdown files, canonical
    5-section structure on every entry, and zero unindexed orphan files on disk.
    """
    candidate_root = Path(root)
    if candidate_root.is_symlink():
        raise ValueError(f"Knowledge base root {candidate_root} must not be a symlink.")
    resolved_root = candidate_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Knowledge base root {resolved_root} is not a directory.")

    for child in sorted(resolved_root.iterdir()):
        if child.name == ".DS_Store":
            continue
        if child.is_symlink() or not child.is_dir() or child.name not in KNOWLEDGE_KINDS:
            allowed = ", ".join(repr(item) for item in KNOWLEDGE_KINDS)
            raise ValueError(
                f"Unexpected entry {child.name!r} under {resolved_root}; expected only {allowed}."
            )

    validated: dict[KnowledgeKind, list[KnowledgeEntry]] = {}
    for kind in KNOWLEDGE_KINDS:
        kind_dir = resolved_root / kind
        if not kind_dir.exists():
            validated[kind] = []
            continue
        validated[kind] = validate_kind_directory(kind_dir, kind, source=source)
    return validated


# ------------------------------------------------------------------
# Path containment, Markdown template validation, and index I/O
# ------------------------------------------------------------------


def validate_kind(kind: str) -> None:
    """Verify `kind` is `"knowledge"` or `"meta-knowledge"`."""
    if kind not in KNOWLEDGE_KINDS:
        allowed = ", ".join(repr(item) for item in KNOWLEDGE_KINDS)
        raise ValueError(f"Invalid knowledge kind {kind!r}; expected one of: {allowed}.")


def resolve_session_entry_path(
    kind_directory: Path,
    entry_path: str | Path,
    *,
    require_file: bool = True,
) -> tuple[str, str, Path]:
    """Validate `entry_path` and return `(category, slug, resolved_path)` inside `kind_directory`.

    Accepts either `<category>/<slug>.md` relative to `kind_directory` or an absolute path inside
    `kind_directory`, rejecting symlinks, path traversal, `index.md`, and run-log numbered names.
    """
    raw = str(entry_path).strip()
    if not raw:
        raise ValueError("Provide a non-empty entry_path such as '<category>/<slug>.md'.")
    candidate = Path(raw)
    resolved_kind_dir = kind_directory.resolve()
    target = candidate if candidate.is_absolute() else resolved_kind_dir / candidate

    try:
        rel = target.resolve(strict=False).relative_to(resolved_kind_dir)
    except ValueError as error:
        raise ValueError(
            f"Write the entry inside {resolved_kind_dir}/<category>/<slug>.md before recording it."
        ) from error

    parts = rel.parts
    if len(parts) != 2 or not parts[1].endswith(".md"):
        raise ValueError(
            f"Entry path must have exact shape '<category>/<slug>.md' under {resolved_kind_dir} "
            f"(got {rel.as_posix()!r})."
        )
    category = parts[0]
    slug = parts[1].removesuffix(".md")
    if slug == "index" or slug.endswith("_zh"):
        raise ValueError(
            f"Reserved entry filename {parts[1]!r}; write a topic entry '<category>/<slug>.md'."
        )
    if not SLUG_SEGMENT_RE.match(category) or not SLUG_SEGMENT_RE.match(slug):
        raise ValueError(
            "Use lowercase kebab-case ASCII directory and file names ('<category>/<slug>.md', "
            f"letters/digits/hyphens only); got '{category}/{slug}.md'."
        )
    if LOG_STYLE_SLUG_RE.match(slug):
        raise ValueError(
            f"Name the entry after its target object and core mechanism/method rather than a "
            f"numbered run log ({slug!r}); update an existing topic file when adding new evidence."
        )

    expected = resolved_kind_dir / category / f"{slug}.md"
    if not require_file and not expected.exists():
        return category, slug, expected
    try:
        strict_resolved = expected.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError(
            f"Write the Markdown file at {expected} before indexing {category}/{slug}.md."
        ) from error
    if strict_resolved != expected or not strict_resolved.is_file():
        raise ValueError(f"Entry path {expected} must be a regular Markdown file without symlinks.")
    return category, slug, strict_resolved


def validate_knowledge_markdown(markdown_text: str, kind: KnowledgeKind) -> str:
    """Validate `markdown_text` against the canonical 5-section template for `kind` and return its `# Title`.

    Enforces:
        1. Exactly one top-level `# <Title>` heading followed by a natural opening lead paragraph.
        2. All five canonical `## ` sections in exact order (either English or Simplified Chinese).
        3. Non-empty, non-placeholder prose in every section, with a detailed `Motivation` / `动机`
           section explaining concrete context, stakes, and why naive or prior approaches fall short.
    """
    validate_kind(kind)
    title, lead, sections = parse_markdown_sections(markdown_text)

    if is_unfilled_placeholder(title):
        raise ValueError("Replace the template placeholder in `# <Title>` with a concrete title.")

    lead_chars = compact_char_count(lead)
    min_lead = MIN_LEAD_CHARS_ZH if contains_cjk(lead) else MIN_LEAD_CHARS_EN
    if lead_chars < min_lead or is_unfilled_placeholder(lead):
        raise ValueError(
            "Include a 2-4 sentence opening summary paragraph right below `# <Title>` (before the "
            "first `## ` heading) stating the problem, core finding or practice, and validation basis."
        )

    en_expected = KNOWLEDGE_SECTIONS_EN if kind == KNOWLEDGE_KIND else META_KNOWLEDGE_SECTIONS_EN
    zh_expected = KNOWLEDGE_SECTIONS_ZH if kind == KNOWLEDGE_KIND else META_KNOWLEDGE_SECTIONS_ZH
    actual_headings = tuple(heading for heading, _ in sections)
    if actual_headings not in (en_expected, zh_expected):
        en_list = " -> ".join(f"`## {h}`" for h in en_expected)
        zh_list = " -> ".join(f"`## {h}`" for h in zh_expected)
        got_list = " -> ".join(f"`## {h}`" for h in actual_headings) if actual_headings else "none"
        raise ValueError(
            f"Invalid `## ` section structure for {kind} (got {got_list}). "
            f"Use the exact 5 sections in order: {en_list} (or in Chinese: {zh_list})."
        )

    for heading, body in sections:
        if not body.strip() or is_unfilled_placeholder(body):
            raise ValueError(f"Section `## {heading}` must contain substantive content.")

    motivation_heading, motivation_body = sections[0]
    motivation_chars = compact_char_count(motivation_body)
    min_motivation = (
        MIN_MOTIVATION_CHARS_ZH if contains_cjk(motivation_body) else MIN_MOTIVATION_CHARS_EN
    )
    if motivation_chars < min_motivation:
        raise ValueError(
            f"Section `## {motivation_heading}` is too brief. Expand it with a concrete scenario "
            "or example, why the problem matters, and why the prior or intuitive approach falls short."
        )
    return title


def parse_markdown_sections(markdown_text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse `(title, lead_paragraph, [(h2_heading, body), ...])`, ignoring fenced code and HTML comments."""
    cleaned = HTML_COMMENT_RE.sub("", markdown_text.lstrip("\ufeff")).strip()
    if not cleaned:
        raise ValueError("Knowledge entry file is empty.")

    title: str | None = None
    lead_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    active_fence: str | None = None

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        fence_match = FENCE_RE.match(stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            if sections:
                sections[-1][1].append(raw_line)
            elif title is not None:
                lead_lines.append(raw_line)
            continue

        if active_fence is None:
            if raw_line.startswith("# ") and not raw_line.startswith("## "):
                if title is not None:
                    raise ValueError(
                        "Use only one top-level `# <Title>` heading; use `## ` and `### ` for sections."
                    )
                if sections:
                    raise ValueError(
                        "Place `# <Title>` at the top of the file before `## ` sections."
                    )
                title = raw_line[2:].strip()
                continue
            if raw_line.startswith("## ") and not raw_line.startswith("### "):
                if title is None:
                    raise ValueError(
                        "Start the file with a `# <Title>` heading before `## ` sections."
                    )
                sections.append((raw_line[3:].strip(), []))
                continue

        if title is None:
            if stripped:
                raise ValueError("Start the file with `# <Title>` before body text.")
        elif not sections:
            lead_lines.append(raw_line)
        else:
            sections[-1][1].append(raw_line)

    if title is None or not title:
        raise ValueError("Missing top-level `# <Title>` heading.")
    return (
        title,
        "\n".join(lead_lines).strip(),
        [(heading, "\n".join(lines).strip()) for heading, lines in sections],
    )


def validate_kind_directory(
    kind_directory: Path,
    kind: KnowledgeKind,
    *,
    source: Literal["session", "builtin"],
) -> list[KnowledgeEntry]:
    """Validate `<kind_directory>/index.md` and every Markdown entry file under `kind_directory`."""
    if kind_directory.is_symlink() or not kind_directory.is_dir():
        raise ValueError(f"Knowledge branch {kind_directory} must be a regular directory.")
    resolved_dir = kind_directory.resolve(strict=True)
    index_path = resolved_dir / INDEX_FILENAME
    if index_path.is_symlink() or not index_path.is_file():
        raise ValueError(f"Missing required knowledge index {index_path}.")

    raw_index = index_path.read_text(encoding="utf-8")
    cleaned_index = HTML_COMMENT_RE.sub("", raw_index.lstrip("\ufeff"))
    top_heading: str | None = None
    current_heading: str | None = None
    entries: list[KnowledgeEntry] = []
    seen_relpaths: set[str] = set()

    for line_number, raw_line in enumerate(cleaned_index.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if top_heading is None:
            top_match = INDEX_TOP_HEADING_RE.match(raw_line)
            if top_match is None or raw_line.startswith("## "):
                raise ValueError(
                    f"{index_path}:{line_number}: start index.md with a top-level `# <Title>` heading."
                )
            top_heading = top_match.group(1).strip()
            continue
        if heading_match := INDEX_HEADING_RE.match(raw_line):
            if raw_line.startswith("### "):
                raise ValueError(
                    f"{index_path}:{line_number}: use `## <Category>` headings in index.md."
                )
            current_heading = heading_match.group(1).strip()
            continue
        bullet_match = INDEX_BULLET_RE.match(raw_line)
        if bullet_match is None:
            raise ValueError(
                f"{index_path}:{line_number}: invalid index line {raw_line!r}; expected "
                "`## <Category>` or `- [Title](<category>/<slug>.md): <summary>`."
            )
        if not current_heading:
            raise ValueError(
                f"{index_path}:{line_number}: place bullet `{raw_line}` under a `## <Category>` heading."
            )
        indexed_title, rel_posix, summary = bullet_match.groups()
        if rel_posix in seen_relpaths:
            raise ValueError(f"{index_path}:{line_number}: duplicate index entry {rel_posix!r}.")
        _, _, target_path = resolve_session_entry_path(resolved_dir, rel_posix)
        clean_summary = normalize_summary(summary)
        entry_title = validate_knowledge_markdown(target_path.read_text(encoding="utf-8"), kind)
        norm_indexed = " ".join(indexed_title.split())
        norm_actual = " ".join(entry_title.split())
        if norm_indexed != norm_actual:
            raise ValueError(
                f"{index_path}:{line_number}: indexed title {norm_indexed!r} does not match "
                f"`# {norm_actual}` in {target_path}."
            )
        category, filename = rel_posix.split("/", 1)
        seen_relpaths.add(rel_posix)
        entries.append(
            KnowledgeEntry(
                kind=kind,
                category=category,
                category_title=current_heading,
                slug=filename.removesuffix(".md"),
                title=norm_actual,
                summary=clean_summary,
                path=target_path,
                source=source,
            )
        )

    if top_heading is None:
        raise ValueError(f"{index_path} is empty; include a top-level `# <Title>` heading.")

    valid_asset_dirs: set[Path] = set()
    for entry in entries:
        assets_dir = entry.assets_directory
        validate_entry_assets_directory(assets_dir)
        if assets_dir.is_dir():
            valid_asset_dirs.add(assets_dir.resolve(strict=True))

    valid_category_dirs = {
        (resolved_dir / entry.category).resolve(strict=True) for entry in entries
    }
    for path in sorted(resolved_dir.rglob("*")):
        rel_parts = path.relative_to(resolved_dir).parts
        if is_ignored_knowledge_asset_parts(rel_parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink {path} is not permitted inside {resolved_dir}.")
        resolved_candidate = path.resolve(strict=True)
        if any(
            resolved_candidate == asset_root or resolved_candidate.is_relative_to(asset_root)
            for asset_root in valid_asset_dirs
        ):
            continue
        if path == index_path:
            continue
        if path.is_dir():
            if resolved_candidate not in valid_category_dirs:
                raise ValueError(
                    f"Orphan directory {path} under {resolved_dir}; companion asset directories must match an indexed '<category>/<slug>.md' entry."
                )
            continue
        rel_posix = path.relative_to(resolved_dir).as_posix()
        if rel_posix not in seen_relpaths:
            raise ValueError(
                f"Unindexed file {path} under {resolved_dir}; register every entry in {index_path} or place companion files under '<category>/<slug>/'."
            )
    return entries


def is_ignored_knowledge_asset_parts(parts: Sequence[str]) -> bool:
    """Return True if any path segment is transient OS/interpreter cache noise."""
    return any(part in IGNORED_KNOWLEDGE_ASSET_NAMES or part.endswith(".pyc") for part in parts)


def validate_entry_assets_directory(assets_directory: Path) -> list[Path]:
    """Validate optional `<category>/<slug>/` companion files without file-extension restrictions."""
    if assets_directory.is_symlink():
        raise ValueError(f"Companion asset directory {assets_directory} must not be a symlink.")
    if not assets_directory.exists():
        return []
    if not assets_directory.is_dir():
        raise ValueError(f"Companion asset path {assets_directory} must be a directory.")
    resolved_assets = assets_directory.resolve(strict=True)
    total_bytes = 0
    files: list[Path] = []
    for candidate in sorted(resolved_assets.rglob("*")):
        rel_parts = candidate.relative_to(resolved_assets).parts
        if is_ignored_knowledge_asset_parts(rel_parts):
            continue
        if candidate.is_symlink():
            raise ValueError(
                f"Symlink {candidate} is not permitted inside companion assets {resolved_assets}."
            )
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise ValueError(f"Companion asset {candidate} must be a regular file.")
        size = candidate.stat().st_size
        if size > MAX_KNOWLEDGE_ASSET_FILE_BYTES:
            raise ValueError(
                f"Companion asset {candidate} ({size} bytes) exceeds the {MAX_KNOWLEDGE_ASSET_FILE_BYTES}-byte per-file limit; keep large binaries or raw traces outside knowledge_base."
            )
        total_bytes += size
        if total_bytes > MAX_KNOWLEDGE_ENTRY_ASSETS_BYTES:
            raise ValueError(
                f"Companion assets under {resolved_assets} ({total_bytes} bytes) exceed the {MAX_KNOWLEDGE_ENTRY_ASSETS_BYTES}-byte per-entry limit."
            )
        files.append(candidate)
    return files


INDEXED_ENTRIES_CACHE: dict[
    tuple[Path, KnowledgeKind, str], tuple[object, tuple[KnowledgeEntry, ...]]
] = {}


def session_kind_signature(
    kind_directory: Path,
    *,
    prefix: str = "",
) -> tuple[tuple[str, int, int], ...]:
    """Return sorted `(rel_path, mtime_ns, size)` tuples for symlink-free `.md` files in `kind_directory`."""
    try:
        if kind_directory.is_symlink() or not kind_directory.is_dir():
            return ()
        resolved_dir = kind_directory.resolve(strict=True)
    except OSError:
        return ()
    rows: list[tuple[str, int, int]] = []
    index_path = resolved_dir / INDEX_FILENAME
    if not index_path.is_symlink() and index_path.is_file():
        try:
            st = index_path.stat()
            label = f"{prefix}/{INDEX_FILENAME}" if prefix else INDEX_FILENAME
            rows.append((label, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
    try:
        cat_dirs = sorted(resolved_dir.iterdir())
    except OSError:
        return tuple(rows)
    for cat_dir in cat_dirs:
        if (
            cat_dir.name.startswith(".")
            or cat_dir.is_symlink()
            or not cat_dir.is_dir()
            or not SLUG_SEGMENT_RE.match(cat_dir.name)
        ):
            continue
        try:
            children = sorted(cat_dir.iterdir())
        except OSError:
            continue
        for child in children:
            if (
                child.suffix != ".md"
                or child.name == INDEX_FILENAME
                or child.is_symlink()
                or not child.is_file()
            ):
                continue
            slug = child.stem
            if not SLUG_SEGMENT_RE.match(slug) or LOG_STYLE_SLUG_RE.match(slug):
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            rel = f"{cat_dir.name}/{child.name}"
            rows.append((f"{prefix}/{rel}" if prefix else rel, st.st_mtime_ns, st.st_size))
    return tuple(rows)


def extract_markdown_title_and_summary(entry_path: Path, fallback_slug: str) -> tuple[str, str]:
    """Extract `(# Title, one-sentence summary)` from a session Markdown file edited directly on disk."""
    fallback_title = humanize_category_slug(fallback_slug)
    try:
        raw = entry_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return fallback_title, fallback_title
    cleaned = HTML_COMMENT_RE.sub("", raw.lstrip("\ufeff")).strip()
    title = fallback_title
    lead_lines: list[str] = []
    seen_title = False
    active_fence: str | None = None
    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if fence_match := FENCE_RE.match(stripped):
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None:
            continue
        if (
            not seen_title
            and (top_match := INDEX_TOP_HEADING_RE.match(raw_line))
            and not raw_line.startswith("## ")
        ):
            extracted = " ".join(top_match.group(1).split())
            if extracted and not is_unfilled_placeholder(extracted):
                title = extracted
            seen_title = True
            continue
        if seen_title:
            if raw_line.startswith("## "):
                break
            if stripped and not is_unfilled_placeholder(stripped):
                lead_lines.append(stripped)
                if sum(len(part) for part in lead_lines) >= MAX_SUMMARY_CHARS:
                    break
    lead = " ".join(" ".join(lead_lines).split())
    if not lead:
        return title, title
    if len(lead) > MAX_SUMMARY_CHARS:
        lead = lead[: MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    return title, lead


def read_indexed_entries(
    kind_directory: Path,
    kind: KnowledgeKind,
    *,
    source: Literal["session", "builtin"],
) -> list[KnowledgeEntry]:
    """Read `KnowledgeEntry` items from `<kind_directory>/index.md` (plus direct session `.md` files)."""
    try:
        if kind_directory.is_symlink() or not kind_directory.is_dir():
            return []
        resolved_dir = kind_directory.resolve(strict=True)
    except OSError:
        return []

    index_path = resolved_dir / INDEX_FILENAME
    if source == "builtin":
        try:
            resolved_index = index_path.resolve(strict=True)
            stat = resolved_index.stat()
        except OSError:
            return []
        if resolved_index != index_path or not resolved_index.is_file():
            return []
        signature: object = (stat.st_mtime_ns, stat.st_size)
    else:
        sig_rows = session_kind_signature(resolved_dir)
        if not sig_rows:
            return []
        signature = sig_rows

    cache_key = (resolved_dir, kind, source)
    cached = INDEXED_ENTRIES_CACHE.get(cache_key)
    if cached is not None and cached[0] == signature:
        return list(cached[1])

    entries: list[KnowledgeEntry] = []
    seen_relpaths: set[str] = set()
    category_headings: dict[str, str] = {}
    pkg_name = infer_knowledge_package_name(resolved_dir.parent) if source == "builtin" else ""
    if not index_path.is_symlink() and index_path.is_file():
        try:
            raw_index = index_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            if source == "builtin":
                return []
            raw_index = ""
        current_heading = ""
        bullet_re = INDEX_BULLET_RE if source == "builtin" else SESSION_INDEX_BULLET_RE
        for line in HTML_COMMENT_RE.sub("", raw_index).splitlines():
            if heading_match := INDEX_HEADING_RE.match(line):
                current_heading = heading_match.group(1).strip()
                continue
            bullet_match = bullet_re.match(line)
            if bullet_match is None:
                continue
            title, rel_posix, raw_summary = bullet_match.groups()
            if rel_posix in seen_relpaths:
                continue
            category, filename = rel_posix.split("/", 1)
            slug = filename.removesuffix(".md")
            if source == "session" and LOG_STYLE_SLUG_RE.match(slug):
                continue
            expected = resolved_dir / category / filename
            try:
                strict_target = expected.resolve(strict=True)
            except OSError:
                continue
            if strict_target != expected or not strict_target.is_file():
                continue
            cat_title = (
                current_heading
                or category_headings.get(category)
                or humanize_category_slug(category)
            )
            category_headings.setdefault(category, cat_title)
            clean_title = title.strip()
            clean_summary = (raw_summary or "").strip()
            if not clean_summary:
                file_title, file_summary = extract_markdown_title_and_summary(strict_target, slug)
                clean_title = clean_title or file_title
                clean_summary = file_summary
            seen_relpaths.add(rel_posix)
            entries.append(
                KnowledgeEntry(
                    kind=kind,
                    category=category,
                    category_title=cat_title,
                    slug=slug,
                    title=clean_title,
                    summary=clean_summary,
                    path=strict_target,
                    source=source,
                    package_name=pkg_name,
                )
            )

    if source == "session":
        for rel_posix, _, _ in session_kind_signature(resolved_dir):
            if rel_posix == INDEX_FILENAME or rel_posix in seen_relpaths:
                continue
            category, filename = rel_posix.split("/", 1)
            slug = filename.removesuffix(".md")
            expected = resolved_dir / category / filename
            try:
                strict_target = expected.resolve(strict=True)
            except OSError:
                continue
            if strict_target != expected or not strict_target.is_file():
                continue
            file_title, file_summary = extract_markdown_title_and_summary(strict_target, slug)
            cat_title = category_headings.get(category) or humanize_category_slug(category)
            seen_relpaths.add(rel_posix)
            entries.append(
                KnowledgeEntry(
                    kind=kind,
                    category=category,
                    category_title=cat_title,
                    slug=slug,
                    title=file_title,
                    summary=file_summary,
                    path=strict_target,
                    source="session",
                )
            )

    INDEXED_ENTRIES_CACHE[cache_key] = (signature, tuple(entries))
    return entries


def render_index_markdown(kind: KnowledgeKind, entries: Sequence[KnowledgeEntry]) -> str:
    """Render deterministic `<kind>/index.md` grouped by category order of first appearance."""
    is_zh = any(
        contains_cjk(entry.title)
        or contains_cjk(entry.summary)
        or contains_cjk(entry.category_title)
        for entry in entries
    )
    if kind == KNOWLEDGE_KIND:
        top_title = "知识索引" if is_zh else "Knowledge Index"
    else:
        top_title = "元知识索引" if is_zh else "Meta-Knowledge Index"
    separator = "：" if is_zh else ": "

    grouped: dict[str, tuple[str, list[KnowledgeEntry]]] = {}
    for entry in entries:
        bucket = grouped.get(entry.category)
        if bucket is None:
            grouped[entry.category] = (entry.category_title, [entry])
        else:
            bucket[1].append(entry)

    lines = [f"# {top_title}"]
    for cat_title, cat_entries in grouped.values():
        lines.append("")
        lines.append(f"## {cat_title}")
        lines.append("")
        for entry in cat_entries:
            clean_title = " ".join(entry.title.split())
            clean_summary = " ".join(entry.summary.split())
            lines.append(f"- [{clean_title}]({entry.relative_path}){separator}{clean_summary}")
    return "\n".join(lines) + "\n"


def normalize_summary(summary: str) -> str:
    """Validate and normalize a single-sentence `index.md` entry summary."""
    cleaned = " ".join(summary.split())
    if len(cleaned) < MIN_SUMMARY_CHARS or is_unfilled_placeholder(cleaned):
        raise ValueError(
            "Provide a clear one-sentence `summary` stating the condition and core finding or practice."
        )
    if len(cleaned) > MAX_SUMMARY_CHARS:
        raise ValueError(
            f"Keep `summary` concise for index scanning (at most {MAX_SUMMARY_CHARS} characters)."
        )
    return cleaned


def normalize_category_title(
    category_slug: str,
    *,
    category_title: str | None,
    existing_title: str | None,
) -> str:
    """Resolve the `## <Category>` display heading for `category_slug`."""
    if category_title is not None and category_title.strip():
        cleaned = " ".join(category_title.split()).lstrip("#").strip()
        if cleaned:
            return cleaned
    if existing_title:
        return existing_title
    return humanize_category_slug(category_slug)


def humanize_category_slug(category_slug: str) -> str:
    """Convert kebab-case `category_slug` (`engine-scheduling`) into title case (`Engine Scheduling`)."""
    return " ".join(part.capitalize() for part in category_slug.split("-") if part)


def is_unfilled_placeholder(text: str) -> bool:
    """Return whether `text` is still an unedited `<...>` template placeholder."""
    stripped = text.strip()
    return stripped.startswith("<") and stripped.endswith(">")


def compact_char_count(text: str) -> int:
    """Count non-whitespace characters in `text`."""
    return len("".join(text.split()))


def infer_knowledge_package_name(kb_root: Path) -> str:
    """Infer a concise package label for a read-only knowledge tree root."""
    resolved = kb_root.resolve()
    if resolved.name != KNOWLEDGE_BASE_DIR_NAME:
        return resolved.name
    parent_name = resolved.parent.name
    return (
        parent_name
        if parent_name and parent_name != "portable_workflow"
        else KNOWLEDGE_BASE_DIR_NAME
    )


def discover_persisted_session_knowledge_roots(session_directory: Path) -> tuple[Path, ...]:
    """Discover read-only knowledge roots persisted inside `session_directory` without mutating disk."""
    from forersi.config import WorkflowConfig
    from forersi.workflow_runtimes.knowledge import (
        is_knowledge_tree_leaf_dir,
        load_snapshotted_session_knowledge_bases,
    )

    session_root = session_directory.expanduser().resolve()
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    roots: list[Path] = []
    seen: set[Path] = set()

    def add_if_valid(candidate: Path) -> None:
        with suppress(OSError):
            resolved = candidate.expanduser().resolve()
            if resolved not in seen and is_knowledge_tree_leaf_dir(resolved):
                seen.add(resolved)
                roots.append(resolved)

    # 1. Highest priority: active `.workflow-switch` candidate overlay `knowledge_base/`.
    active_wf_file = runtime_dir / "active_workflow.json"
    if active_wf_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            active_payload = json.loads(active_wf_file.read_text(encoding="utf-8"))
            if isinstance(active_payload, dict) and active_payload.get("status") == "active":
                wf_dir = str(active_payload.get("workflow_dir") or "").strip()
                if wf_dir:
                    add_if_valid(Path(wf_dir) / KNOWLEDGE_BASE_DIR_NAME)
    add_if_valid(runtime_dir / "portable_active_workflow" / KNOWLEDGE_BASE_DIR_NAME)

    # 2. Custom workflow package `knowledge_base_dirs` recorded in `runtime/workflow.json` or portable copy.
    add_if_valid(runtime_dir / "portable_workflow" / KNOWLEDGE_BASE_DIR_NAME)
    wf_record_file = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
    if wf_record_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            wf_record = json.loads(wf_record_file.read_text(encoding="utf-8"))
            if isinstance(wf_record, dict):
                raw_dirs = wf_record.get("knowledge_base_dirs")
                if isinstance(raw_dirs, list):
                    for raw_entry in raw_dirs:
                        if isinstance(raw_entry, str) and raw_entry.strip():
                            add_if_valid(Path(raw_entry))

    # 3. Session-snapshotted knowledge packages under `<session>/runtime/knowledge/<slug>/`.
    for snap in load_snapshotted_session_knowledge_bases(session_root):
        add_if_valid(snap.directory)

    return tuple(roots)


def import_reference_knowledge(reference_dir: Path, dest_kb: KnowledgeBase) -> int:
    """Copy and index validated session `knowledge_base/` entries and companion `<slug>/` assets."""
    src_kb = KnowledgeBase(reference_dir)
    imported = 0
    for kind in KNOWLEDGE_KINDS:
        existing_paths = {entry.relative_path for entry in dest_kb.list_session(kind)}
        for entry in src_kb.list_session(kind):
            if entry.relative_path in existing_paths or not entry.path.is_file():
                continue
            target_path = dest_kb.kind_directory(kind) / entry.relative_path
            target_assets_dir = target_path.with_suffix("")
            if target_path.exists() or target_assets_dir.exists():
                continue
            try:
                content = entry.path.read_text(encoding="utf-8")
                write_private_text(target_path, content)
                src_assets = entry.list_asset_files()
                if src_assets:
                    src_assets_root = entry.assets_directory.resolve()
                    dest_assets_root = target_assets_dir.resolve()
                    for src_asset in src_assets:
                        rel_asset = src_asset.relative_to(src_assets_root)
                        dest_asset = (dest_assets_root / rel_asset).resolve()
                        if not dest_asset.is_relative_to(dest_assets_root):
                            continue
                        dest_asset.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        shutil.copy2(src_asset, dest_asset)
                dest_kb.record(kind, entry.relative_path, entry.summary)
                imported += 1
            except (OSError, ValueError) as error:
                target_path.unlink(missing_ok=True)
                remove_directory_tree(target_assets_dir, ignore_errors=True)
                logger.warning(
                    "Skipped importing reference {} entry '{}': {}",
                    kind,
                    entry.relative_path,
                    error,
                )
    return imported
