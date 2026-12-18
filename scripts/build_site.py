# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Build the static ForeRSI homepage and bilingual documentation portal into `_site/`."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import markdown

GITHUB_BLOB_BASE = "https://github.com/shiweijiezero/fore-rsi/blob/main/"
MERMAID_CDN_URL = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"


@dataclass(frozen=True)
class PageSpec:
    """Metadata mapping one paired repository Markdown source into English and Chinese docs URLs."""

    slug: str
    group_en: str
    group_zh: str
    title_en: str
    title_zh: str
    src_en: str
    src_zh: str


PAGE_SPECS: tuple[PageSpec, ...] = (
    PageSpec(
        "",
        "Getting Started",
        "入门与总览",
        "Overview",
        "文档总览",
        "docs/README.md",
        "docs/README_zh.md",
    ),
    PageSpec(
        "quickstart",
        "Getting Started",
        "入门与总览",
        "Quickstart",
        "快速开始",
        "README.md",
        "README_zh.md",
    ),
    PageSpec(
        "guide",
        "Getting Started",
        "入门与总览",
        "User Guide",
        "用户指南",
        "docs/guide.md",
        "docs/guide_zh.md",
    ),
    PageSpec(
        "cli",
        "Reference & SDK",
        "参考手册与工作流",
        "CLI Reference",
        "CLI 参考",
        "docs/cli.md",
        "docs/cli_zh.md",
    ),
    PageSpec(
        "workflows",
        "Reference & SDK",
        "参考手册与工作流",
        "Custom Workflows",
        "自定义工作流",
        "docs/workflows.md",
        "docs/workflows_zh.md",
    ),
    PageSpec(
        "tasks",
        "Example Tasks",
        "示例任务模板",
        "Tasks Overview",
        "示例任务总览",
        "tasks/README.md",
        "tasks/README_zh.md",
    ),
    PageSpec(
        "tasks/kaggle-house-prices",
        "Example Tasks",
        "示例任务模板",
        "Kaggle House Prices",
        "Kaggle 房价预测",
        "tasks/kaggle/house-prices-cpu.md",
        "tasks/kaggle/house-prices-cpu_zh.md",
    ),
    PageSpec(
        "tasks/sglang-throughput",
        "Example Tasks",
        "示例任务模板",
        "SGLang Multi-GPU",
        "SGLang 双卡推理优化",
        "tasks/inference/sglang-throughput.md",
        "tasks/inference/sglang-throughput_zh.md",
    ),
    PageSpec(
        "tasks/sglang-single-a100",
        "Example Tasks",
        "示例任务模板",
        "SGLang Single A100",
        "SGLang 单卡推理优化",
        "tasks/inference/sglang-single-a100.md",
        "tasks/inference/sglang-single-a100_zh.md",
    ),
    PageSpec(
        "tasks/rsi-inference",
        "Example Tasks",
        "示例任务模板",
        "Workflow Evolution (RSI)",
        "工作流演进（rsi-default）",
        "tasks/rsi-default/rsi-inference.md",
        "tasks/rsi-default/rsi-inference_zh.md",
    ),
    PageSpec(
        "contributing",
        "Contributing",
        "开发与贡献",
        "Contributing Guide",
        "参与贡献",
        "CONTRIBUTING.md",
        "CONTRIBUTING_zh.md",
    ),
    PageSpec(
        "code-style",
        "Contributing",
        "开发与贡献",
        "Code & Docs Style",
        "代码与文档规范",
        "docs/code-style.md",
        "docs/code-style_zh.md",
    ),
    PageSpec(
        "code-review",
        "Contributing",
        "开发与贡献",
        "Code & PR Review",
        "代码与 PR 审查规范",
        "docs/code-review.md",
        "docs/code-review_zh.md",
    ),
    PageSpec(
        "architecture-decisions",
        "Contributing",
        "开发与贡献",
        "Architecture Decisions",
        "架构决策与历史原因",
        "docs/architecture-decisions.md",
        "docs/architecture-decisions_zh.md",
    ),
    PageSpec(
        "ci-cd",
        "Contributing",
        "开发与贡献",
        "Testing, CI & CD",
        "测试、CI 与 CD",
        "docs/ci-cd.md",
        "docs/ci-cd_zh.md",
    ),
)

UI_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "site_suffix": "ForeRSI Docs",
        "badge": "Docs",
        "home": "Home",
        "search_placeholder": "Search documentation…",
        "search_empty": "No matching documentation sections found.",
        "lang_switch": "简体中文",
        "copy": "Copy",
        "copied": "Copied",
        "copy_md": "Copy Markdown",
        "copied_md": "Copied Markdown",
        "view_gh": "View source ↗",
        "toc": "On this page",
        "prev": "Previous",
        "next": "Next",
        "q1_t": "Quickstart →",
        "q1_d": "Install ForeRSI with uv and launch your first multi-agent session.",
        "q2_t": "Kaggle House Prices →",
        "q2_d": "Run multi-branch feature engineering, anti-leakage review, and model ensembling locally.",
        "q3_t": "User Guide →",
        "q3_d": "Write task specs, mix CLI backends, and steer running teams.",
        "q4_t": "Custom Workflows →",
        "q4_d": "Extend roles, step schemas, and validation hooks in Python.",
    },
    "zh": {
        "site_suffix": "ForeRSI 文档",
        "badge": "文档",
        "home": "首页",
        "search_placeholder": "搜索文档章节与命令…",
        "search_empty": "未找到匹配的文档内容。",
        "lang_switch": "English",
        "copy": "复制",
        "copied": "已复制",
        "copy_md": "复制 Markdown",
        "copied_md": "已复制 Markdown",
        "view_gh": "查看源码 ↗",
        "toc": "本页目录",
        "prev": "上一篇",
        "next": "下一篇",
        "q1_t": "快速开始 →",
        "q1_d": "使用 uv 安装 ForeRSI 并启动第一个多 Agent 协作会话。",
        "q2_t": "Kaggle 房价预测 →",
        "q2_d": "在本地跑通多分支特征工程、防数据泄漏独立审查与模型融合。",
        "q3_t": "用户指南 →",
        "q3_d": "编写任务文件、按角色混搭 CLI 后端并在运行中调控团队。",
        "q4_t": "自定义工作流 →",
        "q4_d": "基于 Python SDK 扩展自定义角色、工具与校验钩子。",
    },
}


def main() -> None:
    """Parse CLI arguments and build the complete static website and documentation portal."""
    parser = argparse.ArgumentParser(
        description="Build the ForeRSI homepage and documentation site."
    )
    parser.add_argument("--out", default="_site", help="Output directory path (default: _site).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = (repo_root / args.out).resolve()
    build_site(repo_root, out_dir)


def build_site(repo_root: Path, out_dir: Path) -> None:
    """Assemble homepage assets and render paired English and Chinese documentation HTML pages.

    Called by `main` during local previews and `.github/workflows/pages.yaml` deployments.

    Build pipeline:
        clean `out_dir` --> copy `site/` & `docs/assets/`
                        --> build `src_md -> doc_url` lookup table across EN & ZH
                        --> render each `PageSpec` (preprocess Markdown -> HTML -> rewrite links/code/TOC)
                        --> write `_site/docs/search-{en,zh}.json` full-text indices
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(repo_root / "site", out_dir)
    asset_versions = stamp_homepage_asset_versions(out_dir)

    docs_assets_out = out_dir / "docs" / "assets"
    docs_assets_out.mkdir(parents=True, exist_ok=True)
    for asset in (repo_root / "docs" / "assets").iterdir():
        if asset.is_file():
            shutil.copy2(asset, docs_assets_out / asset.name)

    mermaid_src = resolve_mermaid_script(out_dir)

    md_to_url: dict[str, str] = {}
    for spec in PAGE_SPECS:
        md_to_url[spec.src_en] = page_rel_url("en", spec.slug)
        md_to_url[spec.src_zh] = page_rel_url("zh", spec.slug)

    for lang in ("en", "zh"):
        search_entries: list[dict[str, str]] = []
        for idx, spec in enumerate(PAGE_SPECS):
            prev_spec = PAGE_SPECS[idx - 1] if idx > 0 else None
            next_spec = PAGE_SPECS[idx + 1] if idx + 1 < len(PAGE_SPECS) else None
            render_doc_page(
                repo_root=repo_root,
                out_dir=out_dir,
                lang=lang,
                spec=spec,
                prev_spec=prev_spec,
                next_spec=next_spec,
                md_to_url=md_to_url,
                search_entries=search_entries,
                mermaid_src=mermaid_src,
                asset_versions=asset_versions,
            )
        search_path = out_dir / "docs" / f"search-{lang}.json"
        search_path.write_text(json.dumps(search_entries, ensure_ascii=False), encoding="utf-8")


def asset_sha_short(path: Path) -> str:
    """Return an 8-character SHA-256 content digest used for cache-busting static JS/CSS URLs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def stamp_homepage_asset_versions(out_dir: Path) -> dict[str, str]:
    """Append `?v=<sha>` query parameters to homepage & docs static asset references so deploys bypass stale browser caches."""
    tracked = (
        "styles.css",
        "cases.js",
        "app.js",
        "docs-assets/docs.css",
        "docs-assets/docs.js",
    )
    versions = {rel: asset_sha_short(out_dir / rel) for rel in tracked}
    index_path = out_dir / "index.html"
    index_html = index_path.read_text(encoding="utf-8")
    for rel in ("styles.css", "cases.js", "app.js"):
        ver = versions[rel]
        index_html = index_html.replace(f'"{rel}"', f'"{rel}?v={ver}"')
    index_path.write_text(index_html, encoding="utf-8")
    return versions


def resolve_mermaid_script(out_dir: Path) -> str:
    """Vendor `mermaid.min.js` into `_site/docs-assets/` (cached locally) so pages avoid third-party CDN latency."""
    cache_file = Path.home() / ".cache" / "forersi" / "site" / "mermaid-11.min.js"
    dest_file = out_dir / "docs-assets" / "mermaid.min.js"
    try:
        if not cache_file.exists() or cache_file.stat().st_size < 100_000:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(MERMAID_CDN_URL, timeout=15) as resp:
                cache_file.write_bytes(resp.read())
        shutil.copy2(cache_file, dest_file)
        return "local"
    except OSError:
        return "cdn"


def page_rel_url(lang: str, slug: str) -> str:
    """Return the site-root-relative directory URL (with trailing slash) for a docs page."""
    base = "docs/" if lang == "en" else "docs/zh/"
    return base if not slug else f"{base}{slug}/"


def root_prefix_for(rel_url: str) -> str:
    """Compute the relative `../` prefix from a page directory URL back to the `_site/` root."""
    depth = len([part for part in rel_url.strip("/").split("/") if part])
    return "../" * depth


def render_doc_page(
    *,
    repo_root: Path,
    out_dir: Path,
    lang: str,
    spec: PageSpec,
    prev_spec: PageSpec | None,
    next_spec: PageSpec | None,
    md_to_url: dict[str, str],
    search_entries: list[dict[str, str]],
    mermaid_src: str,
    asset_versions: dict[str, str],
) -> None:
    """Render one Markdown source file into its full 3-column HTML page and append search records."""
    ui = UI_STRINGS[lang]
    src_rel = spec.src_en if lang == "en" else spec.src_zh
    title = spec.title_en if lang == "en" else spec.title_zh
    group = spec.group_en if lang == "en" else spec.group_zh
    rel_url = page_rel_url(lang, spec.slug)
    root_prefix = root_prefix_for(rel_url)
    alt_lang = "zh" if lang == "en" else "en"
    alt_url = root_prefix + page_rel_url(alt_lang, spec.slug)

    src_path = repo_root / src_rel
    raw_md = src_path.read_text(encoding="utf-8")
    cleaned_md = preprocess_markdown(raw_md, src_rel, lang, root_prefix)

    rendered = markdown.markdown(
        cleaned_md,
        extensions=["fenced_code", "tables", "sane_lists", "md_in_html"],
    )
    rendered, has_mermaid = upgrade_code_and_tables(rendered, ui["copy"])
    rendered = rewrite_html_links(rendered, repo_root, src_path.parent, root_prefix, md_to_url)
    rendered = enhance_list_readability(rendered)
    rendered, toc_items, section_chunks = inject_heading_anchors(rendered)

    if spec.slug == "":
        rendered = inject_overview_hero(rendered, lang, root_prefix, ui)

    for sec_title, sec_id, snippet in section_chunks:
        target = f"{rel_url}#{sec_id}" if sec_id else rel_url
        search_entries.append(
            {
                "title": title,
                "group": group,
                "section": sec_title or title,
                "url": target,
                "text": snippet,
            }
        )

    sidebar_html = build_sidebar_html(lang, spec.slug, root_prefix)
    toc_html = build_toc_html(toc_items, ui["toc"])
    pager_html = build_pager_html(lang, prev_spec, next_spec, root_prefix, ui)
    meta_json = json.dumps(
        {
            "lang": lang,
            "rootPrefix": root_prefix,
            "searchUrl": f"{root_prefix}docs/search-{lang}.json",
            "copyLabel": ui["copy"],
            "copiedLabel": ui["copied"],
            "copyMdLabel": ui["copy_md"],
            "copiedMdLabel": ui["copied_md"],
            "emptySearch": ui["search_empty"],
            "rawMarkdown": raw_md,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    mermaid_script = ""
    if has_mermaid:
        script_url = (
            f"{root_prefix}docs-assets/mermaid.min.js"
            if mermaid_src == "local"
            else MERMAID_CDN_URL
        )
        mermaid_script = f"""
  <script src="{script_url}"></script>
  <script>
    if (window.mermaid) {{
      window.mermaid.initialize({{
        startOnLoad: false,
        theme: "base",
        flowchart: {{ htmlLabels: true, curve: "basis", useMaxWidth: true }},
        themeVariables: {{
          background: "#f8fafc",
          primaryColor: "#eff6ff",
          primaryTextColor: "#0f172a",
          primaryBorderColor: "#1668dc",
          lineColor: "#64748b",
          secondaryColor: "#ffffff",
          tertiaryColor: "#f8fafc",
          fontFamily: '"Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif',
          fontSize: "13px"
        }}
      }});
      window.mermaid.run({{ querySelector: ".mermaid" }});
    }}
  </script>"""

    html_doc = f"""<!DOCTYPE html>
<html lang="{"zh-CN" if lang == "zh" else "en"}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} · {html.escape(ui["site_suffix"])}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
  <link rel="icon" type="image/svg+xml" href="{root_prefix}assets/favicon.svg">
  <link rel="stylesheet" href="{root_prefix}docs-assets/docs.css?v={asset_versions["docs-assets/docs.css"]}">
</head>
<body>
  <header class="docs-topbar">
    <div class="docs-topbar-inner">
      <div class="docs-brand-left">
        <button type="button" class="mobile-menu-btn" id="mobile-menu-btn" aria-label="Menu">
          <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8">
            <path d="M3 5.5h14M3 10h14M3 14.5h14" stroke-linecap="round"/>
          </svg>
        </button>
        <a href="{root_prefix}" class="docs-brand" aria-label="ForeRSI Home">
          <img src="{root_prefix}assets/forersi-light.png" alt="ForeRSI">
        </a>
        <a href="{root_prefix}{page_rel_url(lang, "")}" class="docs-badge">{html.escape(ui["badge"])}</a>
      </div>

      <button type="button" class="search-trigger" id="search-trigger">
        <span class="search-trigger-left">
          <svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8">
            <circle cx="8.8" cy="8.8" r="5.5"/><path d="M13 13l4 4" stroke-linecap="round"/>
          </svg>
          <span class="search-trigger-label">{html.escape(ui["search_placeholder"])}</span>
        </span>
        <span class="search-kbd">⌘K</span>
      </button>

      <div class="docs-top-actions">
        <a href="{root_prefix}" class="pill-btn home-pill">{html.escape(ui["home"])}</a>
        <a href="{alt_url}" class="pill-btn lang-pill">{html.escape(ui["lang_switch"])}</a>
        <a href="https://github.com/shiweijiezero/fore-rsi" target="_blank" rel="noopener" class="pill-btn gh-pill" aria-label="GitHub">
          <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true">
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/>
          </svg>
          <span class="gh-label">GitHub</span>
        </a>
      </div>
    </div>
  </header>

  <div class="docs-shell">
    <aside class="docs-sidebar" id="docs-sidebar" aria-label="Documentation navigation">
      {sidebar_html}
    </aside>

    <main class="docs-main">
      <div class="doc-eyebrow-bar">
        <span class="doc-breadcrumb">{html.escape(group)}</span>
        <div class="doc-tools">
          <button type="button" class="tool-btn" id="copy-md-btn">{html.escape(ui["copy_md"])}</button>
          <a href="{GITHUB_BLOB_BASE}{src_rel}" target="_blank" rel="noopener" class="tool-btn gh-src">{html.escape(ui["view_gh"])}</a>
        </div>
      </div>

      <article class="prose">
        {rendered}
      </article>

      {pager_html}
    </main>

    <aside class="docs-toc" aria-label="Table of contents">
      {toc_html}
    </aside>
  </div>

  <div class="search-backdrop" id="search-backdrop" hidden>
    <div class="search-modal" role="dialog" aria-modal="true" aria-label="Search documentation">
      <div class="search-input-bar">
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="#64748b" stroke-width="1.8">
          <circle cx="8.8" cy="8.8" r="5.5"/><path d="M13 13l4 4" stroke-linecap="round"/>
        </svg>
        <input type="search" id="search-input" placeholder="{html.escape(ui["search_placeholder"])}" autocomplete="off">
        <span class="search-kbd">ESC</span>
      </div>
      <div class="search-results" id="search-results"></div>
    </div>
  </div>

  <script>window.FORERSI_DOC_META = {meta_json};</script>
  <script src="{root_prefix}docs-assets/docs.js?v={asset_versions["docs-assets/docs.js"]}"></script>{mermaid_script}
</body>
</html>
"""

    target_file = out_dir / rel_url.strip("/") / "index.html"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_doc, encoding="utf-8")


def preprocess_markdown(raw_md: str, src_rel: str, lang: str, root_prefix: str) -> str:
    """Normalize SPDX comments, GitHub language headers, `<details>`, and root README hero HTML."""
    text = re.sub(r"\A<!--[\s\S]*?-->\s*", "", raw_md)
    if src_rel in ("README.md", "README_zh.md"):
        heading = "# ForeRSI 快速开始\n\n" if lang == "zh" else "# ForeRSI Quickstart\n\n"
        text = re.sub(
            r"\A<h1 align=\"center\">[\s\S]*?</h1>(?:\s*<p align=\"center\">[\s\S]*?</p>){1,3}\s*",
            heading,
            text,
        )
        vid_file = "walkthrough_zh.mp4" if lang == "zh" else "walkthrough.mp4"
        video_block = (
            f'<div class="docs-video-bezel">'
            f'<video src="{root_prefix}assets/{vid_file}" autoplay loop muted playsinline preload="metadata"></video>'
            f"</div>"
        )
        text = re.sub(
            r"<p align=\"center\">\s*<img src=\"docs/assets/forersi-demo[^\"]*\"[^>]*>\s*</p>",
            video_block,
            text,
        )
        img_name = "improvement-loop_zh.png" if lang == "zh" else "improvement-loop.png"
        text = re.sub(
            r"<p align=\"center\">\s*<picture>[\s\S]*?improvement-loop[\s\S]*?</picture>\s*</p>",
            f"![Improvement loop](docs/assets/{img_name})",
            text,
        )

    text = re.sub(
        r"(?m)^(English\s*\|\s*\[简体中文\]\([^\)]+\)|\[English\]\([^\)]+\)\s*\|\s*简体中文)\s*$",
        "",
        text,
    )
    text = text.replace("<details>", '<details markdown="1">')
    return text


def highlight_code(code_html: str, lang: str) -> str:
    """Apply calm light-theme token coloring to shell and Python snippets."""
    low = lang.lower()
    if low in ("bash", "sh", "zsh", "shell"):
        out_lines: list[str] = []
        for line in code_html.split("\n"):
            if re.match(r"^\s*#", line):
                out_lines.append(f'<span class="tok-com">{line}</span>')
                continue
            line = re.sub(
                r"^(\s*)(forersi|fore-rsi|frsi|uv|uvx|pip|python|python3|pytest|git|mkdir|kaggle|unzip|pre-commit)\b",
                r'\1<span class="tok-kw">\2</span>',
                line,
            )
            line = re.sub(r"(\s)(--?[a-zA-Z0-9_-]+)", r'\1<span class="tok-flg">\2</span>', line)
            out_lines.append(line)
        return "\n".join(out_lines)
    if low in ("python", "py"):
        out_lines = []
        for line in code_html.split("\n"):
            if re.match(r"^\s*#", line):
                out_lines.append(f'<span class="tok-com">{line}</span>')
                continue
            line = re.sub(
                r"\b(import|from|async|await|def|class|return|if|elif|else|for|while|in|None|True|False)\b",
                r'<span class="tok-kw">\1</span>',
                line,
            )
            out_lines.append(line)
        return "\n".join(out_lines)
    return code_html


def upgrade_code_and_tables(rendered_html: str, copy_label: str) -> tuple[str, bool]:
    """Wrap fenced code blocks into copyable cards, mark Mermaid diagrams, and wrap GFM tables."""
    has_mermaid = False

    def replace_pre(match: re.Match[str]) -> str:
        nonlocal has_mermaid
        cls_attr = match.group(1) or ""
        body = match.group(2)
        lang_match = re.search(r"language-([a-zA-Z0-9_+-]+)", cls_attr)
        code_lang = lang_match.group(1) if lang_match else "text"
        if code_lang.lower() == "mermaid":
            has_mermaid = True
            raw_diagram = html.unescape(body)
            return f'<div class="mermaid-card"><div class="mermaid">{html.escape(raw_diagram, quote=False)}</div></div>'
        colored = highlight_code(body, code_lang)
        label = "" if code_lang == "text" else code_lang
        return (
            f'<div class="code-card">'
            f'<div class="code-card-head"><span class="code-lang">{html.escape(label)}</span>'
            f'<button type="button" class="code-copy-btn">{html.escape(copy_label)}</button></div>'
            f"<pre><code>{colored}</code></pre></div>"
        )

    out = re.sub(
        r"<pre><code(?:\s+class=\"([^\"]*)\")?>([\s\S]*?)</code></pre>", replace_pre, rendered_html
    )
    out = re.sub(
        r"<table>([\s\S]*?)</table>", r'<div class="docs-table-wrap"><table>\1</table></div>', out
    )
    return out, has_mermaid


def enhance_list_readability(rendered_html: str) -> str:
    """Highlight concise lead phrases (`Lead：` or `Lead: `) inside list items for effortless scanning."""

    def format_li(match: re.Match[str]) -> str:
        open_tag, lead, colon, rest = match.group(1), match.group(2), match.group(3), match.group(4)
        if re.search(r"<(?:ul|ol|pre|div|table|blockquote)\b", lead):
            return match.group(0)
        if lead.count("<code") != lead.count("</code>") or lead.count("<a") != lead.count("</a>"):
            return match.group(0)
        plain = html.unescape(re.sub(r"<[^>]+>", "", lead)).strip()
        if not (2 <= len(plain) <= 46) or "\n" in plain:
            return match.group(0)
        return f'{open_tag}<span class="li-lead">{lead}{colon}</span>{rest}'

    return re.sub(
        r"(<li>(?:\s*<p>)?)([^<\n]*(?:<(?:code|a)\b[^>]*>[^<\n]*</(?:code|a)>[^<\n]*)*?)(：|:\s+)([\s\S]*?(?=</li>))",
        format_li,
        rendered_html,
    )


def rewrite_html_links(
    rendered_html: str,
    repo_root: Path,
    src_parent: Path,
    root_prefix: str,
    md_to_url: dict[str, str],
) -> str:
    """Rewrite relative Markdown links and asset paths into clean documentation or GitHub URLs."""

    def replace_attr(match: re.Match[str]) -> str:
        attr, raw_val = match.group(1), match.group(2)
        if raw_val.startswith(("http://", "https://", "mailto:", "#", "data:")):
            return match.group(0)
        if raw_val.endswith(".mp4"):
            return match.group(0)

        path_part, sep, frag = raw_val.partition("#")
        fragment = f"#{slugify_fragment(unquote(frag))}" if sep else ""
        if not path_part:
            return f'{attr}="{fragment}"'

        candidate = (src_parent / unquote(path_part)).resolve()
        try:
            repo_rel = candidate.relative_to(repo_root).as_posix()
        except ValueError:
            return match.group(0)

        if attr == "src" and repo_rel.startswith("docs/assets/"):
            return f'src="{root_prefix}{repo_rel}"'
        if repo_rel in md_to_url:
            return f'href="{root_prefix}{md_to_url[repo_rel]}{fragment}"'
        if candidate.exists():
            return f'href="{GITHUB_BLOB_BASE}{repo_rel}{fragment}" target="_blank" rel="noopener"'
        return match.group(0)

    return re.sub(r'\b(href|src)="([^"]+)"', replace_attr, rendered_html)


def slugify_fragment(text: str) -> str:
    """Build a deterministic URL fragment preserving ASCII and CJK words like GitHub anchors."""
    cleaned = re.sub(r"<[^>]+>", "", html.unescape(text)).strip().lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"[\s_]+", "-", cleaned).strip("-")
    return cleaned or "section"


def inject_heading_anchors(
    rendered_html: str,
) -> tuple[str, list[tuple[int, str, str]], list[tuple[str, str, str]]]:
    """Attach `#` anchor ids to `h2`/`h3` tags and extract TOC items plus search snippets."""
    seen: dict[str, int] = {}
    toc_items: list[tuple[int, str, str]] = []

    def replace_heading(match: re.Match[str]) -> str:
        level = int(match.group(1))
        inner = match.group(2)
        plain = re.sub(r"<[^>]+>", "", html.unescape(inner)).strip()
        base = slugify_fragment(plain)
        count = seen.get(base, 0)
        seen[base] = count + 1
        hid = base if count == 0 else f"{base}-{count}"
        if level in (2, 3):
            toc_items.append((level, hid, plain))
            return f'<h{level} id="{hid}">{inner}<a class="h-anchor" href="#{hid}" aria-label="Anchor">#</a></h{level}>'
        return f'<h{level} id="{hid}">{inner}</h{level}>'

    out = re.sub(r"<h([1-4])>([\s\S]*?)</h\1>", replace_heading, rendered_html)

    chunks: list[tuple[str, str, str]] = []
    parts = re.split(r"(<h[1-3]\s+id=\"[^\"]+\">[\s\S]*?</h[1-3]>)", out)
    cur_title, cur_id = "", ""
    for part in parts:
        hm = re.match(r"<h([1-3])\s+id=\"([^\"]+)\">([\s\S]*?)</h\1>", part)
        if hm:
            cur_id = "" if hm.group(1) == "1" else hm.group(2)
            cur_title = re.sub(r"<a class=\"h-anchor\"[\s\S]*?</a>", "", hm.group(3))
            cur_title = re.sub(r"<[^>]+>", "", html.unescape(cur_title)).strip()
        else:
            plain_body = re.sub(r"<[^>]+>", " ", html.unescape(part))
            plain_body = re.sub(r"\s+", " ", plain_body).strip()
            if plain_body:
                chunks.append((cur_title, cur_id, plain_body[:220]))
    return out, toc_items, chunks


def inject_overview_hero(
    rendered_html: str, lang: str, root_prefix: str, ui: dict[str, str]
) -> str:
    """Insert the live walkthrough video and 2x2 quick-navigation cards below the Overview H1."""
    vid_file = "walkthrough_zh.mp4" if lang == "zh" else "walkthrough.mp4"
    hero_block = f"""
      <div class="docs-overview-hero">
        <div class="docs-video-bezel">
          <video src="{root_prefix}assets/{vid_file}" autoplay loop muted playsinline preload="metadata"></video>
        </div>
        <div class="docs-quick-grid">
          <a class="docs-quick-card" href="{root_prefix}{page_rel_url(lang, "quickstart")}">
            <strong>{html.escape(ui["q1_t"])}</strong>
            <span>{html.escape(ui["q1_d"])}</span>
          </a>
          <a class="docs-quick-card" href="{root_prefix}{page_rel_url(lang, "tasks/kaggle-house-prices")}">
            <strong>{html.escape(ui["q2_t"])}</strong>
            <span>{html.escape(ui["q2_d"])}</span>
          </a>
          <a class="docs-quick-card" href="{root_prefix}{page_rel_url(lang, "guide")}">
            <strong>{html.escape(ui["q3_t"])}</strong>
            <span>{html.escape(ui["q3_d"])}</span>
          </a>
          <a class="docs-quick-card" href="{root_prefix}{page_rel_url(lang, "workflows")}">
            <strong>{html.escape(ui["q4_t"])}</strong>
            <span>{html.escape(ui["q4_d"])}</span>
          </a>
        </div>
      </div>"""
    return re.sub(r"(<h1[^>]*>[\s\S]*?</h1>)", r"\1" + hero_block, rendered_html, count=1)


def build_sidebar_html(lang: str, active_slug: str, root_prefix: str) -> str:
    """Render grouped left-hand sidebar links for the active language."""
    groups: list[tuple[str, list[PageSpec]]] = []
    for spec in PAGE_SPECS:
        gname = spec.group_en if lang == "en" else spec.group_zh
        if not groups or groups[-1][0] != gname:
            groups.append((gname, [spec]))
        else:
            groups[-1][1].append(spec)

    blocks: list[str] = []
    for gname, specs in groups:
        items = []
        for sp in specs:
            label = sp.title_en if lang == "en" else sp.title_zh
            href = root_prefix + page_rel_url(lang, sp.slug)
            cls = ' class="active"' if sp.slug == active_slug else ""
            items.append(f'<li><a href="{href}"{cls}>{html.escape(label)}</a></li>')
        blocks.append(
            f'<div class="nav-group">'
            f'<div class="nav-group-title">{html.escape(gname)}</div>'
            f'<ul class="nav-links">{"".join(items)}</ul>'
            f"</div>"
        )
    return "".join(blocks)


def build_toc_html(toc_items: list[tuple[int, str, str]], heading_label: str) -> str:
    """Render the right-hand 'On this page' table of contents."""
    if not toc_items:
        return ""
    lis = []
    for level, hid, label in toc_items:
        cls = ' class="toc-h3"' if level == 3 else ""
        lis.append(f'<li{cls}><a href="#{hid}">{html.escape(label)}</a></li>')
    return f'<div class="toc-heading">{html.escape(heading_label)}</div><ul class="toc-list">{"".join(lis)}</ul>'


def build_pager_html(
    lang: str,
    prev_spec: PageSpec | None,
    next_spec: PageSpec | None,
    root_prefix: str,
    ui: dict[str, str],
) -> str:
    """Render Previous / Next navigation cards at the bottom of a documentation page."""
    left = "<div></div>"
    right = "<div></div>"
    if prev_spec is not None:
        ptitle = prev_spec.title_en if lang == "en" else prev_spec.title_zh
        left = (
            f'<a class="pager-card prev" href="{root_prefix}{page_rel_url(lang, prev_spec.slug)}">'
            f'<span class="pager-dir">← {html.escape(ui["prev"])}</span>'
            f'<span class="pager-title">{html.escape(ptitle)}</span></a>'
        )
    if next_spec is not None:
        ntitle = next_spec.title_en if lang == "en" else next_spec.title_zh
        right = (
            f'<a class="pager-card next" href="{root_prefix}{page_rel_url(lang, next_spec.slug)}">'
            f'<span class="pager-dir">{html.escape(ui["next"])} →</span>'
            f'<span class="pager-title">{html.escape(ntitle)}</span></a>'
        )
    return f'<nav class="docs-pager" aria-label="Pagination">{left}{right}</nav>'


if __name__ == "__main__":
    main()
