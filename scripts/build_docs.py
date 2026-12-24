"""Render the Markdown files under docs/ into static HTML pages for GitHub Pages.

The build uses markdown-it-py (already installed via rich) so it adds no extra
dependency, matches the visual design of site/index.html, rewrites internal links
to .html and repo-root links to GitHub, copies JSON data files, and fails if any
internal link or heading anchor does not resolve.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
REPO_BLOB = "https://github.com/dvgyl/noisevault/blob/main/"
SITE_HOME = "https://dvgyl.github.io/noisevault/"

NAV_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Start",
        (
            ("Overview", "index.html"),
            ("Why NoiseVault", "why-different.md"),
            ("First hardware score", "first-score.md"),
            ("Recipes", "recipes.md"),
            ("Mitiq tutorial", "tutorials/mitiq.md"),
            ("Workshop", "workshop.md"),
            ("Questions", "questions.md"),
        ),
    ),
    (
        "Guides",
        (
            ("Frameworks", "frameworks.md"),
            ("Scoring and compare", "scoring.md"),
            ("Wide circuits and detectors", "wide-and-detectors.md"),
            ("Qubit choice", "qubit-choice.md"),
            ("Calibration history", "history.md"),
            ("Scripting and CLI", "for-scripts.md"),
        ),
    ),
    (
        "Reference",
        (
            ("Profile format 1.x", "profile-format.md"),
            ("Counts format 1.x", "counts-format.md"),
            ("Conventions", "conventions.md"),
            ("Data sources", "data-sources.md"),
            ("Limitations", "limitations.md"),
        ),
    ),
    (
        "Realism",
        (
            ("Realism table", "realism/table.md"),
            ("Simulated demo", "realism/demo.md"),
        ),
    ),
)

STATIC_FILES: tuple[str, ...] = (
    "schema/profile-1.0.json",
    "realism/table.json",
    "realism/demo.json",
)

CSS = """\
:root {
  --bg: #fcfcfa;
  --ink: #1d1c1a;
  --ink-2: #5e5c57;
  --rule: #dddbd5;
  --code: #f3f2ee;
  --ok: #2f5fe0;
  --sans: "Instrument Sans", -apple-system, BlinkMacSystemFont,
    "Segoe UI", Helvetica, Arial, sans-serif;
  --serif: "Literata", Georgia, "Times New Roman", serif;
  --mono: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html { background: var(--bg); color: var(--ink); }
body {
  margin: 0;
  font-family: var(--sans);
  font-size: 16px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--ok); text-decoration: none; }
a:hover { text-decoration: underline; }
.topbar {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 24px;
  background: rgba(252, 252, 250, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--rule);
}
.brand {
  font-weight: 600;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.topbar-links {
  display: flex;
  gap: 18px;
  font-size: 14px;
}
.topbar-links a { color: var(--ink-2); }
.topbar-links a:hover { color: var(--ink); }
.layout {
  display: grid;
  grid-template-columns: 248px minmax(0, 1fr);
  max-width: 1180px;
  margin: 0 auto;
}
.sidebar {
  position: sticky;
  top: 49px;
  align-self: start;
  height: calc(100vh - 49px);
  overflow-y: auto;
  padding: 24px 20px 36px 24px;
  border-right: 1px solid var(--rule);
  font-size: 14px;
}
.nav-group { margin-bottom: 20px; }
.nav-title {
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-2);
  margin: 0 0 8px;
}
.nav-list { list-style: none; margin: 0; padding: 0; }
.nav-list li { margin: 2px 0; }
.nav-list a {
  display: block;
  padding: 4px 8px;
  border-radius: 6px;
  color: var(--ink-2);
}
.nav-list a:hover { background: var(--code); color: var(--ink); text-decoration: none; }
.nav-list a.active { background: var(--code); color: var(--ink); font-weight: 600; }
.content {
  padding: 36px 48px 72px;
  max-width: 840px;
  min-width: 0;
}
h1, h2, h3, h4 {
  font-family: var(--serif);
  font-weight: 500;
  line-height: 1.25;
  letter-spacing: -0.01em;
  scroll-margin-top: 72px;
}
h1 { font-size: 34px; margin: 0 0 16px; }
h2 { font-size: 24px; margin: 36px 0 12px; padding-top: 8px; border-top: 1px solid var(--rule); }
h3 { font-size: 19px; margin: 26px 0 10px; }
p, ul, ol { margin: 0 0 16px; }
li { margin: 4px 0; }
code {
  font-family: var(--mono);
  font-size: 0.875em;
  background: var(--code);
  padding: 2px 5px;
  border-radius: 4px;
}
pre {
  background: var(--code);
  border: 1px solid var(--rule);
  border-radius: 8px;
  padding: 14px 16px;
  overflow-x: auto;
  margin: 0 0 18px;
  line-height: 1.5;
}
pre code { background: none; padding: 0; font-size: 13.5px; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 0 0 20px;
  font-size: 14.5px;
  display: block;
  overflow-x: auto;
}
th, td {
  text-align: left;
  padding: 8px 12px;
  border-bottom: 1px solid var(--rule);
  vertical-align: top;
}
th { font-weight: 600; color: var(--ink); background: var(--code); }
blockquote {
  margin: 0 0 18px;
  padding: 8px 16px;
  border-left: 3px solid var(--rule);
  color: var(--ink-2);
}
hr { border: 0; border-top: 1px solid var(--rule); margin: 28px 0; }
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 14px;
  margin: 20px 0 28px;
}
.card {
  display: block;
  padding: 16px 18px;
  border: 1px solid var(--rule);
  border-radius: 8px;
  background: var(--bg);
  color: var(--ink);
}
.card:hover { border-color: var(--ok); text-decoration: none; }
.card strong { display: block; margin-bottom: 4px; font-weight: 600; }
.card span { display: block; font-size: 14px; color: var(--ink-2); }
.page-footer {
  margin-top: 44px;
  padding-top: 16px;
  border-top: 1px solid var(--rule);
  font-size: 13.5px;
  color: var(--ink-2);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
}
@media (max-width: 860px) {
  .layout { grid-template-columns: 1fr; }
  .sidebar {
    position: static;
    height: auto;
    border-right: 0;
    border-bottom: 1px solid var(--rule);
    padding: 16px 20px;
  }
  .content { padding: 24px 20px 48px; }
}
"""


def github_slug(text: str, seen: dict[str, int]) -> str:
    """Return a GitHub-style heading slug, deduplicating repeated headings."""
    plain = re.sub(r"<[^>]+>", "", text)
    plain = re.sub(r"`([^`]*)`", r"\1", plain).strip().lower()
    slug = re.sub(r"[^\w\s-]", "", plain)
    slug = re.sub(r"\s+", "-", slug)
    count = seen.get(slug, 0)
    seen[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count}"


def md_to_html_rel(rel_md: str) -> str:
    return rel_md[:-3] + ".html" if rel_md.endswith(".md") else rel_md


def relative_href(from_html: str, to_html: str) -> str:
    from_parts = PurePosixPath(from_html).parent.parts
    to_parts = PurePosixPath(to_html).parts
    common = 0
    for a, b in zip(from_parts, to_parts, strict=False):
        if a != b:
            break
        common += 1
    up = ("..",) * (len(from_parts) - common)
    rest = to_parts[common:]
    return "/".join(up + rest) or "index.html"


def resolve_doc_link(current_md: str, href: str) -> str:
    """Rewrite relative Markdown links to HTML and repo-root links to GitHub."""
    parsed = urlsplit(href)
    if parsed.scheme or parsed.netloc or href.startswith("#"):
        return href
    cur_dir = PurePosixPath("docs", current_md).parent
    joined = PurePosixPath(*cur_dir.parts, parsed.path)
    parts: list[str] = []
    for part in joined.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    frag = f"#{parsed.fragment}" if parsed.fragment else ""
    if parts and parts[0] == "docs":
        inner = "/".join(parts[1:])
        target = md_to_html_rel(inner)
        cur_html = md_to_html_rel(current_md)
        return relative_href(cur_html, target) + frag
    repo_rel = "/".join(parts)
    return f"{REPO_BLOB}{repo_rel}{frag}"


def render_markdown(md_text: str, current_md: str) -> tuple[str, str, set[str]]:
    """Render Markdown to HTML, adding GitHub-compatible heading IDs and rewriting links."""
    md = MarkdownIt("commonmark").enable("table").enable("strikethrough")
    tokens = md.parse(md_text)
    seen_slugs: dict[str, int] = {}
    anchors: set[str] = set()
    title = ""

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open" and i + 1 < len(tokens):
            inline = tokens[i + 1]
            heading_text = inline.content.strip()
            if tok.tag == "h1" and not title:
                title = heading_text
            slug = github_slug(heading_text, seen_slugs)
            tok.attrSet("id", slug)
            anchors.add(slug)
        if tok.type == "inline" and tok.children:
            for child in tok.children:
                if child.type == "link_open":
                    href = child.attrGet("href")
                    if isinstance(href, str):
                        child.attrSet("href", resolve_doc_link(current_md, href))
        i += 1

    html_body = md.renderer.render(tokens, md.options, {})
    return title or Path(current_md).stem, html_body, anchors


def build_sidebar(current_html: str) -> str:
    blocks: list[str] = []
    for group_name, items in NAV_GROUPS:
        li_parts: list[str] = []
        for label, target in items:
            target_html = md_to_html_rel(target)
            href = relative_href(current_html, target_html)
            cls = ' class="active"' if target_html == current_html else ""
            li_parts.append(f'<li><a href="{escape(href)}"{cls}>{escape(label)}</a></li>')
        blocks.append(
            f'<div class="nav-group"><p class="nav-title">{escape(group_name)}</p>'
            f'<ul class="nav-list">{"".join(li_parts)}</ul></div>'
        )
    return "".join(blocks)


def render_page(
    *,
    title: str,
    body_html: str,
    current_html: str,
    source_rel: str | None,
) -> str:
    home_href = relative_href(current_html, "index.html")
    sidebar = build_sidebar(current_html)
    source_link = (
        f'<a href="{REPO_BLOB}{escape(source_rel)}">View Markdown source on GitHub</a>'
        if source_rel
        else f'<a href="{REPO_BLOB}docs">Browse docs on GitHub</a>'
    )
    page_title = (
        "NoiseVault Documentation" if current_html == "index.html" else f"{title} - NoiseVault"
    )
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(page_title)}</title>\n"
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600'
        '&family=Literata:opsz,wght@7..72,400;7..72,500&family=Geist+Mono:wght@400&display=swap"'
        ' rel="stylesheet">\n'
        f"<style>\n{CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<header class="topbar">\n'
        f'  <a class="brand" href="{escape(home_href)}">NoiseVault Docs</a>\n'
        '  <nav class="topbar-links">\n'
        f'    <a href="{SITE_HOME}">Project Site</a>\n'
        '    <a href="https://github.com/dvgyl/noisevault">GitHub</a>\n'
        '    <a href="https://pypi.org/project/noisevault/">PyPI</a>\n'
        "  </nav>\n"
        "</header>\n"
        '<div class="layout">\n'
        f'  <aside class="sidebar">{sidebar}</aside>\n'
        '  <main class="content">\n'
        f"{body_html}\n"
        '    <footer class="page-footer">\n'
        "      <span>NoiseVault reference documentation</span>\n"
        f"      {source_link}\n"
        "    </footer>\n"
        "  </main>\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def build_index_body() -> str:
    cards = [
        (
            "Frameworks",
            "frameworks.html",
            "Export one pinned profile to Qiskit Aer, Cirq, PennyLane, or Stim "
            "with an approximation report.",
        ),
        (
            "Profile format 1.x",
            "profile-format.html",
            "Portable JSON schema, units, SHA-256 fingerprints, and vendor field mappings.",
        ),
        (
            "Scoring and compare",
            "scoring.html",
            "Test calibration forecasts against measured device counts "
            "with nv score and nv compare.",
        ),
        (
            "Mitiq tutorial",
            "tutorials/mitiq.html",
            "Run ZNE and PEC offline using pinned calibration profiles and Pauli channels.",
        ),
        (
            "Realism table",
            "realism/table.html",
            "Hardware calibration accuracy results and evidence qualification rules.",
        ),
        (
            "Recipes",
            "recipes.html",
            "Short, runnable examples for drift checks, QEC circuits, custom devices, and CI.",
        ),
    ]
    card_html = "".join(
        f'<a class="card" href="{href}"><strong>{escape(name)}</strong>'
        f"<span>{escape(desc)}</span></a>"
        for name, href, desc in cards
    )
    return (
        "<h1>NoiseVault Documentation</h1>\n"
        "<p>NoiseVault saves the measured calibration of a quantum device on one date as a "
        "portable JSON profile with a SHA-256 fingerprint, builds noise models for Qiskit Aer, "
        "Cirq, PennyLane, and Stim with an explicit report of every approximation, and scores "
        "those forecasts against measured counts.</p>\n"
        f'<div class="cards">{card_html}</div>\n'
        "<h2>Install</h2>\n"
        '<pre><code>pip install "noisevault[qiskit]"</code></pre>\n'
        "<p>Use the sidebar to browse the full guides, file format specifications, "
        "conventions, limitations, and realism results.</p>\n"
    )


class _LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for key, value in attrs:
                if key == "href" and value:
                    self.hrefs.append(value)


def verify_links(out_dir: Path, anchors_by_page: dict[str, set[str]]) -> None:
    """Fail the build if any internal HTML link or heading anchor is broken."""
    root = out_dir.resolve()
    errors: list[str] = []
    for html_path in sorted(root.rglob("*.html")):
        rel = html_path.relative_to(root).as_posix()
        parser = _LinkCollector()
        parser.feed(html_path.read_text(encoding="utf-8"))
        for href in parser.hrefs:
            parsed = urlsplit(href)
            if parsed.scheme or parsed.netloc:
                continue
            target_path = (
                html_path if not parsed.path else (html_path.parent / parsed.path).resolve()
            )
            if not target_path.exists():
                errors.append(f"{rel}: missing target for {href!r}")
                continue
            if parsed.fragment and target_path.suffix == ".html":
                target_rel = target_path.relative_to(root).as_posix()
                valid = anchors_by_page.get(target_rel, set())
                if parsed.fragment not in valid:
                    errors.append(f"{rel}: missing anchor #{parsed.fragment} in {target_rel}")
    if errors:
        raise RuntimeError("Broken documentation links:\n" + "\n".join(errors))


def build_docs(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    anchors_by_page: dict[str, set[str]] = {}

    index_html = render_page(
        title="NoiseVault Documentation",
        body_html=build_index_body(),
        current_html="index.html",
        source_rel=None,
    )
    index_path = out_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    written.append(index_path)
    anchors_by_page["index.html"] = {"install"}

    for md_path in sorted(DOCS_DIR.rglob("*.md")):
        rel_md = md_path.relative_to(DOCS_DIR).as_posix()
        rel_html = md_to_html_rel(rel_md)
        title, body_html, anchors = render_markdown(md_path.read_text(encoding="utf-8"), rel_md)
        page_html = render_page(
            title=title,
            body_html=body_html,
            current_html=rel_html,
            source_rel=f"docs/{rel_md}",
        )
        dest = out_dir / rel_html
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page_html, encoding="utf-8")
        written.append(dest)
        anchors_by_page[rel_html] = anchors

    for static_rel in STATIC_FILES:
        src = DOCS_DIR / static_rel
        if src.exists():
            dest = out_dir / static_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            written.append(dest)

    verify_links(out_dir, anchors_by_page)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build NoiseVault HTML documentation.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    args = parser.parse_args(argv)
    written = build_docs(args.out)
    print(f"Built {len(written)} documentation files into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
