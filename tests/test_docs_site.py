"""Checks for the static HTML documentation build in scripts/build_docs.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_build_docs_renders_all_markdown_pages_and_validates_links(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_docs.py"), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    assert (out / "index.html").is_file()
    assert (out / "schema" / "profile-1.0.json").is_file()
    assert (out / "realism" / "table.json").is_file()

    md_files = sorted((ROOT / "docs").rglob("*.md"))
    assert len(md_files) >= 18
    for md_path in md_files:
        rel_html = md_path.relative_to(ROOT / "docs").with_suffix(".html")
        page = out / rel_html
        assert page.is_file(), f"Missing rendered page {rel_html}"
        text = page.read_text(encoding="utf-8")
        assert "<title>" in text
        assert "NoiseVault Docs" in text
