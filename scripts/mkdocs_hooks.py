"""MkDocs hook: build the site from the same Markdown files that GitHub renders.

- Drop the in-page language switcher line (``English | [日本語](...)``); the site has its own.
- Point links that leave ``docs/`` (``../benchmarks/compare_r.py``) to the file on GitHub.
- Add the Japanese page ``X.ja.md`` built from ``X.md`` and ``locale/ja/X.po`` for every page that
  has a PO file and no committed ``X.ja.md`` (scripts/docs_i18n.py).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

GITHUB_BLOB = "https://github.com/takuizum/flexpydcm/blob/main/"
_SWITCHER = re.compile(
    r"^(English \| \[日本語\]\([^)]*\)|\[English\]\([^)]*\) \| 日本語)\s*$", re.M
)
_OUTSIDE = re.compile(r"\]\(\.\./([^)]+)\)")


def on_page_markdown(markdown: str, **kwargs: Any) -> str:
    """Rewrite one page's Markdown before it is rendered."""
    markdown = _SWITCHER.sub("", markdown, count=1)
    return _OUTSIDE.sub(lambda m: f"]({GITHUB_BLOB}{m.group(1)})", markdown)


def _docs_i18n() -> ModuleType:
    """Load scripts/docs_i18n.py (MkDocs loads this hook outside the import path)."""
    if "docs_i18n" not in sys.modules:
        path = Path(__file__).resolve().with_name("docs_i18n.py")
        spec = importlib.util.spec_from_file_location("docs_i18n", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["docs_i18n"] = module  # dataclasses look the module up by name
        spec.loader.exec_module(module)
    return sys.modules["docs_i18n"]


def on_config(config: Any) -> Any:
    """Build the site from a copy of ``docs/`` that also holds the generated Japanese pages.

    The i18n plugin reads every page from a real file in ``docs_dir``, so the pages built from
    ``locale/ja/X.po`` are written next to the copy of the English pages (``build/docs_site``).
    """
    docs_i18n = _docs_i18n()
    source = Path(config.docs_dir)
    if source.resolve() != docs_i18n.DOCS.resolve():
        return config
    pages = [
        po.stem
        for po in sorted(docs_i18n.LOCALE.glob("*.po"))
        if (source / f"{po.stem}.md").exists() and not (source / f"{po.stem}.ja.md").exists()
    ]
    if not pages:
        return config
    stage = docs_i18n.ROOT / "build" / "docs_site"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(source, stage)
    for page in pages:
        text, _ = docs_i18n.render_ja(page)
        (stage / f"{page}.ja.md").write_text(text, encoding="utf-8")
    config.docs_dir = str(stage)
    config.watch.extend([str(source), str(docs_i18n.LOCALE)])
    return config


def on_serve(server: Any, config: Any, **kwargs: Any) -> Any:
    """Stop ``mkdocs serve`` from watching the staged copy of ``docs/``.

    ``on_config`` rewrites that copy in every build, so watching it would start the next build as
    soon as one ends. The source ``docs/`` and the PO files are watched instead (``config.watch``).
    """
    if Path(config.docs_dir).resolve() != _docs_i18n().DOCS.resolve():
        server.unwatch(config.docs_dir)
    return server
