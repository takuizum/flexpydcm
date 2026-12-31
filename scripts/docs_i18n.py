"""Translate the user documentation with PO files.

``docs/X.md`` is the English original. ``locale/ja/X.po`` is its translation memory: one entry per
block (heading, paragraph, list item, quoted paragraph, comment in Python code) and table cell. The
Japanese page is built from the two, so no ``X.ja.md`` is committed for a translated page.

Commands (run from the repository root)::

    uv run --group docs python scripts/docs_i18n.py translate guide      # machine draft (Gemini)
    uv run --group docs python scripts/docs_i18n.py sync guide           # empty entries, by hand
    uv run --group docs python scripts/docs_i18n.py check [page ...]     # untranslated / fuzzy
    uv run --group docs python scripts/docs_i18n.py import-ja guide      # PO from X.ja.md
    uv run --group docs python scripts/docs_i18n.py build guide          # print the Japanese page

``translate`` reads the API key from the environment variable ``GEMINI_API_KEY``.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import re
import sys
import textwrap
import time
import tokenize
import tomllib
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from token import COMMENT
from typing import TypeGuard

import polib

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LOCALE = ROOT / "locale" / "ja"
GLOSSARY = ROOT / "locale" / "glossary.ja.toml"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
SIMILARITY = 0.6  # an old entry this similar to a new one is offered as its previous translation


class UnsupportedConstructError(ValueError):
    """The page uses Markdown the extractor does not handle yet (admonitions, front matter)."""


@dataclass(frozen=True)
class Block:
    """A translatable block: a heading, paragraph, list item, quoted paragraph or code comment.

    ``first`` and ``rest`` are the markup in front of the first line and of the later lines
    (``"- "`` and ``"  "`` for a list item, ``"> "`` for a quote); ``lines`` hold the text without
    it.
    """

    first: str
    rest: str
    lines: tuple[str, ...]

    @property
    def msgid(self) -> str:
        """The English text with line breaks folded to spaces."""
        return " ".join(line.strip() for line in self.lines)


@dataclass(frozen=True)
class Raw:
    """Lines copied unchanged (code, display math, HTML comments, blank lines)."""

    lines: tuple[str, ...]


@dataclass(frozen=True)
class Switcher:
    """The language switcher line (``English | [日本語](...)``), rebuilt for each language."""

    page_href: str  # the other language's page the line points to


@dataclass(frozen=True)
class Cell:
    """A table cell, as written (with the spaces around the text)."""

    text: str

    @property
    def msgid(self) -> str:
        """The English text of the cell."""
        return self.text.strip()


@dataclass(frozen=True)
class Row:
    """A table row: the cells between the pipes, and whether it ends with a pipe."""

    indent: str
    cells: tuple[Cell, ...]
    trailing_pipe: bool


@dataclass(frozen=True)
class Table:
    """A table; each cell is translated on its own."""

    rows: tuple[Row, ...]


Item = Block | Raw | Switcher | Table
Unit = Block | Cell  # what has a PO entry

_FENCE = re.compile(r"^\s*(```+|~~~+)")
_HEADING = re.compile(r"^(#{1,6} +)(.*)$")
_LIST = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)(.*)$")
_QUOTE = re.compile(r"^(\s*>\s?)(.*)$")
_SWITCHER_EN = re.compile(r"^English \| \[日本語\]\(([^)]*)\)\s*$")
_SWITCHER_JA = re.compile(r"^\[English\]\(([^)]*)\) \| 日本語\s*$")
_COMMENT_OPEN = re.compile(r"^\s*<!--")
_ADMONITION = re.compile(r"^\s*(!!!|\?\?\?)")


def _one_line_math(line: str) -> bool:
    """Return whether ``line`` is a display formula opened and closed on the same line."""
    stripped = line.strip()
    return len(stripped) > 2 and stripped.endswith("$$")


def _interrupts_paragraph(line: str) -> bool:
    """Return whether a list marker starts a new item inside a paragraph (CommonMark rule).

    A bullet does. A numbered item does only when the number is 1, so a wrapped line that begins
    with ``2003) ...`` stays in its paragraph.
    """
    m = _LIST.match(line)
    if not m:
        return False
    number = m.group(1).strip()[:-1]
    return not (number.isdigit() and number != "1")


def _starts_block(line: str, *, in_list: bool = False) -> bool:
    """Return whether ``line`` cannot continue a paragraph (or, with ``in_list``, a list item).

    Inside a list item any list marker starts the next item, whatever its number.
    """
    return bool(
        not line.strip()
        or (in_list and _LIST.match(line))
        or _FENCE.match(line)
        or _HEADING.match(line)
        or _interrupts_paragraph(line)
        or _QUOTE.match(line)
        or _COMMENT_OPEN.match(line)
        or line.lstrip().startswith(("$$", "|"))
        or _ADMONITION.match(line)
    )


def parse(text: str) -> list[Item]:
    """Split a Markdown page into translatable blocks and text copied unchanged.

    Parameters
    ----------
    text : str
        The page, English or Japanese.

    Returns
    -------
    list of Block, Raw or Switcher
        In page order. Joining ``render`` of the items with the original text gives back ``text``.

    Raises
    ------
    UnsupportedConstructError
        For front matter, an admonition or an unclosed fence, code block or comment, so that no
        English text is left in the Japanese page unnoticed.
    """
    lines = text.split("\n")
    if lines[0].rstrip() == "---":
        raise UnsupportedConstructError("line 1: front matter is not supported yet")
    items: list[Item] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if (m := _SWITCHER_EN.match(line)) or (m := _SWITCHER_JA.match(line)):
            items.append(Switcher(m.group(1)))
            i += 1
        elif not line.strip():
            items.append(Raw((line,)))
            i += 1
        elif m := _FENCE.match(line):
            fence = m.group(1)
            j = i + 1
            while j < n and not lines[j].strip().startswith(fence):
                j += 1
            if j == n:
                raise UnsupportedConstructError(f"line {i + 1}: code fence is not closed")
            if line.strip() == f"{fence}python":
                items.append(Raw((line,)))
                items.extend(_python_items(lines[i + 1 : j]))
                items.append(Raw((lines[j],)))
            else:
                items.append(Raw(tuple(lines[i : j + 1])))
            i = j + 1
        elif line.strip().startswith("$$") and not _one_line_math(line):
            j = i + 1
            while j < n and not lines[j].strip().endswith("$$"):
                j += 1
            if j == n:
                raise UnsupportedConstructError(f"line {i + 1}: display math is not closed")
            items.append(Raw(tuple(lines[i : j + 1])))
            i = j + 1
        elif line.strip().startswith("$$"):
            items.append(Raw((line,)))
            i += 1
        elif _COMMENT_OPEN.match(line):
            j = i
            while j < n and "-->" not in lines[j]:
                j += 1
            if j == n:
                raise UnsupportedConstructError(f"line {i + 1}: HTML comment is not closed")
            items.append(Raw(tuple(lines[i : j + 1])))
            i = j + 1
        elif line.lstrip().startswith("|"):
            j = i
            rows = []
            while j < n and lines[j].lstrip().startswith("|"):
                rows.append(_table_row(lines[j]))
                j += 1
            items.append(Table(tuple(rows)))
            i = j
        elif _ADMONITION.match(line):
            raise UnsupportedConstructError(f"line {i + 1}: admonitions are not supported yet")
        elif m := _HEADING.match(line):
            items.append(Block(m.group(1), "", (m.group(2),)))
            i += 1
        elif m := _QUOTE.match(line):
            i = _quote(lines, i, items)
        elif m := _LIST.match(line):
            first = m.group(1)
            body = [m.group(2)]
            j = i + 1
            while j < n and not _starts_block(lines[j], in_list=True):
                body.append(lines[j].strip())
                j += 1
            # Later lines may be indented or not (lazy continuation): keep them as written.
            later = lines[i + 1] if j > i + 1 else None
            rest = " " * len(first) if later is None else later[: len(later) - len(later.lstrip())]
            items.append(Block(first, rest, tuple(body)))
            i = j
        else:
            indent = line[: len(line) - len(line.lstrip())]
            body = [line.strip()]
            j = i + 1
            while j < n and not _starts_block(lines[j]):
                body.append(lines[j].strip())
                j += 1
            items.append(Block(indent, indent, tuple(body)))
            i = j
    return items


def _python_items(code: list[str]) -> list[Item]:
    """Split Python code into its comments (blocks) and the code around them (copied unchanged).

    Comment lines that follow each other at the same column are one block, also when the first
    one stands behind code.
    """
    dedented = textwrap.dedent("\n".join(code))
    margin = max(
        (len(a) - len(b) for a, b in zip(code, dedented.split("\n"), strict=True) if b), default=0
    )
    tokens = tokenize.generate_tokens(io.StringIO(dedented).readline)
    try:
        comments = {t.start[0] - 1: t.start[1] + margin for t in tokens if t.type == COMMENT}
    except (tokenize.TokenError, SyntaxError) as err:
        raise UnsupportedConstructError(f"Python block cannot be read: {err}") from err
    items: list[Item] = []
    k = 0
    while k < len(code):
        column = comments.get(k)
        if column is None or not code[k][column + 1 :].strip():
            items.append(Raw((code[k],)))
            k += 1
            continue
        marker = "# " if code[k][column + 1] == " " else "#"
        rest = " " * column + marker
        first = code[k][:column] + marker
        body = [code[k][len(first) :]]
        k += 1
        while k < len(code) and code[k].startswith(rest) and code[k][len(rest) :].strip():
            body.append(code[k][len(rest) :])
            k += 1
        items.append(Block(first, rest, tuple(body)))
    return items


_CELL_SPLIT = re.compile(r"(?<!\\)\|")


def _table_row(line: str) -> Row:
    """Split a table line into its cells (an escaped pipe stays in its cell)."""
    indent = line[: len(line) - len(line.lstrip())]
    text = line.strip()
    trailing = len(text) > 1 and text.endswith("|") and not text.endswith("\\|")
    inner = text[1:-1] if trailing else text[1:]
    return Row(indent, tuple(Cell(c) for c in _CELL_SPLIT.split(inner)), trailing)


def _quote(lines: list[str], i: int, items: list[Item]) -> int:
    """Add the blockquote starting at ``lines[i]`` to ``items``; return the next line index."""
    n = len(lines)
    j = i
    paragraph: list[str] = []
    prefix = ""

    def flush() -> None:
        if paragraph:
            items.append(Block(prefix, prefix, tuple(paragraph)))
            paragraph.clear()

    while j < n and (m := _QUOTE.match(lines[j])):
        content = m.group(2)
        if _FENCE.match(content) or _LIST.match(content) or content.lstrip().startswith("|"):
            raise UnsupportedConstructError(f"line {j + 1}: code, lists and tables in quotes")
        if content.strip():
            if not paragraph:
                prefix = m.group(1)
            paragraph.append(content.strip())
        else:
            flush()
            items.append(Raw((lines[j],)))
        j += 1
    flush()
    return j


def units(items: Sequence[Item]) -> list[Unit]:
    """Return the blocks and table cells of a parsed page that have words to translate."""
    found: list[Unit] = []
    for item in items:
        if isinstance(item, Block):
            found.append(item)
        elif isinstance(item, Table):
            found.extend(cell for row in item.rows for cell in row.cells)
    return [u for u in found if needs_translation(u.msgid)]


# --- protected spans -------------------------------------------------------------------------

_SPAN = re.compile(
    r"``[^`]+(?:`[^`]+)*``"  # double backticks (may contain a single one)
    r"|`[^`\n]+`"
    r"|\\\|"  # escaped pipe (in a table cell)
    r"|(?<!\$)\$(?!\s)[^$\n]+?(?<!\s)\$(?!\$)"  # inline math
    r"|(?<=\])\([^)\s]*\)"  # link target
    r"|https?://[^\s)<>]*[^\s)<>.,;:]"  # bare URL
)
_PLACEHOLDER = re.compile(r"<x\s*(\d+)\s*/>")


def mask(text: str) -> tuple[str, list[str]]:
    """Replace the spans a translator must not touch by placeholders ``<xN/>``.

    Parameters
    ----------
    text : str
        An English block.

    Returns
    -------
    masked : str
        ``text`` with inline code, ``$...$`` math, link targets and URLs replaced.
    spans : list of str
        The replaced text; placeholder ``<xN/>`` stands for ``spans[N - 1]``.
    """
    spans: list[str] = []

    def take(m: re.Match[str]) -> str:
        spans.append(m.group(0))
        return f"<x{len(spans)}/>"

    return _SPAN.sub(take, text), spans


def unmask(text: str, spans: Sequence[str]) -> str:
    """Put the spans back (inverse of ``mask`` on a translated text)."""
    return _PLACEHOLDER.sub(lambda m: spans[int(m.group(1)) - 1], text)


def _normalize_placeholders(text: str) -> str:
    return _PLACEHOLDER.sub(lambda m: f"<x{m.group(1)}/>", text)


def placeholders_match(source: str, translation: str) -> bool:
    """Return whether a translation keeps exactly the placeholders of its source."""
    find = re.compile(r"<x\d+/>")
    normalized = _normalize_placeholders(translation)
    return Counter(find.findall(source)) == Counter(find.findall(normalized))


def needs_translation(msgid: str) -> bool:
    """Return whether a block has words (not only code, math and links)."""
    masked, _ = mask(msgid)
    return bool(re.search(r"[A-Za-z]{2,}", _PLACEHOLDER.sub("", masked)))


# --- rendering -------------------------------------------------------------------------------

_PAGE_LINK = re.compile(r"\]\(((?![a-z]+:|/|\.\./|#)[^)#\s]*?)(?<!\.ja)\.md((?:#[^)]*)?)\)")


def _link_to_japanese_pages(text: str) -> str:
    """Point links to other pages of the site (``](theory.md)``) at their Japanese version."""
    return _PAGE_LINK.sub(lambda m: f"]({m.group(1)}.ja.md{m.group(2)})", text)


def _link_to_english_pages(text: str) -> str:
    """Inverse of ``_link_to_japanese_pages`` (a stored translation keeps ``.md`` targets)."""
    return re.sub(r"(\]\((?![a-z]+:|/|\.\./|#)[^)#\s]*?)\.ja\.md", r"\1.md", text)


_ANCHOR_LINK = re.compile(r"\]\((?:([\w-]+)(?:\.ja)?\.md)?#([^)\s]+)\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")

Anchors = dict[tuple[str, str], str]


def slug(heading: str) -> str:
    """Return the anchor of a heading, as GitHub and the site (``mkdocs.yml``) make it."""
    text = _LINK.sub(r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _is_heading(item: Item) -> TypeGuard[Block]:
    return isinstance(item, Block) and bool(_HEADING.match(item.first + "x"))


def ja_anchors() -> Anchors:
    """Map the anchor of every heading in ``docs/`` to its anchor in the Japanese page.

    Returns
    -------
    dict
        ``(page, English anchor) -> Japanese anchor``, for the pages that have a PO file.
    """
    anchors: Anchors = {}
    for po in LOCALE.glob("*.po"):
        page = po.stem
        table = entries(load_po(page))
        for item in page_items(page):
            if _is_heading(item) and item.msgid in table and table[item.msgid].msgstr:
                anchors.setdefault((page, slug(item.msgid)), slug(table[item.msgid].msgstr))
    return anchors


def _translate_anchors(text: str, page: str, anchors: Anchors) -> str:
    """Point links to a heading (``](#fitting)``) at the anchor in the other language's page."""

    def replace(m: re.Match[str]) -> str:
        target = anchors.get((m.group(1) or page, m.group(2)), m.group(2))
        return f"{m.group(0)[: m.start(2) - m.start(0)]}{target})"

    return _ANCHOR_LINK.sub(replace, text)


def _block_lines(block: Block, text: str) -> list[str]:
    lines = text.split("\n")
    return [(block.first if k == 0 else block.rest) + line for k, line in enumerate(lines)]


def render(
    items: Sequence[Item],
    translate: Callable[[Unit], str | None],
    *,
    page: str,
    language: str,
) -> str:
    """Write a page from its items, translating the blocks.

    Parameters
    ----------
    items : sequence of Block, Raw, Switcher or Table
        Parsed English page.
    translate : callable
        Gives the translation of a block, or ``None`` to keep the English text.
    page : str
        The page's file stem (``"guide"``), for the language switcher line.
    language : {"en", "ja"}
        The language being written; picks the switcher line and the link targets.
    """
    out: list[str] = []
    for item in items:
        if isinstance(item, Raw):
            out.extend(item.lines)
        elif isinstance(item, Switcher):
            if language == "ja":
                out.append(f"[English]({Path(page).name}.md) | 日本語")
            else:
                out.append(f"English | [日本語]({item.page_href})")
        elif isinstance(item, Table):
            for row in item.rows:
                parts = []
                for cell in row.cells:
                    text = None
                    if language == "ja" and needs_translation(cell.msgid):
                        text = translate(cell)
                    parts.append(
                        cell.text if text is None else f" {_link_to_japanese_pages(text)} "
                    )
                out.append(row.indent + "|" + "|".join(parts) + ("|" if row.trailing_pipe else ""))
        else:
            text = translate(item) if language == "ja" and needs_translation(item.msgid) else None
            if text is None:
                out.extend(
                    (item.first if k == 0 else item.rest) + ln for k, ln in enumerate(item.lines)
                )
            else:
                out.extend(_block_lines(item, _link_to_japanese_pages(text)))
    return "\n".join(out)


# --- PO files --------------------------------------------------------------------------------


def po_path(page: str) -> Path:
    """Return the path of a page's PO file."""
    return LOCALE / f"{page}.po"


def load_po(page: str) -> polib.POFile:
    """Read a page's PO file, or return an empty one."""
    path = po_path(page)
    if path.exists():
        return polib.pofile(str(path), wrapwidth=0)
    po = polib.POFile()
    po.metadata = {
        "Project-Id-Version": "flexpydcm docs",
        "Language": "ja",
        "MIME-Version": "1.0",
        "Content-Type": "text/plain; charset=UTF-8",
        "Content-Transfer-Encoding": "8bit",
    }
    return po


def save_po(page: str, po: polib.POFile) -> None:
    """Write a page's PO file."""
    path = po_path(page)
    path.parent.mkdir(parents=True, exist_ok=True)
    po.wrapwidth = 0
    po.save(str(path))


def sync(po: polib.POFile, page_blocks: Sequence[Unit]) -> dict[str, str]:
    """Make the PO entries match the page's blocks, in page order.

    An entry whose text is no longer in the page is kept as an obsolete entry (``#~`` in the
    file) when it has a translation, so that its translation can be offered as a hint in this run
    and in later ones; ``translate_page`` removes the obsolete entries once every entry of the
    page has a translation. An obsolete entry whose text is in the page again becomes a normal
    entry, with its translation.

    Returns
    -------
    dict
        The translations of the obsolete entries (msgid -> msgstr), to offer as hints for similar
        new entries.
    """
    old = {e.msgid: e for e in po}
    wanted: list[str] = []
    for b in page_blocks:
        if b.msgid not in wanted:
            wanted.append(b.msgid)
    current = [old[m] if m in old else polib.POEntry(msgid=m, msgstr="") for m in wanted]
    for entry in current:
        entry.obsolete = False
    kept = set(wanted)
    obsolete = [e for m, e in old.items() if m not in kept and e.msgstr]
    for entry in obsolete:
        entry.obsolete = True
    del po[:]
    po.extend(current + obsolete)
    return {e.msgid: e.msgstr for e in obsolete}


def _drop_obsolete(po: polib.POFile) -> None:
    """Remove the obsolete entries (the hints) from a PO file."""
    po[:] = [e for e in po if not e.obsolete]


def entries(po: polib.POFile) -> dict[str, polib.POEntry]:
    """Return the entries of a PO file by msgid (without the obsolete ones)."""
    return {e.msgid: e for e in po if not e.obsolete}


def page_items(page: str) -> list[Item]:
    """Parse the English page ``docs/<page>.md``."""
    return parse((DOCS / f"{page}.md").read_text(encoding="utf-8"))


def render_ja(page: str, *, strict: bool = False) -> tuple[str, list[str]]:
    """Build the Japanese page from the English page and its PO file.

    Parameters
    ----------
    page : str
        The page's path under ``docs/`` without ``.md`` (``"guide"``).
    strict : bool, default False
        Raise if a block has no translation; otherwise it keeps its English text.

    Returns
    -------
    text : str
        The Japanese page.
    missing : list of str
        The msgids that had no translation.
    """
    items = page_items(page)
    table = entries(load_po(page))
    anchors = ja_anchors()
    missing: list[str] = []

    def translate(unit: Unit) -> str | None:
        entry = table.get(unit.msgid)
        if entry is None or not entry.msgstr:
            missing.append(unit.msgid)
            return None
        return _translate_anchors(entry.msgstr, page, anchors)

    text = render(items, translate, page=page, language="ja")
    if strict and missing:
        raise ValueError(f"{page}: {len(missing)} blocks without translation")
    return text, missing


def check_page(page: str) -> dict[str, list[str]]:
    """Compare a page's PO file with the English page (without writing anything).

    Returns
    -------
    dict
        ``missing`` (no translation), ``fuzzy`` (machine draft not yet reviewed) and ``stale``
        (in the PO file but not in the page, and not marked obsolete) msgids.
    """
    page_blocks = units(page_items(page))
    table = entries(load_po(page))
    ids = [b.msgid for b in page_blocks]
    return {
        "missing": [m for m in ids if m not in table or not table[m].msgstr],
        "fuzzy": [m for m in ids if m in table and table[m].msgstr and "fuzzy" in table[m].flags],
        "stale": [m for m in table if m not in ids],
    }


# --- migration from an existing Japanese page ------------------------------------------------


def _describe(item: Item) -> str:
    if isinstance(item, Block):
        return f"{item.first.strip() or 'paragraph'} {item.msgid[:50]!r}"
    if isinstance(item, Table):
        return f"table of {len(item.rows)} rows, first row {item.rows[0].cells[0].msgid[:30]!r}"
    if isinstance(item, Switcher):
        return "language switcher"
    return f"raw {item.lines[0][:50]!r}"


def _where(en: Sequence[Item], ja: Sequence[Item]) -> str:
    """Say where two parsed pages stop lining up (the first difference in their structure)."""

    def shape(item: Item) -> tuple[str, str]:
        if isinstance(item, Block):
            return ("block", item.first)
        if isinstance(item, Table):
            return ("table", str(len(item.rows)))
        return (type(item).__name__, "")

    matcher = difflib.SequenceMatcher(
        None, [shape(i) for i in en], [shape(i) for i in ja], autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            left = _describe(en[i1]) if i1 < len(en) else "(end)"
            right = _describe(ja[j1]) if j1 < len(ja) else "(end)"
            return (
                f"first difference at English item {i1} (to {i2}) / Japanese item {j1} (to {j2}):"
                f" {left} <-> {right}"
            )
    return "no structural difference found"


def import_ja(page: str) -> polib.POFile:
    """Make a page's PO file from its existing Japanese page ``docs/<page>.ja.md``.

    The two pages must have the same structure (same blocks with the same markup, one to one).

    Raises
    ------
    ValueError
        If they do not line up; the message says where.
    """

    def significant(items: Sequence[Item]) -> list[Item]:
        """Leave out blank lines: the English and Japanese pages may space blocks differently."""
        return [
            i for i in items if not (isinstance(i, Raw) and not any(x.strip() for x in i.lines))
        ]

    en = significant(page_items(page))
    ja = significant(parse((DOCS / f"{page}.ja.md").read_text(encoding="utf-8")))
    if len(en) != len(ja):
        raise ValueError(
            f"{page}: {len(en)} items in English, {len(ja)} in Japanese; {_where(en, ja)}"
        )
    # A stored translation keeps the English anchors; the build puts the Japanese ones in.
    english = {(name, ja_slug): en_slug for (name, en_slug), ja_slug in ja_anchors().items()}
    english |= {
        (page, slug(b.msgid)): slug(a.msgid)
        for a, b in zip(en, ja, strict=True)
        if _is_heading(a) and _is_heading(b)
    }
    po = load_po(page)
    del po[:]
    seen: dict[str, str] = {}

    def add(msgid: str, text: str) -> None:
        text = _translate_anchors(_link_to_english_pages(text), page, english)
        if msgid in seen and seen[msgid] != text:
            print(f"warning: {page}: {msgid[:40]!r} has two translations; keeping the first")
        elif msgid not in seen:
            seen[msgid] = text
            po.append(polib.POEntry(msgid=msgid, msgstr=text))

    for k, (a, b) in enumerate(zip(en, ja, strict=True)):
        if type(a) is not type(b):
            raise ValueError(f"{page}: item {k} differs in kind ({type(a).__name__})")
        if isinstance(a, Block) and isinstance(b, Block):
            if a.first != b.first:
                raise ValueError(f"{page}: item {k} ({a.msgid[:40]!r}) differs in markup")
            if needs_translation(a.msgid):
                add(a.msgid, "\n".join(b.lines))
        elif isinstance(a, Table) and isinstance(b, Table):
            if [len(r.cells) for r in a.rows] != [len(r.cells) for r in b.rows]:
                raise ValueError(f"{page}: item {k} (a table) has other rows or cells")
            for row_en, row_ja in zip(a.rows, b.rows, strict=True):
                for cell_en, cell_ja in zip(row_en.cells, row_ja.cells, strict=True):
                    if needs_translation(cell_en.msgid):
                        add(cell_en.msgid, cell_ja.msgid)
    save_po(page, po)
    return po


# --- machine drafts --------------------------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """One block to translate."""

    id: int
    text: str  # masked
    previous: str | None  # a translation of a similar old block (masked as far as it can be)
    before: str  # the preceding block (masked), for context
    after: str  # the following block (masked), for context
    cell: bool = False  # a table cell: one line, no pipe


Translator = Callable[[Sequence[Request]], dict[int, str]]


def load_glossary(path: Path = GLOSSARY) -> dict[str, object]:
    """Read the glossary (fixed terms and words to keep in English)."""
    with path.open("rb") as f:
        return tomllib.load(f)


def system_prompt(glossary: dict[str, object]) -> str:
    """Return the instructions given to the translator."""
    terms = glossary.get("terms", {})
    keep = glossary.get("keep", {})
    assert isinstance(terms, dict) and isinstance(keep, dict)
    lines = [
        "You translate parts of the documentation of a Python library for diagnostic "
        "classification models (cognitive diagnosis models) from English into Japanese. The "
        "readers are researchers and practitioners in psychometrics.",
        "",
        "Rules:",
        "- Write in the plain style (だ・である). Never use です・ます.",
        "- Text like <x1/> is a placeholder for code, a formula, a URL or a link target. Copy "
        "every placeholder exactly once into the translation, unchanged. Do not translate, add "
        "or drop any.",
        "- Keep Markdown markup (**bold**, *italic*, [link text], lists) as in the source.",
        "- Do not translate bibliographic references (authors, year, title, journal).",
        "- Use the same Japanese term for the same English term, as in the glossary below.",
        "- Each item has a number `id`. `previous` (if present) is the translation of an older "
        "version of the same sentence: reuse its wording where the meaning has not changed. "
        "`before` and `after` are the neighbouring blocks, for context only; do not translate "
        "them.",
        "- An item with table_cell true is one cell of a Markdown table: give one short line "
        "and never write the character |.",
        '- Return a JSON array of {"id": number, "translation": string}, one per item.',
        "",
        "Glossary (English -> Japanese):",
    ]
    lines += [f"- {en} -> {ja}" for en, ja in terms.items()]
    words = keep.get("words", [])
    if words:
        lines += ["", "Keep these words in English: " + ", ".join(str(w) for w in words)]
    return "\n".join(lines)


def _api_message(err: urllib.error.HTTPError) -> str:
    """Return the error message the API sent (it never contains the key), shortened."""
    try:
        message = json.load(err)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return "no message"
    return str(message)[:400]


def gemini_translator(model: str, api_key: str, glossary: dict[str, object]) -> Translator:
    """Return a translator that calls the Gemini API (REST, no extra dependency).

    Parameters
    ----------
    model : str
        Model name, for example ``"gemini-3.5-flash-lite"``.
    api_key : str
        The API key (read from ``GEMINI_API_KEY`` by the caller; never printed or stored).
    glossary : dict
        The parsed glossary.
    """
    system = system_prompt(glossary)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def run(batch: Sequence[Request]) -> dict[int, str]:
        payload = [
            {
                k: v
                for k, v in {
                    "id": r.id,
                    "text": r.text,
                    "previous": r.previous,
                    "before": r.before,
                    "after": r.after,
                    "table_cell": r.cell,
                }.items()
                if v
            }
            for r in batch
        ]
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}
            ],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "id": {"type": "INTEGER"},
                            "translation": {"type": "STRING"},
                        },
                        "required": ["id", "translation"],
                    },
                },
            },
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = json.load(response)
                break
            except urllib.error.HTTPError as err:
                if err.code in (429, 500, 503) and attempt < 4:
                    time.sleep(10 * 2**attempt)
                    continue
                raise RuntimeError(
                    f"Gemini API returned HTTP {err.code} (model {model}): {_api_message(err)}"
                ) from None
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return {int(item["id"]): str(item["translation"]) for item in json.loads(text)}

    return run


def translate_page(
    page: str,
    translator: Translator,
    *,
    batch_size: int = 20,
    batch_chars: int = 6000,
    pause: float = 0.0,
    dry_run: bool = False,
) -> dict[str, int]:
    """Fill in the missing translations of a page with machine drafts and save its PO file.

    Parameters
    ----------
    page : str
        The page's path under ``docs/`` without ``.md``.
    translator : callable
        Translates a batch of masked blocks.
    batch_size, batch_chars : int
        Most blocks, and most characters, sent in one request (free tiers limit requests per
        minute).
    pause : float, default 0.0
        Seconds to wait between requests.
    dry_run : bool, default False
        Only count what would be sent; write nothing.

    Returns
    -------
    dict
        ``todo`` (blocks without translation), ``translated`` (drafts written), ``rejected``
        (drafts whose placeholders did not match; left untranslated).

    Notes
    -----
    The translation of a block that left the page stays in the PO file as an obsolete entry until
    every block of the page has a translation (see ``sync``). A draft that is rejected, or a
    request that fails, therefore gets the same hint in the next run.
    """
    page_blocks = units(page_items(page))
    po = load_po(page)
    stale = sync(po, page_blocks)
    table = entries(po)
    context = {
        b.msgid: (
            page_blocks[k - 1].msgid if k else "",
            page_blocks[k + 1].msgid if k + 1 < len(page_blocks) else "",
        )
        for k, b in enumerate(page_blocks)
    }
    cells = {u.msgid for u in page_blocks if isinstance(u, Cell)}
    todo = [m for m, e in table.items() if not e.msgstr]
    result = {"todo": len(todo), "translated": 0, "rejected": 0}
    if dry_run:
        return result
    if not todo:
        _drop_obsolete(po)
        save_po(page, po)
        return result

    requests: list[Request] = []
    spans_of: dict[int, list[str]] = {}
    for k, msgid in enumerate(todo):
        masked, spans = mask(msgid)
        spans_of[k] = spans
        close = difflib.get_close_matches(msgid, list(stale), n=1, cutoff=SIMILARITY)
        previous = stale[close[0]] if close else None
        if previous:
            for s, span in enumerate(spans, start=1):
                previous = previous.replace(span, f"<x{s}/>")
        before, after = context[msgid]
        requests.append(
            Request(
                k, masked, previous, mask(before)[0][:300], mask(after)[0][:300], msgid in cells
            )
        )

    batches: list[list[Request]] = []
    current: list[Request] = []
    size = 0
    for r in requests:
        if current and (len(current) >= batch_size or size + len(r.text) > batch_chars):
            batches.append(current)
            current, size = [], 0
        current.append(r)
        size += len(r.text)
    if current:
        batches.append(current)

    for b, batch in enumerate(batches):
        if b and pause:
            time.sleep(pause)
        got = translator(batch)
        for r in batch:
            text = got.get(r.id, "").strip()
            # In a table cell a line break or an unescaped pipe would break the table.
            bad_cell = r.cell and ("\n" in text or "|" in text)
            if not text or bad_cell or not placeholders_match(r.text, text):
                result["rejected"] += 1
                continue
            entry = table[todo[r.id]]
            entry.msgstr = unmask(_normalize_placeholders(text), spans_of[r.id])
            entry.flags = [*(f for f in entry.flags if f != "fuzzy"), "fuzzy"]
            result["translated"] += 1
        save_po(page, po)  # keep what is done if a later batch fails
    if all(e.msgstr for e in table.values()):
        # Nothing is left to translate, so the old translations are no longer needed as hints.
        _drop_obsolete(po)
        save_po(page, po)
    return result


# --- command line ----------------------------------------------------------------------------


def _pages(names: Sequence[str]) -> list[str]:
    if names:
        return list(names)
    return sorted(p.stem for p in LOCALE.glob("*.po"))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("translate", help="machine draft of the missing translations (Gemini)")
    t.add_argument("pages", nargs="*")
    t.add_argument("--model", default=os.environ.get("FLEXPYDCM_I18N_MODEL", DEFAULT_MODEL))
    t.add_argument("--dry-run", action="store_true", help="count what would be sent; no API call")
    t.add_argument("--pause", type=float, default=6.0, help="seconds between requests")
    s = sub.add_parser("sync", help="add empty entries for new text, to translate by hand")
    s.add_argument("pages", nargs="*")
    c = sub.add_parser("check", help="list untranslated, fuzzy and stale entries")
    c.add_argument("pages", nargs="*")
    i = sub.add_parser("import-ja", help="make the PO file from the existing X.ja.md")
    i.add_argument("pages", nargs="+")
    b = sub.add_parser("build", help="print the Japanese page")
    b.add_argument("page")
    args = parser.parse_args(argv)

    if args.command == "translate":
        translator: Translator = lambda batch: {}  # noqa: E731
        if not args.dry_run:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                print("error: set the environment variable GEMINI_API_KEY", file=sys.stderr)
                return 2
            translator = gemini_translator(args.model, key, load_glossary())
        for page in _pages(args.pages):
            result = translate_page(page, translator, pause=args.pause, dry_run=args.dry_run)
            print(f"{page}: {result}")
        return 0
    if args.command == "sync":
        for page in _pages(args.pages):
            print(f"{page}: {translate_page(page, lambda batch: {})['todo']} to translate")
        return 0
    if args.command == "check":
        bad = False
        for page in _pages(args.pages):
            report = check_page(page)
            print(
                f"{page}: {len(report['missing'])} missing, {len(report['fuzzy'])} fuzzy, "
                f"{len(report['stale'])} stale"
            )
            bad = bad or bool(report["missing"])
        return 1 if bad else 0
    if args.command == "import-ja":
        for page in args.pages:
            print(f"{page}: {len(import_ja(page))} entries")
        return 0
    text, missing = render_ja(args.page)
    sys.stdout.write(text)
    if missing:
        print(f"\nwarning: {len(missing)} blocks without translation", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
