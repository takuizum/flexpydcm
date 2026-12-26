"""Translation of the user documentation with PO files (scripts/docs_i18n.py)."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import polib
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    path = ROOT / "scripts" / "docs_i18n.py"
    spec = importlib.util.spec_from_file_location("docs_i18n", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["docs_i18n"] = module
    spec.loader.exec_module(module)
    return module


i18n = _load()

SAMPLE = """# Title

English | [日本語](page.ja.md)

A paragraph with `code`, $x^2$ and a [link](other.md#part)
that continues on a second line.

- First item with `fit()`
  continued here.
- Second item.

> A quoted paragraph.
> Still the same one.

```python
print("not translated")
```

$$
a = b
$$

<!-- a comment -->
"""


def test_parse_and_render_give_back_the_page() -> None:
    items = i18n.parse(SAMPLE)
    assert i18n.render(items, lambda b: None, page="page", language="en") == SAMPLE


def test_blocks_are_the_paragraphs_headings_items_and_quotes() -> None:
    msgids = [b.msgid for b in i18n.units(i18n.parse(SAMPLE))]
    assert msgids == [
        "Title",
        "A paragraph with `code`, $x^2$ and a [link](other.md#part) that continues on a second "
        "line.",
        "First item with `fit()` continued here.",
        "Second item.",
        "A quoted paragraph. Still the same one.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "!!! note\n    text\n",
        "- item\n\n    !!! note\n        text\n",
        "Text\n    ??? tip\n",
        "---\ntitle: Page\n---\n\n# Title\n",
        "```python\nunclosed\n",
    ],
)
def test_unsupported_markdown_is_not_skipped_silently(text: str) -> None:
    with pytest.raises(i18n.UnsupportedConstructError):
        i18n.parse(text)


def test_mask_protects_code_math_links_and_urls() -> None:
    text = "Use `fit()` with $a^*$ ([docs](guide.md)), see https://example.org/x."
    masked, spans = i18n.mask(text)
    assert masked == "Use <x1/> with <x2/> ([docs]<x3/>), see <x4/>."
    assert spans == ["`fit()`", "$a^*$", "(guide.md)", "https://example.org/x"]
    assert i18n.unmask(masked, spans) == text


def test_placeholders_must_survive_the_translation() -> None:
    assert i18n.placeholders_match("Use <x1/> and <x2/>.", "<x2/> と <x1 /> を使う。")
    assert not i18n.placeholders_match("Use <x1/> and <x2/>.", "<x1/> を使う。")
    assert not i18n.placeholders_match("Use <x1/>.", "<x1/> と <x1/> を使う。")


def test_text_without_words_is_not_translated() -> None:
    assert not i18n.needs_translation("`fit()`")
    assert not i18n.needs_translation("[`CITATION.cff`](../CITATION.cff)")
    assert i18n.needs_translation("Use `fit()` here")


def test_links_to_other_pages_point_to_the_japanese_page() -> None:
    items = i18n.parse(
        "See [theory](theory.md#a), [code](../x.md) and [web](https://a.org/b.md).\n"
    )
    out = i18n.render(items, lambda b: b.msgid, page="p", language="ja")
    assert out == "See [theory](theory.ja.md#a), [code](../x.md) and [web](https://a.org/b.md).\n"


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(i18n, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(i18n, "LOCALE", tmp_path / "locale" / "ja")
    return tmp_path


def _fake(batch: Sequence[object]) -> dict[int, str]:
    return {r.id: f"JA[{r.text}]" for r in batch}  # type: ignore[attr-defined]


def test_translate_writes_fuzzy_drafts_and_the_page_uses_them(workspace: Path) -> None:
    (workspace / "docs" / "page.md").write_text(SAMPLE, encoding="utf-8")
    result = i18n.translate_page("page", _fake)
    assert result == {"todo": 5, "translated": 5, "rejected": 0}
    assert i18n.check_page("page") == {
        "missing": [],
        "fuzzy": [b.msgid for b in i18n.units(i18n.parse(SAMPLE))],
        "stale": [],
    }
    text, missing = i18n.render_ja("page")
    assert missing == []
    assert "# JA[Title]" in text
    assert "[English](page.md) | 日本語" in text
    assert "JA[Use" not in text  # nothing was sent that did not need translating
    assert "[link](other.ja.md#part)" in text  # the link target came back, pointing to Japanese
    assert '```python\nprint("not translated")\n```' in text


def test_a_second_run_translates_only_what_changed_and_keeps_hand_made_edits(
    workspace: Path,
) -> None:
    page = workspace / "docs" / "page.md"
    page.write_text(
        "# Title\n\nFirst paragraph here.\n\nSecond paragraph here.\n", encoding="utf-8"
    )
    i18n.translate_page("page", _fake)
    po = i18n.load_po("page")
    entry = i18n.entries(po)["First paragraph here."]
    entry.msgstr = "最初の段落（人が直した訳）。"
    entry.flags = []
    i18n.save_po("page", po)

    page.write_text(
        "# Title\n\nFirst paragraph here.\n\nSecond paragraph changed here.\n", encoding="utf-8"
    )
    seen: list[object] = []

    def spy(batch: Sequence[object]) -> dict[int, str]:
        seen.extend(batch)
        return _fake(batch)

    result = i18n.translate_page("page", spy)
    assert result["todo"] == 1
    request = seen[0]
    assert request.text == "Second paragraph changed here."  # type: ignore[attr-defined]
    # the old translation of the similar paragraph is offered as a hint
    assert request.previous == "JA[Second paragraph here.]"  # type: ignore[attr-defined]
    table = i18n.entries(i18n.load_po("page"))
    assert table["First paragraph here."].msgstr == "最初の段落（人が直した訳）。"
    assert "fuzzy" not in table["First paragraph here."].flags
    assert "Second paragraph here." not in table  # the old entry is gone


def test_the_hint_survives_a_rejected_draft_and_goes_once_the_page_is_complete(
    workspace: Path,
) -> None:
    page = workspace / "docs" / "page.md"
    page.write_text("Call `fit()` on the data now.\n", encoding="utf-8")
    i18n.translate_page(
        "page", lambda batch: {r.id: "<x1/> を呼ぶ（人が直した訳）。" for r in batch}
    )
    page.write_text("Call `fit()` on the data right now.\n", encoding="utf-8")
    seen: list[object] = []

    def reject(batch: Sequence[object]) -> dict[int, str]:
        seen.extend(batch)
        return {}

    for _ in range(2):  # the second run stands for a retry after a rejected draft
        seen.clear()
        assert i18n.translate_page("page", reject)["rejected"] == 1
        assert seen[0].previous == "<x1/> を呼ぶ（人が直した訳）。"  # type: ignore[attr-defined]
    po = i18n.load_po("page")
    assert [e.msgid for e in po.obsolete_entries()] == ["Call `fit()` on the data now."]
    # The old entry is only a hint: the page does not use it and the check does not report it.
    assert i18n.check_page("page") == {
        "missing": ["Call `fit()` on the data right now."],
        "fuzzy": [],
        "stale": [],
    }
    assert i18n.render_ja("page")[0] == "Call `fit()` on the data right now.\n"

    i18n.translate_page("page", _fake)
    assert i18n.load_po("page").obsolete_entries() == []


def test_a_request_that_fails_leaves_the_file_as_it_was(workspace: Path) -> None:
    page = workspace / "docs" / "page.md"
    page.write_text("First paragraph here.\n", encoding="utf-8")
    i18n.translate_page("page", _fake)
    before = i18n.po_path("page").read_text(encoding="utf-8")
    page.write_text("First paragraph changed here.\n", encoding="utf-8")

    def fail(batch: Sequence[object]) -> dict[int, str]:
        raise RuntimeError("no network")

    with pytest.raises(RuntimeError):
        i18n.translate_page("page", fail)
    assert i18n.po_path("page").read_text(encoding="utf-8") == before


def test_a_paragraph_that_comes_back_gets_its_translation_back(workspace: Path) -> None:
    page = workspace / "docs" / "page.md"
    page.write_text("First paragraph here.\n", encoding="utf-8")
    i18n.translate_page("page", _fake)
    page.write_text("First paragraph changed here.\n", encoding="utf-8")
    i18n.translate_page("page", lambda batch: {})  # no draft: the old entry is kept as a hint
    page.write_text("First paragraph here.\n", encoding="utf-8")
    assert i18n.translate_page("page", lambda batch: {})["todo"] == 0
    assert i18n.render_ja("page") == ("JA[First paragraph here.]\n", [])
    assert i18n.load_po("page").obsolete_entries() == []


def test_a_translation_that_loses_a_placeholder_is_rejected(workspace: Path) -> None:
    (workspace / "docs" / "page.md").write_text("Call `fit()` now.\n", encoding="utf-8")
    result = i18n.translate_page("page", lambda batch: {r.id: "今すぐ呼ぶ。" for r in batch})
    assert result == {"todo": 1, "translated": 0, "rejected": 1}
    assert i18n.check_page("page")["missing"] == ["Call `fit()` now."]


def test_import_ja_and_build_give_back_the_japanese_page(workspace: Path) -> None:
    en = "# Title\n\nSee [theory](theory.md) for `x`.\n\n- Item one.\n"
    ja = "# 題\n\n`x` は[理論](theory.ja.md)を見る。\n\n- 項目一。\n"
    (workspace / "docs" / "page.md").write_text(en, encoding="utf-8")
    (workspace / "docs" / "page.ja.md").write_text(ja, encoding="utf-8")
    po = i18n.import_ja("page")
    assert {e.msgid: e.msgstr for e in po if e.msgid} == {
        "Title": "題",
        "See [theory](theory.md) for `x`.": "`x` は[理論](theory.md)を見る。",
        "Item one.": "項目一。",
    }
    text, missing = i18n.render_ja("page")
    assert missing == []
    assert text == ja


def test_import_ja_refuses_pages_that_do_not_line_up(workspace: Path) -> None:
    (workspace / "docs" / "page.md").write_text("One.\n\nTwo.\n", encoding="utf-8")
    (workspace / "docs" / "page.ja.md").write_text("一つ。\n", encoding="utf-8")
    with pytest.raises(ValueError, match="items"):
        i18n.import_ja("page")


def test_the_system_prompt_carries_the_glossary() -> None:
    prompt = i18n.system_prompt(i18n.load_glossary())
    assert "- attribute -> 属性" in prompt
    assert "Keep these words in English:" in prompt
    assert "だ・である" in prompt


PAGES = sorted(p.stem for p in (ROOT / "locale" / "ja").glob("*.po"))


@pytest.mark.parametrize("page", PAGES)
def test_translation_memory_is_complete_and_current(page: str) -> None:
    report = i18n.check_page(page)
    assert not report["missing"], f"{page}: untranslated {report['missing'][:3]}"
    assert not report["stale"], f"{page}: entries not in the English page {report['stale'][:3]}"


@pytest.mark.parametrize("page", PAGES)
def test_translations_keep_code_math_and_link_targets(page: str) -> None:
    po = polib.pofile(str(ROOT / "locale" / "ja" / f"{page}.po"))
    for entry in po:
        if not entry.msgid or not entry.msgstr:
            continue
        # Sets: a reviewed translation may name the same thing more or less often.
        assert set(i18n.mask(entry.msgid)[1]) == set(i18n.mask(entry.msgstr)[1]), (
            f"{page}: {entry.msgid[:50]!r}"
        )


TABLE = """Intro.

| Feature | Details | Checked |
|---|:---:|--:|
| Item models | 2PL, `Rasch` and a pipe `a\\|b` | ✓ |
  | Indented row | See [theory](theory.md) | |
| Plain | text | no trailing pipe
"""


def test_a_table_is_read_and_written_back_unchanged() -> None:
    items = i18n.parse(TABLE)
    assert i18n.render(items, lambda u: None, page="page", language="en") == TABLE
    assert [type(i).__name__ for i in items] == ["Block", "Raw", "Table", "Raw"]


def test_each_table_cell_with_words_is_an_entry() -> None:
    msgids = [u.msgid for u in i18n.units(i18n.parse(TABLE))]
    assert msgids == [
        "Intro.",
        "Feature",
        "Details",
        "Checked",
        "Item models",
        "2PL, `Rasch` and a pipe `a\\|b`",
        "Indented row",
        "See [theory](theory.md)",
        "Plain",
        "text",
        "no trailing pipe",
    ]


def test_a_translated_table_keeps_its_shape() -> None:
    items = i18n.parse(TABLE)
    out = i18n.render(items, lambda u: f"JA-{u.msgid[:4]}", page="page", language="ja")
    lines = out.split("\n")
    assert lines[2] == "| JA-Feat | JA-Deta | JA-Chec |"
    assert lines[3] == "|---|:---:|--:|"  # the separator row has no words
    assert lines[4].endswith("| ✓ |")  # a cell without words is copied unchanged
    assert lines[5].startswith("  | JA-Inde |")  # the row keeps its indent
    assert not lines[7].endswith("|")  # and its missing trailing pipe


def test_an_escaped_pipe_is_protected_and_does_not_split_a_cell() -> None:
    masked, spans = i18n.mask("pipe a\\|b here")
    assert masked == "pipe a<x1/>b here" and spans == ["\\|"]
    row = i18n.parse("| `x` | a\\|b |\n")[0]
    assert [c.msgid for c in row.rows[0].cells] == ["`x`", "a\\|b"]


def test_a_cell_translation_with_a_pipe_or_a_line_break_is_rejected(workspace: Path) -> None:
    (workspace / "docs" / "page.md").write_text("| Alpha | Beta |\n|---|---|\n", encoding="utf-8")

    def bad(batch: Sequence[object]) -> dict[int, str]:
        return {r.id: "a | b" if r.id == 0 else "two\nlines" for r in batch}  # type: ignore[attr-defined]

    result = i18n.translate_page("page", bad)
    assert result == {"todo": 2, "translated": 0, "rejected": 2}


def test_cells_are_sent_marked_as_table_cells(workspace: Path) -> None:
    (workspace / "docs" / "page.md").write_text(
        "A paragraph.\n\n| Alpha |\n|---|\n", encoding="utf-8"
    )
    seen: list[object] = []

    def spy(batch: Sequence[object]) -> dict[int, str]:
        seen.extend(batch)
        return _fake(batch)

    i18n.translate_page("page", spy)
    assert [r.cell for r in seen] == [False, True]  # type: ignore[attr-defined]


def test_a_wrapped_line_starting_with_a_number_stays_in_its_paragraph() -> None:
    text = "See Kim & Kolen (Journal,\n2003) for more.\n"
    items = i18n.parse(text)
    assert len(items) == 2  # one paragraph (and the empty line after it)
    assert i18n.units(items)[0].msgid == "See Kim & Kolen (Journal, 2003) for more."


def test_list_item_continuation_lines_are_written_back_as_they_were() -> None:
    text = "- An item\nwith a lazy line\n- Another\n  with an indented line\n"
    assert i18n.render(i18n.parse(text), lambda u: None, page="p", language="en") == text


def test_import_ja_reads_tables_and_ignores_blank_lines(workspace: Path) -> None:
    en = "| Name | Notes |\n|---|---|\n| Alpha | Fine |\n\n\nAfter.\n"
    ja = "| 名前 | 備考 |\n|---|---|\n| アルファ | 良い |\n\n後。\n"
    (workspace / "docs" / "page.md").write_text(en, encoding="utf-8")
    (workspace / "docs" / "page.ja.md").write_text(ja, encoding="utf-8")
    po = i18n.import_ja("page")
    assert {e.msgid: e.msgstr for e in po if e.msgid} == {
        "Name": "名前",
        "Notes": "備考",
        "Alpha": "アルファ",
        "Fine": "良い",
        "After.": "後。",
    }
    text, missing = i18n.render_ja("page")
    assert missing == []
    assert text.split("\n")[0] == "| 名前 | 備考 |"


def test_import_ja_says_where_a_table_differs(workspace: Path) -> None:
    (workspace / "docs" / "page.md").write_text("| A | B |\n|---|---|\n", encoding="utf-8")
    (workspace / "docs" / "page.ja.md").write_text("| あ |\n|---|\n", encoding="utf-8")
    with pytest.raises(ValueError, match="table"):
        i18n.import_ja("page")


@pytest.mark.parametrize(
    "path",
    sorted(p for p in (ROOT / "docs").glob("*.md") if not p.name.endswith(".ja.md")),
    ids=lambda p: p.stem,
)
def test_every_page_of_the_site_can_be_read_and_written_back(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    items = i18n.parse(text)
    assert i18n.render(items, lambda u: None, page=path.stem, language="en") == text


def test_numbered_item_after_an_indented_continuation_is_a_new_item() -> None:
    text = "1. First\n   continues.\n2. Second\n   continues.\n"
    items = i18n.parse(text)
    assert [it.first for it in items if isinstance(it, i18n.Block)] == ["1. ", "2. "]
    assert i18n.render(items, lambda b: None, page="page", language="en") == text


CODE = """```python
# A comment that
# goes on
x = "# not a comment"  # behind code
                       # and on

if x:
    y = 1  # 0.5
```
"""


def test_comments_in_python_code_are_translated_and_the_code_is_copied() -> None:
    items = i18n.parse(CODE)
    assert i18n.render(items, lambda u: None, page="page", language="en") == CODE
    assert [u.msgid for u in i18n.units(items)] == [
        "A comment that goes on",
        "behind code and on",
    ]
    out = i18n.render(items, lambda u: "一\n二", page="page", language="ja")
    assert out == CODE.replace("A comment that", "一").replace("goes on", "二").replace(
        "behind code", "一"
    ).replace("and on", "二")


def test_comments_in_indented_code_are_read_at_their_column() -> None:
    text = "- Item\n\n  ```python\n  f(1)  # a comment\n  ```\n"
    items = i18n.parse(text)
    assert [u.msgid for u in i18n.units(items)] == ["Item", "a comment"]
    assert i18n.render(items, lambda u: None, page="page", language="en") == text


def test_links_to_headings_point_to_the_japanese_heading(workspace: Path) -> None:
    pages = {
        "one": ("# One\n\n## Fit it\n\nSee [a](#fit-it).\n", "# 一\n\n## 推定\n\n[a](#推定)。\n"),
        "two": ("# Two\n\nSee [a](one.md#fit-it).\n", "# 二\n\n[a](one.ja.md#推定)。\n"),
    }
    for page, (en, ja) in pages.items():
        (workspace / "docs" / f"{page}.md").write_text(en, encoding="utf-8")
        (workspace / "docs" / f"{page}.ja.md").write_text(ja, encoding="utf-8")
        i18n.import_ja(page)
    # The PO file keeps the English anchor, so a draft with the link copied unchanged works too.
    assert i18n.entries(i18n.load_po("two"))["See [a](one.md#fit-it)."].msgstr == (
        "[a](one.md#fit-it)。"
    )
    for page, (_, ja) in pages.items():
        assert i18n.render_ja(page) == (ja, [])
