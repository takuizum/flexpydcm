"""Keep the documentation honest, in both languages.

- Every ``python`` block of README, docs/guide, docs/examples and docs/r_users runs, top to bottom,
  in one namespace per file and one test per ``## `` section. The English files run; the
  Japanese ones and docs/index have the same code.
- README and CONTRIBUTING have a Japanese counterpart (``X.ja.md``); the Japanese page of every
  ``docs/X.md`` is built from ``locale/ja/X.po`` (scripts/docs_i18n.py).
- docs/reference documents every public name, with the arguments of the implementation.
- Japanese documents link to Japanese documents, and links to files of the repository exist.
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import inspect
import re
import sys
import warnings
from pathlib import Path
from types import ModuleType

import pytest

import flexpydcm
from flexpydcm import errors

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.M | re.S)
SIGNATURE = re.compile(r"^#+ `([\w.]+)`\n\n```text\n(.*?)\n```", re.M | re.S)
DOCS_SITE = "https://takuizum.github.io/flexpydcm/"
PAGES = sorted({p.name.split(".")[0] for p in (ROOT / "docs").glob("*.md")})
STEMS = ["README", "CONTRIBUTING", *(f"docs/{page}" for page in PAGES)]
RUN_DOCS = ["README.md", "docs/examples.md", "docs/guide.md", "docs/r_users.md"]
REFERENCES = ["docs/reference.md", "docs/reference.ja.md"]


@functools.cache
def _docs_i18n() -> ModuleType:
    if "docs_i18n" not in sys.modules:
        path = ROOT / "scripts" / "docs_i18n.py"
        spec = importlib.util.spec_from_file_location("docs_i18n", path)
        assert spec is not None and spec.loader is not None
        sys.modules["docs_i18n"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules["docs_i18n"]


@functools.cache
def _read(name: str) -> str:
    """Return a document; a Japanese page of docs/ is built from its PO file."""
    page = re.fullmatch(r"docs/(\w+)\.ja\.md", name)
    if page:
        text, missing = _docs_i18n().render_ja(page.group(1))
        assert not missing
        return str(text)
    return (ROOT / name).read_text(encoding="utf-8")


def _code_only(name: str) -> list[list[str]]:
    """Return the lines of every block without comments and blank lines."""
    blocks = []
    for block in BLOCK.findall(_read(name)):
        lines = (re.sub(r"(^|\s+)#.*$", "", line).rstrip() for line in block.splitlines())
        blocks.append([line for line in lines if line])
    return blocks


def _sections(name: str) -> dict[str, list[str]]:
    """Return the ``python`` blocks of a document by the ``## `` heading above them."""
    sections: dict[str, list[str]] = {}
    text = _read(name)
    for match in BLOCK.finditer(text):
        headings = re.findall(r"^## (.+)$", text[: match.start()], re.M)
        sections.setdefault(headings[-1] if headings else "", []).append(match[1])
    return sections


class _Runner:
    """Run the blocks of a document in order, in one namespace, up to a given section."""

    def __init__(self, doc: str) -> None:
        self.doc = doc
        self.namespace: dict[str, object] = {"__name__": f"docs:{doc}"}
        self.todo = [(s, code) for s, blocks in _sections(doc).items() for code in blocks]
        self.n_blocks = len(self.todo)
        self.failed = False

    def run_through(self, section: str) -> None:
        if self.failed:
            pytest.skip("an earlier block of the document failed")
        while any(s == section for s, _ in self.todo):
            i = self.n_blocks - len(self.todo)
            _, code = self.todo.pop(0)
            try:
                exec(
                    compile(code, f"{self.doc}[block {i}]", "exec", dont_inherit=True),
                    self.namespace,
                )
            except Exception as e:
                self.failed = True
                raise AssertionError(f"{self.doc} block {i} failed:\n{code}") from e


@pytest.fixture(scope="module")
def runners() -> dict[str, _Runner]:
    return {doc: _Runner(doc) for doc in RUN_DOCS}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("doc", "section"), [(doc, section) for doc in RUN_DOCS for section in _sections(doc)]
)
def test_code_blocks_run(
    doc: str, section: str, runners: dict[str, _Runner], capsys: pytest.CaptureFixture[str]
) -> None:
    """Run the blocks of one section, after those of the sections before it that did not run yet.

    A section is a test of its own because CI stops a test, and with it the pytest worker, after
    ``TEST_TIMEOUT`` (.github/workflows/ci.yml): the whole guide took longer than that (#234).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", errors.ConvergenceWarning)
        runners[doc].run_through(section)
    capsys.readouterr()


def test_docs_have_only_english_pages_with_a_po_file() -> None:
    assert not list((ROOT / "docs").glob("*.ja.md"))
    assert {p.stem for p in (ROOT / "locale" / "ja").glob("*.po")} == set(PAGES)


@pytest.mark.parametrize("stem", STEMS)
def test_translations_have_the_same_code(stem: str) -> None:
    assert _code_only(f"{stem}.md") == _code_only(f"{stem}.ja.md")


def test_index_has_the_code_of_the_readme() -> None:
    assert _code_only("README.md") == _code_only("docs/index.md")


@pytest.mark.parametrize("doc", REFERENCES)
def test_reference_covers_public_api(doc: str) -> None:
    headings = set(re.findall(r"^#+ `([\w.]+)`$", _read(doc), re.M))
    names = {n for n in flexpydcm.__all__ if n not in ("__version__", "errors", "datasets")}
    assert not (names | set(errors.__all__)) - headings


@pytest.mark.parametrize("doc", REFERENCES)
def test_reference_signatures(doc: str) -> None:
    signatures = SIGNATURE.findall(_read(doc))
    assert signatures
    for name, text in signatures:
        documented = ast.parse(f"def {text.replace(name, 'f', 1)}: ...").body[0]
        assert isinstance(documented, ast.FunctionDef)
        args = documented.args
        named = [*args.args, args.vararg, *args.kwonlyargs, args.kwarg]
        shown = [a.arg for a in named if a is not None]
        obj: object = flexpydcm
        for part in name.split("."):
            obj = getattr(obj, part)
        assert callable(obj)
        actual = [p for p in inspect.signature(obj).parameters if p != "self"]
        assert shown == actual, name


@pytest.mark.parametrize("stem", STEMS)
def test_links(stem: str) -> None:
    japanese = _read(f"{stem}.ja.md").replace(f"[English]({Path(stem).name}.md)", "")
    japanese = re.sub(r"\[English\]\(https://\S+/README\.md\)", "", japanese)
    links = re.findall(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)", japanese)
    assert [link for link in links if not link.endswith(".ja.md")] == []
    site = re.findall(rf"\]\({re.escape(DOCS_SITE)}([^)\s]*)\)", japanese)
    assert [page for page in site if page and not page.startswith("ja/")] == []
    for doc in (f"{stem}.md", f"{stem}.ja.md"):
        for link in re.findall(r"\]\((?!https?://|#)([^)#\s]+)", _read(doc)):
            path = (ROOT / doc).parent / link
            if path.parent == ROOT / "docs":  # Japanese pages are built from the English ones
                path = path.with_name(path.name.replace(".ja.md", ".md"))
            assert path.exists(), f"{doc}: {link}"
