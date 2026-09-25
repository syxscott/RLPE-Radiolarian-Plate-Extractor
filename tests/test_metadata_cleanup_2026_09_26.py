"""2026-09-26 production-audit P2: metadata validity gates.

- looks_like_garbage_title: cover-sheet / filename / placeholder classes
  added for the production run (PII lines, URLs, extended filename
  endings, bullet-only, template placeholders, hex mojibake).
- is_cover_boilerplate / clean_abstract: repository cover sheets (JSTOR
  terms, CNKI) must not pass as abstracts.
- export_common.clean_title_cell / clean_abstract_cell: re-export guard
  for journals written before the fix.

Anti-overfit: rules are generic classes (identifier prefixes, file
extensions, punctuation-only, repository markers); positive fixtures
include CJK titles and short-but-real titles.
"""
import importlib.util
import sys
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parents[1] / "production"

from rlpe.paper_metadata_cleanup import (  # noqa: E402
    clean_abstract,
    is_cover_boilerplate,
    looks_like_garbage_title,
)


def _load_export_common():
    spec = importlib.util.spec_from_file_location(
        "export_common_p2", PROD_DIR / "export_common.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GARBAGE_TITLES = [
    "PII: S0031-0182(02)00529-1",
    "PII 0377-8398(87)90005-3",
    "doi:10.1016/j.dsr2.2005.07.009",
    "https://doi.org/10.1016/j.palwor.2019.06.003",
    "Ruesticyrtidae.cdr",
    "specpubgsl_064_001_0379.TIF",
    "Microsoft Word - Rad 24 Cover.doc",
    "00A Preface 1.pmd",
    "----------------- -------------------",
    "•",
    "• •,",
    'Test "Title"',
    "<96BC8FCC96A290DD92E82D31>",
    "",
    None,
]

REAL_TITLES = [
    "Nassellaires et Sticholonche zanclea (Radiolaria) en Mer Ligurienne",
    "Radiolaria in Surface Sediments of the North Atlantic Ocean",
    "日南層群の層位学的研究",  # CJK title, no Latin letters
    "GIS data",  # short but real
    "美濃帯西部，舟伏山地域の上部三畳系珪質ミクライト",
    "Бореальный триас",  # Cyrillic real title
]


def test_garbage_title_classes():
    for t in GARBAGE_TITLES:
        assert looks_like_garbage_title(t), f"{t!r} should be garbage"


def test_real_titles_survive():
    for t in REAL_TITLES:
        assert not looks_like_garbage_title(t), f"{t!r} should survive"


JSTOR_COVER = (
    "http://www.jstor.org/about/terms.html. JSTOR's Terms and Conditions "
    "of Use provides, in part, that unless you have obtained prior permission, "
    "you may not download an entire issue of a journal or multiple copies of "
    "articles, and you may use content in the JSTOR archive only for your "
    "personal, non-commercial use. Please contact the publisher regarding any "
    "further use of this work."
)
CNKI_COVER = "中国知网 数字出版平台 本文献由《文献》杂志社提供"
REAL_ABSTRACT = (
    "Radiolarian faunas from 36 samples of the upper Triassic Kodori "
    "Formation were studied. Twenty-two species belonging to 14 genera were "
    "identified, including three new species."
)


def test_cover_boilerplate_detection():
    assert is_cover_boilerplate(JSTOR_COVER)
    assert is_cover_boilerplate(CNKI_COVER)
    assert not is_cover_boilerplate(REAL_ABSTRACT)
    assert not is_cover_boilerplate(None)
    assert not is_cover_boilerplate("")


def test_clean_abstract_flags_cover():
    cleaned, reason = clean_abstract(JSTOR_COVER)
    assert cleaned is None
    assert reason == "abstract_is_cover_boilerplate"
    cleaned2, reason2 = clean_abstract(REAL_ABSTRACT)
    assert cleaned2 == REAL_ABSTRACT
    assert reason2 is None


def test_export_cell_guards():
    ec = _load_export_common()
    assert ec.clean_title_cell('Test "Title"') == ""
    assert ec.clean_title_cell("A real radiolarian title") == "A real radiolarian title"
    assert ec.clean_title_cell(None) is None
    assert ec.clean_abstract_cell(JSTOR_COVER) == ""
    assert ec.clean_abstract_cell(REAL_ABSTRACT) == REAL_ABSTRACT
