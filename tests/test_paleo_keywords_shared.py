"""Regression tests for the shared paleo-keyword tables (rlpe.paleo_keywords).

Two modules used to keep separate copies of the paleo-context keyword list
(``geology_extraction._PALEO_KEYWORDS`` for the wide 400-char window and
``geo_coords._PALEO_KEYWORDS_GEO`` for the 120-char prefix). The copies had
drifted: geology only knew American spellings and descriptive forms, so
"in the Palaeogene" / "palaeolatitude" left a paleo coordinate unlabelled on
that path while geo_coords already accepted it.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe import geo_coords, geology_extraction  # noqa: E402
from rlpe.paleo_keywords import (  # noqa: E402
    EXTENDED_PALEO_KEYWORDS,
    GEO_PALEO_KEYWORDS,
    QUALIFIED_PALEO_KEYWORDS,
)


def test_both_modules_use_the_shared_tables():
    assert geology_extraction._PALEO_KEYWORDS is QUALIFIED_PALEO_KEYWORDS
    assert geo_coords._PALEO_KEYWORDS_GEO is GEO_PALEO_KEYWORDS


def test_geo_table_is_a_strict_superset():
    assert set(QUALIFIED_PALEO_KEYWORDS) <= set(GEO_PALEO_KEYWORDS)
    assert set(EXTENDED_PALEO_KEYWORDS) <= set(GEO_PALEO_KEYWORDS)


def test_no_duplicate_keywords():
    assert len(GEO_PALEO_KEYWORDS) == len(set(GEO_PALEO_KEYWORDS))


def test_bare_epoch_names_stay_out_of_qualified_table():
    # audit 2026-09-04 geo-3: bare epoch nouns must not enter the wide-window
    # geology classifier.
    bare = {"cretaceous", "jurassic", "eocene", "miocene", "paleogene", "palaeogene"}
    assert bare.isdisjoint(k.lower().strip() for k in QUALIFIED_PALEO_KEYWORDS)


def test_british_and_french_qualified_forms_classify_as_paleo():
    phrases = (
        "in the Palaeogene",
        "in the Palaeocene",
        "palaeolatitude",
        "pendant le Paléocène",
    )
    for phrase in phrases:
        text = f"{phrase}, the section was located at 38N, 14E"
        age = geology_extraction._classify_coordinate_age(
            text, match_start=len(text) - 6, match_end=len(text)
        )
        assert age == "paleo", f"{phrase!r} should classify as paleo, got {age!r}"


def test_geo_coords_accepts_bare_epoch_spelling():
    text = "the Palaeocene strata crop out at 38.1N, 14.3E"
    assert geo_coords._is_paleo_text(text, text.index("38.1N"))
