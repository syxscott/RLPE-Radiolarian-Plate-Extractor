"""Regression tests for the audit round of 2026-12-14, P2 group ``algo``.

Covers ``evaluation.metrics._norm_species`` trailing-author stripping and
``range_chart_extractor._parse_extraction_response`` per-row confidence
semantics.
"""

from __future__ import annotations

from rlpe.evaluation.metrics import _norm_species
from rlpe.range_chart_extractor import _parse_extraction_response

# --- _norm_species: trailing ICZN author stripping ---------------------------


def test_strips_ampersand_author_block() -> None:
    assert _norm_species("Canoptum poissoni Dumitrica & Kemkin") == "Canoptum poissoni"


def test_strips_single_surname_author() -> None:
    assert _norm_species("Canoptum poissoni Dumitrica") == "Canoptum poissoni"


def test_strips_parenthesised_author_block() -> None:
    assert _norm_species("Hiscocapsa cf. kaminogoensis (Aita)") == "Hiscocapsa cf. kaminogoensis"


def test_strips_comma_year_author_block() -> None:
    assert _norm_species("Genus species Tan, 1973") == "Genus species"


def test_strips_et_al_author_block() -> None:
    assert _norm_species("Genus species Foreman et al.") == "Genus species"


def test_keeps_trinomial_epithet() -> None:
    name = "Genus species subspecies"
    assert _norm_species(name) == name


def test_keeps_informal_lettered_species_distinct() -> None:
    assert _norm_species("Triassocampe sp. A") == "Triassocampe sp. A"
    assert _norm_species("Triassocampe sp. A") != _norm_species("Triassocampe sp. B")


def test_bare_binomial_untouched() -> None:
    assert _norm_species("Canoptum poissoni") == "Canoptum poissoni"


def test_bare_genus_untouched() -> None:
    assert _norm_species("Canoptum") == "Canoptum"


# --- range chart: explicit 0.0 confidence is not promoted --------------------


def _parse(parsed: dict) -> object:
    return _parse_extraction_response(parsed=parsed, paper_id="p1", figure_id="f1")


def test_explicit_zero_confidence_is_preserved() -> None:
    res = _parse({"confidence": 0.9, "species_ranges": [{"species": "X", "confidence": 0.0}]})
    assert res.species_ranges[0].confidence == 0.0


def test_omitted_confidence_inherits_chart_wide() -> None:
    res = _parse({"confidence": 0.9, "species_ranges": [{"species": "X"}]})
    assert res.species_ranges[0].confidence == 0.9


def test_null_confidence_inherits_chart_wide() -> None:
    res = _parse({"confidence": 0.4, "species_ranges": [{"species": "X", "confidence": None}]})
    assert res.species_ranges[0].confidence == 0.4


def test_explicit_confidence_is_clamped() -> None:
    res = _parse({"confidence": 0.9, "species_ranges": [{"species": "X", "confidence": 1.5}]})
    assert res.species_ranges[0].confidence == 1.0


def test_omitted_confidence_without_chart_wide_conf_is_zero() -> None:
    res = _parse({"species_ranges": [{"species": "X"}]})
    assert res.species_ranges[0].confidence == 0.0
