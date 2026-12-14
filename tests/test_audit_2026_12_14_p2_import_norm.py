"""Regression tests for the 2026-12-14 audit, P2 group ``import_norm``.

Covers: ``_extract_authorship`` returning the genus its docstring promises
(P2-9) and ``merge_occurrence_rows`` de-duplicating an occurrence row that
repeats a plate row (P2-10).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe.converters import _extract_authorship  # noqa: E402
from rlpe.table_occurrence import merge_occurrence_rows  # noqa: E402


class TestExtractAuthorshipGenus:
    """P2-9: the first tuple element carries the genus, not ``None``."""

    def test_genus_is_returned_for_a_binomial(self) -> None:
        genus, subgenus, authorship = _extract_authorship("Genus species (Smith, 1900)")
        assert genus == "Genus"
        assert subgenus is None
        assert authorship == "Smith, 1900"

    def test_subgenus_and_authorship_are_unchanged(self) -> None:
        genus, subgenus, authorship = _extract_authorship(
            "Genus (Podocyrtites) species Haeckel, 1887"
        )
        assert (genus, subgenus, authorship) == ("Genus", "Podocyrtites", "Haeckel, 1887")

    def test_postfix_subgenus_still_wins_over_authority(self) -> None:
        genus, subgenus, authorship = _extract_authorship("Podocyrtis amphora (Podocyrtites)")
        assert (genus, subgenus, authorship) == ("Podocyrtis", "Podocyrtites", None)

    def test_lowercase_lead_has_no_genus(self) -> None:
        assert _extract_authorship("genus species") == (None, None, None)

    def test_empty_input_is_still_a_triple(self) -> None:
        assert _extract_authorship("") == (None, None, None)
        assert _extract_authorship(None) == (None, None, None)


def _panel_row(species: str) -> dict:
    return {
        "paper_id": "p1",
        "figure_id": "fig_1",
        "panel_id": "1",
        "species": species,
        "metadata": {"extraction_method": "regex"},
    }


def _occ_row(species: str, **strat) -> dict:
    table_occ = {"section": strat.get("section", ""), "biozone": strat.get("biozone", "")}
    table_occ["range_top_ma"] = strat.get("range_top_ma")
    table_occ["range_base_ma"] = strat.get("range_base_ma")
    return {
        "paper_id": "p1",
        "figure_id": "_table_occ_0001",
        "panel_id": None,
        "species": species,
        "metadata": {"occurrence_source": "range_chart", "table_occ": table_occ},
    }


class TestMergeOccurrenceRows:
    """P2-10: a plate row and an equal occurrence row must not both survive."""

    def test_occurrence_repeating_a_plate_row_is_dropped(self) -> None:
        panel = [_panel_row("Podocyrtis amphora")]
        occ = [_occ_row("  podocyrtis amphora  ")]
        merged, dropped = merge_occurrence_rows(panel, occ)
        assert dropped == 1
        assert merged == panel, "only the occurrence row may be filtered out"

    def test_occurrence_with_stratigraphy_is_kept(self) -> None:
        panel = [_panel_row("Podocyrtis amphora")]
        occ = [_occ_row("Podocyrtis amphora", section="Albian", range_top_ma=100.5)]
        merged, dropped = merge_occurrence_rows(panel, occ)
        assert dropped == 0
        assert len(merged) == 2

    def test_occurrence_versus_occurrence_dedup_still_applies(self) -> None:
        occ = [_occ_row("Genus species"), _occ_row("genus species")]
        merged, dropped = merge_occurrence_rows([], occ)
        assert dropped == 1
        assert len(merged) == 1

    def test_panel_row_without_metadata_does_not_crash(self) -> None:
        panel = [{"paper_id": "p1", "species": "Genus species", "metadata": None}]
        occ = [_occ_row("Genus species")]
        merged, dropped = merge_occurrence_rows(panel, occ)
        assert dropped == 1
        assert len(merged) == 1

    def test_duplicate_plate_rows_are_not_collapsed(self) -> None:
        panel = [_panel_row("Genus species"), _panel_row("Genus species")]
        merged, dropped = merge_occurrence_rows(panel, [])
        assert dropped == 0
        assert len(merged) == 2
