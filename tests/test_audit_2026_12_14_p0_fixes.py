"""Regression guards for the 2026-12-14 audit P0 fixes.

Three data-correctness defects, each reproduced before the fix:

1. ``compare_before_after`` credited an EMPTY prediction on a panel the gold
   never annotated, because the left join leaves ``gold_species = NaN`` and
   ``_species_compatible("", "")`` is True. Measured before the fix: one
   unannotated row produced ``match_acc_before == match_acc_after == 1.0``.
2. ``taxon_records_from_matches`` minted one ``taxon_id`` per naming style
   (author citation / subgenus / letter case) - four rows for one species -
   and the ``if taxon_id in seen`` guard then kept whichever arrived first,
   discarding the later row's PBDB taxonomy.
3. ``production/export/export_stage_format.py`` wrote the delivered workbook
   straight to its final path, so an interrupt inside ``wb.close()`` left a
   truncated zip at the delivery path with no rollback.
"""

from __future__ import annotations

from pathlib import Path

from rlpe.converters import taxon_records_from_matches
from rlpe.evaluation.metrics import compare_before_after
from rlpe.types import MatchResult

ROOT = Path(__file__).resolve().parents[1]


def _match(panel_id: str, species: str) -> MatchResult:
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id=panel_id,
        panel_path=None,
        bbox=(0, 0, 10, 10),
        species=species,
        confidence=0.9,
    )


def test_compare_before_after_ignores_rows_without_gold() -> None:
    """An unannotated panel must not be scored as a correct match."""
    predicted = [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": ""}]
    gold = [{"paper_id": "p1", "figure_id": "f1", "panel_id": "2", "species": "Genus a"}]

    result = compare_before_after(predicted, list(predicted), gold)

    assert result["n_samples"] == 0, "a row with no gold annotation is not evaluable"
    assert result["match_acc_before"] == 0.0
    assert result["match_acc_after"] == 0.0


def test_compare_before_after_counts_only_annotated_rows() -> None:
    """The annotated row still scores; the unannotated one drops out."""
    predicted = [
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Genus a"},
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "2", "species": ""},
    ]
    gold = [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Genus a"}]

    result = compare_before_after(predicted, list(predicted), gold)

    assert result["n_samples"] == 1
    assert result["match_acc_before"] == 1.0


def test_one_species_gets_one_taxon_id_across_naming_styles() -> None:
    """Author citation, subgenus and case must not fork the taxon id."""
    styles = [
        "Podocyrtis amphora (Haeckel, 1887)",
        "Podocyrtis amphora Haeckel, 1887",
        "Podocyrtis (Podocyrtites) amphora",
        "PODOCYRTIS amphora",
    ]
    rows = taxon_records_from_matches(
        [_match(str(index + 1), name) for index, name in enumerate(styles)]
    )

    assert len(rows) == 1, f"expected one taxon row, got {len(rows)}"
    assert rows[0]["genus"] == "Podocyrtis"
    assert rows[0]["specific_epithet"] == "amphora"
    assert rows[0]["verbatim_name"] == styles[0], "the raw caption form must survive"


def test_delivered_workbook_is_published_atomically() -> None:
    """The delivery xlsx must be written to a .part file and os.replace'd."""
    source = (ROOT / "production" / "export" / "export_stage_format.py").read_text(encoding="utf-8")

    assert '_part_path = OUT.with_name(OUT.name + ".part")' in source
    assert "xlsxwriter.Workbook(" in source
    assert source.index("_part_path,") < source.index("xlsxwriter.Workbook(") + 120
    assert "os.replace(_part_path, OUT)" in source
    assert "marks_part" in source and "os.replace(marks_part, marks_path)" in source
