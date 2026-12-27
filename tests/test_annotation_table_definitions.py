from __future__ import annotations

import pytest

from rlpe.annotation.models import AnnotationState
from rlpe.annotation.table_definitions import (
    TableColumn,
    TableDefinition,
    TableRow,
    cell_bbox,
    match_table_rows,
    normalize_taxon,
)


def make_table(*rows: TableRow) -> TableDefinition:
    return TableDefinition("TABLE 1", "Table 1", (4,), (), rows, "")


def test_cell_bbox_uses_geometry_for_the_row_page():
    column = TableColumn(
        "1",
        "1",
        {4: (0.2, 0.0, 0.3, 1.0), 5: (0.4, 0.0, 0.5, 1.0)},
    )
    row = TableRow("Genus species", 5, (0.0, 0.4, 1.0, 0.5), match_key="genus species")
    table = TableDefinition("TABLE 1", "Table 1", (4, 5), (column,), (row,), "R rare")

    assert cell_bbox(table, row, column) == (0.4, 0.4, 0.5, 0.5)


def test_cell_bbox_requires_geometry_for_the_row_page():
    column = TableColumn("1", "1", {4: (0.2, 0.0, 0.3, 1.0)})
    row = TableRow("Genus species", 5, (0.0, 0.4, 1.0, 0.5), match_key="genus species")
    table = TableDefinition("TABLE 1", "Table 1", (4, 5), (column,), (row,), "")

    with pytest.raises(KeyError):
        cell_bbox(table, row, column)


def test_match_table_rows_returns_both_cards_for_duplicate_species():
    state = AnnotationState(
        document_id="doc1",
        revision=2,
        specimen_cards={
            "s1": {"genus": "Deflandrecyrtium", "species": "burnabyense"},
            "s2": {"genus": "Deflandrecyrtium", "species": "burnabyense"},
        },
    )
    row = TableRow(
        "Deflandrecyrtium burnabyense Carter n. sp.",
        4,
        (0.0, 0.4, 1.0, 0.5),
        match_key="deflandrecyrtium burnabyense",
    )

    assert match_table_rows(make_table(row), state) == {row.source_label: ["s1", "s2"]}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("  Deflandrecyrtium   burnabyense  ", "deflandrecyrtium burnabyense"),
        ("GENUS\tSPECIES", "genus species"),
        ("Genus-species", "genus species"),
        ("Genus – species", "genus species"),
    ],
)
def test_normalize_taxon_unifies_case_whitespace_and_hyphens(value, expected):
    assert normalize_taxon(value) == expected


def test_match_table_rows_uses_explicit_match_key_and_ignores_author_metadata():
    state = AnnotationState(
        document_id="doc1",
        revision=2,
        specimen_cards={
            "s1": {
                "genus": "Genus",
                "species": "species",
                "author_year": "Author 2020",
                "qualifier": "",
            },
            "s2": {
                "genus": "genus",
                "species": "SPECIES",
                "author_year": "Other 1999",
                "qualifier": "cf.",
            },
            "s3": {"genus": "Othergenus", "species": "species"},
            "s4": {"genus": "Genus", "species": "other"},
        },
    )
    row = TableRow(
        "Genus species (Author, 2020)",
        4,
        (0.0, 0.4, 1.0, 0.5),
        match_key="genus species",
    )

    assert match_table_rows(make_table(row), state) == {row.source_label: ["s1", "s2"]}


def test_match_table_rows_does_not_infer_a_key_from_source_label():
    state = AnnotationState(
        document_id="doc1",
        revision=1,
        specimen_cards={"s1": {"genus": "Genus", "species": "species"}},
    )
    row = TableRow("Genus species (Author, 2020)", 4, (0.0, 0.4, 1.0, 0.5))

    assert match_table_rows(make_table(row), state) == {}


def test_match_table_rows_keeps_near_name_pending_when_key_is_none():
    state = AnnotationState(
        document_id="doc1",
        revision=1,
        specimen_cards={"s1": {"genus": "Genus", "species": "species"}},
    )
    row = TableRow("Genuz species", 4, (0.0, 0.4, 1.0, 0.5), match_key=None)

    assert match_table_rows(make_table(row), state) == {}
