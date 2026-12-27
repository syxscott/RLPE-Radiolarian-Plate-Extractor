"""Table geometry and explicit taxon-based specimen matching helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import AnnotationState
from .naming import card_taxon_parts

BBox = tuple[float, float, float, float]

_TAXON_QUALIFIERS = frozenset(
    {
        "cf",
        "aff",
        "sp",
        "spp",
        "sensu",
        "indet",
        "gr",
        "subsp",
        "var",
        "group",
        "f",
        "?",
    }
)
_SEPARATORS = re.compile(r"[\s\u2010\u2011\u2012\u2013\u2014\u2015-]+")


@dataclass(frozen=True)
class TableColumn:
    key: str
    label: str
    bboxes: dict[int, BBox]


@dataclass(frozen=True)
class TableRow:
    source_label: str
    page_no: int
    bbox: BBox
    match_key: str | None = None

    @property
    def label(self) -> str:
        """Backward-compatible display label; never used for automatic matching."""

        return self.source_label


@dataclass(frozen=True)
class TableDefinition:
    table_id: str
    title: str
    pages: tuple[int, ...]
    columns: tuple[TableColumn, ...]
    rows: tuple[TableRow, ...]
    legend: str


def cell_bbox(
    table: TableDefinition,
    row: TableRow,
    column: TableColumn,
) -> BBox:
    column_bbox = column.bboxes[row.page_no]
    return (
        max(row.bbox[0], column_bbox[0]),
        max(row.bbox[1], column_bbox[1]),
        min(row.bbox[2], column_bbox[2]),
        min(row.bbox[3], column_bbox[3]),
    )


def normalize_taxon(value: str) -> str:
    return _SEPARATORS.sub(" ", value).strip().casefold()


def _taxon_key(value: str) -> tuple[str, str] | None:
    tokens = [
        token
        for token in normalize_taxon(value).split()
        if token.rstrip(".") not in _TAXON_QUALIFIERS
    ]
    if len(tokens) < 2:
        return None
    return tokens[0], tokens[1]


def match_table_rows(
    table: TableDefinition,
    state: AnnotationState,
) -> dict[str, list[str]]:
    cards_by_taxon: dict[tuple[str, str], list[str]] = {}
    for specimen_id, card in state.specimen_cards.items():
        _, genus, species = card_taxon_parts(card)
        key = _taxon_key(f"{genus} {species}")
        if key is not None:
            cards_by_taxon.setdefault(key, []).append(specimen_id)

    matches: dict[str, list[str]] = {}
    for row in table.rows:
        if row.match_key is None:
            continue
        key = _taxon_key(row.match_key)
        if key is None:
            continue
        specimen_ids = cards_by_taxon.get(key)
        if specimen_ids:
            matches[row.source_label] = list(specimen_ids)
    return matches
