"""Core audit regressions: caption fallback reachability and zero-Ma charts."""

from __future__ import annotations

from pathlib import Path

from rlpe.layout import choose_best_page, find_caption_pages
from rlpe.table_occurrence import rows_from_range_charts, to_gbdb_shape
from rlpe.types import PageRecord


def _page(index: int, text: str) -> PageRecord:
    return PageRecord(
        page_index=index,
        image_path=Path(f"p{index}.png"),
        text=text,
        width=1000,
        height=1000,
        metadata={},
    )


def test_no_caption_match_returns_no_candidates() -> None:
    pages = [_page(0, "body"), _page(1, "more body")]

    assert find_caption_pages(pages, "99") == []


def test_no_caption_match_allows_whole_document_plate_fallback() -> None:
    pages = [
        _page(0, "dense body " * 100),
        _page(1, "dense body " * 100),
        _page(2, "dense body " * 100),
        _page(3, "图版"),
    ]

    best = choose_best_page(pages, "99", "图版 99")

    assert best is not None
    assert best.page_index == 3


def test_range_chart_accepts_zero_ma_boundary() -> None:
    charts = [
        {
            "figure_id": "chart1",
            "species_ranges": [
                {
                    "species": "Genus species",
                    "section": "A",
                    "range_top_ma": 0,
                    "range_base_ma": 2.58,
                }
            ],
        }
    ]

    rows, stats = rows_from_range_charts("p1", charts)

    assert stats["emitted"] == 1
    assert rows[0]["metadata"]["table_occ"]["range_top_ma"] == 0.0
    assert rows[0]["metadata"]["table_occ"]["range_base_ma"] == 2.58


def test_gbdb_shape_preserves_zero_ma_boundary() -> None:
    row = {
        "paper_id": "p1",
        "figure_id": "_table_occ_0001",
        "species": "Genus species",
        "metadata": {"table_occ": {"section": "A", "range_top_ma": 0.0, "range_base_ma": 2.58}},
    }

    assert to_gbdb_shape(row)["_rlpe_age_ma"] == [0.0, 2.58]
