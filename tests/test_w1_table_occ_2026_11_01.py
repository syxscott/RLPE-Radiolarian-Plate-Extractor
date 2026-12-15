"""W1 A13.5 (2026-11-01): table-type paper → occurrence rows.

Fixture rows are VERBATIM-transcribed from the rendered Figure 7
legend of Bak & Bak 2019 (Geological Journal 54:3362-3375,
Pieniny Klippen Belt) — the corpus-survey "table_paper" archetype:
26 radiolarian taxa × Czajakowa section × Buedow Mb, no specimen
micrographs anywhere in the paper. This pins the conversion from
RunOutput range-chart dicts to matches-compatible occurrence rows
and onto GBDB's fossil-table shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rlpe.table_occurrence import (
    TABLE_OCC_PREFIX,
    is_table_occurrence_row,
    merge_occurrence_rows,
    rows_from_range_charts,
    to_gbdb_shape,
)

PAPER = "2225994d55021328"  # Bak & Bak 2019 (matches data/gold_manual slug space)

# Verbatim from Bak & Bak 2019 Figure 7 legend blocks (warm-water
# surface-dwelling group), sections Czajakowa / Niedzica succession.
_BAK_CHART = {
    "figure_id": "od_plate_2225994d55021328_p007_fig07",
    "paper_id": PAPER,
    "caption": "FIGURE 7 Distribution of radiolarian taxa ... Czajakowa section",
    "confidence": 0.82,
    "species_ranges": [
        {
            "species": "Tritrabs ewingi minima",
            "section": "Czajakowa",
            "range_top_ma": 155.3,
            "range_base_ma": 157.3,
            "biozone": "Conoc. Longimarginatus Int. Zone",
            "confidence": 0.9,
        },
        {
            "species": "Tetrafabulis bulbosa",
            "section": "Czajakowa",
            "range_top_ma": 154.1,
            "range_base_ma": 157.3,
            "biozone": "Conoc. Longimarginatus Int. Zone",
            "confidence": 0.85,
        },
        {
            "species": "Praeconocaryomma mammillaria",
            "section": "Czajakowa",
            "range_top_ma": 152.0,
            "range_base_ma": 156.0,
            "biozone": "",
            "confidence": 0.8,
        },
        {
            "species": "Emiluvia salensis",
            "section": "",
            "range_top_ma": None,
            "range_base_ma": None,
            "biozone": "",
            "confidence": 0.7,
        },
        # decoys the converters must reject:
        {"species": "", "section": "Czajakowa", "range_top_ma": 150.0},
        {
            "species": "Hiscocapsa sp.",
            "section": "",
            "range_top_ma": None,
            "range_base_ma": None,
            "biozone": "—",
        },
    ],
}


class TestRowsFromRangeCharts:
    def test_bak_fixture_conversion(self):
        rows, stats = rows_from_range_charts(PAPER, [_BAK_CHART])
        assert stats["charts_seen"] == 1
        assert stats["emitted"] == 3  # two empty-species + no-anchor dropped
        assert stats["dropped_no_species"] == 1
        assert stats["dropped_no_anchor"] == 2
        assert len(rows) == 3
        first = rows[0]
        assert first["figure_id"] == f"{TABLE_OCC_PREFIX}_0001"
        assert first["species"] == "Tritrabs ewingi minima"
        assert first["metadata"]["occurrence_source"] == "range_chart"
        assert first["metadata"]["source_figure_id"] == _BAK_CHART["figure_id"]
        occ = first["metadata"]["table_occ"]
        assert occ["section"] == "Czajakowa"
        assert occ["range_top_ma"] == 155.3
        assert occ["range_base_ma"] == 157.3
        assert occ["chart_confidence"] == 0.82

    def test_degenerate_ma_rejected(self):
        chart = {
            "figure_id": "f1",
            "species_ranges": [
                {"species": "A sp.", "section": "S", "range_top_ma": 12500.0},  # ka axis
                {"species": "B sp.", "section": "S", "range_top_ma": float("nan")},
                {"species": "C sp.", "section": "S", "range_top_ma": "55"},  # ok
            ],
        }
        rows, stats = rows_from_range_charts("p", [chart])
        assert stats["emitted"] == 3  # all have section anchors; only Ma unit sanity is enforced
        ma_values = [r["metadata"]["table_occ"]["range_top_ma"] for r in rows]
        assert 12500.0 not in ma_values  # ka-axis value rejected
        assert None in ma_values  # A: nan rejected -> section anchor, no Ma
        assert 55.0 in ma_values  # C: string "55" coerced

    def test_empty_zone_markers_cleaned(self):
        chart = {
            "figure_id": "f1",
            "species_ranges": [
                {"species": "X sp.", "section": "S", "biozone": "undetermined"},
                {"species": "Y sp.", "section": "S", "biozone": "—"},
                {"species": "Z sp.", "section": "S", "biozone": "UAZ 11"},
            ],
        }
        rows, _ = rows_from_range_charts("p", [chart])
        zones = [r["metadata"]["table_occ"]["biozone"] for r in rows]
        assert zones == ["", "", "UAZ 11"]


class TestMerge:
    def test_dedup_same_species_section(self):
        rows1, _ = rows_from_range_charts(PAPER, [_BAK_CHART])
        rows2, _ = rows_from_range_charts(PAPER, [_BAK_CHART])  # same chart twice
        merged, n_dup = merge_occurrence_rows([], rows1 + rows2)
        assert n_dup == 3
        assert len(merged) == 3

    def test_panel_rows_first_occurrences_after(self):
        panel = [
            {
                "paper_id": PAPER,
                "figure_id": "od_plate_x_pl01",
                "panel_id": "1",
                "species": "Plateia sp.",
            }
        ]
        occ, _ = rows_from_range_charts(PAPER, [_BAK_CHART])
        merged, _ = merge_occurrence_rows(panel, occ)
        assert merged[0]["figure_id"] == "od_plate_x_pl01"
        assert all(is_table_occurrence_row(r) for r in merged[1:])

    def test_no_false_stub_match(self):
        # _table_occ ids must NOT trip the failure-stub filters
        # (those key on _ingestion_* prefixes).
        occ, _ = rows_from_range_charts(PAPER, [_BAK_CHART])
        assert not any((r["figure_id"] or "").startswith("_ingestion") for r in occ)


class TestGbdbShape:
    def test_field_for_field(self):
        occ, _ = rows_from_range_charts(PAPER, [_BAK_CHART])
        occ[0]["metadata"]["paper_metadata"] = {
            "authors": "Bąk, M.; Bąk, K.",
            "year": "2019",
            "title": "Palaeoceanographic regime ... Pieniny Klippen Belt",
            "journal": "Geological Journal",
        }
        occ[0]["metadata"]["formation"] = "Czajakowa Radiolarite Formation"
        g = to_gbdb_shape(occ[0])
        # the 18 GBDB fossil-table fields, verbatim keys:
        for key in (
            "fossil species",
            "FossilGroup",
            "SectionName",
            "Country",
            "Province",
            "County",
            "Village",
            "LongitudeDecimal",
            "LatitudeDecimal",
            "Formation",
            "Lithology",
            "Depth",
            "RefAuthorInfo",
            "RefPublicationYear",
            "RefTitle",
            "RefJournalOrBookTitle",
        ):
            assert key in g, f"missing GBDB field {key}"
        assert g["fossil species"] == "Tritrabs ewingi minima"
        assert g["FossilGroup"] == "Radiolaria"
        assert g["SectionName"] == "Czajakowa"
        assert g["Formation"] == "Czajakowa Radiolarite Formation"
        assert g["RefPublicationYear"] == "2019"
        assert g["_rlpe_age_ma"] == [155.3, 157.3]


class TestEmitter:
    def test_run_output_end_to_end(self, tmp_path):
        run_out = tmp_path / "run_output.json"
        run_out.write_text(
            json.dumps(
                {"run_id": "r1", "range_charts": [_BAK_CHART]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        import subprocess

        r = subprocess.run(
            [
                sys_exec(),
                str(
                    Path(__file__).resolve().parents[1]
                    / "production"
                    / "export"
                    / "emit_table_occurrences.py"
                ),
                str(run_out),
                "--out",
                str(tmp_path / "occ.jsonl"),
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr
        lines = (tmp_path / "occ.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(l) for l in lines if l.strip()]
        assert len(rows) == 3
        assert rows[0]["species"] == "Tritrabs ewingi minima"


def sys_exec() -> str:
    import sys

    return sys.executable
