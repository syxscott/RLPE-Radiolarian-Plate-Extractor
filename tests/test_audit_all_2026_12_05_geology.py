"""Regression tests for the 2026-12-05 geology audit fixes."""

from __future__ import annotations

import pytest

from rlpe import paleo_reconstruction as pr
from rlpe.cross_figure_linker import (
    LINK_SOURCE_CROSS_REF,
    LINK_SOURCE_SAMPLE,
    LINK_SOURCE_UNLINKED,
    _build_figure_index,
    _strategy4_cross_refs_match,
    link_species_to_geology,
)
from rlpe.cross_refs import parse_cross_refs
from rlpe.geology_extraction import _extract_first_coord, extract_geology_from_sections
from rlpe.range_chart_extractor import _parse_extraction_response
from rlpe.sample_id_extractor import extract_sample_code_ids, extract_sample_ids


def _panel(paper_id: str = "paper-a", caption: str = "Sample S1", **extra):
    panel = {
        "paper_id": paper_id,
        "figure_id": f"plate_{paper_id}",
        "panel_id": f"panel_{paper_id}",
        "species": "Genus species",
        "caption_snippet": caption,
    }
    panel.update(extra)
    return panel


def _figure(figure_id: str, paper_id: str = "paper-a", **extra):
    figure = {
        "paper_id": paper_id,
        "figure_id": figure_id,
        "figure_type": "strat_column",
        "caption": "",
    }
    figure.update(extra)
    return figure


def test_cross_paper_index_does_not_link_to_other_paper():
    panel = _panel(caption="Sample S1")
    figures = [
        _figure("own_unrelated", caption="No sample identifier here"),
        _figure("other_match", paper_id="paper-b", caption="Sample S1"),
    ]

    result = link_species_to_geology([panel], figures)[0]

    assert result.source == LINK_SOURCE_UNLINKED
    assert result.figure_id is None


def test_same_figure_id_in_two_papers_keeps_separate_indexes():
    panels = [_panel("paper-a"), _panel("paper-b")]
    figures = [
        _figure("strat_1", "paper-a", caption="Sample S1", formation="Own formation"),
        _figure("strat_1", "paper-b", caption="Sample S1", formation="Other formation"),
    ]

    results = link_species_to_geology(panels, figures)

    assert [r.figure_id for r in results] == ["strat_1", "strat_1"]
    assert [r.formation for r in results] == ["Own formation", "Other formation"]


def test_sample_index_preserves_multi_figure_ambiguity():
    panel = _panel(caption="Sample S1")
    figures = [
        _figure("f1", caption="Sample S1"),
        _figure("f2", caption="Sample S1"),
    ]

    result = link_species_to_geology([panel], figures)[0]

    assert result.source == LINK_SOURCE_SAMPLE
    assert result.figure_id == "f1"
    assert result.confidence == 0.9


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("Site U1417, Hole A", ["U1417A"]),
        ("IODP Site U1417", ["U1417"]),
    ],
)
def test_site_hole_code_does_not_emit_bare_site(caption, expected):
    values = [s.value for s in extract_sample_ids(caption) if s.kind == "sample"]
    assert values == expected


def test_range_chart_rejects_inverted_ma_bounds():
    result = _parse_extraction_response(
        parsed={
            "species_ranges": [
                {"species": "Inverted species", "range_top_ma": 10, "range_base_ma": 5},
                {"species": "Valid species", "range_top_ma": 5, "range_base_ma": 10},
            ]
        },
        paper_id="paper-a",
        figure_id="chart_1",
    )

    inverted, valid = result.species_ranges
    assert inverted.range_top_ma is None
    assert inverted.range_base_ma is None
    assert valid.range_top_ma == 5.0
    assert valid.range_base_ma == 10.0


def test_multiple_cross_refs_to_distinct_targets_abstain():
    index = _build_figure_index(
        [
            _figure("f3", figure_number="3"),
            _figure("f4", figure_number="4"),
        ]
    )

    result = _strategy4_cross_refs_match(
        _panel(caption="See Fig. 3 and Fig. 4."),
        index,
    )

    assert result is None


def test_sample_description_and_size_are_not_sample_ids():
    caption = "Sample description: broken. Sample size: 12."

    assert extract_sample_ids(caption) == []
    assert extract_sample_code_ids(caption) == []


def test_lowercase_figure_suffix_is_normalized():
    refs = parse_cross_refs("See Fig. 3a.")

    assert refs[0].target_figure == "Fig. 3A"
    assert refs[0].target_figure_num == "3A"


def test_lowercase_figure_suffix_matches_uppercase_index():
    figure = _figure("strat_3a", figure_number="3A")

    result = link_species_to_geology(
        [_panel(caption="See Fig. 3a.")],
        [figure],
    )[0]

    assert result.source == LINK_SOURCE_CROSS_REF
    assert result.figure_id == "strat_3a"


@pytest.mark.parametrize(
    ("text", "expected_name", "expected_rank"),
    [
        ("Permian Cisuralian radiolarians.", "Cisuralian", "series"),
        ("Carboniferous Mississippian radiolarians.", "Mississippian", "subsystem"),
    ],
)
def test_series_and_subsystem_are_not_demoted_to_period(text, expected_name, expected_rank):
    records = extract_geology_from_sections([{"title": "Geology", "text": text}])

    assert len(records) == 1
    assert records[0].chronostratigraphy == expected_name
    assert records[0].chronostratigraphy_rank == expected_rank


def test_coordinated_periods_remain_separate_records():
    records = extract_geology_from_sections(
        [
            {
                "title": "Geology",
                "text": "Radiolarians of the Triassic and Jurassic periods were collected.",
            }
        ]
    )

    by_age = {record.age: record for record in records}
    assert set(by_age) == {"Triassic", "Jurassic"}
    assert by_age["Triassic"].chronostratigraphy == "Triassic"
    assert by_age["Jurassic"].chronostratigraphy == "Jurassic"


@pytest.mark.parametrize(
    ("text", "expected_age", "expected_top", "expected_base"),
    [
        (
            "Late Jurassic to Early Cretaceous radiolarians.",
            "Late Jurassic to Early Cretaceous",
            100.5,
            161.5,
        ),
        (
            "Late Jurassic and Early Cretaceous radiolarians.",
            "Late Jurassic and Early Cretaceous",
            100.5,
            161.5,
        ),
        ("Middle and Upper Jurassic radiolarians.", "Middle and Upper Jurassic", 143.1, 174.7),
    ],
)
def test_age_range_is_preserved_as_one_range_record(
    text, expected_age, expected_top, expected_base
):
    records = extract_geology_from_sections([{"title": "Geology", "text": text}])

    assert len(records) == 1
    record = records[0]
    assert record.age == expected_age
    assert record.chronostratigraphy == expected_age
    assert record.chronostratigraphy_rank == "range"
    assert record.ma_top == expected_top
    assert record.ma_base == expected_base


def test_geology_layer_accepts_ocr_ordinal_degree_sign():
    lat, lon, start, end, assumed = _extract_first_coord("Coordinates: -35.7º, -110.3º")

    assert lat == -35.7
    assert lon == -110.3
    assert start is not None and end is not None
    assert assumed is False


def test_missing_configured_rotation_file_disables_approximate_reconstruction(
    tmp_path, monkeypatch
):
    missing = tmp_path / "missing.rot"
    monkeypatch.setenv("RLPE_SETON2012_ROT", str(missing))
    monkeypatch.setattr(pr, "_EXTERNAL_MODEL_PLATES", set())

    assert pr.ensure_rotation_source() == 0
    assert pr.reconstruct_paleo_position(37.0, 11.0, 160.0, "Africa") == (None, None)


def test_unconfigured_rotation_source_keeps_embedded_reconstruction(monkeypatch):
    monkeypatch.delenv("RLPE_SETON2012_ROT", raising=False)
    monkeypatch.setattr(pr, "_EXTERNAL_MODEL_PLATES", set())

    lat, lon = pr.reconstruct_paleo_position(37.0, 11.0, 160.0, "Africa")

    assert lat is not None
    assert lon is not None
