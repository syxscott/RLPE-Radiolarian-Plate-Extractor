"""Focused behavioral coverage for the geology enrichment mixin."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from rlpe.pipeline import RadiolarianPipeline


def _png(path: Path) -> Path:
    Image.new("RGB", (32, 32), "white").save(path)
    return path


def _pipeline(tmp_path: Path, **extra) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra=dict(extra))
    pipe.config.figures_dir = lambda: tmp_path / "figures"
    pipe.services = SimpleNamespace(config=pipe.config, semantic_engine=None, gemma_runtime=None)
    pipe._paper_unit_geology_sections = {}
    pipe._paper_sample_unit_geology = {}
    return pipe


def _row(panel_id: str = "1", **metadata) -> dict:
    return {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": panel_id,
        "species": "Emiluvia orea",
        "panel_path": None,
        "metadata": dict(metadata),
    }


def test_caption_unit_geology_resolves_and_prepends_link(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [_row(geology_links=[{"label": "old"}])]
    monkeypatch.setattr(
        "rlpe.geology_extraction.extract_caption_item_context",
        lambda _cap, _pid: {
            "unit_token": "UAZ 5",
            "sample_code": "A1",
            "section_code": "SEC",
        },
    )
    pipe._resolve_paper_unit_geology = MagicMock(
        return_value={
            "UAZ 5": {
                "age_text": "Bathonian",
                "chronostratigraphy": "Middle Jurassic",
                "ma_top": 168.0,
                "ma_base": 170.0,
            }
        }
    )
    pipe._paper_unit_geology_sections = {"p1": {"SEC": "Gubbio, Italy"}}

    out = pipe._attach_caption_unit_geology(rows, "p1", {"f1": "Fig. 1. Sample A1, UAZ 5."})

    link = out[0]["metadata"]["geology_links"][0]
    assert link["label"] == "caption_unit_geology"
    assert link["age"] == "Bathonian"
    assert link["locality"] == "Gubbio, Italy"
    assert link["ma_top"] == 168.0
    assert out[0]["metadata"]["geology_links"][1]["label"] == "old"


def test_caption_unit_geology_harvests_proximity_biozone(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [_row(geology_links=[{"biozone": "Subzone 2", "sample_code": "B2"}])]
    monkeypatch.setattr(
        "rlpe.geology_extraction.extract_caption_item_context",
        lambda _cap, _pid: {"unit_token": None, "sample_code": None, "section_code": None},
    )
    pipe._resolve_paper_unit_geology = MagicMock(return_value={})

    out = pipe._attach_caption_unit_geology(rows, "p1", {"f1": "Fig. 1"})

    assert out[0]["metadata"]["geology_links"][0]["biozone"] == "SUBZONE 2"
    assert out[0]["metadata"]["needs_review"] is True
    assert "unresolved_unit_age" in out[0]["metadata"]["review_reasons"]


def test_caption_unit_geology_resolves_age_through_sample_chain(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [_row()]
    monkeypatch.setattr(
        "rlpe.geology_extraction.extract_caption_item_context",
        lambda _cap, _pid: {
            "unit_token": None,
            "sample_code": "cha4",
            "section_code": None,
        },
    )
    pipe._resolve_paper_unit_geology = MagicMock(return_value={})
    pipe._paper_sample_unit_geology = {
        "p1": {"CHA4": {"unit": "UAZ 5-7", "age_text": "latest Bajocian"}}
    }

    out = pipe._attach_caption_unit_geology(rows, "p1", {"f1": "Fig. 1. Sample CHA4."})

    links = out[0]["metadata"]["geology_links"]
    assert links[0]["label"] == "sample_unit_geology"
    assert links[0]["age"] == "latest Bajocian"
    assert links[1]["biozone"] is None


def test_caption_unit_geology_no_context_is_noop(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [_row()]
    monkeypatch.setattr(
        "rlpe.geology_extraction.extract_caption_item_context",
        lambda _cap, _pid: {"unit_token": None, "sample_code": None, "section_code": None},
    )
    assert pipe._attach_caption_unit_geology(rows, "p1", {}) is rows
    assert pipe._attach_caption_unit_geology([], "p1", {}) == []


def test_paper_geology_anchor_fills_only_unlinked_rows(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [_row("1"), _row("2", geology_links=[{"label": "existing"}])]
    record = SimpleNamespace(
        to_dict=lambda: {"age": "Campanian", "locality": "Gubbio", "formation": "Scaglia"}
    )
    monkeypatch.setattr("rlpe.pipeline.extract_geology_from_sections", lambda _secs: [record])

    out = pipe._attach_paper_geology_anchor(
        rows,
        "p1",
        [{"section_type": "geological_setting", "text": "Campanian Gubbio"}],
    )

    assert out[0]["metadata"]["geology_scope"] == "paper_anchor"
    assert out[0]["metadata"]["geology_links"][0]["age"] == "Campanian"
    assert out[1]["metadata"]["geology_links"] == [{"label": "existing"}]


def test_paper_geology_anchor_returns_without_verifiable_record(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [_row()]
    monkeypatch.setattr("rlpe.pipeline.extract_geology_from_sections", lambda _secs: [])
    assert pipe._attach_paper_geology_anchor(rows, "p1", []) is rows
    assert "geology_links" not in rows[0]["metadata"]


def test_multi_plate_enrichment_appends_valid_panels(tmp_path):
    pipe = _pipeline(tmp_path)
    image = _png(tmp_path / "plate.png")
    engine = SimpleNamespace(
        enrich_plate_panels=MagicMock(
            return_value=[
                {"label": "01", "species": "Emiluvia orea", "confidence": 0.9},
                {"label": "sp.", "species": "Bad taxon", "confidence": 0.9},
                {"label": "2", "species": None, "confidence": float("nan")},
            ]
        )
    )
    pipe.semantic_engine = engine
    figure = SimpleNamespace(
        figure_id="od_plate_p1_p017_pl07",
        metadata={},
        caption_text="Plate 7. Emiluvia orea",
        image_paths=[str(image)],
    )

    out = pipe._apply_multi_plate_enrichment([], "p1", od_figures=[figure])

    assert [r["panel_id"] for r in out] == ["1", "2"]
    assert out[0]["metadata"]["panel_id_source"] == "llm_vision"
    assert out[0]["metadata"]["expected_plate_label"] == "Plate 7"
    assert out[1]["confidence"] == 0.7
    assert engine.enrich_plate_panels.call_args.kwargs["expected_plate_label"] == "Plate 7"


def test_multi_plate_enrichment_skips_non_plate_and_empty_caption(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.semantic_engine = SimpleNamespace(enrich_plate_panels=MagicMock())
    figures = [
        SimpleNamespace(
            figure_id="od_plate_p1_p017_pl01",
            metadata={"extraction_source": "map"},
            caption_text="map",
            image_paths=[],
        ),
        SimpleNamespace(
            figure_id="od_plate_p1_p017_pl02",
            metadata={"figure_type": "diagram"},
            caption_text="diagram",
            image_paths=[],
        ),
        SimpleNamespace(
            figure_id="od_plate_p1_p017_pl03",
            metadata={},
            caption_text="",
            image_paths=[],
        ),
    ]

    assert pipe._apply_multi_plate_enrichment([], "p1", od_figures=figures) == []
    pipe.semantic_engine.enrich_plate_panels.assert_not_called()


def test_multi_plate_enrichment_skips_missing_image_and_model_errors(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.semantic_engine = SimpleNamespace(
        enrich_plate_panels=MagicMock(side_effect=RuntimeError("down"))
    )
    figure = SimpleNamespace(
        figure_id="od_plate_p1_p017_pl07",
        metadata={},
        caption_text="Plate 7",
        image_paths=[str(tmp_path / "missing.png")],
    )
    assert pipe._apply_multi_plate_enrichment([], "p1", od_figures=[figure]) == []

    figure.image_paths = [str(_png(tmp_path / "plate.png"))]
    assert pipe._apply_multi_plate_enrichment([], "p1", od_figures=[figure]) == []


def test_link_range_chart_geology_rebuilds_and_links(monkeypatch):
    pipe = _pipeline(Path("."))
    rows = [
        _row(
            "RANGE_CHART",
            range_chart={
                "paper_id": "p1",
                "figure_id": "f1",
                "sections": [None, {"name": "Section A", "formations": ["Fm A"]}],
                "species_ranges": [
                    None,
                    {
                        "species": "Emiluvia orea",
                        "section": "Section A",
                        "range_top_ma": 70.0,
                        "range_base_ma": 80.0,
                    },
                ],
                "biozones": [None, {"name": "UAZ 5", "age": "Bathonian"}],
            },
        ),
        _row("1", geology_links=[{"label": "old"}]),
    ]
    monkeypatch.setattr(
        "rlpe.pipeline.build_geology_links_for_panels",
        lambda chart, panels: [{"label": "range_chart", "paper_id": chart.paper_id}],
    )

    out = pipe._link_range_chart_geology(rows)

    assert out[0]["panel_id"] == "RANGE_CHART"
    assert [link["label"] for link in out[1]["metadata"]["geology_links"]] == [
        "old",
        "range_chart",
    ]


def test_link_range_chart_geology_no_chart_is_noop():
    pipe = _pipeline(Path("."))
    rows = [_row("1")]
    assert pipe._link_range_chart_geology(rows) is rows


def test_geo_vision_backfills_map_type_and_appends_links(tmp_path):
    pipe = _pipeline(tmp_path, geo_vision_figure_types=["map"])
    image = _png(tmp_path / "map.png")
    pipe.semantic_engine = SimpleNamespace(
        extract_geology=MagicMock(return_value=[{"label": "geo_vision", "country": "Italy"}])
    )
    rows = [
        _row(
            "1",
            extraction_source="map",
            image_path=str(image),
            caption_text="Paleogeographic map",
            geology_links=[{"label": "old"}],
        )
    ]

    out = pipe._apply_geo_vision(rows, "p1")

    assert out[0]["metadata"]["geo_vision_used"] is True
    assert out[0]["metadata"]["geo_vision_figure_type"] == "map"
    assert [link["label"] for link in out[0]["metadata"]["geology_links"]] == [
        "old",
        "geo_vision",
    ]


def test_geo_vision_skips_used_disallowed_and_missing_images(tmp_path):
    pipe = _pipeline(tmp_path, geo_vision_figure_types=["plate"])
    pipe.semantic_engine = SimpleNamespace(extract_geology=MagicMock())
    rows = [
        _row("1", geo_vision_used=True, figure_type="plate", image_path=str(tmp_path / "x.png")),
        _row("2", figure_type="map", image_path=str(tmp_path / "x.png")),
        _row("3", figure_type="plate", image_path=str(tmp_path / "missing.png")),
    ]

    assert pipe._apply_geo_vision(rows, "p1") is rows
    pipe.semantic_engine.extract_geology.assert_not_called()


def test_geo_vision_model_error_leaves_row_unchanged(tmp_path):
    pipe = _pipeline(tmp_path)
    image = _png(tmp_path / "plate.png")
    pipe.semantic_engine = SimpleNamespace(
        extract_geology=MagicMock(side_effect=RuntimeError("down"))
    )
    rows = [_row("1", figure_type="plate", image_path=str(image))]

    assert pipe._apply_geo_vision(rows, "p1") is rows
    assert "geo_vision_used" not in rows[0]["metadata"]


def test_enrich_geology_summary_uses_first_consistent_link(monkeypatch):
    pipe = _pipeline(Path("."))
    monkeypatch.setattr("rlpe.paleo_reconstruction.enrich_geology_record", lambda _link: None)
    rows = [
        _row(
            geology_links=[
                {"label": "first", "age": "Campanian", "locality": "Gubbio"},
                {"label": "second", "age": "Maastrichtian", "locality": "Elsewhere"},
                "malformed",
            ]
        ),
        _row("2"),
        _row("3", geology_links=[{"label": "no_age_or_locality"}]),
    ]

    pipe._enrich_geology_and_summaries(rows)

    summary = rows[0]["metadata"]["geology_summary"]
    assert summary["age"] == "Campanian"
    assert summary["locality"] == "Gubbio"
    assert "geology_context_id" in rows[0]["metadata"]
    assert "locality_id" in rows[0]["metadata"]
    assert "geology_summary" not in rows[1]["metadata"]
    assert "geology_summary" not in rows[2]["metadata"]
