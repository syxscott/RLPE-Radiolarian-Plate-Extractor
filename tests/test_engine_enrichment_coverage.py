"""Coverage for SemanticEngine enrichment and inference helpers."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from PIL import Image

from rlpe.semantic_engine import SemanticEngine


def _image(size=(64, 64)) -> Image.Image:
    return Image.new("RGB", size, "white")


def _engine(*, vision=None, text=None) -> SemanticEngine:
    engine = SemanticEngine(backend=MagicMock(), config={})
    engine._infer_vision = MagicMock(return_value=vision or {"raw_text": "{}"})
    engine._infer_text = MagicMock(return_value=text or {"raw_text": "{}"})
    return engine


def _geo(engine, payload, figure_type="plate"):
    engine._infer_vision.return_value = {"raw_text": json.dumps(payload)}
    return engine.extract_geology(
        image=_image(),
        caption="Caption",
        figure_type=figure_type,
        paper_id="p1",
        figure_id="f1",
    )


@pytest.mark.parametrize("figure_type", ["unknown", "schematic"])
def test_extract_geology_rejects_unregistered_figure_type(figure_type):
    engine = _engine()
    assert engine.extract_geology(_image(), "", figure_type, "p1", "f1") == []
    engine._infer_vision.assert_not_called()


@pytest.mark.parametrize("image", [_image((16, 16)), object()])
def test_extract_geology_rejects_tiny_or_non_image(image):
    engine = _engine()
    assert engine.extract_geology(image, "", "plate", "p1", "f1") == []
    engine._infer_vision.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        {"fallback_used": True},
        {"raw_text": "not json"},
        {"raw_text": "[]"},
        {"raw_text": '{"geo": {}}'},
    ],
)
def test_extract_geology_handles_backend_and_shape_failures(response):
    engine = _engine(vision=response)
    assert engine.extract_geology(_image(), "", "plate", "p1", "f1") == []


def test_extract_geology_normalizes_global_entries():
    engine = _engine()
    out = _geo(
        engine,
        {
            "geo": [
                None,
                {
                    "age": "Campanian",
                    "ma_top": 90.0,
                    "ma_base": 80.0,
                    "hallucinated": "drop me",
                },
                {"age": "Maastrichtian", "evidence_text": "model evidence"},
            ]
        },
    )

    assert len(out) == 2
    assert out[0]["ma_top"] == 80.0
    assert out[0]["ma_base"] == 90.0
    assert "hallucinated" not in out[0]
    assert out[0]["section_type"] == "plate_caption"
    assert "geo_vision[plate]" in out[0]["evidence_text"]
    assert out[1]["evidence_text"] == "model evidence"


def test_extract_geology_parses_paleogeographic_localities():
    engine = _engine()
    out = _geo(
        engine,
        {
            "geo": [],
            "localities": [
                None,
                {"label": "A", "age": "Campanian"},
                {"species": "Emiluvia orea", "label": "B", "latitude": 10.0},
            ],
        },
        "paleogeographic_map",
    )

    assert len(out) == 1
    assert out[0]["species"] == "Emiluvia orea"
    assert out[0]["link_source"] == "geo_vision_point"
    assert out[0]["section_type"] == "paleogeographic_map"


def test_extract_geology_parses_stratigraphic_layers():
    engine = _engine()
    out = _geo(
        engine,
        {
            "geo": [],
            "layers": [
                None,
                {
                    "layer_index": 2,
                    "formation": "Scaglia",
                    "ma_top": 90.0,
                    "ma_base": 100.0,
                    "y_top_normalized": 0.2,
                },
            ],
        },
        "strat_column",
    )

    assert len(out) == 1
    assert out[0]["link_source"] == "geo_vision_layer"
    assert out[0]["formation"] == "Scaglia"
    assert out[0]["_layer_index"] == 2


@pytest.mark.parametrize("figure_type", ["plate", "schematic"])
def test_extract_schematic_rejects_unsupported_or_tiny(figure_type):
    engine = _engine()
    if figure_type == "plate":
        assert engine.extract_schematic(_image(), "", figure_type, "p1", "f1") is None
    else:
        assert engine.extract_schematic(_image((16, 16)), "", figure_type, "p1", "f1") is None
    engine._infer_vision.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        {"fallback_used": True},
        {"raw_text": "not json"},
        {"raw_text": "[]"},
    ],
)
def test_extract_schematic_handles_failures(response):
    engine = _engine(vision=response)
    assert engine.extract_schematic(_image(), "", "diagram", "p1", "f1") is None


def test_extract_schematic_stamps_caller_type_and_provenance():
    engine = _engine(vision={"raw_text": '{"figure_type": "schematic", "confidence": 0.8}'})
    out = engine.extract_schematic(_image(), "caption", "diagram", "p1", "f1")

    assert out["figure_type"] == "diagram"
    assert out["_paper_id"] == "p1"
    assert out["_figure_id"] == "f1"
    assert out["_source"] == "schematic_extract"


def test_infer_species_age_formation_without_backend():
    engine = _engine()
    engine.backend = None
    assert engine.infer_species_age_formation("caption")["confidence"] == 0.0
    engine._infer_text.assert_not_called()


def test_infer_species_age_formation_clamps_confidence_and_truncates_prompt():
    engine = _engine(
        text={
            "raw_text": json.dumps(
                {
                    "species": "Emiluvia orea",
                    "age": "Campanian",
                    "confidence": 1.5,
                }
            )
        }
    )
    context = {
        "figures": [
            {
                "figure_id": "f2",
                "figure_type": "strat_column",
                "caption": "x" * 250,
                "formation": "Scaglia",
                "age": "Campanian",
                "locality": "Gubbio",
            }
        ]
    }

    out = engine.infer_species_age_formation("y" * 500, context)

    assert out["confidence"] == 0.6
    prompt = engine._infer_text.call_args.args[1]
    assert "x" * 200 + "..." in prompt
    assert "y" * 400 + "..." in prompt


@pytest.mark.parametrize(
    "response",
    [
        {"fallback_used": True},
        {"raw_text": ""},
        {"raw_text": "not json"},
        {"raw_text": "[]"},
    ],
)
def test_infer_species_age_formation_handles_failures(response):
    engine = _engine(text=response)
    assert engine.infer_species_age_formation("caption")["confidence"] == 0.0


def test_infer_species_age_formation_handles_backend_exception():
    engine = _engine()
    engine._infer_text.side_effect = RuntimeError("down")
    assert engine.infer_species_age_formation("caption")["confidence"] == 0.0


@pytest.mark.parametrize(
    ("species", "source"),
    [("", "text"), ("Emiluvia orea", ""), ("Emiluvia orea", "   ")],
)
def test_infer_morphology_rejects_empty_inputs(species, source):
    engine = _engine()
    assert engine.infer_morphology(species, source) == {}
    engine._infer_text.assert_not_called()


def test_infer_morphology_clamps_confidence_and_stamps_source():
    engine = _engine(text={"raw_text": '{"confidence": 1.5, "test": true}'})
    out = engine.infer_morphology(
        "Emiluvia orea",
        "x" * 20,
        source="caption",
        paper_id="p1",
        max_chars=10,
    )

    assert out["confidence"] == 1.0
    assert out["_source"] == "caption"
    assert "x" * 10 + "..." in engine._infer_text.call_args.args[1]


@pytest.mark.parametrize(
    "response",
    [
        {"fallback_used": True},
        {"raw_text": ""},
        {"raw_text": "not json"},
        {"raw_text": "[]"},
    ],
)
def test_infer_morphology_handles_failures(response):
    engine = _engine(text=response)
    assert engine.infer_morphology("Emiluvia orea", "description") == {}


def test_cross_figure_visual_inference_requires_both_images():
    engine = _engine()
    assert engine.cross_figure_visual_inference(_image((16, 16))) == {"plate_panels": []}
    assert engine.cross_figure_visual_inference(_image()) == {"plate_panels": []}
    engine._infer_vision.assert_not_called()


def test_cross_figure_visual_inference_normalizes_panel_entries():
    engine = _engine(
        vision={
            "raw_text": json.dumps(
                {
                    "plate_panels": [
                        None,
                        {"cell_label": "1"},
                        {
                            "cell_label": "2",
                            "species": "Emiluvia orea",
                            "confidence": 1.5,
                            "links_to_age": "Campanian",
                        },
                    ]
                }
            )
        }
    )
    out = engine.cross_figure_visual_inference(
        _image(),
        strat_image=_image(),
        plate_caption="plate",
        strat_caption="strat",
    )

    assert len(out["plate_panels"]) == 1
    assert out["plate_panels"][0]["confidence"] == 1.0
    assert engine._infer_vision.call_args.kwargs["extra_image"] is not None


@pytest.mark.parametrize(
    "response",
    [
        {"fallback_used": True},
        {"raw_text": ""},
        {"raw_text": "not json"},
        {"raw_text": "[]"},
        {"raw_text": '{"plate_panels": {}}'},
    ],
)
def test_cross_figure_visual_inference_handles_failures(response):
    engine = _engine(vision=response)
    assert engine.cross_figure_visual_inference(_image(), strat_image=_image()) == {
        "plate_panels": []
    }


def test_enrich_plate_panels_accepts_dict_list_and_single_panel():
    engine = _engine()
    payloads = [
        {"panels": [{"label": "1", "species": "Emiluvia orea", "confidence": 0.9}]},
        [{"label": "1", "species": "Emiluvia orea", "confidence": 0.9}],
        {"label": "1", "species": "Emiluvia orea", "confidence": 0.9},
    ]
    for payload in payloads:
        engine._infer_vision.return_value = {"raw_text": json.dumps(payload)}
        out = engine.enrich_plate_panels(
            _image(), page_caption="caption", paper_id="p1", figure_id="f1"
        )
        assert out[0]["label"] == "1"
        assert out[0]["species"] == "Emiluvia orea"


def test_enrich_plate_panels_rejects_bad_payloads_and_entries():
    engine = _engine()
    for response in (
        {"fallback_used": True},
        {"error": "down"},
        {"raw_text": "not json"},
        {"raw_text": '{"panels": []}'},
    ):
        engine._infer_vision.return_value = response
        assert (
            engine.enrich_plate_panels(
                _image(), page_caption="caption", paper_id="p1", figure_id="f1"
            )
            == []
        )
    engine._infer_vision.return_value = {
        "raw_text": json.dumps(
            {"panels": [None, {"label": "", "species": "X"}, {"label": "1", "species": None}]}
        )
    }
    out = engine.enrich_plate_panels(
        _image(), page_caption="caption", paper_id="p1", figure_id="f1"
    )
    assert out == [{"label": "1", "species": None, "confidence": 0.7}]
