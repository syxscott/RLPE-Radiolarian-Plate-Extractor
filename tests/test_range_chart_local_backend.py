"""Regression tests for local-backend range-chart extraction."""

from __future__ import annotations

import json
from types import SimpleNamespace

from PIL import Image

from rlpe._pipeline.range_chart import RangeChartMixin


class _DummyPipeline(RangeChartMixin):
    def __init__(self, backend):
        self.config = SimpleNamespace(extra={})
        self.llm_runtime = SimpleNamespace(backend=backend)
        self._paper_range_charts = {}


def test_process_range_chart_uses_local_backend_without_api_key(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    Image.new("RGB", (8, 8), "white").save(image_path)

    captured = {}

    class _LocalBackend:
        def infer_panel(self, **kwargs):
            captured.update(kwargs)
            return {
                "raw_text": json.dumps(
                    {
                        "sections": [{"name": "S1", "age_range": "Norian"}],
                        "species_ranges": [
                            {
                                "species": "Genus alpha",
                                "section": "S1",
                                "range_top": "upper",
                                "range_base": "lower",
                                "confidence": 0.9,
                            }
                        ],
                        "biozones": [],
                        "other_fossils": [],
                        "confidence": 0.85,
                    }
                ),
                "fallback_used": False,
            }

    backend = _LocalBackend()
    pipe = _DummyPipeline(backend)

    monkeypatch.setattr("rlpe.pipeline.resolve_llm_api_key", lambda extra: None)
    monkeypatch.setattr("rlpe.pipeline.resolve_llm_base_url", lambda extra: "")
    monkeypatch.setattr("rlpe.pipeline.resolve_llm_model", lambda extra: "")

    stubs = pipe._process_range_chart(
        paper_id="p1",
        figure_id="fig-range",
        caption_text="Range chart",
        image_path=str(image_path),
    )

    assert captured["panel_image"].size == (8, 8)
    assert captured["caption_text"] == "Range chart"
    assert stubs[0]["panel_id"] == "RANGE_CHART"
    assert stubs[0]["species"] == "Genus alpha"
    assert pipe._paper_range_charts["p1"][0]["status"] == "ok"


def test_process_range_chart_prefers_openai_runtime_over_anthropic(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    captured = {}

    class _Backend:
        def infer_panel(self, **kwargs):
            captured.update(kwargs)
            return {
                "raw_text": json.dumps(
                    {
                        "sections": [],
                        "species_ranges": [],
                        "biozones": [],
                        "other_fossils": [],
                        "confidence": 0.7,
                    }
                ),
                "fallback_used": False,
            }

    pipe = _DummyPipeline(_Backend())
    pipe.config.extra = {"llm_backend": "openai"}
    monkeypatch.setattr("rlpe.pipeline.resolve_llm_api_key", lambda extra: "test-key")
    monkeypatch.setattr("rlpe.pipeline.resolve_llm_base_url", lambda extra: "https://127.0.0.1/v1")
    monkeypatch.setattr("rlpe.pipeline.resolve_llm_model", lambda extra: "step-5")

    pipe._process_range_chart(
        paper_id="p1",
        figure_id="fig-range",
        caption_text="Range chart",
        image_path=str(image_path),
    )

    assert captured["panel_image"].size == (8, 8)
    assert pipe._paper_range_charts["p1"][0]["status"] == "ok"
