"""Behavior tests for module-boundary contracts introduced in 2026-12."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import rlpe.pipeline as pipeline_facade
from rlpe.pipeline import PipelineServices, RadiolarianPipeline


def _bare_pipeline() -> RadiolarianPipeline:
    pipeline = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipeline.config = SimpleNamespace(extra={}, work_dir=Path("."))
    pipeline.services = PipelineServices(config=pipeline.config)
    return pipeline


def test_service_properties_round_trip_through_the_container() -> None:
    """The service properties are the only writer path for the runtimes.

    The module split moved gemma_runtime / semantic_engine / _od_extractor
    into PipelineServices; the pipeline exposes them through properties on
    RuntimeServicesMixin. Every write must go through the container so the
    property and the stored value can never disagree - the type checker
    rejects a second writer (a plain instance attribute next to the
    property), and this test locks the round trip.
    """
    pipeline = _bare_pipeline()

    pipeline.gemma_runtime = "gemma-sentinel"
    pipeline.semantic_engine = "engine-sentinel"
    pipeline._od_extractor = "od-sentinel"

    assert pipeline.gemma_runtime == "gemma-sentinel"
    assert pipeline.semantic_engine == "engine-sentinel"
    assert pipeline._od_extractor == "od-sentinel"
    assert pipeline.services.gemma_runtime == "gemma-sentinel"
    assert pipeline.services.semantic_engine == "engine-sentinel"
    assert pipeline.services.od_extractor == "od-sentinel"


def test_process_region_preserves_phase_order_and_return_value() -> None:
    pipeline = _bare_pipeline()
    calls: list[str] = []
    expected = [{"species": "Genus species"}]

    pipeline._try_llm_first_region = lambda **kwargs: calls.append("llm_first")
    pipeline._prepare_llm_region_stages = lambda **kwargs: (
        calls.append("prepare") or ([], None, [], {})
    )
    pipeline._segment_and_ocr_region = lambda **kwargs: (
        calls.append("segment") or ([], [], [], None, {})
    )
    pipeline._crop_and_ocr_panels = lambda *args: calls.append("crop")
    pipeline._match_and_enrich_classical = lambda **kwargs: calls.append("match") or expected

    result = pipeline._process_region(
        paper_id="paper",
        figure_id="figure",
        caption=SimpleNamespace(),
        region_img=object(),
        region=object(),
        figure_index=0,
        section_links={},
        grobid_sections=[],
        knowledge_graph=None,
        best_page_index=None,
    )

    assert result is expected
    assert calls == ["llm_first", "prepare", "segment", "crop", "match"]


def test_od_wrapper_releases_guard_on_success_and_failure() -> None:
    pipeline = _bare_pipeline()
    exits: list[bool] = []
    pipeline._enter_od_grobid_guard = lambda *args: True
    pipeline._exit_od_grobid_guard = lambda: exits.append(True)

    pipeline._process_one_pdf_od_inner = lambda *args: [{"species": "Genus species"}]
    assert pipeline._process_one_pdf_od("paper", Path("paper.pdf")) == [
        {"species": "Genus species"}
    ]

    def fail(*args):
        raise RuntimeError("boom")

    pipeline._process_one_pdf_od_inner = fail
    try:
        pipeline._process_one_pdf_od("paper", Path("paper.pdf"))
    except RuntimeError as exc:
        assert str(exc) == "boom"
    else:
        raise AssertionError("expected the inner failure to propagate")
    assert exits == [True, True]


def test_pipeline_facade_monkeypatch_remains_live(monkeypatch) -> None:
    pipeline = _bare_pipeline()
    sentinel = object()

    class SentinelContext:
        def __enter__(self):
            return sentinel

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(pipeline_facade, "nullcontext", SentinelContext)
    assert pipeline._gemma_lock_if_needed().__enter__() is sentinel
