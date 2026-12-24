"""Branch coverage for per-paper context and unit-geology resolution."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rlpe.pipeline import RadiolarianPipeline


def _pipeline(tmp_path: Path) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(work_dir=tmp_path, extra={})
    pipe.services = SimpleNamespace(config=pipe.config, gemma_runtime=None, semantic_engine=None)
    return pipe


def _context(paper_id: str = "p1") -> object:
    from rlpe.pipeline import PaperContext

    return PaperContext(paper_id=paper_id, pdf_path=Path("paper.pdf"), work_dir=Path("work"))


def test_paper_context_stack_and_nested_scopes(tmp_path):
    pipe = _pipeline(tmp_path)
    assert pipe.current_paper_context is None
    outer = _context("outer")
    inner = _context("inner")

    with pipe._paper_context_scope(outer) as yielded:
        assert yielded is outer
        assert pipe.current_paper_context is outer
        with pipe._paper_context_scope(inner):
            assert pipe.current_paper_context is inner
        assert pipe.current_paper_context is outer
    assert pipe.current_paper_context is None


def test_paper_context_scope_removes_out_of_order_context(tmp_path):
    pipe = _pipeline(tmp_path)
    outer = _context("outer")
    inner = _context("inner")
    with pipe._paper_context_scope(outer):
        with pipe._paper_context_scope(inner):
            pipe._paper_context_stack().remove(outer)
        assert pipe.current_paper_context is None
    assert pipe.current_paper_context is None


def test_new_paper_context_uses_default_work_dir(tmp_path):
    pipe = _pipeline(tmp_path)
    context = pipe._new_paper_context("p1", Path("paper.pdf"))
    assert context.work_dir == tmp_path
    assert context.metadata == {}
    assert context.sections == []


def test_update_paper_context_requires_matching_active_context(tmp_path):
    pipe = _pipeline(tmp_path)
    assert pipe._update_paper_context(metadata={"title": "x"}) is None
    with pipe._paper_context_scope(_context("p1")):
        assert pipe._update_paper_context(paper_id="p2", metadata={"title": "x"}) is None
        context = pipe._update_paper_context(paper_id="p1", metadata={"title": "x"})
        assert context.metadata == {"title": "x"}


def test_update_paper_context_normalizes_values_and_survives_bad_inputs(tmp_path):
    pipe = _pipeline(tmp_path)
    context = _context()
    bad_iter = MagicMock()
    bad_iter.__iter__.side_effect = RuntimeError("bad iterable")

    class BadMetadata:
        def to_dict(self):
            raise RuntimeError("bad metadata")

    with pipe._paper_context_scope(context):
        pipe._update_paper_context(
            metadata=BadMetadata(),
            sections=bad_iter,
            figures=bad_iter,
            rows=bad_iter,
            unit_geology=bad_iter,
            checkpoint_path=object(),
            support_text="support",
        )
    assert context.support_text == "support"

    with pipe._paper_context_scope(context):
        pipe._update_paper_context(
            metadata=SimpleNamespace(to_dict=lambda: {"title": "paper"}),
            sections=[{"text": "a"}],
            figures=["f1"],
            rows=[{"panel_id": "1"}],
            unit_geology={"UAZ 1": {"age": "Jurassic"}},
            checkpoint_path=tmp_path / "checkpoint.json",
        )
    assert context.metadata == {"title": "paper"}
    assert context.figures == ["f1"]
    assert context.rows == [{"panel_id": "1"}]
    assert context.unit_geology["UAZ 1"]["age"] == "Jurassic"
    assert context.checkpoint_path == tmp_path / "checkpoint.json"


def test_support_text_cache_filters_sections_and_caps_size(tmp_path):
    pipe = _pipeline(tmp_path)
    sections = [
        {"section_type": "references", "text": "ignore"},
        {"section_type": "systematic_paleontology", "text": ""},
        {"section_type": "systematic_paleontology", "text": "Emiluvia"},
        {"section_type": "geological_setting", "text": "Gubbio"},
        {"section_type": "geological_setting", "text": "x" * 400_001},
    ]
    pipe._set_paper_support_text("p1", sections)
    assert pipe._paper_support_text["p1"].startswith("Emiluvia\nGubbio")
    assert pipe._support_context("p1", "caption") == (
        "caption\n" + pipe._paper_support_text["p1"][:400_000]
    )
    assert pipe._support_context("missing", "caption") == "caption"


def test_resolve_paper_unit_geology_uses_regex_and_caches(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    regex = MagicMock(return_value={"UAZ 1": {"age_text": "Jurassic"}})
    monkeypatch.setattr("rlpe.geology_extraction.extract_unit_age_map_regex", regex)

    first = pipe._resolve_paper_unit_geology("p1", [{"text": "UAZ 1 Jurassic"}], {"UAZ 1"})
    second = pipe._resolve_paper_unit_geology("p1", [], {"UAZ 1"})

    assert first == second == {"UAZ 1": {"age_text": "Jurassic"}}
    assert regex.call_count == 1


def test_resolve_paper_unit_geology_merges_llm_and_sample_maps(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    pipe.gemma_runtime = SimpleNamespace(backend=object())
    monkeypatch.setattr("rlpe.geology_extraction.extract_unit_age_map_regex", lambda *_a: {})
    monkeypatch.setattr(
        "rlpe.geology_extraction.build_unit_resolution_prompt",
        lambda *_a: ("system", "user"),
    )
    monkeypatch.setattr(
        "rlpe.gemma_postprocess.gemma_extract_text_json",
        lambda *_a: {"section_codes": {" sec ": ["Gubbio"]}},
    )
    monkeypatch.setattr(
        "rlpe.geology_extraction.parse_sample_resolution_response",
        lambda *_a: {"CHA4": {"unit": "UAZ 5", "age_text": "Bathonian"}},
    )
    monkeypatch.setattr(
        "rlpe.geology_extraction.parse_unit_resolution_response",
        lambda *_a: {"UAZ 5": {"age_text": "Bathonian"}},
    )
    monkeypatch.setattr(
        "rlpe.geology_extraction.sample_codes_match", lambda left, right: left == right
    )
    sample_regex = MagicMock(return_value={})
    monkeypatch.setattr("rlpe.geology_extraction.extract_sample_unit_map_regex", sample_regex)

    out = pipe._resolve_paper_unit_geology(
        "p1", [{"text": "Sample CHA4 UAZ 5"}], {"UAZ 5"}, wanted_samples={"CHA4"}
    )

    assert out["UAZ 5"]["age_text"] == "Bathonian"
    assert pipe._paper_sample_unit_geology["p1"]["CHA4"]["unit"] == "UAZ 5"
    assert pipe._paper_unit_geology_sections["p1"] == {"SEC": "['Gubbio']"}
    sample_regex.assert_not_called()


def test_resolve_paper_unit_geology_falls_back_when_llm_fails(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    pipe.gemma_runtime = SimpleNamespace(backend=object())
    monkeypatch.setattr("rlpe.geology_extraction.extract_unit_age_map_regex", lambda *_a: {})
    monkeypatch.setattr(
        "rlpe.geology_extraction.build_unit_resolution_prompt",
        MagicMock(side_effect=RuntimeError("prompt failed")),
    )
    monkeypatch.setattr(
        "rlpe.geology_extraction.extract_sample_unit_map_regex",
        lambda *_a: {"CHA4": {"unit": "UAZ 5"}},
    )
    monkeypatch.setattr(
        "rlpe.geology_extraction.sample_codes_match", lambda left, right: left == right
    )

    out = pipe._resolve_paper_unit_geology("p1", [], set(), wanted_samples={"CHA4"})

    assert out == {}
    assert pipe._paper_sample_unit_geology["p1"]["CHA4"]["unit"] == "UAZ 5"


def test_resolve_paper_unit_geology_handles_regex_exceptions(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    monkeypatch.setattr(
        "rlpe.geology_extraction.extract_unit_age_map_regex",
        MagicMock(side_effect=RuntimeError("regex failed")),
    )
    assert pipe._resolve_paper_unit_geology("p1", [], {"UAZ 1"}) == {}
