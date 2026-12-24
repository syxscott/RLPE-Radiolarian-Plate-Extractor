"""Focused coverage for the Stage 4/5 and fallback mixin.

The tests exercise the real mixin methods on a bare pipeline object.  Only
external model/backend boundaries are replaced; match merging, provenance,
caption attestation and fallback routing remain production code.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from rlpe.llm_backends import FallbackRecommendedError
from rlpe.pipeline import RadiolarianPipeline
from rlpe.semantic_engine import CaptionPair, Critique, PanelMatch
from rlpe.types import MatchResult


def _png(path: Path) -> Path:
    Image.new("RGB", (24, 24), "white").save(path)
    return path


def _match(panel_id: str = "1", species: str | None = "Emiluvia orea") -> MatchResult:
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id=panel_id,
        species=species,
        panel_path=None,
        bbox=[0, 0, 10, 10],
        confidence=0.5,
        label_text=panel_id,
        metadata={},
    )


def _pipeline(tmp_path: Path, **extra) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra=dict(extra), llm_match_batch_size=1)
    pipe._fallback_gemma_runtime = None
    pipe.services = SimpleNamespace(
        config=pipe.config,
        semantic_engine=SimpleNamespace(config={"llm_skip_match_on_empty_caption": False}),
        gemma_runtime=SimpleNamespace(backend=object(), backend_name="primary"),
    )
    pipe.gemma_fallback_handler = None
    pipe._gemma_lock = threading.RLock()
    pipe._support_context = lambda _paper_id, text: text
    pipe._collect_fallback_error_info = lambda _rows, paper_id, figure_id: {
        "error": "quota exhausted",
        "paper_id": paper_id,
        "figure_id": figure_id,
    }
    return pipe


def _panel_match(**overrides) -> PanelMatch:
    values = {
        "panel_id": "1",
        "label": "1",
        "species": "Emiluvia orea",
        "confidence": 0.9,
        "reasoning": "clear specimen",
        "is_radiolarian": True,
        "raw": {},
    }
    values.update(overrides)
    return PanelMatch(**values)


def test_stage4_deduplicates_and_skips_strict_caption_pair(tmp_path):
    pipe = _pipeline(tmp_path)
    crop = _png(tmp_path / "panel.png")
    first = _match()
    first.panel_path = str(crop)
    duplicate = _match()
    duplicate.panel_path = str(crop)
    pipe.semantic_engine.match_panel = MagicMock()

    pairs = [CaptionPair(labels=["1"], species="Emiluvia orea", confidence=0.95)]
    out = pipe._apply_llm_stage4([first, duplicate], pairs, "Fig. 1. Emiluvia orea", None)

    assert out == [first]
    assert first.metadata["llm_stage4_skipped"] == "strict_caption_pair"
    pipe.semantic_engine.match_panel.assert_not_called()


def test_stage4_accepts_llm_match_and_carries_telemetry(tmp_path):
    pipe = _pipeline(tmp_path)
    match = _match(species="Old species")
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(
        return_value=_panel_match(
            raw={"llm_request_id": "req-1", "votes": 2, "agreement": 0.8},
            open_nomenclature_strength="cf.",
        )
    )

    out = pipe._apply_llm_stage4([match], [], "Fig. 1. Emiluvia orea", None)

    assert out == [match]
    assert match.species == "Emiluvia orea"
    assert match.confidence == 0.9
    assert match.metadata["gemma_used"] is True
    assert match.metadata["llm_request_id"] == "req-1"
    assert match.metadata["llm_stage4"]["votes"] == 2
    assert match.metadata["open_nomenclature_strength"] == "cf."


def test_stage4_batch_success_avoids_per_panel_calls(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.config.llm_match_batch_size = 2
    matches = [_match("1"), _match("2")]
    for index, match in enumerate(matches):
        match.panel_path = str(_png(tmp_path / f"panel{index}.png"))
    pipe.semantic_engine.match_panel = MagicMock()
    pipe.semantic_engine.match_panels_batch = MagicMock(
        return_value=[
            _panel_match(panel_id="1", raw={"batch_index": 0}),
            _panel_match(panel_id="2", raw={"batch_index": 1}),
        ]
    )
    telemetry = []
    pipe._bump_batch_telemetry = lambda **kwargs: telemetry.append(kwargs)

    out = pipe._apply_llm_stage4(matches, [], "Emiluvia orea", None)

    assert len(out) == 2
    assert all(m.metadata["gemma_used"] for m in out)
    pipe.semantic_engine.match_panel.assert_not_called()
    assert telemetry == [{"groups": 1, "saved": 1}]


def test_stage4_batch_failure_falls_back_to_per_panel(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.config.llm_match_batch_size = 2
    matches = [_match("1"), _match("2")]
    for index, match in enumerate(matches):
        match.panel_path = str(_png(tmp_path / f"panel{index}.png"))
    pipe.semantic_engine.match_panels_batch = MagicMock(side_effect=RuntimeError("batch down"))
    pipe.semantic_engine.match_panel = MagicMock(
        side_effect=[_panel_match(panel_id="1"), _panel_match(panel_id="2")]
    )

    out = pipe._apply_llm_stage4(matches, [], "Emiluvia orea", None)

    assert len(out) == 2
    assert pipe.semantic_engine.match_panel.call_count == 2


@pytest.mark.parametrize(
    ("panel_match", "expected_key"),
    [
        (None, "llm_stage4_error"),
        (_panel_match(is_radiolarian=False), "llm_rejected_non_radiolarian"),
        (_panel_match(confidence=0.2), "gemma_fallback"),
        (_panel_match(confidence=0.2, raw={"error": "API down"}), "gemma_error"),
        (
            _panel_match(raw={"is_radiolarian_verdict_missing": True}),
            "is_radiolarian_verdict_missing",
        ),
    ],
)
def test_stage4_records_non_accepted_verdicts(tmp_path, panel_match, expected_key):
    pipe = _pipeline(tmp_path)
    match = _match()
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(return_value=panel_match)

    pipe._apply_llm_stage4([match], [], "Emiluvia orea", None)

    assert expected_key in match.metadata
    assert match.species == "Emiluvia orea"


def test_stage4_rejects_invalid_llm_species(tmp_path):
    pipe = _pipeline(tmp_path)
    match = _match(species="Emiluvia orea")
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(
        return_value=_panel_match(species="After Dimensions", label="1")
    )

    pipe._apply_llm_stage4([match], [], "After Dimensions", None)

    assert match.species == "Emiluvia orea"
    assert match.metadata["gemma_used"] is True


def test_stage4_flags_plausibility_gate_errors(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    match = _match(species="Old species")
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(return_value=_panel_match())

    def broken_gate(_species):
        raise RuntimeError("gate unavailable")

    monkeypatch.setattr("rlpe.taxon._is_valid_species", broken_gate)
    pipe._apply_llm_stage4([match], [], "Emiluvia orea", None)

    assert match.species == "Emiluvia orea"
    assert match.metadata["needs_review"] is True
    assert "attestation_gate_error" in match.metadata["review_reasons"]


def test_stage4_rejects_genus_not_attested_by_caption(tmp_path):
    pipe = _pipeline(tmp_path)
    match = _match(species="Old species")
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(return_value=_panel_match())

    pipe._apply_llm_stage4([match], [], "Unrelated prose", None)

    assert match.species == "Old species"


def test_stage4_flags_unattested_epithet(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    match = _match(species="Old species")
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(return_value=_panel_match())
    monkeypatch.setattr("rlpe.semantic_engine.epithet_supported_by_text", lambda *_a: False)

    pipe._apply_llm_stage4([match], [], "Fig. 1. Emiluvia", None)

    assert match.species == "Emiluvia orea"
    assert "epithet_not_in_text" in match.metadata["review_reasons"]


def test_stage4_keeps_row_when_panel_call_raises(tmp_path):
    pipe = _pipeline(tmp_path)
    match = _match()
    match.panel_path = str(_png(tmp_path / "panel.png"))
    pipe.semantic_engine.match_panel = MagicMock(side_effect=RuntimeError("model down"))

    out = pipe._apply_llm_stage4([match], [], "Emiluvia orea", None)

    assert out == [match]
    assert "model down" in match.metadata["llm_stage4_error"]


def test_stage5_applies_critiques_by_index_and_clamps_confidence(tmp_path):
    pipe = _pipeline(tmp_path)
    matches = [_match("1", "Old species"), _match("1", "Other species")]
    matches[0].confidence = 0.95
    matches[1].confidence = None
    plate = _png(tmp_path / "plate.png")
    pipe.semantic_engine.critique_matches = MagicMock(
        return_value=[
            Critique(
                panel_id="1",
                verdict="disagree",
                suggested_species="Emiluvia orea",
                confidence=0.8,
                reasoning="better match",
            ),
            Critique(panel_id="1", verdict="agree", confidence=0.7),
        ]
    )

    out = pipe._apply_llm_stage5(matches, [], "Emiluvia orea", plate)

    assert out is matches
    assert matches[0].species == "Emiluvia orea"
    assert matches[0].confidence == pytest.approx(0.8)
    assert matches[1].species == "Other species"
    assert matches[1].confidence is None
    assert matches[0].metadata["llm_stage5_override"]["from"] == "Old species"
    assert matches[1].metadata["llm_stage5_critique"]["verdict"] == "agree"


def test_stage5_returns_original_matches_on_engine_failure(tmp_path):
    pipe = _pipeline(tmp_path)
    matches = [_match()]
    plate = _png(tmp_path / "plate.png")
    pipe.semantic_engine.critique_matches = MagicMock(side_effect=RuntimeError("critique down"))

    out = pipe._apply_llm_stage5(matches, [], "Emiluvia orea", plate)

    assert out is matches
    assert matches[0].species == "Emiluvia orea"


def test_gemma_fallback_without_handler_returns_error_rows(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    rows = [_match()]
    rows[0].metadata["gemma_error"] = "quota"
    monkeypatch.setattr("rlpe.pipeline.apply_gemma_to_matches", lambda **_kwargs: rows)

    out = pipe._apply_gemma_with_fallback(rows, "caption", ["1"], "p1", "f1")

    assert out is rows
    assert "llm_fallback_action" not in rows[0].metadata


@pytest.mark.parametrize(
    ("action", "expected"),
    [("rules", "rules"), ("retry", "retry"), ("gemma4", "gemma4")],
)
def test_gemma_fallback_routes_operator_action(tmp_path, monkeypatch, action, expected):
    pipe = _pipeline(tmp_path)
    rows = [_match()]
    rows[0].metadata["gemma_error"] = "quota"
    pipe.gemma_fallback_handler = lambda _info: action
    runtime = SimpleNamespace(backend=object(), backend_name="local")
    pipe._fallback_gemma_runtime = runtime
    calls = []

    def fake_apply(**kwargs):
        calls.append(kwargs["runtime"])
        if len(calls) == 1:
            return rows
        return [_match("2")]

    monkeypatch.setattr("rlpe.pipeline.apply_gemma_to_matches", fake_apply)
    out = pipe._apply_gemma_with_fallback(rows, "caption", ["1"], "p1", "f1")

    assert len(calls) == (1 if action == "rules" else 2)
    assert out[0].metadata["llm_fallback_action"] == expected


def test_gemma_fallback_stop_raises(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    rows = [_match()]
    rows[0].metadata["gemma_error"] = "quota"
    pipe.gemma_fallback_handler = lambda _info: "stop"
    monkeypatch.setattr("rlpe.pipeline.apply_gemma_to_matches", lambda **_kwargs: rows)

    with pytest.raises(RuntimeError, match="user stopped pipeline"):
        pipe._apply_gemma_with_fallback(rows, "caption", ["1"], "p1", "f1")


def test_gemma_fallback_skips_non_specimen_without_popup(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    rows = [_match()]
    rows[0].metadata["gemma_error"] = "not a specimen image"
    pipe._collect_fallback_error_info = lambda *_a: {
        "error": "not a specimen image",
        "is_non_specimen_figure": True,
    }
    handler = MagicMock()
    pipe.gemma_fallback_handler = handler
    monkeypatch.setattr("rlpe.pipeline.apply_gemma_to_matches", lambda **_kwargs: rows)

    out = pipe._apply_gemma_with_fallback(rows, "caption", ["1"], "p1", "f1")

    handler.assert_not_called()
    assert out[0].metadata["llm_fallback_action"] == "skipped_non_specimen"


def test_llm_call_with_fallback_retries_once(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    switched = []
    pipe._switch_to_fallback_backend = lambda: switched.append(True) or True
    fn = MagicMock(side_effect=[FallbackRecommendedError("ollama"), "ok"])

    assert pipe._llm_call_with_fallback(fn, "arg", flag=True) == "ok"
    assert switched == [True]
    assert fn.call_count == 2


def test_llm_call_with_fallback_reraises_when_switch_fails(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe._switch_to_fallback_backend = lambda: False
    fn = MagicMock(side_effect=FallbackRecommendedError("ollama"))

    with pytest.raises(FallbackRecommendedError):
        pipe._llm_call_with_fallback(fn)
    assert fn.call_count == 1


def test_switch_to_fallback_backend_returns_false_without_local_runtime(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe._build_local_gemma_fallback = lambda: None

    assert pipe._switch_to_fallback_backend() is False


def test_gemma_lock_only_for_transformers(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.gemma_runtime = None
    with pipe._gemma_lock_if_needed():
        pass
    pipe.gemma_runtime = SimpleNamespace(backend_name="Transformers")
    assert pipe._gemma_lock_if_needed() is pipe._gemma_lock


@pytest.mark.parametrize(
    ("extra", "expected_backend"),
    [
        ({"llama_host": "http://localhost"}, "llamacpp"),
        ({"ollama_model": "gemma"}, "ollama"),
        ({"gemma_model_path": "models/gemma"}, "transformers"),
    ],
)
def test_build_local_gemma_fallback_selects_backend(tmp_path, monkeypatch, extra, expected_backend):
    pipe = _pipeline(tmp_path, **extra)
    event = threading.Event()
    pipe._cancel_event = event
    built = []

    def fake_build(config):
        built.append(dict(config))
        return SimpleNamespace(backend=object(), backend_name="fake")

    monkeypatch.setattr("rlpe.pipeline.build_gemma_backend_from_config", fake_build)
    runtime = pipe._build_local_gemma_fallback()

    assert built[0]["llm_backend"] == expected_backend
    assert runtime.backend_name == "local-fake"
    assert runtime.cancel_event is event


def test_build_local_gemma_fallback_returns_none_without_configuration(tmp_path):
    pipe = _pipeline(tmp_path)
    assert pipe._build_local_gemma_fallback() is None
