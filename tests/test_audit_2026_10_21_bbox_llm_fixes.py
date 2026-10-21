"""Regression tests for the 2026-10-21 bug audit fixes.

Covers the defects found by the read-only bug review of the RLPE
radiolarian plate extractor and fixed in the same change-set:

* H1  Stage-3 bbox crop used the CORNER normalizer on xywh data and then
       unpacked the result as xywh -> the crop was neither the LLM's box
       nor a sane rectangle.
* H2  One malformed LLM bbox made ``segment_panels`` raise, which the
       pipeline's outer handler turned into "discard Stage 1 + Stage 2 +
       Stage 3 for the whole figure".
* H3  ``fallback_llm_backend`` never fired on a first-attempt 4xx.
* H4  A schema EXAMPLE in the LLM response shadowed the real answer.
* H5  A single trailing comma discarded an otherwise valid answer.
* H12 ``max_retries`` gave 429 / connection errors one attempt FEWER
       than 5xx errors (and ``max_retries=1`` gave 429 zero retries).
* M1  The OCR read-back window unpacked a CORNER bbox as xywh, inflating
       the window so neighbouring panels' digits leaked in.
* M3  ``is_radiolarian`` was checked with ``is False``, so the JSON
       string ``"false"`` bypassed the refusal contract.
* M4  The "normalized coordinate > 1.0" guard could only fire inside the
       razor-thin (1.0, 1.01] sliver — the docstring's own example
       ``[0.5, 0.3, 1.5, 0.2]`` did NOT raise.
* M5  Every exhausted retry sequence slept one extra full backoff
       interval (up to 60 s) before raising.
* M6  A 429 left a stale "last error was 5xx" flag, so a mixed
       500-then-429 sequence was counted as a 5xx storm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anthropic
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PIL import Image  # noqa: E402

from rlpe import llm_backends as lb  # noqa: E402
from rlpe.gemma_postprocess import _safe_bool  # noqa: E402
from rlpe.pipeline import (  # noqa: E402
    RadiolarianPipeline,
    _bbox_read_window,
    _normalize_bbox_xywh,
)
from rlpe.semantic_engine import SemanticEngine, _coerce_bbox  # noqa: E402
from rlpe.types import MatchResult  # noqa: E402

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _png(path: Path, size=(400, 300), color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


class _StubConfig:
    """Minimal ``config`` stand-in for ``RadiolarianPipeline``."""

    def __init__(self, out_dir: Path) -> None:
        self._out = out_dir
        self.use_yolo_figures = False
        self.yolo_model_path = ""

    def figures_dir(self) -> Path:
        return self._out / "figures"


def _pipeline(tmp_path: Path) -> RadiolarianPipeline:
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = _StubConfig(tmp_path)
    return pipe


class _FakeEngine:
    """Minimal SemanticEngine stand-in exposing only what segment_panels uses."""

    def __init__(self, raw_text: str) -> None:
        self.raw_text = raw_text
        self.config = {}

    def _infer_vision(self, system, prompt, image):  # noqa: ANN001
        return {"raw_text": self.raw_text, "fallback_used": False}


def _engine_with(raw_text: str) -> SemanticEngine:
    eng = SemanticEngine.__new__(SemanticEngine)
    eng.config = {}
    eng._infer_vision = _FakeEngine(raw_text)._infer_vision
    return eng


# ===========================================================================
# H1 — Stage-3 crop must use the xywh form the producers actually write
# ===========================================================================


class TestH1Stage3CropKeepsXywh:
    def test_normalize_bbox_xywh_keeps_valid_input(self):
        assert _normalize_bbox_xywh([10, 20, 80, 60]) == [10, 20, 80, 60]

    def test_normalize_bbox_xywh_repairs_negative_and_zero_extent(self):
        assert _normalize_bbox_xywh([10, 20, -80, 60]) == [10, 20, 80, 60]
        assert _normalize_bbox_xywh([10, 20, 0, 60]) == [10, 20, 1, 60]

    def test_normalize_bbox_xywh_rejects_garbage(self):
        assert _normalize_bbox_xywh(None) is None
        assert _normalize_bbox_xywh([1, 2, 3]) is None
        assert _normalize_bbox_xywh("nope") is None

    def test_stage3_crop_uses_the_stage3_box_not_a_swapped_one(self, tmp_path):
        """The crop must cover exactly the panel box.

        The stage-3 panel record is written by BOTH producers in xywh
        form (``PanelBox.bbox`` from ``_coerce_bbox`` and the YOLO
        fallback's ``[x, y, w, h]``).  Before the fix the crop site ran
        the corner normalizer over it and then unpacked the result as
        xywh, so a (100, 50, 200, 150) panel was cropped from
        (50, 100) with size (200, 300) — a completely different region.
        """
        plate = _png(tmp_path / "figs" / "plate.png", size=(400, 300))
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "P1",
                "panel_path": None,
                "bbox": None,
                "metadata": {
                    "llm_diagnostic": {
                        "stage3_panels": [
                            {
                                "panel_id": "P1",
                                "bbox": [100, 50, 200, 150],
                                "visible_label": None,
                                "confidence": 0.9,
                            }
                        ]
                    },
                    "figure_image_path": str(plate),
                },
            }
        ]
        out = _pipeline(tmp_path)._apply_stage3_bbox_crops(rows, "p1")
        md = out[0]["metadata"]
        crop_path = Path(md["llm_stage3_panel_path"])
        assert crop_path.is_file()
        with Image.open(crop_path) as im:
            assert im.size == (200, 150)
        # The persisted bbox keeps the producer's xywh form.
        assert md["llm_stage3_bbox"] == [100, 50, 200, 150]


# ===========================================================================
# H2 — one bad bbox must not destroy the whole figure's LLM work
# ===========================================================================


class TestH2MalformedPanelIsSkipped:
    def test_segment_panels_skips_bad_bbox_and_keeps_good_ones(self):
        raw = json.dumps(
            [
                {"panel_id": "1", "bbox": [0.1, 0.1, 0.3, 0.3], "confidence": 0.9},
                {"panel_id": "2", "bbox": [-0.5, 0.3, 0.4, 0.2], "confidence": 0.8},
                {"panel_id": "3", "bbox": [0.5, 0.5, 0.3, 0.3], "confidence": 0.7},
            ]
        )
        img = Image.new("RGB", (800, 600), "white")
        panels = _engine_with(raw).segment_panels(img, hint_count=3)
        assert [p.panel_id for p in panels] == ["1", "3"]

    def test_segment_panels_does_not_raise_on_a_bad_bbox(self):
        raw = json.dumps([{"panel_id": "1", "bbox": [-1, 0, 10, 10]}])
        img = Image.new("RGB", (800, 600), "white")
        # Must NOT raise — the pipeline's outer handler would otherwise
        # discard the figure's Stage 1 caption pairs and Stage 2 plate
        # classification along with Stage 3.
        panels = _engine_with(raw).segment_panels(img, hint_count=1)
        assert panels == []


# ===========================================================================
# M1 — read-back window must use the corner form
# ===========================================================================


class TestM1ReadWindowUsesCornerForm:
    def test_window_is_the_padded_corner_box(self):
        assert _bbox_read_window([100, 200, 550, 450]) == (75.0, 175.0, 575.0, 475.0)

    def test_window_does_not_add_the_origin_to_the_far_edge(self):
        """The old code computed the right edge as ``x1 + x2``."""
        x0, y0, x1, y1 = _bbox_read_window([100, 200, 550, 450])
        assert x1 == 575.0  # NOT 100 + 550 = 650
        assert y1 == 475.0  # NOT 200 + 450 = 650

    def test_window_rejects_degenerate_and_malformed(self):
        assert _bbox_read_window(None) is None
        assert _bbox_read_window([1, 2, 3]) is None
        assert _bbox_read_window([10, 10, 10, 10]) is None  # zero area
        assert _bbox_read_window([10, 10, 5, 5]) is None  # inverted


# ===========================================================================
# M4 — the "normalized coordinate > 1.0" guard must actually fire
# ===========================================================================


class TestM4CoerceBboxRangeGuard:
    def test_docstring_example_raises(self):
        """``[0.5, 0.3, 1.5, 0.2]`` is the docstring's own example."""
        with pytest.raises(ValueError):
            _coerce_bbox([0.5, 0.3, 1.5, 0.2], 1000, 1000)

    def test_sliver_still_raises(self):
        with pytest.raises(ValueError):
            _coerce_bbox([0.5, 0.3, 0.4, 1.005], 1000, 1000)

    def test_negative_still_raises(self):
        with pytest.raises(ValueError):
            _coerce_bbox([-0.5, 0.3, 0.4, 0.2], 1000, 1000)

    def test_pixel_bbox_is_untouched(self):
        assert _coerce_bbox([10, 20, 100, 200], 800, 600) == (10, 20, 100, 200)

    def test_pixel_bbox_at_the_origin_is_not_mistaken_for_normalized(self):
        """``[0, 0, 100, 80]`` is a legitimate pixel box, not a malformed
        normalized one — it must not raise."""
        assert _coerce_bbox([0, 0, 100, 80], 800, 600) == (0, 0, 100, 80)

    def test_normalized_bbox_still_scales(self):
        x, y, w, h = _coerce_bbox([0.1, 0.1, 0.3, 0.4], 1000, 800)
        assert (x, y) == (100, 80)


# ===========================================================================
# H3 / H12 / M5 / M6 — the retry loop
# ===========================================================================


def _backend_with_statuses(statuses, max_retries=3):
    """Build a backend whose API always fails with the given statuses.

    The last status repeats once the sequence is exhausted, so a retry
    loop that runs to the end still sees a clean API error (and not an
    IndexError from the test harness).
    """
    import anthropic
    import httpx

    owner = {"seq": list(statuses), "last": statuses[-1]}

    class _Messages:
        def create(self, **kw):  # noqa: ANN003
            if owner["seq"]:
                status = owner["seq"].pop(0)
            else:
                status = owner["last"]
            owner["last"] = status
            resp = httpx.Response(
                status, request=httpx.Request("POST", "https://example.com/v1/messages")
            )
            if status == 429:
                raise anthropic.RateLimitError("429", response=resp, body=None)
            if status >= 500:
                raise anthropic.InternalServerError("500", response=resp, body=None)
            raise anthropic.BadRequestError("400", response=resp, body=None)

    class _Client:
        def __init__(self):
            self.messages = _Messages()

    backend = lb.AnthropicCompatBackend(
        api_key="sk-test-abcdefghijklmnopqrstuvwxyz",
        base_url="https://example.com",
        model="m",
        data_outbound_policy="api_redacted",
        max_retries=max_retries,
    )
    backend._client = _Client()
    return backend, owner


class TestH3FallbackBackendFires:
    def test_first_attempt_4xx_recommends_the_fallback(self, monkeypatch):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([400], max_retries=3)
        backend.set_fallback_backend("gemma4")
        with pytest.raises(lb.FallbackRecommendedError) as exc:
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert exc.value.recommended_backend == "gemma4"

    def test_first_attempt_4xx_retries_the_primary_once(self, monkeypatch):
        """The helper's contract: retry the primary once, then switch."""
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, owner = _backend_with_statuses([400], max_retries=3)
        backend.set_fallback_backend("gemma4")
        with pytest.raises(lb.FallbackRecommendedError):
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        # 1 initial + 1 primary retry -> 2 calls before the recommendation
        assert backend.total_calls == 2

    def test_without_a_fallback_the_4xx_still_fails_fast(self, monkeypatch):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([400], max_retries=3)
        with pytest.raises(anthropic.BadRequestError) as exc:
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert not isinstance(exc.value, lb.FallbackRecommendedError)
        assert backend.total_calls == 1


class TestH12RetryCounts:
    @pytest.mark.parametrize("max_retries", [0, 1, 2, 3])
    def test_429_gets_max_retries_retries(self, monkeypatch, max_retries):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([429], max_retries=max_retries)
        with pytest.raises(anthropic.RateLimitError):
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert backend.total_calls == max_retries + 1

    @pytest.mark.parametrize("max_retries", [0, 1, 2, 3])
    def test_5xx_gets_the_same_number_of_attempts(self, monkeypatch, max_retries):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([500], max_retries=max_retries)
        with pytest.raises(anthropic.InternalServerError):
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert backend.total_calls == max_retries + 1

    def test_max_retries_one_still_retries_a_429(self, monkeypatch):
        """A single transient rate limit must not kill the call."""
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([429], max_retries=1)
        with pytest.raises(anthropic.RateLimitError):
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert backend.total_calls == 2


class TestM5NoSleepAfterTheFinalAttempt:
    def test_no_sleep_happens_after_the_last_attempt(self, monkeypatch):
        sleeps: list[float] = []
        monkeypatch.setattr(lb.time, "sleep", lambda s: sleeps.append(s))
        backend, _ = _backend_with_statuses([500], max_retries=3)
        with pytest.raises(anthropic.InternalServerError):
            backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert backend.total_calls == 4
        # 4 attempts -> only 3 waits (the one after the last attempt is
        # pure waste: the loop raises immediately afterwards).
        assert len(sleeps) == 3


class TestM6StormAttribution:
    def test_a_429_sequence_is_not_counted_as_a_5xx_storm(self, monkeypatch):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([429], max_retries=2)
        for _ in range(3):
            with pytest.raises(anthropic.RateLimitError):
                backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert getattr(backend, "_storm_count", 0) == 0
        assert backend.in_5xx_storm() is False

    def test_a_mixed_500_then_429_sequence_is_not_a_storm(self, monkeypatch):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([500, 429, 429], max_retries=2)
        for _ in range(3):
            with pytest.raises(anthropic.RateLimitError):
                backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert getattr(backend, "_storm_count", 0) == 0
        assert backend.in_5xx_storm() is False

    def test_a_real_5xx_sequence_still_counts(self, monkeypatch):
        monkeypatch.setattr(lb.time, "sleep", lambda s: None)
        backend, _ = _backend_with_statuses([500], max_retries=1)
        for _ in range(3):
            with pytest.raises(anthropic.InternalServerError):
                backend._call_api("sys", [{"role": "user", "content": "u"}])
        assert getattr(backend, "_storm_count", 0) >= 3
        assert backend.in_5xx_storm() is True


# ===========================================================================
# H4 / H5 — the JSON parser
# ===========================================================================


class TestH4ExampleDoesNotShadowTheAnswer:
    def test_inline_think_example_does_not_win(self):
        raw = (
            '<think>The schema is {"species": "species name"}.</think>'
            '{"label":"1","species":"Triactoma kamoensis","confidence":0.9}'
        )
        assert lb.parse_json_from_text(raw)["species"] == "Triactoma kamoensis"

    def test_prose_preamble_example_does_not_win(self):
        raw = 'Example: {"label": "x", "species": "Exampleus foo"}\nAnswer: {"label":"1","species":"Genus bar"}'
        assert lb.parse_json_from_text(raw)["species"] == "Genus bar"

    def test_a_plain_answer_is_unaffected(self):
        raw = '{"label":"1","species":"Genus bar"}'
        assert lb.parse_json_from_text(raw)["species"] == "Genus bar"


class TestH5TrailingComma:
    def test_trailing_comma_in_an_object_is_recovered(self):
        raw = '{"label": "1", "species": "Triactoma kamoensis",}'
        assert lb.parse_json_from_text(raw)["species"] == "Triactoma kamoensis"

    def test_trailing_comma_with_more_keys_is_recovered(self):
        raw = '{"label": "1", "species": "Triactoma kamoensis", "confidence": 0.9,}'
        assert lb.parse_json_from_text(raw)["species"] == "Triactoma kamoensis"

    def test_engine_parser_also_recovers(self):
        from rlpe.semantic_engine import _safe_json_loads

        parsed = _safe_json_loads('{"label": "1", "species": "Genus bar",}')
        assert parsed["species"] == "Genus bar"

    def test_genuinely_broken_json_still_raises(self):
        from rlpe.semantic_engine import _safe_json_loads

        with pytest.raises(ValueError):
            _safe_json_loads("not json at all")


# ===========================================================================
# M3 — the is_radiolarian refusal contract
# ===========================================================================


class TestM3IsRadiolarianBoolean:
    def test_string_false_is_treated_as_false(self):
        assert _safe_bool("false") is False
        assert _safe_bool("FALSE") is False
        assert _safe_bool(" true ") is True
        assert _safe_bool(False) is False
        assert _safe_bool(True) is True

    def test_string_false_honours_the_refusal_contract(self, tmp_path, monkeypatch):
        import rlpe.gemma_postprocess as gp

        panel = tmp_path / "p1.png"
        Image.new("RGB", (40, 30), "white").save(panel)

        monkeypatch.setattr(
            gp,
            "gemma_match_panel",
            lambda runtime, panel_image, caption_text, ocr_labels, system_prompt: {
                "label": "1",
                "species": "not a radiolarian specimen",
                "is_radiolarian": "false",
                "confidence": 0.95,
                "reasoning": "page header",
            },
        )
        match = MatchResult(
            paper_id="p1",
            figure_id="f1",
            panel_id="1",
            species="Originus sp.",
            panel_path=str(panel),
            bbox=[0, 0, 40, 30],
            confidence=0.5,
        )
        gp.apply_gemma_to_matches(
            runtime=object(),
            matches=[match],
            caption_text="cap",
            ocr_labels=["1"],
            conf_threshold=0.70,
            prompt_lang="en",
        )
        assert match.species is None
        assert match.metadata.get("llm_rejected_non_radiolarian") is True
