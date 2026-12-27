"""Stage 3 bbox coordinate-format regression tests.

Step-5 (and some other vision models) intermittently answer the Stage 3
prompt with corner coordinates ``[x1, y1, x2, y2]`` even though the prompt
asks for ``[x, y, w, h]``.  Interpreted as width/height those boxes
overlap their neighbours, so crops show the neighbouring printed panel
number and the wrong specimen.  These tests pin the batch-level format
detection and the coercion of corner boxes.
"""

from __future__ import annotations

import json

from PIL import Image

from rlpe.semantic_engine import PanelBox, SemanticEngine


class _FakeEngine:
    def __init__(self, raw_text: str) -> None:
        self.raw_text = raw_text

    def _infer_vision(self, system, prompt, image):  # noqa: ANN001
        return {"raw_text": self.raw_text, "fallback_used": False}


def _engine_with(raw_text: str) -> SemanticEngine:
    eng = SemanticEngine.__new__(SemanticEngine)
    eng.config = {}
    eng._infer_vision = _FakeEngine(raw_text)._infer_vision
    return eng


def _corner_payload() -> str:
    """Four panels in a 4-column row answering in corner form."""

    return json.dumps(
        [
            {"panel_id": "1", "bbox": [0, 0, 300, 250], "visible_label": "1"},
            {"panel_id": "2", "bbox": [300, 0, 550, 300], "visible_label": "2"},
            {"panel_id": "3", "bbox": [550, 0, 850, 250], "visible_label": "3"},
            {"panel_id": "4", "bbox": [850, 0, 1093, 300], "visible_label": "4"},
        ]
    )


def _xywh_payload() -> str:
    return json.dumps(
        [
            {"panel_id": "1", "bbox": [0, 0, 300, 250], "visible_label": "1"},
            {"panel_id": "2", "bbox": [300, 0, 250, 300], "visible_label": "2"},
            {"panel_id": "3", "bbox": [550, 0, 300, 250], "visible_label": "3"},
            {"panel_id": "4", "bbox": [850, 0, 243, 300], "visible_label": "4"},
        ]
    )


def test_segment_panels_detects_corner_format_and_converts_to_xywh():
    img = Image.new("RGB", (1093, 1418), "white")
    panels = _engine_with(_corner_payload()).segment_panels(img, hint_count=4)
    assert [p.visible_label for p in panels] == ["1", "2", "3", "4"]
    assert [p.bbox for p in panels] == [
        (0, 0, 300, 250),
        (300, 0, 250, 300),
        (550, 0, 300, 250),
        (850, 0, 243, 300),
    ]


def test_segment_panels_keeps_xywh_when_extents_are_sizes():
    img = Image.new("RGB", (1093, 1418), "white")
    panels = _engine_with(_xywh_payload()).segment_panels(img, hint_count=4)
    assert [p.bbox for p in panels] == [
        (0, 0, 300, 250),
        (300, 0, 250, 300),
        (550, 0, 300, 250),
        (850, 0, 243, 300),
    ]


def test_segment_panels_mixed_batch_falls_back_per_box():
    # Three corner boxes + one already in xywh form.
    raw = json.dumps(
        [
            {"panel_id": "1", "bbox": [0, 0, 300, 250], "visible_label": "1"},
            {"panel_id": "2", "bbox": [300, 0, 550, 300], "visible_label": "2"},
            {"panel_id": "3", "bbox": [550, 0, 850, 250], "visible_label": "3"},
            {"panel_id": "4", "bbox": [850, 0, 243, 300], "visible_label": "4"},
        ]
    )
    img = Image.new("RGB", (1093, 1418), "white")
    panels = _engine_with(raw).segment_panels(img, hint_count=4)
    by_label = {p.visible_label: p.bbox for p in panels}
    assert by_label["1"] == (0, 0, 300, 250)
    assert by_label["2"] == (300, 0, 250, 300)
    assert by_label["3"] == (550, 0, 300, 250)
    # Box 4 was valid xywh (850+243 == 1093) so it must stay untouched.
    assert by_label["4"] == (850, 0, 243, 300)


def test_coerce_bbox_corner_format():
    from rlpe.semantic_engine import _coerce_bbox

    assert _coerce_bbox([300, 0, 550, 300], 1093, 1418, bbox_format="xyxy") == (
        300,
        0,
        250,
        300,
    )
    assert _coerce_bbox([300, 0, 550, 300], 1093, 1418) == (300, 0, 550, 300)


def test_resolve_bbox_format_prefers_corner_for_tiling_boxes():
    from rlpe.semantic_engine import _resolve_bbox_format

    corners = [[0, 0, 300, 250], [300, 0, 550, 300], [550, 0, 850, 250]]
    assert _resolve_bbox_format(corners, 1093, 1418) == "xyxy"
    sizes = [[0, 0, 300, 250], [300, 0, 250, 300], [550, 0, 300, 250]]
    assert _resolve_bbox_format(sizes, 1093, 1418) == "xywh"


def test_panel_box_roundtrip_keeps_xywh():
    p = PanelBox(panel_id="2", bbox=(300, 0, 250, 300), visible_label="2")
    assert p.to_dict()["bbox"] == [300, 0, 250, 300]
