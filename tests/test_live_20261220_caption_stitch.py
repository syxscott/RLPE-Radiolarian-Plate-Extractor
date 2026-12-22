from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from rlpe.opendataloader_extractor import _normalize_od_caption_text, _stitch_caption_blocks


def test_stitches_truncated_caption_with_following_paragraph():
    kids = [
        {
            "type": "caption",
            "page number": 4,
            "content": "Fig.Fig.44 Triassic radiolarian and conodont fragment from the chert of the Omama Complex. (1–6) Pseudostylosphaera? sp. (7)",
        },
        {
            "type": "paragraph",
            "page number": 4,
            "content": "Triassocampe? sp. (8) Hozmadia? sp. (9–11) Conodont fragment.",
        },
        {
            "type": "paragraph",
            "page number": 4,
            "content": "Body prose that starts a new paragraph.",
        },
    ]
    out = _stitch_caption_blocks(kids)
    cap = [k for k in out if k["type"] == "caption"][0]
    assert "Triassocampe? sp. (8) Hozmadia? sp." in cap["content"]
    assert not any(
        k.get("content", "").startswith("Triassocampe?") and k["type"] == "paragraph" for k in out
    )


def test_stitches_mid_enumeration_caption():
    kids = [
        {
            "type": "caption",
            "page number": 6,
            "content": "Fig.Fig.6 6 Middle Jurassic radiolarians from the Omama Complex. (1) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2–20, 22, 23,",
        },
        {
            "type": "paragraph",
            "page number": 6,
            "content": "25–28) Closed nassellarian. (21, 29) Eucyritidiellum sp. (24, 30–35) Nassellaria gen. et sp. indet.",
        },
    ]
    out = _stitch_caption_blocks(kids)
    cap = [k for k in out if k["type"] == "caption"][0]
    assert "(24, 30–35) Nassellaria gen. et sp. indet." in cap["content"]


def test_does_not_stitch_complete_caption():
    kids = [
        {
            "type": "caption",
            "page number": 7,
            "content": "Fig. 7 Middle Jurassic radiolarians from the Omama Complex. (1–17) Closed nassellarian. (18–26) Nassellaria gen. et sp. indet.",
        },
        {"type": "paragraph", "page number": 7, "content": "Next section body text."},
    ]
    out = _stitch_caption_blocks(kids)
    cap = [k for k in out if k["type"] == "caption"][0]
    assert "Next section" not in cap["content"]
    assert len(out) == 2


def test_does_not_stitch_other_page_paragraph():
    kids = [
        {"type": "caption", "page number": 4, "content": "Fig. 4 ... (7)"},
        {"type": "paragraph", "page number": 5, "content": "Triassocampe? sp. (8)"},
    ]
    out = _stitch_caption_blocks(kids)
    assert len(out) == 2


def test_normalize_prefix_variants():
    assert _normalize_od_caption_text("Fig.Fig.44 Triassic").startswith("Fig. 4 ")
    assert _normalize_od_caption_text("Fig. Fig.5 Middle5").startswith("Fig. 5 ")
    assert _normalize_od_caption_text("Fig.Fig.6 6 Middle").startswith("Fig. 6 ")
    assert _normalize_od_caption_text("Fig. 8Fig. 8 Middle").startswith("Fig. 8 ")
    assert _normalize_od_caption_text("Fig. 10 Fig. 10 Middle").startswith("Fig. 10 ")
    assert _normalize_od_caption_text("Fig. 3 Age").startswith("Fig. 3 ")
    assert _normalize_od_caption_text("The Fig. 2 shows") == "The Fig. 2 shows"


def test_stitches_list_item_caption_with_following_label_group():
    kids = [
        {
            "type": "list",
            "page number": 11,
            "list items": [
                {
                    "type": "list item",
                    "content": (
                        "Fig. 10 Fig. 10 Middle Jurassic radiolarians from the "
                        "Kurohone–Kiryu Complex. (1, 4) Striatojaponocapsa sp. cf. "
                        "S. plicarum (Yao)."
                    ),
                }
            ],
        },
        {
            "type": "paragraph",
            "page number": 11,
            "content": (
                "(2, 3, 5) Closed nassellarian. (6) Eucyritidiellum sp. "
                "(7) Archaeodictyomitra sp. (8–18) Hsuum sp. (19) Parahsuum sp."
            ),
        },
    ]
    out = _stitch_caption_blocks(kids)
    assert len(out) == 1
    item = out[0]["list items"][0]["content"]
    assert item.startswith("Fig. 10 Middle Jurassic")
    assert "(2, 3, 5) Closed nassellarian." in item


def test_non_caption_list_is_not_merged_with_following_paragraph():
    kids = [
        {
            "type": "list",
            "page number": 3,
            "list items": [{"type": "list item", "content": "1. body list item"}],
        },
        {"type": "paragraph", "page number": 3, "content": "(1) another body list item"},
    ]
    out = _stitch_caption_blocks(kids)
    assert len(out) == 2


def test_normalize_strips_duplicated_figure_number_inside_title():
    out = _normalize_od_caption_text(
        "Fig. Fig.5 Middle5 Jurassic radiolarians from the Omama Complex. (1) Closed."
    )
    assert out == ("Fig. 5 Middle Jurassic radiolarians from the Omama Complex. (1) Closed.")
