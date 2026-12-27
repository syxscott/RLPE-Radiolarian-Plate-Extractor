"""Regression tests for plate-caption classification and image pairing."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from rlpe.opendataloader_extractor import (
    _build_figures_from_plate_captions,
    _find_plate_captions,
)


def _image(image_id: int, page: int, area: int, source: str) -> dict:
    side = int(math.sqrt(area))
    return {
        "id": image_id,
        "page number": page,
        "bounding box": [0, 0, side, side],
        "source": source,
    }


def _write_image(root: Path, name: str) -> str:
    path = root / name
    Image.new("RGB", (8, 8), "white").save(path)
    return name


def test_find_plate_captions_marks_figure_plate_caption_as_plate_like():
    kids = [
        {
            "type": "paragraph",
            "page number": 20,
            "content": (
                "Fig. 8 Facing page. Radiolarians first appearing in Assemblage 3. "
                "1, Loffa mulleri; 2, Sarla curvata; 3, Capnuchosphaera lenticulata."
            ),
        }
    ]

    caps = _find_plate_captions(kids)

    assert len(caps) == 1
    assert caps[0]["plate_like"] is True


def test_facing_plate_caption_skips_same_page_table_for_adjacent_plate(tmp_path):
    table = _write_image(tmp_path, "table.png")
    plate = _write_image(tmp_path, "plate.png")
    images = [
        _image(1, 20, 236610, table),
        _image(2, 21, 353916, plate),
    ]
    caps = [
        {
            "kind": "fig",
            "plate_number": 8,
            "page_number": 20,
            "content": "Fig. 8 Facing page. Radiolarians first appearing in Assemblage 3.",
            "plate_like": True,
        }
    ]

    pairs, _ = _build_figures_from_plate_captions(caps, images, tmp_path, "paper", 5)

    assert [Path(path).name for path in pairs[0].image_paths] == ["plate.png"]


def test_non_facing_plate_caption_prefers_same_page_image(tmp_path):
    previous = _write_image(tmp_path, "previous.png")
    same = _write_image(tmp_path, "same.png")
    images = [
        _image(1, 14, 353916, previous),
        _image(2, 15, 176958, same),
    ]
    caps = [
        {
            "kind": "fig",
            "plate_number": 5,
            "page_number": 15,
            "content": "Fig. 5 Radiolarians first appearing in assemblages 2a and 2b.",
            "plate_like": True,
        }
    ]

    pairs, _ = _build_figures_from_plate_captions(caps, images, tmp_path, "paper", 5)

    assert [Path(path).name for path in pairs[0].image_paths] == ["same.png"]


def test_plate_caption_keeps_all_same_page_component_images(tmp_path):
    first = _write_image(tmp_path, "first.png")
    second = _write_image(tmp_path, "second.png")
    images = [
        _image(1, 10, 10000, first),
        _image(2, 10, 20000, second),
    ]
    caps = [
        {
            "kind": "fig",
            "plate_number": 5,
            "page_number": 10,
            "content": "Fig. 5 Radiolarians first appearing in assemblages 2a and 2b.",
            "plate_like": True,
        }
    ]

    pairs, claimed = _build_figures_from_plate_captions(caps, images, tmp_path, "paper", 5)

    assert [Path(path).name for path in pairs[0].image_paths] == ["first.png", "second.png"]
    assert claimed == {1, 2}


def test_facing_plate_claims_next_page_before_chart_caption(tmp_path):
    plate = _write_image(tmp_path, "plate.png")
    images = [_image(1, 6, 20000, plate)]
    caps = [
        {
            "kind": "fig",
            "plate_number": 1,
            "page_number": 5,
            "content": "Fig. 1 Facing page. Radiolarians first appearing in Assemblage 1.",
            "plate_like": True,
        },
        {
            "kind": "fig",
            "plate_number": 2,
            "page_number": 6,
            "content": "Fig. 2 Geological map of the study area.",
            "plate_like": False,
        },
    ]

    pairs, claimed = _build_figures_from_plate_captions(caps, images, tmp_path, "paper", 5)
    by_number = {pair.metadata["plate_number"]: pair for pair in pairs}

    assert [Path(path).name for path in by_number[1].image_paths] == ["plate.png"]
    assert by_number[2].image_paths == []
    assert by_number[2].metadata["no_images"] is True
    assert claimed == {1}


def test_find_plate_captions_expands_split_paragraph_and_list_caption():
    kids = [
        {
            "type": "paragraph",
            "page number": 15,
            "content": (
                "Fig. 4 Facing page. Radiolarians first appearing in Assemblage 1. "
                "1, Genus alpha Author, GSC 1. Scale bar"
            ),
        },
        {
            "type": "list",
            "page number": 15,
            "content": "",
            "list items": [
                {"content": "= 90 µm. 2, Genus beta Author, GSC 2. Scale bar"},
                {"content": "= 90 µm. 3, Genus gamma Author, GSC 3. Scale bar"},
            ],
        },
        {
            "type": "paragraph",
            "page number": 15,
            "content": "= 80 µm. 4, Genus delta Author, GSC 4. Scale bar = 80 µm.",
        },
    ]

    caps = _find_plate_captions(kids)

    assert len(caps) == 1
    assert "2, Genus beta" in caps[0]["content"]
    assert "3, Genus gamma" in caps[0]["content"]
    assert "4, Genus delta" in caps[0]["content"]


def test_facing_plate_does_not_jump_to_nonadjacent_larger_image(tmp_path):
    adjacent = _write_image(tmp_path, "adjacent.png")
    far = _write_image(tmp_path, "far.png")
    images = [
        _image(1, 6, 10000, adjacent),
        _image(2, 8, 1000000, far),
    ]
    caps = [
        {
            "kind": "fig",
            "plate_number": 1,
            "page_number": 5,
            "content": "Fig. 1 Facing page. Radiolarians first appearing in Assemblage 1.",
            "plate_like": True,
        }
    ]

    pairs, claimed = _build_figures_from_plate_captions(caps, images, tmp_path, "paper", 5)

    assert [Path(path).name for path in pairs[0].image_paths] == ["adjacent.png"]
    assert claimed == {1}
