from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from rlpe.opendataloader_extractor import (
    FigureCaptionPair,
    _build_figures_from_plate_captions,
    _rescue_missing_images,
)


def test_each_fig_caption_claims_only_its_adjacent_image(tmp_path):
    images = [
        {
            "type": "image",
            "id": 61,
            "page number": 4,
            "source": "imageFile3.png",
            "bounding box": [102, 505, 495, 754],
        },
        {
            "type": "image",
            "id": 63,
            "page number": 4,
            "source": "imageFile4.png",
            "bounding box": [53, 137, 536, 447],
        },
    ]
    caps = [
        {
            "kind": "fig",
            "plate_number": 3,
            "page_number": 4,
            "content": "Fig. 3 Age map",
            "element": {"bounding box": [53, 460, 536, 500]},
        },
        {
            "kind": "fig",
            "plate_number": 4,
            "page_number": 4,
            "content": "Fig. 4 Triassic radiolarians",
            "element": {"bounding box": [53, 60, 536, 130]},
        },
    ]
    (tmp_path / "imageFile3.png").write_bytes(b"x")
    (tmp_path / "imageFile4.png").write_bytes(b"x")
    pairs, _ = _build_figures_from_plate_captions(caps, images, tmp_path, "pid", caption_window=5)
    by_num = {p.metadata["plate_number"]: [Path(x).name for x in p.image_paths] for p in pairs}
    assert by_num[3] == ["imageFile3.png"]
    assert by_num[4] == ["imageFile4.png"]
    all_imgs = [n for v in by_num.values() for n in v]
    assert len(all_imgs) == len(set(all_imgs))


def test_rescue_does_not_reuse_claimed_or_sibling_images(tmp_path):
    p1 = FigureCaptionPair(
        figure_id="cap1",
        page_number=5,
        image_paths=[],
        caption_text="Fig. 5 Jurassic radiolarians ...",
        merged_bbox=None,
    )
    p2 = FigureCaptionPair(
        figure_id="cap2",
        page_number=5,
        image_paths=[],
        caption_text="Fig. 6 Jurassic radiolarians ...",
        merged_bbox=None,
    )
    kids = [
        {
            "type": "image",
            "id": 70,
            "page number": 5,
            "source": "imageFile5.png",
            "bounding box": [0, 0, 500, 700],
        }
    ]
    out = _rescue_missing_images([p1, p2], kids, tmp_path, "pid", caption_window=5)
    assigned = [Path(x).name for p in out for x in p.image_paths]
    assert assigned.count("imageFile5.png") <= 1
    unpaired = [p for p in out if not p.image_paths]
    assert unpaired and all(p.metadata.get("image_unpaired") for p in unpaired)
