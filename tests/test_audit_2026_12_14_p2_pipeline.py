"""Regression tests for the 2026-12-14 audit, P2 group ``pipeline``.

Covers: the unreachable bbox-recovery branch removal is asserted by the
existing phase-67 suite; here we pin the review-flag helper, the non-plate
stub predicate, the cheaper plate-image fingerprint and the corrected-species
overlay semantics that ``_apply_review_corrections`` now guarantees.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe.pipeline import (  # noqa: E402
    RadiolarianPipeline,
    flag_review,
    is_non_species_stub_row,
)

# --- flag_review: one implementation for the 7 copy-pasted blocks -----------


def test_flag_review_soft_keeps_an_existing_verdict() -> None:
    md = {"needs_review": False}

    flag_review(md, "low_confidence")

    assert md["needs_review"] is False
    assert md["review_reasons"] == ["low_confidence"]


def test_flag_review_soft_sets_the_flag_when_absent() -> None:
    md: dict = {}

    flag_review(md, "missing_caption_text")

    assert md["needs_review"] is True
    assert md["review_reasons"] == ["missing_caption_text"]


def test_flag_review_hard_overrides_a_false_verdict() -> None:
    md = {"needs_review": False}

    flag_review(md, "panel_label_mismatch", hard=True)

    assert md["needs_review"] is True


def test_flag_review_does_not_duplicate_reasons() -> None:
    md: dict = {}

    flag_review(md, "low_confidence")
    flag_review(md, "low_confidence")
    flag_review(md, "heuristic_low_conf_species")

    assert md["review_reasons"] == ["low_confidence", "heuristic_low_conf_species"]


def test_flag_review_copies_the_reason_list() -> None:
    shared = ["already_here"]
    md = {"review_reasons": shared}

    flag_review(md, "low_confidence")

    assert shared == ["already_here"], "the caller's list must not be mutated"
    assert md["review_reasons"] == ["already_here", "low_confidence"]


# --- non-plate stubs survive the species-aware GROBID fallback --------------


@pytest.mark.parametrize(
    "row",
    [
        {"metadata": {"extraction_source": "geo_vision"}, "panel_id": "GEO_VISION_MAP"},
        {"metadata": {"extraction_source": "schematic_vision"}, "panel_id": "X"},
        {"metadata": {"extraction_source": "range_chart"}, "panel_id": "RANGE_CHART"},
        {"metadata": {}, "panel_id": "RANGE_CHART"},
        {"metadata": {}, "panel_id": "SCHEMATIC_DIAGRAM"},
        {"metadata": {}, "panel_id": "MAP_CONTEXT"},
    ],
)
def test_non_species_stub_rows_are_recognised(row: dict) -> None:
    assert is_non_species_stub_row(row) is True


def test_plate_rows_are_not_non_species_stubs() -> None:
    row = {"metadata": {"extraction_source": "opendataloader"}, "panel_id": "3"}

    assert is_non_species_stub_row(row) is False


# --- plate fingerprint is cheap but still content-sensitive -----------------


def test_plate_ocr_image_hash_is_stable_and_shape_aware() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    same = np.zeros((64, 64, 3), dtype=np.uint8)
    other = np.zeros((64, 64, 3), dtype=np.uint8)
    other[10, 10] = 255

    first = RadiolarianPipeline._plate_ocr_image_hash(img)

    assert first == RadiolarianPipeline._plate_ocr_image_hash(same)
    assert first != RadiolarianPipeline._plate_ocr_image_hash(other)
    assert first != RadiolarianPipeline._plate_ocr_image_hash(np.zeros((32, 32, 3), dtype=np.uint8))


# --- corrected_species overlay semantics ------------------------------------


def _pipeline_with_corrections(tmp_path: Path, entries: list[dict]) -> RadiolarianPipeline:
    work = tmp_path / "work"
    corr_dir = work / "corrections"
    corr_dir.mkdir(parents=True)
    with (corr_dir / "corrections.jsonl").open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(
        work_dir=work,
        resolved_output_dir=lambda: work,
        extra={},
    )
    return pipe


def _row(**over: object) -> dict:
    row = {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": "1",
        "panel_path": "/work/p1/panels/panel_01.png",
        "species": "Wrongus species",
        "metadata": {},
    }
    row.update(over)
    return row


def test_empty_corrected_species_clears_the_row(tmp_path: Path) -> None:
    pipe = _pipeline_with_corrections(
        tmp_path,
        [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "corrected_species": ""}],
    )

    rows = pipe._apply_review_corrections([_row()])

    assert rows[0]["species"] == ""


def test_null_corrected_species_is_no_opinion(tmp_path: Path) -> None:
    """The API writes null on every image-verified-only correction."""
    pipe = _pipeline_with_corrections(
        tmp_path,
        [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "corrected_species": None,
                "image_verified": True,
            }
        ],
    )

    rows = pipe._apply_review_corrections([_row()])

    assert rows[0]["species"] == "Wrongus species"
    assert rows[0]["metadata"]["image_verified"] is True


def test_panel_path_correction_falls_back_to_the_renamed_file(tmp_path: Path) -> None:
    """A correction captured against the previous export must still apply."""
    pipe = _pipeline_with_corrections(
        tmp_path,
        [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_path": "panel_01.png",
                "corrected_species": "Genus ok",
            }
        ],
    )
    renamed = _row(
        panel_path="/work/p1/panels/Bandini_2011_Genus_species_panel_01.png",
        panel_id="1",
    )

    rows = pipe._apply_review_corrections([renamed])

    assert rows[0]["species"] == "Genus ok"
    assert rows[0]["metadata"]["review_corrected"] is True
