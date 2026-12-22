from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rlpe.converters import sample_records_from_matches
from rlpe.types import MatchResult


def _match(caption: str):
    return MatchResult(
        paper_id="p",
        figure_id="od_plate_p004_pl04",
        panel_id="1",
        species="Genus species",
        panel_path=None,
        bbox=None,
        confidence=0.5,
        caption_snippet=caption,
        metadata={"page_index": 4},
    )


def test_bare_parenthesized_panel_numbers_are_not_samples():
    caption = "(1) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2–20, 22, 23, 25–28) Closed nassellarian."
    sids = {s["sample_id"] for s in sample_records_from_matches([_match(caption)])}
    assert not any(s.startswith("L_") for s in sids), sids


def test_explicit_sample_keyword_still_extracted():
    sids = {
        s["sample_id"]
        for s in sample_records_from_matches([_match("Sample 100A from the Omama Complex.")])
    }
    assert any("100A" in s for s in sids), sids
