"""A2 caption-dedup regression tests.

OpenDataLoader sometimes emits the same caption segment twice (Liang 2021
Fig. 9: ``"Fig. 9 ...\n\nFig. 9 ...\nFig. 10 ..."``). ``_extract_figures``
now collapses identical / near-identical segments before returning, keeping
the most complete copy and leaving normal multi-panel captions untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlpe.opendataloader_extractor import (  # noqa: E402
    OpenDataLoaderExtractor,
    _dedup_caption_text,
)


class TestCaptionDedupText:
    def test_exact_duplicate_is_collapsed(self):
        assert _dedup_caption_text("Fig. 9 A\n\nFig. 9 A") == "Fig. 9 A"

    def test_exact_duplicate_plate_marker_is_collapsed(self):
        assert _dedup_caption_text("Plate 1 A\n\nPlate 1 A") == "Plate 1 A"

    def test_inline_exact_duplicate_is_collapsed(self):
        assert _dedup_caption_text("Figure 9 A Figure 9 A") == "Figure 9 A"

    def test_near_duplicate_keeps_longer_copy(self):
        base = "Fig. 9 A short caption about the biostratigraphic ages of the CQMB"
        longer = base + " (updated)"
        assert _dedup_caption_text(base + "\n\n" + longer) == longer

    def test_equal_length_near_duplicate_keeps_first(self):
        first = "Fig. 9 A short caption about the biostratigraphic ages of the CQMB (alpha)"
        second = "Fig. 9 A short caption about the biostratigraphic ages of the CQMB (bravo)"
        assert _dedup_caption_text(first + "\n\n" + second) == first

    def test_duplicate_removed_but_following_figure_kept(self):
        first = "Fig. 9 The compilation of ages in the CQMB"
        following = "Fig. 10 Microscopic petrology of Mayer Kangri sandstone samples."
        out = _dedup_caption_text(f"{first}\n\n{first}\n{following}")
        assert out == f"{first}\n{following}"

    def test_live_liang_fig9_duplicate_shape(self):
        fig9 = (
            "Fig. 9 The compilation of the biostratigraphic ages for the late "
            "Permian–Triassic trench-slope basin successions in the CQMB"
        )
        fig10 = (
            "Fig. 10 Microscopic petrology of Mayer Kangri sandstone, dioritic "
            "porphyrite and andesite samples. (a)–(c) Photomicrographs."
        )
        out = _dedup_caption_text(f"{fig9}\n\n{fig9}\n{fig10}")
        assert out == f"{fig9}\n{fig10}"
        assert out.count("compilation of the biostratigraphic ages") == 1

    def test_distinct_figure_segments_are_preserved(self):
        cap = "Fig. 9 A short caption.\n\nFig. 10 Another distinct caption."
        assert _dedup_caption_text(cap) == cap

    def test_normal_long_caption_unchanged(self):
        cap = (
            "Fig. 4. Time-calibrated tree of spumellarians and their related taxa derived from "
            "the relaxed molecular clock method implemented in MCMC tree. A total of four time "
            "constraints are indicated by arrowheads. Blue bars indicate 95% credible intervals "
            "of the divergence-time estimates. Ac = Acantharia; Sp = Spumellaria; Na = "
            "Nassellaria; Mz = Mesozoic; Cz = Cenozoic. Each node can be found in the main text."
        )
        assert _dedup_caption_text(cap) == cap

    def test_multi_panel_caption_unchanged(self):
        cap = (
            "Fig. 2. Lithology of the Yangtou Section. (A) Dolomite of the Doushantuo Formation. "
            "(B) Boundary between the Doushantuo and Liuchapo Formations. (C) Chert with shale "
            "in the lower Liuchapo Formation. (D) Chert interbedded with mudstone in the upper "
            "Liuchapo Formation.\n\n"
            "(E) Boundary between the Liuchapo and Niutitang Formations. "
            "(F) Phosphorus nodules in the Niutitang Formation."
        )
        assert _dedup_caption_text(cap) == cap

    def test_blank_caption_is_not_made_empty_or_changed(self):
        assert _dedup_caption_text("") == ""
        assert _dedup_caption_text("   ") == "   "


def _make_extractor() -> OpenDataLoaderExtractor:
    ext = OpenDataLoaderExtractor.__new__(OpenDataLoaderExtractor)
    ext.caption_window = 5
    ext.cross_page_captions = True
    ext.merge_gap_pt = 72.0
    return ext


def _synthetic_data(caption: str) -> dict:
    return {
        "file name": "synthetic.pdf",
        "number of pages": 2,
        "kids": [
            {
                "type": "image",
                "id": 7,
                "page number": 2,
                "bounding box": [50, 200, 300, 400],
                "source": "imageFile7.png",
            },
            {
                "type": "caption",
                "id": 8,
                "page number": 2,
                "content": caption,
                "bounding box": [50, 100, 500, 150],
                "linked content id": 7,
            },
        ],
    }


class TestExtractFiguresDedup:
    def test_extract_figures_dedups_fallback_caption(self, tmp_path):
        ext = _make_extractor()
        pairs = ext._extract_figures(_synthetic_data("Fig. 9 A\n\nFig. 9 A"), tmp_path, "paper_x")
        captions = [p.caption_text for p in pairs if p.caption_text]
        assert captions == ["Fig. 9 A"]

    def test_extract_figures_dedups_plate_caption(self, tmp_path):
        ext = _make_extractor()
        pairs = ext._extract_figures(_synthetic_data("Plate 1 A\n\nPlate 1 A"), tmp_path, "paper_x")
        captions = [p.caption_text for p in pairs]
        assert captions == ["Plate 1 A"]

    def test_extract_figures_keeps_clean_caption_unchanged(self, tmp_path):
        ext = _make_extractor()
        clean = "Fig. 9 A short single caption."
        pairs = ext._extract_figures(_synthetic_data(clean), tmp_path, "paper_x")
        assert [p.caption_text for p in pairs] == [clean]
