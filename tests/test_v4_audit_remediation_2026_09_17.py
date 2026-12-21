"""v4 67-paper visual-audit remediation tests (2026-09-17).

Each test pins one failure class observed in the manual audit of the
batch_2020_ark run:
  internal parser markers as species, legend fragments ("-ly adverb +
  -ed participle"), higher-rank names ("Nassellaria gen"), formation
  sentence-greed ("The species … Rosso Ammonitic Formation"), truncated
  epithets ("Heliocryptocapsa pera"), duplicate plate captures
  (Bandini Plate 9 micrograph vs explanation page), fake plates
  (Baumgartner p009 "pl06"), paper-scope classification, non-plate /
  non-radiolarian row stamping, and the crop read-back verifier.
"""

from __future__ import annotations
from tests._source_helpers import pipeline_module_source

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# ============================================================
# W1 — parse correctness gates
# ============================================================
def test_formation_pattern_not_sentence_greedy():
    from rlpe.geology_extraction import FORMATION_PATTERN

    text = "The species Podobursa vannae is linked to the Rosso Ammonitic Formation"
    m = FORMATION_PATTERN.search(text)
    assert m is not None
    assert m.group(1) == "Rosso Ammonitic Formation"


def test_formation_pattern_multiword_names():
    from rlpe.geology_extraction import FORMATION_PATTERN

    for name in ("Lang Son Formation", "Doi Chiang Dao Formation", "Fonzaso Formation"):
        assert FORMATION_PATTERN.search(name).group(1) == name


def test_internal_marker_species_rejected():
    from rlpe.semantic_engine import _species_candidate_rejected as rej

    assert rej("Archaeodictyomitra regex_fallback_composite") is not None
    assert rej("Spumellaria_regex_fallback") is not None


def test_legend_fragment_rejected():
    from rlpe.semantic_engine import _species_candidate_rejected as rej

    assert rej("Horizontally lined") is not None
    assert rej("Vertically printed") is not None
    assert rej("Dissolved oxygen") is not None
    assert rej("Ekman transport") is not None


def test_higher_rank_names_rejected():
    from rlpe.semantic_engine import _species_candidate_rejected as rej

    assert rej("Nassellaria gen") is not None
    assert rej("Nassellaria") is not None
    assert rej("Spumellaria") is not None
    # normalized open-nomenclature forms stay valid
    assert rej("Spumellaria gen. et sp. indet.") is None


def test_real_taxa_still_pass():
    from rlpe.semantic_engine import _species_candidate_rejected as rej

    for sp in (
        "Afens perapediensis",
        "Drotus annosus",
        "Savaryella? nikishini nov. sp.",
        "Crolanium sp. aff. C. triangulare",
        "Praeparvicingula blackhorsensis",
    ):
        assert rej(sp) is None, sp


def test_stage45_context_excludes_notes():
    """The Stage-4.5 prompt builder must not concatenate CaptionPair.notes."""
    src = Path(__file__).resolve().parents[1] / "src" / "rlpe" / "pipeline.py"
    code = pipeline_module_source("semantic")
    marker = "parts = [p for p in [species, modifier] if p]"
    assert marker in code
    # no trailing notes in any parts list
    assert "species, modifier, notes" not in code


def test_complete_truncated_epithet():
    from rlpe.semantic_engine import complete_truncated_epithet as c

    cap = "Plate II. (1) Heliocryptocapsa perapediensis Bragina; (2) Alievium gallowayi"
    assert c("Heliocryptocapsa pera", cap) == "Heliocryptocapsa perapediensis"
    assert c("Afens perapedien", "Plate III. (1) Afens perapediensis Bragina") == (
        "Afens perapediensis"
    )
    # already complete → untouched
    assert c("Afens perapediensis", "x perapediensis y") == "Afens perapediensis"
    # no continuation in context → untouched
    assert c("Noritus sp.", "17-Noritus? sp.") == "Noritus sp."
    # single word → untouched
    assert c("Afens", "perapediensis") == "Afens"


# ============================================================
# W2 — structural fixes
# ============================================================
def _bare_pipeline():
    from rlpe.pipeline import RadiolarianPipeline

    return object.__new__(RadiolarianPipeline)


def test_stub_panel_ids_include_worker_crash():
    from rlpe.pipeline import RadiolarianPipeline

    assert "_WORKER_CRASH" in RadiolarianPipeline._STUB_PANEL_IDS


def test_classify_paper_scope():
    from rlpe.pipeline import _classify_paper_scope as c

    assert c({"title": "Radiolarian transfer function for sea surface temperature"}) == (
        "non_paleo"
    )
    assert c({"title": "Radiolarian-inspired art design and outreach"}) == "non_paleo"
    assert c({"title": "Radiolaria divided in 18S rDNA phylogeny"}) == "non_paleo"
    assert c({"title": "Upper Jurassic radiolarian assemblages from Omolon"}) == "paleo"
    assert c({"title": "Lower Cenomanian Radiolaria of Crimea, new species"}) == "paleo"
    assert c({}) == "paleo"


def test_scope_and_taxon_flags_stamped():
    pipe = _bare_pipeline()
    rows = [
        {  # non-paleo paper + non-plate figure
            "species": "Research paper",
            "figure_type": "map",
            "paper_metadata": {"title": "Fish DNA diet metabarcoding survey"},
            "metadata": {"figure_type": "map"},
        },
        {  # conodont in a radiolarian table
            "species": "Mockina monoterebriata",
            "paper_metadata": {"title": "Upper Triassic radiolarians from chert"},
            "metadata": {},
        },
        {  # clean paleo row
            "species": "Afens perapediensis",
            "paper_metadata": {"title": "Upper Santonian radiolarians of Serbia"},
            "metadata": {"figure_type": "plate"},
        },
    ]
    out = pipe._apply_scope_and_taxon_flags(rows)
    md0 = out[0]["metadata"]
    assert md0["paper_type"] == "non_paleo"
    assert md0["needs_review"] is True
    assert "non_paleontological_paper" in md0["review_reasons"]
    md1 = out[1]["metadata"]
    assert md1.get("taxon_group") == "Conodonta"
    assert md1["needs_review"] is True
    md2 = out[2]["metadata"]
    assert not md2.get("needs_review")
    assert "paper_type" not in md2 or md2["paper_type"] == "paleo"


def test_non_plate_figure_marked_needs_review():
    pipe = _bare_pipeline()
    rows = [
        {
            "species": "Hiscocapsa uterculus",
            "paper_metadata": {"title": "Cenomanian radiolarians"},
            "metadata": {"figure_type": "diagram"},
        }
    ]
    out = pipe._apply_scope_and_taxon_flags(rows)
    md = out[0]["metadata"]
    assert md["needs_review"] is True
    assert "non_plate_figure" in md["review_reasons"]


# ============================================================
# W2.4/W2.5 — plate dedup + fake-plate drop
# ============================================================
class _Fig:
    def __init__(self, fid, cap, imgs=()):
        self.figure_id = fid
        self.caption_text = cap
        self.image_paths = list(imgs)


def test_dedup_keeps_micrograph_capture():
    from rlpe.pipeline import _dedup_plate_figures

    figs = [
        _Fig("od_plate_x_p026_pl09", "Plate 9. 1. Hiscocapsa uterculus", ["a.png"]),
        _Fig("od_plate_x_p030_pl09", "Plate 9. 1. Hiscocapsa uterculus (explanation)", []),
    ]
    out = _dedup_plate_figures(figs)
    assert [f.figure_id for f in out] == ["od_plate_x_p026_pl09"]


def test_dedup_drops_fake_plate_without_head_declaration():
    from rlpe.pipeline import _dedup_plate_figures

    figs = [
        _Fig("od_plate_x_p009_pl06", "Horizontally lined fields (Plate 4) ranges", ["c.png"]),
        _Fig("od_plate_x_p015_pl01", "Plate 1. Upper Jurassic radiolarians", ["p1.png"]),
    ]
    out = _dedup_plate_figures(figs)
    assert [f.figure_id for f in out] == ["od_plate_x_p015_pl01"]


# ============================================================
# W2.8 — plate-level crop read-back verifier
# ============================================================
def _make_plate(tmp_path):
    from PIL import Image

    p = tmp_path / "plate.png"
    Image.new("RGB", (400, 600), (255, 255, 255)).save(str(p))
    assert p.exists(), "test plate image must exist"
    return p


def _tok(text, cx, cy):
    return SimpleNamespace(text=text, confidence=0.9, bbox=(cx - 8, cy - 6, 16, 12))


def _plate_row(tmp_path, pid, bbox, plate):
    """Build one dataset row.

    2026-10-21 (bug audit M1): row bboxes are in the CORNER form
    ``[x1, y1, x2, y2]`` — the dataset standard since the 2026-09-29
    unification commit.  The fixtures below were still written in the
    old ``[x, y, w, h]`` form, which the read-back window helper now
    reads as corners: row 1 happened to survive (its window was
    identical by coincidence), but row 2's ``y2 < y1`` made the box
    degenerate and the whole read-back silently stopped firing.
    """
    return {
        "figure_id": "f",
        "panel_id": pid,
        "species": f"Sp{pid}. x",
        "panel_path": str(_make_specimen(tmp_path)),
        "bbox": list(bbox),
        "metadata": {"figure_image_path": str(plate)},
    }


def _make_specimen(tmp_path):
    from PIL import Image

    p = tmp_path / "specimen.png"
    if not p.exists():
        Image.new("RGB", (80, 80), (200, 200, 200)).save(str(p))
    assert p.exists(), "test specimen image must exist"
    return p


def test_readback_confirms_matching_digit(tmp_path):
    pipe = _bare_pipeline()
    plate = _make_plate(tmp_path)
    pipe.ocr = SimpleNamespace(
        recognize_panel=lambda img, bbox: [
            _tok("3", 100, 120),  # inside row 1 bbox
            _tok("4", 100, 400),  # inside row 2 bbox
        ],
        recognize_panel_label=lambda image, bbox, label_corner="tl": [],
    )
    rows = [
        _plate_row(tmp_path, "3", (50, 80, 170, 180), plate),
        _plate_row(tmp_path, "4", (50, 360, 170, 460), plate),
    ]
    out = pipe._verify_panel_pairings(rows, "p")
    assert out[0]["metadata"]["association_method"] == "printed_number_ocr_readback"
    assert out[1]["metadata"]["association_method"] == "printed_number_ocr_readback"


def test_readback_swaps_transposed_crops(tmp_path):
    pipe = _bare_pipeline()
    plate = _make_plate(tmp_path)
    # printed 4 sits in row-1's bbox and printed 3 sits in row-2's bbox —
    # the classic transposition the read-back exists to fix
    pipe.ocr = SimpleNamespace(
        recognize_panel=lambda img, bbox: [
            _tok("4", 100, 120),
            _tok("3", 100, 400),
        ],
        recognize_panel_label=lambda image, bbox, label_corner="tl": [],
    )
    rows = [
        _plate_row(tmp_path, "3", (50, 80, 170, 180), plate),
        _plate_row(tmp_path, "4", (50, 360, 170, 460), plate),
    ]
    out = pipe._verify_panel_pairings(rows, "p")
    methods = {r["panel_id"]: r["metadata"].get("association_method") for r in out}
    assert methods == {"3": "readback_swap", "4": "readback_swap"}
    # crops were exchanged with the printed number
    assert out[0]["bbox"] == [50, 360, 170, 460]


def test_readback_clears_chart_fragment(tmp_path):
    pipe = _bare_pipeline()
    plate = _make_plate(tmp_path)
    pipe.ocr = SimpleNamespace(
        recognize_panel=lambda img, bbox: [
            _tok("Horizontally", 100, 120),
            _tok("lined", 100, 135),
            _tok("4", 100, 400),
        ],
        recognize_panel_label=lambda image, bbox, label_corner="tl": [_tok("fields")],
    )
    rows = [
        _plate_row(tmp_path, "1", (50, 80, 170, 180), plate),
        _plate_row(tmp_path, "4", (50, 360, 170, 460), plate),
    ]
    out = pipe._verify_panel_pairings(rows, "p")
    assert out[0]["species"] is None
    assert "non_micrograph_crop_readback" in out[0]["metadata"]["review_reasons"]


def test_readback_flags_unclaimed_digits(tmp_path):
    pipe = _bare_pipeline()
    plate = _make_plate(tmp_path)
    pipe.ocr = SimpleNamespace(
        recognize_panel=lambda img, bbox: [
            _tok("1", 100, 120),
            _tok("2", 100, 400),
            _tok("5", 300, 250),  # printed panel nobody claims
        ],
        recognize_panel_label=lambda image, bbox, label_corner="tl": [],
    )
    rows = [
        _plate_row(tmp_path, "1", (50, 80, 170, 180), plate),
        _plate_row(tmp_path, "2", (50, 360, 170, 460), plate),
    ]
    out = pipe._verify_panel_pairings(rows, "p")
    assert any(
        any("panels_missing" in str(x) for x in (r["metadata"].get("review_reasons") or []))
        for r in out
    )
