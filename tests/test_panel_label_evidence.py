"""Regression tests for composite captions and panel-label evidence."""

from __future__ import annotations

from pathlib import Path

from rlpe.semantic_engine import _parse_composite_caption


def _repo_file(rel: str) -> str:
    root = Path(__file__).resolve().parents[1]
    return (root / rel).read_text(encoding="utf-8")


def test_composite_parser_accepts_figure_number_comma_captions():
    caption = (
        "FIGURE 8. Facing page. Radiolarians first appearing in Assemblage 3. "
        "1, Loffa mulleri Pessagno, GSC 132667; "
        "2, Sarla curvata (Bragin), GSC 132668; "
        "3, Capnuchosphaera lenticulata Pessagno, GSC 132669."
    )

    pairs = _parse_composite_caption(caption)

    assert pairs is not None
    labels = {label for pair in pairs for label in pair.labels}
    assert {"1", "2", "3"} <= labels


def test_hybrid_filter_uses_multi_evidence_helper():
    source = _repo_file("src/rlpe/_pipeline/semantic_llm_hybrid.py")
    assert "reconcile_panel_label_evidence" in source
    assert "ocr_labels" in source


def test_hybrid_reparses_low_coverage_composite_caption():
    source = _repo_file("src/rlpe/_pipeline/semantic_llm_hybrid.py")
    assert "caption_coverage < 0.6" in source
    assert "reparsed_pairs" in source
    assert "Composite caption reparse" in source


def test_label_coverage_uses_numeric_prefix_matching():
    from rlpe._pipeline.panel_label_evidence import label_coverage

    rows = [{"panel_id": "1"}, {"panel_id": "2b"}, {"panel_id": "9"}]
    assert label_coverage(rows, {"1", "2"}) == 2 / 3


def test_reconcile_keeps_ocr_supported_and_drops_unsupported_noncontinuous():
    from rlpe._pipeline.panel_label_evidence import reconcile_panel_label_evidence

    rows = [
        {"panel_id": "1", "species": "Genus alpha", "metadata": {}},
        {"panel_id": "2", "species": "Genus beta", "metadata": {}},
        {"panel_id": "9", "species": "Genus nine", "metadata": {}},
    ]

    kept, metrics = reconcile_panel_label_evidence(
        rows,
        caption_labels={"1"},
        ocr_labels={"2"},
    )

    assert [row["panel_id"] for row in kept] == ["1", "2"]
    assert metrics["dropped"] == ["9"]
    assert metrics["caption_coverage"] == 1 / 3
    assert metrics["ocr_coverage"] == 1 / 3


def test_reconcile_rescues_continuous_low_coverage_with_review():
    from rlpe._pipeline.panel_label_evidence import reconcile_panel_label_evidence

    rows = [
        {"panel_id": str(i), "species": None, "metadata": {}}
        for i in range(1, 5)
    ]

    kept, metrics = reconcile_panel_label_evidence(
        rows,
        caption_labels={"1"},
        ocr_labels={"2"},
    )

    assert [row["panel_id"] for row in kept] == ["1", "2", "3", "4"]
    assert metrics["rescued"] == ["3", "4"]
    assert metrics["review_required"] == ["3", "4"]
    assert "caption_parse_incomplete" in kept[2]["metadata"]["review_reasons"]
    assert "caption_parse_incomplete" in kept[3]["metadata"]["review_reasons"]


def test_composite_parser_repairs_collapsed_numeric_range():
    from rlpe.semantic_engine import _parse_composite_caption

    caption = (
        "Plate 1. 1-3, Genus alpha Author. "
        "1921, Genus beta Author. 22-24, Genus gamma Author."
    )

    pairs = _parse_composite_caption(caption)

    assert pairs is not None
    labels = {label for pair in pairs for label in pair.labels}
    assert {"19", "20", "21"} <= labels


def test_ocr_label_evidence_ignores_llm_label_text():
    from rlpe._pipeline.panel_label_evidence import _ocr_labels_from_rows

    rows = [
        {
            "panel_id": "9",
            "label_text": "(9)",
            "ocr_text": "(9)",
            "metadata": {
                "ocr_labels": ["2"],
                "association_method": "llm_visible_label",
                "printed_panel_id": "9",
            },
        }
    ]

    assert _ocr_labels_from_rows(rows) == {"2"}


def test_continuous_rescue_rejects_nonnumeric_hallucination_labels():
    from rlpe._pipeline.panel_label_evidence import reconcile_panel_label_evidence

    rows = [
        {"panel_id": "1", "species": "Genus one", "metadata": {}},
        {"panel_id": "2", "species": "Genus two", "metadata": {}},
        {"panel_id": "bogus", "species": "Genus bogus", "metadata": {}},
    ]

    kept, metrics = reconcile_panel_label_evidence(
        rows,
        caption_labels={"1"},
        ocr_labels={"2"},
    )

    assert [row["panel_id"] for row in kept] == ["1", "2"]
    assert metrics["dropped"] == ["bogus"]
    assert metrics["rescued"] == []


def test_hybrid_reconciles_after_ocr_prepass_and_before_rank_recovery():
    source = _repo_file("src/rlpe/_pipeline/semantic_llm_hybrid.py")
    assert source.index("self._ocr_printed_panel_assignments(") < source.index(
        "llm_results, label_metrics = reconcile_panel_label_evidence"
    ) < source.index("llm_results = self._recover_bboxes_via_segmentation(")
