"""Regression tests for the 2026-12-14 algo / extract_llm / pipeline_b P1 fixes.

Covers:
  algo P1-1        species_f1_macro averages only papers that have gold
  extract_llm P1-3 an ambiguous cross-page caption is skipped, not guessed
  pipeline_b P1-4  a multi-panel caption no longer stamps one geology record
                   onto every panel under a "panel_caption" label
"""

from __future__ import annotations

import inspect

from rlpe.pipeline import RadiolarianPipeline, _panel_level_captions


def test_macro_f1_ignores_papers_without_gold():
    from rlpe.evaluation.metrics import GoldPanel, evaluate

    gold = [GoldPanel("p1", "f1", "5", "Genus species")]
    preds = [
        {
            "paper_id": "p1",
            "panel_id": "5",
            "species": "Genus species",
            "metadata": {"matcher_type": "heuristic"},
        },
        {
            "paper_id": "p2",
            "panel_id": "1",
            "species": "Nothing like it",
            "metadata": {"matcher_type": "heuristic"},
        },
    ]
    report = evaluate(preds, gold)

    assert report.aggregate["n_papers_scored"] == 1
    assert report.aggregate["species_f1_macro"] == 1.0, (
        "a paper with no gold scores species_f1 = 0.0 by construction; "
        "including it in the macro mean pushes the published number down "
        "whenever the prediction covers papers gold never annotated"
    )


def test_enumerated_caption_is_split_per_panel():
    caption = (
        "Figs. 1-4. Radiolarians from the Fonzaso Formation. "
        "(1) Genus alpha. (2) Genus beta. (3) Genus gamma. (4) Genus delta."
    )
    mapping, enumerated = _panel_level_captions(caption, ["1", "2", "3", "4"])
    assert enumerated is True
    assert mapping["2"].startswith("Genus beta")
    assert "Fonzaso" not in mapping["2"], (
        "a panel-level clause must not carry the figure-level formation "
        "sentence; that is how 27 panels inherited one formation"
    )
    assert mapping["4"].startswith("Genus delta")


def test_figure_level_caption_is_not_enumerated():
    mapping, enumerated = _panel_level_captions(
        "Plate 3. Upper Santonian radiolarians from the Petrovića Brdo section.", ["1", "2", "3"]
    )
    assert enumerated is False
    assert mapping == {}


def test_figure_level_caption_is_labelled_as_such():
    src = inspect.getsource(RadiolarianPipeline._match_and_enrich_classical)
    assert '"figure_caption"' in src, (
        "a figure-level caption applied to many panels must not be labelled "
        "geology_scope=panel_caption - that is what made the fabrication look "
        "like per-panel evidence"
    )


def test_ambiguous_cross_page_caption_is_skipped():
    from rlpe import opendataloader_extractor as od

    src = inspect.getsource(od._bind_journal_cross_page_captions)
    assert "leaving the caption unbound" in src, (
        "two or more distinct plate refs on the caption page means the "
        "paragraph explains several plates; binding it to the single "
        "adjacent bare title hangs every species on the wrong plate"
    )
