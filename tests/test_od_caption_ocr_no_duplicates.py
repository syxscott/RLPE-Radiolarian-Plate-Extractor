"""Regression tests for OpenDataLoader caption-OCR fallback output."""

from __future__ import annotations

import fitz

from rlpe.opendataloader_extractor import FigureCaptionPair, OpenDataLoaderExtractor


def _figure(figure_id: str, caption: str | None, bbox=None) -> FigureCaptionPair:
    return FigureCaptionPair(
        figure_id=figure_id,
        page_number=1,
        image_paths=[],
        caption_text=caption,
        merged_bbox=bbox,
        metadata={},
    )


def test_caption_ocr_fallback_emits_each_input_figure_once(tmp_path, monkeypatch):
    pdf_path = tmp_path / "paper.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(pdf_path)

    extractor = OpenDataLoaderExtractor(use_ocr=True, rescue_ocr_inprocess=True)
    monkeypatch.setattr(extractor, "_get_or_init_ocr_engine", lambda: object())
    monkeypatch.setattr(
        "rlpe.opendataloader_extractor._ocr_caption_band",
        lambda *args, **kwargs: "Fig. 2 Recovered caption.",
    )
    figures = [
        _figure("already_captioned", "Fig. 1 Existing caption."),
        _figure("missing_caption", None, (0.0, 0.0, 100.0, 100.0)),
        _figure("missing_bbox", None),
    ]

    result = extractor._ocr_missing_captions(figures, pdf_path, tmp_path)

    assert [fig.figure_id for fig in result] == [
        "already_captioned",
        "missing_caption",
        "missing_bbox",
    ]
    assert result[0].caption_text == "Fig. 1 Existing caption."
    assert result[1].caption_text == "Fig. 2 Recovered caption."
    assert result[1].metadata["caption_recovered_via"] == "ocr_fallback"
    assert result[2].caption_text is None


def test_caption_ocr_fallback_is_disabled_when_use_ocr_is_false(tmp_path, monkeypatch):
    pdf_path = tmp_path / "paper.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(pdf_path)

    def _unexpected_ocr_init():
        raise AssertionError("OCR must not initialize")

    extractor = OpenDataLoaderExtractor(use_ocr=False, rescue_ocr_inprocess=True)
    monkeypatch.setattr(extractor, "_get_or_init_ocr_engine", _unexpected_ocr_init)
    figures = [_figure("missing_caption", None, (0.0, 0.0, 100.0, 100.0))]

    result = extractor._ocr_missing_captions(figures, pdf_path, tmp_path)

    assert result == figures
    assert result[0].caption_text is None
