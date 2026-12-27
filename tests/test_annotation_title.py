from pathlib import Path

import pymupdf

from rlpe.annotation.title import extract_pdf_title


def make_pdf(
    path: Path, *, title: str | None = None, lines: list[tuple[str, int]] | None = None
) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for index, (text, fontsize) in enumerate(lines or []):
        page.insert_text((72, 90 + index * 28), text, fontsize=fontsize)
    if title is not None:
        doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path


def test_extract_pdf_title_prefers_meaningful_metadata(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "paper.pdf",
        title="Metadata Paper Title",
        lines=[("Different first page heading", 20)],
    )
    assert extract_pdf_title(pdf, "fallback.pdf") == "Metadata Paper Title"


def test_extract_pdf_title_uses_largest_first_page_text_when_metadata_is_missing(
    tmp_path: Path,
) -> None:
    pdf = make_pdf(
        tmp_path / "paper.pdf",
        lines=[("A Robust Radiolarian Title", 22), ("Author Name and Year", 10)],
    )
    assert extract_pdf_title(pdf, "fallback.pdf") == "A Robust Radiolarian Title"


def test_extract_pdf_title_ignores_filename_like_metadata(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "paper.pdf",
        title="r_5c0551a7-aab2-41d5-ab35-d1a48913fe41.pdf",
        lines=[("Readable Paper Title", 20)],
    )
    assert extract_pdf_title(pdf, "fallback.pdf") == "Readable Paper Title"


def test_extract_pdf_title_ignores_page_label_metadata(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "paper.pdf",
        title="10-Carter and Orchard (Carnian-Norian).p65",
        lines=[("READABLE RADIOLARIAN PAPER TITLE", 22)],
    )
    assert extract_pdf_title(pdf, "fallback.pdf") == "READABLE RADIOLARIAN PAPER TITLE"


def test_extract_pdf_title_falls_back_to_original_filename(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "paper.pdf")
    assert extract_pdf_title(pdf, "original-name.pdf") == "original-name.pdf"
