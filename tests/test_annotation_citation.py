from pathlib import Path

from rlpe.annotation.citation import citation_for_document, extract_citation


def write_pdf(path: Path, lines: list[str], metadata: dict | None = None) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    if metadata:
        doc.set_metadata(metadata)
    doc.save(str(path))
    doc.close()


def test_extract_authors_and_year_from_first_page(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(
        pdf,
        [
            "INTERCALIBRATION OF CONODONT AND RADIOLARIAN FAUNAS FROM THE CARNIAN",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
            "Tanner, L.H., eds., 2013, The Triassic System. Bulletin 61.",
        ],
        metadata={"author": "justin.spielmann"},
    )

    info = extract_citation(pdf)

    assert info.author_year == "Carter&Orchard2013"
    assert info.authors == ["Carter", "Orchard"]
    assert info.year == "2013"
    assert info.source == "pdf_text"


def test_metadata_author_is_never_used(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(
        pdf,
        ["SOME TITLE", "Tanner, L.H., eds., 2013, The Triassic System."],
        metadata={"author": "justin.spielmann", "title": "typesetter"},
    )

    assert extract_citation(pdf).author_year is None


def test_metadata_creation_date_is_year_fallback(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(
        pdf,
        [
            "INTERCALIBRATION OF CONODONT FAUNAS",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
        ],
        metadata={"creationDate": "D:20130426135332Z"},
    )

    info = extract_citation(pdf)

    assert info.author_year == "Carter&Orchard2013"
    assert info.source == "pdf_metadata"


def test_citation_falls_back_to_filename_stem(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, ["SOME TITLE WITHOUT AUTHORS"])

    citation = citation_for_document(pdf, "Carter & Orchard 2013 Carnian-Norian")

    assert citation["author_year"] == "Carter&Orchard2013Carnian-Norian"
    assert citation["source"] == "filename"


def test_citation_returns_none_when_everything_missing(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, ["SOME TITLE WITHOUT AUTHORS"])

    citation = citation_for_document(pdf, "")

    assert citation["author_year"] is None
