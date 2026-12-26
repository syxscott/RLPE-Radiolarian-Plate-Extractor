"""Extract an author-year label from the first page of a PDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .naming import sanitize_author_year

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_AUTHOR_SPLIT_RE = re.compile(r"\s+(?:AND|&)\s+|;\s*")
_STOPWORDS_RE = re.compile(r"\b(?:OF|FROM|THE|IN|ON|FOR|WITH|TO|AT|BY|A|AN)\b")
_METADATA_DATE_RE = re.compile(r"^(?:D:)?(\d{4})")
_CITATION_VENUE_RE = re.compile(
    r"(?:Journal|Bulletin|Museum|Press|Memoir|Proceedings|Transactions|eds\.|Special Paper)",
    re.IGNORECASE,
)
_SUPERSCRIPT_RE = re.compile(r"[0-9*†‡]+$")


@dataclass(frozen=True)
class CitationInfo:
    author_year: str | None
    authors: list[str]
    year: str | None
    source: str


def _surname(segment: str) -> str | None:
    cleaned = _SUPERSCRIPT_RE.sub("", segment.strip())
    cleaned = re.sub(r"[^A-Za-z.'\- ]", " ", cleaned)
    words = [word for word in cleaned.split() if word]
    if len(words) < 2:
        return None
    last = words[-1].strip(".")
    if len(last) < 2 or not last[0].isalpha():
        return None
    return last[0].upper() + last[1:].lower()


def _extract_authors(lines: list[str]) -> list[str]:
    for line in lines[:20]:
        text = line.strip()
        if not text or len(text) > 160:
            continue
        if _STOPWORDS_RE.search(text):
            continue
        if text != text.upper():
            continue
        segments = [part for part in _AUTHOR_SPLIT_RE.split(text) if part.strip()]
        if len(segments) < 2:
            continue
        surnames = [_surname(segment) for segment in segments]
        if any(name is None for name in surnames):
            continue
        return [name for name in surnames if name]
    return []


def _extract_year(lines: list[str], metadata: dict[str, str]) -> tuple[str | None, str]:
    for line in lines:
        if "©" in line or "copyright" in line.lower():
            match = _YEAR_RE.search(line)
            if match:
                return match.group(1), "pdf_text"
    for line in lines:
        if _CITATION_VENUE_RE.search(line):
            match = _YEAR_RE.search(line)
            if match:
                return match.group(1), "pdf_text"
    years = [int(year) for line in lines for year in _YEAR_RE.findall(line)]
    if years:
        return str(max(years)), "pdf_text"
    raw_date = str(metadata.get("creationDate") or "") or str(metadata.get("modDate") or "")
    match = _METADATA_DATE_RE.match(raw_date)
    if match and 1800 <= int(match.group(1)) <= 2100:
        return match.group(1), "pdf_metadata"
    return None, "pdf_text"


def extract_citation(pdf_path: Path) -> CitationInfo:
    import pymupdf

    with pymupdf.open(str(pdf_path)) as doc:
        if doc.page_count < 1:
            return CitationInfo(None, [], None, "pdf_text")
        lines = [line.strip() for line in doc.load_page(0).get_text().splitlines() if line.strip()]
        metadata = dict(doc.metadata or {})
    authors = _extract_authors(lines)
    year, year_source = _extract_year(lines, metadata)
    if authors and year:
        return CitationInfo(f"{'&'.join(authors)}{year}", authors, year, year_source)
    return CitationInfo(None, authors, year, year_source)


def citation_for_document(pdf_path: Path, filename: str) -> dict[str, object]:
    info = extract_citation(pdf_path)
    if info.author_year:
        return {
            "author_year": info.author_year,
            "authors": info.authors,
            "year": info.year,
            "source": info.source,
        }
    stem = sanitize_author_year(filename)
    return {
        "author_year": stem or None,
        "authors": info.authors,
        "year": info.year,
        "source": "filename" if stem else info.source,
    }
