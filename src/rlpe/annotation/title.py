"""Extract a human-readable paper title from an annotation PDF."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_FILENAME_RE = re.compile(r"\.[A-Za-z0-9]{2,5}$", re.I)
_GENERIC_TITLE_RE = re.compile(r"^(?:untitled|document|scan|microsoft\s+word|adobe\s+acrobat)\b", re.I)


def _clean_title(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    if not 4 <= len(text) <= 300 or _UUID_RE.fullmatch(text) or _FILENAME_RE.search(text):
        return ""
    if _GENERIC_TITLE_RE.search(text) or not any(character.isalpha() for character in text):
        return ""
    return text


def _metadata_title(metadata: dict[str, Any]) -> str:
    return _clean_title(metadata.get("title"))


def _layout_title(page: Any) -> str:
    data = page.get_text("dict")
    lines: list[tuple[str, float, float, float]] = []
    for block in data.get("blocks", []):
        for line in block.get("lines", []):
            spans = [span for span in line.get("spans", []) if isinstance(span.get("text"), str)]
            text = "".join(span["text"] for span in spans).strip()
            if not text:
                continue
            bbox = line.get("bbox") or [0, 0, 0, 0]
            if float(bbox[1]) > page.rect.height * 0.55:
                continue
            size = max((float(span.get("size") or 0) for span in spans), default=0)
            lines.append((text, size, float(bbox[1]), float(bbox[0])))
    if not lines:
        return ""
    largest = max(line[1] for line in lines)
    selected = [line for line in lines if line[1] >= largest * 0.9]
    selected.sort(key=lambda line: (line[2], line[3]))
    return _clean_title(" ".join(line[0] for line in selected))


def extract_pdf_title(pdf_path: Path, fallback_filename: str) -> str:
    """Return metadata title, first-page layout title, or the original filename."""
    import pymupdf

    with pymupdf.open(str(pdf_path)) as doc:
        metadata_title = _metadata_title(dict(doc.metadata or {}))
        if metadata_title:
            return metadata_title
        if doc.page_count > 0:
            page = doc.load_page(0)
            layout_title = _layout_title(page)
            if layout_title:
                return layout_title
            for line in page.get_text().splitlines():
                cleaned = _clean_title(line)
                if cleaned:
                    return cleaned
    fallback = Path(fallback_filename or "document.pdf").name
    return fallback or "document.pdf"
