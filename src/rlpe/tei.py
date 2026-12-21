from __future__ import annotations

import re

from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import ParseError
from defusedxml.ElementTree import fromstring as _defused_fromstring

from .xml_utils import XmlElement


def parse_tei(xml_text: str) -> XmlElement | None:
    if not xml_text.strip():
        return None
    try:
        return _defused_fromstring(xml_text)
    except (ParseError, DefusedXmlException):
        return None


def tei_namespace(root: XmlElement | None) -> dict[str, str]:
    if root is None or not root.tag.startswith("{"):
        return {}
    return {"tei": root.tag.split("}")[0].strip("{")}


def normalize_xml_id(value: str | None, fallback: str) -> str:
    if not value:
        return fallback
    value = value.replace("#", "").strip()
    value = re.sub(r"[^A-Za-z0-9_\-]+", "_", value)
    return value or fallback


def get_figure_elements(root: XmlElement | None) -> list[XmlElement]:
    if root is None:
        return []
    ns = tei_namespace(root)
    if ns:
        return root.findall(".//tei:figure", ns)
    return root.findall(".//figure")


def figure_caption_text(
    fig: XmlElement,
    ns: dict[str, str],
    tags: tuple[str, ...] = ("figDesc", "head", "note"),
    *,
    fallback_itertext: bool = False,
) -> str:
    """Collect caption text from fig under tags, deduplicated.

    Phase 62 Plan 5 (Bug 5.12): some GROBID versions populate two or
    all three of figDesc / head / note with the same caption text;
    concatenating them doubled the caption and biased the downstream
    figure-type classifier toward "Figure"-type (because "Figure 1"
    appeared twice). Skip any subsequent part whose whitespace-
    normalised, lowercased text matches a previously-seen one.

    Shared by tei.get_figure_caption and grobid.extract_figure_caption
    so both call sites keep the same dedup contract.
    fallback_itertext preserves the GROBID parser's legacy behaviour of
    falling back to the whole <figure> text when none of the requested
    child tags produced content.
    """
    parts: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        node = fig.find(f"tei:{tag}", ns) if ns else fig.find(tag)
        if node is not None:
            text = " ".join(t.strip() for t in node.itertext() if t and t.strip())
            if not text:
                continue
            # Whitespace-normalise for dedup key (so "Caption" and
            # "  Caption  " are treated as the same).
            key = " ".join(text.split()).lower()
            if key in seen:
                continue
            seen.add(key)
            parts.append(text)
    if not parts and fallback_itertext:
        text = " ".join(t.strip() for t in fig.itertext() if t and t.strip())
        if text:
            parts.append(text)
    return " ".join(parts).strip()


def get_figure_caption(fig: XmlElement, root: XmlElement | None = None) -> str:
    ns = tei_namespace(root)
    return figure_caption_text(fig, ns)
