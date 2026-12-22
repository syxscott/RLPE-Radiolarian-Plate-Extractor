from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ._compat import compat

if TYPE_CHECKING:
    from ..opendataloader_extractor import PaperMetadata


def _extract_fulltext_sections(data: dict[str, Any]) -> list[dict[str, str]]:
    """Walk the top-level content and build simple text sections."""
    kids: list[dict[str, Any]] = data.get("kids") or []
    sections: list[dict[str, str]] = []
    current_section: dict[str, str] | None = None

    for kid in kids:
        etype = kid.get("type", "")
        if etype == "heading":
            if current_section and current_section.get("text"):
                sections.append(current_section)
            title = kid.get("content", "")
            current_section = {
                "section_id": f"od_sec_{len(sections) + 1}",
                "title": title,
                "section_type": compat._infer_section_type(title),
                "text": "",
            }
        elif etype == "paragraph" and current_section is not None:
            content = kid.get("content", "")
            if content:
                # astroid cannot narrow dict | None here; the guard above does
                current_section["text"] += content + "\n"  # pylint: disable=unsupported-assignment-operation

    if current_section and current_section.get("text"):
        sections.append(current_section)

    # 2026-09-12 (section recognition): heading keywords miss real
    # geology sections ("Background", translated titles, font-shifted
    # headings). Retype "other" sections whose BODY independently shows
    # 2+ distinct geology signal families (ages + stratigraphic ranks +
    # coordinates + lithology) — evidence from the content, not the
    # heading, decides.
    for sec in sections:
        if (
            sec.get("section_type") == "other"
            and len(sec.get("text") or "") >= compat._GEO_CONTENT_MIN_CHARS
            and compat._geology_content_signals(sec["text"]) >= compat._GEO_CONTENT_MIN_SIGNALS
        ):
            sec["section_type"] = "geological_setting"
            compat.logger.debug(
                "section %r retyped geological_setting from content signals",
                sec.get("title", "")[:50],
            )

    # Fallback: if no headings found, collect all paragraphs as one section.
    if not sections:
        all_text_parts: list[str] = []
        for kid in kids:
            etype = kid.get("type", "")
            if etype in ("paragraph", "heading"):
                content = kid.get("content", "")
                if content:
                    all_text_parts.append(content)
        if all_text_parts:
            sections.append(
                {
                    "section_id": "od_sec_1",
                    "title": "Full text",
                    "section_type": "other",
                    "text": "\n".join(all_text_parts),
                }
            )
    return sections


def _infer_section_type(title: str) -> str:
    t = (title or "").lower()
    if "systematic" in t or "paleontology" in t:
        return "systematic_paleontology"
    if "geological" in t or "setting" in t or "stratigraph" in t:
        return "geological_setting"
    if "material" in t or "method" in t:
        return "materials_methods"
    return "other"


# Minimum text length before content-based typing is trusted — short
# sections are too noisy to score.
_GEO_CONTENT_MIN_CHARS = 150
# Independent geology signals required to retype an "other" section as
# geological (out of: ICS ages, stratigraphic ranks, coordinates,
# lithology). 2+ distinct signals = evidence of real geology content.
_GEO_CONTENT_MIN_SIGNALS = 2
_COORD_RE = re.compile(
    r"\d{1,3}\s*[°º]\s*\d{0,2}(?:[.′']\s*\d{0,2})?\s*[′″NSEW]|"
    r"\d{1,3}\.\d{2,}\s*[°,]?\s*[NSEW]",
    re.IGNORECASE,
)


def _geology_content_signals(text: str) -> int:
    """Count DISTINCT geology-signal families in *text* (0-4).

    Evidence-based, paper-agnostic: (1) ICS-recognised age terms,
    (2) formal stratigraphic ranks (Formation/Member/Group), (3)
    geographic coordinates, (4) lithology vocabulary. A section whose
    body independently exhibits 2+ signal families is geological
    content regardless of what its heading says.
    """
    signals = 0
    try:
        from ..geology_extraction import FORMATION_PATTERN
        from ..stratigraphy import classify_age_string

        ages = set()
        for m in re.finditer(r"\b[A-Z][a-z]+(?:an|ian)\b", text):
            cls = classify_age_string(m.group(0))
            if cls is not None and cls.confidence > 0:
                ages.add(m.group(0))
        if ages:
            signals += 1
        if FORMATION_PATTERN.search(text):
            signals += 1
    except Exception:
        pass
    if compat._COORD_RE.search(text):
        signals += 1
    try:
        from ..geology_extraction import LITHOLOGY_PATTERN as _LP

        if _LP.search(text):
            signals += 1
    except Exception:
        pass
    return signals


# ---- paper-level metadata scrape from OpenDataLoader JSON -----------------

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
_ABSTRACT_MARKERS = ("abstract", "summary", "摘要", "概要")
_INTRO_MARKERS = ("introduction", "1.", "1 ")


def _strip_author_affiliation(raw: str) -> str:
    """Drop superscript affiliation markers / footnote symbols from a name."""
    s = re.sub(r"[0-9]+(?:\s*,\s*[0-9]+)*", " ", raw)
    s = re.sub(r"[*†‡§¶]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" ,;")


_AUTHOR_NAME_RE = re.compile(
    r"^[A-Z][A-Za-z'\u2019\-]+(?:\s+(?:[a-z]{2,}\s+)?[A-Z][A-Za-z'\u2019\-]+){1,4}$"
)


def _is_plausible_person_name(name: str) -> bool:
    if not name or len(name) > 60:
        return False
    if ":" in name or ";" in name:
        return False
    return bool(compat._AUTHOR_NAME_RE.match(name))


def _looks_like_author_block(text: str) -> bool:
    """True for a heading like 'Xiao Liang1,2 | Genhou Wang1 | ...'."""
    if not text or len(text) > 600:
        return False
    low = text.lower()
    if any(w in low for w in ("abstract", "introduction", "doi:", "received", "http")):
        return False
    if ":" in text and "|" not in text:
        return False
    parts = re.split(r"[|;]", text)
    if len(parts) >= 2:
        return (
            sum(
                1
                for p in parts
                if compat._is_plausible_person_name(compat._strip_author_affiliation(p))
            )
            >= 2
        )
    return (
        bool(compat._is_plausible_person_name(compat._strip_author_affiliation(text)))
        and len(text.split()) <= 5
    )


def _parse_od_authors(author_str: str) -> list[str]:
    """Parse an OD author heading into individual names.

    2026-12-20 live-test fix (Liang 2021): OD's first two heading nodes are
    NOT reliably title + authors — Wiley PDFs emit a publisher brand heading
    ("EAGE") then the full title, so the old code fed the title into
    ``_split_authors`` and " ... deformation and tectonic implications"
    became two author names.
    """
    if not author_str:
        return []
    parts = re.split(r"[|;]", author_str)
    if len(parts) < 2:
        parts = [author_str]
    out: list[str] = []
    for p in parts:
        nm = compat._strip_author_affiliation(p)
        if compat._is_plausible_person_name(nm) and nm not in out:
            out.append(nm)
    return out


def _split_authors(author_str: str) -> list[str]:
    """Split an author string on common separators; returns non-empty names."""
    if not author_str:
        return []
    # GROBID often uses "SURNAME, NAME; SURNAME, NAME"
    for sep in (";", "|", " and "):
        if sep in author_str:
            parts = [p.strip() for p in author_str.split(sep) if p.strip()]
            return parts
    # Comma-separated: handle "Xiao, Y., Suzuki, N., and He, W." pattern
    # This is ambiguous; bail out and return the whole string.
    if "," in author_str:
        return [author_str.strip()]
    return [author_str.strip()] if author_str.strip() else []


def _paragraphs_in_order(data: dict[str, Any]) -> list[str]:
    """Walk top-level kids and yield paragraph contents in order."""
    out: list[str] = []
    kids = data.get("kids") or []
    for kid in kids:
        if kid.get("type") == "paragraph":
            content = (kid.get("content") or "").strip()
            if content:
                out.append(content)
    return out


def _extract_paper_metadata_from_json(
    data: dict[str, Any], sections: list[dict[str, str]]
) -> PaperMetadata:
    """Best-effort scrape of paper metadata from the OpenDataLoader JSON tree.

    OpenDataLoader exposes top-level keys: ``title``, ``author``, ``creation date``,
    ``number of pages``. The first two ``heading`` nodes are typically the paper
    title and the author list. The abstract lives in the first paragraph block
    before ``Introduction``. The DOI is in a header line on page 1.
    """
    meta = compat.PaperMetadata(source="opendataloader")

    if not data:
        return meta

    kids = data.get("kids") or []
    # First two heading nodes: paper title, then author list.
    headings: list[str] = []
    for kid in kids:
        if kid.get("type") == "heading":
            txt = (kid.get("content") or "").strip()
            if txt:
                headings.append(txt)
        if len(headings) >= 2:
            break

    json_title = (data.get("title") or "").strip()
    if headings and (
        not json_title or json_title.lower().endswith(".indd") or "indd" in json_title.lower()
    ):
        meta.title = headings[0]
    elif (
        json_title and not json_title.lower().endswith(".indd") and "indd" not in json_title.lower()
    ):
        meta.title = json_title

    # Authors (2026-12-20 live-test fix): scan headings for the first block
    # that actually looks like a name list; never reuse the title heading.
    _title_key = (meta.title or "").strip().lower()
    _json_author = (data.get("author") or "").strip()
    _candidates: list[str] = []
    if _json_author and _json_author.lower() not in {"none", "null"}:
        _candidates.append(_json_author)
    for kid in kids:
        if kid.get("type") == "heading":
            txt = (kid.get("content") or "").strip()
            if not txt:
                continue
            _low = txt.lower()
            if _title_key and (_low == _title_key or _low.startswith(_title_key[:40])):
                continue
            if _low in {"abstract", "introduction", "keywords", "key words"}:
                break
            _candidates.append(txt)
    author_str = ""
    for _cand in _candidates:
        if compat._looks_like_author_block(_cand):
            author_str = _cand
            break
    authors = compat._parse_od_authors(author_str)
    if authors:
        meta.authors = authors

    creation = (data.get("creation date") or "").strip()
    m = compat._YEAR_RE.search(creation)
    if m:
        try:
            meta.year = int(m.group(1))
        except Exception:
            pass
    # Fallback: scan first 30 paragraphs for "Received <date> YYYY" or a year in the
    # DOI line "Acta Palaeontol. Pol. 62 (3): 647–656, 2017 https://doi..."
    if meta.year is None:
        for p in compat._paragraphs_in_order(data)[:30]:
            m = compat._YEAR_RE.search(p)
            if m:
                try:
                    meta.year = int(m.group(1))
                    break
                except Exception:
                    pass

    try:
        page_count = int(data.get("number of pages") or 0)
        if page_count > 0:
            meta.page_count = page_count
    except Exception:
        pass

    # DOI: scan first ~30 paragraphs for "https://doi.org/10.xxx" or "doi: 10.xxx"
    for p in compat._paragraphs_in_order(data)[:30]:
        m = compat._DOI_RE.search(p)
        if m:
            meta.doi = m.group(0).rstrip(".,;)")
            break

    # Abstract: usually the first big paragraph block before "Introduction"
    # Stop also at "Key words", "Received", "Copyright" since those are not abstract.
    paras = compat._paragraphs_in_order(data)
    abstract_parts: list[str] = []
    in_abstract = False
    stop_markers = (
        "key words",
        "keywords",
        "received ",
        "accepted ",
        "available online",
        "copyright",
        "introduction",
        "1. introduction",
        "摘要",
        "introduction.",
    )
    for p in paras:
        low = p.lower().strip()
        # 2026-09-26 (production audit P2): repository cover sheets
        # (JSTOR terms, CNKI covers) precede the real abstract and were
        # adopted wholesale by the big-paragraph fallback. Such a
        # paragraph can never be abstract text.
        if compat.is_cover_boilerplate(p):
            continue
        if not in_abstract:
            # Look for a big paragraph that is not a metadata block
            if any(low.startswith(mk) for mk in stop_markers):
                continue
            if any(mk in low[:40] for mk in compat._ABSTRACT_MARKERS):
                in_abstract = True
                stripped = re.sub(
                    r"^\s*(abstract|summary|摘要|概要)[:\s\-—]*", "", p, flags=re.IGNORECASE
                )
                if stripped:
                    abstract_parts.append(stripped)
                continue
            # If a paragraph is very long (>300 chars) and not a header, treat as abstract
            if len(p) > 300 and not any(low.startswith(mk) for mk in stop_markers):
                in_abstract = True
                abstract_parts.append(p)
                continue
        else:
            if any(low.startswith(mk) for mk in stop_markers):
                break
            if len(p) < 50 and (low.startswith(("introduction", "key words", "received"))):
                break
            if len(abstract_parts) < 4:
                abstract_parts.append(p)
    if abstract_parts:
        meta.abstract = " ".join(abstract_parts).strip()

    # Keywords: from "Key words: A, B, C" or "Keywords: ..." paragraph
    for p in paras:
        m = re.match(r"^\s*(?:key\s*words|keywords|关键词)\s*[:：\-—]\s*(.+)$", p, re.IGNORECASE)
        if m:
            kw_text = m.group(1)
            parts = re.split(r"[,;，；、]", kw_text)
            for kw in parts:
                kw = kw.strip().rstrip(".")
                if kw and kw not in meta.keywords:
                    meta.keywords.append(kw)
            break

    # Journal: from a paragraph that looks like "Acta Palaeontol. Pol. 62 (3): ..."
    # OR a line containing "https://doi.org/" — then everything before the volume
    # number is the journal title.
    for p in paras:
        if "doi.org" in p.lower():
            m = re.match(r"^\s*([A-Z][A-Za-z\.\s\-]+?)\s+\d+", p)
            if m:
                cand = m.group(1).strip().rstrip(".,")
                if 4 < len(cand) < 100:
                    meta.journal = cand
                    break
        else:
            m = re.match(r"^\s*([A-Z][A-Za-z\.\s]+?)\s+\d+\s*(?:\(\d+\))?\s*[:\.]", p)
            if m:
                cand = m.group(1).strip().rstrip(".,")
                if 4 < len(cand) < 100:
                    meta.journal = cand
                    break

    # Volume / issue / pages: from the same DOI line. 2026-12-20 live-test
    # fix (Liang 2021): only trust these when a journal line was recognised —
    # otherwise a copyright/cover line produced volume="00206", pages="814".
    for p in paras if meta.journal else []:
        if "doi.org" in p.lower():
            m = re.search(r"\b(\d+)\s*(?:\((\d+)\))?\s*[:\s]\s*([0-9–—\-]+)", p)
            if m:
                try:
                    if meta.volume is None:
                        meta.volume = m.group(1)
                    if m.group(2) and meta.issue is None:
                        meta.issue = m.group(2)
                    if m.group(3) and meta.pages is None:
                        meta.pages = m.group(3)
                except Exception:
                    pass
                break

    # Confidence
    filled = sum(
        1 for k in ("title", "doi", "abstract", "year", "journal", "authors") if getattr(meta, k)
    )
    if filled == 0:
        meta.confidence = 0.0
        meta.source = "none"
    else:
        meta.confidence = min(0.85, 0.3 + 0.1 * filled)
    return meta
