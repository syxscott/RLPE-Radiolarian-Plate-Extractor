from __future__ import annotations

import difflib
import re
from typing import Any

from ._compat import compat

_CAPTION_TRAILING_INCOMPLETE_RE = re.compile(
    r"(?:[,\-–:]|\([^)]*|\(\s*\d[\d\s,–\-]*\)|\bcf\.|\baff\.|\bsp\.)\s*$"
)
_NEW_CAPTION_START_RE = re.compile(
    r"^\s*(?:Fig(?:ure)?|Plate|Pl\.|图版|圖版|図版|図)\s*[.\dIVX]", re.IGNORECASE
)
# A panel-label group at the start of a paragraph ("(2, 3, 5) Closed ...")
# means the paragraph continues the caption's species list.
_CAPTION_LABEL_GROUP_RE = re.compile(r"^\(\s*\d[\d\s,–—\-]*\)")
_FIG_PREFIX_RE = re.compile(r"^\s*(?P<prefix>(?:Fig(?:ure)?\s*\.?\s*)+)\s*", re.IGNORECASE)
_FIG_NUM_TOKEN_RE = re.compile(
    r"^(?:\s*(?:Fig(?:ure)?\s*\.?\s*)*)(?P<num>\d{1,3})(?!\d)", re.IGNORECASE
)
_FIG_TOKEN_RE = re.compile(r"Fig(?:ure)?", re.IGNORECASE)


def _caption_expects_continuation(text: str) -> bool:
    t = (text or "").rstrip()
    if not t:
        return False
    if t.count("(") > t.count(")"):
        return True
    return bool(compat._CAPTION_TRAILING_INCOMPLETE_RE.search(t))


def _normalize_od_caption_text(text: str) -> str:
    """Collapse OD's duplicated Fig prefix ("Fig.Fig.44" / "Fig. Fig.5" /")
    "Fig. 8Fig. 8") into a single canonical "Fig. N " prefix."""
    if not text:
        return text
    m = compat._FIG_PREFIX_RE.match(text)
    if not m:
        return text
    n_fig = len(compat._FIG_TOKEN_RE.findall(m.group("prefix")))
    rest = text[m.end() :]
    m2 = compat._FIG_NUM_TOKEN_RE.match(rest)
    if not m2:
        return text
    num = m2.group("num")
    rest = rest[m2.end() :]
    # duplicated number: "Fig. 6 6 ...", "Fig. 8Fig. 8 ...", "Fig. 10 Fig. 10 ..."
    m3 = compat._FIG_NUM_TOKEN_RE.match(rest)
    if m3 and m3.group("num") == num:
        rest = rest[m3.end() :]
    elif n_fig >= 2 and len(num) == 2 and num[0] == num[1]:
        # "Fig.Fig.44" — OD repeated both the Fig token and the number digit
        num = num[0]
    rest = rest.strip()
    if rest.startswith("."):
        rest = rest[1:].strip()
    # OD sometimes duplicates the figure number INSIDE the caption title
    # ("Fig. Fig.5 Middle5 Jurassic ..." -> "Middle Jurassic"). Strip a run
    # of the same number glued to the end of a word in the title segment
    # (before the first panel-label "(n" group).
    head, sep, tail = rest.partition("(")
    if head:
        head = re.sub(r"(?<=[A-Za-z])" + re.escape(num) + r"(?=\s)", "", head)
        rest = head + sep + tail
    return f"Fig. {int(num)} {rest}" if rest else f"Fig. {int(num)}"


def _stitch_caption_blocks(kids: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge OD caption blocks split into caption/heading + following paragraph.

    OpenDataLoader emits the first line of a caption as a ``caption`` or
    ``heading`` element and the continuation as a plain ``paragraph`` on the
    same page (Ito 2021 Fig.4/Fig.6). The old extractor read only the first
    element, so the species list was truncated. This pass appends the
    continuation paragraphs to the caption and drops them from the kid list,
    and normalizes duplicated "Fig.N" prefixes on the caption elements.
    """
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(kids):
        node = kids[i]
        if not isinstance(node, dict):
            out.append(node)
            i += 1
            continue
        ntype = node.get("type")
        content = node.get("content") or ""
        if ntype in ("caption", "heading", "paragraph"):
            content = compat._normalize_od_caption_text(content)
        if ntype == "list":
            # 2026-12-20 live-test fix (Ito 2021 Fig.10): OD parks the caption
            # header in a single-item list and puts the remaining species list
            # in the NEXT paragraph. Normalize the list-item content and merge
            # the continuation paragraph into it so the later list-item
            # expansion in _find_plate_captions sees the full caption.
            items = node.get("list items") or []
            norm_items = [
                (
                    {**li, "content": compat._normalize_od_caption_text(li.get("content") or "")}
                    if isinstance(li, dict) and li.get("content")
                    else li
                )
                for li in items
            ]
            node = {**node, "list items": norm_items}
            if (
                len(norm_items) == 1
                and isinstance(norm_items[0], dict)
                and compat._NEW_CAPTION_START_RE.match((norm_items[0].get("content") or "").strip())
            ):
                cur = (norm_items[0].get("content") or "").strip()
                page = node.get("page number")
                j = i + 1
                while j < len(kids):
                    nxt = kids[j]
                    if (
                        not isinstance(nxt, dict)
                        or nxt.get("type") != "paragraph"
                        or nxt.get("page number") != page
                    ):
                        break
                    nxt_text = (nxt.get("content") or "").strip()
                    if not nxt_text or compat._NEW_CAPTION_START_RE.match(nxt_text):
                        break
                    # Continue while the caption is visibly unfinished
                    # (open paren / trailing comma) OR the next paragraph
                    # starts with a panel-label group "(2, 3, 5) ...".
                    if not (
                        compat._caption_expects_continuation(cur)
                        or compat._CAPTION_LABEL_GROUP_RE.match(nxt_text)
                    ):
                        break
                    cur = cur.rstrip() + " " + nxt_text
                    j += 1
                if j > i + 1:
                    node = {
                        **node,
                        "list items": [{**norm_items[0], "content": cur}, *norm_items[1:]],
                    }
                out.append(node)
                i = j
                continue
            out.append(node)
            i += 1
            continue
        if ntype in ("caption", "heading") and compat._caption_expects_continuation(content):
            merged = {**node, "content": content}
            page = node.get("page number")
            j = i + 1
            while j < len(kids) and compat._caption_expects_continuation(
                merged.get("content") or ""
            ):
                nxt = kids[j]
                if (
                    not isinstance(nxt, dict)
                    or nxt.get("type") != "paragraph"
                    or nxt.get("page number") != page
                ):
                    break
                nxt_text = (nxt.get("content") or "").strip()
                if not nxt_text or compat._NEW_CAPTION_START_RE.match(nxt_text):
                    break
                merged["content"] = (merged.get("content") or "").rstrip() + " " + nxt_text
                j += 1
            out.append(merged)
            i = j
            continue
        out.append(
            {**node, "content": content} if ntype in ("caption", "heading", "paragraph") else node
        )
        i += 1
    return out


# ---- caption dedup (2026-12-20 live-test fix, A2) --------------------------
# A caption start marker: "Fig. 9", "Figure 9", "Fig. 9.", "Plate 1", "Pl. 1".
# Used to (a) split a concatenated caption into per-figure segments and
# (b) give each segment a canonical key so near-identical copies of the same
# figure caption can be compared.
_CAPTION_DEDUP_MARKER_RE = re.compile(
    r"(?P<kind>Fig(?:ure)?|Plate|Pl\.)\s*\.?\s*(?P<num>\d{1,3})(?!\d)",
    re.IGNORECASE,
)
_CAPTION_DEDUP_BLANK_LINE_RE = re.compile(r"\n[ \t\r]*\n\s*")
_CAPTION_DEDUP_TRAILING_PUNCT = " \t\r\n.,;:!?，。；：！？"


def _caption_marker_key(text: str) -> str | None:
    """Return a canonical ``fig:9`` / ``plate:1`` key when *text* starts
    with a figure/plate caption marker, else ``None``."""
    stripped = (text or "").lstrip()
    m = compat._CAPTION_DEDUP_MARKER_RE.match(stripped)
    if not m:
        return None
    kind = m.group("kind").lower()
    family = "fig" if kind.startswith("fig") else "plate"
    return f"{family}:{int(m.group('num'))}"


def _normalize_caption_for_dedup(text: str) -> str:
    """Fold whitespace, lowercase and strip trailing punctuation."""
    t = re.sub(r"\s+", " ", text or "").strip().lower()
    return t.rstrip(compat._CAPTION_DEDUP_TRAILING_PUNCT)


def _segments_from_cuts(text: str, cuts: set[int]) -> list[tuple[int, int]]:
    """Return whitespace-trimmed ``(start, end)`` spans split at *cuts*."""
    ordered = sorted(c for c in cuts if 0 <= c < len(text))
    if not ordered or ordered[0] != 0:
        ordered.insert(0, 0)
    spans: list[tuple[int, int]] = []
    for i, start in enumerate(ordered):
        end = ordered[i + 1] if i + 1 < len(ordered) else len(text)
        seg_start = start
        while seg_start < end and text[seg_start].isspace():
            seg_start += 1
        seg_end = end
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_end > seg_start:
            spans.append((seg_start, seg_end))
    return spans


def _caption_segments(text: str) -> list[tuple[str, str]]:
    """Split *text* into ``(segment_text, sep_before)`` pairs.

    Splits on blank lines, on a caption marker that starts a line, and on a
    repeated copy of the segment's own leading marker appearing later in the
    same segment (OD sometimes glues two copies together without a newline).
    ``sep_before`` is the original whitespace preceding the segment so
    rejoining surviving segments preserves the author's layout. When no
    duplicate is removed ``_dedup_caption_text`` returns the original text
    untouched, so speculative splits never alter a normal caption.
    """
    cuts: set[int] = {0}
    for m in compat._CAPTION_DEDUP_BLANK_LINE_RE.finditer(text):
        if 0 < m.end() < len(text):
            cuts.add(m.end())
    for m in compat._CAPTION_DEDUP_MARKER_RE.finditer(text):
        start = m.start()
        if start <= 0:
            continue
        nl = text.rfind("\n", 0, start)
        if nl != -1 and text[nl + 1 : start].strip() == "":
            cuts.add(start)
    spans = compat._segments_from_cuts(text, cuts)
    # Split inline repeated leading markers ("Fig. 9 A Fig. 9 A").
    for _ in range(4):
        new_cuts: set[int] = set()
        for seg_start, seg_end in spans:
            seg_text = text[seg_start:seg_end]
            key = compat._caption_marker_key(seg_text)
            if not key:
                continue
            lead = len(seg_text) - len(seg_text.lstrip())
            first = compat._CAPTION_DEDUP_MARKER_RE.match(seg_text.lstrip())
            if first is None:
                continue
            search_from = lead + first.end()
            for m in compat._CAPTION_DEDUP_MARKER_RE.finditer(seg_text, search_from):
                if compat._caption_marker_key(seg_text[m.start() :]) == key:
                    new_cuts.add(seg_start + m.start())
        if not new_cuts:
            break
        cuts |= new_cuts
        spans = compat._segments_from_cuts(text, cuts)
    if not spans:
        return [(text, "")] if text else []
    segments: list[tuple[str, str]] = []
    prev_end = 0
    for i, (seg_start, seg_end) in enumerate(spans):
        sep = text[prev_end:seg_start] if i > 0 else ""
        segments.append((text[seg_start:seg_end], sep))
        prev_end = seg_end
    return segments


def _dedup_caption_text(text: str) -> str:
    """Collapse repeated caption segments emitted twice by OpenDataLoader.

    Two segments are duplicates when their normalised text (whitespace
    collapsed, lowercased, trailing punctuation stripped) is identical, or
    when they carry the same ``Fig. N`` / ``Plate N`` marker and their
    ``difflib.SequenceMatcher`` ratio is >= 0.9. Keep the longest copy (ties
    keep the earliest) and preserve the original order of surviving
    segments. Captions without duplicates are returned byte-identical.
    """
    if not text or not text.strip():
        return text
    segments = compat._caption_segments(text)
    if len(segments) < 2:
        return text
    kept: list[tuple[str, str]] = []
    changed = False
    for seg_text, sep in segments:
        seg_norm = compat._normalize_caption_for_dedup(seg_text)
        if not seg_norm:
            kept.append((seg_text, sep))
            continue
        seg_key = compat._caption_marker_key(seg_text)
        dup_idx: int | None = None
        for i, (kept_text, _kept_sep) in enumerate(kept):
            kept_norm = compat._normalize_caption_for_dedup(kept_text)
            if seg_norm == kept_norm:
                dup_idx = i
                break
            if seg_key is not None and seg_key == compat._caption_marker_key(kept_text):
                ratio = difflib.SequenceMatcher(None, seg_norm, kept_norm).ratio()
                if ratio >= 0.9:
                    dup_idx = i
                    break
        if dup_idx is None:
            kept.append((seg_text, sep))
            continue
        changed = True
        kept_text, kept_sep = kept[dup_idx]
        if len(seg_text) > len(kept_text):
            # Longest wins, staying at the earliest slot so the caption
            # still leads with the surviving figure marker.
            kept[dup_idx] = (seg_text, kept_sep)
    if not changed:
        return text
    parts: list[str] = []
    for i, (seg_text, sep) in enumerate(kept):
        if i > 0:
            parts.append(sep)
        parts.append(seg_text)
    result = "".join(parts)
    return result if result.strip() else text
