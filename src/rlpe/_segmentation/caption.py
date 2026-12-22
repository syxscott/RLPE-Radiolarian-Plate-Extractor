"""Caption panel-enumeration parsing."""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Caption → expected panel-count parsing (research B / panel recall)
# ---------------------------------------------------------------------------
# The existing caption label extractors in ``association.py`` and
# ``grobid.py`` are tuned for mapping already-segmented panels to caption
# entries; run on a full caption they return label mentions rather than a
# panel count (e.g. ``"Fig. 5 (a-f)"`` yields ``['X']`` from a trailing
# ``"sample X."``; ``"(a,b,c)"`` yields nothing; ``"1-6"`` yields
# ``['6']``).  Expected-count parsing therefore uses explicit enumeration
# rules, reusing ``layout.CAPTION_LEAD_PATTERN`` to strip the leading
# figure header.
_MAX_EXPECTED_PANELS = 30
_PANEL_TOKEN_RE = re.compile(r"([A-Za-z]|\d{1,2})(?:-([A-Za-z]|\d{1,2}))?")
_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2043": "-",
    }
)
_PAREN_ENUM_RE = re.compile(r"\(([^()]{1,120})\)|\[([^\[\]]{1,120})\]")
_PAREN_SINGLE_LABEL_RE = re.compile(r"[\(\[]\s*([A-Za-z]|\d{1,2})\s*[\)\]]")
_KEYWORD_ENUM_RE = re.compile(
    r"\b(?:figures?|figs?|plates?|pls?)\.?\s*"
    r"(\d{1,2}(?!\d)(?:\s*-\s*\d{1,2}(?!\d))?"
    r"(?:\s*(?:[,;&]|\band\b)\s*\d{1,2}(?!\d)(?:\s*-\s*\d{1,2}(?!\d))?)*)",
    re.IGNORECASE,
)
_BARE_LEAD_ENUM_RE = re.compile(r"^\s*[.:;,]*\s*([A-Za-z0-9\s,;\-]+)")


def _canonical_panel_token(token: str) -> str:
    if token.isalpha():
        return token.lower()
    return str(int(token))


def _expand_panel_range(start: str, end: str) -> list[str] | None:
    if start.isalpha() and end.isalpha():
        s, e = start.lower(), end.lower()
        if not ("a" <= s <= "z" and "a" <= e <= "z") or s > e:
            return None
        return [chr(code) for code in range(ord(s), ord(e) + 1)]
    if start.isdigit() and end.isdigit():
        start_ix, end_ix = int(start), int(end)
        if start_ix < 1 or end_ix < start_ix or end_ix - start_ix > 200:
            return None
        return [str(n) for n in range(start_ix, end_ix + 1)]
    return None


def _parse_panel_enumeration(spec: str) -> list[str] | None:
    """Expand a pure panel-label list like ``a-f``, ``a, b, c`` or ``1-6``.

    Returns de-duplicated labels in first-seen order, or ``None`` when the
    string contains anything other than single letters / 1-2 digit numbers,
    ranges and list separators. Mixed-kind ranges (``a-3``) are invalid.
    """
    spec = spec.strip()
    if not spec:
        return None
    collapsed = re.sub(r"\s*-\s*", "-", spec)
    parts = [p for p in re.split(r"[\s,;&]+", collapsed) if p]
    labels: list[str] = []
    seen: set[str] = set()
    saw_token = False
    for part in parts:
        if part.lower() == "and":
            continue
        m = _PANEL_TOKEN_RE.fullmatch(part)
        if not m:
            return None
        saw_token = True
        start, end = m.group(1), m.group(2)
        if end is None:
            expanded = [_canonical_panel_token(start)]
        else:
            expanded = _expand_panel_range(start, end)
            if expanded is None:
                return None
        for label in expanded:
            if label not in seen:
                seen.add(label)
                labels.append(label)
    if not saw_token or not labels:
        return None
    return labels


def _first_parenthesized_enumeration(text: str) -> list[str] | None:
    for m in _PAREN_ENUM_RE.finditer(text):
        content = (m.group(1) or m.group(2) or "").strip()
        if not content:
            continue
        labels = _parse_panel_enumeration(content)
        if labels and len(labels) >= 2:
            return labels
    return None


def _keyword_enumeration(text: str, limit: int = 300) -> list[str] | None:
    for m in _KEYWORD_ENUM_RE.finditer(text[:limit]):
        labels = _parse_panel_enumeration(m.group(1))
        if labels and len(labels) >= 2:
            return labels
    return None


def _bare_leading_enumeration(text: str) -> list[str] | None:
    m = _BARE_LEAD_ENUM_RE.match(text)
    if not m:
        return None
    spec = m.group(1).strip()
    # A bare sequence with no range / list delimiter ("1 2", "A B") is too
    # ambiguous to treat as a panel enumeration.
    if not re.search(r"[,;\-]", spec):
        return None
    labels = _parse_panel_enumeration(spec)
    if labels and len(labels) >= 2:
        return labels
    return None


def _repeated_parenthesized_labels(text: str) -> list[str] | None:
    labels: list[str] = []
    seen: set[str] = set()
    for m in _PAREN_SINGLE_LABEL_RE.finditer(text):
        label = _canonical_panel_token(m.group(1))
        if label not in seen:
            seen.add(label)
            labels.append(label)
    if len(labels) >= 2:
        return labels
    return None


def count_expected_panels_from_caption(caption: str) -> int | None:
    """Count the expected number of sub-panels declared by a figure caption.

    Supported forms (dash may be ASCII or Unicode en/em dash):
      - parenthesised / bracketed enumerations: ``(a-f)``, ``(a–f)``,
        ``(a,b,c)``, ``(1-6)``, ``(A–C, E)`` → expanded + de-duplicated;
      - plural figure/plate range lists: ``figs 1-6``, ``figures 1, 2, 3``,
        ``pl. 1, figs 1-6`` (only enumerations with >= 2 labels);
      - bare leading enumerations after the figure header: ``1-6`` or
        ``A-C`` (requires a range / list delimiter);
      - repeated single parenthesised labels: ``(a) ... (b) ... (c)``.

    Returns ``None`` when nothing can be parsed (single-token references
    such as ``(Fig. 9A)`` or plain ``Fig. 9A.`` are never treated as
    enumerations). The result is capped at ``_MAX_EXPECTED_PANELS`` (30).
    """
    if not caption or not isinstance(caption, str):
        return None
    normalized = caption.replace("\u00a0", " ")
    normalized = normalized.translate(_DASH_TRANSLATION)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return None
    try:
        from ..text_filters import looks_like_placeholder_caption

        if looks_like_placeholder_caption(normalized):
            return None
    except Exception:
        pass
    body = normalized
    try:
        from ..layout import CAPTION_LEAD_PATTERN

        body = CAPTION_LEAD_PATTERN.sub("", body, count=1) or body
    except Exception:
        pass

    labels: list[str] | None = None
    labels = _first_parenthesized_enumeration(body)
    if labels is None:
        labels = _keyword_enumeration(body)
    if labels is None:
        labels = _bare_leading_enumeration(body)
    if labels is None:
        labels = _repeated_parenthesized_labels(body)
    if not labels:
        return None
    return min(len(labels), _MAX_EXPECTED_PANELS)
