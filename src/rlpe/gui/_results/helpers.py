"""Focused helpers for ResultsTab."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from .. import i18n
from ..constants import (
    RESULT_COLUMNS,
)
from ..utils import html_escape

_SCOPE_KEYS: dict[str, str] = {
    "panel": "restab.detail.scope.panel",
    "figure_anchor": "restab.detail.scope.figure_anchor",
    "none": "restab.detail.scope.none",
}

_SCOPE_CLASSES: dict[str, str] = {
    "panel": "badge-info",
    "figure_anchor": "badge-warn",
    "none": "badge-muted",
}

_LINK_SOURCE_PREFIX = "cross_figure_linker:"

_LINK_SOURCE_CHIP_CLASSES: dict[str, str] = {
    "sample_match": "badge-info",  # blue chip
    "locality_match": "badge-info",  # blue chip
    "llm_inference": "badge-warn",  # amber chip
    "unlinked": "badge-muted",  # grey chip
}

_LINK_SOURCE_LABEL_KEYS: dict[str, str] = {
    "sample_match": "restab.detail.link_source.sample_match",
    "locality_match": "restab.detail.link_source.locality_match",
    "llm_inference": "restab.detail.link_source.llm_inference",
    "unlinked": "restab.detail.link_source.unlinked",
}


def _fmt_float(v: Any, fmt: str) -> str | None:
    """Format a numeric field, tolerating string numerics and garbage.

    audit 2026-07-31: _render_detail called float() on ma_top /
    latitude / reconstruction_age etc. with no guard; extractors
    occasionally emit string coords ("12.3N") and a ValueError killed
    the whole detail panel render."""
    if v is None:
        return None
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return None


_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]"})  # nosec B104

_CAPTION_SNIPPET_MAX = 280

_CONFIDENCE_COL_INDEX: int = next(
    (i for i, c in enumerate(RESULT_COLUMNS) if c.key == "confidence"), 2
)


def _row_key(paper_id: Any, figure_id: Any, panel_path: Any) -> tuple[str, str, str]:
    """Normalise a row identity triple into a hashable lookup key.

    The three identity fields come straight off the pipeline row and
    are *usually* strings, but a numeric ``paper_id`` (e.g. an
    integer job counter) is legal too. The bbox-click path used to
    build the key with ``str(...)`` while the table-selection path
    used the raw values, so a numeric id never matched and the click
    silently selected the wrong row. Normalising every component with
    ``str()`` makes both sides agree.
    """
    return (str(paper_id or ""), str(figure_id or ""), str(panel_path or ""))


_DETAIL_BADGE_CSS = (
    ".badge-info{padding:1px 5px;border-radius:3px;font-size:11px;"
    "background:#d6e4ff;color:#1f77b4}"
    ".badge-warn{padding:1px 5px;border-radius:3px;font-size:11px;"
    "background:#ffe0a0;color:#c07800}"
    ".badge-muted{padding:1px 5px;border-radius:3px;font-size:11px;"
    "background:#eee;color:#888}"
)

_DETAIL_HEADING_COLOR = "#1f77b4"


def _validate_api_url(url: str, *, allow_local: bool = False) -> str | None:
    """Validate an API URL — return the URL or ``None`` on rejection.

    Audit 2026-08-20 (M-5). The endpoint URL builder used to do raw
    string concatenation with whatever sat in ``QSettings`` (or any
    future text input). This helper enforces:

    1. Non-empty after stripping.
    2. ``scheme in {"http", "https"}`` — rejects ``file:///etc/passwd``,
       ``javascript:alert(1)``, ``data:...`` and friends.
    3. Non-empty ``netloc`` (host part).
    4. Host is not in the loopback deny-list unless ``allow_local=True``
       is set explicitly. The default API URL is loopback so the dev
       path must opt in.

    The returned value is the cleaned URL (stripped whitespace, no
    trailing slash tweaks — caller decides how to mount the path).
    """
    if url is None:
        return None
    if not isinstance(url, str):
        return None
    s = url.strip()
    if not s:
        return None
    try:
        parsed = urlparse(s)
    except Exception:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.netloc or "").strip()
    # IPv6 hosts come out bracketed — strip the brackets so the
    # deny-list comparison works for ``[::1]``.
    if host.startswith("[") and host.endswith("]"):
        bare_host = host[1:-1]
    else:
        bare_host = host
    # Split off the port so "127.0.0.1:8000" still matches the deny-list.
    bare_host_no_port = bare_host.split(":", 1)[0]
    if not bare_host_no_port:
        return None
    if not allow_local and bare_host_no_port.lower() in _LOOPBACK_HOSTS:
        return None
    return s


def _emit_link_source_badge(html: list[str], coord_source: str) -> None:
    """Append a per-link source badge to the geology-links block.

    Phase 65 Plan A.6. The cross-figure linker tags each appended
    geology_links entry with ``coord_source = cross_figure_linker:
    <strategy>``. We parse that here and render a coloured chip so
    operators can tell Strategy 1 / 2 / 3 / unlinked apart without
    opening the underlying JSON. Non-linker entries (plain
    geo_vision entries) get no badge so the chip is unique to
    linker output.
    """
    if not coord_source or not coord_source.startswith(_LINK_SOURCE_PREFIX):
        return
    raw = coord_source[len(_LINK_SOURCE_PREFIX) :]
    cls = _LINK_SOURCE_CHIP_CLASSES.get(raw, "badge-muted")
    label_key = _LINK_SOURCE_LABEL_KEYS.get(raw)
    if label_key:
        try:
            label = i18n._tr(label_key)
        except Exception:
            label = raw
    else:
        label = raw
    html.append(
        f"<div style='margin:4px 0 2px'>"
        f"<span class='{cls}' style='padding:1px 6px;border-radius:3px;font-size:10px'>"
        f"link: {html_escape(label)}</span></div>"
    )


def _emit_link_summary_badge(html: list[str], source: str, confidence: float) -> None:
    """Append a panel-level linker summary chip.

    Phase 65 Plan A.6. Shows the winning strategy and the linker's
    confidence at the top of the detail panel. Operators scan these
    to find panels still needing manual linking (source="unlinked").
    """
    cls = _LINK_SOURCE_CHIP_CLASSES.get(source, "badge-muted")
    label_key = _LINK_SOURCE_LABEL_KEYS.get(source)
    if label_key:
        try:
            label = i18n._tr(label_key)
        except Exception:
            label = source
    else:
        label = source
    try:
        conf_pct = f"{float(confidence) * 100:.0f}%"
    except Exception:
        conf_pct = "—"
    html.append(
        f"<div style='padding:4px 8px;border-top:1px solid #eee;font-size:11px'>"
        f"<b>{i18n._tr('restab.detail.cross_figure_link', 'Cross-figure link')}:</b> "
        f"<span class='{cls}' style='padding:1px 6px;border-radius:3px;font-size:10px'>"
        f"{html_escape(label)}</span> "
        f"<span style='color:#888'>({conf_pct})</span></div>"
    )


_OCR_KEYS: dict[str, str] = {
    "image_ocr": "restab.detail.ocr.image_ocr",
    "positional": "restab.detail.ocr.positional",
    "no_image": "restab.detail.ocr.no_image",
}

_OCR_CLASSES: dict[str, str] = {
    "image_ocr": "badge-info",
    "positional": "badge-warn",
    "no_image": "badge-muted",
}


def _format_bbox(bbox) -> str:
    """Format a bounding box ``[x1, y1, x2, y2]`` for the detail pane.

    2026-10-24 (frontend audit F2): the value is CORNER form (the
    dataset standard since F4 — same fix as
    ``image_preview._overlay_bboxes``); the width/height shown are
    derived as x2-x1 / y2-y1.

    Phase F-3 MINOR: this helper is currently dead code — the bbox
    rendering in ``_render_detail`` builds HTML directly and never
    imports it. Kept (with an explicit docstring) because the helper
    is small, useful, and downstream tooling may want it. If it
    stays unused for two more release cycles, remove it.
    """
    if not bbox or len(bbox) != 4:
        return "—"
    x1, y1, x2, y2 = bbox
    try:
        w = float(x2) - float(x1)
        h = float(y2) - float(y1)
    except (TypeError, ValueError):
        return "—"
    return f"x={x1:.0f}, y={y1:.0f}, w={w:.0f}, h={h:.0f}"
