from __future__ import annotations

import json
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..semantic_engine import CaptionPair
from . import _compat

# ---------------------------------------------------------------------------
# Data classes for stage I/O
# ---------------------------------------------------------------------------


# 2026-12-19 (P0): match_panel re-renders the SAME candidate list once per
# panel of a figure (a 20-panel plate rendered a 20-entry list 20 times with
# indent=2). Memoise the rendered string by content; the cache is bounded and
# cleared wholesale when full, so a long run cannot grow it without limit.
_PAIRS_JSON_CACHE: dict[tuple, str] = {}

_PAIRS_JSON_LOCK = RLock()

_PAIRS_JSON_CACHE_MAX = 256


def _caption_pairs_json_cached(pairs: list[CaptionPair]) -> str:
    """Render caption pairs as pretty JSON, memoised by content."""
    key_parts: list[tuple] = []
    for p in pairs:
        try:
            conf = round(float(p.confidence or 0.0), 4)
        except (TypeError, ValueError):
            # A malformed confidence (str/None/NaN) must not break the
            # prompt build; it only costs a cache miss.
            conf = 0.0
        labels = p.labels or ()
        if isinstance(labels, str):
            labels = (labels,)
        key_parts.append(
            (
                tuple(str(x) for x in labels),
                str(p.species or ""),
                str(p.modifier or ""),
                conf,
            )
        )
    key = tuple(key_parts)
    with _compat._PAIRS_JSON_LOCK:
        hit = _compat._PAIRS_JSON_CACHE.get(key)
    if hit is not None:
        return hit
    rendered = json.dumps([p.to_dict() for p in pairs], ensure_ascii=False, indent=2)
    with _compat._PAIRS_JSON_LOCK:
        if len(_compat._PAIRS_JSON_CACHE) >= _compat._PAIRS_JSON_CACHE_MAX:
            _compat._PAIRS_JSON_CACHE.clear()
        _compat._PAIRS_JSON_CACHE[key] = rendered
    return rendered
