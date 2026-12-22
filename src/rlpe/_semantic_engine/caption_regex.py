from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..semantic_engine import CaptionPair
from . import _compat
from .caption_baumgartner_parser import _parse_baumgartner_pairs  # noqa: F401
from .caption_cache import (  # noqa: F401
    _PAIRS_JSON_CACHE,
    _PAIRS_JSON_CACHE_MAX,
    _PAIRS_JSON_LOCK,
    _caption_pairs_json_cached,
)
from .caption_clause_parser import _parse_caption_clause_pairs  # noqa: F401
from .caption_danelian_parser import _parse_danelian_pairs  # noqa: F401
from .caption_labels import _expand_letter_labels, _regex_expand_label_list  # noqa: F401
from .caption_parser import _parse_caption_cached
from .caption_patterns import (  # noqa: F401
    _BAUMGARTNER_CLAUSE_RE,
    _CAPTION_CLAUSE_RE,
    _COMPOSITE_GROUP_RE,
    _COMPOSITE_NON_SPECIES,
    _DANELIAN_CLAUSE_RE,
    _HYPHEN_BREAK_RE,
    _NOMENCLATURE_STRENGTH_BY_MODIFIER,
    _PAREN_DIGIT_GROUP_RE,
    _PAREN_LETTER_GROUP_RE,
    _POUILE_CLAUSE_RE,
)
from .caption_pouille_parser import _parse_pouille_pairs  # noqa: F401
from .caption_special_parsers import (  # noqa: F401
    _parse_composite_caption,
    _parse_paren_digit_caption,
    _parse_paren_letter_caption,
)


def _regex_parse_caption(caption_text: str) -> list[CaptionPair]:
    """Regex-only caption parser (cached; see _regex_parse_caption_cached).

    2026-10-24 (code audit B5): this parser was invoked at 4+ separate
    call sites per region with no memoisation, re-running the full
    clause regex pass over the same caption text. The parse is a pure
    function of the string, so results are cached on the string and
    returned as FRESH CaptionPair copies — callers may freely mutate
    the returned list and pairs without contaminating the cache.
    """
    return [
        _compat._dc_replace(cp, labels=list(cp.labels))
        for cp in _compat._regex_parse_caption_cached(caption_text)
    ]


@lru_cache(maxsize=512)
def _regex_parse_caption_cached(caption_text: str) -> tuple[_compat.CaptionPair, ...]:
    """Regex-only caption parser used as a fallback when the LLM is unavailable.

    Returns ``CaptionPair`` objects with ``confidence=0.7`` (lower than the
    LLM's typical 0.9) so the caller can prefer LLM results when both are
    present.  Handles:
        "figs 1-3. Entactinia itsukichiensis: ..."
        "fig 1, 4. Trilonche crassispinosa (Sashida & Tonishi): ..."
        "figs 5-8. Provisocyntra densa Feng n. sp.: ..."
        "1. Amphisphaera coronata EHRENBERG gr. ..."  (Hollis 2006
         numbered-list form without a "Fig." prefix — added in Round 8
         with the (?=[A-Z]) lookahead gate so prose like
         "1. Introduction" doesn't match as a panel label)
    """
    return _parse_caption_cached(caption_text)


def caption_nomenclature_strength_for_label(
    caption_text: str, label: str
) -> tuple[str | None, str]:
    """Return the caption's species string for a panel label + open-nomenclature strength.

    2026-12-20 live-test fix: LLM-first output dropped the ``sp. cf.``
    qualifier (Ito 2021 Fig.6/Fig.10) and stamped the bare binomial with
    confidence 0.98. This helper recovers the caption-side wording so the
    pipeline can keep the qualifier and cap confidence.
    """
    if not caption_text:
        return None, "none"
    target = str(label or "").strip()
    if not target:
        return None, "none"
    try:
        pairs = _compat._regex_parse_caption(caption_text) or []
    except Exception:
        pairs = []
    for pair in pairs:
        labels = [str(x).strip() for x in (getattr(pair, "labels", None) or [])]
        if target not in labels:
            continue
        species = (getattr(pair, "species", None) or "").strip()
        mod = (getattr(pair, "modifier", None) or "").strip().lower()
        strength = _compat._NOMENCLATURE_STRENGTH_BY_MODIFIER.get(mod, "none")
        low = species.lower()
        if strength == "none":
            if "sp. cf." in low or low.startswith("cf.") or " cf. " in low:
                strength = "cf."
            elif " aff. " in low or low.startswith("aff."):
                strength = "aff."
            elif "ex gr." in low or "ex gr" in low:
                strength = "ex gr."
            elif "?" in species:
                strength = "?"
        return (species or None), strength
    return None, "none"
