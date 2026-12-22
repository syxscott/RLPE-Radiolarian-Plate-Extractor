from __future__ import annotations

from . import _compat

# ---------------------------------------------------------------------------
# Prompt registry (audit 2026-08-19 Phase 4C)
# ---------------------------------------------------------------------------
#
# The 5 stage system prompts above are the canonical sources of truth
# for the JSON contract each stage emits. Historically
# ``gemma_postprocess.py`` re-defined its own copies of the per-panel
# prompt and would silently drift when LLM prompts were updated — a
# real bug (audit 2026-08-19 Bug M-10) because after LLM fails the
# Gemma fallback would use a STALE prompt that no longer matches the
# format LLM actually emits.
#
# ``get_prompt_registry()`` aggregates the 5 stage system prompts
# (plus the Japanese variant of ``parse_caption``) into a single
# dict keyed by stage name so other modules can pull the canonical
# prompt instead of re-implementing it. Tests import this function
# to verify Gemma really uses LLM's prompt (audit Bug M-12).
#
# Note: callers should treat the returned dict as read-only. We
# deliberately return a NEW dict each call so a caller can mutate it
# locally without poisoning the cached prompts inside ``semantic_engine``.


# Audit 2026-08-19 Phase 4E (Task 3): version stamp on the prompt
# registry. Every change to ``_PARSE_CAPTION_SYSTEM`` /
# ``_CLASSIFY_PLATE_SYSTEM`` / ``_SEGMENT_PANELS_SYSTEM`` /
# ``_MATCH_PANEL_SYSTEM`` / ``_MATCH_PANEL_SYSTEM_VISUAL_ONLY`` /
# ``_CRITIQUE_SYSTEM`` MUST bump this string so downstream audit can
# correlate schema drift / quality regressions with a known prompt
# revision. The convention is ``"vMAJOR.MINOR.PATCH"``; major for any
# change that alters the JSON output schema, minor for wording changes
# that don't change the schema, patch for typo / formatting fixes.
PROMPT_REGISTRY_VERSION: str = "v1.3.0"


def _detect_caption_lang(text: str) -> str:
    """Heuristic language detector for caption text.

    Returns ``"ja"`` if the text contains Hiragana, Katakana, or any
    CJK Unified Ideograph (the latter intentionally covers both JA
    kanji and ZH hanzi — for our routing purposes both map to the
    JA-aware parse_caption prompt, because the JA prompt is also the
    closest match for ZH bilingual JA+EN papers; the ZH-only prompt
    remains the fallback). Returns ``"zh"`` otherwise so English-only
    captions and ASCII text fall through to the legacy Chinese
    system prompt unchanged.

    Phase 27: this is a tiny O(n) char scan, no external deps. It's
    deliberately conservative — false-positives on Hiragana are
    extremely rare in radiolarian papers (the surrounding text is
    either Latin species binomials, CJK running text, or English).
    """
    if not text:
        return "zh"
    for ch in text:
        code = ord(ch)
        # Hiragana (0x3040-0x309F), Katakana (0x30A0-0x30FF),
        # CJK Unified Ideographs (0x4E00-0x9FFF — covers both JA kanji
        # and ZH hanzi).
        if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF:
            return "ja"
    return "zh"


def get_prompt_registry() -> tuple[dict[str, str], str]:
    """Return ``(prompt_registry_dict, version)`` for the LLM stage prompts.

    Audit 2026-08-19 Phase 4E: the function now returns a 2-tuple so
    callers can pin a result to a known prompt version. The first
    element is the prompt map (a NEW dict on every call, so callers
    can mutate it locally without poisoning the module cache); the
    second element is the registry's version stamp.

    Keys (audit 2026-08-19 Phase 4C):
      - ``parse_caption``            : Stage 1 (text-only, ZH)
      - ``parse_caption_ja``         : Stage 1 (text-only, JA)
      - ``classify_plate``           : Stage 2 (vision)
      - ``segment_panels``           : Stage 3 (vision)
      - ``match_panel_visual_only``  : Stage 4 fallback (vision)
      - ``match_panel``              : Stage 4 (vision + text)
      - ``critique_matches``         : Stage 5 (vision + text)

    Other modules (notably ``gemma_postprocess``) MUST call this
    function rather than re-define the prompt inline.
    """
    return (
        {
            "parse_caption": _compat._PARSE_CAPTION_SYSTEM,
            "parse_caption_ja": _compat._PARSE_CAPTION_SYSTEM_JA,
            "classify_plate": _compat._CLASSIFY_PLATE_SYSTEM,
            "segment_panels": _compat._SEGMENT_PANELS_SYSTEM,
            "match_panel_visual_only": _compat._MATCH_PANEL_SYSTEM_VISUAL_ONLY,
            "match_panel": _compat._MATCH_PANEL_SYSTEM,
            "critique_matches": _compat._CRITIQUE_SYSTEM,
        },
        _compat.PROMPT_REGISTRY_VERSION,
    )


def get_prompt_registry_version() -> str:
    """Return just the version string of the LLM prompt registry.

    Convenience accessor so callers (e.g. ``_make_telemetry``) don't
    have to unpack the full tuple when they only need the version.
    Equivalent to ``get_prompt_registry()[1]`` but avoids building
    the prompt dict when only the version is wanted.
    """
    return _compat.PROMPT_REGISTRY_VERSION
