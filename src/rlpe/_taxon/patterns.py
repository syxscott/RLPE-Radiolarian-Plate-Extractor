"""Patterns helpers for ``rlpe.taxon``."""

from __future__ import annotations

import re

_VERDICT_ECHO_RE = re.compile(
    r"(?i)(?<![A-Za-z])(?:"
    r"not a radiolarian|non[-_ ]?radiolarian|nonradiolarian|not radiolarian"
    r"|is[_ ]?radiolarian|no indication|table[_ ]?artifact|text[_ ]?page"
    r"|not a (?:fossil|specimen)"
    r")(?![A-Za-z])"
)

# ICZN/ICN rank suffixes: -idae (family), -inae (subfamily),
# -oidea (superfamily).  A bare single token with one of these endings
# is a higher taxon, never a species.  (-aria is NOT listed: order
# names end in -aria, but so can legitimate genus shapes — those get a
# soft flag instead of a drop.)
_HIGHER_RANK_SUFFIX_RE = re.compile(r"^[A-Z][a-z]{2,}(idae|inae|oidea)$")

# Species names are Latin (transliterable to basic Latin script).
# Greek (α from OCR), Cyrillic, kana, han and hangul are not.
# NOTE (2026-09-26 validation): OCR substitutes homoglyphs INSIDE real
# names ("Trαcerinα horrida", "sp. γ" form labels), so this class only
# FLAGS for review/repair instead of dropping.
_NON_LATIN_SCRIPT_RE = re.compile(
    "[\u0370-\u03ff\u0400-\u04ff\u0300-\u036f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"
)

# Measure-unit shapes: "Scm", "mm", "5cm" — range-chart column
# artifacts, not names.
_UNIT_SHAPE_RE = re.compile(r"^[0-9]*[A-Za-z]{0,2}(?:cm|mm|dm|km|um|μm)$", re.IGNORECASE)
_PURE_NUMBER_RE = re.compile(r"^[0-9]+(?:[.,][0-9]+)?%?$")
_OPEN_NOM_SPACING_RE = re.compile(r"\b(sp|spp|cf|aff)\.(?=[A-Za-z])")
