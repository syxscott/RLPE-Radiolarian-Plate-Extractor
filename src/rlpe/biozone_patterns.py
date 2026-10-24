"""Shared whitespace-join constants for biozone regexes.

2026-10-24 (code audit B3): ``geology_extraction._BIOZONE_RE`` and
``stratigraphy._BIOZONE_RE`` are intentionally DIFFERENT patterns — the
geology layer detects prose biozone mentions broadly (taxon-named,
numbered, UAZ, Pessagno), the stratigraphy layer detects UAZ/RP/RN
codes for the MA lookup table. But they must share ONE whitespace-join
convention. The Tekin 2020 live-validation defect (phantom "Zone 40")
was exactly a join-convention bug: ``\\s+`` spanned layout-element
newlines and fabricated a zone from two unrelated text blocks, and the
same fix had to be applied to both files on the same day — that is the
double-maintenance cost this module removes. Compose biozone patterns
from these constants so the convention can never diverge again.
"""

# Same-line blanks ONLY. Never use \s or \s+ inside a biozone pattern:
# section text is assembled from PDF layout elements joined with \n, so
# \s joins across blocks and fabricates zones that do not exist in the
# paper ("...Zone of Carter et al." + "40 ..."). A real "Zone 5" whose
# number sits on the next layout line is rare and is safely lost; a
# fabricated zone poisons downstream biozone analyses.
SAME_LINE_BLANK = r"[ \t]"
SAME_LINE_JOIN = r"[ \t]*"
SAME_LINE_WORD_GAP = r"[ \t]+"

# Dash class for range forms ("UAZ 1-7", "RP6–8"): ASCII hyphen plus
# the en/em dashes that PDF extraction and OCR commonly emit.
RANGE_DASH = r"[-–—]"

# Numbered UAZ/RP/RN zone core, e.g. "UAZ 1", "RP6", "RN 5-5". Zero or
# more same-line blanks around every join (the stratigraphy lookup
# accepts the unspaced forms a range-chart column produces). The
# geology detection pattern uses a stricter UAZ branch of its own and
# does NOT reuse this fragment — its behaviour is pinned by tests.
NUMBERED_ZONE_CORE = (
    rf"(?:UAZ|RP|RN){SAME_LINE_JOIN}\d+"
    rf"(?:{SAME_LINE_JOIN}{RANGE_DASH}{SAME_LINE_JOIN}\d+)?"
)
