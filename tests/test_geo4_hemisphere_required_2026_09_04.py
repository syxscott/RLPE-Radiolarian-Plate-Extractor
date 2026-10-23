"""Regression: audit 2026-09-04 geo-4 — the decimal-coord regex in
:mod:`rlpe.geo_coords` accepted a bare pair of numbers as lat/lon if
EITHER side carried a decimal point, even when neither side carried a
hemisphere letter. Examples:

    "35, 110.5"   → (lat=35, lon=110.5)  accepted; should be rejected
    "35.5, 110"   → (lat=35.5, lon=110)  accepted; should be rejected

Without a hemisphere letter the parser cannot tell whether 35 is N or
S (or 110 is E or W). The current behaviour silently assumed positive
(N/E), which makes a real Southern Hemisphere or Western Hemisphere
coordinate read as the wrong hemisphere — e.g. an Argentinean site at
"35.5, 110W" written without the "W" in OCR was routed through the
modern-rotation path with the wrong sign.

Fix contract: a coordinate pair must carry at least one hemisphere
letter (``N``/``S``/``E``/``W``) to be accepted as parseable. Bare
numeric pairs are still returned as ``None`` (callers fall back to
country-centroid heuristic or skip the record).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pytest  # noqa: E402

from rlpe.geo_coords import parse_coordinate  # noqa: E402


class TestHemisphereRequired:
    def test_decimal_only_one_side_rejected(self):
        # Decimal present on one side is not enough — must have a
        # hemisphere letter.
        assert parse_coordinate("35, 110.5") is None
        assert parse_coordinate("35.5, 110") is None

    def test_both_decimals_no_hemisphere_rejected(self):
        assert parse_coordinate("35.5, 110.5") is None

    def test_hemisphere_present_still_accepted(self):
        # Sanity: the qualified form still parses.
        c = parse_coordinate("35.5N, 110.5E")
        assert c is not None
        assert c.latitude == pytest.approx(35.5)
        assert c.longitude == pytest.approx(110.5)

    def test_single_hemisphere_letter_accepted(self):
        # One hemisphere letter suffices (it's enough to disambiguate
        # the missing side — common in OCR-truncated captions).
        c = parse_coordinate("35.5, 110.5E")
        assert c is not None
        assert c.latitude == pytest.approx(35.5)
        assert c.longitude == pytest.approx(110.5)

    def test_dms_form_unaffected(self):
        # DMS form has its own regex (``_DMS_RE``) that already
        # requires the degree sign — must still parse.
        c = parse_coordinate("35°42'N, 110°18'E")
        assert c is not None
        assert c.latitude == pytest.approx(35.7, abs=0.01)
        assert c.longitude == pytest.approx(110.3, abs=0.01)


class TestRegexLookaheadEnforcesHemisphere:
    # 2026-10-23 (A3 fix): the hemisphere requirement moved OUT of the
    # regex (a document-wide ``(?=.*[NSEW])`` lookahead that leaked
    # evidence from anywhere in the text) INTO parse-level validation
    # (``_has_hemisphere_evidence``, evaluated within the matched pair).
    # The regex now matches indicator-less pairs; parse_coordinate
    # rejects them — so the assertions below run through
    # ``parse_coordinate``, not the bare regex.

    def test_decimal_only_one_side_no_parse(self):
        assert parse_coordinate("35, 110.5") is None
        assert parse_coordinate("35.5, 110") is None

    def test_both_decimals_no_hemisphere_no_parse(self):
        assert parse_coordinate("35.5, 110.5") is None

    def test_compass_word_later_in_text_does_not_authorise_pair(self):
        # A3 regression: the old lookahead scanned to END OF TEXT, so a
        # capitalised compass word later in the sentence ("Northern")
        # authorised the indicator-less "figures 5, 6" fragment as the
        # coordinates (5.0, 6.0). Evidence must sit inside the pair.
        assert parse_coordinate("figures 5, 6 are from the Northern locality") is None

    def test_hemisphere_present_still_parses(self):
        assert parse_coordinate("35.5N, 110.5E") is not None
        assert parse_coordinate("35.5, 110.5E") is not None
        assert parse_coordinate("35.5N, 110.5") is not None

    def test_negative_sign_is_within_match_evidence(self):
        # A leading minus inside the pair is unambiguous hemisphere
        # evidence (cartographic convention) and must keep parsing.
        c = parse_coordinate("-35.7, -110.3")
        assert c is not None
        assert c.latitude == pytest.approx(-35.7)
        assert c.longitude == pytest.approx(-110.3)


class TestDmsNegativeSignAppliesToWhole:
    def test_negative_dms_sign_covers_minutes(self):
        # 2026-10-23 (B1): "-35°42'" used to become -34.3° (the minus
        # only cancelled the degrees while +42' pushed it back north);
        # the sign must distribute over the whole DMS value → -35.7°.
        c = parse_coordinate("-35°42'00\", -110°18'00\"")
        assert c is not None
        assert c.latitude == pytest.approx(-35.7, abs=0.001)
        assert c.longitude == pytest.approx(-110.3, abs=0.001)

    def test_southern_hemisphere_letter_unchanged(self):
        # S-letter negation (the common literature form) must still work.
        c = parse_coordinate("35°42'S, 110°18'E")
        assert c is not None
        assert c.latitude == pytest.approx(-35.7, abs=0.01)
        assert c.longitude == pytest.approx(110.3, abs=0.01)
