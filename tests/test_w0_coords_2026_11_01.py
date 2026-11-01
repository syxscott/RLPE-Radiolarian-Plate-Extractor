"""W0-6 (2026-11-01): OCR-tolerant coordinate parsing.

The positives below are REAL coordinate strings sampled from the
8162-PDF corpus (seed 20261101) that the pre-W0 regex missed
entirely — each pins one OCR failure mode:
  - cent-sign minute tick      (Shyamprasad et al. 2003)
  - decimal minutes + ¢        (same paper, sample table)
  - decimal minutes + ' + "and" joiner (Kadko et al. 1983, Nature)
The negatives guard against re-loosening regressions (fig numbers,
geological dip angles).
"""

from __future__ import annotations

import pytest

from rlpe.geo_coords import parse_coordinate


@pytest.mark.parametrize(
    "text,exp_lat,exp_lon",
    [
        # Shyamprasad 2003 (¢ minute tick, hemisphere letters)
        ("12°37¢ S; 78°30¢ E", -12.6167, 78.5),
        # same paper, decimal minutes with ¢
        ("AAS 4/6 12°36.968¢ S; 78°30.757¢ E", -12.6161, 78.5126),
        # Kadko 1983: decimal minutes, straight quote, "and" joiner
        ("a box core taken at 11°50.3' N and 137°28.2' W", 11.8383, -137.47),
        # classic DMS unchanged
        ("35°42'12\"N 110°18'00\"E", 35.7033, 110.3),
        # no-seconds DMS unchanged
        ("35°42'S, 110°18'W", -35.7, -110.3),
        # decimal degrees unchanged
        ("35.7°N, 110.3°E", 35.7, 110.3),
    ],
)
def test_real_corpus_coordinates_parse(text, exp_lat, exp_lon):
    c = parse_coordinate(text)
    assert c is not None, f"must parse: {text!r}"
    assert abs(c.latitude - exp_lat) < 0.001
    assert abs(c.longitude - exp_lon) < 0.001


@pytest.mark.parametrize(
    "text",
    [
        "Plate 1, figs 3, 5 are shown",
        "the angle of 180-240°, more often about 225°",
        "dips 40 〜60°内外である",  # geological dip, not a coordinate
    ],
)
def test_non_coordinates_still_rejected(text):
    assert parse_coordinate(text) is None
