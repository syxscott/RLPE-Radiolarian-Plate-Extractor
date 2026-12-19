from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rlpe.converters import _taxon_parts


def test_closed_nassellarian_is_not_a_binomial():
    parts = _taxon_parts("Closed nassellarian")
    assert parts["genus"] is None
    assert parts["specific_epithet"] is None
    assert parts["qualifier"] == "Closed nassellarian"


def test_nassellaria_indet_keeps_genus_only():
    parts = _taxon_parts("Nassellaria indet.")
    assert parts["genus"] == "Nassellaria"
    assert parts["specific_epithet"] is None


def test_real_binomial_unchanged():
    parts = _taxon_parts("Japonocapsa japonica")
    assert parts["genus"] == "Japonocapsa"
    assert parts["specific_epithet"] == "japonica"
