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


def test_conodont_fragment_is_not_a_binomial():
    parts = _taxon_parts("Conodont fragment")
    assert parts["genus"] is None
    assert parts["specific_epithet"] is None
    assert parts["qualifier"] == "Conodont fragment"


def test_sanitize_drops_informal_descriptor_phrases():
    from rlpe.taxon import sanitize_species_value

    for value in ("Conodont fragment", "Closed nassellarian"):
        res = sanitize_species_value(value)
        assert res.action == "drop"
        assert res.reason == "informal_descriptor"
        assert res.species is None


def test_sanitize_keeps_real_binomial():
    from rlpe.taxon import sanitize_species_value

    res = sanitize_species_value("Japonocapsa japonica")
    assert res.action == "keep"
    assert res.species == "Japonocapsa japonica"

