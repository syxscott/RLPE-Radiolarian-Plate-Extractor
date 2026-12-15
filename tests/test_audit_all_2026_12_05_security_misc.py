"""Regression tests for non-security SHA1 usage flagged by Bandit."""

from __future__ import annotations

import hashlib

from scripts.eval import occurrence


def test_occurrence_group_sha1_is_explicitly_non_security(monkeypatch):
    calls = []
    real_sha1 = hashlib.sha1

    def recording_sha1(data, **kwargs):
        calls.append(kwargs)
        return real_sha1(data, **kwargs)

    monkeypatch.setattr(occurrence.hashlib, "sha1", recording_sha1)

    actual = occurrence.occurrence_group_id("p1", "Genus species")
    normalized = occurrence._normalize_species_for_occurrence("Genus species")
    expected = (
        "occ_" + real_sha1(f"p1|{normalized}".encode(), usedforsecurity=False).hexdigest()[:6]
    )

    assert actual == expected
    assert calls == [{"usedforsecurity": False}]
