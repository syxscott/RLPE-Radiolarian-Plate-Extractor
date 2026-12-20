"""Regression tests for live-test defect A3 (2026-12-20): phantom sample ids.

Defect: ``_SAMPLE_RE`` captured any 1-6 letter word after "Sample", so
prose/caption tokens like "Sample K" became ``value="K"`` and
``converters.sample_records_from_matches`` minted a phantom ``X_K`` row.

Fix:
  * ``extract_sample_ids`` drops pure-ASCII-letter values of length <= 2.
  * ``extract_sample_code_ids`` requires at least one digit in the value.
"""

from __future__ import annotations

from rlpe.converters import sample_records_from_matches
from rlpe.sample_id_extractor import extract_sample_code_ids, extract_sample_ids
from rlpe.types import MatchResult


def _match(caption: str) -> MatchResult:
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id="1",
        species="Genus species",
        panel_path=None,
        bbox=None,
        confidence=0.6,
        label_text="1",
        caption_snippet=caption,
        ocr_text=None,
        metadata={"page_index": 1},
        paper_metadata=None,
    )


# ---------------------------------------------------------------------------
# extract_sample_ids
# ---------------------------------------------------------------------------


def test_short_alpha_sample_token_is_not_extracted():
    assert extract_sample_ids("Plate 1. Sample K from the section.") == []


def test_lowercase_short_alpha_is_not_extracted():
    assert extract_sample_ids("sample k") == []
    assert extract_sample_ids("Sample k.") == []


def test_two_letter_alpha_sample_token_is_not_extracted():
    assert extract_sample_ids("Sample AB was studied.") == []


def test_digit_bearing_sample_values_are_preserved():
    for caption, expected in [
        ("Sample A1", "A1"),
        ("Sample 12", "12"),
        ("Sample K1", "K1"),
        ("Sample CH4", "CH4"),
    ]:
        values = [s.value for s in extract_sample_ids(caption)]
        assert expected in values, f"{caption!r} lost {expected!r}: {values}"


def test_three_letter_alpha_sample_value_is_preserved():
    # Rule boundary: only length <= 2 pure-letter tokens are dropped.
    values = [s.value for s in extract_sample_ids("Sample ABC")]
    assert values == ["ABC"]


def test_confidence_and_dedup_unchanged_for_valid_tokens():
    out = extract_sample_ids("Sample A1. Then again sample a1.")
    assert [(s.value, s.confidence) for s in out] == [("A1", 1.0)]
    out2 = extract_sample_ids("Sample ID-203")
    assert [(s.value, s.confidence) for s in out2] == [("203", 0.95)]


# ---------------------------------------------------------------------------
# extract_sample_code_ids
# ---------------------------------------------------------------------------


def test_code_ids_reject_pure_letters():
    assert extract_sample_code_ids("Sample K") == []
    assert extract_sample_code_ids("specimen X") == []
    assert extract_sample_code_ids("Sample ABC") == []


def test_code_ids_accept_digit_bearing_codes():
    for caption, expected in [
        ("Sample B_DP2", "B_DP2"),
        ("sample Al74_300", "Al74_300"),
        ("specimen CH4", "CH4"),
    ]:
        values = [s.value for s in extract_sample_code_ids(caption)]
        assert values == [expected], f"{caption!r}: {values}"


def test_code_ids_confidence_and_dedup_unchanged():
    out = extract_sample_code_ids("Sample B_DP2; specimen b_dp2")
    assert [(s.value, s.confidence) for s in out] == [("B_DP2", 0.95)]


def test_code_ids_stopwords_still_rejected():
    assert extract_sample_code_ids("Sample was collected; specimen is figured.") == []


# ---------------------------------------------------------------------------
# converters integration (read-only call through the existing public helper)
# ---------------------------------------------------------------------------


def test_converters_no_longer_emit_phantom_x_k():
    recs = sample_records_from_matches([_match("Plate 1. Sample K from the section.")])
    sids = {r["sample_id"] for r in recs}
    assert "X_K" not in sids, sids
    assert not any(sid.endswith("_K") for sid in sids), sids


def test_converters_keep_real_sample_ids():
    recs = sample_records_from_matches([_match("Sample CH4 and Sample 12, locality X.")])
    sids = {r["sample_id"] for r in recs}
    assert "X_CH4" in sids, sids
    assert "X_12" in sids, sids


def test_converters_drop_phantom_letter_but_keep_underscore_code():
    recs = sample_records_from_matches([_match("Sample B_DP2 and Sample CH4.")])
    sids = {r["sample_id"] for r in recs}
    assert "X_CH4" in sids, sids
    assert "B_DP2" in sids, sids
    assert "X_B" not in sids, sids
