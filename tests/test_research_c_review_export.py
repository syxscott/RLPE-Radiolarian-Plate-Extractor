"""2026-12-20 (C/D) regression tests: review tiers, confidence
calibration, taxon_group companion classification and export consistency.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from rlpe.converters import (
    figure_records_from_matches,
    panel_record_from_match,
    run_output_from_provenance,
)
from rlpe.review import (
    AUTO_ACCEPT_MIN_CONFIDENCE,
    aggregate_review_tier,
    compute_confidence_profile,
    compute_review_tier,
    compute_review_tier_for_row,
    panel_label_evidence,
    species_in_caption,
)
from rlpe.taxon_groups import (
    RADIOLARIA_GROUP,
    is_companion_taxon,
    taxon_group_for_species,
)
from rlpe.types import MatchResult


def _match(**kw):
    base = dict(
        paper_id="p1",
        figure_id="fig1",
        panel_id="1",
        species="Unuma echinatus",
        panel_path="panels/p1/fig1/panel_01.png",
        bbox=[1, 2, 30, 40],
        confidence=0.8,
        caption_text="Fig. 1. Unuma echinatus from the section.",
        metadata={},
    )
    base.update(kw)
    return MatchResult(**base)


# ---------------------------------------------------------------------------
# review tier rules
# ---------------------------------------------------------------------------


def test_review_tier_preserves_legacy_branches():
    assert compute_review_tier(needs_review=False, has_species=True, has_image=True) == "trusted"
    assert (
        compute_review_tier(needs_review=True, review_reasons=[], has_species=False, has_image=True)
        == "excluded"
    )
    assert (
        compute_review_tier(
            needs_review=True,
            review_reasons=["low_confidence"],
            has_species=True,
            has_image=True,
        )
        == "species_review"
    )
    assert (
        compute_review_tier(
            needs_review=True,
            review_reasons=["non_radiolarian_taxon:Foraminifera"],
            has_species=True,
            has_image=True,
        )
        == "species_review"
    )
    assert (
        compute_review_tier(
            needs_review=True,
            review_reasons=["missing_printed_panel_id"],
            has_species=True,
            has_image=True,
        )
        == "association_pending"
    )
    assert (
        compute_review_tier(needs_review=True, review_reasons=[], has_species=True, has_image=False)
        == "species_review"
    )


def test_auto_accept_promotion_requires_all_three_signals():
    kw = dict(
        needs_review=True,
        review_reasons=["missing_printed_panel_id"],
        has_species=True,
        has_image=True,
        species_in_caption=True,
        panel_label_matches=True,
        confidence_calibrated=AUTO_ACCEPT_MIN_CONFIDENCE + 0.01,
    )
    assert compute_review_tier(**kw) == "trusted"
    assert compute_review_tier(**{**kw, "confidence_calibrated": 0.5}) == "association_pending"
    assert compute_review_tier(**{**kw, "species_in_caption": False}) == "association_pending"
    assert compute_review_tier(**{**kw, "panel_label_matches": None}) == "association_pending"


def test_aggregate_review_tier():
    assert aggregate_review_tier([]) == "excluded"
    assert aggregate_review_tier(["trusted", "trusted"]) == "trusted"
    assert aggregate_review_tier(["excluded", "excluded"]) == "excluded"
    assert aggregate_review_tier(["trusted", "association_pending"]) == "association_pending"
    assert aggregate_review_tier(["trusted", "species_review"]) == "species_review"
    assert aggregate_review_tier(["excluded", "trusted"]) == "species_review"


# ---------------------------------------------------------------------------
# confidence calibration
# ---------------------------------------------------------------------------


def test_confidence_profile_bounds_and_evidence_effect():
    strong = compute_confidence_profile(
        raw_confidence=0.9,
        species="Unuma echinatus",
        caption="Fig. 1. Unuma echinatus from Bed 4.",
        panel_path="a.png",
        panel_id="1",
        meta={"printed_panel_id": "1", "caption_panel_id": "1", "image_verified": True},
    )
    weak = compute_confidence_profile(
        raw_confidence=0.9,
        species="Unuma echinatus",
        caption="",
        panel_path=None,
        panel_id="1",
        meta={},
    )
    assert strong["confidence_calibrated"] <= strong["confidence_raw"] + 1e-9
    assert weak["confidence_calibrated"] <= weak["confidence_raw"] + 1e-9
    assert strong["confidence_calibrated"] > weak["confidence_calibrated"]
    assert strong["confidence_calibrated"] == pytest.approx(0.9, abs=1e-6)
    comps = strong["confidence_components"]
    assert comps["species_in_caption"] is True
    assert comps["panel_label_match"] is True
    assert comps["panel_association_confidence"] == 1.0
    assert "formula" in comps


def test_species_in_caption_ignores_qualifiers_and_authors():
    assert species_in_caption("Unuma echinatus", "Fig. 1. Unuma echinatus Haeckel, 1887.") is True
    assert species_in_caption("Unuma sp. cf. U. echinatus", "U. echinatus in Bed 3") is True
    assert species_in_caption("Unuma echinatus", "Fig. 1. Other species.") is False
    assert species_in_caption("Unuma echinatus", "") is None


def test_panel_label_evidence_normalizes_zero_padding_and_prefixes():
    assert panel_label_evidence({"printed_panel_id": "01", "panel_id": "1"}) is True
    assert panel_label_evidence({"printed_panel_id": "A", "caption_panel_id": "a"}) is True
    assert panel_label_evidence({"printed_panel_id": "2", "panel_id": "1"}) is False
    assert panel_label_evidence({}) is None
    assert panel_label_evidence({"association_method": "printed_number_ocr_readback"}) is True


# ---------------------------------------------------------------------------
# converters: PanelRecord / FigureRecord / RunOutput
# ---------------------------------------------------------------------------


def test_panel_record_carries_tier_confidence_profile_and_taxon_group():
    m = _match(
        metadata={
            "printed_panel_id": "1",
            "caption_panel_id": "1",
            "association_method": "printed_number_ocr_readback",
            "image_verified": True,
            "review_tier": "association_pending",
            "review_reasons": ["missing_printed_panel_id"],
            "needs_review": True,
        }
    )
    rec = panel_record_from_match(m)
    assert rec.review_tier == "association_pending"
    assert rec.metadata.review_tier == "association_pending"
    assert rec.confidence == 0.8
    assert rec.confidence_raw == 0.8
    assert rec.confidence_calibrated is not None
    assert rec.confidence_calibrated <= rec.confidence_raw
    assert rec.confidence_components and rec.confidence_components["species_in_caption"] is True
    assert rec.species_confidence == 0.8
    assert rec.panel_association_confidence == 1.0
    assert rec.caption_confidence == 1.0
    assert rec.taxon_group == RADIOLARIA_GROUP
    dumped = rec.model_dump()
    for key in (
        "review_tier",
        "confidence_raw",
        "confidence_calibrated",
        "confidence_components",
        "taxon_group",
    ):
        assert key in dumped


def test_panel_record_recomputes_tier_when_metadata_missing_it():
    m = _match(
        metadata={
            "needs_review": True,
            "review_reasons": ["low_confidence"],
        }
    )
    rec = panel_record_from_match(m)
    assert rec.review_tier == "species_review"
    assert rec.metadata.review_tier == "species_review"


def test_figure_record_aggregates_review_across_all_panels():
    clean = _match(
        panel_id="1",
        confidence=0.9,
        metadata={"review_tier": "trusted", "needs_review": False},
    )
    flagged = _match(
        panel_id="2",
        confidence=0.5,
        metadata={
            "review_tier": "species_review",
            "needs_review": True,
            "review_reasons": ["low_confidence"],
        },
    )
    figs = figure_records_from_matches([clean, flagged])
    assert len(figs) == 1
    fig = figs[0]
    assert fig["needs_review"] is True
    assert fig["review_reasons"] == ["low_confidence"]
    assert fig["review_tier"] == "species_review"

    trusted_only = figure_records_from_matches(
        [_match(panel_id="1", metadata={"review_tier": "trusted", "needs_review": False})]
    )
    assert trusted_only[0]["review_tier"] == "trusted"


def test_companion_taxon_group_helpers():
    assert is_companion_taxon("Mockina monoterebriata") is True
    assert taxon_group_for_species("Mockina monoterebriata") == "Conodonta"
    assert taxon_group_for_species("Globotruncana sp.") == "Foraminifera"
    assert taxon_group_for_species("Bairdia sp.") == "Ostracoda"
    assert taxon_group_for_species("Unuma echinatus") == RADIOLARIA_GROUP
    assert taxon_group_for_species("Anything", {"taxon_group": "foraminifer"}) == "Foraminifera"


def test_run_output_splits_companion_taxa_and_validates_audit(tmp_path):
    panel = _match(
        metadata={
            "printed_panel_id": "1",
            "caption_panel_id": "1",
            "image_verified": True,
            "review_tier": "trusted",
            "needs_review": False,
        }
    )
    companion = _match(
        panel_id="2",
        species="Mockina monoterebriata",
        confidence=0.8,
        caption_text="Fig. 1. Mockina monoterebriata.",
        metadata={
            "review_tier": "species_review",
            "needs_review": True,
            "review_reasons": ["non_radiolarian_taxon:Conodonta"],
            "taxon_group": "Conodonta",
        },
    )
    prov = {
        "pipeline_version": "1.1.0",
        "schema_version": "1.0",
        "git_commit": "abc",
        "git_dirty": False,
        "config_snapshot": {},
        "input_sha256": {},
        "timestamp_utc": "2026-12-20T00:00:00Z",
        "host": "test",
        "python_version": "3.11",
    }
    doc = run_output_from_provenance(prov, [panel, companion])
    assert [t["normalized_name"] for t in doc["taxa"]] == ["Unuma echinatus"]
    assert len(doc["companion_taxa"]) == 1
    assert doc["companion_taxa"][0]["taxon_group"] == "Conodonta"
    assert doc["companion_taxa"][0]["normalized_name"] == "Mockina monoterebriata"

    # RunOutput schema accepts the companion_taxa field (extra keys forbidden).
    from rlpe.schema_models import RunOutput

    RunOutput.model_validate(doc)

    # audit script must report the clean package.
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_export_consistency.py"
    spec = importlib.util.spec_from_file_location("audit_export_consistency", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.audit_run_output(doc)
    assert report["ok"], report["violations"]
    assert report["violation_count"] == 0
    assert report["n_companion_taxa"] == 1

    out_path = tmp_path / "run_output.json"
    out_path.write_text(json.dumps(doc), encoding="utf-8")
    assert mod.main(["--run-output", str(out_path)]) == 0

    # A deliberately broken document must fail with violations.
    bad = json.loads(json.dumps(doc))
    bad["taxa"].append(
        {"taxon_id": "x", "normalized_name": "Mockina sp.", "taxon_group": "Conodonta"}
    )
    bad["panels"][0]["review_tier"] = "bogus"
    bad["panels"][0]["confidence_calibrated"] = 0.99
    bad["panels"][0]["confidence_raw"] = 0.5
    bad_report = mod.audit_run_output(bad)
    assert bad_report["ok"] is False
    assert any("taxa: companion taxon" in v for v in bad_report["violations"])
    assert any("invalid/missing review_tier" in v for v in bad_report["violations"])
    assert any("exceeds confidence_raw" in v for v in bad_report["violations"])
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    assert mod.main(["--run-output", str(bad_path)]) == 1
    assert mod.main(["--run-output", str(bad_path), "--no-fail"]) == 0


def test_xlsx_panel_row_length_matches_headers_and_exposes_new_columns():
    from rlpe.exporters.xlsx import _PANEL_HEADERS, _row_for_panel

    panel = panel_record_from_match(
        _match(
            metadata={
                "printed_panel_id": "1",
                "caption_panel_id": "1",
                "review_tier": "trusted",
                "needs_review": False,
            }
        )
    ).model_dump()
    row = _row_for_panel(panel)
    assert len(row) == len(_PANEL_HEADERS)
    assert row[_PANEL_HEADERS.index("Review Tier")] == "trusted"
    assert row[_PANEL_HEADERS.index("Taxon Group")] == "Radiolaria"
    assert row[_PANEL_HEADERS.index("Confidence Calibrated")] != ""


def test_finalize_row_tier_helper_reads_calibrated_profile():
    row = {
        "species": "Unuma echinatus",
        "panel_path": "a.png",
        "confidence": 0.9,
        "caption_text": "Unuma echinatus",
        "metadata": {
            "needs_review": True,
            "review_reasons": ["missing_printed_panel_id"],
            "confidence_calibrated": 0.9,
            "confidence_components": {
                "species_in_caption": True,
                "panel_label_match": True,
            },
        },
    }
    assert compute_review_tier_for_row(row) == "trusted"
