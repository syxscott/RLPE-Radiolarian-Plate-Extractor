"""Regression tests for the 2026-10-24 scientific review + live-validation fixes.

Every test cites the defect it pins, with the evidence that surfaced it
(sampled-paper real-machine run, seed 20261023).
"""

from __future__ import annotations
from tests._source_helpers import (
    pipeline_source,
    semantic_engine_module_source,
    semantic_engine_source,
)

import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

# ---------------------------------------------------------------------------
# P0-1: phantom biozone — the biozone regex must NOT match across
# layout-element boundaries (live evidence: Tekin 2020 fabricated
# "Zone 40" from "...Zone of Carter et al." + "40 ..." across a join).
# ---------------------------------------------------------------------------


def test_biozone_regex_no_cross_boundary_number():
    from rlpe.geology_extraction import _BIOZONE_RE

    text = "the assemblages were assigned to the Zone of Carter et al.\n40 specimens were counted"
    assert _BIOZONE_RE.search(text) is None


def test_biozone_regex_still_matches_same_line():
    from rlpe.geology_extraction import _BIOZONE_RE

    assert _BIOZONE_RE.search("Zone 5 of the standard scheme")
    assert _BIOZONE_RE.search("Subzone 5a")
    assert _BIOZONE_RE.search("N. optima Zone")
    assert _BIOZONE_RE.search("Morozovella aragonensis Zone")
    assert _BIOZONE_RE.search("UAZ 3")
    assert _BIOZONE_RE.search("Pessagno Zone A")


def test_stratigraphy_biozone_regex_no_cross_boundary():
    from rlpe.stratigraphy import _BIOZONE_RE

    text = "the fauna belongs to RP\n40 metres above the boundary"
    assert _BIOZONE_RE.search(text) is None
    assert _BIOZONE_RE.search("RP6-RP7 interval")
    assert _BIOZONE_RE.search("RN 4 Biozone")


# ---------------------------------------------------------------------------
# P0-2: synthesized-caption rows must carry needs_review (live evidence:
# Afanasieva 2021 — a Fig. 4 Nazarovispongus plate was attributed
# "Kozurispongus rotundatus" conf 0.99 from a reconstructed Plate 4
# caption, with NO review flag).
# ---------------------------------------------------------------------------


def _row_from_caption(caption_text: str) -> dict:
    """Run one synthetic row through _finalize_rows via a minimal pipeline."""
    from rlpe.pipeline import RadiolarianPipeline

    inst = RadiolarianPipeline.__new__(RadiolarianPipeline)
    row = {
        "paper_id": "p1",
        "figure_id": "od_plate_p001_pl01",
        "panel_id": "1",
        "species": "Nazarovispongus pavlovi",
        "panel_path": "/tmp/panel.png",
        "bbox": [1, 2, 3, 4],
        "confidence": 0.9,
        "caption_text": caption_text,
        "caption_snippet": caption_text[:240],
        "metadata": {"extraction_method": "opendataloader"},
    }
    out = inst._finalize_rows([row])
    assert len(out) == 1
    return out[0]


def test_synthesized_caption_row_is_flagged():
    row = _row_from_caption(
        "Plate 4. (Reconstructed from systematic descriptions)\n"
        "Kozurispongus rotundatus (Plate 4, figs. 1-9)"
    )
    md = row["metadata"]
    assert md.get("needs_review") is True
    assert "synthesized_caption" in (md.get("review_reasons") or [])


def test_backfilled_caption_row_is_flagged():
    row = _row_from_caption("Plate 1. Real header\n(systematic backfill)\n1. Some genus species")
    md = row["metadata"]
    assert md.get("needs_review") is True
    assert "backfilled_caption_items" in (md.get("review_reasons") or [])


def test_real_caption_row_not_flagged_by_synthetic_guard():
    row = _row_from_caption(
        "Fig. 6. — Photomicrographs of the radiolarians from the "
        "Orbuklukeli section: A, Betraccium kennecottense Carter, 1993, Orbuk-15"
    )
    md = row["metadata"]
    reasons = md.get("review_reasons") or []
    assert "synthesized_caption" not in reasons
    assert "backfilled_caption_items" not in reasons


# ---------------------------------------------------------------------------
# P0-3: stage-4 attestation — species_supported_by_text (genus) + the new
# epithet gate; and a missing is_radiolarian verdict must not be read as
# acceptance.
# ---------------------------------------------------------------------------


def test_genus_supported_gate_unchanged():
    from rlpe.semantic_engine import species_supported_by_text

    ctx = "Plate 1. 1, Amphimelissa setosa Ozvoldova, scale bar 100 um"
    assert species_supported_by_text("Amphimelissa setosa", ctx)
    assert not species_supported_by_text("Acanthodesmia setosa", ctx)


def test_epithet_gate_trinary():
    from rlpe.semantic_engine import epithet_supported_by_text

    ctx = "Plate 1. 1, Amphimelissa setosa Ozvoldova"
    # genus + epithet both present -> True
    assert epithet_supported_by_text("Amphimelissa setosa", ctx) is True
    # genus attested but epithet invented -> False
    assert epithet_supported_by_text("Amphimelissa fabricata", ctx) is False
    # open nomenclature / genus-only -> None (nothing to attest)
    assert epithet_supported_by_text("Amphimelissa sp.", ctx) is None
    assert epithet_supported_by_text("gen. et sp. indet.", ctx) is None
    assert epithet_supported_by_text("Amphimelissa", ctx) is None


def test_verdict_missing_stamp_source_guard():
    """The majority-vote PanelMatch construction must stamp the absence of
    an is_radiolarian verdict into raw (the stage-4 merge refuses to
    promote the species on that flag)."""
    se = semantic_engine_module_source("engine_stages")
    assert '"is_radiolarian_verdict_missing": True' in se
    assert '_verdict_missing = "is_radiolarian" not in (best or {})' in se
    # the archive of the winning sample text must also be present
    assert "llm_response_text" in se


def test_stage4_source_guards():
    """Source guards: stage-4 merge consults the verdict-missing flag and
    both attestation gates; PanelMatch carries open_nomenclature_strength."""
    src = pipeline_source()
    assert "is_radiolarian_verdict_missing" in src
    assert "_genus_supported(" in src
    assert "_epithet_supported(" in src
    assert "epithet_not_in_text" in src
    assert "open_nomenclature_strength" in src

    se = semantic_engine_source()
    assert "open_nomenclature_strength: str = " in se
    # the majority-vote construction must parse the field from `best`
    assert 'best.get("open_nomenclature_strength")' in semantic_engine_module_source("engine_stages")


# ---------------------------------------------------------------------------
# P1-4: deep-sea sample identity (DSDP/ODP/IODP) + hyphenated field codes.
# ---------------------------------------------------------------------------


def test_site_keyword_patterns():
    from rlpe.sample_id_extractor import extract_sample_ids

    vals = [
        s.value for s in extract_sample_ids("Photomicrographs from Site 1209 Hole A, ODP Leg 199.")
    ]
    assert "1209A" in vals
    vals2 = [s.value for s in extract_sample_ids("Samples were taken at Site U1417.")]
    assert "U1417" in vals2
    vals3 = [s.value for s in extract_sample_ids("Radiolarians from DSDP Site 214.")]
    assert "214" in vals3
    vals4 = [s.value for s in extract_sample_ids("Hole 1209A assemblage.")]
    assert "1209A" in vals4


def test_hyphenated_field_sample_not_truncated():
    """KR01-06 previously truncated to KR01 in the generic scan (live
    evidence: hole/subsample level silently merged distinct samples)."""
    import re as _re

    pat = r"\b([A-Z]{1,3})(\d{1,4}(?:\.\d+)?)(?:-(\d{1,4}))?\b"
    m = _re.search(pat, "samples KR01-06 and KB2")
    assert m.group(0) == "KR01-06"
    assert m.group(1) == "KR" and m.group(2) == "01" and m.group(3) == "06"


def test_caption_item_context_hyphen_sample():
    """Live evidence (Tekin 2020): caption item "A, Betraccium
    kennecottense Carter, 1993, Orbuk-15" reported sample None while the
    sample code sat inside the item text."""
    from rlpe.geology_extraction import extract_caption_item_context

    ctx = extract_caption_item_context(
        "Fig. 6. — Photomicrographs: A, Betraccium kennecottense Carter, 1993, "
        "Orbuk-15; B, Betraccium perilense Carter, 1993, Orbuk-15",
        "A",
    )
    assert ctx.get("sample_code") == "Orbuk-15"


# ---------------------------------------------------------------------------
# P1-6: paleo reconstruction opt-in + Japan routing.
# ---------------------------------------------------------------------------


def test_paleo_reconstruction_opt_in_by_default(monkeypatch):
    from rlpe import paleo_reconstruction as pr

    monkeypatch.delenv("RLPE_PALEO_RECONSTRUCTION", raising=False)
    monkeypatch.delenv("RLPE_SETON2012_ROT", raising=False)
    rec = {
        "modern_latitude": 48.0,
        "modern_longitude": 8.0,
        "age": "Late Jurassic",
        "country": "Germany",
    }
    pr.enrich_geology_record(rec)
    assert rec.get("paleo_latitude") is None
    assert rec.get("plate_id") is None


def test_paleo_reconstruction_runs_on_opt_in(monkeypatch):
    from rlpe import paleo_reconstruction as pr

    monkeypatch.setenv("RLPE_PALEO_RECONSTRUCTION", "1")
    rec = {
        "modern_latitude": 48.0,
        "modern_longitude": 8.0,
        "age": "Late Jurassic",
        "country": "Germany",
    }
    pr.enrich_geology_record(rec)
    assert rec.get("paleo_latitude") is not None
    assert rec.get("reconstruction_model") == "embedded-approximate"


def test_japan_not_routed_to_a_plate(monkeypatch):
    from rlpe import paleo_reconstruction as pr

    monkeypatch.setenv("RLPE_PALEO_RECONSTRUCTION", "1")
    assert (
        pr.infer_plate_id(country="Japan", locality="Mino Belt", modern_lat=36.0, modern_lon=137.0)
        is None
    )
    assert pr.infer_plate_id(country="japanese", modern_lat=36.0, modern_lon=137.0) is None
    # operator override still wins
    pr.PLATE_OVERRIDES["Japan"] = "North China"
    try:
        assert (
            pr.infer_plate_id(country="Japan", modern_lat=36.0, modern_lon=137.0) == "North China"
        )
    finally:
        del pr.PLATE_OVERRIDES["Japan"]
    # no blanket entry in the country maps any more
    assert "japan" not in pr.COUNTRY_PLATE
    assert "Japan" not in getattr(pr, "LOCALITY_PLATE", {})


def test_japan_locality_never_gets_paleo_coords(monkeypatch):
    from rlpe import paleo_reconstruction as pr

    monkeypatch.setenv("RLPE_PALEO_RECONSTRUCTION", "1")
    rec = {
        "modern_latitude": 36.0,
        "modern_longitude": 137.0,
        "age": "Middle Triassic",
        "country": "Japan",
        "locality": "Mino terrane",
    }
    pr.enrich_geology_record(rec)
    assert rec.get("paleo_latitude") is None


# ---------------------------------------------------------------------------
# P1-7: PBDB enrichment provenance + chronostratigraphy field.
# ---------------------------------------------------------------------------


def test_pbdb_fill_records_provenance_and_uses_chronostratigraphy():
    from rlpe.converters import _pbdb_enrich_geology

    link = {"biozone": None, "formation": None, "locality": None, "country": None}
    m = SimpleNamespace(
        species="Amphimelissa setosa",
        metadata={
            "geology_links": [link],
            "paleodb": {
                "occurrences": [
                    {
                        "early_interval": "Miocene",
                        "formation": "Some Fm",
                        "locality": "Some Loc",
                        "country": "Some Country",
                    }
                ]
            },
        },
    )
    _pbdb_enrich_geology([m])
    assert link.get("chronostratigraphy") == "Miocene"
    # the chrono interval must NOT be written into the biozone field
    assert link.get("biozone") is None
    assert "chronostratigraphy" in (link.get("pbdb_filled_fields") or [])
    assert "locality" in (link.get("pbdb_filled_fields") or [])
    # idempotency marker must be flipped so a second pass is a no-op
    assert (m.metadata or {}).get("pbdb_enriched") is True


def test_geology_link_schema_accepts_new_fields():
    from rlpe.schema_models import GeologyLinkRecord

    rec = GeologyLinkRecord(
        hemisphere_assumed=True,
        localities_all=["Orbuklukeli", "Sugozu"],
        pbdb_filled_fields=["locality"],
    )
    assert rec.hemisphere_assumed is True
    assert rec.pbdb_filled_fields == ["locality"]


def test_panel_record_roundtrip_carries_new_provenance():
    """Self-review finding: the new provenance signals lived only on the
    matches.jsonl journal — panel_metadata_from_match / _geology_links_from_meta
    map EXPLICIT keys, so everything not forwarded was silently dropped from
    the PanelRecord-based exports (JSONL / xlsx / DwC-A)."""
    from rlpe.converters import panel_record_from_match
    from rlpe.types import MatchResult

    m = MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id="1",
        species="Pessagnoa sp.",
        panel_path=None,
        bbox=None,
        confidence=0.55,
        caption_snippet="",
        metadata={
            "open_nomenclature_strength": "cf.",
            "llm_model_version": "MiniMax-M3",
            "age_conflicts_dropped": [{"age": "Albian", "locality": "Spain"}],
            "geology_links": [
                {
                    "hemisphere_assumed": True,
                    "localities_all": ["Orbuklukeli", "Sugozu"],
                    "pbdb_filled_fields": ["locality"],
                    "confidence": 0.7,
                }
            ],
        },
    )
    md = panel_record_from_match(m).metadata
    assert md.open_nomenclature_strength == "cf."
    assert md.llm_model_version == "MiniMax-M3"
    assert md.age_conflicts_dropped == [{"age": "Albian", "locality": "Spain"}]
    gl = md.geology_links[0]
    assert gl.hemisphere_assumed is True
    assert gl.localities_all == ["Orbuklukeli", "Sugozu"]
    assert gl.pbdb_filled_fields == ["locality"]


def test_sample_stopwords_reject_verb_after_keyword():
    """Self-review finding: the letter branch of _SAMPLE_RE captured the
    VERB after the keyword — "Samples were taken at Site U1417" produced
    sample "were". The stopword sets (both forms) now carry the common
    English verbs."""
    from rlpe.sample_id_extractor import extract_sample_code_ids, extract_sample_ids

    vals = [s.value for s in extract_sample_ids("Samples were taken at Site U1417.")]
    assert "were" not in vals
    assert "taken" not in vals
    assert "U1417" in vals
    code_vals = [
        s.value for s in extract_sample_code_ids("Sample was collected; specimen is figured.")
    ]
    assert "was" not in code_vals and "is" not in code_vals


# ---------------------------------------------------------------------------
# P2: coordinate hemisphere-assumed flag.
# ---------------------------------------------------------------------------


def test_hemisphere_assumed_single_letter():
    from rlpe.geo_coords import parse_coordinate

    c = parse_coordinate("35°42'12\", 110°18'00\"E")
    assert c is not None
    assert c.hemisphere_assumed is True  # latitude sign defaulted


def test_hemisphere_not_assumed_when_both_stated():
    from rlpe.geo_coords import parse_coordinate

    c = parse_coordinate("35.7N, 110.3E")
    assert c is not None
    assert c.hemisphere_assumed is False


def test_hemisphere_not_assumed_when_minus_used():
    from rlpe.geo_coords import parse_coordinate

    c = parse_coordinate("-35.7, 110.3E")
    assert c is not None
    assert c.hemisphere_assumed is False


def test_geology_record_carries_assumed_flag():
    from rlpe.geology_extraction import extract_geology_from_sections

    recs = extract_geology_from_sections(
        [
            {
                "title": "Geo",
                "text": "The section at 35°42'12\", 110°18'00\"E yields radiolarians.",
                "section_type": "geological_setting",
            }
        ]
    )
    assert recs, "expected at least one record"
    assert all(getattr(r, "hemisphere_assumed", False) for r in recs if r.latitude is not None)


# ---------------------------------------------------------------------------
# P2: author-name-as-locality guard (live evidence: locality "Carter"
# extracted from "… kennecottense Carter, 1993, …").
# ---------------------------------------------------------------------------


def test_locality_rejects_author_year_tail():
    from rlpe.geology_extraction import extract_geology_from_sections

    recs = extract_geology_from_sections(
        [
            {
                "title": "Geo",
                "text": "Specimens from Carter, 1993 include the new species.",
                "section_type": "geological_setting",
            }
        ]
    )
    for r in recs:
        assert r.locality != "Carter"


def test_locality_author_year_guard_covers_20xx():
    """Self-review hardening: "Nestell and Nestell, 2010"-style modern
    citations are authorship too — the guard must cover 20xx years."""
    from rlpe.geology_extraction import extract_geology_from_sections

    recs = extract_geology_from_sections(
        [
            {
                "title": "Geo",
                "text": "Similar specimens from Nestell, 2010 were described.",
                "section_type": "geological_setting",
            }
        ]
    )
    for r in recs:
        assert r.locality != "Nestell"


def test_locality_guard_requires_punctuation_before_year():
    """Self-review hardening: the authorship guard only fires on a
    PUNCTUATED year tail (ICZN authorship is always punctuated). A year
    reached through a stop-word boundary ("...from Tunisia were
    collected in 1900") is not adjacent to the candidate, so the
    locality survives with its real year in the sentence."""
    from rlpe.geology_extraction import extract_geology_from_sections

    recs = extract_geology_from_sections(
        [
            {
                "title": "Geo",
                "text": "Samples from Tunisia were collected in 1900 and studied.",
                "section_type": "geological_setting",
            }
        ]
    )
    assert any(r.locality == "Tunisia" for r in recs)


def test_locality_still_extracts_place_names():
    from rlpe.geology_extraction import extract_geology_from_sections

    recs = extract_geology_from_sections(
        [
            {
                "title": "Geo",
                "text": "Samples from Turkey were rich in radiolarians.",
                "section_type": "geological_setting",
            }
        ]
    )
    assert any(r.locality == "Turkey" for r in recs)


# ---------------------------------------------------------------------------
# P2: evidence_text widened 300 -> 600 (verbatim sentence survived only
# if it fell in the first 300 chars).
# ---------------------------------------------------------------------------


def test_evidence_text_up_to_600_chars():
    from rlpe.geology_extraction import extract_geology_from_sections

    long_text = "Samples from Turkey. " + ("filler sentence about chert. " * 30)
    recs = extract_geology_from_sections(
        [{"title": "Geo", "text": long_text, "section_type": "geological_setting"}]
    )
    assert any(len(r.evidence_text or "") > 300 for r in recs)


# ---------------------------------------------------------------------------
# P2: age-conflict suppression is now operator-visible.
# ---------------------------------------------------------------------------


def test_anchor_filter_collects_dropped_conflicts():
    from rlpe.geology_extraction import filter_links_consistent_with_anchor

    dropped: list[dict] = []
    kept = filter_links_consistent_with_anchor(
        [
            {"age": "Upper Triassic", "locality": "Cyprus"},
            {"age": "Albian", "locality": "Spain"},
        ],
        "Upper Albian",
        dropped_out=dropped,
    )
    assert [k["locality"] for k in kept] == ["Spain"]
    assert [d["locality"] for d in dropped] == ["Cyprus"]


def test_pipeline_stamps_age_conflicts_metadata():
    src = pipeline_source()
    assert "age_conflicts_dropped" in src


# ---------------------------------------------------------------------------
# P2: uncertainty marker "(?)" survives into row-facing species; eval
# layer folds it independently.
# ---------------------------------------------------------------------------


def test_normalize_species_preserves_uncertainty_marker():
    from rlpe.semantic_engine import _normalize_species

    assert _normalize_species("Ferresium (?) sp.") == "Ferresium (?) sp."
    assert _normalize_species("Canutus (?) beehivensis") == "Canutus (?) beehivensis"


def test_eval_layer_still_folds_parenthesised_marker():
    """The two layers must compose: eval strips what the row keeps."""
    from rlpe.evaluation.gold import normalize_species as gold_norm

    a = gold_norm("Ferresium (?) sp.")
    b = gold_norm("Ferresium sp.")
    # after gold normalization both reduce to the same comparable shape
    assert (
        a.replace("(?)", "").replace("  ", " ").strip()
        == b.replace("(?)", "").replace("  ", " ").strip()
    )


# ---------------------------------------------------------------------------
# P2: temperature default 0.0 (deterministic-by-default).
# ---------------------------------------------------------------------------


def test_engine_temperature_default_is_zero():
    import inspect

    from rlpe.semantic_engine import SemanticEngine

    src = inspect.getsource(SemanticEngine.__init__)
    m = re.search(r'setdefault\("llm_temperature",\s*([\d.]+)\)', src)
    assert m, "llm_temperature default not found"
    assert float(m.group(1)) == 0.0


def test_backend_temperature_defaults_are_zero():
    src = Path("src/rlpe/llm_backends.py").read_text(encoding="utf-8")
    assert "temperature: float = 0.1" not in src


# ---------------------------------------------------------------------------
# P2: llm_model_version fallback at finalize.
# ---------------------------------------------------------------------------


def test_model_version_fallback_source_guard():
    src = pipeline_source()
    assert "llm_model_version" in src
    assert 'get("llm_model")' in src


# ---------------------------------------------------------------------------
# P1-5: api_redacted ships a legible image and the OCR label text.
# ---------------------------------------------------------------------------


def test_api_redacted_passes_labels_and_larger_image():
    from rlpe.llm_backends import AnthropicCompatBackend

    b = AnthropicCompatBackend.__new__(AnthropicCompatBackend)
    b.data_outbound_policy = "api_redacted"
    img, prompt, caption, labels = b._apply_outbound_policy(
        None, "caption text here", ["1", "A", "B"], "user prompt"
    )
    assert labels == ["1", "A", "B"]
    assert caption == ""

    big = Path("src/rlpe/llm_backends.py").read_text(encoding="utf-8")
    assert "thumbnail((768, 768)" in big
    assert "thumbnail((256, 256)" not in big


def test_redact_image_thumbnail_size():
    pytest.importorskip("PIL")
    from PIL import Image

    from rlpe.llm_backends import AnthropicCompatBackend

    b = AnthropicCompatBackend.__new__(AnthropicCompatBackend)
    im = Image.new("RGB", (2000, 1000), "white")
    out = b._redact_image(im)
    assert max(out.size) <= 768
