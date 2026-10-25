"""Round-6 audit P1 fixes (2026-10-25) — regression tests.

One test class per fix; see CHANGELOG [Unreleased 30] for the finding
each one pins. Shared by the data-source fix round ([Unreleased 29]):
the PBDB/GBDB fixes live in their own test modules.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# ============================================================================
# Fix 1 — Lower Cretaceous must contain the Berriasian (stratigraphy table)
# ============================================================================


class TestLowerCretaceousContainsBerriasian:
    def test_lower_cretaceous_bounds(self):
        from rlpe.stratigraphy import classify_age_string

        cls = classify_age_string("Lower Cretaceous")
        assert cls is not None and cls.confidence > 0
        assert cls.ma_top == 100.5
        assert cls.ma_base == 145.0  # was 139.8 — excluded the Berriasian

    def test_series_bounds_contain_their_stages(self):
        from rlpe.stratigraphy import classify_age_string

        for series, stage in (
            ("Lower Cretaceous", "Berriasian"),
            ("Lower Cretaceous", "Valanginian"),
            ("Lower Cretaceous", "Albian"),
            ("Upper Cretaceous", "Maastrichtian"),
            ("Lower Cretaceous", "Aptian"),
        ):
            ser = classify_age_string(series)
            stg = classify_age_string(stage)
            assert ser is not None and stg is not None, (series, stage)
            assert ser.ma_base >= stg.ma_base - 1e-9, (series, stage)
            assert ser.ma_top <= stg.ma_top + 1e-9, (series, stage)

    def test_chinese_alias_lower_cretaceous(self):
        from rlpe.stratigraphy import classify_age_string

        cls = classify_age_string("下白垩统")
        assert cls is not None
        assert cls.ma_base == 145.0


# ============================================================================
# Fix 4 — Japan must not rotate onto North China via the coord bucket
# ============================================================================


class TestJapanCoordinateBucket:
    def test_japan_coords_return_none_plate(self):
        from rlpe.paleo_reconstruction import infer_plate_id

        # Coordinate-only record (no country field) — Mino/Chichibu
        # belt style. Previously fell into the "North China" bucket.
        assert infer_plate_id(modern_lat=35.7, modern_lon=139.7) is None
        assert infer_plate_id(modern_lat=43.0, modern_lon=143.0) is None  # Hokkaido
        assert infer_plate_id(modern_lat=33.5, modern_lon=130.5) is None  # Kyushu east

    def test_korea_and_north_china_unaffected(self):
        from rlpe.paleo_reconstruction import infer_plate_id

        # Seoul (37.5, 127.0) is outside the Japan range (lon < 130).
        seoul = infer_plate_id(modern_lat=37.5, modern_lon=127.0)
        assert seoul is not None
        # Beijing stays North China.
        assert infer_plate_id(modern_lat=39.9, modern_lon=116.4) == "North China"

    def test_reconstruct_infers_plate_when_none(self):
        from rlpe.paleo_reconstruction import reconstruct_paleo_position

        # Docstring contract: plate_id=None infers from coords. Beijing
        # at 150 Ma must reconstruct onto North China (not (None, None)).
        lat, lon = reconstruct_paleo_position(39.9, 116.4, 150.0, plate_id=None)
        assert lat is not None and lon is not None
        # Japan coords: inference yields no plate → (None, None).
        assert reconstruct_paleo_position(35.7, 139.7, 150.0, plate_id=None) == (None, None)


# ============================================================================
# Fix 5 — per-age chronostratigraphy (no more shared ages[0] values)
# ============================================================================


class TestPerAgeChronostratigraphy:
    @staticmethod
    def _records(text: str):
        from rlpe.geology_extraction import extract_geology_from_sections

        return extract_geology_from_sections(
            [{"title": "Section 1", "text": text, "section_type": "section"}]
        )

    def test_each_age_gets_its_own_chrono_and_ma(self):
        # "Triassic and Jurassic" previously emitted age='Jurassic' +
        # chronostratigraphy='Triassic' + ma 201.4–251.9 (shared from
        # the FIRST mention) — internally contradictory, unflagged.
        recs = self._records(
            "Radiolarians of the Triassic and Jurassic periods were "
            "collected at the Liujiang section."
        )
        by_age = {r.age: r for r in recs}
        tri = by_age.get("Triassic")
        jur = by_age.get("Jurassic")
        assert tri is not None and jur is not None
        assert tri.chronostratigraphy == "Triassic"
        assert jur.chronostratigraphy == "Jurassic"
        # Jurassic Ma window must lie INSIDE the Jurassic range,
        # not the Triassic one (201.4–251.9).
        assert jur.ma_top is not None and jur.ma_top <= 201.4 + 1e-9
        assert jur.ma_base is not None and jur.ma_base <= 201.4 + 1e-9
        assert tri.ma_base is not None and tri.ma_base >= 201.4 - 1e-9

    def test_single_age_record_unchanged(self):
        recs = self._records(
            "Radiolarians were collected from the Permian Dalong Formation at the Liujiang section."
        )
        assert recs
        permian = [r for r in recs if r.age == "Permian"]
        assert permian
        assert permian[0].chronostratigraphy == "Permian"


# ============================================================================
# Fix 6 — running-header "caption" must not shadow the real plate caption
# ============================================================================


class TestRunningHeaderDoesNotShadowPlate:
    def test_header_before_real_caption_keeps_real_caption(self):
        from rlpe.opendataloader_extractor import _find_plate_captions

        kids = [
            # Page 3 running header (afanasieva2020c shape) — precedes
            # the real caption in document order and previously claimed
            # plate 4 before the dedup, then got filtered at the end:
            # the plate lost its caption entirely.
            {
                "type": "heading",
                "page number": 3,
                "content": "Plate 4 10 PALEONTOLOGICAL JOURNAL Vol. 54 No. 12 2020",
            },
            # Page 5: the genuine plate caption.
            {
                "type": "caption",
                "page number": 5,
                "content": (
                    "Plate 4, figs 1-6. "
                    "1. Albaillella scalprata Holdsworth & Jones. "
                    "2. Follicucullus monacanthus Ishiga. "
                    "3. Pseudoalbaillella longtanensis Sheng & Wang."
                ),
            },
        ]
        found = _find_plate_captions(kids, cross_page=False)
        plate4 = [f for f in found if f["plate_number"] == 4]
        assert len(plate4) == 1, f"expected exactly one plate-4 caption, got {plate4}"
        assert "Albaillella" in plate4[0]["content"]

    def test_clean_header_only_paper_yields_nothing(self):
        from rlpe.opendataloader_extractor import _find_plate_captions

        kids = [
            {
                "type": "heading",
                "page number": 3,
                "content": "Plate 4 10 PALEONTOLOGICAL JOURNAL Vol. 54 No. 12 2020",
            },
        ]
        found = _find_plate_captions(kids, cross_page=False)
        assert not [f for f in found if f["plate_number"] == 4]


# ============================================================================
# Fix 7 — hallucination filters must honour the sub-figure base-alias rescue
# ============================================================================


class TestBaseAliasInHallucinationFilters:
    def test_base_alias_helper_adds_bare_base(self):
        from types import SimpleNamespace

        from rlpe.association import _add_label_base_aliases

        lookup: dict = {}
        cp = SimpleNamespace(species="Hexalonche perforata", labels=["14b"])
        _add_label_base_aliases(cp, lookup)
        assert lookup.get("14") == "Hexalonche perforata"
        # Bare numeric labels gain nothing (no letter-suffixed sibling).
        lookup2: dict = {}
        cp2 = SimpleNamespace(species="X y", labels=["3"])
        _add_label_base_aliases(cp2, lookup2)
        assert lookup2 == {}

    def test_all_pair_lookup_builds_apply_alias(self):
        src = (Path(__file__).resolve().parents[1] / "src/rlpe/pipeline.py").read_text(
            encoding="utf-8"
        )
        n = src.count("_alias_bases(cp, pair_lookup)")
        assert n >= 4, (
            f"expected >=4 alias applications (classical filter + 3 hybrid "
            f"pair_lookup builds), found {n}"
        )


# ============================================================================
# Fix 8 — _merge_resume_rows: stub blocks never erase real blocks
# ============================================================================


class TestMergeResumeStubGuard:
    @staticmethod
    def _pipeline(tmp_path, prior, journal):
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
        pipe.config = PipelineConfig(
            pdf_dir=str(tmp_path),
            work_dir=str(tmp_path),
            extra={"resume": True},
        )
        (tmp_path / "manifests").mkdir(exist_ok=True)
        manifest = tmp_path / "manifests" / "prior.jsonl"
        manifest.write_text(
            "\n".join(__import__("json").dumps(r) for r in prior) + ("\n" if prior else ""),
            encoding="utf-8",
        )
        journal_path = tmp_path / "manifests" / "matches.jsonl"
        journal_path.write_text(
            "\n".join(__import__("json").dumps(r) for r in journal) + ("\n" if journal else ""),
            encoding="utf-8",
        )
        return pipe, manifest

    @staticmethod
    def _real(pid, species="Albaillella sp."):
        return {"paper_id": pid, "figure_id": "fig1", "panel_id": "1", "species": species}

    @staticmethod
    def _stub(pid):
        return {
            "paper_id": pid,
            "figure_id": "_ingestion_worker_crash",
            "panel_id": "STUB",
            "species": None,
            "metadata": {"ingestion_warning": "worker crashed"},
        }

    def test_journal_real_then_stub_keeps_real(self, tmp_path):
        pipe, manifest = self._pipeline(
            tmp_path,
            prior=[],
            journal=[self._real("p1", "A realia"), self._stub("p1")],
        )
        out = pipe._merge_resume_rows(manifest, [])
        assert len(out) == 1
        assert out[0]["species"] == "A realia"

    def test_current_stub_only_keeps_prior_real(self, tmp_path):
        pipe, manifest = self._pipeline(
            tmp_path,
            prior=[self._real("p1", "Prior realia")],
            journal=[],
        )
        current = [self._stub("p1"), self._real("p2", "Fresh one")]
        out = pipe._merge_resume_rows(manifest, current)
        species = [r["species"] for r in out]
        assert "Prior realia" in species
        assert "Fresh one" in species
        assert None not in species, "stub row must not sit next to recovered real rows"

    def test_current_real_replaces_prior(self, tmp_path):
        pipe, manifest = self._pipeline(
            tmp_path,
            prior=[self._real("p1", "Old realia")],
            journal=[],
        )
        out = pipe._merge_resume_rows(manifest, [self._real("p1", "New realia")])
        assert [r["species"] for r in out] == ["New realia"]


# ============================================================================
# Fix 9 — production XLSX columns stay in sync with the CSV
# ============================================================================


class TestProductionXlsxColumnSync:
    def test_xlsx_columns_identical_to_csv(self):
        import sys

        prod = Path(__file__).resolve().parents[1] / "production"
        sys.path.insert(0, str(prod))
        try:
            import export_csv  # noqa: F401
            import export_xlsx  # noqa: F401

            csv_cols = [h for h, _ in export_csv.COLUMNS]
            xlsx_cols = [h for h, _ in export_xlsx.COLUMNS]
        finally:
            sys.path.remove(str(prod))
        assert xlsx_cols == csv_cols, (
            f"xlsx drifted from csv: missing={set(csv_cols) - set(xlsx_cols)} "
            f"extra={set(xlsx_cols) - set(csv_cols)}"
        )
        assert len(csv_cols) == 83
        # Spot-check the previously-missing QC / geology columns.
        for expected in (
            "地质年代(age)",
            "古纬度",
            "图像可信(image_trusted)",
            "物种名_原始(species_raw)",
        ):
            assert expected in csv_cols, expected


# ============================================================================
# Fix 10 — epithet attestation on every species-writing path
# ============================================================================


class TestEpithetAttestationBreadth:
    def test_stamp_helper_flags_invented_epithet(self):
        from rlpe.semantic_engine import stamp_epithet_attestation

        md: dict = {}
        # Genus attested, epithet absent → flagged, never dropped.
        stamp_epithet_attestation(md, "Amphimelissa fabricata", "Amphimelissa setosa (fig 3)")
        assert md["needs_review"] is True
        assert "epithet_not_in_text" in md["review_reasons"]
        # Attested binomial → untouched.
        md2: dict = {}
        stamp_epithet_attestation(md2, "Amphimelissa setosa", "Amphimelissa setosa (fig 3)")
        assert not md2
        # Genus-only / empty → no-op.
        md3: dict = {}
        stamp_epithet_attestation(md3, "Entactinia sp.", "Entactinia sp.")
        stamp_epithet_attestation(md3, None, "whatever")
        assert not md3

    def test_all_writers_wired(self):
        repo = Path(__file__).resolve().parents[1]
        pipe = (repo / "src/rlpe/pipeline.py").read_text(encoding="utf-8")
        gemma = (repo / "src/rlpe/gemma_postprocess.py").read_text(encoding="utf-8")
        # LLM-first row builder + multi-plate enricher + both gemma
        # writers (per-match and batch).
        assert pipe.count("stamp_epithet_attestation(") >= 2
        assert gemma.count("stamp_epithet_attestation(") >= 2
        # The batch writer must also refuse fallback_used verdicts.
        assert 'not result.get("fallback_used")' in gemma


# ============================================================================
# Fix 11 — cross-plate occurrences are distinct records (dedup key)
# ============================================================================


class TestCrossPlateOccurrenceNotMerged:
    @staticmethod
    def _row(fig, panel, path):
        return {
            "paper_id": "pap1",
            "figure_id": fig,
            "panel_id": panel,
            "species": "Parvicingula dhofarensis",
            "panel_path": path,
            "bbox": None,
            "confidence": 0.7,
            "label_text": panel,
            "caption_snippet": "",
            "ocr_text": None,
            "paper_metadata": None,
            "metadata": {
                "figure_type": "plate",
                "geology_summary": {"age": "Jurassic", "locality": "Oman"},
            },
        }

    def test_same_species_on_two_plates_keeps_both(self):
        from rlpe.pipeline import RadiolarianPipeline

        out = RadiolarianPipeline._dedup_species_panels(
            [self._row("pl1", "4", "/p/pl1_4.png"), self._row("pl3", "19", "/p/pl3_19.png")]
        )
        # Round-6 P1: the old (paper, species, geology) key collapsed the
        # Plate-3 occurrence into Plate-1's additional_panel_paths — one
        # figured specimen where the paper shows two, with the second
        # figure attribution lost.
        assert len(out) == 2
        assert {r["figure_id"] for r in out} == {"pl1", "pl3"}
        assert not any((r["metadata"] or {}).get("additional_panel_paths") for r in out)

    def test_same_plate_many_specimens_still_merges(self):
        # The original design intent (Bragin Plate 1 figs 12-17) is
        # preserved: same figure_id rows still collapse.
        from rlpe.pipeline import RadiolarianPipeline

        rows = [
            {
                "paper_id": "p",
                "figure_id": "pl1",
                "panel_id": pid,
                "species": "Glomeropyle algidum",
                "panel_path": f"/p/{pid}.png",
                "metadata": {"geology_summary": {"age": "Permian"}},
            }
            for pid in ("12", "13", "14")
        ]
        out = RadiolarianPipeline._dedup_species_panels(rows)
        assert len(out) == 1
        assert out[0]["metadata"]["additional_panel_paths"] == ["/p/13.png", "/p/14.png"]


class TestTransformersDoSampleFollowsTemperature:
    def test_do_sample_derives_from_temperature(self):
        src = (Path(__file__).resolve().parents[1] / "src/rlpe/llm_backends.py").read_text(
            encoding="utf-8"
        )
        # The 2026-10-24 "deterministic by default" change set
        # temperature=0.0 but left ``do_sample=True`` hard-coded —
        # transformers >= 4.45 raises for do_sample with a non-positive
        # temperature, the exception is swallowed, and the whole local
        # backend silently degrades to the rules pipeline.
        assert src.count("do_sample=self.temperature > 0") >= 2, (
            "both generate() call sites must pass do_sample=self.temperature > 0"
        )
        # No live call site may hard-code do_sample=True (a historical
        # comment mentioning the old behaviour is fine).
        live = [
            ln
            for ln in src.splitlines()
            if "do_sample=True" in ln and not ln.strip().startswith("#")
        ]
        assert not live, f"hard-coded do_sample=True remains: {live}"


# ============================================================================
# Fix 3 — NaN confidence must not clamp to 1.0
# ============================================================================


class TestNaNConfidenceBecomesZero:
    def test_parse_json_from_text_nan_confidence(self):
        from rlpe.llm_backends import parse_json_from_text

        out = parse_json_from_text('{"label":"1","species":"Genus x","confidence":NaN}')
        assert out.get("confidence") == 0.0
        out2 = parse_json_from_text('{"label":"1","species":"Genus x","confidence":Infinity}')
        assert out2.get("confidence") == 0.0

    def test_parse_json_from_text_valid_confidence_unchanged(self):
        from rlpe.llm_backends import parse_json_from_text

        out = parse_json_from_text('{"label":"1","species":"Genus x","confidence":0.87}')
        assert out.get("confidence") == 0.87
        assert math.isfinite(out["confidence"])

    def test_engine_clamps_guard_nan(self):
        # Source guard: the two semantic_engine clamp sites and the
        # enrich/llm-first float() sites must reject non-finite values
        # (min(1.0, nan) == 1.0 in CPython — the "clamp" upgraded NaN
        # to PERFECT confidence).
        src = (Path(__file__).resolve().parents[1] / "src/rlpe/semantic_engine.py").read_text(
            encoding="utf-8"
        )
        assert "math.isfinite" in src
        pipe_src = (Path(__file__).resolve().parents[1] / "src/rlpe/pipeline.py").read_text(
            encoding="utf-8"
        )
        assert pipe_src.count("math.isfinite") >= 1, (
            "the enrich_plate_panels conf fallback must guard non-finite floats"
        )
