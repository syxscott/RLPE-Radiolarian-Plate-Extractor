"""2026-12-20 live-test fixes: figure-type gate, non-taxon guard, scope,
letter panel labels and no_content status.

Covers the defects observed on Zhang 2021 / Lawler 2021 / Liang 2021 live runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tests._source_helpers import pipeline_module_source

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

ZHANG_FIG2 = (
    "Fig. 2. Lithology of the Yangtou Section. (A) Dolomite of the Doushantuo Formation. "
    "(B) Boundary between the Doushantuo and Liuchapo Formations. Radiometric age in "
    "Chen et al. (2020) was obtained here. (C) Chert with shale in the lower Liuchapo "
    "Formation. (D) Chert interbedded with mudstone in the upper Liuchapo Formation. "
    "(E) Boundary between the Liuchapo and Niutitang Formations. "
    "(F) Phosphorus nodules in the Niutitang Formation."
)
ZHANG_FIG4 = (
    "Fig. 4. Time-calibrated tree of spumellarians and their related taxa derived from "
    "the relaxed molecular clock method implemented in MCMC tree. A total of four time "
    "constraints are indicated by arrowheads. Blue bars indicate 95% credible intervals "
    "of the divergence-time estimates. Ac = Acantharia; Sp = Spumellaria; Na = "
    "Nassellaria; Mz = Mesozoic; Cz = Cenozoic. Each node can be found in the main text."
)
ZHANG_FIG5 = (
    "Fig. 5. Fossils from the Liuchapo Formation. A–P: Radiolarians. Q1, Q2: Siliceous "
    "sponge spicules. B and D are amplified from A and C, respectively. K3 shows "
    "energy-dispersive spectrometry (EDS) results from thin-section sample K (blue cross)."
)


class TestFigureTypeGate:
    def test_zhang_fig2_is_photo(self):
        from rlpe.range_chart_extractor import classify_figure_type

        assert classify_figure_type(ZHANG_FIG2) == "photo"

    def test_zhang_fig4_is_phylogenetic(self):
        from rlpe.range_chart_extractor import classify_figure_type

        assert classify_figure_type(ZHANG_FIG4) == "phylogenetic"

    def test_zhang_fig5_is_plate(self):
        from rlpe.range_chart_extractor import classify_figure_type

        assert classify_figure_type(ZHANG_FIG5) == "plate"

    def test_plate_with_platform_word_still_plate(self):
        from rlpe.range_chart_extractor import classify_figure_type

        cap = "Plate 1. Scanning electron micrographs of radiolarians from a carbonate platform."
        assert classify_figure_type(cap) == "plate"

    def test_prose_pairs_do_not_trigger_species_clause_override(self):
        from rlpe.range_chart_extractor import classify_figure_type

        cap = "Fig. 7. Each node and Time calibrated branch of the model."
        assert classify_figure_type(cap) == "other"

    def test_lawler_fig1_map_caption_is_not_plate(self):
        from rlpe.range_chart_extractor import classify_figure_type
        from rlpe.taxon import non_taxon_reason

        cap = (
            "Figure 1. Surface sediment sites included in the SO-RAD database shown with "
            "(a) Southern Ocean frontal boundaries (Orsi et al., 1995) and ocean basin "
            "boundaries (WOCE Data Products Committee, 2002) and (b) the 1981-2010 median "
            "sea-ice extent for February (dashed line) and September (solid line) "
            "(Fetterer et al., 2017)."
        )
        assert classify_figure_type(cap) != "plate"
        assert non_taxon_reason("Surface sediment") == "non_taxon_word"
        assert non_taxon_reason("Ocean frontal") == "non_taxon_word"

    def test_liang_prose_captions_are_not_plates(self):
        from rlpe.range_chart_extractor import classify_figure_type

        fig3 = (
            "Fig. 3 Three measured geological sections (A–A′, B–B′ and C-C′) showing "
            "both the sedimentary sequence and ductile deformation of the late "
            "Permian–Triassic Mayer Kangri trench-slope basin. In A–A′, only "
            "Middle-Late Triassic limestones crop out, and these rocks have been "
            "deformed."
        )
        fig6 = (
            "Fig. 6 General lithofacies and sedimentary structures for late "
            "Permian–Triassic trench-slope basin strata in section B–B′ at Mayer "
            "Kangri. (a) The foliated basalt beds in the southern margin of the "
            "section. (j) and (k) Dark grey, thin-bedded limestone layers (M + Mb). "
            "(l) and (m) Foliated dioritic porphyrite sills within the siltstone."
        )
        fig7 = (
            "Fig. 7 General lithofacies and sedimentary structures in the late "
            "Permian–Triassic trench-slope basin strata in section C–C′ at Mayer "
            "Kangri. (j) A Bouma sequence (Bouma, 1962). (k) Asymmetric pyrite "
            "pressure-shadow structures. (l) Boudinaged light grey litharenite."
        )
        for cap in (fig3, fig6, fig7):
            assert classify_figure_type(cap) != "plate"

    def test_prose_continuation_word_disqualifies_binomial(self):
        from rlpe.range_chart_extractor import classify_figure_type

        prose = "Fig. 2. Three measured geological sections and detail views."
        assert classify_figure_type(prose) == "other"
        # real list: binomials end at punctuation / author citation
        real = (
            "Dictyomitra montisserei Squinabol, 1904; "
            "Archaeodictyomitra spp. Plate 1, Figures 2, 6."
        )
        assert classify_figure_type(real) == "plate"

    def test_liang_photomicrograph_caption_is_photo(self):
        from rlpe.range_chart_extractor import classify_figure_type

        cap = (
            "Fig. 10 Microscopic petrology of Mayer Kangri sandstone, dioritic "
            "porphyrite and andesite samples. (a)–(c) Photomicrographs "
            "(cross-polarized light, CPL) of sandstone and tuff samples from Mayer "
            "Kangri. Fig. 9 The compilation of the biostratigraphic ages for the "
            "late Permian–Triassic trench-slope basin successions in the CQMB"
        )
        assert classify_figure_type(cap) == "photo"

    def test_geology_prose_pairs_rejected_by_non_taxon_guard(self):
        from rlpe.taxon import non_taxon_reason

        for bad in ("Dark grey", "Bouma sequence", "General lithofacies", "Foliated dioritic"):
            assert non_taxon_reason(bad) == "non_taxon_word"


class TestNonTaxonGuard:
    @pytest.mark.parametrize(
        "bad",
        [
            "Boundary between",
            "Chert interbedded",
            "Phosphorus nodules",
            "Siliceous sponge spicules",
            "Closed nassellarian",
            "Conodont fragment",
            "Radiolarians",
        ],
    )
    def test_fake_species_rejected_everywhere(self, bad):
        from rlpe.association import extract_taxa_from_caption
        from rlpe.converters import _taxon_parts
        from rlpe.semantic_engine import _species_candidate_rejected
        from rlpe.taxon import non_taxon_reason, sanitize_species_value

        assert non_taxon_reason(bad)
        assert _species_candidate_rejected(bad)
        res = sanitize_species_value(bad)
        assert res.action == "drop" and res.species is None
        parts = _taxon_parts(bad)
        assert parts["genus"] is None and parts["specific_epithet"] is None
        assert bad not in extract_taxa_from_caption(f"Fig. 1. (A) {bad}. (B) Other.")

    @pytest.mark.parametrize(
        "good",
        [
            "Japonocapsa sp. cf. J. japonica",
            "Nassellaria gen. et sp. indet.",
            "Multi-segmented Nassellaria gen. et sp. indet.",
            "Mirifusus sp. A aff. M. fragilis",
            "Eucecryphalus sp. sensu Itaki et al., 2010",
            "L. pylomaticus",
        ],
    )
    def test_real_taxa_preserved(self, good):
        from rlpe.taxon import non_taxon_reason, sanitize_species_value

        assert non_taxon_reason(good) is None
        assert sanitize_species_value(good).action == "keep"

    def test_open_nomenclature_spacing_normalized(self):
        from rlpe.taxon import normalize_open_nomenclature_spacing

        assert (
            normalize_open_nomenclature_spacing("Yaocapsa sp. cf.Y. mastoidea")
            == "Yaocapsa sp. cf. Y. mastoidea"
        )


class TestPaperScope:
    def test_zhang_title_is_paleo(self):
        from rlpe.pipeline import _classify_paper_scope

        title = (
            "Microfossils from the Liuchapo Formation: Possible oldest radiolarians "
            "from deep-water chert and phylogenetic analysis"
        )
        assert _classify_paper_scope({"title": title}) == "paleo"

    def test_molecular_phylogeny_still_non_paleo(self):
        from rlpe.pipeline import _classify_paper_scope

        assert (
            _classify_paper_scope({"title": "Radiolaria divided in 18S rDNA phylogeny"})
            == "non_paleo"
        )


class TestLetterPanelLabels:
    def test_zhang_fig5_labels_parsed(self):
        from rlpe.association import extract_panel_labels

        labels = extract_panel_labels(ZHANG_FIG5)
        assert "5" not in labels, "figure number must not be read as a panel label"
        assert [chr(c) for c in range(ord("A"), ord("P") + 1)] == labels[:16]
        assert "Q1" in labels and "Q2" in labels and "K3" in labels

    def test_zhang_fig5_group_captions_split(self):
        from rlpe.pipeline import _panel_level_captions

        mapping, enumerated = _panel_level_captions(ZHANG_FIG5, ["A", "B", "Q1", "Q2"])
        assert enumerated is True
        assert mapping["A"].startswith("Radiolarians")
        assert mapping["B"].startswith("Radiolarians")
        assert mapping["Q1"].startswith("Siliceous sponge spicules")

    def test_numeric_enumeration_unchanged(self):
        from rlpe.pipeline import _panel_level_captions

        cap = "(1) Genus alpha. (2) Genus beta. (3) Genus gamma."
        mapping, enumerated = _panel_level_captions(cap, ["1", "2", "3"])
        assert enumerated is True
        assert mapping["2"].startswith("Genus beta")


class TestNoContentStatus:
    def test_no_plate_paper_is_no_content_not_failure(self, tmp_path, monkeypatch):
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w")
        cfg.extra["use_opendataloader"] = True
        pipe = RadiolarianPipeline(cfg)
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")

        def _fake_od(paper_id, _pdf_path):
            pipe._paper_content_flags[paper_id] = {
                "figures": 3,
                "plate_figures": 0,
                "range_chart_figures": 0,
            }
            return []

        monkeypatch.setattr(pipe, "_process_one_pdf_od", _fake_od)
        rows = pipe._process_one_pdf(pdf)
        assert len(rows) == 1
        row = rows[0]
        assert row["figure_id"] == "_ingestion_no_content"
        assert row["metadata"]["paper_status"] == "no_content"
        assert row["metadata"]["extraction_source"] == "no_content"
        assert RadiolarianPipeline._is_stub_row(row)

    def test_plate_paper_zero_rows_stays_failed_stub(self, tmp_path, monkeypatch):
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "w")
        cfg.extra["use_opendataloader"] = True
        pipe = RadiolarianPipeline(cfg)
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")

        def _fake_od(paper_id, _pdf_path):
            pipe._paper_content_flags[paper_id] = {
                "figures": 2,
                "plate_figures": 2,
                "range_chart_figures": 0,
            }
            return []

        monkeypatch.setattr(pipe, "_process_one_pdf_od", _fake_od)
        rows = pipe._process_one_pdf(pdf)
        assert rows[0]["figure_id"] == "_ingestion_zero_rows"
        assert rows[0]["metadata"]["paper_status"] == "failed"

    def test_rescued_caption_gate(self):
        from rlpe.pipeline import _rescued_caption_is_plate_like

        assert _rescued_caption_is_plate_like("Figs. [-2. Heliodiscus cf H.")
        assert _rescued_caption_is_plate_like("Fig. 3. 1. Dictyomitra montisserei")
        assert not _rescued_caption_is_plate_like("")
        assert not _rescued_caption_is_plate_like("The studied section is described below")
        assert not _rescued_caption_is_plate_like("Fig. 3. Location map of the study area")


class TestExportMetadata:
    def test_stub_first_row_does_not_drop_paper_metadata(self):
        from rlpe.converters import paper_records_from_matches
        from rlpe.types import MatchResult, PaperMetadata

        stub = MatchResult(
            paper_id="p1",
            figure_id="od_plate_p1_pl01",
            panel_id="GEO_VISION_MAP",
            species=None,
            panel_path=None,
            bbox=None,
            confidence=0.0,
            paper_metadata=None,
        )
        real = MatchResult(
            paper_id="p1",
            figure_id="od_plate_p1_pl05",
            panel_id="A",
            species=None,
            panel_path=None,
            bbox=None,
            confidence=0.05,
            paper_metadata=PaperMetadata(title="Radiolarians of the Test Formation", year=2021),
        )
        recs, _warns = paper_records_from_matches([stub, real])
        assert len(recs) == 1
        assert recs[0]["title"] == "Radiolarians of the Test Formation"
        assert recs[0]["year"] == 2021

    def test_figure_caption_prefers_full_text(self):
        from rlpe.converters import figure_records_from_matches
        from rlpe.types import MatchResult

        long_caption = "Fig. 5. " + ("Radiolarians from the Liuchapo Formation. " * 10)
        m = MatchResult(
            paper_id="p1",
            figure_id="f1",
            panel_id="A",
            species=None,
            panel_path=None,
            bbox=None,
            confidence=0.05,
            caption_snippet=long_caption[:240],
            caption_text=long_caption,
        )
        recs = figure_records_from_matches([m])
        assert len(recs) == 1
        assert recs[0]["caption"] == long_caption


class TestFinalizePanelLabelProvenance:
    @staticmethod
    def _pipe():
        from rlpe.pipeline import RadiolarianPipeline

        return RadiolarianPipeline.__new__(RadiolarianPipeline)

    def test_caption_provenance_keeps_extended_labels(self):
        p = self._pipe()
        labels = ["A", "J", "K1", "K2", "L", "P", "Q1", "Q2"]
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": label,
                "species": None,
                "panel_path": f"/{label}.png",
                "confidence": 0.9,
                "metadata": {
                    "extraction_method": "llm_first",
                    "panel_id_source": "phase67_segmentation_recovery",
                    "caption_panel_id": label,
                },
            }
            for label in labels
        ]
        out = p._finalize_rows(rows)
        assert sorted(r["panel_id"] for r in out) == sorted(labels)

    def test_extended_label_without_provenance_is_dropped(self):
        p = self._pipe()
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "K1",
                "species": "A",
                "panel_path": "/a.png",
                "confidence": 0.9,
                "metadata": {},
            },
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "10, 11",
                "species": "A",
                "panel_path": "/b.png",
                "confidence": 0.9,
                "metadata": {"extraction_method": "llm_first"},
            },
        ]
        assert p._finalize_rows(rows) == []

    def test_duplicate_extended_label_collapses_in_finalize(self):
        p = self._pipe()
        base = {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "K1",
            "species": None,
            "panel_path": "/k1.png",
            "metadata": {
                "extraction_method": "llm_first",
                "panel_id_source": "phase67_segmentation_recovery",
                "caption_panel_id": "K1",
            },
        }
        low = {**base, "confidence": 0.05}
        high = {**base, "confidence": 0.9}
        out = p._finalize_rows([low, high])
        assert len(out) == 1
        assert out[0]["confidence"] == 0.9

    def test_vision_stub_rows_survive_finalize(self):
        p = self._pipe()
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "GEO_VISION_PALEOGEOGRAPHIC_MAP",
                "species": None,
                "panel_path": None,
                "confidence": 0.0,
                "metadata": {
                    "extraction_source": "geo_vision",
                    "figure_type": "paleogeographic_map",
                },
            },
            {
                "paper_id": "p1",
                "figure_id": "f2",
                "panel_id": "SCHEMATIC_PHYLOGENETIC",
                "species": None,
                "panel_path": None,
                "confidence": 0.0,
                "metadata": {
                    "extraction_source": "schematic_vision",
                    "figure_type": "phylogenetic",
                },
            },
            {
                "paper_id": "p1",
                "figure_id": "f3",
                "panel_id": "A",
                "species": None,
                "panel_path": "/a.png",
                "confidence": 0.9,
                "metadata": {"extraction_method": "llm_first"},
            },
        ]
        out = p._finalize_rows(rows)
        assert sorted(r["panel_id"] for r in out) == [
            "A",
            "GEO_VISION_PALEOGEOGRAPHIC_MAP",
            "SCHEMATIC_PHYLOGENETIC",
        ]


class TestMetadataRoundTripAndCrosscheck:
    def test_match_result_from_dict_keeps_caption_text_and_panel_index(self):
        from rlpe.converters import match_result_from_dict

        d = {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "A",
            "confidence": 0.9,
            "caption_snippet": "x" * 240,
            "caption_text": "Fig. 3. Real full caption",
            "panel_index": 2,
        }
        m = match_result_from_dict(d)
        assert m.caption_text == "Fig. 3. Real full caption"
        assert m.panel_index == 2

    def test_od_author_block_skips_title_heading(self):
        from rlpe.opendataloader_extractor import _looks_like_author_block, _parse_od_authors

        title = (
            "Late Permian-Triassic trench-slope basin of Qiangtang, central Tibet: "
            "sedimentary architecture, deformation and tectonic implications"
        )
        author_block = "Xiao Liang1,2 | Genhou Wang1 | Jia Zhao1,3"
        assert not _looks_like_author_block(title)
        assert _looks_like_author_block(author_block)
        assert _parse_od_authors(author_block) == ["Xiao Liang", "Genhou Wang", "Jia Zhao"]

    def test_cleanup_authors_drops_title_fragments(self):
        from rlpe.paper_metadata_cleanup import cleanup_authors

        out = cleanup_authors(
            [
                "Late Permian-Triassic trench-slope basin of Qiangtang, central Tibet: "
                "sedimentary architecture",
                "Xiao Liang",
            ]
        )
        assert out == ["Xiao Liang"]

    def test_cleanup_paper_metadata_crossref_backfills_bibliographic_fields(self, monkeypatch):
        from rlpe import paper_metadata_cleanup as pmc

        monkeypatch.setattr(
            pmc,
            "_crossref_get_work",
            lambda doi, *, timeout_sec=5.0: {
                "journal": "Basin Research",
                "title": "ignored",
                "year": 2021,
                "authors": ["Xiao Liang", "Genhou Wang"],
                "volume": "33",
                "issue": "4",
                "pages": "2383-2410",
            },
        )
        cleaned, reasons = pmc.cleanup_paper_metadata(
            {
                "paper_id": "liang2021",
                "title": "A late Permian-Triassic trench-slope basin of Qiangtang",
                "authors": [],
                "year": None,
                "journal": None,
                "volume": "00206",
                "issue": None,
                "pages": "814",
                "doi": "10.1111/bre.12561",
            }
        )
        assert cleaned["journal"] == "Basin Research"
        assert cleaned["authors"] == ["Xiao Liang", "Genhou Wang"]
        assert cleaned["year"] == 2021
        assert cleaned["volume"] == "33"
        assert cleaned["issue"] == "4"
        assert cleaned["pages"] == "2383-2410"
        assert reasons == []

    def test_finalize_rows_removes_unreferenced_panel_dirs_only_for_its_papers(self, tmp_path):
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
        panels_root = cfg.panels_dir()
        kept_file = panels_root / "p1" / "fig_kept" / "A.png"
        kept_file.parent.mkdir(parents=True)
        kept_file.write_bytes(b"x")
        stale_dir = panels_root / "p1" / "fig_stale"
        stale_dir.mkdir(parents=True)
        (stale_dir / "A.png").write_bytes(b"x")
        other_paper_file = panels_root / "p2" / "fig_other" / "A.png"
        other_paper_file.parent.mkdir(parents=True)
        other_paper_file.write_bytes(b"x")

        p = RadiolarianPipeline.__new__(RadiolarianPipeline)
        p.config = cfg

        rows = [
            {
                "paper_id": "p1",
                "figure_id": "fig_kept",
                "panel_id": "A",
                "species": "Entactinia sp.",
                "panel_path": str(kept_file),
                "confidence": 0.9,
                "metadata": {"extraction_method": "llm_first"},
            }
        ]
        out = p._finalize_rows(rows)
        assert len(out) == 1
        # the kept row's figure dir survives under the humanized paper slug
        # (finalize may rename the PNG)
        kept_dir = panels_root / "paper" / "fig_kept"
        assert kept_dir.exists()
        assert any(kept_dir.iterdir())
        assert not (panels_root / "paper" / "fig_stale").exists()
        assert other_paper_file.exists(), "cleanup must not touch other papers' panels"

    def test_worker_sidecar_and_log_persistence_wired(self):
        from pathlib import Path

        worker_src = Path("src/rlpe/worker.py").read_text(encoding="utf-8")
        pipeline_src = pipeline_module_source("batch")
        assert ".artifacts.json" in worker_src
        assert "range_charts" in worker_src and "knowledge_graphs" in worker_src
        assert ".artifacts.json" in pipeline_src
        assert "_persist_worker_log" in pipeline_src
        assert "non_plate_figures_skipped" in pipeline_module_source("ingestion_od_dispatch")
        assert "self._git_commit = getattr(provenance_internal" in pipeline_module_source(
            "runtime_streaming"
        )

    def test_extract_taxon_entities_rejects_geology_prose(self):
        from rlpe.pipeline import _extract_taxon_entities_from_text

        assert _extract_taxon_entities_from_text("Jinsha suture and Detrital zircon grains") == []
        assert [
            e.text
            for e in _extract_taxon_entities_from_text(
                "Explanation of Plate 1. Unuma echinatus Kocher"
            )
        ] == ["Unuma echinatus"]

    def test_worker_warning_sidecar_wired(self):
        from pathlib import Path

        worker_src = Path("src/rlpe/worker.py").read_text(encoding="utf-8")
        pipeline_src = pipeline_module_source("batch")
        assert '"warnings": drain_warnings()' in worker_src
        assert 'artifacts["warnings"]' in worker_src
        assert '_art.get("warnings")' in pipeline_src
        assert "_record_worker_warning" in pipeline_src
