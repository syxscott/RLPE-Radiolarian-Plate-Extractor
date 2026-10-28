"""Tests for the GBDB offline reference index (rlpe.gbdb).

Covers: the index builder's normalisation (unknown formations, province
aliases, romanisation aliases — including the Maping/Maokou DISTINCT-
formation guard), the lookup client (species/genus/occurrence/formation),
CC BY attribution on every payload, and the pipeline attachment
(``_attach_gbdb_metadata``) including the missing-index degrade path.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import pytest

from rlpe.gbdb import (
    ATTRIBUTION,
    GBDB,
    GBDBError,
    build_index,
    fold_formation,
    normalize_species_key,
)

# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


class TestNormalizeSpeciesKey:
    def test_simple_binomial(self):
        assert normalize_species_key("Pseudoalbaillella scalprata") == (
            "pseudoalbaillella",
            "scalprata",
            "pseudoalbaillella scalprata",
        )

    def test_author_year_tail_stripped(self):
        genus, epithet, key = normalize_species_key(
            "Pseudoalbaillella scalprata (Holdsworth & Jones, 1960)"
        )
        assert key == "pseudoalbaillella scalprata"
        assert epithet == "scalprata"

    def test_open_nom_sp_is_genus_only(self):
        genus, epithet, key = normalize_species_key("Entactinia spp.")
        assert key == "entactinia"
        assert epithet is None

    def test_cf_qualifier_keeps_epithet(self):
        genus, epithet, key = normalize_species_key("Glyptograptus cf. teretiusculus")
        assert key == "glyptograptus teretiusculus"

    def test_leading_open_nom_tokens_are_not_genus(self):
        # 2026-10-25 self-review P1: "cf. X" must resolve to genus X —
        # the GBDB snapshot itself carries 1,044 such rows which
        # previously ingested under a garbage genus "cf".
        assert normalize_species_key("cf. Canoptum") == ("canoptum", None, "canoptum")
        assert normalize_species_key("aff. Follicucullus sp.") == (
            "follicucullus",
            None,
            "follicucullus",
        )
        assert normalize_species_key("sp. aff. Cyrtocapsa compacta") == (
            "cyrtocapsa",
            "compacta",
            "cyrtocapsa compacta",
        )

    def test_bare_open_nom_only_yields_no_genus(self):
        # A string that is ONLY open-nomenclature markers has no taxon
        # content at all — the builder must skip such rows.
        assert normalize_species_key("sp. indet.") == (None, None, "")
        assert normalize_species_key("gen. et sp. indet.") == (None, None, "")

    def test_double_space_and_case(self):
        assert normalize_species_key("Cenosphaera  Sp.")[2] == "cenosphaera"
        assert normalize_species_key("Hegleria longa")[2] == "hegleria longa"

    def test_empty_and_garbage(self):
        assert normalize_species_key(None)[2] == ""
        assert normalize_species_key("")[2] == ""
        assert normalize_species_key("   ")[2] == ""


class TestFoldFormation:
    def test_unknown_spellings_fold_to_none(self):
        for raw in (
            "Unknown",
            "unknown",
            "unknow",
            "unknwon",
            "unknonw",
            "unknwown",
            "unknown(∈3)",
            "",
            None,
            '""',
        ):
            assert fold_formation(raw) is None, raw

    def test_case_and_quotes_fold_together(self):
        assert fold_formation('"Changxing"') == "changxing"
        assert fold_formation("dawan") == "dawan"
        assert fold_formation("Dawan") == "dawan"

    def test_romanisation_aliases(self):
        # Same formation, older romanisation: folds to the modern key.
        assert fold_formation("Changhsing") == "changxing"
        assert fold_formation("Ningkuo") == "ningguo"
        assert fold_formation("Wuchiaping") == "wujiaping"

    def test_maping_and_maokou_stay_distinct(self):
        # 马平组 (Maping, Upper Carboniferous–Lower Permian) and
        # 茅口组 (Maokou, Middle Permian) are DIFFERENT formations —
        # the alias table must never merge them.
        assert fold_formation("Maping") == "maping"
        assert fold_formation("Maokou") == "maokou"
        assert fold_formation("Maping") != fold_formation("Maokou")

    def test_formation_suffix_folds(self):
        # 2026-10-25 self-review P3: a trailing rank word folds away so
        # "Brae Formation" matches "Brae" (real data: 7 + 364 rows).
        assert fold_formation("Brae Formation") == "brae"
        assert fold_formation("Maokou Fm.") == "maokoufm"  # abbreviation kept
        assert fold_formation("Formation") is None  # nothing left after strip


# ---------------------------------------------------------------------------
# Index builder + client over a tiny fixture
# ---------------------------------------------------------------------------

FOSSILS_ROWS = [
    {
        "ID": "1",
        "fossil species": "Pseudoalbaillella scalprata (Holdsworth & Jones, 1960)",
        "FossilGroup": "Radiolaria",
        "SectionName": "Tianchecun1",
        "Collection": "",
        "Country": "China",
        "Province": "Guangxizhuangzuzizhiqu",
        "County": "Qinzhou City",
        "Village": "",
        "LongitudeDecimal": "108.700662",
        "LatitudeDecimal": "22.296323",
        "Formation": "Bancheng",
        "Lithology": "chert",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "1998",
        "RefTitle": "Late Devonian-Late Permian strata of cherty facies",
        "RefJournalOrBookTitle": "Acta Micropalaeontologica Sinica",
    },
    {
        "ID": "2",
        "fossil species": "Pseudoalbaillella scalprata",
        "FossilGroup": "Radiolaria",
        "SectionName": "Longtan",
        "Collection": "",
        "Country": "China",
        "Province": "Jiangsu",
        "County": "Nanjing",
        "Village": "",
        "LongitudeDecimal": "119.03",
        "LatitudeDecimal": "32.17",
        "Formation": "Changxing",
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "1988",
        "RefTitle": "Permian biostratigraphy of the Lower Yangtze",
        "RefJournalOrBookTitle": "",
    },
    {
        "ID": "5",
        "fossil species": "Pseudoalbaillella scalprata",
        "FossilGroup": "Radiolaria",
        "SectionName": "Longtan-old-spelling",
        "Collection": "",
        "Country": "China",
        "Province": "Guangxi",
        "County": "",
        "Village": "",
        "LongitudeDecimal": "",
        "LatitudeDecimal": "",
        "Formation": '"Changhsing"',
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "1978",
        "RefTitle": "",
        "RefJournalOrBookTitle": "",
    },
    {
        "ID": "3",
        "fossil species": "Entactinia spp.",
        "FossilGroup": "Radiolaria",
        "SectionName": "",
        "Collection": "",
        "Country": "China",
        # Lowercase variant — the builder must canonicalise it to the
        # dominant "Guangxi" spelling (2026-10-25 self-review P2).
        "Province": "guangxi",
        "County": "",
        "Village": "",
        "LongitudeDecimal": "",
        "LatitudeDecimal": "",
        "Formation": "unknow",
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "1985",
        "RefTitle": "",
        "RefJournalOrBookTitle": "",
    },
    {
        "ID": "4",
        "fossil species": "Monograptus priodon (Bronn)",
        "FossilGroup": "Graptolithina (Hemichordata)",
        "SectionName": "",
        "Collection": "",
        "Country": "China",
        "Province": "",
        "County": "",
        "Village": "",
        "LongitudeDecimal": "",
        "LatitudeDecimal": "",
        "Formation": "Unknown",
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "1990",
        "RefTitle": "",
        "RefJournalOrBookTitle": "",
    },
]

SECTIONS_ROWS = [
    {
        "sectionID": "1",
        "SectionName": "Tianchecun1",
        "Formation_name": "Bancheng",
        "early_interval": "Changhsingian",
    },
    {
        "sectionID": "2",
        "SectionName": "x",
        "Formation_name": "bancheng",
        "early_interval": "",
    },
    {
        "sectionID": "3",
        "SectionName": "y",
        "Formation_name": "Unknown",
        "early_interval": "Wordian",
    },
]


@pytest.fixture()
def gbdb_db(tmp_path: Path) -> Path:
    fossils = tmp_path / "fossils.csv"
    sections = tmp_path / "sections.csv"
    _write_csv(fossils, FOSSILS_ROWS)
    _write_csv(sections, SECTIONS_ROWS)
    db = tmp_path / "gbdb.sqlite3"
    build_index(fossils, sections, db)
    return db


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class TestBuildIndex:
    def test_report_counts(self, gbdb_db: Path):
        import sqlite3

        conn = sqlite3.connect(gbdb_db)
        try:
            n = conn.execute("SELECT COUNT(*) FROM fossils").fetchone()[0]
            assert n == 5
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            assert meta["license"] == "CC-BY-4.0"
            assert meta["snapshot_version"] == "5-Nov-2020"
            assert meta["fossil_rows"] == "5"
            # Bancheng + Changxing only — the two unknown-valued rows
            # must not create formation entries.
            folds = {r[0] for r in conn.execute("SELECT fold_key FROM formations")}
            assert folds == {"bancheng", "changxing"}
            # Province alias applied at ingest; case variants
            # canonicalised to the dominant spelling (P2 fix).
            prov = {r[0] for r in conn.execute("SELECT DISTINCT province FROM fossils")}
            assert "Guangxi" in prov
            assert "Guangxizhuangzuzizhiqu" not in prov
            assert "guangxi" not in prov
            assert "jiangxi" not in prov
        finally:
            conn.close()

    def test_missing_column_raises(self, tmp_path: Path):
        bad = tmp_path / "bad.csv"
        bad.write_text("ID,foo\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing expected column"):
            build_index(bad, None, tmp_path / "out.sqlite3")


class TestClient:
    def test_species_match_with_author_tail(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            tax = client.lookup_species("Pseudoalbaillella scalprata (Holdsworth & Jones, 1960)")
        assert tax is not None
        assert tax.rank == "species"
        assert tax.fossil_group == "Radiolaria"
        assert tax.occurrence_count == 3
        assert "Changxing" in tax.formations  # alias + quotes normalised
        assert "Bancheng" in tax.formations
        assert tax.source == "gbdb"
        assert tax.to_dict()["attribution"] == ATTRIBUTION

    def test_genus_fallback(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            # "Entactinia spp." is stored as genus-only; a binomial query
            # misses and falls back to the genus aggregate.
            tax = client.lookup_species("Entactinia radiosoidea")
        assert tax is not None
        assert tax.rank == "genus"
        assert tax.source == "gbdb_genus_fallback"

    def test_genus_rank_exact_match_is_not_fallback(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            # "Entactinia spp." queries the genus-rank key directly —
            # rank says genus, but the source is a direct hit (no
            # fallback happened).
            tax = client.lookup_species("Entactinia spp.")
        assert tax is not None
        assert tax.rank == "genus"
        assert tax.source == "gbdb"
        # 2026-10-25 self-review P3: the genus display name keeps the
        # original capitalisation ("Entactinia", not "entactinia").
        assert tax.name == "Entactinia"
        # P2: case-variant province rows collapse to one entry.
        assert tax.provinces == ["Guangxi"]

    def test_no_match_returns_none(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            assert client.lookup_species("Nonexistensia bogusii") is None

    def test_occurrences(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            occs = client.lookup_occurrences("Pseudoalbaillella scalprata")
        assert len(occs) == 3
        by_prov = {o.province for o in occs}
        assert by_prov == {"Guangxi", "Jiangsu"}
        for o in occs:
            assert o.to_dict()["attribution"] == ATTRIBUTION
            assert o.formation in {"Bancheng", "Changxing"}
        # ORDER BY ref_year (round-7 determinism fix) puts the
        # coordinate-less 1978 row first; pick the georeferenced one.
        guangxi = next(o for o in occs if o.province == "Guangxi" and o.latitude is not None)
        assert abs(guangxi.latitude - 22.296323) < 1e-6

    def test_occurrence_limit(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            occs = client.lookup_occurrences("Pseudoalbaillella scalprata", max_n=1)
        assert len(occs) == 1

    def test_formation_gazetteer(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            # Wade-Giles spelling resolves to the canonical entry; the
            # canonical display is the dominant modern spelling.
            info = client.lookup_formation("Changhsing")
        assert info is not None
        assert info.name == "Changxing"
        assert "Changhsing" in info.aliases
        assert info.occurrence_count == 2
        assert set(info.provinces) == {"Jiangsu", "Guangxi"}

    def test_formation_intervals_and_case(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            info = client.lookup_formation("bancheng")
        assert info is not None
        assert info.name == "Bancheng"
        assert info.section_count == 2
        assert info.early_intervals == ["Changhsingian"]

    def test_unknown_formation_returns_none(self, gbdb_db: Path):
        with GBDB(gbdb_db) as client:
            assert client.lookup_formation("Unknown") is None
            assert client.lookup_formation("unknow") is None

    def test_missing_db_raises_with_hint(self, tmp_path: Path):
        with pytest.raises(GBDBError, match="python -m rlpe.gbdb build"):
            GBDB(tmp_path / "nope.sqlite3")


# ---------------------------------------------------------------------------
# Pipeline attachment
# ---------------------------------------------------------------------------


class TestPipelineAttachment:
    @staticmethod
    def _make_rows() -> list[dict]:
        return [
            {
                "paper_id": "p1",
                "figure_id": "fig1",
                "panel_id": "1",
                "species": "Pseudoalbaillella scalprata",
                "metadata": {},
            },
            {
                "paper_id": "p1",
                "figure_id": "fig1",
                "panel_id": "2",
                "species": "NotInDatabase thingius",
                "metadata": {},
            },
        ]

    @staticmethod
    def _make_pipeline(gbdb_db: Path):
        from rlpe.config import PipelineConfig
        from rlpe.pipeline import RadiolarianPipeline

        opts = PipelineConfig(
            pdf_dir=".",
            work_dir=".",
            extra={
                "use_gbdb": True,
                "gbdb_db_path": str(gbdb_db),
                "gbdb_max_occurrences": 5,
            },
        )
        # _attach_gbdb_metadata only touches config.extra + rows, so a
        # bare instance (no model runtime) is enough.
        return RadiolarianPipeline.__new__(RadiolarianPipeline), opts

    def test_attach_gbdb_metadata(self, gbdb_db: Path):
        pipe, opts = self._make_pipeline(gbdb_db)
        pipe.config = opts
        rows = self._make_rows()
        pipe._attach_gbdb_metadata(rows)

        hit = rows[0]["metadata"]["gbdb"]
        assert hit["looked_up"] is True
        assert hit["taxonomy"]["rank"] == "species"
        assert hit["taxonomy"]["fossil_group"] == "Radiolaria"
        assert hit["occurrence_count"] == 3
        assert hit["attribution"] == ATTRIBUTION
        assert "CC-BY-4.0" in hit["attribution"]

        miss = rows[1]["metadata"]["gbdb"]
        assert miss["taxonomy"] is None
        assert miss["occurrences"] == []

        # Attach-only: species/geology fields untouched.
        assert rows[0]["species"] == "Pseudoalbaillella scalprata"

    def test_missing_index_degrades_to_warning(
        self, gbdb_db: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        pipe, opts = self._make_pipeline(tmp_path / "missing.sqlite3")
        pipe.config = opts
        rows = self._make_rows()
        with caplog.at_level(logging.WARNING):
            pipe._attach_gbdb_metadata(rows)
        assert any("GBDB init failed" in r.message for r in caplog.records)
        # Rows are untouched — no "gbdb" key was added.
        assert "gbdb" not in rows[0]["metadata"]

    def test_json_serialisable_payload(self, gbdb_db: Path):
        pipe, opts = self._make_pipeline(gbdb_db)
        pipe.config = opts
        rows = self._make_rows()
        pipe._attach_gbdb_metadata(rows)
        # The payload must round-trip through json (it goes into
        # matches.jsonl / run_output.json verbatim).
        text = json.dumps(rows, ensure_ascii=False, default=str)
        assert "Pseudoalbaillella scalprata" in text
        assert "CC-BY-4.0" in text
