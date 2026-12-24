"""Behavioural coverage for the GBDB index builder, client and CLI.

The GBDB module carried the largest absolute coverage gap in the repo
(270 uncovered statements): the CLI entry point, the client error
branches and the three record ``to_dict`` methods had no test at all.
These tests exercise the real code paths rather than the source text.
"""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
from pathlib import Path

import pytest

from rlpe.gbdb import (
    ATTRIBUTION,
    GBDB,
    GBDBError,
    GBDBFormationInfo,
    GBDBOccurrence,
    GBDBTaxonomy,
    _canonical_province,
    _display_genus,
    _iter_csv,
    _to_float,
    _to_int,
    build_index,
    fold_formation,
)

FOSSIL_COLUMNS = [
    "ID",
    "fossil species",
    "FossilGroup",
    "SectionName",
    "Collection",
    "Country",
    "Province",
    "County",
    "Village",
    "LongitudeDecimal",
    "LatitudeDecimal",
    "Formation",
    "Lithology",
    "Depth",
    "RefAuthorInfo",
    "RefPublicationYear",
    "RefTitle",
    "RefJournalOrBookTitle",
]

SECTION_COLUMNS = ["sectionID", "SectionName", "Formation_name", "early_interval"]


def _write(path: Path, columns: list[str], rows: list[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    return path


def _fossil_row(**overrides: object) -> dict:
    row = {c: "" for c in FOSSIL_COLUMNS}
    row.update(
        {
            "ID": "1",
            "fossil species": "Pseudoalbaillella scalprata",
            "FossilGroup": "Radiolaria",
            "SectionName": "Tianchecun1",
            "Country": "China",
            "Province": "Guangxi",
            "LongitudeDecimal": "108.7",
            "LatitudeDecimal": "22.3",
            "Formation": "Bancheng",
            "RefPublicationYear": "1998",
        }
    )
    row.update(overrides)
    return row


@pytest.fixture()
def index_db(tmp_path: Path) -> Path:
    fossils = _write(
        tmp_path / "fossils.csv",
        FOSSIL_COLUMNS,
        [
            _fossil_row(),
            _fossil_row(
                ID="2",
                **{"fossil species": "Entactinia spp."},
                Formation="Changxing",
                Province="Jiangsu",
                LongitudeDecimal="119.03",
                LatitudeDecimal="32.17",
                RefPublicationYear="1988",
            ),
        ],
    )
    sections = _write(
        tmp_path / "sections.csv",
        SECTION_COLUMNS,
        [
            {
                "sectionID": "1",
                "SectionName": "Tianchecun1",
                "Formation_name": "Bancheng",
                "early_interval": "Changhsingian",
            }
        ],
    )
    db = tmp_path / "gbdb.sqlite3"
    build_index(fossils, sections, db)
    return db


class TestHelpers:
    def test_canonical_province_handles_empty_and_alias(self):
        assert _canonical_province("") is None
        assert _canonical_province(None) is None
        # The long Zhuang autonym folds onto the short spelling; an
        # unknown spelling is returned verbatim (the builder canonicalises
        # the case variants later, not here).
        assert _canonical_province("Guangxizhuangzuzizhiqu") == "Guangxi"
        assert _canonical_province("guangxi") == "guangxi"
        assert _canonical_province("Jiangsu") == "Jiangsu"

    def test_display_genus_prefers_the_original_capitalisation(self):
        # The first verbatim token that lowercases to the genus key.
        assert _display_genus("Entactinia spp.", "entactinia") == "Entactinia"
        assert _display_genus("entactinia", "entactinia") == "entactinia"
        # Genus absent from the raw name -> capitalised key.
        assert _display_genus("Unrelated text", "entactinia") == "Entactinia"

    def test_to_float_rejects_garbage(self):
        assert _to_float("1.5") == 1.5
        assert _to_float(None) is None
        assert _to_float("not a number") is None

    def test_to_int_rejects_garbage(self):
        assert _to_int("7") == 7
        assert _to_int("x") is None

    def test_fold_formation_rejects_blank_and_unknown(self):
        assert fold_formation("") is None
        assert fold_formation(None) is None
        assert fold_formation("Unknown") is None
        assert fold_formation("Formation") is None

    def test_iter_csv_rejects_an_empty_file(self, tmp_path: Path):
        empty = tmp_path / "empty.csv"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty CSV"):
            list(_iter_csv(empty, FOSSIL_COLUMNS))

    def test_iter_csv_reports_the_missing_column(self, tmp_path: Path):
        bad = _write(tmp_path / "bad.csv", ["ID", "foo"], [{"ID": "1", "foo": "2"}])
        with pytest.raises(ValueError, match="missing expected column"):
            list(_iter_csv(bad, FOSSIL_COLUMNS))

    def test_iter_csv_normalises_headers_and_blank_cells(self, tmp_path: Path):
        path = tmp_path / "rows.csv"
        path.write_text(" ID ,foo\n1,\n", encoding="utf-8")
        rows = list(_iter_csv(path, ["ID"]))
        assert rows == [{"ID": "1", "foo": ""}]


class TestRecordToDict:
    def test_taxonomy_payload_carries_attribution(self):
        tax = GBDBTaxonomy(
            name="Entactinia",
            rank="genus",
            fossil_group="Radiolaria",
            occurrence_count=2,
            formations=[],
            provinces=[],
        )
        payload = tax.to_dict()
        assert payload["attribution"] == ATTRIBUTION
        assert payload["name"] == "Entactinia"

    def test_occurrence_payload_carries_attribution(self):
        occ = GBDBOccurrence(
            species_name="Entactinia",
            province="Guangxi",
            formation="Bancheng",
            latitude=22.3,
            longitude=108.7,
            ref_year="1998",
        )
        payload = occ.to_dict()
        assert payload["attribution"] == ATTRIBUTION
        assert payload["province"] == "Guangxi"
        assert payload["species_name"] == "Entactinia"

    def test_formation_payload_carries_attribution(self):
        info = GBDBFormationInfo(
            name="Bancheng",
            aliases=[],
            occurrence_count=1,
            section_count=1,
            provinces=["Guangxi"],
            early_intervals=["Changhsingian"],
        )
        payload = info.to_dict()
        assert payload["attribution"] == ATTRIBUTION
        assert payload["name"] == "Bancheng"


class TestBuilderEdges:
    def test_build_without_sections_csv(self, tmp_path: Path):
        fossils = _write(tmp_path / "f.csv", FOSSIL_COLUMNS, [_fossil_row()])
        db = tmp_path / "out.sqlite3"
        report = build_index(fossils, None, db)
        assert report["fossil_rows"] == 1
        assert db.exists()

    def test_build_replaces_a_previous_index(self, tmp_path: Path):
        fossils = _write(tmp_path / "f.csv", FOSSIL_COLUMNS, [_fossil_row()])
        db = tmp_path / "out.sqlite3"
        build_index(fossils, None, db)
        # A stale temp file from a crashed run must not break the rebuild.
        db.with_name(db.name + ".build-tmp").write_bytes(b"stale")
        build_index(fossils, None, db)
        conn = sqlite3.connect(db)
        try:
            assert conn.execute("SELECT COUNT(*) FROM fossils").fetchone()[0] == 1
        finally:
            conn.close()

    def test_build_reports_alias_and_case_remaps(self, tmp_path: Path):
        fossils = _write(
            tmp_path / "f.csv",
            FOSSIL_COLUMNS,
            [
                _fossil_row(ID="1", Province="guangxi"),
                _fossil_row(ID="2", Province="Guangxi", Formation="Changhsing"),
            ],
        )
        report = build_index(fossils, None, tmp_path / "out.sqlite3")
        assert report["fossil_rows"] == 2
        conn = sqlite3.connect(tmp_path / "out.sqlite3")
        try:
            provinces = {r[0] for r in conn.execute("SELECT DISTINCT province FROM fossils")}
        finally:
            conn.close()
        # The case-variant remap collapses both spellings onto the
        # single entry that carries the most rows.
        assert provinces == {"guangxi"}


class TestClientErrors:
    def test_default_path_is_used_when_none_is_given(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        with pytest.raises(GBDBError):
            GBDB(None)

    def test_non_index_file_raises(self, tmp_path: Path):
        junk = tmp_path / "junk.sqlite3"
        junk.write_bytes(b"not a database")
        with pytest.raises(GBDBError, match="not a valid GBDB index"):
            GBDB(junk)

    def test_index_without_cc_by_license_only_warns(self, tmp_path: Path, caplog):
        db = tmp_path / "index.sqlite3"
        build_index(_write(tmp_path / "f.csv", FOSSIL_COLUMNS, [_fossil_row()]), None, db)
        conn = sqlite3.connect(db)
        try:
            conn.execute("UPDATE meta SET value = ? WHERE key = ?", ("MIT", "license"))
            conn.commit()
        finally:
            conn.close()
        with caplog.at_level(logging.WARNING):
            client = GBDB(db)
            try:
                assert client.meta["license"] == "MIT"
            finally:
                client.close()
        assert any("unexpected license" in r.message for r in caplog.records)

    def test_species_lookup_rejects_a_genusless_name(self, index_db: Path):
        with GBDB(index_db) as client:
            assert client.lookup_species("sp. indet.") is None
            assert client.lookup_occurrences("sp. indet.") == []

    def test_formation_lookup_rejects_unknown_names(self, index_db: Path):
        with GBDB(index_db) as client:
            assert client.lookup_formation("Unknown") is None
            assert client.lookup_formation("") is None


class TestCli:
    def test_build_subcommand(self, tmp_path: Path, capsys):
        from rlpe.gbdb import _main

        fossils = _write(tmp_path / "f.csv", FOSSIL_COLUMNS, [_fossil_row()])
        out = tmp_path / "cli.sqlite3"
        rc = _main(["build", "--fossils", str(fossils), "--out", str(out)])
        assert rc == 0
        report = json.loads(capsys.readouterr().out)
        assert report["fossil_rows"] == 1
        assert out.exists()

    def test_lookup_subcommand_prints_every_section(self, capsys, index_db: Path):
        from rlpe.gbdb import _main

        rc = _main(
            [
                "lookup",
                "--db",
                str(index_db),
                "--species",
                "Pseudoalbaillella scalprata",
                "--formation",
                "Bancheng",
                "--max",
                "1",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "meta:" in out
        assert "taxonomy:" in out
        assert "occ:" in out
        assert "formation:" in out

    def test_lookup_subcommand_handles_a_miss(self, index_db: Path, capsys):
        from rlpe.gbdb import _main

        rc = _main(["lookup", "--db", str(index_db), "--species", "Nonexistensia bogusii"])
        assert rc == 0
        assert "taxonomy: null" in capsys.readouterr().out
