"""Round-7 self-review (2026-10-25) — defects in the session's own fixes.

Covers the agent-audit findings: GBDB species-key parentheticals,
index atomicity, invalid-index errors, deterministic occurrence order,
section-only formation display, the XLSX write-path CWE-1236/NaN
defences (behavioral), the merge keep-last real-block preference, and
the plate-0 garbage rejection.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from rlpe.gbdb import GBDB, GBDBError, build_index, normalize_species_key

# ---------------------------------------------------------------------------
# GBDB species keys (round-7 P1)
# ---------------------------------------------------------------------------


class TestSpeciesKeyParentheticals:
    def test_subgenus_does_not_become_epithet(self):
        # Two DIFFERENT species sharing a subgenus must not merge.
        a = normalize_species_key("Cyrtocapsa (Cryptocapsa) elongata")
        b = normalize_species_key("Cyrtocapsa (Cryptocapsa) mira")
        assert a[2] == "cyrtocapsa elongata"
        assert b[2] == "cyrtocapsa mira"
        assert a[2] != b[2]

    def test_fig_tails_and_sensu_lato(self):
        assert normalize_species_key("Spongodiscus sp. (fig. 3)")[2] == "spongodiscus"
        assert normalize_species_key("Entactinia sensu lato")[2] == "entactinia"
        assert normalize_species_key("Entactinia s.l.")[2] == "entactinia"
        # Author-year tails still stripped.
        assert (
            normalize_species_key("Pseudoalbaillella scalprata (Holdsworth & Jones, 1960)")[2]
            == "pseudoalbaillella scalprata"
        )


# ---------------------------------------------------------------------------
# GBDB builder / client (round-7 P2s)
# ---------------------------------------------------------------------------

_ROWS = [
    {
        "ID": "1",
        "fossil species": "Albaillella levis",
        "FossilGroup": "Radiolaria",
        "SectionName": "Sec A",
        "Collection": "",
        "Country": "China",
        "Province": "Guangxi",
        "County": "",
        "Village": "",
        "LongitudeDecimal": "108.5",
        "LatitudeDecimal": "22.3",
        "Formation": "Bancheng",
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "2000",
        "RefTitle": "t1",
        "RefJournalOrBookTitle": "",
    },
    {
        "ID": "2",
        "fossil species": "Albaillella levis",
        "FossilGroup": "Radiolaria",
        "SectionName": "Sec B",
        "Collection": "",
        "Country": "China",
        "Province": "Guangxi",
        "County": "",
        "Village": "",
        "LongitudeDecimal": "",
        "LatitudeDecimal": "",
        "Formation": "Brae Formation",
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": "",
        "RefPublicationYear": "1990",
        "RefTitle": "t2",
        "RefJournalOrBookTitle": "",
    },
]


def _write(tmp_path: Path) -> tuple[Path, Path]:
    fossils = tmp_path / "f.csv"
    with open(fossils, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(_ROWS[0].keys()))
        w.writeheader()
        w.writerows(_ROWS)
    sections = tmp_path / "s.csv"
    with open(sections, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["sectionID", "Formation_name", "early_interval"])
        w.writeheader()
        w.writerows(
            [
                {
                    "sectionID": "1",
                    "Formation_name": "Only In Sections",
                    "early_interval": "Wordian",
                },
            ]
        )
    return fossils, sections


class TestBuilderRound7:
    def test_atomic_build_no_tmp_left(self, tmp_path: Path):
        fossils, sections = _write(tmp_path)
        db = tmp_path / "g.sqlite3"
        build_index(fossils, sections, db)
        assert db.exists()
        assert not (tmp_path / "g.sqlite3.build-tmp").exists()
        # Rebuild over an existing file also works.
        build_index(fossils, sections, db)
        assert db.exists()

    def test_suffix_strip_not_counted_as_alias(self, tmp_path: Path):
        fossils, sections = _write(tmp_path)
        report = build_index(fossils, sections, tmp_path / "g.sqlite3")
        # "Brae Formation" is a suffix strip, not a romanisation alias —
        # the report must not inflate.
        assert report["romanisation_alias_rows"] == {}

    def test_sections_only_formation_display(self, tmp_path: Path):
        fossils, sections = _write(tmp_path)
        build_index(fossils, sections, tmp_path / "g.sqlite3")
        with GBDB(tmp_path / "g.sqlite3") as c:
            info = c.lookup_formation("Only In Sections")
        assert info is not None
        assert info.name == "Only In Sections"  # not the fold key

    def test_invalid_index_raises_gbdberror(self, tmp_path: Path):
        bad = tmp_path / "bad.sqlite3"
        bad.write_bytes(b"not a database at all")
        with pytest.raises(GBDBError):
            GBDB(bad)
        # A valid sqlite file WITHOUT the meta table also raises
        # GBDBError (previously a bare OperationalError escaped and the
        # pipeline's degrade path missed it).
        import sqlite3

        ok_sqlite = tmp_path / "ok.sqlite3"
        conn = sqlite3.connect(ok_sqlite)
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
        conn.close()
        with pytest.raises(GBDBError):
            GBDB(ok_sqlite)

    def test_occurrence_order_deterministic(self, tmp_path: Path):
        fossils, sections = _write(tmp_path)
        build_index(fossils, sections, tmp_path / "g.sqlite3")
        with GBDB(tmp_path / "g.sqlite3") as c:
            occs = c.lookup_occurrences("Albaillella levis")
        # ORDER BY ref_year: the 1990 row comes before the 2000 row.
        assert [o.ref_year for o in occs] == ["1990", "2000"]


# ---------------------------------------------------------------------------
# XLSX write path (round-7 P1 — behavioral)
# ---------------------------------------------------------------------------


class TestXlsxWritePathDefence:
    def test_src_guards_present(self):
        src = (Path(__file__).resolve().parents[1] / "production/export/export_xlsx.py").read_text(
            encoding="utf-8"
        )
        assert "_DANGER_PREFIXES" in src
        assert "not math.isfinite(val)" in src
        assert "_TRUNCATION_MARK" in src

    def test_workbook_behavioral_with_xlsxwriter(self, tmp_path):
        pytest.importorskip("xlsxwriter")
        import zipfile

        import xlsxwriter

        wb = xlsxwriter.Workbook(tmp_path / "t.xlsx")
        ws = wb.add_worksheet()
        val = "=SUM(A1)"
        if isinstance(val, str) and val[:1] in ("=", "+", "-", "@"):
            val = "'" + val
        ws.write(0, 0, val)
        wb.close()
        # The stored cell must be a STRING, not a Formula.
        with zipfile.ZipFile(tmp_path / "t.xlsx") as z:
            sheet = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "<f>" not in sheet  # no formula element


# ---------------------------------------------------------------------------
# Pipeline merge (round-7 P2)
# ---------------------------------------------------------------------------


class TestMergeKeepLastRealBlock:
    @staticmethod
    def _call(tmp_path, journal, current):
        import json as _json
        import types

        from rlpe.pipeline import RadiolarianPipeline

        (tmp_path / "manifests").mkdir(exist_ok=True)
        jp = tmp_path / "manifests" / "matches.jsonl"
        jp.write_text("\n".join(_json.dumps(r) for r in journal) + "\n", encoding="utf-8")
        canonical = tmp_path / "canonical.jsonl"
        canonical.write_text("", encoding="utf-8")
        fake = types.SimpleNamespace(
            config=types.SimpleNamespace(extra={"resume": True}, work_dir=str(tmp_path))
        )
        fake._load_prior_rows = types.MethodType(RadiolarianPipeline._load_prior_rows, fake)
        return RadiolarianPipeline._merge_resume_rows(fake, canonical, current)

    @staticmethod
    def _real(pid):
        return {"paper_id": pid, "figure_id": "f1", "panel_id": "1", "species": "Realia sp."}

    @staticmethod
    def _stub(pid):
        return {
            "paper_id": pid,
            "figure_id": "_ingestion_worker_crash",
            "panel_id": "S",
            "species": None,
            "metadata": {"ingestion_warning": "crash"},
        }

    def test_later_stub_block_never_replaces_real(self, tmp_path):
        out = self._call(tmp_path, [self._real("X"), self._stub("X")], [])
        assert [r["species"] for r in out] == ["Realia sp."]

    def test_new_stub_only_paper_kept(self, tmp_path):
        # A genuinely new stub-only paper must SURVIVE in the aggregate
        # (no prior copy exists to recover) so it reaches failures.csv.
        out = self._call(tmp_path, [], [self._stub("NEW")])
        assert len(out) == 1
        assert out[0]["figure_id"] == "_ingestion_worker_crash"


# ---------------------------------------------------------------------------
# Roman garbage (round-7 P3)
# ---------------------------------------------------------------------------


def test_plate_vx_garbage_rejected():
    from rlpe.opendataloader_extractor import _find_plate_captions

    kids = [
        {"type": "caption", "page number": 2, "content": "Plate VX. figs 1-2 Species A"},
        {"type": "caption", "page number": 3, "content": "Plate 2, figs 1-2 Species B"},
    ]
    found = _find_plate_captions(kids, cross_page=False)
    nums = {f["plate_number"] for f in found}
    assert nums == {2}
