"""2026-11-24 review fixes, part 2: the review workbook and the verdict ledger.

The three-colour workbook's "green = verified against the paper" was
partly circular (the value under test was itself pasted into the text
pool), the ledger-documented wrong values were marked green, Ref was
green on shape alone, and the personal-verification scripts wrote
verdicts by mutable Excel row number with a paper_id check that was
dead code — labelling them "本人逐页读PDF核对" while the reader was an
AI session. Pinned here:

  * evidence tiers: links' field values never enter a pool; only this
    panel's own text can give green, everything else is the weak tier
  * species green requires the deterministic caption parser to assign
    this figure number to the same name
  * Ref needs surname AND year attested; author stripping leaves no
    "Nakaseko &" fragments; single-bound Ma no longer dates a row
  * paper-level inheritance only for single-section papers, and for
    scans only with per-panel attestation
  * the ledger locates by stable key, refuses on paper mismatch, records
    the real reader, is idempotent, and exports gold records
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import openpyxl
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = "abc0123456789def"
FIG = f"od_plate_{PAPER}_p013_pl01"
CAPTION = (
    "Plate 1. 1-3. Canoptum poissoni Nakaseko & Nishimura, 1980, x300; "
    "4, 5. Canoptum urna Nakaseko & Nishimura, 1980. All specimens from the "
    "Sasayama section, bedded chert, Late Carnian, Albaillella cavitata Zone, "
    "Japan. Sample Fj-17."
)
GREEN, WEAK, RED, REDBG = "008000", "E2EFDA", "C00000", "FF8080"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def vf():
    return _load("vf_under_test", "production/export/verify_stage_format.py")


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def _row(panel, species, *, paper=PAPER, md=None, caption=CAPTION, pm=None):
    base_md = {
        "geology_summary": {
            "chronostratigraphy": "Late Carnian",
            "biozone": "Albaillella cavitata Zone",
            "locality": "Sasayama section",
            "country": "Japan",
            "lithology": "bedded chert",
        },
        "emit_band": "auto_accept",
    }
    base_md.update(md or {})  # replace, never merge: a test must build the row it means
    return {
        "paper_id": paper,
        "figure_id": FIG if paper == PAPER else f"od_plate_{paper}_p003_pl01",
        "panel_id": panel,
        "species": species,
        "caption_text": caption,
        "caption_snippet": caption[:60],
        "paper_metadata": pm
        or {"title": "T", "authors": ["Kuwahara H.", "Nakaseko K."], "year": 2009},
        "metadata": base_md,
    }


def _rv(vf, **over):
    """The per-row dict verify_stage_format.verify_row consumes."""
    rv = {
        "own_toks": set(),
        "page_toks": set(),
        "fixes_pre": {},
        "text_page_crop": False,
        "sp": "",
        "genus_raw": "",
        "caption": "",
        "panel_label": "",
        "species_same_method": False,
        "chrono": "",
        "stage_from": "",
        "ma_iv": None,
        "bioz": "",
        "country": "",
        "section": "",
        "sample": "",
        "lith": "",
        "formation": "",
        "fml": "",
        "odl": "",
        "ref": "",
        "row_text": "",
        "title_full": "",
        "own_text": "",
    }
    rv.update(over)
    return rv


# ---------------------------------------------------------------------------
# evidence pools
# ---------------------------------------------------------------------------


class TestEvidencePools:
    def test_link_field_values_never_enter_a_pool(self, vf):
        links = [
            {
                "country": "Brazil",
                "formation": "Rio Formation",
                "biozone": "Zona X",
                "confidence": 0.4,
                "evidence_text": "",
            }
        ]
        r = {"paper_id": "p", "metadata": {}}
        for tier in ("own", "page"):
            text = vf.build_row_text(r, {}, links, tier=tier)
            assert "brazil" not in text.lower()
            assert "rio" not in text.lower()

    def test_evidence_quote_is_weak_tier_only(self, vf):
        links = [{"locality": "x", "evidence_text": "specimens from the Kuga area"}]
        r = {"paper_id": "p", "metadata": {}}
        assert "kuga" not in vf.build_row_text(r, {}, links, tier="own").lower()
        assert "kuga" in vf.build_row_text(r, {}, links, tier="page").lower()

    def test_full_caption_is_own_tier(self, vf):
        # the species of the last figure lives beyond the old 1200-char snippet cut
        long_caption = "Plate 2. " + ("scale bar notes. " * 120) + "12. Ultrectonella tarda."
        r = {"paper_id": "p", "caption_text": long_caption, "caption_snippet": long_caption[:1200]}
        assert "tarda" not in r["caption_snippet"]
        assert "tarda" in vf.build_row_text(r, {}, [], tier="own").lower()

    def test_unknown_tier_rejected(self, vf):
        with pytest.raises(ValueError, match="evidence tier"):
            vf.build_row_text({"paper_id": "p"}, {}, [], tier="tight")

    def test_paper_index_reports_truncation(self, vf):
        pidx = vf.PaperIndex("p", max_chars=50)
        pidx.add("a" * 40)
        pidx.add("b" * 40)
        assert pidx.truncated is True
        assert pidx.full_text() == "a" * 40  # the over-budget chunk was not half-added


# ---------------------------------------------------------------------------
# marks
# ---------------------------------------------------------------------------


class TestMarks:
    def test_links_only_value_is_not_green(self, vf):
        """The review probe: no OCR, no caption, only a link field value."""
        links = [{"country": "Brazil", "confidence": 0.4, "evidence_text": ""}]
        r = {"paper_id": "p", "metadata": {}}
        page = vf.build_row_text(r, {}, links, tier="page")
        pidx = vf.PaperIndex("p")
        pidx.add(page)
        rv = _rv(vf, own_toks=set(), page_toks=vf.tokens_of(page), country="Brazil")
        marks, _, _ = vf.verify_row(rv, pidx)
        assert marks.get(4) != "g"
        assert marks.get(4) is None  # not even the weak tier: nothing in the paper says it

    def test_ledger_wrong_value_mentioned_elsewhere_is_weak_tier(self, vf):
        """Batch-1 ledger: 'Gabbs Formation' is a Nevada unit the QCI paper
        merely mentions on another page. The old pool marked it green."""
        pidx = vf.PaperIndex("p")
        other_row_page = "compare with the Gabbs Formation of New York Canyon, Nevada"
        pidx.add(other_row_page)
        rv = _rv(vf, own_toks=set(), page_toks=set(), formation="Gabbs Formation")
        marks, _, _ = vf.verify_row(rv, pidx)
        assert marks.get(13) == "p"

    def test_value_in_this_panels_own_text_is_green(self, vf):
        own = vf.build_row_text({"caption_text": CAPTION}, {}, [], tier="own")
        pidx = vf.PaperIndex("p")
        pidx.add(own)
        toks = vf.tokens_of(own)
        rv = _rv(
            vf,
            own_toks=toks,
            page_toks=toks,
            country="Japan",
            bioz="Albaillella cavitata Zone",
            section="Sasayama section",
            lith="bedded chert",
        )
        marks, _, _ = vf.verify_row(rv, pidx)
        assert (marks[4], marks[2], marks[6], marks[12]) == ("g", "g", "g", "g")

    def test_pdf_sweep_never_gives_green(self, vf):
        pidx = vf.PaperIndex("p")
        pidx.add("the locality is Kunga Island, Queen Charlotte Islands")
        rv = _rv(vf, own_toks=set(), section="Kunga Island")
        marks = {}
        vf.verify_row_pdf(rv, pidx, marks)
        assert marks.get(6) == "p"

    def test_ref_needs_surname_and_year(self, vf):
        pidx = vf.PaperIndex("p")
        pidx.add("Carter and Orchard studied radiolarians in 2007")
        assert vf.ref_mark("Smith, n.d.", set(), pidx) is None
        assert vf.ref_mark("Carter & Orchard, 2007", {"carter", "orchard", "2007"}, pidx) == "g"
        assert vf.ref_mark("Carter & Orchard, 2007", set(), pidx) == "p"
        assert vf.ref_mark("Carter & Orchard, 2007", {"carter"}, pidx) == "p"

    def test_species_green_requires_assignment(self, vf):
        """The caption assigns figs 4, 5 to C. urna. Panel 4 extracted as
        'C. poissoni' is a mis-association: its name is on the plate, but
        the figure number is not assigned to it."""
        own = vf.build_row_text({"caption_text": CAPTION}, {}, [], tier="own")
        pidx = vf.PaperIndex("p")
        pidx.add(own)
        toks = vf.tokens_of(own)

        def species_row(panel, sp):
            return _rv(
                vf,
                sp=sp,
                genus_raw=sp.split()[0],
                caption=CAPTION,
                panel_label=panel,
                own_toks=toks,
                page_toks=toks,
            )

        marks, _, _ = vf.verify_row(species_row("5", "Canoptum urna"), pidx)
        assert marks[vf.COL_SPECIES] == "g"
        marks, _, notes = vf.verify_row(species_row("4", "Canoptum poissoni"), pidx)
        assert marks[vf.COL_SPECIES] != "g"
        assert any("Canoptum urna" in n for n in notes), "the note must say who fig. 4 belongs to"

    def test_species_of_the_same_parser_is_capped_at_the_weak_tier(self, vf):
        own = vf.build_row_text({"caption_text": CAPTION}, {}, [], tier="own")
        pidx = vf.PaperIndex("p")
        pidx.add(own)
        toks = vf.tokens_of(own)
        rv = _rv(
            vf,
            sp="Canoptum urna",
            genus_raw="Canoptum",
            caption=CAPTION,
            panel_label="5",
            own_toks=toks,
            page_toks=toks,
            species_same_method=True,
        )
        marks, _, _ = vf.verify_row(rv, pidx)
        assert marks[vf.COL_SPECIES] == "p"


class TestCoordinateDetection:
    def test_three_digit_decimal_longitude(self, vf):
        # China / Japan sit east of 100°E; the old private regex only allowed \d{1,2}
        assert vf.detect_coords("Locality: 30.25°N, 120.50°E") == [(30.25, 120.5)]

    def test_dms_and_ocr_minute_tick(self, vf):
        assert vf.detect_coords("30°12′30″N, 120°30′15″E") == [(30.208333, 120.504167)]
        assert vf.detect_coords("30°12¢N, 120°30¢E") == [(30.2, 120.5)]

    def test_no_coordinates(self, vf):
        assert vf.detect_coords("Plate 1, figs 3, 5 are shown") == []

    def test_pdf_text_cache_is_versioned(self, vf, tmp_path):
        fitz = pytest.importorskip("fitz")
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Sasayama section, bedded chert")
        pdf = tmp_path / "p.pdf"
        doc.save(str(pdf))
        doc.close()
        cache = tmp_path / "cache"
        text = vf.load_pdf_text("pid1", {"pid1": [str(pdf)]}, cache)
        assert "Sasayama" in text
        assert (cache / "pid1.v2.txt").exists()
        assert not (cache / "pid1.txt").exists(), (
            "the old 500k-truncated cache format is not reused"
        )

    def test_unwritable_cache_disables_caching_not_the_reader(self, vf, tmp_path):
        # CI regression (2026-11-24): the exporter crashed the whole
        # workbook when the cache path was not writable (/home/user on a
        # GitHub runner). A failed cache write must only cost the cache.
        fitz = pytest.importorskip("fitz")
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Sasayama section, bedded chert")
        pdf = tmp_path / "p.pdf"
        doc.save(str(pdf))
        doc.close()
        blocker = tmp_path / "cache"
        blocker.write_text("this is a file, not a directory", encoding="utf-8")
        assert "Sasayama" in vf.load_pdf_text("pid2", {"pid2": [str(pdf)]}, blocker)

    def test_unmapped_papers_never_touch_the_cache_dir(self, vf, tmp_path):
        # CI regression (2026-11-24): load_pdf_text used to create the
        # DEFAULT cache directory even for a paper with no mapped PDF —
        # on the CI runner that path (/home/user/...) is unwritable and
        # the PermissionError killed the whole workbook export.
        cache_dir = tmp_path / "never-created"
        assert vf.load_pdf_text("ghost", {}, cache_dir) == ""
        assert not cache_dir.exists()


# ---------------------------------------------------------------------------
# export_stage_format
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def esf():
    return _load("esf_under_test", "production/export/export_stage_format.py")


def _prep(tmp_path: Path) -> Path:
    prep = tmp_path / "prep"
    prep.mkdir(parents=True, exist_ok=True)
    (prep / "mapping_final.json").write_text(
        json.dumps(
            {
                "mapping": {
                    "Canoptum": {
                        "verdict": "resolved_radiolarian",
                        "accepted": "Canoptum",
                        "source": "PBDB",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    con = sqlite3.connect(prep / "authority_cache.db")
    con.execute("CREATE TABLE IF NOT EXISTS lineage (name TEXT, result TEXT)")
    con.execute(
        "INSERT INTO lineage VALUES (?, ?)",
        ("Canoptum", json.dumps({"lineage": "radiolarian", "fml": "", "odl": "NASSellaria"})),
    )
    con.commit()
    con.close()
    return prep


def _run(esf, tmp_path, rows, band="all", name="book"):
    src = tmp_path / f"{name}.jsonl"
    out = tmp_path / f"{name}.xlsx"
    _write_jsonl(src, rows)
    rc = esf.main(
        [
            str(src),
            str(out),
            "--prep-dir",
            str(_prep(tmp_path)),
            "--pdf-map",
            str(tmp_path / "absent.json"),
            "--band",
            band,
        ]
    )
    return rc, out


def _rgb(color):
    """openpyxl reports alpha 00 for fonts it wrote itself and FF for
    xlsxwriter's; only the RGB part is meaningful here."""
    return str(color.rgb)[-6:].upper() if color is not None and color.rgb else None


def _cells(path, sheet, excel_row):
    ws = openpyxl.load_workbook(path)[sheet]
    out = {}
    for col in range(1, 23):
        c = ws.cell(row=excel_row, column=col)
        out[col - 1] = (
            c.value,
            _rgb(c.font.color) if c.font and c.font.color else None,
            _rgb(c.fill.fgColor) if c.fill and c.fill.fill_type else None,
        )
    return out


def _sidecar(path):
    return [
        json.loads(l)
        for l in Path(str(path) + ".marks.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def _default_rows():
    return [
        _row("1", "Canoptum poissoni Nakaseko & Nishimura, 1980"),
        _row("4", "Canoptum poissoni"),  # mis-associated
        _row("5", "Canoptum urna Nakaseko & Nishimura, 1980"),
        _row(
            "3",
            "Canoptum urna",
            md={
                "geology_summary": {},
                "geology_links": [{"country": "Brazil", "confidence": 0.4, "evidence_text": ""}],
            },
        ),
        _row(
            "6",
            "",
            md={
                "emit_band": "quarantine",
                "verification": {"reasons": ["missing:x"]},
                "geology_summary": {"chronostratigraphy": ""},
            },
        ),
    ]


class TestExportLogic:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Canoptum poissoni Nakaseko & Nishimura, 1980", "Canoptum poissoni"),
            ("Follicucullus scholasticus Ormiston & Babcock, 1979", "Follicucullus scholasticus"),
            ("Albaillella yamakitai Kuwahara et al., 1999", "Albaillella yamakitai"),
            ("Albaillella yamakitai Kuwahara et al.", "Albaillella yamakitai"),
            ("Canoptum poissoni (Nakaseko & Nishimura)", "Canoptum poissoni"),
            ("Entactinia sp.", "Entactinia sp."),
            ("Albaillella sp. A", "Albaillella sp. A"),
            ("Triassocampe nova Yao", "Triassocampe nova"),
            ("Parentactinia riedeli De Wever, 1982", "Parentactinia riedeli"),
            ("Hegleria (?) sp.", "Hegleria (?) sp."),
            ("Canoptum Poissoni", "Canoptum Poissoni"),  # OCR-capitalised epithet, not an author
            ("Canoptum Nakaseko, 1965", "Canoptum"),  # genus + bare author (year present)
            ("CANOPTUM POISSONI NAKASEKO 1965", "CANOPTUM POISSONI"),
            ("Canoptum urna Wang", "Canoptum urna"),
        ],
    )
    def test_author_stripping(self, esf, raw, expected):
        assert esf.strip_author_name(raw) == expected

    def test_single_bound_ma_does_not_date_a_row(self, esf):
        assert esf.ma_interval({}, {"ma_top": 250.0}, []) is None
        assert esf.ma_interval({}, {}, [{"ma_base": 240.0, "confidence": 0.9}]) is None
        assert esf.ma_interval({}, {"ma_top": 254.0, "ma_base": 258.0}, []) == (254.0, 258.0)
        assert esf.fnum(True) is None  # bool is an int subclass

    def test_gate_note(self, esf):
        assert esf.gate_note({"emit_band": "auto_accept"}) == "门控:自动放行"
        assert "隔离" in esf.gate_note(
            {"emit_band": "quarantine", "verification": {"reasons": ["missing:x"]}}
        )
        assert "仅注解" in esf.gate_note({"emit_band": "annotate_only"})
        assert "未验证" in esf.gate_note({})


class TestWorkbook:
    def test_all_rows_conserved_with_key_and_gate(self, esf, tmp_path):
        rows = _default_rows()
        rc, out = _run(esf, tmp_path, rows, "all", "all")
        assert rc == 0
        marks = _sidecar(out)
        assert len(marks) == len(rows)
        by_panel = {m["key"].split("|")[-1]: m for m in marks}
        assert by_panel["4"]["marks"]["15"] != "g", "a mis-associated species is never green"
        assert by_panel["5"]["marks"]["15"] == "g", "assignment-level agreement is green"
        assert "4" not in by_panel["3"]["marks"], "a links-only country value is not attested"
        wb = openpyxl.load_workbook(out)
        for ws in wb.worksheets:
            if ws.title == "说明":
                continue
            for r in range(2, ws.max_row + 1):
                note = str(ws.cell(row=r, column=22).value)
                assert note.startswith(f"ID:{PAPER}; KEY:{PAPER}|{FIG}|")
                assert "门控:" in note
        # author stripping is recorded per row
        first = _cells(out, "Carnian", marks[0]["excel_row"])
        assert first[15][0] == "Canoptum poissoni"
        assert "原鉴定尾部人名已按参考库格式删除" in first[21][0]

    def test_colours_follow_the_tiers(self, esf, tmp_path):
        rc, out = _run(esf, tmp_path, _default_rows(), "all", "colours")
        assert rc == 0
        marks = {m["key"].split("|")[-1]: m for m in _sidecar(out)}
        good = _cells(out, "Carnian", marks["1"]["excel_row"])
        assert good[4][1] == GREEN, "country printed in this panel's caption -> green font"
        mis = _cells(out, "Carnian", marks["4"]["excel_row"])
        assert mis[15][1] != GREEN
        assert "图号 4 归给 'Canoptum urna'" in mis[21][0]
        quarantined = _sidecar(out)[-1]
        assert "门控:隔离" in _cells(out, quarantined["sheet"], quarantined["excel_row"])[21][0]

    def test_band_auto_accept_ships_only_verified_rows(self, esf, tmp_path):
        rows = _default_rows()
        rc, out = _run(esf, tmp_path, rows, "auto_accept", "acc")
        assert rc == 0
        marks = _sidecar(out)
        assert {m["key"].split("|")[-1] for m in marks} == {"1", "4", "5", "3"}
        assert all("门控:自动放行" in _cells(out, m["sheet"], m["excel_row"])[21][0] for m in marks)

    def test_unstamped_rows_are_not_auto_accept(self, esf, tmp_path):
        row = _row("1", "Canoptum poissoni")
        del row["metadata"]["emit_band"]
        rc, out = _run(esf, tmp_path, [row], "auto_accept", "unstamped")
        assert rc == 0 and _sidecar(out) == []

    def test_inheritance_single_section_scan_needs_per_panel_attestation(self, esf, tmp_path):
        cap = "Plate 3. 1. Canoptum urna. Specimens from the Mino Formation."
        plain = "Plate 4. 1. Canoptum urna."
        rows = [
            # P: the formation is printed on two panels' own captions -> may be inherited
            _row(
                "1",
                "Canoptum urna",
                caption=cap,
                md={"geology_summary": {"formation": "Mino Formation"}},
            ),
            _row(
                "2",
                "Canoptum urna",
                caption=cap,
                md={"geology_summary": {"formation": "Mino Formation"}},
            ),
            _row("3", "Canoptum urna", caption=plain),
            # Q: the formation exists only as an extracted field on two rows -> NOT attested
            _row(
                "1",
                "Canoptum urna",
                paper="ffff000011112222",
                caption=plain,
                md={"geology_summary": {"formation": "Kuzu Formation"}},
            ),
            _row(
                "2",
                "Canoptum urna",
                paper="ffff000011112222",
                caption=plain,
                md={"geology_summary": {"formation": "Kuzu Formation"}},
            ),
            _row("3", "Canoptum urna", paper="ffff000011112222", caption=plain),
        ]
        rc, out = _run(esf, tmp_path, rows, "all", "inherit")
        assert rc == 0
        marks = {(m["paper_id"], m["key"].split("|")[-1]): m for m in _sidecar(out)}
        p3 = _cells(out, marks[(PAPER, "3")]["sheet"], marks[(PAPER, "3")]["excel_row"])
        q3 = _cells(
            out,
            marks[("ffff000011112222", "3")]["sheet"],
            marks[("ffff000011112222", "3")]["excel_row"],
        )
        assert p3[13][0] == "Mino Formation" and p3[13][1] == RED
        assert q3[13][0] in ("", None), "two rows sharing a field value is not corroboration"

    def test_inheritance_skipped_for_multi_section_papers(self, esf, tmp_path):
        cap = "Plate 3. 1. Canoptum urna. Specimens from the Mino Formation."
        rows = [
            _row(
                "1",
                "Canoptum urna",
                caption=cap,
                md={"geology_summary": {"formation": "Mino Formation", "locality": "A section"}},
            ),
            _row(
                "2",
                "Canoptum urna",
                caption=cap,
                md={"geology_summary": {"formation": "Mino Formation", "locality": "A section"}},
            ),
            _row(
                "3",
                "Canoptum urna",
                caption="Plate 3. 3. Canoptum urna.",
                md={"geology_summary": {"locality": "B section"}},
            ),
        ]
        rc, out = _run(esf, tmp_path, rows, "all", "multi")
        assert rc == 0
        marks = {m["key"].split("|")[-1]: m for m in _sidecar(out)}
        b = _cells(out, marks["3"]["sheet"], marks["3"]["excel_row"])
        assert b[13][0] in ("", None), "section B must not inherit section A's formation"


# ---------------------------------------------------------------------------
# personal_ledger
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pl():
    return _load("pl_under_test", "production/personal/personal_ledger.py")


def _workbook(esf, tmp_path, name="ledger"):
    """A real workbook (KEY notes written by the exporter) to apply verdicts to."""
    rows = _default_rows() + [
        _row("1", "Canoptum urna", paper="ffff000011112222", caption="Plate 9. 1. Canoptum urna."),
        _row(
            "2",
            "Canoptum urna",
            paper="ffff000011112222",
            caption="Plate 9. 2. Canoptum urna.",
            md={"geology_summary": {"chronostratigraphy": ""}},
        ),
    ]
    rows[-3] = _row(
        "6",
        "",
        caption="Plate 7. 6. Canoptum urna.",
        md={
            "emit_band": "quarantine",
            "verification": {"reasons": ["missing:x"]},
            "geology_summary": {"chronostratigraphy": ""},
        },
    )
    rc, out = _run(esf, tmp_path, rows, "all", name)
    assert rc == 0
    return out, {m["key"]: (m["sheet"], m["excel_row"]) for m in _sidecar(out)}


def _doc(pl, tmp_path, name, paper, verdicts, reader=None, batch="T1"):
    doc = {
        "paper": paper,
        "pdf": "x.pdf",
        "pages": "1-3",
        "batch": batch,
        "reader": reader or {"kind": "ai", "model": "M", "date": "2026-11-20"},
        "verdicts": verdicts,
    }
    path = tmp_path / "vd" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


class TestLocator:
    def test_key_lookup_and_paper_mismatch(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "loc")
        wb = openpyxl.load_workbook(out)
        loc = pl.Locator(wb)
        key = f"KEY:{PAPER}|{FIG}|5"
        assert loc.resolve(PAPER, figure=FIG, panel="5") == addr[key]
        assert loc.resolve("deadbeef00000000", figure=FIG, panel="5") is None
        assert loc.resolve(PAPER, figure=FIG, panel="99") is None

    def test_legacy_address_must_match_the_paper(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "legacy")
        wb = openpyxl.load_workbook(out)
        loc = pl.Locator(wb)
        other = "KEY:ffff000011112222|od_plate_ffff000011112222_p003_pl01|1"
        sheet, row = addr[other]
        # a stale row number now pointing at ANOTHER paper's row: refused
        assert loc.resolve(PAPER, sheet=sheet, row=row) is None
        assert loc.resolve("ffff000011112222", sheet=sheet, row=row) == (sheet, row)
        assert loc.resolve("ffff000011112222", sheet="No such sheet", row=2) is None
        assert loc.resolve("ffff000011112222", sheet=sheet, row=10_000) is None


class TestApplyVerdicts:
    def test_apply_by_key_records_the_real_reader(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "apply")
        doc = _doc(
            pl,
            tmp_path,
            "a.json",
            PAPER,
            [
                {
                    "figure": FIG,
                    "panel": "5",
                    "cells": {"6": ["SET", "Kunga Island", "p.3"], "4": ["GREEN", "", "title"]},
                },
            ],
        )
        res = pl.apply_docs(out, [doc], tmp_path / "ledger.csv", state_path=tmp_path / "state.json")
        assert res["counts"]["applied"] == 2 and res["counts"]["skipped"] == 0
        sheet, row = addr[f"KEY:{PAPER}|{FIG}|5"]
        cells = _cells(out, sheet, row)
        assert cells[6][0] == "Kunga Island" and cells[6][1] == RED
        assert cells[4][1] == GREEN
        note = cells[21][0]
        assert "核验:T1(AI阅读 M 2026-11-20;PDF x.pdf 页 1-3)" in note
        assert "本人" not in note
        with open(tmp_path / "ledger.csv", encoding="utf-8-sig", newline="") as fh:
            ledger = list(csv.DictReader(fh))
        assert [(r["阅读者"], r["字段"], r["判定"]) for r in ledger] == [
            ("ai", "Section", "SET"),
            ("ai", "Country", "GREEN"),
        ]
        assert ledger[0]["KEY"] == f"KEY:{PAPER}|{FIG}|5"

    def test_paper_mismatch_is_refused(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "refuse")
        key = f"KEY:{PAPER}|{FIG}|5"
        before = _cells(out, *addr[key])
        # (a) legacy address with the WRONG paper id at that row
        stale = _doc(
            pl,
            tmp_path,
            "stale.json",
            "0000000000000000",
            [{"sheet": addr[key][0], "row": addr[key][1], "cells": {"6": ["SET", "Wrong", ""]}}],
        )
        # (b) key of another paper
        wrong = _doc(
            pl,
            tmp_path,
            "wrong.json",
            "0000000000000000",
            [{"figure": FIG, "panel": "5", "cells": {"6": ["SET", "Wrong", ""]}}],
        )
        res = pl.apply_docs(out, [stale, wrong], tmp_path / "ledger.csv")
        assert res["counts"]["applied"] == 0 and res["counts"]["skipped"] == 2
        assert _cells(out, *addr[key]) == before, "a refused verdict must not touch the row"

    def test_idempotent_and_content_addressed(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "idem")
        key = f"KEY:{PAPER}|{FIG}|5"
        doc = _doc(
            pl,
            tmp_path,
            "a.json",
            PAPER,
            [{"figure": FIG, "panel": "5", "cells": {"4": ["GREEN", "", ""]}}],
        )
        state = tmp_path / "state.json"
        first = pl.apply_docs(out, [doc], tmp_path / "ledger.csv", state_path=state)
        again = pl.apply_docs(out, [doc], tmp_path / "ledger.csv", state_path=state)
        assert (first["counts"]["applied"], again["counts"]["applied"]) == (1, 0)
        assert again["counts"]["unchanged"] == 1
        note = _cells(out, *addr[key])[21][0]
        assert note.count("核验:T1") == 1
        # the reader corrects a verdict -> the file changes -> it is re-applied,
        # and the note is still not duplicated
        edited = json.loads(doc.read_text(encoding="utf-8"))
        edited["verdicts"][0]["cells"]["6"] = ["SET", "Kunga Island", "p.3"]
        doc.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
        third = pl.apply_docs(out, [doc], tmp_path / "ledger.csv", state_path=state)
        assert third["counts"]["applied"] == 2
        assert _cells(out, *addr[key])[21][0].count("核验:T1") == 1

    def test_read_sets_or_confirms_and_feeds_gold(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "read")
        k4, k6 = f"KEY:{PAPER}|{FIG}|4", f"KEY:{PAPER}|{FIG}|6"
        doc = _doc(
            pl,
            tmp_path,
            "a.json",
            PAPER,
            [
                {
                    "figure": FIG,
                    "panel": "4",
                    "cells": {"15": ["READ", "Canoptum urna", "Plate 1: figs 4,5"]},
                },
                {
                    "figure": FIG,
                    "panel": "5",
                    "cells": {"15": ["READ", "Canoptum urna", "Plate 1: figs 4,5"]},
                },
                {"figure": FIG, "panel": "6", "cells": {"15": ["REDBG", "", "text-page crop"]}},
            ],
        )
        res = pl.apply_docs(out, [doc], tmp_path / "ledger.csv")
        assert _cells(out, *addr[k4])[15][0] == "Canoptum urna"
        assert _cells(out, *addr[k4])[15][1] == RED  # was wrong -> corrected
        assert _cells(out, *addr[k6])[15][2] == REDBG
        gold = {g["verdict"]: g for g in res["gold"]}
        assert set(gold) == {"corrected", "confirmed", "wrong"}
        assert gold["corrected"]["species"] == "Canoptum urna"
        assert gold["confirmed"]["panel_id"] == "5"
        assert gold["wrong"]["species"] == "" and gold["wrong"]["panel_id"] == "6"
        assert gold["confirmed"]["source"] == "personal-ai"
        assert gold["confirmed"]["figure_id"] == FIG

    def test_infer_is_not_a_confirmation(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "infer")
        key = f"KEY:{PAPER}|{FIG}|5"
        doc = _doc(
            pl,
            tmp_path,
            "a.json",
            PAPER,
            [{"figure": FIG, "panel": "5", "cells": {"0": ["INFER", "", "paper scope"]}}],
        )
        res = pl.apply_docs(out, [doc], tmp_path / "ledger.csv")
        cell = _cells(out, *addr[key])[0]
        assert cell[1] != GREEN and res["gold"] == []

    def test_move_creates_the_target_sheet_then_relocates_by_key(self, pl, esf, tmp_path):
        out, addr = _workbook(esf, tmp_path, "move")
        k6 = f"KEY:{PAPER}|{FIG}|6"
        src_sheet, _src_row = addr[k6]
        assert "Norian" not in openpyxl.load_workbook(out).sheetnames
        doc = _doc(
            pl,
            tmp_path,
            "a.json",
            PAPER,
            [
                {
                    "figure": FIG,
                    "panel": "6",
                    "cells": {"0": ["SET", "Norian", "p.2"]},
                    "move_to": "Norian",
                },
            ],
        )
        res = pl.apply_docs(out, [doc], tmp_path / "ledger.csv")
        assert res["counts"]["moved"] == 1
        wb = openpyxl.load_workbook(out)
        key6 = f"KEY:{PAPER}|{FIG}|6"
        notes = lambda ws, r: str(ws.cell(row=r, column=22).value or "")  # noqa: E731
        assert not any(key6 in notes(wb[src_sheet], r) for r in range(2, wb[src_sheet].max_row + 1))
        assert wb["Norian"].cell(row=1, column=1).value == "Modified stage", (
            "header is carried over"
        )
        loc = pl.Locator(wb)
        new_addr = loc.resolve(PAPER, figure=FIG, panel="6")
        assert new_addr is not None and new_addr[0] == "Norian"
        assert _cells(out, *new_addr)[0][0] == "Norian"
        # a second verdict finds the moved row by key at its new address
        doc2 = _doc(
            pl,
            tmp_path,
            "b.json",
            PAPER,
            [{"figure": FIG, "panel": "6", "cells": {"4": ["GREEN", "", ""]}}],
            batch="T2",
        )
        res2 = pl.apply_docs(out, [doc2], tmp_path / "ledger.csv")
        assert res2["counts"]["applied"] == 1 and res2["counts"]["skipped"] == 0
        assert _cells(out, *new_addr)[4][1] == GREEN

    def test_reader_wording(self, pl):
        ai = pl.reader_mark({"kind": "ai", "model": "M"}, "B", "x.pdf", "3")
        human = pl.reader_mark({"kind": "human"}, "B", "x.pdf", "3")
        undeclared = pl.reader_mark(None, "B", "x.pdf", "")
        assert "AI阅读 M" in ai and "本人" not in ai
        assert "人工逐页读PDF核对" in human
        assert "阅读者未声明" in undeclared and "本人" not in undeclared

    def test_relabel_notes(self, pl, esf, tmp_path):
        out, _ = _workbook(esf, tmp_path, "relabel")
        wb = openpyxl.load_workbook(out)
        ws = wb["Carnian"]
        ws.cell(row=2, column=22).value = (
            str(ws.cell(row=2, column=22).value) + "; 亲验批1(2026-11-17,本人逐页读PDF核对)"
        )
        wb.save(out)
        n = pl.relabel_notes(
            out, "亲验批1(2026-11-17,本人逐页读PDF核对)", "核验:批1(AI阅读,2026-11-17)"
        )
        assert n == 1
        note = str(openpyxl.load_workbook(out)["Carnian"].cell(row=2, column=22).value)
        assert "本人" not in note and "AI阅读" in note


class TestBatch1Tables:
    def test_verdict_tables_build_documents_with_an_ai_reader(self):
        mod = _load("batch1_under_test", "production/personal/personal_verify_batch1.py")
        docs = mod.build_docs()
        assert len(docs) == 3
        by_tag = {d["paper"]: d for d in docs}
        assert all(d["reader"]["kind"] == "ai" for d in docs)
        carter = by_tag[mod.PAPERS["Carter2007"]["pid"]]["verdicts"]
        # the stage verdict rests on "the paper covers late Norian–Rhaetian":
        # an inference from paper scope, not a per-row confirmation
        assert all(v["cells"]["0"][0] == "INFER" for v in carter)
        gonc = by_tag[mod.PAPERS["Goncuoglu2007"]["pid"]]["verdicts"]
        assert sum(1 for v in gonc if v.get("move_to") == "Mississippian") == 4
        tamba = by_tag[mod.PAPERS["Tamba2009"]["pid"]]["verdicts"]
        assert all(v["cells"]["15"][0] == "READ" for v in tamba if "15" in v["cells"])

    def test_batch1b_is_retired(self):
        mod = _load("batch1b_under_test", "production/personal/personal_verify_batch1b.py")
        assert mod.main() == 1
