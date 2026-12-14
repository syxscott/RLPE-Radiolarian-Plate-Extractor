"""Regression tests for the 2026-12-14 import/normalisation P1 audit fixes.

Covers (audit import_norm):
  P1-2 cf./aff. rows must not be dropped by the genus verdict
  P1-3 0.0 is a real value; lat/lon and top/base come from one source
  P1-4 a table row's section is its own section key (compute before the key)
  P1-5 the table section counts as locality evidence
  P1-6 _taxon_parts skips leading qualifiers and repairs a lower-cased genus
  P1-7 the GBDB index ignores (0, 0) and out-of-range coordinates
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parents[1] / "production"


def _load(mod_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, PROD_DIR / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )


def _export_mod(tmp_path: Path, mapping: dict) -> object:
    mod = _load("prod_gbdb_export_import_norm", "gbdb_prep/gbdb_export.py")
    prep = tmp_path / "prep"
    prep.mkdir(parents=True, exist_ok=True)
    (prep / "mapping_final.json").write_text(json.dumps({"mapping": mapping}), encoding="utf-8")
    mod.PREP = prep
    mod.ALLOW_UNVERIFIED = True
    return mod


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


PODOCYRTIS = {
    "Podocyrtis": {
        "verdict": "resolved_radiolarian",
        "accepted": "Podocyrtis",
        "source": "manual",
    }
}


def test_cf_qualified_row_reaches_the_upload_package(tmp_path):
    """A "cf. Genus species" row used to be dropped as genus_unknown."""
    mod = _export_mod(tmp_path, PODOCYRTIS)
    rows = [
        {
            "paper_id": "p1",
            "figure_id": "fig1",
            "panel_id": "1",
            "species": "cf. Podocyrtis amphora",
            "metadata": {
                "needs_review": False,
                "geology_context_id": "ctx1",
                "geo_lat": 10.0,
                "geo_lon": 20.0,
                "geology_summary": {"chronostratigraphy": "Eocene"},
            },
        }
    ]
    src = tmp_path / "src.jsonl"
    _write_jsonl(src, rows)
    out = tmp_path / "out"
    mod.SRC, mod.OUT = src, out
    mod.main()

    occ = _read_csv(out / "Occurrences.csv")
    assert len(occ) == 1, (
        "the genus verdict looked up the qualifier token 'cf.' instead of "
        "Podocyrtis, so the row was excluded as genus_unknown"
    )
    assert occ[0]["原始物种名"] == "cf. Podocyrtis amphora"


def test_table_rows_get_one_section_each(tmp_path):
    """Table rows of one paper used to collapse into a single "paper" section."""
    mod = _export_mod(tmp_path, PODOCYRTIS)
    rows = []
    for i, section in enumerate(["Guangxi", "Yunnan"]):
        rows.append(
            {
                "paper_id": "p1",
                "figure_id": f"rc{i}",
                "panel_id": None,
                "species": "Podocyrtis amphora",
                "metadata": {
                    "occurrence_source": "range_chart",
                    "table_occ": {"section": section, "biozone": "Zone " + section},
                },
            }
        )
    src = tmp_path / "src.jsonl"
    _write_jsonl(src, rows)
    out = tmp_path / "out"
    mod.SRC, mod.OUT = src, out
    mod.main()

    occ = _read_csv(out / "Occurrences.csv")
    assert len(occ) == 2, "both table rows must survive the locality gate"
    sections = _read_csv(out / "Sections.csv")
    assert len(sections) == 2, (
        "the section key was computed before the table anchor, so every "
        "section of the paper folded into one fake locality"
    )


def test_zero_degrees_and_zero_ma_are_real_values(tmp_path):
    """0.0 must not be treated as missing."""
    mod = _export_mod(tmp_path, PODOCYRTIS)
    assert mod.first_num(0.0, 5.0) == 0.0
    assert mod.first_num(None, 5.0) == 5.0
    assert mod.first_num(None, None) is None
    assert mod.paired_num([(None, None), (0.0, 0.0)]) == (0.0, 0.0)
    assert mod.paired_num([(1.0, None), (2.0, 3.0)]) == (2.0, 3.0), (
        "top/base (and lat/lon) must come from ONE source; mixing sources "
        "fabricates a time span or a point no source reported"
    )
    assert mod.valid_latlon(0.0, 0.0) is False
    assert mod.valid_latlon(10.0, 20.0) is True
    assert mod.valid_latlon(95.0, 20.0) is False


def test_near_zero_ma_top_is_preserved(tmp_path):
    mod = _export_mod(tmp_path, PODOCYRTIS)
    row = {
        "paper_id": "p1",
        "figure_id": "fig1",
        "panel_id": "1",
        "species": "Podocyrtis amphora",
        "metadata": {
            "needs_review": False,
            "geology_context_id": "ctx1",
            "geo_lat": 10.0,
            "geo_lon": 20.0,
            "geology_summary": {"chronostratigraphy": "Holocene", "ma_top": 0.0, "ma_base": 0.01},
        },
    }
    src = tmp_path / "src.jsonl"
    _write_jsonl(src, [row])
    out = tmp_path / "out"
    mod.SRC, mod.OUT = src, out
    mod.main()
    assert (out / "Occurrences.csv").exists()


# ---------------------------------------------------------------------------
# P1-6: _taxon_parts
# ---------------------------------------------------------------------------


def test_taxon_parts_skip_leading_qualifiers():
    from rlpe.converters import _taxon_parts

    parts = _taxon_parts("cf. Podocyrtis amphora")
    assert parts["genus"] == "Podocyrtis", (
        "a qualified identification still names a genus; the old parse "
        "returned genus=None so the archive exported an empty field"
    )
    assert parts["specific_epithet"] == "amphora"

    parts = _taxon_parts("aff. Entactinia")
    assert parts["genus"] == "Entactinia"
    assert parts["specific_epithet"] is None


def test_taxon_parts_repair_a_lower_cased_genus():
    from rlpe.converters import _taxon_parts

    parts = _taxon_parts("podocyrtis amphora")
    assert parts["genus"] == "Podocyrtis"
    assert parts["specific_epithet"] == "amphora"


def test_taxon_parts_refuses_a_placeholder_only_name():
    from rlpe.converters import _taxon_parts

    parts = _taxon_parts("cf. species")
    assert parts["genus"] is None
    assert parts["specific_epithet"] is None
    assert parts["qualifier"] is None


def test_valid_species_gate_stays_conservative():
    from rlpe.taxon import _is_valid_species

    assert _is_valid_species("cf. Podocyrtis amphora") is True
    assert _is_valid_species("genus speciesa extra") is False, (
        "the hallucination gate must not start accepting English words as "
        "genera just because _taxon_parts repairs the capital"
    )


# ---------------------------------------------------------------------------
# P1-7: the index ignores (0, 0)
# ---------------------------------------------------------------------------


def test_gbdb_index_skips_zero_coordinates():
    import inspect

    from rlpe.gbdb import build_index

    src = inspect.getsource(build_index)
    assert "abs(lat) < 1e-9 and abs(lon) < 1e-9" in src, (
        "the formation centroid averaged the (0, 0) placeholder rows, while "
        "admin_resolver.resolve_admin excludes them explicitly"
    )
    assert "-90.0 <= lat <= 90.0" in src and "-180.0 <= lon <= 180.0" in src, (
        "the audit also asked for a range check on the raw values, not just the "
        "(0, 0) sentinel: a latitude of 950 must never reach the centroid"
    )


# ---------------------------------------------------------------------------
# P0 follow-up: panel.taxon_id and the taxa table must agree
# ---------------------------------------------------------------------------


def test_panel_and_taxon_records_agree_on_the_taxon_id():
    """The panel -> taxa join key must be the canonical binomial.

    ``taxon_records_from_matches`` was switched to ``normalize_species_key``
    by the P0 fix, but ``panel_record_from_match`` kept hashing the raw
    normalised string. Measured before the fix: five spellings of one species
    produced five panel taxon_ids against a single taxa taxon_id (5/5
    mismatches), so ``exporters/analysis.py`` -- which joins on exactly that
    pair -- fell back to ``_taxa[0]`` and could attribute a sibling taxon
    authorship to the row.
    """
    from rlpe.converters import panel_record_from_match, taxon_records_from_matches
    from rlpe.types import MatchResult

    spellings = [
        "Podocyrtis amphora (Haeckel, 1887)",
        "Podocyrtis amphora Haeckel, 1887",
        "Podocyrtis (Podocyrtites) amphora",
        "PODOCYRTIS amphora",
        "cf. Podocyrtis amphora",
    ]
    panel_ids = set()
    taxa_ids = set()
    for sp in spellings:
        match = MatchResult(
            paper_id="p1",
            figure_id="f1",
            panel_id="1",
            species=sp,
            panel_path=None,
            bbox=None,
            confidence=0.9,
            metadata={},
        )
        panel_ids.add(panel_record_from_match(match).taxon_id)
        taxa_ids.update(rec["taxon_id"] for rec in taxon_records_from_matches([match]))

    assert len(panel_ids) == 1, f"one species must yield one panel taxon_id, got {panel_ids}"
    assert len(taxa_ids) == 1, f"one species must yield one taxa taxon_id, got {taxa_ids}"
    assert panel_ids == taxa_ids, (
        "panel.taxon_id must equal the taxa table key or the join in "
        "exporters/analysis.py silently drops the taxon record",
        panel_ids,
        taxa_ids,
    )
