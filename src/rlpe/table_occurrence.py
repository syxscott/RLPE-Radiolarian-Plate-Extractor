"""Table-type paper → occurrence rows (W1 A13.5, 2026-11-01).

Why: the corpus survey (``scripts/eval/corpus_composition.py``, seed
20261101) measured ~15.5% of the production corpus as *table papers*
— species lists / stratigraphic range charts with NO specimen
micrographs (e.g. Bak & Bak 2019: 26 taxa × section × formation ×
age, all in born-digital tables). These are the highest-quality GBDB
feedstock in the corpus (no OCR risk, structured ages, named
sections), and the pipeline already extracts them
(``range_chart_extractor`` → ``RunOutput.range_charts``) — what was
missing is the BRIDGE that turns chart rows into occurrence rows the
exporters and ``production/gbdb_prep/gbdb_export.py`` can consume.

Design constraints:
- rows are matches.jsonl-compatible dicts (paper_id / figure_id /
  panel_id / species / metadata) so downstream readers need no new
  schema;
- ``figure_id`` uses the reserved ``_table_occ`` prefix so stub-row
  filters (``export_common.is_stub_row``) and the review UI can tell
  them apart from panel rows at a glance — it is NOT a failure marker
  (unlike ``_ingestion_*``);
- every row keeps provenance: source chart figure_id, section,
  numeric Ma bounds, biozone, chart confidence;
- species rows with NO usable stratigraphic anchor (no section, no
  Ma, no biozone) are dropped and counted, not silently emitted —
  a GBDB occurrence without locality/age context is rejected
  downstream anyway (gbdb_export's hard rule).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

TABLE_OCC_PREFIX = "_table_occ"

# Biozone strings that carry no information ("undetermined", "—").
_EMPTY_ZONE_RE = re.compile(r"^(?:[-—?]+|n/?a|none|undet\.?|undetermined|indet\.?)$", re.I)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    return "" if _EMPTY_ZONE_RE.match(s) else s


def _ma(value: Any) -> float | None:
    """Coerce a chart Ma cell to a finite float in a plausible range."""
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    # Plausible Phanerozoic window; chart axes in ka (e.g. 12500) or
    # mixed-up units are rejected rather than mis-stamped.
    if not 0.0 <= f <= 5500.0:
        return None
    return f


def rows_from_range_charts(
    paper_id: str,
    charts: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convert ``RunOutput.range_charts`` dicts into occurrence rows.

    Returns ``(rows, stats)``; ``stats`` counts emitted / dropped
    rows so the caller can log coverage honestly.
    """
    rows: list[dict[str, Any]] = []
    stats = {"charts_seen": 0, "emitted": 0, "dropped_no_anchor": 0, "dropped_no_species": 0}
    seq = 0
    for chart in charts:
        if not isinstance(chart, dict):
            continue
        stats["charts_seen"] += 1
        source_figure = _clean(chart.get("figure_id"))
        chart_conf = chart.get("confidence")
        chart_conf_f = None
        try:
            chart_conf_f = float(chart_conf) if chart_conf is not None else None
        except (TypeError, ValueError):
            chart_conf_f = None
        # 2026-11-24: keep the chart image and caption on every row so a
        # second model can re-read the cell (run_consensus --select
        # eligible). Without an image a table row could never earn the
        # identity evidence the claim-aware gate requires.
        chart_image = _clean(chart.get("image_path"))
        chart_caption = _clean(chart.get("caption"))
        for r in chart.get("species_ranges") or []:
            if not isinstance(r, dict):
                continue
            species = _clean(r.get("species"))
            if not species:
                stats["dropped_no_species"] += 1
                continue
            section = _clean(r.get("section"))
            top_ma = _ma(r.get("range_top_ma"))
            base_ma = _ma(r.get("range_base_ma"))
            biozone = _clean(r.get("biozone"))
            if section == "" and top_ma is None and base_ma is None and biozone == "":
                # No stratigraphic anchor at all — unusable downstream.
                stats["dropped_no_anchor"] += 1
                continue
            seq += 1
            try:
                conf = float(r.get("confidence"))
            except (TypeError, ValueError):
                conf = None
            if conf is not None and not 0.0 < conf <= 1.0:
                conf = None
            table_occ: dict[str, Any] = {
                "section": section,
                "range_top_ma": top_ma,
                "range_base_ma": base_ma,
                "biozone": biozone,
            }
            md: dict[str, Any] = {
                "occurrence_source": "range_chart",
                "source_figure_id": source_figure,
                "table_occ": table_occ,
            }
            if chart_conf_f is not None:
                table_occ["chart_confidence"] = chart_conf_f
            if conf is not None:
                md["confidence"] = conf
            if chart_caption:
                md["caption"] = chart_caption[:2000]
            rows.append(
                {
                    "paper_id": paper_id,
                    "figure_id": f"{TABLE_OCC_PREFIX}_{seq:04d}",
                    "panel_id": None,
                    "species": species,
                    "panel_path": None,
                    "chart_path": chart_image or None,
                    "bbox": None,
                    "metadata": md,
                }
            )
            stats["emitted"] += 1
    return rows, stats


def is_table_occurrence_row(row: dict[str, Any]) -> bool:
    """True for A13.5 occurrence rows (``figure_id`` reserved prefix)."""
    fid = row.get("figure_id") or ""
    return str(fid).startswith(TABLE_OCC_PREFIX)


def merge_occurrence_rows(
    panel_rows: list[dict[str, Any]],
    occurrence_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Append occurrence rows after panel rows, de-duplicated.

    Dedup key: (paper_id, species, section, biozone, ma pair) — two
    charts in one paper often repeat the same species-section pair;
    the merged stream must not double-count them for GBDB.
    Returns ``(merged, n_dropped_duplicates)``.
    """

    def _occ_key(row: dict[str, Any]) -> tuple:
        occ = (row.get("metadata") or {}).get("table_occ", {}) or {}
        return (
            row.get("paper_id"),
            (row.get("species") or "").strip().lower(),
            str(occ.get("section", "")).strip().lower(),
            str(occ.get("biozone", "")).strip().lower(),
            occ.get("range_top_ma"),
            occ.get("range_base_ma"),
        )

    out: list[dict[str, Any]] = list(panel_rows)
    # 2026-12-14 (import_norm P2-10): ``seen`` used to be filled from the
    # occurrence rows only, so an occurrence row that repeats a PANEL row was
    # appended as well and every downstream GBDB count saw that species twice
    # for the paper. Seed the key set from the panel rows too; only occurrence
    # rows are ever filtered out here, so the panel rows keep their exact
    # previous order and multiplicities.
    #
    # Scope note (verified by grep, not assumed): ``table_occ`` is written by
    # this module only — panel rows never carry a section / biozone / Ma
    # pair, so the blank stratigraphy in their key is what a duplicate must
    # also leave blank to match. An occurrence row that DOES carry stratigraphy
    # is kept: it says something the plate row does not, and silently dropping
    # it would trade a double count for a missing record.
    seen: set[tuple] = {_occ_key(r) for r in panel_rows}
    n_dup = 0
    for row in occurrence_rows:
        key = _occ_key(row)
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        out.append(row)
    return out, n_dup


def to_gbdb_shape(row: dict[str, Any]) -> dict[str, Any]:
    """Project an occurrence row onto GBDB's fossil-table fields.

    Field-for-field with the columns ``production/gbdb_prep/
    gbdb_export.py`` submits (the 18 ``_FOSSIL_COLUMNS`` RLPE
    ingests). Fields RLPE cannot provide (Province/County/Village/
    Depth) stay empty strings — the A13 admin resolver fills them.
    """
    md = row.get("metadata") or {}
    occ = md.get("table_occ", {})
    paper = md.get("paper_metadata") or {}
    top_ma, base_ma = occ.get("range_top_ma"), occ.get("range_base_ma")
    age_text = _clean(occ.get("biozone"))
    return {
        "fossil species": row.get("species") or "",
        "FossilGroup": "Radiolaria",
        "SectionName": occ.get("section", ""),
        "Country": "",
        "Province": "",
        "County": "",
        "Village": "",
        "LongitudeDecimal": "",
        "LatitudeDecimal": "",
        "Formation": _clean(md.get("formation")),
        "Lithology": "",
        "Depth": "",
        "RefAuthorInfo": _clean(paper.get("authors")),
        "RefPublicationYear": _clean(paper.get("year")),
        "RefTitle": _clean(paper.get("title")),
        "RefJournalOrBookTitle": _clean(paper.get("journal")),
        # RLPE extensions kept alongside (GBDB has no slot for these;
        # they ride in the submission package's audit columns):
        "_rlpe_age_ma": ([top_ma, base_ma] if top_ma is not None or base_ma is not None else None),
        "_rlpe_age_text": age_text,
        "_rlpe_source_figure_id": md.get("source_figure_id", ""),
        "_rlpe_occurrence_id": row.get("figure_id", ""),
    }
