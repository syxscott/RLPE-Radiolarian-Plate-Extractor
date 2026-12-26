"""Read-only JSONL, CSV, and Excel exports for annotation state."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from .image_export import image_filenames_for_document
from .models import AnnotationState, ValidationIssue
from .naming import (
    card_figure_fields,
    card_taxon_name,
    card_taxon_parts,
    image_filename_map,
)
from .validation import validate_state

_SPECIMEN_COLUMNS = (
    "document_id",
    "revision",
    "specimen_id",
    "page_id",
    "region_id",
    "source_paper",
    "image_filename",
    "author",
    "family",
    "genus",
    "species",
    "figure_label",
    "specimen_number",
    "taxon",
    "taxon_verbatim",
    "taxon_normalized",
    "rank",
    "qualifier",
    "morphotype",
    "age_range",
    "occurrence",
    "locality",
    "lithology",
    "measurement",
    "table_cell",
    "other",
    "scale_value",
    "scale_unit",
    "geo_context_id",
    "image_verified",
    "notes",
    "created_at",
    "updated_at",
)
_EVIDENCE_COLUMNS = (
    "document_id",
    "evidence_id",
    "specimen_id",
    "page_id",
    "region_id",
    "text_anchor_id",
    "geo_context_id",
    "source_kind",
    "chart_type",
    "data_type",
    "value_json",
    "unit",
    "source_note",
    "created_at",
    "updated_at",
)
_GEO_CONTEXT_COLUMNS = (
    "document_id",
    "geo_context_id",
    "section",
    "formation",
    "member",
    "bed",
    "sample",
    "country",
    "region",
    "longitude",
    "latitude",
    "stage",
    "notes",
    "created_at",
    "updated_at",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _json_text(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _string_reference(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _taxon_parts(card: dict[str, Any]) -> tuple[str, str, str]:
    return card_taxon_parts(card)


def _taxon_name(card: dict[str, Any]) -> str:
    return card_taxon_name(card)


def _figure_fields(card: dict[str, Any]) -> tuple[str, str]:
    return card_figure_fields(card)


def _evidence_row(
    state: AnnotationState,
    evidence_id: str,
    evidence: dict[str, Any],
    specimen_id: str | None = None,
) -> dict[str, Any]:
    row = deepcopy(evidence)
    row["evidence_id"] = evidence_id
    row["specimen_id"] = _string_reference(evidence.get("specimen_id", specimen_id))
    row["region_id"] = _string_reference(row.get("region_id"))
    row["text_anchor_id"] = _string_reference(row.get("text_anchor_id"))
    row["geo_context_id"] = _string_reference(row.get("geo_context_id"))

    page_id = row.get("page_id")
    if not page_id and row["region_id"]:
        page_id = state.regions.get(row["region_id"], {}).get("page_id")
    if not page_id and row["text_anchor_id"]:
        page_id = state.text_anchors.get(row["text_anchor_id"], {}).get("page_id")
    if not page_id and row["specimen_id"]:
        card = state.specimen_cards.get(row["specimen_id"], {})
        page_id = card.get("page_id")
        card_region_id = _string_reference(card.get("region_id"))
        if not page_id and card_region_id:
            page_id = state.regions.get(card_region_id, {}).get("page_id")
    row["page_id"] = page_id
    if not row["geo_context_id"] and row["specimen_id"]:
        card = state.specimen_cards.get(row["specimen_id"], {})
        card_geo_context_id = _string_reference(card.get("geo_context_id"))
        if card_geo_context_id:
            row["geo_context_id"] = card_geo_context_id
        elif card.get("geo_context_snapshot"):
            row["geo_context_id"] = f"snapshot:{row['specimen_id']}"
    return row


def _build_jsonl_rows(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
    pdf_path: Path | None = None,
) -> list[dict[str, Any]]:
    filenames = (
        image_filenames_for_document(
            state, pdf_path, author_year=author_year, source_paper=source_paper
        )
        if pdf_path is not None
        else image_filename_map(state, author_year=author_year, source_paper=source_paper)
    )
    rows: list[dict[str, Any]] = []
    for specimen_id, card in sorted(state.specimen_cards.items()):
        region_id = _string_reference(card.get("region_id"))
        region = deepcopy(state.regions.get(region_id, {}))
        if region:
            region["id"] = region_id
        else:
            region = None

        geo_context_id = _string_reference(card.get("geo_context_id"))
        geo_context = deepcopy(state.geo_contexts.get(geo_context_id, {}))
        if not geo_context and isinstance(card.get("geo_context_snapshot"), dict):
            geo_context = deepcopy(card["geo_context_snapshot"])
        if geo_context:
            geo_context["id"] = geo_context_id or f"snapshot:{specimen_id}"
        else:
            geo_context = None

        evidence = [
            _evidence_row(state, evidence_id, payload, specimen_id)
            for evidence_id, payload in sorted(state.evidence.items())
            if _string_reference(payload.get("specimen_id")) == specimen_id
        ]

        row = deepcopy(card)
        family, genus, species = _taxon_parts(card)
        figure_label, specimen_number = _figure_fields(card)
        row.update(
            {
                "document_id": state.document_id,
                "source_paper": source_paper or card.get("source_paper"),
                "image_filename": filenames.get(specimen_id),
                "family": family,
                "genus": genus,
                "species": species,
                "figure_label": figure_label,
                "specimen_number": specimen_number,
                "revision": state.revision,
                "specimen_id": specimen_id,
                "page_id": card.get("page_id") or (region or {}).get("page_id"),
                "region_id": region_id,
                "region": region,
                "geo_context_id": geo_context_id,
                "geo_context": geo_context,
                "image_verified": card.get("image_verified") is True,
                "evidence": evidence,
            }
        )
        rows.append(row)
    return rows


def validation_issues(state: AnnotationState) -> list[ValidationIssue]:
    """Return all state issues without blocking exports or modifying the state."""
    return validate_state(state)


def export_jsonl(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
    pdf_path: Path | None = None,
) -> str:
    """Return one canonical specimen-card record per line."""
    return "".join(
        _json_text(row) + "\n"
        for row in _build_jsonl_rows(state, source_paper, author_year, pdf_path)
    )


def _tabular_rows(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
    pdf_path: Path | None = None,
) -> dict[str, tuple[tuple[str, ...], list[dict[str, Any]]]]:
    specimens = [
        {column: row.get(column) for column in _SPECIMEN_COLUMNS}
        for row in _build_jsonl_rows(state, source_paper, author_year, pdf_path)
    ]
    evidence = []
    for evidence_id, payload in sorted(state.evidence.items()):
        row = _evidence_row(state, evidence_id, payload)
        row["document_id"] = state.document_id
        if row.get("value_json") is not None:
            row["value_json"] = _json_text(row["value_json"])
        evidence.append({column: row.get(column) for column in _EVIDENCE_COLUMNS})
    geo_contexts = []
    for geo_context_id, payload in sorted(state.geo_contexts.items()):
        row = deepcopy(payload)
        row["document_id"] = state.document_id
        row["geo_context_id"] = geo_context_id
        geo_contexts.append({column: row.get(column) for column in _GEO_CONTEXT_COLUMNS})
    for specimen_id, card in sorted(state.specimen_cards.items()):
        if _string_reference(card.get("geo_context_id")):
            continue
        snapshot = card.get("geo_context_snapshot")
        if not isinstance(snapshot, dict) or not snapshot:
            continue
        row = deepcopy(snapshot)
        row["document_id"] = state.document_id
        row["geo_context_id"] = f"snapshot:{specimen_id}"
        geo_contexts.append({column: row.get(column) for column in _GEO_CONTEXT_COLUMNS})
    return {
        "specimens": (_SPECIMEN_COLUMNS, specimens),
        "evidence": (_EVIDENCE_COLUMNS, evidence),
        "geo_contexts": (_GEO_CONTEXT_COLUMNS, geo_contexts),
    }


_NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        formula_candidate = value.lstrip(" \t\r\n")
        if formula_candidate.startswith(("=", "@", "＝")):
            return f"'{value}"
        if formula_candidate.startswith(("+", "-")) and not _NUMERIC_LITERAL_RE.fullmatch(
            formula_candidate
        ):
            return f"'{value}"
    return value


def _csv_text(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_csv_value(row.get(column)) for column in columns])
    return output.getvalue()


def export_csv_bundle(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
    pdf_path: Path | None = None,
) -> dict[str, str]:
    """Return the specimens, evidence, and geo-context CSV tables."""
    return {
        f"{name}.csv": _csv_text(columns, rows)
        for name, (columns, rows) in _tabular_rows(
            state, source_paper, author_year, pdf_path
        ).items()
    }


def _write_xlsx_cell(worksheet: Any, row: int, column: int, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str):
        if len(value) > 32767:
            raise ValueError(
                f"cell text exceeds Excel's 32767 character limit ({len(value)} characters)"
            )
        worksheet.write_string(row, column, value)
    elif isinstance(value, bool):
        worksheet.write_boolean(row, column, value)
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return
        try:
            numeric_value = float(value)
        except OverflowError as exc:
            raise ValueError("cell number exceeds Excel's supported numeric range") from exc
        if isinstance(value, int) and numeric_value != value:
            raise ValueError(f"cell integer {value} cannot be represented exactly in Excel")
        try:
            worksheet.write_number(row, column, numeric_value)
        except OverflowError as exc:
            raise ValueError("cell number exceeds Excel's supported numeric range") from exc
    else:
        text = str(value)
        if len(text) > 32767:
            raise ValueError(
                f"cell text exceeds Excel's 32767 character limit ({len(text)} characters)"
            )
        worksheet.write_string(row, column, text)


def export_xlsx(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
    pdf_path: Path | None = None,
) -> bytes:
    """Return a three-sheet workbook without writing to disk."""
    import xlsxwriter

    output = io.BytesIO()
    workbook = xlsxwriter.Workbook(
        output,
        {
            "in_memory": True,
            "strings_to_formulas": False,
            "strings_to_urls": False,
            "strings_to_numbers": False,
        },
    )
    try:
        for name, (columns, rows) in _tabular_rows(
            state, source_paper, author_year, pdf_path
        ).items():
            worksheet = workbook.add_worksheet(name)
            for column_number, column in enumerate(columns):
                _write_xlsx_cell(worksheet, 0, column_number, column)
            for row_number, row in enumerate(rows, start=1):
                for column_number, column in enumerate(columns):
                    _write_xlsx_cell(worksheet, row_number, column_number, row.get(column))
    finally:
        workbook.close()
    return output.getvalue()
