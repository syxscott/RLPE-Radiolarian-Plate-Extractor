"""Read-only adapter from canonical annotations to RLPE record fields."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from .._schema_models import PanelRecord
from .export import _build_jsonl_rows, _figure_fields, _taxon_name, _taxon_parts
from .models import AnnotationState


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _source_page(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"(?:0|[1-9][0-9]*)", value):
        if len(value) > 18:
            return value
        return int(value)
    return value


def _page_id(value: Any) -> Any:
    if isinstance(value, str):
        match = re.fullmatch(r"p(\d+)", value.strip(), re.IGNORECASE)
        if match:
            digits = match.group(1)
            if len(digits) <= 18:
                return int(digits)
            return value
    return _source_page(value)


def _valid_pixel_bbox(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(coordinate, bool) or not isinstance(coordinate, int) for coordinate in value):
        return None
    x1, y1, x2, y2 = value
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _explicit_pixel_bbox(card: dict[str, Any], region: dict[str, Any]) -> list[int] | None:
    for source in (card, region):
        for field in ("rlpe_bbox", "bbox"):
            bbox = _valid_pixel_bbox(source.get(field))
            if bbox is not None:
                return bbox
    return None


def to_rlpe_records(
    state: AnnotationState,
    source_paper: str | None = None,
) -> list[dict]:
    """Map annotations to schema-valid PanelRecord dicts without writing RLPE files."""
    records: list[dict] = []
    for row in _build_jsonl_rows(state, source_paper):
        specimen_id = row["specimen_id"]
        card = state.specimen_cards[specimen_id]
        region = row.get("region") or {}
        geo_context = row.get("geo_context") or {}
        evidence = row.get("evidence", [])
        bbox = _explicit_pixel_bbox(card, region)
        family, genus, species = _taxon_parts(card)
        figure_label, specimen_number = _figure_fields(card)
        combined_label = (
            f"{figure_label}.{specimen_number}" if figure_label and specimen_number else ""
        )
        if figure_label and specimen_number:
            figure_tail = figure_label.split(".")[-1].strip().lower()
            if figure_tail == specimen_number.lower():
                combined_label = figure_label
        label = (
            card.get("label")
            or combined_label
            or card.get("panel_id")
            or figure_label
            or specimen_number
        )
        source_page = card.get("source_page")
        if source_page is None or (isinstance(source_page, str) and not source_page.strip()):
            source_page = _page_id(row.get("page_id"))
        else:
            source_page = _source_page(source_page)
        page_index = (
            source_page - 1
            if isinstance(source_page, int) and not isinstance(source_page, bool) and source_page > 0
            else None
        )
        figure_id = (
            _text(card.get("figure_id"))
            or _text(figure_label)
            or _text(region.get("figure_id"))
            or ""
        )
        panel_id = (
            _text(card.get("panel_id"))
            or _text(specimen_number)
            or _text(combined_label)
            or _text(label)
            or _text(specimen_id)
            or ""
        )
        image_verified = card.get("image_verified") is True
        review_reasons = [] if image_verified else ["manual_annotation_image_not_verified"]
        confidence = 1.0 if image_verified else 0.0
        source_notes = []
        for item in evidence:
            for key in ("source_note", "text"):
                value = item.get(key)
                if isinstance(value, str) and value.strip() and value.strip() not in source_notes:
                    source_notes.append(value.strip())
        caption_snippet = " | ".join(source_notes)[:1000] or None
        provenance = {
            "source": "annotation",
            "source_page": source_page,
            "document_id": state.document_id,
            "source_paper": source_paper or row.get("source_paper"),
            "specimen_id": specimen_id,
            "author": card.get("author"),
            "family": family,
            "genus": genus,
            "species": species,
            "figure_label": figure_label,
            "specimen_number": specimen_number,
            "taxon": card.get("taxon"),
            "age_range": card.get("age_range"),
            "occurrence": card.get("occurrence"),
            "locality": card.get("locality"),
            "lithology": card.get("lithology"),
            "measurement": card.get("measurement"),
            "table_cell": card.get("table_cell"),
            "other": card.get("other"),
            "scale_value": card.get("scale_value"),
            "scale_unit": card.get("scale_unit"),
            "panel_id": panel_id,
            "region_id": row.get("region_id"),
            "geo_context_id": row.get("geo_context_id"),
            "geo_context_snapshot_id": (
                f"snapshot:{specimen_id}" if not row.get("geo_context_id") and geo_context else None
            ),
            "geo_context": deepcopy(geo_context) if geo_context else None,
            "taxon_verbatim": card.get("taxon_verbatim"),
            "taxon_normalized": card.get("taxon_normalized"),
            "revision": state.revision,
            "label": label,
            "region": deepcopy(region) if region else None,
            "evidence": deepcopy(evidence),
        }
        record = {
            "paper_id": _text(source_paper)
            or _text(row.get("source_paper"))
            or _text(card.get("paper_id"))
            or _text(region.get("paper_id"))
            or _text(state.document_id)
            or "",
            "figure_id": figure_id,
            "panel_id": panel_id,
            "species": _taxon_name(card),
            "sample_id": _text(card.get("sample_id")) or _text(geo_context.get("sample")),
            "geology_context_id": _text(row.get("geo_context_id"))
            or (f"snapshot:{specimen_id}" if geo_context else None),
            "panel_path": _text(card.get("panel_path")) or _text(region.get("panel_path")),
            "figure_image_path": _text(card.get("figure_image_path"))
            or _text(region.get("figure_image_path")),
            "bbox": deepcopy(bbox),
            "confidence": confidence,
            "label_text": _text(label),
            "caption_snippet": _text(caption_snippet),
            "extraction_method": "manual_annotation",
            "needs_review": not image_verified,
            "review_reasons": review_reasons,
            "review_tier": "trusted" if image_verified else "association_pending",
            "taxon_group": "Radiolaria",
            "confidence_raw": confidence,
            "confidence_calibrated": confidence,
            "image_verified": image_verified,
            "metadata": {
                "page_index": page_index,
                "figure_number": figure_label or figure_id or None,
                "extraction_source": "annotation",
                "extraction_method": "manual_annotation",
                "needs_review": not image_verified,
                "review_reasons": review_reasons,
                "review_tier": "trusted" if image_verified else "association_pending",
                "taxon_group": "Radiolaria",
                "llm_diagnostic": provenance,
            },
        }
        records.append(PanelRecord.model_validate(record).model_dump(mode="json"))
    return records
