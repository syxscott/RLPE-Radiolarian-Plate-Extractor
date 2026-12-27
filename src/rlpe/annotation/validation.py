"""Validation rules for annotation state and evidence payloads."""

from __future__ import annotations

import math
from typing import Any

from .models import AnnotationState, ValidationIssue

CHART_FIELDS: dict[str, tuple[str, ...]] = {
    "range_chart": ("start", "end", "unit", "uncertainty"),
    "map": ("lon", "lat", "place", "crs"),
    "scatter": ("x", "y", "value", "unit", "series"),
    "table": ("row", "column", "value", "unit"),
}
TABLE_CELL_FIELDS = ("table", "row", "column", "value", "page_no")

_SOURCE_KINDS = {"region", "text", "chart"}
_NUMERIC_CHART_FIELDS = {
    "range_chart": {"start", "end"},
    "scatter": {"x", "y", "value"},
}
PERMIAN_TRIASSIC_STAGES = frozenset(
    {
        "阿瑟尔阶Asselian",
        "萨克马尔阶Sakmarian",
        "亚丁斯克阶Artinskian",
        "空谷尔阶Kungurian",
        "罗德阶Roadian",
        "沃德阶Wordian",
        "卡匹敦阶Capitanian",
        "吴家坪阶Wuchiapingian",
        "长兴阶Changhsingian",
        "印度阶Induan",
        "奥伦尼克阶Olenekian",
        "安尼阶Anisian",
        "拉丁阶Ladinian",
        "卡尼阶Carnian",
        "诺利阶Norian",
        "瑞替阶Rhaetian",
    }
)


def ensure_utf8_encodable(value: Any, *, field: str = "value") -> None:
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            try:
                current.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(f"{field} must contain only UTF-8 encodable text") from exc
        elif isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (dict, list, tuple, set)):
        return len(value) == 0
    return False


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_geo_context_values(context_id: str, context: dict[str, Any]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    stage = context.get("stage")
    if not _is_empty(stage) and (
        not isinstance(stage, str) or stage not in PERMIAN_TRIASSIC_STAGES
    ):
        issues.append(
            ValidationIssue(
                code="invalid_stage",
                message="stage must be a Permian or Triassic stage label",
                aggregate_id=context_id,
                field="stage",
            )
        )

    for field, code, limit in (
        ("longitude", "invalid_longitude", 180),
        ("latitude", "invalid_latitude", 90),
    ):
        value = context.get(field)
        if not _is_empty(value) and (not _is_finite_number(value) or not -limit <= value <= limit):
            issues.append(
                ValidationIssue(
                    code=code,
                    message=f"{field} is outside the valid range",
                    aggregate_id=context_id,
                    field=field,
                )
            )
    return issues


def _is_normalized_bbox(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(_is_finite_number(item) and 0 <= item <= 1 for item in value)
        and value[0] <= value[2]
        and value[1] <= value[3]
    )


def _is_pdf_bbox(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(_is_finite_number(item) and item >= 0 for item in value)
        and value[0] <= value[2]
        and value[1] <= value[3]
    )


def validate_chart_value(preset: str, value: dict, *, data_type: str | None = None) -> list[str]:
    """Return stable error codes for one chart preset value object."""
    if preset not in CHART_FIELDS:
        return ["unknown_chart_preset"]
    if not isinstance(value, dict):
        return ["chart_value_must_be_object"]

    errors: list[str] = []
    numeric_fields = _NUMERIC_CHART_FIELDS.get(preset, set())
    required_fields = (
        TABLE_CELL_FIELDS
        if preset == "table" and data_type == "table_cell"
        else CHART_FIELDS[preset]
    )
    for field in required_fields:
        field_value = value.get(field)
        if field not in value or _is_empty(field_value):
            errors.append(f"missing_chart_field:{field}")
            continue
        if preset == "map" and field == "lon":
            if not _is_finite_number(field_value) or not -180 <= field_value <= 180:
                errors.append("invalid_longitude")
        elif preset == "map" and field == "lat":
            if not _is_finite_number(field_value) or not -90 <= field_value <= 90:
                errors.append("invalid_latitude")
        elif field in numeric_fields and not _is_finite_number(field_value):
            errors.append(f"invalid_chart_number:{field}")
    return errors


def validate_evidence_payload(payload: dict) -> list[str]:
    """Return stable error codes for an evidence payload."""
    if not isinstance(payload, dict):
        return ["evidence_payload_must_be_object"]

    errors: list[str] = []
    source_kind = payload.get("source_kind")
    if _is_empty(source_kind):
        errors.append("missing_source_kind")
    elif not isinstance(source_kind, str) or source_kind not in _SOURCE_KINDS:
        errors.append("invalid_source_kind")

    if _is_empty(payload.get("data_type")):
        errors.append("missing_data_type")

    value = payload.get("value_json")
    if source_kind == "chart":
        chart_type = payload.get("chart_type")
        if _is_empty(chart_type):
            errors.append("missing_chart_type")
        elif not isinstance(chart_type, str) or chart_type not in CHART_FIELDS:
            errors.append("unknown_chart_preset")

        if _is_empty(value):
            errors.append("missing_chart_value")
        elif not isinstance(value, dict):
            errors.append("chart_value_must_be_object")
        elif isinstance(chart_type, str) and chart_type in CHART_FIELDS:
            errors.extend(
                validate_chart_value(chart_type, value, data_type=payload.get("data_type"))
            )
    elif _is_empty(value):
        errors.append("missing_evidence_value")
    return errors


def _evidence_issue_from_error(
    evidence_id: str,
    error: str,
) -> ValidationIssue:
    field: str | None = None
    code = error
    if error.startswith("missing_chart_field:"):
        chart_field = error.split(":", 1)[1]
        code = "missing_chart_field"
        field = f"value_json.{chart_field}"
    elif error.startswith("invalid_chart_number:"):
        chart_field = error.split(":", 1)[1]
        code = "invalid_chart_number"
        field = f"value_json.{chart_field}"
    elif error == "chart_value_must_be_object":
        code = "invalid_chart_value"
        field = "value_json"
    elif error in {"missing_source_kind", "invalid_source_kind"}:
        field = "source_kind"
    elif error == "missing_data_type":
        field = "data_type"
    elif error in {"missing_chart_type", "unknown_chart_preset"}:
        field = "chart_type"
    elif error in {"missing_chart_value", "missing_evidence_value"}:
        field = "value_json"
    elif error == "invalid_longitude":
        code = "invalid_coordinate"
        field = "value_json.lon"
    elif error == "invalid_latitude":
        code = "invalid_coordinate"
        field = "value_json.lat"
    return ValidationIssue(
        code=code,
        message=error.replace("_", " "),
        aggregate_id=evidence_id,
        field=field,
    )


def _reference_is_dangling(value: Any, aggregates: dict[str, dict]) -> bool:
    return not _is_empty(value) and (not isinstance(value, str) or value not in aggregates)


def _validate_evidence(
    state: AnnotationState,
    evidence_id: str,
    payload: dict,
) -> list[ValidationIssue]:
    if not isinstance(payload, dict):
        return [
            ValidationIssue(
                code="invalid_evidence_payload",
                message="evidence payload must be an object",
                aggregate_id=evidence_id,
            )
        ]

    issues = [
        _evidence_issue_from_error(evidence_id, error)
        for error in validate_evidence_payload(payload)
    ]
    source_kind = payload.get("source_kind")
    region_id = payload.get("region_id")
    text_anchor_id = payload.get("text_anchor_id")

    if isinstance(source_kind, str) and source_kind in {"region", "chart"} and _is_empty(region_id):
        issues.append(
            ValidationIssue(
                code="missing_region",
                message="region_id is required for region and chart evidence",
                aggregate_id=evidence_id,
                field="region_id",
            )
        )
    elif _reference_is_dangling(region_id, state.regions):
        issues.append(
            ValidationIssue(
                code="dangling_region",
                message="region_id does not resolve to a region",
                aggregate_id=evidence_id,
                field="region_id",
            )
        )

    if source_kind == "text" and _is_empty(text_anchor_id):
        issues.append(
            ValidationIssue(
                code="missing_text_anchor",
                message="text_anchor_id is required for text evidence",
                aggregate_id=evidence_id,
                field="text_anchor_id",
            )
        )
    elif _reference_is_dangling(text_anchor_id, state.text_anchors):
        issues.append(
            ValidationIssue(
                code="dangling_text_anchor",
                message="text_anchor_id does not resolve to a text anchor",
                aggregate_id=evidence_id,
                field="text_anchor_id",
            )
        )

    specimen_id = payload.get("specimen_id")
    if _is_empty(specimen_id):
        issues.append(
            ValidationIssue(
                code="missing_specimen",
                message="specimen_id is required",
                aggregate_id=evidence_id,
                field="specimen_id",
            )
        )
    elif _reference_is_dangling(specimen_id, state.specimen_cards):
        issues.append(
            ValidationIssue(
                code="dangling_specimen",
                message="specimen_id does not resolve to a specimen card",
                aggregate_id=evidence_id,
                field="specimen_id",
            )
        )
    if _reference_is_dangling(payload.get("geo_context_id"), state.geo_contexts):
        issues.append(
            ValidationIssue(
                code="dangling_geo_context",
                message="geo_context_id does not resolve to a geo context",
                aggregate_id=evidence_id,
                field="geo_context_id",
            )
        )
    return issues


def validate_state(state: AnnotationState) -> list[ValidationIssue]:
    """Validate a replayed annotation state without modifying it."""
    issues: list[ValidationIssue] = []
    region_owners: dict[str, str] = {}

    for specimen_id in sorted(state.specimen_cards):
        card = state.specimen_cards[specimen_id]
        region_id = card.get("region_id")
        if _is_empty(region_id):
            issues.append(
                ValidationIssue(
                    code="missing_region",
                    message="region_id is required",
                    aggregate_id=specimen_id,
                    field="region_id",
                )
            )
        elif _reference_is_dangling(region_id, state.regions):
            issues.append(
                ValidationIssue(
                    code="dangling_region",
                    message="region_id does not resolve to a region",
                    aggregate_id=specimen_id,
                    field="region_id",
                )
            )

        snapshot = card.get("geo_context_snapshot")
        if isinstance(snapshot, dict):
            issues.extend(_validate_geo_context_values(specimen_id, snapshot))
        elif not _is_empty(snapshot):
            issues.append(
                ValidationIssue(
                    code="invalid_geo_context_snapshot",
                    message="geo_context_snapshot must be an object",
                    aggregate_id=specimen_id,
                    field="geo_context_snapshot",
                )
            )

        if _reference_is_dangling(card.get("geo_context_id"), state.geo_contexts):
            issues.append(
                ValidationIssue(
                    code="dangling_geo_context",
                    message="geo_context_id does not resolve to a geo context",
                    aggregate_id=specimen_id,
                    field="geo_context_id",
                )
            )

        if isinstance(region_id, str) and region_id.strip():
            owner = region_owners.get(region_id)
            if owner is not None:
                issues.append(
                    ValidationIssue(
                        code="duplicate_specimen",
                        message=f"region_id is already used by specimen {owner}",
                        aggregate_id=specimen_id,
                        field="region_id",
                    )
                )
            else:
                region_owners[region_id] = specimen_id

    for geo_context_id in sorted(state.geo_contexts):
        context = state.geo_contexts[geo_context_id]
        if isinstance(context, dict):
            issues.extend(_validate_geo_context_values(geo_context_id, context))

    for evidence_id in sorted(state.evidence):
        issues.extend(_validate_evidence(state, evidence_id, state.evidence[evidence_id]))

    for region_id in sorted(state.regions):
        region = state.regions[region_id]
        if not _is_normalized_bbox(region.get("normalized_bbox")):
            issues.append(
                ValidationIssue(
                    code="invalid_normalized_bbox",
                    message="normalized_bbox must contain four ordered finite numbers from 0 to 1",
                    aggregate_id=region_id,
                    field="normalized_bbox",
                )
            )
        if not _is_pdf_bbox(region.get("pdf_bbox")):
            issues.append(
                ValidationIssue(
                    code="invalid_pdf_bbox",
                    message="pdf_bbox must contain four ordered non-negative finite numbers",
                    aggregate_id=region_id,
                    field="pdf_bbox",
                )
            )

    for anchor_id in sorted(state.text_anchors):
        anchor = state.text_anchors[anchor_id]
        if _is_empty(anchor.get("page_id")):
            issues.append(
                ValidationIssue(
                    code="missing_text_anchor_page_id",
                    message="page_id is required for a text anchor",
                    aggregate_id=anchor_id,
                    field="page_id",
                )
            )
        bbox = anchor.get("bbox_json")
        if _is_empty(bbox):
            issues.append(
                ValidationIssue(
                    code="missing_text_anchor_bbox",
                    message="bbox_json is required for a text anchor",
                    aggregate_id=anchor_id,
                    field="bbox_json",
                )
            )
        elif not _is_normalized_bbox(bbox):
            issues.append(
                ValidationIssue(
                    code="invalid_coordinate",
                    message="bbox_json must contain four ordered finite numbers from 0 to 1",
                    aggregate_id=anchor_id,
                    field="bbox_json",
                )
            )

    return sorted(issues, key=lambda issue: (issue.aggregate_id, issue.code, issue.field or ""))
