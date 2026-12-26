"""Pydantic models for annotation events and replayed state."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _contains_nonfinite_number(value: Any) -> bool:
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, float):
            if not math.isfinite(current):
                return True
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return False


class AnnotationEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    event_id: str
    document_id: str
    aggregate_type: str
    aggregate_id: str
    operation: str
    payload: dict[str, Any]
    base_revision: int
    timestamp: str


class ApplyResult(BaseModel):
    ok: bool
    revision: int
    aggregate_id: str
    error: str | None = None


class Region(BaseModel):
    id: str
    page_id: str
    geometry_type: str
    geometry_json: dict[str, Any]
    normalized_bbox: list[float]
    pdf_bbox: list[float]


class ValidationIssue(BaseModel):
    code: str
    message: str
    aggregate_id: str
    field: str | None = None


class AnnotationState(BaseModel):
    document_id: str
    revision: int
    specimen_cards: dict[str, dict] = Field(default_factory=dict)
    evidence: dict[str, dict] = Field(default_factory=dict)
    geo_contexts: dict[str, dict] = Field(default_factory=dict)
    regions: dict[str, dict] = Field(default_factory=dict)
    text_anchors: dict[str, dict] = Field(default_factory=dict)


class AnnotationDocumentState(AnnotationState):
    title: str
    filename: str
