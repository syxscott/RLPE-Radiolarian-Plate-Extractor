"""Multi-evidence reconciliation for LLM-extracted panel labels."""

from __future__ import annotations

import re
from typing import Any, Iterable

from .review import flag_review

_NUMERIC_LABEL_RE = re.compile(r"^(\d{1,3})")
_PURE_NUMERIC_LABEL_RE = re.compile(r"^\d{1,3}[a-z]?$")
_LETTER_LABEL_RE = re.compile(r"^([A-Za-z])")


def _normalize_label(label: Any) -> str:
    return str(label or "").strip().lower()


def _label_in(label: str, labels: set[str]) -> bool:
    if not label:
        return False
    if label in labels:
        return True
    numeric = _NUMERIC_LABEL_RE.match(label)
    if numeric and numeric.group(1) in labels:
        return True
    letter = _LETTER_LABEL_RE.match(label)
    if letter and letter.group(1) in labels:
        return True
    return False


def _normalize_labels(labels: Iterable[Any]) -> set[str]:
    return {_normalize_label(label) for label in labels if _normalize_label(label)}


def _ocr_labels_from_rows(rows: list[dict[str, Any]]) -> set[str]:
    """Collect only pixel-OCR evidence, never LLM/caption label text."""
    labels: set[str] = set()
    for row in rows:
        metadata = row.get("metadata") or {}
        for key in ("ocr_labels",):
            value = metadata.get(key)
            if isinstance(value, (list, tuple)):
                labels.update(_normalize_labels(value))
            elif value:
                labels.update(_normalize_labels([value]))
        if metadata.get("association_method") == "printed_number_ocr":
            printed = metadata.get("printed_panel_id")
            if printed:
                labels.update(_normalize_labels([printed]))
    return labels


def _continuous_numeric_labels(panel_labels: set[str]) -> bool:
    if not panel_labels or not all(_PURE_NUMERIC_LABEL_RE.match(label) for label in panel_labels):
        return False
    numbers = sorted(
        {
            int(match.group(1))
            for label in panel_labels
            if (match := _NUMERIC_LABEL_RE.match(label))
        }
    )
    return bool(numbers) and numbers == list(range(numbers[0], numbers[-1] + 1))


def label_coverage(rows: list[dict[str, Any]], labels: Iterable[Any]) -> float:
    label_set = _normalize_labels(labels)
    panel_labels = {
        _normalize_label(row.get("panel_id"))
        for row in rows
        if _normalize_label(row.get("panel_id"))
    }
    hits = {label for label in panel_labels if _label_in(label, label_set)}
    return len(hits) / max(1, len(panel_labels))


def reconcile_panel_label_evidence(
    rows: list[dict[str, Any]],
    *,
    caption_labels: Iterable[Any],
    ocr_labels: Iterable[Any] | None = None,
    caption_coverage_threshold: float = 0.6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep panels supported by caption, OCR, or a conservative rescue.

    The old filter treated the caption parser as complete ground truth. For
    composite captions that starved the label set and deleted real panels.
    This reconciler uses OCR as an independent label channel and only drops a
    panel when neither channel supports it and the label sequence is not a
    rescuable continuous run.
    """
    caption_set = _normalize_labels(caption_labels)
    ocr_set = _normalize_labels(ocr_labels) if ocr_labels is not None else _ocr_labels_from_rows(rows)
    panel_labels = {
        _normalize_label(row.get("panel_id"))
        for row in rows
        if _normalize_label(row.get("panel_id"))
    }
    caption_hits = {label for label in panel_labels if _label_in(label, caption_set)}
    ocr_hits = {label for label in panel_labels if _label_in(label, ocr_set)}
    caption_coverage = len(caption_hits) / max(1, len(panel_labels))
    ocr_coverage = len(ocr_hits) / max(1, len(panel_labels))
    continuous = _continuous_numeric_labels(panel_labels)

    kept: list[dict[str, Any]] = []
    dropped: list[str] = []
    rescued: list[str] = []
    review_required: list[str] = []

    for row in rows:
        label = _normalize_label(row.get("panel_id"))
        if not label:
            dropped.append(label)
            continue
        metadata = row.setdefault("metadata", {})
        if _label_in(label, caption_set):
            metadata["label_evidence"] = "caption"
            kept.append(row)
            continue
        if _label_in(label, ocr_set):
            metadata["label_evidence"] = "ocr"
            kept.append(row)
            continue
        if continuous and caption_coverage < caption_coverage_threshold:
            metadata["label_evidence"] = "continuous_rescue"
            flag_review(metadata, "caption_parse_incomplete")
            kept.append(row)
            rescued.append(label)
            review_required.append(label)
            continue
        dropped.append(label)

    metrics = {
        "caption_coverage": caption_coverage,
        "ocr_coverage": ocr_coverage,
        "continuous_labels": continuous,
        "dropped": dropped,
        "rescued": rescued,
        "review_required": review_required,
        "kept": len(kept),
    }
    return kept, metrics
