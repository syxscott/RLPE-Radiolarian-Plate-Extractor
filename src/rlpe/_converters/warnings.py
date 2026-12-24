"""Structured warning construction and aggregation."""

from __future__ import annotations

from typing import Any

from . import _compat


def _warning_record(
    code: str,
    message: str,
    entity_type: str = "run",
    evidence_text: str | None = None,
) -> dict[str, Any]:
    """Build a WarningRecord dict for emission to ``RunOutput.warnings``.

    Round 23 audit: the conversion helpers previously returned
    ``None`` or empty lists when their backend (Crossref, paleo
    reconstruction, paper_metadata cleanup) failed. Operators had
    no UI surface for these failures. This helper lets the
    converters emit a structured warning so the failures reach the
    ``/results`` response and the frontend's warnings tab.

    The shape matches ``WarningRecord.model_dump()`` so it can be
    merged into ``RunOutput.warnings`` directly.
    """
    return {
        "warning_id": _compat._stable_id("warn", code, message[:80]),
        "level": "warning",
        "code": code,
        "message": message,
        "entity_type": entity_type,
        "entity_id": None,
        "evidence_text": evidence_text,
    }


def warnings_from_matches(matches: list[_compat.MatchResult]) -> list[dict[str, Any]]:
    """Build WarningRecord dicts for each panel's review reasons.

    Round 24: prepend a single JOB-LEVEL summary warning that
    aggregates the per-panel counts. Without the summary, a paper
    with 78 panels missing a printed_panel_id produces 78 nearly
    identical warning rows in the UI, drowning out the actionable
    signals (e.g. one rare "bbox invalid" warning). The summary
    has ``entity_type="run"`` and ``level="info"`` so it shows in
    the warnings tab without triggering review workflows.

    The per-panel warnings are still emitted (with
    ``entity_type="panel"``) so the operator can drill down to
    individual panels. The summary is purely additive.
    """
    out: list[dict[str, Any]] = []
    code_counts: _compat.Counter[str] = _compat.Counter()
    for m in matches:
        for code in _compat._panel_review_reasons(m):
            code_counts[code] += 1
            # The warning_id is content-derived only (no loop index) so
            # it is stable when matches are re-ordered. Two runs over
            # the same logical panel emit the same warning_id.
            warning_id = _compat._stable_id("warn", m.paper_id, m.figure_id, m.panel_id, code)
            wr = _compat.WarningRecord(
                warning_id=warning_id,
                level="warning",
                code=code,
                message=code.replace("_", " "),
                entity_type="panel",
                entity_id=f"{m.paper_id}/{m.figure_id}/{m.panel_id}",
                evidence_text=(m.caption_snippet or "")[:200],
            )
            out.append(wr.model_dump())
    if code_counts:
        # Prepend a single run-level summary so the operator sees
        # the count distribution at a glance without scrolling
        # through 100s of per-panel rows.
        summary = {
            "warning_id": _compat._stable_id(
                "warn", "summary", "round24", *sorted(code_counts.keys())
            ),
            "level": "info",
            "code": "panel_review_summary",
            "message": (
                "Per-panel review reasons: "
                + ", ".join(f"{c}={n}" for c, n in sorted(code_counts.items(), key=lambda x: -x[1]))
            ),
            "entity_type": "run",
            "entity_id": None,
            "evidence_text": (
                f"Total panels: {len(matches)}; "
                f"panels with at least one review reason: "
                f"{sum(1 for m in matches if _compat._panel_review_reasons(m))}."
            ),
        }
        out.insert(0, summary)
    return out
