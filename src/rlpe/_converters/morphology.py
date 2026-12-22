"""Morphology record conversion and validation."""

from __future__ import annotations

from . import _compat


def morphology_records_from_matches(
    matches: list[_compat.MatchResult] | None,
    *,
    paper_morphologies: list[dict[str, _compat.Any]] | None = None,
) -> list[dict[str, _compat.Any]]:
    """Build MorphologyRecord dicts ready for ``RunOutput.morphologies``.

    Audit 2026-08-02 — Stage 6 morphology enrichment (opt-in).

    Two input paths are supported and merged:

    1. ``paper_morphologies``: list of dicts the pipeline's
       ``_apply_morphology_enrichment`` produced for a single paper
       (each entry is already a dict-shaped MorphologyRecord payload).
       These are validated through ``MorphologyRecord.model_validate``
       so unknown fields are rejected (extra="forbid" on the schema).

    2. ``matches``: legacy / test fallback — any MatchResult whose
       metadata carries ``metadata["morphology"]`` (a dict shaped like
       a MorphologyRecord) is converted to a record. Same shape as
       ``paper_morphologies`` but reads from per-row metadata.

    The function is idempotent: dedup by ``morphology_id`` so a paper
    that produces records via both paths keeps the first occurrence.
    Invalid entries (missing required fields, wrong types) are skipped
    with a logged warning so a single malformed record doesn't break
    the entire export.
    """
    out: list[dict[str, _compat.Any]] = []
    seen_ids: set[str] = set()
    for entry in paper_morphologies or []:
        if not isinstance(entry, dict):
            continue
        rec = _compat._safe_morphology_record(entry)
        if rec is None:
            continue
        if rec["morphology_id"] in seen_ids:
            continue
        seen_ids.add(rec["morphology_id"])
        out.append(rec)
    for m in matches or []:
        meta = m.metadata or {}
        entry = meta.get("morphology")
        if not isinstance(entry, dict):
            continue
        rec = _compat._safe_morphology_record(entry)
        if rec is None:
            continue
        if rec["morphology_id"] in seen_ids:
            continue
        seen_ids.add(rec["morphology_id"])
        out.append(rec)
    return out


def _safe_morphology_record(entry: dict[str, _compat.Any]) -> dict[str, _compat.Any] | None:
    """Validate a morphology dict through ``MorphologyRecord``.

    Returns the dumped dict on success, ``None`` on any validation
    failure. Logs a warning so the operator can see which entry was
    dropped.
    """
    try:
        rec = _compat.MorphologyRecord.model_validate(entry)
    except Exception as exc:
        _compat.logger.warning(
            "morphology_records_from_matches: dropping malformed entry (%s): %s",
            exc,
            {k: entry.get(k) for k in ("morphology_id", "taxon_id", "paper_id")},
        )
        return None
    return rec.model_dump()
