"""Paper metadata and record conversion."""

from __future__ import annotations

from . import _compat


def paper_metadata_from_internal(
    pm: _compat.InternalPaperMetadata | None,
) -> _compat.PaperMetadataRecord | None:
    if pm is None:
        return None
    # Defensive: ``InternalPaperMetadata.confidence`` is typed as float
    # but in practice can be None when GROBID TEI parsing failed partway
    # through (e.g. PDF rendered but no DOI / no abstract → no confidence
    # populated). Passing None through to the Pydantic model raises a
    # validation error and breaks the whole export; coerce to 0.0 here
    # so a partially-populated paper metadata record still makes it into
    # the JSONL. Matches the defensive pattern used in
    # ``_scale_bar_from_meta`` and ``_geology_links_from_meta`` above.
    confidence_val: float
    if pm.confidence is None:
        confidence_val = 0.0
    else:
        try:
            confidence_val = float(pm.confidence)
        except (TypeError, ValueError):
            confidence_val = 0.0
    return _compat.PaperMetadataRecord(
        title=pm.title,
        authors=list(pm.authors or []),
        year=pm.year,
        journal=pm.journal,
        volume=pm.volume,
        issue=pm.issue,
        pages=pm.pages,
        doi=pm.doi,
        abstract=pm.abstract,
        keywords=list(pm.keywords or []),
        publisher=pm.publisher,
        page_count=pm.page_count,
        source=pm.source,
        confidence=confidence_val,
    )


def paper_records_from_matches(
    matches: list[_compat.MatchResult],
    *,
    pdf_info: dict[str, tuple[str, str]] | None = None,
) -> tuple[list[dict[str, _compat.Any]], list[dict[str, _compat.Any]]]:
    """Build paper-level records from matches.

    Round 23 audit: returns ``(records, warnings)``. The warnings
    list contains ``WarningRecord`` dicts for failures the
    post-processing cleanup encountered (e.g. requests library
    missing for Crossref). These flow into ``RunOutput.warnings``
    so the operator sees backend failures in the UI rather than
    only in server logs.

    Audit 2026-09-07 (F14): ``pdf_info`` maps ``paper_id`` to
    ``(source_pdf_filename, sha256_hex)`` and is used to populate
    the previously-dead ``source_pdf`` / ``pdf_sha256`` fields.
    The mapping is built by ``run_output_from_provenance`` from
    the provenance's ``input_sha256`` dict.
    """
    pdf_map = pdf_info or {}
    seen: dict[str, dict[str, _compat.Any]] = {}
    warnings_out: list[dict[str, _compat.Any]] = []
    # 2026-12-20 live-test fix: a paper block can now start with a non-specimen
    # stub row (geo/schematic vision) carrying paper_metadata=None, so taking
    # simply the FIRST match dropped the paper's title/journal/doi. Pick the
    # first row that carries usable paper metadata instead.
    first_by_pid: dict[str, list[_compat.MatchResult]] = {}
    for _m in matches:
        if _m.paper_id:
            first_by_pid.setdefault(_m.paper_id, []).append(_m)
    for m in matches:
        pid = m.paper_id
        if not pid or pid in seen:
            continue
        for _cand in first_by_pid.get(pid, []):
            _pm = _compat.paper_metadata_from_internal(_cand.paper_metadata)
            if _pm is not None and (_pm.title or _pm.doi):
                m = _cand
                break
        pm = _compat.paper_metadata_from_internal(m.paper_metadata)
        rec = _compat.PaperRecord(
            paper_id=pid,
            title=pm.title if pm else None,
            authors=pm.authors if pm else [],
            year=pm.year if pm else None,
            journal=pm.journal if pm else None,
            volume=pm.volume if pm else None,
            issue=pm.issue if pm else None,
            pages=pm.pages if pm else None,
            doi=pm.doi if pm else None,
            abstract=pm.abstract if pm else None,
            keywords=pm.keywords if pm else [],
            publisher=pm.publisher if pm else None,
            page_count=pm.page_count if pm else None,
            # Audit 2026-09-07 (F14): populate from provenance SHA256
            # mapping (was hardcoded to None since schema v1.0).
            source_pdf=pdf_map.get(pid, ("", ""))[0] or None,
            pdf_sha256=pdf_map.get(pid, ("", ""))[1] or None,
            source=pm.source if pm else "",
            confidence=pm.confidence if pm else 0.0,
        )
        # Round 20: post-process the record to fix the three systemic
        # paper-metadata issues identified in the 4-paper sampling:
        # garbage titles (page numbers / filenames), author markers
        # like "Input2", and missing / wrong journal names. The
        # helper returns a cleaned dict + any review reasons raised;
        # review_reasons are merged into the paper record's
        # review_reasons list so the operator sees the flag in the
        # UI. Without this pass, papers with parse-failure titles
        # (Bandini / Danelian / Bragin) would silently retain
        # garbage values.
        try:
            from ..paper_metadata_cleanup import cleanup_paper_metadata

            cleaned, review_reasons = cleanup_paper_metadata(rec.model_dump())
            # Round 22 audit: ``PaperRecord`` now declares
            # ``review_reasons`` and ``needs_review`` so we can apply
            # them via setattr on the Pydantic model (no more
            # silent extra-key injection into the dumped dict, which
            # previously bypassed ``extra=forbid`` and was not
            # validated downstream).
            allowed_fields = set(_compat.PaperRecord.model_fields.keys())
            for k, v in cleaned.items():
                if k in allowed_fields:
                    setattr(rec, k, v)
            if review_reasons:
                rec.review_reasons = list(review_reasons)
                rec.needs_review = True
        except Exception as exc:
            # Cleanup must never block export. If the helper raises
            # (e.g. requests library missing), we fall back to the
            # raw record but emit a WarningRecord so the operator
            # sees the failure in the UI rather than only in
            # server logs.
            _compat.logger.warning(
                "paper_metadata_cleanup failed for %s: %s; using raw values",
                pid,
                exc,
            )
            warnings_out.append(
                _compat._warning_record(
                    code="paper_metadata_cleanup_failed",
                    message=(
                        f"paper_metadata_cleanup failed for paper_id="
                        f"{pid!r}; falling back to raw GROBID values. "
                        "title / authors / journal may be missing or "
                        "wrong."
                    ),
                    entity_type="paper",
                    evidence_text=str(exc)[:300],
                )
            )
        seen[pid] = rec.model_dump()
    return list(seen.values()), warnings_out
