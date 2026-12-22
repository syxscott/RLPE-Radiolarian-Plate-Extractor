"""Panel metadata, review, and record conversion."""

from __future__ import annotations

from . import _compat


def _scale_bar_from_meta(meta: dict[str, _compat.Any]) -> _compat.ScaleBarRecord | None:
    sb = meta.get("scale_bar")
    if not isinstance(sb, dict):
        return None
    return _compat.ScaleBarRecord(
        value=sb.get("value"),
        unit=sb.get("unit"),
        source=sb.get("source"),
        pixel_length=sb.get("pixel_length"),
        um_per_px=sb.get("um_per_px"),
        confidence=sb.get("confidence", 0.0) or 0.0,
        # Audit 2026-09-05 (tier3-A1): forward the merge sanity-check
        # flag ("scale_bar_disagreement" / "scale_bar_10x_disagreement"
        # from ``scale_bar.merge_scale_info``). The field was declared
        # on ScaleBarRecord but never mapped, so a 2x-10x source
        # disagreement was invisible in every export.
        warning=sb.get("warning"),
    )


def _panel_review_reasons(match: _compat.MatchResult) -> list[str]:
    reasons: list[str] = []
    meta = match.metadata or {}
    if not match.species:
        reasons.append("missing_species")
    if not match.panel_path:
        reasons.append("missing_panel_image")
    if match.bbox is None:
        reasons.append("missing_bbox")
    printed_id = meta.get("printed_panel_id") or meta.get("image_panel_id")
    panel_id_source = meta.get("panel_id_source") or ("image_ocr" if printed_id else "legacy")
    # ``llm_first`` and ``caption`` are honest label-provenance tags
    # that signal "this id is NOT from pixel-level evidence" — they
    # intentionally leave printed_panel_id unset. Flagging them as
    # ``missing_printed_panel_id`` would (a) mislabel legitimate work
    # as a defect and (b) make every LLM-first / hybrid row trigger
    # review UI noise. The flag is reserved for true visual-evidence
    # paths (image_ocr / image_panel_label) where the absence of a
    # pixel-read label genuinely indicates a missing OCR step.
    # ``caption_order_positional`` (2026-09-14) is the same honesty
    # case from the other side: the Phase 67 pass read the WHOLE plate
    # and found no printed digits at all (e.g. Bragin 2025 Plate I
    # carries only specimens and scale bars), so caption/reading order
    # is the only possible pairing — there is no printed id to miss.
    if (
        not printed_id
        and meta.get("association_method") != "caption_order_positional"
        and panel_id_source
        not in (
            "image_ocr",
            "image_panel_label",
            "llm_first",
            "caption",
        )
    ):
        reasons.append("missing_printed_panel_id")
    if meta.get("extraction_method") == "llm_first" and not match.panel_path:
        reasons.append("llm_first_without_visual_evidence")
    return reasons


_CRITICAL_REVIEW_REASONS: frozenset[str] = frozenset(
    {
        "missing_species",
        "missing_bbox",
        "missing_printed_panel_id",
        "missing_panel_image",
    }
)


def _review_priority_from_reasons(reasons: list[str]) -> int:
    """Map review reasons to a 0/1/2 priority bucket.

    Audit 2026-08-05 (Fill Gaps): ``PanelRecord.review_priority``
    was previously always 0 because no producer wrote it. The Web UI
    review queue (``restab.review_priority`` filter) sorts on this
    field, so panels with critical review needs should surface at
    the top of the human queue.

    Bucketing rules:
      2 (high)   — any critical reason (missing species / bbox /
                   printed_panel_id). These rows cannot be used
                   downstream without verification.
      1 (medium) — at least one non-critical review reason.
      0 (low)    — no review reasons; row is publishable as-is.
    """
    if any(r in _compat._CRITICAL_REVIEW_REASONS for r in reasons):
        return 2
    if reasons:
        return 1
    return 0


def _validate_bbox(
    bbox: list[int] | tuple[int, ...] | None,
    *,
    paper_id: str | None = None,
    figure_id: str | None = None,
    panel_id: str | None = None,
) -> list[int] | None:
    """Validate that ``bbox`` is a 4-element integer list.

    Round 23 audit: the previous code silently coerced a malformed
    bbox (length != 4) to ``None``. The Pydantic model would
    reject it (``min_length=4, max_length=4``), so the silent
    coercion was masking a data-quality bug. Now we log a warning
    and let ``None`` flow through only when the bbox is truly
    absent (``None``). The empty / wrong-length case emits a
    warning so the operator can find the offending panel.

    Returns the bbox list when valid, ``None`` when the bbox is
    absent. Raises no exception: malformed bbox still produces a
    valid ``PanelRecord`` (with ``bbox=None``) but logs the issue
    so the operator can investigate.
    """
    if bbox is None:
        return None
    if len(bbox) != 4:
        _compat.logger.warning(
            "bbox has wrong length %d (expected 4) for paper=%s figure=%s panel=%s; "
            "storing as None. This usually indicates an upstream panel-"
            "detector bug; please file an issue with the offending "
            "paper_id so we can fix the source.",
            len(bbox),
            paper_id,
            figure_id,
            panel_id,
        )
        return None
    return list(bbox)


def panel_metadata_from_match(match: _compat.MatchResult) -> _compat.PanelMetadata:
    meta = match.metadata or {}
    # Phase 64 Plan B (Task B.5): forward the schematic extraction
    # payload from the match metadata onto the exported PanelMetadata.
    # We store the value verbatim (the JSON shape comes from the LLM
    # prompt contract in extract_schematic) so downstream consumers
    # see the same structure they would see if they called the LLM
    # engine directly.
    schematic_data = meta.get("figure_schematic_data")
    if not isinstance(schematic_data, dict):
        schematic_data = None
    # Phase 65 Plan A.5: forward cross-figure linker provenance so the
    # export chain (JSONL / xlsx / DwC-A) can surface the link strategy
    # + confidence to operators. Defaults stay None / 0.0 so legacy
    # records (no linker run) remain valid.
    link_source_val = meta.get("link_source")
    if link_source_val is not None and not isinstance(link_source_val, str):
        link_source_val = None
    link_figure_id_val = meta.get("link_figure_id")
    if link_figure_id_val is not None and not isinstance(link_figure_id_val, str):
        link_figure_id_val = None
    try:
        link_confidence_val = float(meta.get("link_confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        link_confidence_val = 0.0
    link_confidence_val = max(0.0, min(1.0, link_confidence_val))
    # Phase 66 Plan C.5: forward cross_figure_visual_links from the
    # match metadata. Each entry is the dict shape the linker emits
    # (target_figure_id / target_layer / target_age / target_formation
    # / confidence / source). We filter to dicts only so a corrupted
    # list doesn't break the export.
    raw_visual_links = meta.get("cross_figure_visual_links")
    visual_links: list[dict[str, _compat.Any]] = []
    if isinstance(raw_visual_links, list):
        for entry in raw_visual_links:
            if isinstance(entry, dict):
                visual_links.append(entry)
    # Audit 2026-09-05 (tier3-B6): forward the revived map→range-chart
    # bridge result (section ↔ location matches). Filter to dicts only
    # so a corrupted list doesn't break the export.
    raw_matched_location = meta.get("matched_location")
    matched_location: list[dict[str, _compat.Any]] = []
    if isinstance(raw_matched_location, list):
        for entry in raw_matched_location:
            if isinstance(entry, dict):
                matched_location.append(entry)
    # audit 2026-07-31: forward PBDB taxonomy onto the exported
    # metadata so the DwC-A exporter can fill kingdom…family (the
    # columns were hard-coded empty because PanelRecord never carried
    # the PBDB payload).
    _pbdb = meta.get("paleodb")
    # 2026-11-24: a corrupted non-dict ``paleodb`` used to raise here and
    # take the whole run_output.json export down with it.
    pbdb_tax = _pbdb.get("taxonomy") if isinstance(_pbdb, dict) else None
    if not isinstance(pbdb_tax, dict):
        pbdb_tax = None

    def _opt_dict(key: str) -> dict[str, _compat.Any] | None:
        value = meta.get(key)
        return dict(value) if isinstance(value, dict) and value else None

    def _opt_str(key: str) -> str | None:
        value = meta.get(key)
        return str(value) if value is not None and str(value) != "" else None

    return _compat.PanelMetadata(
        paleodb_taxonomy=pbdb_tax,
        # 2026-11-24 (schema 1.4.0): these lived only in raw matches.jsonl —
        # the model forbids extra keys and nothing mapped them, so the
        # canonical package lost the payloads the production gates read.
        llm_request_id=_opt_str("llm_request_id"),
        llm_prompt_version=_opt_str("llm_prompt_version"),
        rlpe_version=_opt_str("rlpe_version"),
        git_commit=_opt_str("git_commit"),
        association_method=_opt_str("association_method"),
        paleodb=_opt_dict("paleodb"),
        gbdb=_opt_dict("gbdb"),
        consensus=_opt_dict("consensus"),
        verification=_opt_dict("verification"),
        emit_band=_opt_str("emit_band"),
        panel_score=meta.get("panel_score"),
        ocr_count=int(meta.get("ocr_count", 0) or 0),
        taxon_count=int(meta.get("taxon_count", 0) or 0),
        figure_number=meta.get("figure_number"),
        page_index=meta.get("page_index"),
        matcher_used=bool(meta.get("matcher_used", False)),
        # Audit 2026-09-05 (tier3-A3): the hardcoded "heuristic" default
        # mislabelled every LLM-first row (which never writes
        # ``matcher_type``) as heuristic matching. When the row carries
        # an ``extraction_method``, surface it instead so the exported
        # provenance reflects the path that actually produced the row.
        matcher_type=str(
            meta.get("matcher_type")
            or ("llm_first" if meta.get("extraction_method") == "llm_first" else "heuristic")
        ),
        matcher_conf=float(meta.get("matcher_conf", 0.0) or 0.0),
        caption_pairs_used=bool(meta.get("caption_pairs_used", False)),
        scale_bar=_compat._scale_bar_from_meta(meta),
        geology_links=_compat._geology_links_from_meta(meta),
        llm_diagnostic=dict(meta.get("llm_diagnostic", {}) or {}),
        extraction_source=str(meta.get("extraction_source", "") or ""),
        extraction_method=str(meta.get("extraction_method", "") or ""),
        needs_review=bool(meta.get("needs_review", False)),
        review_reasons=list(meta.get("review_reasons", []) or []),
        review_tier=_opt_str("review_tier"),
        taxon_group=_opt_str("taxon_group") or _compat.taxon_group_for_species(match.species, meta),
        geology_scope=str(meta.get("geology_scope", "") or ""),
        figure_schematic_data=schematic_data,
        link_source=link_source_val,
        link_confidence=link_confidence_val,
        link_figure_id=link_figure_id_val,
        cross_figure_visual_links=visual_links,
        matched_location=matched_location,
        # 2026-10-24 (scientific review round 4): forward the new
        # identification/age provenance signals so the PanelRecord-based
        # exports (JSONL / xlsx / DwC-A) carry what matches.jsonl carries.
        open_nomenclature_strength=(
            str(meta["open_nomenclature_strength"])
            if meta.get("open_nomenclature_strength")
            else None
        ),
        llm_model_version=(
            str(meta["llm_model_version"]) if meta.get("llm_model_version") else None
        ),
        age_conflicts_dropped=[
            dict(d) for d in (meta.get("age_conflicts_dropped") or []) if isinstance(d, dict)
        ],
    )


def panel_record_from_match(match: _compat.MatchResult) -> _compat.PanelRecord:
    """Convert an internal ``MatchResult`` to a published ``PanelRecord``."""
    meta = match.metadata or {}
    review_reasons = list(meta.get("review_reasons", []) or [])
    for reason in _compat._panel_review_reasons(match):
        if reason not in review_reasons:
            review_reasons.append(reason)
    caption_panel_id = meta.get("caption_panel_id") or match.panel_id
    printed_panel_id = meta.get("printed_panel_id") or meta.get("image_panel_id")
    canonical_panel_id = meta.get("canonical_panel_id") or match.panel_id
    panel_id_source = meta.get("panel_id_source") or ("image_ocr" if printed_panel_id else "legacy")
    # 2026-12-14 (P0 follow-up): must be the same canonical key the taxa
    # table uses, or panel.taxon_id joins to nothing. See _canonical_taxon_id.
    taxon_id = _compat._canonical_taxon_id(match.species)
    geology_context_id = None
    geos = meta.get("geology_links") or []
    if geos and isinstance(geos[0], dict):
        # Round 22 audit: use the shared helper so this ID matches
        # the keys emitted by ``geology_contexts_from_matches`` (which
        # uses prefix ``"geoctx"`` and includes the ``member`` field).
        # The previous inline ``_stable_id("geo", ...)`` call used a
        # different prefix and dropped ``member``, so the join was
        # always broken.
        geology_context_id = _compat._geology_context_id(geos[0])
    # audit 2026-08-05 (Fill Gaps): compute Wilson 95% CI from
    # ``confidence`` and an evidence-count hint
    # (``metadata["matcher_evidence_count"]``, default 5) when the
    # producer did not stamp its own CI bounds. Likewise compute
    # review_priority from review_reasons when the producer did not
    # stamp it directly. Both fall back to the meta-pass-through for
    # producers that already populated the fields (e.g. live review
    # UI, replay scripts, audit scripts).
    _p_hat = float(meta.get("confidence", match.confidence))
    _n_ev = int(meta.get("matcher_evidence_count", 5))
    _ci_low, _ci_high = _compat.wilson_score_interval(_p_hat, _n_ev)
    _ci_low_meta = meta.get("confidence_interval_low")
    _ci_high_meta = meta.get("confidence_interval_high")
    _priority_meta = meta.get("review_priority")
    _ci_low_final = float(_ci_low_meta) if _ci_low_meta is not None else _ci_low
    _ci_high_final = float(_ci_high_meta) if _ci_high_meta is not None else _ci_high
    _priority_final = (
        int(_priority_meta)
        if _priority_meta is not None
        else _compat._review_priority_from_reasons(review_reasons)
    )
    # 2026-12-20 (C): single-source review tier + evidence-weighted
    # confidence. The raw model score stays in ``confidence``; the
    # calibrated score never exceeds it and records its evidence factors.
    _caption_text = (
        getattr(match, "caption_text", None)
        or meta.get("caption_text")
        or match.caption_snippet
        or meta.get("caption_snippet")
    )
    _profile = _compat.compute_confidence_profile(
        raw_confidence=match.confidence,
        species=match.species,
        caption=_caption_text,
        panel_path=match.panel_path,
        panel_id=match.panel_id,
        meta=meta,
    )
    _components = _profile["confidence_components"]
    _needs_review_final = bool(review_reasons) or bool(meta.get("needs_review", False))
    _meta_tier = meta.get("review_tier")
    if isinstance(_meta_tier, str) and _meta_tier in _compat.REVIEW_TIERS:
        _tier_final = _meta_tier
    else:
        _tier_final = _compat.compute_review_tier(
            needs_review=_needs_review_final,
            review_reasons=review_reasons,
            has_species=bool((match.species or "").strip()),
            has_image=bool((match.panel_path or "").strip()),
            species_in_caption=_components.get("species_in_caption"),
            panel_label_matches=_components.get("panel_label_match"),
            confidence_calibrated=_profile["confidence_calibrated"],
        )
    _taxon_group_final = _compat.taxon_group_for_species(match.species, meta)
    _panel_metadata = _compat.panel_metadata_from_match(match)
    _panel_metadata.review_tier = _tier_final
    _panel_metadata.taxon_group = _taxon_group_final
    return _compat.PanelRecord(
        paper_id=match.paper_id,
        figure_id=match.figure_id,
        panel_id=match.panel_id,
        caption_panel_id=str(caption_panel_id) if caption_panel_id is not None else None,
        printed_panel_id=str(printed_panel_id) if printed_panel_id is not None else None,
        # Round 23 audit: ``pipeline_panel_index`` is declared on the
        # schema but is never populated by the pipeline (the two
        # MatchResult construction sites in pipeline.py don't pass
        # it). Use ``getattr`` with a default so a future pipeline
        # site that DOES set ``match.panel_index`` (e.g. via
        # PanelCandidate) is picked up automatically. Until then,
        # the field stays ``None`` — the schema correctly declares
        # it as optional.
        pipeline_panel_index=getattr(match, "panel_index", None),
        canonical_panel_id=str(canonical_panel_id) if canonical_panel_id is not None else None,
        panel_id_source=str(panel_id_source),
        species=match.species,
        taxon_id=taxon_id,
        sample_id=meta.get("sample_id"),
        geology_context_id=geology_context_id,
        panel_path=match.panel_path,
        figure_image_path=meta.get("figure_image_path") or meta.get("image_path"),
        bbox=_compat._validate_bbox(
            match.bbox,
            paper_id=getattr(match, "paper_id", None),
            figure_id=getattr(match, "figure_id", None),
            panel_id=match.panel_id,
        ),
        confidence=float(match.confidence),
        label_text=match.label_text,
        caption_snippet=match.caption_snippet,
        ocr_text=match.ocr_text,
        extraction_method=str(meta.get("extraction_method", "") or ""),
        needs_review=_needs_review_final,
        review_reasons=review_reasons,
        review_tier=_tier_final,
        taxon_group=_taxon_group_final,
        confidence_raw=_profile["confidence_raw"],
        confidence_calibrated=_profile["confidence_calibrated"],
        species_confidence=_profile["species_confidence"],
        panel_association_confidence=_profile["panel_association_confidence"],
        caption_confidence=_profile["caption_confidence"],
        confidence_components=_profile["confidence_components"],
        # audit 2026-08-02 (Schema v1.1.0): forward the three new
        # optional fields from match metadata onto the published
        # PanelRecord. All three are producer-side hints: the
        # defaults (None / False / 0) keep legacy matches valid and
        # the Pydantic model enforces the [0,1] / [0,2] ranges.
        # audit 2026-08-05 (Fill Gaps): the v1.1.0 fields are now
        # COMPUTED locally (Wilson CI / priority heuristic) when the
        # upstream pipeline didn't stamp them — see the variables
        # computed just before the ``return PanelRecord(`` call.
        confidence_interval_low=_ci_low_final,
        confidence_interval_high=_ci_high_final,
        image_verified=bool(meta.get("image_verified", False)),
        review_priority=_priority_final,
        metadata=_panel_metadata,
        paper_metadata=_compat.paper_metadata_from_internal(match.paper_metadata),
    )
