"""Run-output assembly and streaming serialization."""

from __future__ import annotations

from . import _compat


def _coerce_provenance(
    provenance: _compat.ProvenanceRecord | dict[str, _compat.Any],
) -> _compat.ProvenanceRecord:
    """Accept either a :class:`ProvenanceRecord` or a plain dict and
    return a fully-validated :class:`ProvenanceRecord`.

    Used by ``run_output_from_provenance`` (Phase 63 Plan 6.1, Bug 6.1)
    so callers (GUI, web ``Job.rows``, CLI export) can pass either
    form. Mirrors ``_coerce_run_output_from_dict`` in
    ``exporters.archive``: a partial dict (``{job_id, source}`` from
    the GUI) is backfilled with harmless stub values rather than
    rejected. This keeps the legacy ``ProvenanceRecord``-only callers
    fully compatible.
    """
    if isinstance(provenance, _compat.ProvenanceRecord):
        return provenance
    if not isinstance(provenance, dict):
        raise TypeError(
            f"provenance must be ProvenanceRecord or dict, got {type(provenance).__name__}"
        )
    prov = dict(provenance)
    allowed_keys = {
        "pipeline_version",
        "schema_version",
        "git_commit",
        "git_dirty",
        "config_snapshot",
        "input_sha256",
        "timestamp_utc",
        "host",
        "python_version",
    }
    prov = {k: v for k, v in prov.items() if k in allowed_keys}
    prov.setdefault("pipeline_version", "unknown")
    prov.setdefault("schema_version", "1.0.0")
    prov.setdefault("git_commit", "unknown")
    prov.setdefault("git_dirty", False)
    prov.setdefault("timestamp_utc", "1970-01-01T00:00:00Z")
    prov.setdefault("host", "unknown")
    prov.setdefault("python_version", "unknown")
    return _compat.ProvenanceRecord(**prov)


def run_output_from_provenance(
    provenance: _compat.ProvenanceRecord | dict[str, _compat.Any],
    matches: list[_compat.MatchResult] | None,
    *,
    paper_morphologies: list[dict[str, _compat.Any]] | None = None,
    paper_knowledge_graphs: list[dict[str, _compat.Any]] | None = None,
    paper_range_charts: list[dict[str, _compat.Any]] | None = None,
    engine_mix: dict[str, _compat.Any] | None = None,
    include_panels: bool = True,
) -> dict[str, _compat.Any]:
    """Build a JSON-serializable RunOutput dict from a provenance and a
    list of ``MatchResult`` instances. Use this before writing the
    canonical JSONL.

    The first-stage product data package includes the panels plus the
    deduped papers/figures/taxa/samples/geology_contexts/localities
    views. The paleocoordinates view is empty in the first stage
    because no paleocoord backend is wired yet; when localities are
    present we emit a single ``paleocoord_backend_missing`` warning
    so consumers can tell the empty list is reserved, not forgotten.

    Audit L1: ``matches=None`` is now treated as an empty list. The
    previous signature had no None guard, so a caller that passed
    ``None`` (e.g. an early-exit pipeline branch with no matches yet)
    raised ``TypeError: object of type 'NoneType' has no len()``
    inside the ``*_records_from_matches`` helpers. An empty list
    produces an empty RunOutput with the provenance still attached —
    which is the correct degraded behavior.

    Phase 63 Plan 6.1 (Bug 6.1): ``provenance`` may now be a plain
    ``dict`` (mirrors ``write_dwca_zip``'s accept-dict behaviour).
    A partial dict is backfilled with stub fields so the GUI's
    truncated provenance (``{job_id, source}``) does not blow up
    ``ProvenanceRecord.model_validate``.

    Audit 2026-08-02: ``paper_morphologies`` carries the Stage-6
    MorphologyRecord dicts produced by
    ``RadiolarianPipeline._apply_morphology_enrichment`` for the
    paper. Merged with per-row ``metadata["morphology"]`` fallbacks
    so existing tests keep working.
    """
    provenance = _compat._coerce_provenance(provenance)
    matches = [] if matches is None else matches
    # 2026-12-19 (P2): ``include_panels=False`` lets the streaming writer
    # build every other view without materialising the (dominant) panels
    # array; it streams that one itself.
    panel_dump = (
        [_compat.panel_record_from_match(m).model_dump() for m in matches] if include_panels else []
    )
    # Initialise warnings_dump BEFORE the helpers that may append
    # their own warnings (paper_metadata_cleanup failure,
    # paleo_reconstruction backend failure). The earlier order —
    # define warnings_dump at the end — caused an F821 undefined-
    # name error in the Round 23 cleanup pass.
    warnings_dump = _compat.warnings_from_matches(matches)
    # F14 (audit 2026-09-07): build paper_id → (source_pdf, sha256)
    # mapping from the provenance's input_sha256 dict so PaperRecord
    # can populate its previously-dead source_pdf / pdf_sha256 fields.
    pdf_info: dict[str, tuple[str, str]] = {}
    try:
        from pathlib import Path as _Path

        from rlpe.utils import stable_id as _sid

        for filepath, sha256 in (provenance.input_sha256 or {}).items():
            _pid = _sid(_Path(filepath))
            basename = _Path(filepath).name
            pdf_info[_pid] = (basename, sha256)
    except Exception:
        # 2026-10-24 (code audit): a crash here silently dropped
        # source_pdf / pdf_sha256 from PaperRecord exports — the
        # provenance trail vanished with no signal. Surface it.
        _compat.logger.warning(
            "pdf_info mapping from provenance.input_sha256 failed; "
            "source_pdf/pdf_sha256 will be missing from paper records",
            exc_info=True,
        )
    paper_dump, paper_warns = _compat.paper_records_from_matches(matches, pdf_info=pdf_info)
    if paper_warns:
        warnings_dump = warnings_dump + paper_warns
    figure_dump = _compat.figure_records_from_matches(matches)
    # 2026-12-20 (D): non-radiolarian companion taxa are exported separately
    # from the radiolarian taxa main table (each still carries taxon_group).
    _taxon_all = _compat.taxon_records_from_matches(matches)
    taxon_dump = [t for t in _taxon_all if (t.get("taxon_group") or "Radiolaria") == "Radiolaria"]
    companion_taxon_dump = [
        t for t in _taxon_all if (t.get("taxon_group") or "Radiolaria") != "Radiolaria"
    ]
    sample_dump = _compat.sample_records_from_matches(matches)
    geology_dump = _compat.geology_contexts_from_matches(matches)
    locality_dump = _compat.locality_records_from_geology(matches)
    # Round 20: wire GPlates-style paleocoordinate reconstruction.
    # Previously the ``paleo_coordinates`` view was hard-coded empty
    # with a ``paleocoord_backend_missing`` warning. The backend
    # exists in ``rlpe.paleo_reconstruction`` (Euler pole table for
    # 14 plates, 0-250 Ma range) but was never connected. Now we
    # call ``paleo_coordinates_from_localities`` which pairs each
    # locality with its associated geology context (by locality_id),
    # runs ``reconstruct_paleo_position`` for the context's
    # ``ma_mid``, and emits a ``PaleoCoordinateRecord`` per locality.
    # Localities without coordinates are skipped silently. The
    # warning is no longer emitted since the backend is live.
    paleo_dump, paleo_warns = _compat.paleo_coordinates_from_localities(locality_dump, geology_dump)
    if paleo_warns:
        warnings_dump = warnings_dump + paleo_warns
    # Audit 2026-08-02: Stage 6 morphology records. ``paper_morphologies``
    # is a list of dicts the pipeline helper built per-paper; the
    # ``matches`` parameter is also checked so per-row ``metadata[
    # "morphology"]`` fallbacks keep working (tests + legacy paths).
    morphology_dump = _compat.morphology_records_from_matches(
        matches, paper_morphologies=paper_morphologies
    )
    # Audit 2026-09-05 (tier3-C5): paper-level knowledge-graph and
    # range-chart views, captured by the pipeline (``_paper_
    # knowledge_graphs`` / ``_paper_range_charts``) and drained by
    # ``run()``. Both payloads were previously computed and dropped:
    # the graph only reached ``save_intermediate`` manifests and the
    # range charts lived solely on stub rows that ``_finalize_rows``
    # strips. Free-form dicts (the graph shape comes from
    # ``geology_extraction.build_knowledge_graph``, the chart shape
    # from ``range_chart_extractor.RangeChartResult.to_dict()`` with a
    # ``figure_id`` key added) so the export round-trips without a
    # nested Pydantic model.
    knowledge_graphs_dump = [kg for kg in (paper_knowledge_graphs or []) if kg]
    range_charts_dump = [rc for rc in (paper_range_charts or []) if rc]
    return {
        "schema_version": provenance.schema_version,
        "provenance": provenance.model_dump(),
        "papers": paper_dump,
        "figures": figure_dump,
        "panels": panel_dump,
        "taxa": taxon_dump,
        "companion_taxa": companion_taxon_dump,
        "samples": sample_dump,
        "geology_contexts": geology_dump,
        "localities": locality_dump,
        "paleo_coordinates": paleo_dump,
        "morphologies": morphology_dump,
        "knowledge_graphs": knowledge_graphs_dump,
        "range_charts": range_charts_dump,
        "warnings": warnings_dump,
        # 2026-11-24 (schema 1.4.0): batch-level engine composition
        "engine_mix": dict(engine_mix) if isinstance(engine_mix, dict) else {},
    }


def write_run_output_streaming(
    path: _compat.Path,
    provenance: _compat.ProvenanceRecord | dict[str, _compat.Any],
    matches: list[_compat.MatchResult] | None,
    *,
    paper_morphologies: list[dict[str, _compat.Any]] | None = None,
    paper_knowledge_graphs: list[dict[str, _compat.Any]] | None = None,
    paper_range_charts: list[dict[str, _compat.Any]] | None = None,
    engine_mix: dict[str, _compat.Any] | None = None,
) -> dict[str, int]:
    """Write ``run_output.json``, streaming the ``panels`` array.

    ``panels`` is one record per row and dominates the document (measured:
    311 KB of a 499 KB run_output.json for 35 rows). Building the whole dict
    first cost a second full copy of that array plus the serialised string.
    Returns the data-inventory counts so the caller can stamp the manifest
    without holding the document.
    """
    views = _compat.run_output_from_provenance(
        provenance,
        matches,
        paper_morphologies=paper_morphologies,
        paper_knowledge_graphs=paper_knowledge_graphs,
        paper_range_charts=paper_range_charts,
        engine_mix=engine_mix,
        include_panels=False,
    )
    rows = [] if matches is None else matches
    # The views dict carries an empty ``panels`` placeholder; drop it so
    # the streamed array below is the only one in the document.
    views.pop("panels", None)
    _compat.ensure_dir(path.parent)
    fd, tmp_name = _compat.tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with _compat.os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("{\n")
            first = True
            for key, value in views.items():
                if not first:
                    fh.write(",\n")
                first = False
                fh.write(f"  {_compat.json.dumps(key)}: ")
                _compat.json.dump(value, fh, ensure_ascii=False, default=_compat._json_default)
                if key == "figures":
                    # Stream the dominant array instead of materialising it.
                    fh.write(',\n  "panels": [')
                    for i, m in enumerate(rows):
                        if i:
                            fh.write(",")
                        _compat.json.dump(
                            _compat.panel_record_from_match(m).model_dump(),
                            fh,
                            ensure_ascii=False,
                            default=_compat._json_default,
                        )
                    fh.write("]")
            fh.write("\n}\n")
            fh.flush()
            _compat.os.fsync(fh.fileno())
        _compat.os.replace(tmp_name, path)
    except Exception:
        try:
            _compat.os.unlink(tmp_name)
        except OSError:
            pass
        raise
    kg_nodes = sum(
        len(kg.get("nodes") or []) for kg in (paper_knowledge_graphs or []) if isinstance(kg, dict)
    )
    kg_edges = sum(
        len(kg.get("edges") or []) for kg in (paper_knowledge_graphs or []) if isinstance(kg, dict)
    )
    return {
        "matches_rows": len(rows),
        "panels": len(rows),
        "figures": len(views["figures"]),
        "taxa": len(views["taxa"]),
        "samples": len(views["samples"]),
        "geology_contexts": len(views["geology_contexts"]),
        "localities": len(views["localities"]),
        "paleo_coordinates": len(views["paleo_coordinates"]),
        "morphologies": len(views["morphologies"]),
        "range_charts": len(views["range_charts"]),
        "knowledge_graph_nodes": kg_nodes,
        "knowledge_graph_edges": kg_edges,
    }
