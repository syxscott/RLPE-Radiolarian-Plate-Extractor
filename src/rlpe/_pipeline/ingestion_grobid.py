from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


class IngestionGrobidMixin:
    if TYPE_CHECKING:
        _apply_cross_figure_linker: Any
        _apply_geo_vision: Any
        _apply_morphology_enrichment: Any
        _apply_stage3_bbox_crops: Any
        _cancel_event: Any
        _cross_figure_reassign: Any
        _cross_link_map_and_range_chart: Any
        _emit_progress: Any
        _enter_od_grobid_guard: Any
        _exit_od_grobid_guard: Any
        _fallback_process_without_captions: Any
        _finalize_rows: Any
        _grobid_in_progress: Any
        _grobid_lock: Any
        _link_range_chart_geology: Any
        _paper_knowledge_graphs: Any
        _process_one_pdf_od: Any
        _process_region: Any
        _set_paper_support_text: Any
        _update_paper_context: Any
        config: Any
        gemma_runtime: Any
        grobid: Any
        semantic_engine: Any

    def _process_one_pdf_grobid(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        # audit 2026-07-31: depth-guard the GROBID entry too. The
        # OD "success but zero results" branches re-enter this
        # method; without a bound here, GROBID-down + OD-empty
        # recursed GROBID→OD→GROBID→… forever.
        if not self._enter_od_grobid_guard(paper_id, "GROBID"):
            # 2026-09-17 (Ubuntu v4 trace): consistent with the OD side —
            # return EMPTY so the upstream zero-rows stub records the
            # honest outcome; the old cycle stub also earned a .done
            # marker, hiding the paper from --resume forever.
            _compat.logger.warning(
                "GROBID↔OD fallback abandoned for %s at depth guard — "
                "returning empty (zero-rows stub will be recorded upstream)",
                paper_id,
            )
            return []
        try:
            return self._process_one_pdf_grobid_impl(paper_id, pdf_path)
        finally:
            self._exit_od_grobid_guard()

    def _process_one_pdf_grobid_impl(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        # 2026-09-12: explicit GROBID disable. The /api/isalive probe
        # passes even when the server cannot process PDFs (Windows has
        # no pdfalto binary), so the probe alone can't avoid burning
        # max_retries × timeout on every paper. disable_grobid skips
        # GROBID entirely and goes straight to the OD path.
        if self.config.extra.get("disable_grobid", False):
            _compat.logger.warning(
                "GROBID disabled (disable_grobid=true); going straight to OpenDataLoader for %s",
                pdf_path.name,
            )
            if not self.config.extra.get("disable_od_fallback", False):
                return self._process_one_pdf_od(paper_id, pdf_path)
            return []
        # Phase 43: fast-fail when GROBID is offline. The GrobidClient
        # retry loop burns ``max_retries * timeout`` seconds (up to
        # 900s by default) hammering a closed port. Probe first; if
        # the server doesn't respond to /api/isalive, skip GROBID
        # entirely and go straight to the OD fallback. The user can
        # set ``grobid_no_probe`` via a JSON config file for tests
        # (there is no CLI flag for it).
        if not self.config.extra.get("grobid_no_probe", False):
            try:
                if not self.grobid.is_available(probe_timeout=2.0):
                    _compat.logger.warning(
                        "GROBID server unavailable at %s; skipping retries, "
                        "falling back to OpenDataLoader for %s",
                        self.config.grobid_url,
                        paper_id,
                    )
                    if not self.config.extra.get("disable_od_fallback", False):
                        return self._process_one_pdf_od(paper_id, pdf_path)
                    return []
            except Exception as exc:
                # is_available() shouldn't raise, but if it does,
                # fall through to the regular retry path.
                _compat.logger.debug("GROBID is_available probe raised: %s", exc)
        # Phase 29: mark this paper as currently in the GROBID code
        # path so the OD-fallback path can detect re-entry and break
        # the GROBID↔OD cycle. Cleared in the finally block.
        # Phase 59 (Bug 2.1): guarded by ``_grobid_lock`` so concurrent
        # workers can't miss the cycle guard or leak the entry.
        with self._grobid_lock:
            self._grobid_in_progress.add(paper_id)
        try:
            return self._process_one_pdf_grobid_inner(paper_id, pdf_path)
        finally:
            # Phase 29: clear the cycle-guard entry on every exit path
            # so the OD↔GROBID fallback doesn't leak paper_ids across
            # unrelated papers.
            with self._grobid_lock:
                self._grobid_in_progress.discard(paper_id)

    def _process_one_pdf_grobid_inner(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        """Inner body of ``_process_one_pdf_grobid`` (Phase 29 split).

        Extracted so the cycle-guard setup / teardown at the
        outer ``_process_one_pdf_grobid`` wraps everything in a
        single ``try / finally`` block without rewriting 150 lines of
        indent.

        Audit 2026-09-01 (architectural P1 #9 — full sweep): check
        ``self._cancel_event`` at function entry, mirroring the
        sibling OD inner (``_process_one_pdf_od_inner``). The cancel
        signal propagates from the GUI / API click → top-of-pool loop
        → each worker thread → HERE. Without this inner check, the
        GROBID path kept running for up to 30 s (one LLM API call's
        timeout) after Cancel.
        """
        if self._cancel_event is not None and self._cancel_event.is_set():
            _compat.logger.info(
                "_process_one_pdf_grobid_inner: cancel_event already set on entry to %s; "
                "returning empty rows",
                paper_id,
            )
            return []
        grobid_result = self.grobid.process_pdf(pdf_path, self.config.resolved_output_dir())

        if not grobid_result.success:
            error = grobid_result.error or "GROBID returned no result"
            _compat.logger.warning(
                "GROBID failed (%s); TEI captions empty — will fall back "
                "to OpenDataLoader unless disable_od_fallback is set",
                error,
            )
        tei_captions = grobid_result.captions if grobid_result.success else []
        # Extract paper-level metadata (DOI, abstract, authors, journal, year, ...)
        # from the GROBID TEI. Falls back to an empty record on failure.
        try:
            paper_meta = _compat.parse_paper_metadata_from_tei(grobid_result.tei_xml or "")
        except Exception:
            paper_meta = _compat.PaperMetadata(source="none")
        self._update_paper_context(
            paper_id=paper_id,
            metadata=paper_meta,
            sections=getattr(grobid_result, "fulltext_sections", None),
        )

        pages = _compat.render_pdf_pages(
            pdf_path, self.config.figures_dir() / paper_id, dpi=self.config.render_dpi
        )
        results: list[dict[str, Any]] = []

        # 全文地质信息抽取与物种关系链接（可选使用LLM增强）
        section_links: dict[str, list[dict[str, Any]]] = {}
        knowledge_graph: dict[str, Any] | None = None
        use_geology_llm = (
            bool(self.config.extra.get("use_geology_llm", False)) and self.gemma_runtime is not None
        )
        species_seed = sorted(
            {ent.text for cap in tei_captions for ent in (cap.entities or []) if ent and ent.text}
        )
        if grobid_result.fulltext_sections:
            # 2026-09-15 (softening): genus-support context, mirrors the
            # OD-path site.
            self._set_paper_support_text(paper_id, grobid_result.fulltext_sections)
            section_links = _compat.link_species_to_geology(
                species_names=species_seed,
                sections=grobid_result.fulltext_sections,
                llm_runtime=self.gemma_runtime if use_geology_llm else None,
            )
            knowledge_graph = _compat.build_knowledge_graph(section_links)
            # Audit 2026-09-05 (tier3-C2): paper-level capture, mirrors
            # the OD-path site (skip an empty graph, 2026-12-20).
            if knowledge_graph and (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
                self._paper_knowledge_graphs[paper_id] = knowledge_graph

        if not pages:
            return []

        # Fallback: when TEI captions are unavailable, do visual-first extraction.
        # Phase 29: prefer OpenDataLoader over the visual-only stub.
        # OD doesn't need a server, so when GROBID is down we still
        # get real caption-image pairing (esp. helpful for JA/ZH
        # papers whose caption markers wouldn't match the visual
        # fallback's regex). The visual-only stub is now the last
        # resort, used only when both GROBID and OD fail.
        if not tei_captions:
            # Log the failure mode for the operator. ``retry_count``
            # and ``error_type`` were populated by
            # ``GrobidClient.process_pdf`` in Phase 29.
            _compat.logger.warning(
                "GROBID produced no captions for %s (retries=%d, error_type=%s, error=%s)",
                paper_id,
                grobid_result.retry_count,
                grobid_result.error_type,
                # Truncate error to keep log lines readable. The
                # full error string can be 1000+ chars (full traceback).
                (grobid_result.error or "")[:200],
            )
            # Attempt OD fallback unless OD is explicitly disabled.
            if not self.config.extra.get("disable_od_fallback", False):
                od_results = self._process_one_pdf_od(paper_id, pdf_path)
                if od_results:
                    _compat.logger.info(
                        "GROBID → OpenDataLoader fallback succeeded for %s (%d rows)",
                        paper_id,
                        len(od_results),
                    )
                    # Tag the rows so the consumer can see this came
                    # from OD-after-GROBID-failure.
                    for row in od_results:
                        row.setdefault("extraction_source", "od_after_grobid_failed")
                        row.setdefault(
                            "ingestion_warning",
                            f"GROBID failed ({grobid_result.error_type}); OD fallback used.",
                        )
                    return od_results
                _compat.logger.warning(
                    "OpenDataLoader fallback also failed for %s; falling back to visual-only stub.",
                    paper_id,
                )
            # 2026-09-17 (audit P2): raw _process_region output bypassed
            # dedup/filtering/review stamps and was checkpointed as
            # complete. Funnel through _finalize_rows like every path.
            return self._finalize_rows(
                self._fallback_process_without_captions(
                    paper_id,
                    pages,
                    paper_metadata=paper_meta,
                ),
                pdf_path=pdf_path,
            )

        # Audit 2026-07-26 M2: cache detect_figure_regions results per
        # page so adjacent captions (whose candidate_pages overlap) do
        # not re-run YOLO inference on the same page. The OD path
        # already uses a two-pass enum (pipeline.py:4617); only this
        # GROBID path re-detected per caption. YOLO on CPU is
        # seconds/inference, so redundant calls added minutes to a
        # 20-caption run.
        yolo_path = self.config.yolo_model_path if self.config.use_yolo_figures else None
        regions_cache: dict[int, list] = {}

        for idx, caption in enumerate(tei_captions, start=1):
            self._emit_progress(
                idx - 1,
                max(1, len(tei_captions)),
                f"[{idx}/{len(tei_captions)}] {caption.figure_id}",
            )

            best_page = _compat.choose_best_page(
                pages,
                caption.figure_number,
                caption.caption,
                window=self.config.caption_window,
            )
            if best_page is None:
                continue
            caption.page_index = best_page.page_index

            # Phase 59 (Bug 2.8): candidate-pages expansion now uses
            # ``self.config.caption_window`` as the radius instead of
            # the hardcoded ±1 offset. Operators can widen the
            # cross-page figure search without code changes.
            candidate_pages = [best_page]
            radius = max(1, int(self.config.caption_window))
            for offset in range(1, radius + 1):
                prev_idx = best_page.page_index - 1 - offset
                next_idx = best_page.page_index - 1 + offset
                if prev_idx >= 0:
                    candidate_pages.insert(0, pages[prev_idx])
                if next_idx < len(pages):
                    candidate_pages.append(pages[next_idx])

            # Phase X: caption text mentions a plate but the caption_window
            # expansion found very few candidate pages — the actual figure is
            # likely on a、集中图版页 at the end of the document that lies
            # beyond the normal window range.  Supplement the candidates.
            existing_indexes = {cp.page_index for cp in candidate_pages}
            if len(candidate_pages) <= 2 and caption.caption:
                _PLATE_KW_RE = __import__("re", fromlist=["compile"]).compile(
                    r"\b(?:plate|pl\.?|figure\s*(?:plate|section)|图版|图版说明)\b",
                    re.IGNORECASE,
                )
                if _PLATE_KW_RE.search(caption.caption):
                    plate_pages = [
                        p
                        for p in _compat.find_plate_pages(pages)
                        if p.page_index not in existing_indexes
                    ]
                    candidate_pages.extend(plate_pages[:3])

            chosen_regions = []
            for page in candidate_pages:
                if page.page_index not in regions_cache:
                    regions_cache[page.page_index] = _compat.detect_figure_regions(
                        page,
                        yolo_model_path=yolo_path,
                        yolo_conf=self.config.yolo_conf_threshold,
                        yolo_iou=self.config.yolo_iou_threshold,
                        yolo_device=self.config.yolo_device,
                    )
                regions = regions_cache[page.page_index]
                if regions:
                    chosen_regions.extend(regions)
            if not chosen_regions:
                continue

            chosen_regions.sort(key=lambda r: (-r.score, r.page_index, r.bbox[1], r.bbox[0]))
            # Audit 2026-08-02 (Wave B cost control): cap regions to bound LLM
            # cost on dense papers. Default 3 per caption.
            if len(chosen_regions) > self.config.max_regions_per_caption:
                dropped = len(chosen_regions) - self.config.max_regions_per_caption
                _compat.logger.info(
                    "max_regions_per_caption=%d cap dropped %d lower-scored regions for fig=%s",
                    self.config.max_regions_per_caption,
                    dropped,
                    caption.figure_id,
                )
                chosen_regions = chosen_regions[: self.config.max_regions_per_caption]
            # Audit 2026-08-02 (multi-region fallback): this used to take
            # only the first (best-scoring) chosen region and
            # discard the rest. Multi-plate papers (Bandini 2011: 9 plates
            # / 215 panels) put each plate in its own region, so 8/9 plates
            # were silently dropped. We now process every retained chosen
            # region and merge the rows, keeping the highest-scoring region's
            # version of any panel that two regions both detect.
            all_region_results: list[dict[str, Any]] = []
            seen_panels: set[tuple[Any, Any]] = set()
            for _region_pos, region in enumerate(chosen_regions):
                region_img = (
                    _compat.imread_unicode(region.crop_path)
                    if region.crop_path
                    else _compat.imread_unicode(best_page.image_path)
                )
                if region_img is None:
                    continue

                figure_matches = self._process_region(
                    paper_id=paper_id,
                    figure_id=caption.figure_id,
                    # P0 2026-12-14: give every region after the first its own
                    # crop-filename prefix, otherwise the regions share one
                    # directory and overwrite each other's panel images.
                    panel_name_prefix="" if _region_pos == 0 else f"r{_region_pos + 1}_",
                    caption=caption,
                    region_img=region_img,
                    region=region,
                    figure_index=idx,
                    section_links=section_links,
                    grobid_sections=grobid_result.fulltext_sections,
                    knowledge_graph=knowledge_graph,
                    best_page_index=best_page.page_index,
                    paper_metadata=paper_meta,
                )
                # Dedup by (figure_id, panel_id). Rows without a panel_id
                # (stubs such as RANGE_CHART placeholders / ingestion
                # warnings carry panel_id=None) are never deduped — they
                # are not panels and collapsing them would lose data.
                # audit 2026-08-05 (Fill Gaps): stamp ``figure_type``,
                # ``figure_image_path`` / ``image_path``, ``panel_ids``,
                # and ``extraction_method`` on every match produced
                # by this GROBID region. The FigureRecord exporter
                # (``src/rlpe/converters.py:figure_records_from_matches``)
                # reads these keys from ``match.metadata``; without
                # the stamps the GROBID path emitted FigureRecords
                # with all four fields at defaults.
                _grobid_fig_type = getattr(
                    caption, "figure_type", None
                ) or _compat.classify_figure_type(
                    getattr(caption, "text", "") or "", region.crop_path
                )
                _grobid_panel_ids = [
                    other.get("panel_id") for other in figure_matches if other.get("panel_id")
                ]
                _grobid_image_path = region.crop_path or best_page.image_path
                for match in figure_matches:
                    panel_id = match.get("panel_id")
                    match_meta = match.get("metadata", {})
                    match_meta["figure_type"] = _grobid_fig_type
                    if _grobid_image_path is not None:
                        match_meta["image_path"] = _grobid_image_path
                        match_meta["figure_image_path"] = _grobid_image_path
                    match_meta["panel_ids"] = _grobid_panel_ids
                    if not match_meta.get("extraction_method"):
                        match_meta["extraction_method"] = "grobid_heuristic"
                    if not match_meta.get("extraction_source"):
                        match_meta["extraction_source"] = "grobid"
                    match["metadata"] = match_meta
                    if not panel_id:
                        all_region_results.append(match)
                        continue
                    key = (match.get("figure_id"), panel_id)
                    if key in seen_panels:
                        continue
                    seen_panels.add(key)
                    all_region_results.append(match)
            results.extend(all_region_results)
        # Cross-figure panel reassignment (same rationale as the OD path
        # at the bottom of ``_process_one_pdf_od``): GROBID can also emit
        # orphan figures — a thumbnail or sub-image of the real plate that
        # gets a placeholder/empty caption and therefore no species. Without
        # reassignment those panels are silently dropped. The OD path has
        # always done this; applying it here keeps the two extraction paths
        # consistent so the eval numbers don't swing depending on which
        # upstream extractor happened to run.
        results = self._cross_figure_reassign(results)
        # Apply the same post-processing chain as the OD path so GROBID
        # papers get identical enrichment (range-chart geology, map
        # bridging, multi-modal geology vision, Stage 3 bbox/crop).
        # Audit BUG-2: pre-fix, this block was missing, so GROBID papers
        # silently skipped all four enrichment steps.
        results = self._link_range_chart_geology(results)
        # Audit 2026-09-05 (tier3-B5): mirror the OD-path order — geo
        # vision BEFORE the map→range-chart bridge, so the bridge sees
        # the vision-derived map location names.
        if self.config.extra.get("use_geo_vision", False) and self.semantic_engine is not None:
            results = self._apply_geo_vision(results, paper_id)
        results = self._cross_link_map_and_range_chart(results)
        # Audit 2026-08-17: read the typed ``llm_stage3_enabled``
        # attribute directly (not ``config.extra.get(...)``). The CLI
        # wires the value into the constructor as a typed kwarg, but
        # the gate used to read from ``config.extra`` and never received
        # the value -- so the GROBID path's Stage 3 enrichment was
        # silently disabled.
        if self.config.llm_stage3_enabled and self.semantic_engine is not None:
            results = self._apply_stage3_bbox_crops(results, paper_id)
        # cross_figure_linker reads geology_links / range_chart_data populated
        # by the enrichment steps above; runs after them so the linker sees
        # complete context.  Mirrors the OD-path call at line 517.
        if self.config.extra.get("cross_figure_linker_enabled", True):
            try:
                results = self._apply_cross_figure_linker(results, paper_id)
            except Exception as exc:  # defensive
                _compat.logger.warning(
                    "cross_figure_linker failed for paper=%s (GROBID path): %s",
                    paper_id,
                    exc,
                )
        # Audit P1-5: append an ingestion-failed warning stub when
        # GROBID failed so the failure is visible in run_output.warnings.
        if not grobid_result.success and not results:
            results.append(
                {
                    "paper_id": paper_id,
                    "figure_id": "_ingestion_grobid_failed",
                    "panel_id": None,
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": pdf_path.name,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": {
                        "extraction_source": "grobid_failed",
                        "ingestion_error": grobid_result.error or "GROBID returned no result",
                        "ingestion_warning": True,
                    },
                }
            )
        # Round 11: post-process pipeline output (dedup + stub-row filter).
        # See ``_finalize_rows`` docstring for what each rule does.
        # Audit 2026-09-05 (tier3-D4): the per-path geology-link paleo
        # enrichment moved INTO ``_finalize_rows`` so the OD path (and
        # every LLM-first row) gets it too — this GROBID-only loop was
        # the sole call site, which is why no committed OD-path artifact
        # ever carried a non-null paleo_latitude.
        # Audit 2026-08-02: Stage 6 morphology enrichment (GROBID
        # path). Same opt-in + dedup + privacy rules as the OD path
        # — see ``_apply_morphology_enrichment`` for the full logic.
        if self.config.llm_stage_6:
            results = self._apply_morphology_enrichment(
                results, paper_id, grobid_result.fulltext_sections
            )
        return self._finalize_rows(results, pdf_path=pdf_path)
