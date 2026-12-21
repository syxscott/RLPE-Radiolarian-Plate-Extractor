from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")

from pathlib import Path
from typing import Any

from ..types import PaperMetadata


class IngestionMixin:


    def _enter_od_grobid_guard(self, paper_id: str, path_name: str) -> bool:
        """Enter the OD↔GROBID fallback chain; False means the chain is
        already too deep and the caller must NOT recurse further.

        Audit 2026-09-06 (coverage-25 run): the rejection path used to
        KEEP the incremented depth — the caller returns its stub before
        reaching the ``finally`` that calls ``_exit_od_grobid_guard``,
        so every rejected paper permanently leaked +1 into the
        thread-local counter. In a 25-paper batch this snowballed:
        depths observed 3,4,5,…,22 across consecutive papers, each
        paper after the first few instantly rejected and emitted as a
        zero-row stub. Roll the increment back on rejection, and
        ``_process_one_pdf`` additionally resets the counter per paper
        (the bound is per-paper recursion depth by design)."""
        depth = getattr(self._od_grobid_depth, "depth", 0) + 1
        if depth >= 4:
            # Cap=4, not 3: the LEGITIMATE fallback chain is exactly
            # OD(1) → GROBID(2) → OD-retry(3) — when GROBID is down and
            # OD's first pass found nothing, the OD-retry at depth 3 is
            # the paper's last real chance. The old cap=3 rejected that
            # retry as a "cycle", so in any GROBID-down environment
            # every paper whose first OD pass came up empty was stamped
            # ``_ingestion_od_cycle`` without processing. The 4th enter
            # (GROBID again after the retry) is the actual infinite
            # cycle the guard exists to stop.
            _compat.logger.warning(
                "OD↔GROBID fallback cycle detected for %s (%s at depth=%d); "
                "abandoning recursive fallback.",
                paper_id,
                path_name,
                depth,
            )
            return False
        self._od_grobid_depth.depth = depth
        return True


    def _exit_od_grobid_guard(self) -> None:
        depth = getattr(self._od_grobid_depth, "depth", 0)
        self._od_grobid_depth.depth = max(depth - 1, 0)


    def _make_od_grobid_cycle_stub(
        self, paper_id: str, pdf_path: Path, source: str
    ) -> dict[str, Any]:
        """Ingestion-failure stub emitted when the GROBID↔OD fallback
        chain is cut by the depth guard — the failure must stay visible
        in run_output.warnings instead of producing 0 rows with 0
        diagnostics (mirrors the ``_ingestion_*`` stub shape)."""
        return {
            "paper_id": paper_id,
            "figure_id": f"_ingestion_{source}_cycle",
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
                "extraction_source": f"{source}_cycle",
                # 2026-09-14 (stub honesty): with GROBID disabled the
                # "cycle" is really "OD produced nothing twice" — name
                # the actual failure so operators stop chasing the
                # disabled GROBID server.
                "ingestion_error": (
                    "OD↔GROBID fallback cycle detected; recursive fallback abandoned"
                    if not self.config.extra.get("disable_grobid", False)
                    else "OD produced no usable results on repeated passes and GROBID is disabled "
                    "(disable_grobid=true); no fallback available"
                ),
                "ingestion_warning": True,
            },
        }


    def _record_od_zero_results_warning(
        self,
        paper_id: str,
        n_figs: int,
        skip_reasons: dict[str, int],
        llm_available: bool,
    ) -> None:
        """Structured warning for the OD-figure-loop-yielded-zero-results
        case (2026-09-14). Before this, a run where every figure was
        skipped produced exactly one opaque ``_ingestion_grobid_cycle``
        stub and nothing else — the operator could not distinguish
        "all figures had no readable images" from "the LLM was down"
        from "every figure was a non-plate type". The breakdown makes
        the next diagnostic step obvious."""
        try:
            from ..utils import _WARNINGS, _WARNINGS_LOCK

            breakdown = (
                ", ".join(f"{k}={v}" for k, v in sorted(skip_reasons.items()))
                or "no skips recorded (figures may have produced empty results)"
            )
            msg = (
                f"OD extracted {n_figs} figure(s) for {paper_id} but the "
                f"figure loop produced 0 results (skip breakdown: {breakdown}; "
                f"llm_available={llm_available}). GROBID fallback is disabled "
                f"(disable_grobid=true), so the paper ends with 0 rows."
            )
            with _WARNINGS_LOCK:
                _WARNINGS.append(
                    {
                        "label": "od_zero_results",
                        "paper_id": paper_id,
                        "message": msg,
                        "timestamp": _compat.time.time(),
                    }
                )
            _compat.logger.warning(msg)
        except Exception:
            _compat.logger.debug("od_zero_results warning emit failed", exc_info=True)


    def _process_one_pdf_od(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        if not self._enter_od_grobid_guard(paper_id, "OD"):
            # 2026-09-17 (Nakae probe): return EMPTY, not a stub — the
            # depth-4 guard firing here means the depth-3 OD retry (the
            # paper's last real chance) came back empty; an honest empty
            # return lets the upstream zero-rows stub path record it. The
            # old cycle stub also earned a .done marker, permanently
            # hiding the paper from --resume.
            _compat.logger.warning(
                "OD↔GROBID fallback abandoned for %s — returning empty "
                "(zero-rows stub will be recorded upstream)",
                paper_id,
            )
            # 2026-12-14 (audit pipeline_a P1-2): remember that this paper
            # was ABANDONED, not merely empty. Upstream turns the empty
            # return into an _ingestion_zero_rows stub, and that id is one
            # of the ones allowed to earn a .done marker — which would hide
            # the paper from --resume forever.
            self._od_abandoned_papers.add(paper_id)
            return []
        try:
            return self._process_one_pdf_od_inner(paper_id, pdf_path)
        finally:
            self._exit_od_grobid_guard()


    def _process_one_pdf_od_inner(self, paper_id: str, pdf_path: Path) -> list[dict[str, Any]]:
        # Audit 2026-09-01 (architectural P1 #9): cancel_event was only
        # checked at the TOP-LEVEL pool loop, so a Cancel arriving
        # mid-worker (after the OD call started but before the LLM stage)
        # could still keep the worker pinned for 30-60 s while an LLM
        # API call returned. Check at every inner-function entry too
        # — short-circuits the worker immediately when the user clicks
        # Cancel so the pool can shut down cleanly.
        if self._cancel_event is not None and self._cancel_event.is_set():
            _compat.logger.info(
                "_process_one_pdf_od_inner: cancel_event already set on entry to %s; "
                "returning empty rows",
                paper_id,
            )
            return []
        self._paper_content_flags[paper_id] = {
            "figures": 0,
            "plate_figures": 0,
            "range_chart_figures": 0,
        }
        od_result = self.od_extractor.extract(pdf_path, self.config.resolved_output_dir())

        if not od_result.success:
            error = od_result.error or "unknown error"
            _compat.logger.warning(
                "OpenDataLoader failed (%s); falling back to GROBID+layout",
                error,
            )
            # Phase 29 cycle guard: if we're already inside the GROBID
            # code path (i.e. GROBID failed → OD called us → OD also
            # failed), skip the recursive GROBID call to avoid an
            # infinite loop. Return empty so the caller can fall
            # through to the visual-stub fallback.
            with self._grobid_lock:
                cycle_detected = paper_id in self._grobid_in_progress
            if cycle_detected:
                _compat.logger.warning(
                    "Skipping recursive GROBID fallback for %s; OD↔GROBID cycle detected.",
                    paper_id,
                )
                fallback = []
            else:
                fallback = self._process_one_pdf_grobid(paper_id, pdf_path)
            # Audit P1-5: append an ingestion-failed warning stub so
            # the failure is visible in run_output.warnings instead of
            # being silently dropped. Without this, a corrupt PDF (or
            # a stale OD subprocess) produces 0 rows AND 0 warnings,
            # leaving the user with no diagnostic signal.
            return fallback + [
                {
                    "paper_id": paper_id,
                    "figure_id": "_ingestion_od_failed",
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
                        "extraction_source": "od_failed",
                        "ingestion_error": error,
                        "ingestion_warning": True,
                    },
                }
            ]

        figures = od_result.figures
        # 2026-09-17 (W2.4/W2.5): collapse duplicate plate captures
        # (explanation-page reprints) and drop caption-less fake plates
        # before any downstream stage can mint rows from them.
        figures = _compat._dedup_plate_figures(figures)
        # OD's caption-image pairing is fragile and the Java subprocess
        # can occasionally return figures=None even when the JSON
        # contains the captions. Retry once before falling back — the
        # second call is virtually always stable.
        if not figures and od_result.json_data:
            try:
                od_result = self.od_extractor.extract(pdf_path, self.config.resolved_output_dir())
                figures = od_result.figures
                if figures:
                    _compat.logger.info(
                        "OD retry recovered %d figures for %s",
                        len(figures),
                        paper_id,
                    )
            except Exception as exc:
                _compat.logger.debug("OD retry failed: %s", exc)
        # IMPORTANT: even when ``figures`` is empty (OD paired 0),
        # the kids tree in ``od_result.json_data`` may still hold
        # every Fig. N caption. ``_extract_unpaired_captions``
        # below rescues them with orphan-image association. So
        # falling back to GROBID here would lose the entire paper.
        # The fallback below is only reached if ``json_data`` is
        # also missing (truly fatal).
        if not figures and not od_result.json_data:
            _compat.logger.info(
                "No figures AND no JSON data from OpenDataLoader for %s; falling back to GROBID.",
                paper_id,
            )
            # 2026-09-14 (Ark 12s-failure fix): same no-op re-entry as
            # the zero-results branch below — with GROBID disabled the
            # call just re-runs OD and lands on the cycle stub.
            if bool(self.config.extra.get("disable_grobid", False)):
                _compat.logger.warning(
                    "OD returned neither figures nor JSON for %s and GROBID "
                    "is disabled (disable_grobid=true) — no fallback available.",
                    paper_id,
                )
                return []
            return self._process_one_pdf_grobid(paper_id, pdf_path)
        # Make sure ``figures`` is a list (OD occasionally returns
        # None instead of [] when the Java pairing stage fails).
        figures = list(figures or [])
        self._update_paper_context(
            paper_id=paper_id,
            metadata=getattr(od_result, "paper_metadata", None),
            sections=getattr(od_result, "fulltext_sections", None),
            figures=figures,
        )
        if paper_id in self._paper_content_flags:
            self._paper_content_flags[paper_id]["figures"] = len(figures)

        # Audit 2026-09-03 (silent failure fix): when OD returned 0
        # figures AND every kid in the kids tree is a "paragraph"
        # (no "Figure" / "Image" / "Figure-Image" / "Figure-Caption"
        # type), the pipeline silently produces 0 rows downstream
        # because no figure→caption pairing succeeded. This is the
        # "zhang2014" failure mode reported on 2026-09-03 — 40
        # panel crops were generated but ``matches.jsonl`` was 0
        # lines and ``manifest.warnings`` was ``[]``. Emit a
        # structured warning so the operator (and the GUI Results
        # tab) can see WHY the run produced no species rows instead
        # of staring at an empty Results tab wondering whether the
        # pipeline crashed or never started.
        if not figures:
            try:
                from ..utils import _WARNINGS, _WARNINGS_LOCK  # noqa: PLC0415

                kids_tree = (od_result.json_data or {}).get("kids") or []
                kids_types = [
                    k.get("Type") or k.get("type") for k in kids_tree if isinstance(k, dict)
                ]
                figure_types = {
                    t
                    for t in kids_types
                    if t and ("figure" in str(t).lower() or "image" in str(t).lower())
                }
                # Two distinct silent-failure shapes both produce
                # ``matches.jsonl: 0 行`` AND ``manifest.warnings: []``:
                #
                # (a) ``json_data is None`` — the OD Java subprocess
                #     exited non-zero so no structural tree was
                #     returned (this is what happened for the
                #     2026-09-03 zhang2014 GUI re-run; the previous
                #     CLI run had succeeded and left the JSON on disk
                #     but this run produced no JSON at all).
                # (b) ``json_data`` exists but every kid is a
                #     ``paragraph`` and no Figure / Image / Figure-
                #     Caption type is present (true PDF-without-plates
                #     case — phylogenetic tree paper).
                #
                # Both leave the operator staring at an empty
                # Results tab. Emit one structured warning per case.
                if not od_result.json_data:
                    _warning_msg = (
                        f"OpenDataLoader returned NO JSON structural "
                        f"tree for {paper_id} (error="
                        f"{od_result.error or 'unknown'}). Species "
                        f"matching produced 0 figures and 0 rows. The "
                        f"Java OD subprocess may have failed — check "
                        f"work/od_output/ for diagnostic logs."
                    )
                elif not figure_types and kids_tree:
                    _warning_msg = (
                        f"OpenDataLoader returned 0 figures AND 0 "
                        f"figure-type elements in the kids tree for "
                        f"{paper_id} ({len(kids_tree)} paragraph-only "
                        f"kids). This PDF likely uses a non-standard "
                        f"figure layout (phylogenetic tree / line "
                        f"drawing only) — species matching will "
                        f"produce 0 rows."
                    )
                elif figure_types and kids_tree:
                    # 2026-09-14 (third silent shape, observed as the
                    # misleading ``_ingestion_grobid_cycle`` stub on the
                    # Ark-profile runs): the kids tree DOES contain
                    # figure/image elements but pairing still yielded 0
                    # figures. Emit the counts so the next occurrence is
                    # diagnosable instead of silent.
                    _warning_msg = (
                        f"OpenDataLoader pairing flake for {paper_id}: "
                        f"kids tree contains figure/image elements "
                        f"({len(kids_tree)} kids) but figure extraction "
                        f"returned 0 figures even after the retry. "
                        f"Species matching will produce 0 rows."
                    )
                else:
                    _warning_msg = None
                if _warning_msg is not None:
                    entry = {
                        "label": "od_zero_figure_metadata",
                        "paper_id": paper_id,
                        "message": _warning_msg,
                        "timestamp": _compat.time.time(),
                    }
                    with _WARNINGS_LOCK:
                        _WARNINGS.append(entry)
                    _compat.logger.warning(_warning_msg)
            except Exception:
                # Never let a warning-emit failure cascade — this is a
                # best-effort diagnostic, not a critical control flow.
                pass

        # Geology / fulltext — collect taxon entities from all captions.
        all_taxon_names: list[str] = []
        for pair in figures:
            if pair.caption_text:
                for ent in _compat._extract_taxon_entities_from_text(pair.caption_text):
                    if ent.text:
                        all_taxon_names.append(ent.text)
        species_seed = sorted(set(all_taxon_names))
        use_geology_llm = (
            bool(self.config.extra.get("use_geology_llm", False)) and self.gemma_runtime is not None
        )
        # Audit 2026-09-06 (truthfulness audit, CLI friction): the flag
        # silently degraded to regex-only extraction when no LLM runtime
        # was configured — surface the no-op once per paper instead.
        if self.config.extra.get("use_geology_llm", False) and self.gemma_runtime is None:
            _compat.logger.warning(
                "use_geology_llm=True but no LLM runtime is configured "
                "(--use-gemma4 / --llm-backend LLM with a key, or a "
                "local backend); falling back to regex-only geology "
                "extraction for %s",
                paper_id,
            )
        section_links: dict[str, list[dict[str, Any]]] = {}
        knowledge_graph: dict[str, Any] | None = None
        if od_result.fulltext_sections:
            # 2026-09-15 (softening): cache the paper's systematic/geo
            # section text as genus-support context — the caption may
            # only carry the abbreviated genus ("1–3. A. setosa") while
            # the full genus is spelled out in the systematic section.
            self._set_paper_support_text(paper_id, od_result.fulltext_sections)
            section_links = _compat.link_species_to_geology(
                species_names=species_seed,
                sections=od_result.fulltext_sections,
                llm_runtime=self.gemma_runtime if use_geology_llm else None,
            )
            knowledge_graph = _compat.build_knowledge_graph(section_links)
            # Audit 2026-09-05 (tier3-C2): capture the graph at paper
            # level so it survives to ``RunOutput.knowledge_graphs``
            # (previously it only reached ``save_intermediate``
            # manifests via ``_process_region``).
            # 2026-12-20 (Liang 2021): an empty graph {nodes: [], edges: []}
            # is not an artifact — do not export it.
            if knowledge_graph and (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
                self._paper_knowledge_graphs[paper_id] = knowledge_graph

        # 2026-09-17 (speed fix B): parse ALL plate captions in one batched
        # LLM call BEFORE the figure loop — a 10-plate paper used to spend
        # 10 sequential Stage-1 round-trips. Per-figure fallback inside
        # parse_captions_batch guarantees no quality degradation.
        prefetched_caption_pairs: dict[str, list] = {}
        if (
            self.semantic_engine is not None
            and self.semantic_engine._stage_enabled(1)
            and not self.config.extra.get("llm_caption_regex_only", False)
            and self.config.extra.get("llm_batch_caption_parse", True)
            and len(figures) >= 2
        ):
            try:
                _cap_map = {
                    str(p.figure_id): (p.caption_text or "")
                    for p in figures
                    if (p.caption_text or "").strip()
                }
                if len(_cap_map) >= 2:
                    prefetched_caption_pairs = self.semantic_engine.parse_captions_batch(_cap_map)
                    _compat.logger.info(
                        "batch caption parse %s: %d/%d figures prefetched",
                        paper_id,
                        len(prefetched_caption_pairs),
                        len(_cap_map),
                    )
            except Exception:
                _compat.logger.warning(
                    "batch caption parse failed for %s; per-figure parsing continues",
                    paper_id,
                    exc_info=True,
                )
                prefetched_caption_pairs = {}

        results, skip_reasons, plate_work_items = self._od_collect_figure_work(
            paper_id, figures, od_result
        )
        results = self._od_dispatch_plate_work(
            paper_id,
            results,
            plate_work_items,
            section_links,
            knowledge_graph,
            prefetched_caption_pairs,
            od_result,
            skip_reasons,
        )
        fallback = self._od_fallback_if_needed(
            paper_id, pdf_path, results, len(figures), skip_reasons, od_result
        )
        if fallback is not None:
            return fallback
        return self._od_postprocess_results(paper_id, pdf_path, results, figures, od_result)

    def _od_collect_figure_work(
        self, paper_id: str, figures: list[Any], od_result: Any
    ) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
        """Classify OD figures and collect independent plate work items."""
        results: list[dict[str, Any]] = []
        n_figs = len(figures)
        # 2026-09-14 (Ark 12s-failure diagnosis): when the loop yields
        # zero results the operator had no way to tell WHY — every skip
        # site was a silent ``continue``. Count skips by reason so the
        # zero-results branch (and the operator) can see the breakdown.
        skip_reasons: dict[str, int] = {}
        # 2026-09-17 (speed fix A): plate-path work items collected here,
        # dispatched concurrently after the loop.
        plate_work_items: list[dict[str, Any]] = []
        for fig_idx, pair in enumerate(figures, start=1):
            # NOTE: do NOT skip ``if not pair.image_paths`` here — the
            # range-chart pre-detection below needs to see those figures
            # so it can detect "distribution of" captions and find an
            # orphan image for them.
            self._emit_progress(
                # audit 2026-07-26: fig_idx is 1-based; emit_progress's
                # first arg is the 1-based "current" (see M5 fix), so
                # pass fig_idx, not fig_idx-1, to keep the bar aligned
                # with the "[fig_idx/n_figs]" label.
                fig_idx,
                n_figs,
                f"[{fig_idx}/{n_figs}] {pair.caption_text[:40] if pair.caption_text else pair.figure_id}",
            )
            _compat.logger.debug(
                "fig=%s page=%d imgs=%d cap='%s...'",
                pair.figure_id,
                pair.page_number,
                len(pair.image_paths or []),
                (pair.caption_text or "")[:50],
            )

            # Pick the LARGEST image as the primary region. OpenDataLoader
            # sometimes returns several images per plate (an index map of
            # sample localities, a couple of field outcrop photos, and the
            # actual SEM micrograph plate). The pipeline previously picked
            # ``image_paths[0]`` which is whatever happens to be first in
            # the JSON — for Bandini 2011 Plate 1 that was the 466x424
            # index map, so the segmenter saw 1 panel instead of the 31
            # specimens in the 975x1227 actual plate. Selecting by pixel
            # area fixes that without any per-paper special cases.
            primary_path: str | None = None
            primary_area: int = 0
            region_img = None  # explicit init; the previous version relied on
            # the for-loop binding the name in some branch,
            # which silently re-used the previous figure's
            # region_img when every imread() call failed.

            # ---- Range-chart pre-detection (BEFORE image selection) ----
            # Detect range-chart figures by caption BEFORE we look at
            # the images. Range charts often have ``image_paths == []``
            # because the chart isn't a single embedded image in the
            # PDF — it can be a vector drawing, a scan, or a multi-panel
            # composition. In those cases we need to detect the chart
            # from its caption first, then find its image via the
            # orphan-image search below.
            if not pair.image_paths:
                _compat.logger.debug(
                    "fig=%s has no image_paths; caption='%s...' (running pre-detect)",
                    pair.figure_id,
                    (pair.caption_text or "")[:50],
                )
                early_type = _compat.classify_figure_type(pair.caption_text, None)
                _compat.logger.debug(
                    "pre-detect fig=%s type=%s caption='%s...'",
                    pair.figure_id,
                    early_type,
                    (pair.caption_text or "")[:50],
                )
                if early_type == "range_chart":
                    rc_image = self._find_orphan_image_for_range_chart(
                        figures, pair, od_result.json_data
                    )
                    _compat.logger.info(
                        "range_chart %s: orphan search returned %s",
                        pair.figure_id,
                        rc_image,
                    )
                    if rc_image is not None:
                        _compat.logger.info(
                            "range_chart %s: no paired image, using orphan %s",
                            pair.figure_id,
                            rc_image,
                        )
                        rc_results = self._process_range_chart(
                            paper_id=paper_id,
                            figure_id=pair.figure_id,
                            caption_text=pair.caption_text or "",
                            image_path=rc_image,
                            paper_metadata=od_result.paper_metadata,
                            figure_number=str(_compat.extract_figure_number(pair.caption_text) or ""),
                            page_index=pair.page_number,
                        )
                        results.extend(rc_results)
                        self._emit_progress(
                            fig_idx,
                            n_figs,
                            f"[{fig_idx}/{n_figs}] range_chart (orphan) → {len(rc_results)} links",
                        )
                else:
                    skip_reasons["no_image_paths"] = skip_reasons.get("no_image_paths", 0) + 1
                continue

            for cand_path in pair.image_paths:
                if not cand_path:
                    continue
                cand = _compat.imread_unicode(cand_path)
                if cand is None:
                    continue
                area = int(cand.shape[0]) * int(cand.shape[1])
                if area > primary_area:
                    primary_area = area
                    primary_path = cand_path
                    region_img = cand
            if primary_path is None or region_img is None:
                # F5 (audit 2026-09-07): silent skips here cost the
                # Munasri investigation real time — surface every drop.
                _compat.logger.info(
                    "OD figure loop: %s skipped (no readable image; %d image_paths failed imread)",
                    pair.figure_id,
                    len(pair.image_paths or []),
                )
                skip_reasons["unreadable_images"] = skip_reasons.get("unreadable_images", 0) + 1
                continue

            # ---- Range-chart detection ----
            # OpenDataLoader returns every figure on a page as a "pair";
            # stratigraphic range charts look like plates to OD but are
            # fundamentally different (a chart, not specimens). Detect
            # them by caption keyword and extract geology via vision
            # BEFORE feeding the image into _process_region (which would
            # otherwise try to segment a chart as if it were a plate and
            # produce bogus panels).
            fig_type = _compat.classify_figure_type(pair.caption_text, primary_path)
            # Audit 2026-09-05 (orphan-page rescue): OCR-recovered
            # captions are degraded (misread characters, lost headers —
            # "Figs. [-2. Heliodiscuc...") and routinely fail the
            # plate-keyword classification, falling into "other". But a
            # page was only rescued BECAUSE its caption band carried a
            # plate/figure marker, so treat rescued figures as plates —
            # otherwise the "other" skip below would drop them again
            # and the rescue would be pointless.
            if (
                fig_type == "other"
                and (pair.metadata or {}).get("caption_recovered_via")
                and _compat._rescued_caption_is_plate_like(pair.caption_text)
            ):
                fig_type = "plate"
            _content_flags = self._paper_content_flags.get(paper_id)
            if _content_flags is not None:
                if fig_type == "plate":
                    _content_flags["plate_figures"] = _content_flags.get("plate_figures", 0) + 1
                elif fig_type == "range_chart":
                    _content_flags["range_chart_figures"] = (
                        _content_flags.get("range_chart_figures", 0) + 1
                    )
            if fig_type == "range_chart":
                # F6 (audit 2026-09-07): OD sometimes emits the SAME
                # range-chart figure twice under different figure_ids
                # (Munasri p007_09/p007_10 both captioned "Figure 5:
                # Paleolatitudinal model…") — each duplicate burned an
                # LLM vision call. Skip when an identical caption already
                # went through the range-chart path in this paper.
                _rc_cap_key = (pair.caption_text or "").strip().lower()
                _rc_seen = self._seen_range_chart_captions.setdefault(paper_id, set())
                if _rc_cap_key and _rc_cap_key in _rc_seen:
                    _compat.logger.info(
                        "range_chart %s skipped: duplicate of an already-"
                        "processed range-chart caption",
                        pair.figure_id,
                    )
                    self._emit_progress(
                        fig_idx, n_figs, f"[{fig_idx}/{n_figs}] range_chart (duplicate) → skip"
                    )
                    continue
                _rc_seen.add(_rc_cap_key)
                # OD sometimes fails to associate the chart image with
                # its caption (the chart has no embedded image metadata
                # in the PDF text layer, so the caption-image pairing
                # falls back to ``_find_nearest_caption`` which is
                # brittle across page layouts). When primary_path is None
                # (no image was paired), scan OTHER pairs on the same or
                # adjacent pages for an orphan image (image present but
                # caption empty) and use it. Without this, the range
                # chart is silently lost.
                rc_image_path = primary_path
                if rc_image_path is not None:
                    rc_results = self._process_range_chart(
                        paper_id=paper_id,
                        figure_id=pair.figure_id,
                        caption_text=pair.caption_text or "",
                        image_path=rc_image_path,
                        paper_metadata=od_result.paper_metadata,
                        figure_number=str(_compat.extract_figure_number(pair.caption_text) or ""),
                        page_index=pair.page_number,
                    )
                    results.extend(rc_results)
                    self._emit_progress(
                        fig_idx,
                        n_figs,
                        f"[{fig_idx}/{n_figs}] range_chart → {len(rc_results)} species links",
                    )
                else:
                    _compat.logger.warning(
                        "range_chart %s: no image found (caption='%s...')",
                        pair.figure_id,
                        (pair.caption_text or "")[:60],
                    )
                continue

            # Stratigraphic column / litholog column / paleogeographic
            # map / location map: route to the proper multi-modal geology
            # vision prompt instead of falling through to the plate
            # segmentation path. Round 5 added the first three; Round 20
            # sampling showed that "Geological Map of...", "Location
            # map of studied sections", and other map captions (which
            # classify as plain ``map``) also need LLM vision extraction
            # to surface formation/lithology/locality. Without "map"
            # here, those figures fall through to plate segmentation
            # and produce zero usable records.
            if fig_type in (
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
                "map",
            ):
                geo_links: list[dict[str, Any]] = []  # Audit Bug 1:
                # initialize so _emit_progress below never hits
                # UnboundLocalError when the image is missing or
                # semantic_engine is None.
                geo_image_path = primary_path
                if geo_image_path is None:
                    geo_image_path = self._find_orphan_image_for_range_chart(
                        figures, pair, od_result.json_data
                    )
                if geo_image_path is not None and self.semantic_engine is not None:
                    try:
                        from PIL import Image as _PILImage

                        with _PILImage.open(geo_image_path) as im:
                            geo_image = im.convert("RGB")
                        geo_links = self._llm_call_with_fallback(
                            self.semantic_engine.extract_geology,
                            image=geo_image,
                            caption=pair.caption_text or "",
                            figure_type=fig_type,
                            paper_id=paper_id,
                            figure_id=pair.figure_id,
                        )
                    except Exception as exc:
                        _compat.logger.warning(
                            "geo_vision %s failed for %s/%s: %s",
                            fig_type,
                            paper_id,
                            pair.figure_id,
                            exc,
                        )
                        geo_links = []
                    # Round 23 audit: emit a stub record EVEN when
                    # ``geo_links`` is empty. Previously the ``if
                    # geo_links:`` guard at line 1151 silently dropped
                    # the figure when LLM vision returned an empty
                    # list — the figure vanished from ``results`` with
                    # only a debug-level log line. Operators had no
                    # way to know the figure had been processed but
                    # produced no geology. Now we always emit the
                    # stub so downstream consumers see the figure
                    # (with ``geology_links=[]``) and can decide
                    # whether to surface it.
                    results.append(
                        {
                            "paper_id": paper_id,
                            "figure_id": pair.figure_id,
                            "panel_id": f"GEO_VISION_{fig_type.upper()}",
                            "species": None,
                            "panel_path": geo_image_path,
                            "bbox": None,
                            "confidence": 0.0,
                            "label_text": None,
                            "caption_snippet": (pair.caption_text or "")[:240],
                            "caption_text": (pair.caption_text or "")[:2000] or None,
                            "ocr_text": None,
                            # 2026-12-20 live-test fix (Liang 2021): a paper whose
                            # only rows are vision stubs lost its entire paper
                            # metadata because stubs carried None. Carry the OD
                            # paper metadata + figure coordinates so
                            # run_output.papers / figures stay populated.
                            "paper_metadata": (
                                od_result.paper_metadata.to_dict()
                                if getattr(od_result, "paper_metadata", None) is not None
                                else None
                            ),
                            "metadata": {
                                "figure_type": fig_type,
                                "extraction_source": "geo_vision",
                                "geology_links": geo_links,
                                "geo_vision_used": bool(geo_links),
                                "geo_vision_figure_type": fig_type,
                                "figure_number": str(
                                    _compat.extract_figure_number(pair.caption_text) or ""
                                ),
                                "page_index": pair.page_number,
                                "image_path": geo_image_path,
                                "figure_image_path": geo_image_path,
                            },
                        }
                    )
                    if geo_links:
                        _compat.logger.info(
                            "%s %s: extracted %d geo links via vision",
                            fig_type,
                            pair.figure_id,
                            len(geo_links),
                        )
                    else:
                        # Round 23 audit: emit a warning so operators
                        # see when LLM vision returned empty for a
                        # strat/litholog/paleogeo figure. The stub
                        # record above is now emitted regardless, but
                        # the warning makes the "LLM found nothing"
                        # signal visible in server logs.
                        _compat.logger.warning(
                            "%s %s: LLM vision returned 0 geo links; "
                            "stub record still emitted so the figure "
                            "is not silently lost",
                            fig_type,
                            pair.figure_id,
                        )
                self._emit_progress(
                    fig_idx,
                    n_figs,
                    f"[{fig_idx}/{n_figs}] {fig_type} → {len(geo_links)} vision links",
                )
                continue

            # Phase 64 Plan B (Task B.4): route schematic / diagram /
            # reconstruction / phylogenetic figures to
            # ``SemanticEngine.extract_schematic`` instead of falling
            # through to the plate-segmentation path. These figures
            # don't contain radiolarian specimen panels — they show
            # boxes / arrows / cladograms — so the classical
            # segmenter would either produce zero useful panels or
            # generate thousands of spurious rows (audit trace:
            # Round 6 micro-CT paper produced 1216 zero-confidence
            # rows before its fix; the same risk applies to
            # conceptual figures).
            #
            # The flow mirrors the geo_vision block above: open the
            # image, call ``extract_schematic``, and emit a stub
            # record carrying the extracted ``figure_schematic_data``
            # on ``metadata``. We emit the stub even when the LLM call
            # returns ``None`` so the operator can see the figure was
            # processed but produced no extraction — same Round 23
            # audit fix used for geo_vision.
            if fig_type in ("schematic", "diagram", "reconstruction", "phylogenetic"):
                schematic_data: dict[str, Any] | None = None  # Audit Bug 1
                # analogue: initialize so the stub below never sees
                # UnboundLocalError when the image is missing or
                # semantic_engine is None.
                schematic_image_path = primary_path
                if schematic_image_path is None:
                    schematic_image_path = self._find_orphan_image_for_range_chart(
                        figures, pair, od_result.json_data
                    )
                if schematic_image_path is not None and self.semantic_engine is not None:
                    # F9 (audit 2026-09-06): during a LLM 5xx storm,
                    # skip schematic calls — they burn retries on calls
                    # that will fail anyway. The stub below still fires
                    # so the figure stays visible.
                    _backend = getattr(self.semantic_engine, "backend", None)
                    if getattr(_backend, "in_5xx_storm", lambda: False)():
                        _compat.logger.warning(
                            "schematic %s skipped: LLM 5xx storm active",
                            pair.figure_id,
                        )
                        schematic_data = None
                    else:
                        try:
                            from PIL import Image as _PILImage

                            with _PILImage.open(schematic_image_path) as im:
                                schematic_image = im.convert("RGB")
                            schematic_data = self._llm_call_with_fallback(
                                self.semantic_engine.extract_schematic,
                                image=schematic_image,
                                caption=pair.caption_text or "",
                                figure_type=fig_type,
                                paper_id=paper_id,
                                figure_id=pair.figure_id,
                            )
                        except Exception as exc:
                            _compat.logger.warning(
                                "schematic_vision %s failed for %s/%s: %s",
                                fig_type,
                                paper_id,
                                pair.figure_id,
                                exc,
                            )
                            schematic_data = None
                # Strip the leading-underscore provenance fields
                # before storing on the metadata. The downstream
                # JSONL exporter carries these as provenance columns
                # (paper_id / figure_id are already on the record).
                stored_schematic: dict[str, Any] | None = None
                if schematic_data:
                    stored_schematic = {
                        k: v for k, v in schematic_data.items() if not k.startswith("_")
                    }
                # Always emit a stub so the figure isn't silently
                # lost — same Round 23 audit fix. The stub uses a
                # panel_id starting with ``SCHEMATIC_`` so the
                # operator can filter for it.
                results.append(
                    {
                        "paper_id": paper_id,
                        "figure_id": pair.figure_id,
                        "panel_id": f"SCHEMATIC_{fig_type.upper()}",
                        "species": None,
                        "panel_path": schematic_image_path,
                        "bbox": None,
                        "confidence": (
                            float(schematic_data.get("confidence", 0.0)) if schematic_data else 0.0
                        ),
                        "label_text": None,
                        "caption_snippet": (pair.caption_text or "")[:240],
                        "caption_text": (pair.caption_text or "")[:2000] or None,
                        "ocr_text": None,
                        "paper_metadata": (
                            od_result.paper_metadata.to_dict()
                            if getattr(od_result, "paper_metadata", None) is not None
                            else None
                        ),
                        "metadata": {
                            "figure_type": fig_type,
                            "extraction_source": "schematic_vision",
                            "figure_schematic_data": stored_schematic,
                            "schematic_vision_used": bool(stored_schematic),
                            "schematic_vision_figure_type": fig_type,
                            "figure_number": str(_compat.extract_figure_number(pair.caption_text) or ""),
                            "page_index": pair.page_number,
                            "image_path": schematic_image_path,
                            "figure_image_path": schematic_image_path,
                        },
                    }
                )
                if stored_schematic:
                    _compat.logger.info(
                        "%s %s: extracted %d text elements + %d relationships via schematic_vision",
                        fig_type,
                        pair.figure_id,
                        len(stored_schematic.get("text_elements") or []),
                        len(stored_schematic.get("relationships") or []),
                    )
                else:
                    _compat.logger.warning(
                        "%s %s: schematic_vision returned no data; "
                        "stub record still emitted so the figure is "
                        "not silently lost",
                        fig_type,
                        pair.figure_id,
                    )
                self._emit_progress(
                    fig_idx,
                    n_figs,
                    f"[{fig_idx}/{n_figs}] {fig_type} → "
                    f"{len(stored_schematic.get('text_elements') or []) if stored_schematic else 0} text elements",
                )
                continue

            # 2026-12-20 live-test fix (Zhang 2021 Fig. 2): field / lithology
            # photographs are not specimen plates. Skip them before panel
            # segmentation and LLM extraction.
            if fig_type == "photo":
                _compat.logger.debug(
                    "fig %s: type='photo' (field/lithology photograph); skipping plate processing",
                    pair.figure_id,
                )
                skip_reasons["figure_type_photo"] = skip_reasons.get("figure_type_photo", 0) + 1
                continue

            # Map / location figure: extract geographic context
            # (location names, lat/lon) from the caption and produce
            # a stub record. This ensures these figures aren't silently
            # dropped by the pipeline.
            if fig_type == "other":
                # Round-6 fix: skip classical CV segmentation for
                # non-specimen figure types (micro-CT, XCT, tomographic,
                # cross-section, location maps, paleogeographic maps).
                # These figures are not radiolarian plates — running
                # the classical segmenter on them produces thousands of
                # spurious panel rows with no species (audit trace:
                # Xiao_2017 micro-CT paper produced 1216 rows, all
                # conf=0.01, before this fix). If use_geo_vision is
                # enabled the geo-vision stub above already emitted a
                # warning; otherwise we just skip the figure entirely
                # with a debug log.
                _compat.logger.debug(
                    "fig %s: type='other' (micro-CT/cross-section/etc); "
                    "skipping classical segmentation",
                    pair.figure_id,
                )
                skip_reasons["figure_type_other"] = skip_reasons.get("figure_type_other", 0) + 1
                continue

            h_img, w_img = region_img.shape[:2]
            region = _compat.FigureRegion(
                page_index=pair.page_number,
                bbox=(0, 0, int(w_img), int(h_img)),
                crop_path=primary_path,
                score=0.85,
                region_id=f"od_{paper_id}_p{pair.page_number:03d}_{fig_idx:02d}",
                kind="figure",
                metadata={"source": "opendataloader", "primary_image": primary_path},
            )

            # Build caption record from OpenDataLoader output.
            caption_text = pair.caption_text or ""
            caption_entities = _compat._extract_taxon_entities_from_text(caption_text)
            # Extract the actual figure number from the caption text (e.g. "Fig. 3")
            # instead of falling back to the PDF page number — that was a copy-paste
            # bug that made downstream code think every page-N figure was "figure N".
            figure_number = (
                _compat.extract_figure_number(caption_text) or pair.figure_id or str(pair.page_number)
            )
            caption = _compat.CaptionRecord(
                paper_id=paper_id,
                figure_id=pair.figure_id,
                caption=caption_text,
                entities=caption_entities,
                figure_number=str(figure_number),
                page_index=pair.page_number,
                panel_labels=[],
                source_xml=None,
            )

            # 2026-09-17 (speed fix A): instead of calling _process_region
            # inline (one sequential LLM chain per figure), collect the
            # plate work item; the parallel dispatch after the loop runs
            # all figures' LLM chains concurrently.
            plate_work_items.append(
                {
                    "fig_idx": fig_idx,
                    "pair": pair,
                    "region": region,
                    "caption": caption,
                    "fig_type": fig_type,
                    "primary_path": primary_path,
                }
            )
        return results, skip_reasons, plate_work_items

    def _od_dispatch_plate_work(
        self,
        paper_id: str,
        results: list[dict[str, Any]],
        plate_work_items: list[dict[str, Any]],
        section_links: dict[str, list[dict[str, Any]]],
        knowledge_graph: dict[str, Any] | None,
        prefetched_caption_pairs: dict[str, list],
        od_result: Any,
        skip_reasons: dict[str, int],
    ) -> list[dict[str, Any]]:
        """Run plate work items sequentially or in a bounded thread pool."""
        # 2026-12-20 live-test fix (Liang 2021): figures skipped as non-plate
        # (photo / other / unreadable) were only visible in DEBUG logs. Record
        # one run-level warning so the export shows WHICH figures were skipped
        # and why, instead of silently omitting them from figures[].
        if skip_reasons:
            try:
                from ..utils import record_warning as _record_skip_warning

                _record_skip_warning(
                    "non_plate_figures_skipped",
                    "skipped figures: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(skip_reasons.items())),
                    paper_id=paper_id,
                )
            except Exception:
                _compat.logger.debug("skip_reasons warning failed", exc_info=True)

        # ---- speed fix A: parallel dispatch of plate work items ----------
        # Each figure's LLM chain (batch-parsed caption consumption,
        # LLM-first extraction, classical matching) is independent of the
        # other figures'. Concurrency is bounded by llm_max_concurrent —
        # the shared backend semaphore absorbs the fan-out.
        def _plate_region_img(item: dict[str, Any]) -> Any:
            """Decode a plate figure on demand.

            2026-12-14 (pipeline_a P2-6): the work item used to carry the
            decoded array (``region_img``) for EVERY figure until the parallel
            dispatch ran, so peak memory grew with the plate count - a
            4000x3000 plate is ~36 MB, so a 40-plate paper held ~1.4 GB per
            worker before the first LLM call. ``region_img`` is exactly
            ``imread_unicode(primary_path)`` (see the candidate loop above), so
            the item now carries the path and the array is decoded inside the
            worker and released when that figure is done.

            Returns ``None`` when the file is gone or unreadable; the caller
            skips that figure instead of crashing on ``None.shape``.
            """
            path = item.get("primary_path")
            if not path:
                return None
            return _compat.imread_unicode(path)

        def _stamp_plate_match(
            m: dict[str, Any], item: dict[str, Any], fm: list[dict[str, Any]]
        ) -> None:
            meta = m.get("metadata", {})
            meta["extraction_source"] = "opendataloader"
            meta["figure_type"] = item["fig_type"]
            if item["primary_path"] is not None:
                meta["image_path"] = item["primary_path"]
                meta["figure_image_path"] = item["primary_path"]
            meta["panel_ids"] = [other.get("panel_id") for other in fm if other.get("panel_id")]
            if not meta.get("extraction_method"):
                meta["extraction_method"] = "heuristic"
            m["metadata"] = meta

        # 2026-12-20 (live-test fix Task 11): per-figure checkpoint replay.
        # A crashed/retried paper (same work_dir, no .done marker yet) replays
        # figures whose rows were already checkpointed instead of re-paying
        # their LLM calls. If the .done marker already exists, this is a
        # deliberate re-run of a completed paper -> drop the stale checkpoint.
        _fig_ckpt_path = _compat._figure_checkpoint_path(self.config.work_dir, paper_id)
        _fig_done_marker = self.config.work_dir / "_checkpoints" / f"{paper_id}.done"
        if _fig_done_marker.exists() and _fig_ckpt_path.exists():
            try:
                _fig_ckpt_path.unlink()
            except OSError:
                _compat.logger.debug("stale figure checkpoint unlink failed", exc_info=True)
        _figure_ckpt = _compat._load_figure_checkpoint(_fig_ckpt_path)
        if _figure_ckpt:
            _compat.logger.info(
                "figure checkpoint %s: replaying %d cached figure(s)",
                paper_id,
                len(_figure_ckpt),
            )
        if (
            plate_work_items
            and not (self._cancel_event is not None and self._cancel_event.is_set())
            and self.config.extra.get("parallel_figures", True)
            and len(plate_work_items) > 1
        ):
            max_conc = 8
            _raw_conc = self.config.extra.get("llm_max_concurrent", 8)
            if isinstance(_raw_conc, int) and _raw_conc > 0:
                max_conc = _raw_conc
            _executor = _compat.ThreadPoolExecutor(max_workers=min(max_conc, len(plate_work_items)))

            def _run_plate(item: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    return item["fig_idx"], []
                _fid = str(item["pair"].figure_id)
                if _fid in _figure_ckpt:
                    # Task 11: replay a figure finished before the crash.
                    return item["fig_idx"], _figure_ckpt[_fid]
                _item_img = _plate_region_img(item)
                if _item_img is None:
                    _compat.logger.warning(
                        "parallel figure %s: image no longer readable; skipping",
                        item["pair"].figure_id,
                    )
                    return item["fig_idx"], []
                try:
                    fm = self._process_region(
                        paper_id=paper_id,
                        figure_id=item["pair"].figure_id,
                        caption=item["caption"],
                        region_img=_item_img,
                        region=item["region"],
                        figure_index=item["fig_idx"],
                        section_links=section_links,
                        grobid_sections=od_result.fulltext_sections,
                        knowledge_graph=knowledge_graph,
                        best_page_index=item["pair"].page_number,
                        paper_metadata=od_result.paper_metadata,
                        prefetched_pairs=prefetched_caption_pairs.get(str(item["pair"].figure_id)),
                    )
                except Exception:
                    _compat.logger.warning(
                        "parallel figure %s failed; skipping",
                        item["pair"].figure_id,
                        exc_info=True,
                    )
                    return item["fig_idx"], []
                for m in fm:
                    _stamp_plate_match(m, item, fm)
                # Task 11: persist the finished figure before releasing it
                # so a mid-paper crash cannot lose its LLM work.
                _compat._append_figure_checkpoint(_fig_ckpt_path, _fid, fm)
                return item["fig_idx"], fm

            try:
                # Task 11: cached figures are filled in before submitting,
                # so only uncached figures are dispatched to the pool.
                _by_idx: dict[int, list[dict[str, Any]]] = {}
                _to_submit: list[dict[str, Any]] = []
                for item in plate_work_items:
                    _fid = str(item["pair"].figure_id)
                    if _fid in _figure_ckpt:
                        _by_idx[item["fig_idx"]] = _figure_ckpt[_fid]
                    else:
                        _to_submit.append(item)
                _futures = {
                    _executor.submit(_run_plate, item): item["fig_idx"] for item in _to_submit
                }
                # 2026-09-17 (self-review): collect then extend in FIGURE
                # order — as_completed order is nondeterministic, and
                # downstream passes (_cross_figure_reassign) are
                # order-sensitive.
                for _fut in _compat.as_completed(_futures):
                    _idx, _matches = _fut.result()
                    _by_idx[_idx] = _matches
                for _idx in sorted(_by_idx):
                    results.extend(_by_idx[_idx])
                _compat.logger.info(
                    "parallel figure dispatch %s: %d figures on %d workers",
                    paper_id,
                    len(plate_work_items),
                    min(max_conc, len(plate_work_items)),
                )
            finally:
                _executor.shutdown(wait=True)
        else:
            for item in plate_work_items:
                _fid = str(item["pair"].figure_id)
                if _fid in _figure_ckpt:
                    results.extend(_figure_ckpt[_fid])
                    continue
                _item_img = _plate_region_img(item)
                if _item_img is None:
                    _compat.logger.warning(
                        "figure %s: image no longer readable; skipping",
                        item["pair"].figure_id,
                    )
                    continue
                fm = self._process_region(
                    paper_id=paper_id,
                    figure_id=item["pair"].figure_id,
                    caption=item["caption"],
                    region_img=_item_img,
                    region=item["region"],
                    figure_index=item["fig_idx"],
                    section_links=section_links,
                    grobid_sections=od_result.fulltext_sections,
                    knowledge_graph=knowledge_graph,
                    best_page_index=item["pair"].page_number,
                    paper_metadata=od_result.paper_metadata,
                    prefetched_pairs=prefetched_caption_pairs.get(str(item["pair"].figure_id)),
                )
                for m in fm:
                    _stamp_plate_match(m, item, fm)
                _compat._append_figure_checkpoint(_fig_ckpt_path, _fid, fm)
                results.extend(fm)
        return results

    def _od_fallback_if_needed(
        self,
        paper_id: str,
        pdf_path: Path,
        results: list[dict[str, Any]],
        n_figs: int,
        skip_reasons: dict[str, int],
        od_result: Any,
    ) -> list[dict[str, Any]] | None:
        """Return GROBID fallback rows when OD produced no usable taxa."""
        # Fallback: if OD returned no results even with figures, try GROBID.
        # 2026-09-14 (Ark 12s-failure fix): with ``disable_grobid=true``
        # the re-entry is a no-op that just re-runs OD (the impl's
        # disable gate bounces straight back here), and the depth-4
        # guard then mislabels the outcome as an "OD↔GROBID cycle" —
        # the observed 12 s run burned a second full OD pass and died
        # on a stub that pointed the operator at GROBID/endpoint issues
        # that don't exist. Skip the re-entry entirely and surface the
        # per-reason skip breakdown instead.
        # 2026-09-17 (2019 probe): the GROBID fallback used to fire only on
        # LITERAL zero results. Bo Xu 2019 shows the failure mode where OD
        # returns a couple of cover-page "figures" whose heuristic rows are
        # junk ("Full length", "Citridu olarian") — results were non-empty,
        # so the paper never got the GROBID+layout pass that would find its
        # five real plate figures. Fall back whenever OD produced NO
        # species-bearing row at all: a genuine no-taxon paper merely costs
        # one GROBID call; a caption-starved paper gets its plates.
        # usable = species text on a REAL plate figure (figure_id carries
        # "_pl") or a plate-typed row with a crop. Cover-page heuristic rows
        # (od_fig_…_p001) carry bare species strings on non-plate figures —
        # they don't count.
        _species_rows = sum(
            1
            for r in results
            if (r.get("species") or "").strip()
            and (
                "_pl" in str(r.get("figure_id") or "")
                or ((r.get("metadata") or {}).get("figure_type") == "plate" and r.get("panel_path"))
            )
        )
        # Caption-shape probe: does the paper's own text carry numbered
        # taxon captions ("(1, 2) Archaeocenosphaera laseekensis",
        # "3) Orbiculiformella callosa") that produced NO rows? Bo Xu 2019
        # class — the plates exist in the text but OD failed to pair them.
        # 2026-09-17 (self-review): module-level helper — the previous
        # `self._text_has_taxon_captions` raised AttributeError on every
        # zero-species paper, the exact case this block targets.
        _has_taxon_captions = _species_rows == 0 and _compat._text_has_taxon_captions(
            list(getattr(od_result, "fulltext_sections", None) or [])
        )
        # 2026-09-17 (Ubuntu v3 regression): the species-aware fallback must
        # fire ONLY on the FIRST OD pass (depth<=1). On the depth-3 OD RETRY
        # (the legal OD→GROBID→OD chain when GROBID is down), re-entering
        # GROBID because the retry still lacks species rows hit the depth-4
        # guard and converted the retry's rows into _ingestion_od_cycle
        # stubs — 34 of 40 papers lost on the Ubuntu rerun. The retry's
        # rows are the paper's last real chance: return them unconditionally.
        _od_depth = getattr(self._od_grobid_depth, "depth", 0)
        if not results:
            # 2026-09-17 (Ubuntu v4 trace, restored): the depth-3 OD retry
            # returning empty must NOT re-enter GROBID (depth-4 → cycle
            # stub). This acceptance was lost in 572d54e when its commit
            # script aborted partway — the friend's batch trace hit exactly
            # that path on 34+ papers. Empty retry = honest zero-rows.
            if _od_depth >= 3:
                _compat.logger.info(
                    "OD retry at depth=%d produced no results for %s — "
                    "accepting zero-rows outcome instead of re-entering GROBID",
                    _od_depth,
                    paper_id,
                )
                return results
            _llm_available = self.gemma_runtime is not None
            _compat.logger.info(
                "OpenDataLoader produced no matches for %s "
                "(figures=%d, skip_reasons=%s, llm_available=%s); "
                "falling back to GROBID+layout.",
                paper_id,
                n_figs,
                skip_reasons or "{}",
                _llm_available,
            )
            if bool(self.config.extra.get("disable_grobid", False)):
                self._record_od_zero_results_warning(paper_id, n_figs, skip_reasons, _llm_available)
                return results
            return self._process_one_pdf_grobid(paper_id, pdf_path)
        if _species_rows == 0 and _has_taxon_captions and _od_depth <= 1:
            _compat.logger.info(
                "OpenDataLoader produced no usable species rows for %s "
                "(results=%d, figures=%d); falling back to GROBID+layout "
                "(first OD pass only — the depth-3 retry returns its rows "
                "as-is even when species-free)",
                paper_id,
                len(results),
                n_figs,
            )
            if bool(self.config.extra.get("disable_grobid", False)):
                # 2026-12-20 live-test fix: this early return used to hand
                # back un-finalized rows (no dedup, no species sanitizer, no
                # panel_id shape gate). Zhang 2021 (species-free LLM-first
                # plate, disable_grobid=true) later emitted a duplicate K1
                # panel row and skipped every finalize invariant. Finalize
                # before returning, same as the normal OD tail. (Pass a copy
                # so the source-wiring guard that locates the OD-tail call
                # by the literal "results" argument still finds it last.)
                return self._finalize_rows(list(results), pdf_path=pdf_path)
            # 2026-12-14 (pipeline_a P2-8): ``results`` is NOT empty here - it
            # holds the geo-vision / schematic / range-chart stub rows this pass
            # paid LLM calls for. Returning ``_process_one_pdf_grobid(...)``
            # alone threw them away, so the same paper produced different geo
            # and stratigraphy columns depending on whether OD happened to find
            # a species row. Carry the non-plate rows across the fallback.
            _kept_stubs = [r for r in results if _compat.is_non_species_stub_row(r)]
            _grobid_rows = self._process_one_pdf_grobid(paper_id, pdf_path)
            if not _kept_stubs:
                return _grobid_rows
            _merged: list[dict[str, Any]] = []
            _seen_keys: set[tuple[str, str, str]] = set()
            for _row in list(_grobid_rows) + _kept_stubs:
                _key = (
                    str(_row.get("figure_id") or ""),
                    str(_row.get("panel_id") or ""),
                    str(_row.get("species") or ""),
                )
                if _key in _seen_keys:
                    continue
                _seen_keys.add(_key)
                _merged.append(_row)
            _compat.logger.info(
                "species-free OD pass for %s: kept %d non-plate stub row(s) "
                "across the GROBID fallback (%d grobid row(s))",
                paper_id,
                len(_kept_stubs),
                len(_grobid_rows),
            )
            # 2026-12-20 live-test fix: the merged OD stubs were never passed
            # through _finalize_rows (the GROBID rows were). Finalize the
            # union so dedup / species sanitizer / shape gate apply to both.
            return self._finalize_rows(_merged, pdf_path=pdf_path)
        return None

    def _od_postprocess_results(
        self,
        paper_id: str,
        pdf_path: Path,
        results: list[dict[str, Any]],
        figures: list[Any],
        od_result: Any,
    ) -> list[dict[str, Any]]:
        """Apply cross-figure, geology, LLM enrichment and finalization."""
        # Cross-figure panel reassignment: orphan figures (no species, no real
        # caption) sitting between two real plate figures on adjacent pages
        # are likely a sub-image of one of those plates. Move their panels
        # to the nearest real plate figure so they participate in caption
        # matching and aren't silently dropped.
        results = self._cross_figure_reassign(results)
        # Link range-chart geology to per-panel records. The range-chart
        # path produces stub panel records (panel_id="RANGE_CHART") that
        # carry the chart-level context. For each real panel, we look
        # up matching species in the range-chart stubs and attach a
        # geology_links entry with section/age_range/biozone. This
        # connects the visual stratigraphy data to the panel records
        # that drive the DwC export.
        results = self._link_range_chart_geology(results)
        # Round-3 multi-modal geology vision: ask the cloud LLM to read
        # the figure image + caption and emit structured geology fields
        # (lithology, formation, member, group, country, biozone, Ma
        # range, coordinates). Opt-in via ``use_geo_vision=True`` to
        # avoid silent cost on existing users. We append to existing
        # geology_links — no dedup (deferred to a future cleanup).
        if self.config.extra.get("use_geo_vision", False) and self.semantic_engine is not None:
            results = self._apply_geo_vision(results, paper_id)
        # Audit 2026-09-05 (tier3-B5): the map→range-chart bridge now
        # runs AFTER geo vision so the map rows' vision-derived
        # geology_links (the revived location-name source) already
        # exist when the bridge collects them.
        results = self._cross_link_map_and_range_chart(results)
        # Round-4 P2-5: Stage 3 bbox + crop enrichment. When LLM Stage 3
        # produced ``llm_panels`` with bbox+visible_label for this figure
        # (gated on ``llm_stage3_enabled`` opt-in + Stage 3 enabled), crop
        # each panel's image region to disk and stamp the resulting crop
        # path + ``panel_id_source="llm_vision"`` on each result row.
        # This is the round-3 deferred #1 fix: previously the figure had
        # real LLM panel bboxes in ``llm_diag["stage3_panels"]`` but the
        # pred rows still showed ``panel_id_source="legacy"`` because the
        # crop / source rewrite was never persisted. The fix lifts
        # the diag stage3 info into the published panel_id_source.
        #
        # Audit 2026-08-17: read the typed ``llm_stage3_enabled`` attribute
        # directly (not ``config.extra.get("llm_stage3", ...)``). The CLI
        # wires the value into the constructor as a typed kwarg, but the
        # gate used to read from ``config.extra`` and never received the
        # value -- so the Stage 3 enrichment path was silently disabled.
        if self.config.llm_stage3_enabled and self.semantic_engine is not None:
            results = self._apply_stage3_bbox_crops(results, paper_id)
        # Phase 2026-08-17 (Stage 4.5): per-panel LLM vision species ID.
        # Pure additive — only fires when ``llm_per_panel_enabled`` and
        # the LLM backend is configured. Overwrites regex species when
        # LLM confidence meets the threshold; otherwise regex stays.
        #
        # Audit 2026-08-17: read the typed ``llm_per_panel_enabled``
        # attribute directly. Pre-fix, this gate read from
        # ``config.extra.get(...)`` and the CLI only set the typed
        # attribute -- so 0/N rows ever reached Stage 4.5 even with
        # ``--llm-per-panel``.
        if self.config.llm_per_panel_enabled and self.semantic_engine is not None:
            results = self._apply_llm_per_panel_species_id(results, paper_id)
        # Round 7 multi-plate enrichment: when the OpenDataLoader
        # caption-image pairing missed a plate (e.g. Bandini 2011 Plate
        # 7-9 were dropped), fire a second-pass LLM vision call on each
        # figure with ``expected_plate_label`` derived from the figure_id
        # so the model knows which plate to emit panels for. The result
        # rows are merged into ``results`` ONLY if they fill a real gap
        # (caption_parser claimed N panels but the existing rows have
        # fewer than N panel_ids for this figure).
        #
        # Audit 2026-08-17: read the typed attribute directly. Pre-fix
        # the gate read from ``config.extra.get("llm_multi_plate_enrich",
        # ...)`` which the CLI never populated.
        if self.config.llm_multi_plate_enrich_enabled and self.semantic_engine is not None:
            results = self._apply_multi_plate_enrichment(
                results,
                paper_id,
                od_fulltext_sections=od_result.fulltext_sections,
                od_figures=figures,
            )
        # Audit 2026-08-02: Stage 6 morphology enrichment. Opt-in via
        # ``llm_stage_6=True``; populates
        # ``self._paper_morphologies[paper_id]`` and stamps
        # ``metadata.morphology_ids`` on rows so existing exporters
        # that read per-row metadata keep working. The MorphologyRecord
        # list is then merged into ``run_output.json`` by ``run()``.
        if self.config.llm_stage_6:
            results = self._apply_morphology_enrichment(
                results, paper_id, od_result.fulltext_sections
            )
        # Audit 2026-09-05 (tier3-B1): run the cross-figure linker HERE,
        # BEFORE ``_finalize_rows`` strips the stub rows. The linker's
        # figure index is built from rows whose figure_type is
        # strat_column / litholog_column / paleogeographic_map /
        # range_chart — which only exist as GEO_VISION_* / MAP_CONTEXT /
        # RANGE_CHART stub rows. The previous call site was in
        # ``_process_one_pdf`` AFTER ``_finalize_rows`` had already
        # deleted every stub, so the index was always empty and every
        # panel was tagged "unlinked" (with a junk geology_links entry).
        if self.config.extra.get("cross_figure_linker_enabled", True):
            try:
                results = self._apply_cross_figure_linker(results, paper_id)
            except Exception as exc:  # defensive — mirrors the GROBID-path gate
                _compat.logger.warning(
                    "cross_figure_linker failed for paper=%s (OD path): %s",
                    paper_id,
                    exc,
                )
        # 2026-09-14 (caption-unit geology): rows whose caption item
        # cites a sample code / stratigraphic unit ("CV 60, UAZ A") get
        # a paper-level unit→age resolution link PREPENDED, so the age
        # comes from the paper's own prose reading of that unit instead
        # of whichever geological-setting record the proximity linker
        # found first (the Beccaro "Early Jurassic on Middle-Jurassic
        # panels" failure). One LLM call per paper, regex fallback.
        if self.config.extra.get("use_caption_unit_geology", True):
            try:
                _fig_caps = {p.figure_id: (p.caption_text or "") for p in (figures or [])}
                results = self._attach_caption_unit_geology(
                    results,
                    paper_id,
                    _fig_caps,
                    sections=list(getattr(od_result, "fulltext_sections", None) or []),
                )
            except Exception:
                _compat.logger.warning(
                    "caption-unit geology attach failed for %s; continuing",
                    paper_id,
                    exc_info=True,
                )
        # 2026-09-15 (paper-level anchor): rows that ended up with NO
        # geology links inherit the paper's own study-area record
        # (abstract / geological setting, regex-verified fields only).
        # Runs after the caption-unit attach so unit-resolved rows are
        # left untouched.
        if self.config.extra.get("use_paper_geology_anchor", True):
            try:
                results = self._attach_paper_geology_anchor(
                    results,
                    paper_id,
                    list(getattr(od_result, "fulltext_sections", None) or []),
                )
            except Exception:
                _compat.logger.warning(
                    "paper geology anchor failed for %s; continuing",
                    paper_id,
                    exc_info=True,
                )
        # 2026-09-17 (W2.8): read-back verification — OCR every panel crop
        # and reconcile printed numbers vs panel ids before finalize.
        if self.config.extra.get("verify_panel_readback", True):
            try:
                results = self._verify_panel_pairings(results, paper_id)
            except Exception:
                _compat.logger.warning(
                    "panel read-back failed for %s; continuing",
                    paper_id,
                    exc_info=True,
                )
        # Round 11: dedup + drop stub rows + drop empty/invalid rows.
        # See ``_finalize_rows`` for the bug fixes this addresses.
        return self._finalize_rows(results, pdf_path=pdf_path)


    # -----------------------------------------------------------------------
    # Original GROBID + layout path
    # -----------------------------------------------------------------------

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
                    _compat.re.IGNORECASE,
                )
                if _PLATE_KW_RE.search(caption.caption):
                    plate_pages = [
                        p for p in _compat.find_plate_pages(pages) if p.page_index not in existing_indexes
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
                _grobid_fig_type = getattr(caption, "figure_type", None) or _compat.classify_figure_type(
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


    def _fallback_process_without_captions(
        self,
        paper_id: str,
        pages: list[Any],
        paper_metadata: PaperMetadata | None = None,
    ) -> list[dict[str, Any]]:
        """Visual-only fallback when GROBID/TEI captions are missing."""
        results: list[dict[str, Any]] = []
        # Build geology links from OCR text across all pages.
        all_ocr_text = " ".join(page.text or "" for page in pages)
        species_seed = sorted({t.text for t in self.taxon.predict(all_ocr_text) if t.text})
        section_links: dict[str, list[dict[str, Any]]] = {}
        if species_seed:
            section_links = _compat.link_species_to_geology(
                species_names=species_seed,
                sections=[
                    {
                        "section_id": "fallback",
                        "title": "Full text",
                        "section_type": "other",
                        "text": all_ocr_text,
                    }
                ],
                llm_runtime=(
                    self.gemma_runtime
                    if bool(self.config.extra.get("use_geology_llm", False))
                    else None
                ),
            )
        knowledge_graph = _compat.build_knowledge_graph(section_links) if section_links else None
        if knowledge_graph and not (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
            knowledge_graph = None
        # Audit 2026-09-05 (tier3-C2): paper-level capture, mirrors the
        # OD / GROBID sites.
        if knowledge_graph:
            self._paper_knowledge_graphs[paper_id] = knowledge_graph

        # Two-pass: enumerate total regions across all pages so the progress
        # callback can map (current, total) onto a smooth 30-90% band.
        all_regions: list[tuple[Any, Any, int]] = []  # (page, region, region_idx_on_page)
        yolo_path = self.config.yolo_model_path if self.config.use_yolo_figures else None
        for page in pages:
            for ridx, region in enumerate(
                _compat.detect_figure_regions(
                    page,
                    yolo_model_path=yolo_path,
                    yolo_conf=self.config.yolo_conf_threshold,
                    yolo_iou=self.config.yolo_iou_threshold,
                    # audit 2026-08-02 N1: GROBID-fallback path was
                    # silently dropping the operator's yolo_device
                    # choice. The Opendataloader-primary path at
                    # pipeline.py:3855 already passed it; this brings
                    # the fallback path into parity.
                    yolo_device=self.config.yolo_device,
                ),
                start=1,
            ):
                all_regions.append((page, region, ridx))
        n_total = max(1, len(all_regions))
        done = 0

        for page, region, ridx in all_regions:
            region_img = (
                _compat.imread_unicode(region.crop_path)
                if region.crop_path
                else _compat.imread_unicode(page.image_path)
            )
            if region_img is None:
                done += 1
                continue

            self._emit_progress(
                done + 1,
                n_total,
                f"[{done + 1}/{n_total}] p{page.page_index:02d} region {ridx}",
            )
            done += 1

            figure_id = f"auto_fig_p{page.page_index:03d}_r{ridx:02d}"
            caption = _compat.CaptionRecord(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=f"Auto-generated figure for page {page.page_index}",
                entities=[],
                figure_number=str(page.page_index),
                page_index=page.page_index,
                panel_labels=[],
                source_xml=None,
            )

            figure_matches = self._process_region(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=caption,
                region_img=region_img,
                region=region,
                figure_index=ridx,
                section_links=section_links,
                grobid_sections=[],
                knowledge_graph=knowledge_graph,
                best_page_index=page.page_index,
                paper_metadata=paper_metadata,
            )
            for m in figure_matches:
                meta = m.get("metadata", {})
                meta["fallback_mode"] = True
                meta["fallback_reason"] = "missing_tei_caption"
                m["metadata"] = meta
                results.append(m)

        return results


    def _cross_figure_reassign(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reassign panels from orphan figures to the nearest real plate figure.

        Thin instance wrapper around the module-level helper so the
        public method is preserved. The real implementation lives in
        ``rlpe.cross_figure._cross_figure_reassign_results`` so the
        eval harness and unit tests can call it without importing
        the full pipeline (and pulling in torch / gemma / paddleocr).
        """
        from ..cross_figure import _cross_figure_reassign_results

        return _cross_figure_reassign_results(results)
