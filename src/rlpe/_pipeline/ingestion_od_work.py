from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class IngestionOdWorkMixin:
    if TYPE_CHECKING:
        _emit_progress: Any
        _find_orphan_image_for_range_chart: Any
        _llm_call_with_fallback: Any
        _paper_content_flags: Any
        _process_range_chart: Any
        _seen_range_chart_captions: Any
        semantic_engine: Any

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
                            figure_number=str(
                                _compat.extract_figure_number(pair.caption_text) or ""
                            ),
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
                            "figure_number": str(
                                _compat.extract_figure_number(pair.caption_text) or ""
                            ),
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
                _compat.extract_figure_number(caption_text)
                or pair.figure_id
                or str(pair.page_number)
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
