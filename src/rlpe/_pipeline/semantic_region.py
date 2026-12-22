from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..semantic_engine import CaptionPair, PanelBox
from ..types import CaptionRecord, FigureRegion, PaperMetadata
from . import _compat


class SemanticRegionMixin:
    if TYPE_CHECKING:
        _apply_gemma_with_fallback: Any
        _apply_llm_stage4: Any
        _apply_llm_stage5: Any
        _attach_stage4_5_context: Any
        _filter_classical_hallucinations: Any
        _gemma_lock_if_needed: Any
        _llm_call_with_fallback: Any
        _seg_lock: Any
        _try_llm_first_region: Any
        _try_range_chart_bridge: Any
        config: Any
        gemma_runtime: Any
        ocr: Any
        segmenter: Any
        semantic_engine: Any
        taxon: Any

    def _process_region(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        figure_index: int,
        section_links: dict[str, list[dict[str, Any]]],
        grobid_sections: list[dict[str, str]],
        knowledge_graph: dict[str, Any] | None,
        best_page_index: int | None,
        paper_metadata: PaperMetadata | None = None,
        prefetched_pairs: list | None = None,
        panel_name_prefix: str = "",
    ) -> list[dict[str, Any]]:
        """Shared region processing: segment, OCR, match, (optional) Gemma, scale, geology.

        Architecture: LLM-first path runs first. If the LLM extracts all
        panels from the full figure image in a single call, those results
        are used directly — skipping segmentation, OCR, and the rule-based
        matcher entirely. On LLM failure, the classical CV+rules pipeline
        runs as fallback.

        When SemanticEngine is available, the LLM 5-stage pipeline runs alongside
        the classical CV + rule-based path in fallback mode:
          - Stage 1 parses caption into structured (label->species) pairs.
          - Stage 2 filters non-radiolarian plates; on rejection, returns early.
          - Stage 3 augments SAM2 panels with LLM-suggested bboxes / visible labels.
          - Stage 4 replaces the per-panel LLM call with a richer context-aware match.
          - Stage 5 critiques all matches and may override low-confidence ones.
        """
        llm_results = self._try_llm_first_region(
            paper_id=paper_id,
            figure_id=figure_id,
            caption=caption,
            region_img=region_img,
            region=region,
            figure_index=figure_index,
            section_links=section_links,
            grobid_sections=grobid_sections,
            best_page_index=best_page_index,
            paper_metadata=paper_metadata,
            prefetched_pairs=prefetched_pairs,
        )
        if llm_results is not None:
            return llm_results

        stages = self._prepare_llm_region_stages(
            paper_id=paper_id,
            figure_id=figure_id,
            caption=caption,
            region_img=region_img,
            region=region,
            best_page_index=best_page_index,
            prefetched_pairs=prefetched_pairs,
        )
        if stages is None:
            return []
        llm_caption_pairs, llm_plate_cls, llm_panels, llm_diag = stages

        panels, ocr_tokens, taxon_entities, merged_scale, seg_diag = self._segment_and_ocr_region(
            paper_id=paper_id,
            figure_id=figure_id,
            caption=caption,
            region_img=region_img,
            region=region,
            figure_index=figure_index,
            best_page_index=best_page_index,
            llm_panels=llm_panels,
            llm_diag=llm_diag,
        )
        self._crop_and_ocr_panels(
            panels,
            region_img,
            paper_id,
            figure_id,
            figure_index,
            panel_name_prefix,
            region,
        )
        return self._match_and_enrich_classical(
            paper_id=paper_id,
            figure_id=figure_id,
            caption=caption,
            region_img=region_img,
            region=region,
            figure_index=figure_index,
            section_links=section_links,
            grobid_sections=grobid_sections,
            knowledge_graph=knowledge_graph,
            best_page_index=best_page_index,
            paper_metadata=paper_metadata,
            llm_caption_pairs=llm_caption_pairs,
            llm_plate_cls=llm_plate_cls,
            llm_diag=llm_diag,
            panels=panels,
            ocr_tokens=ocr_tokens,
            taxon_entities=taxon_entities,
            merged_scale=merged_scale,
            seg_diag=seg_diag,
        )

    def _prepare_llm_region_stages(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        best_page_index: int | None,
        prefetched_pairs: list | None = None,
    ) -> tuple[list[CaptionPair], Any, list[PanelBox], dict[str, Any]] | None:
        """Run SemanticEngine stages 1-3, returning None on plate rejection."""
        # ---- LLM Stage 1 + 2 (text + vision, run once per region) ---------------
        llm_caption_pairs: list[CaptionPair] = []
        llm_plate_cls = None
        llm_panels: list[PanelBox] = []
        llm_diag: dict[str, Any] = {}
        if self.semantic_engine is not None:
            try:
                from PIL import Image as _PILImage

                # Ensure region_img is RGB PIL for the engine
                if hasattr(region_img, "shape"):
                    _rgb = _compat.cv2.cvtColor(region_img, _compat.cv2.COLOR_BGR2RGB)
                    plate_pil = _PILImage.fromarray(_rgb)
                else:
                    with _PILImage.open(str(region_img)) as _im:
                        plate_pil = _im.convert("RGB")
                # Stage 1: caption parser
                if self.semantic_engine._stage_enabled(1):
                    # speed fix B: batch-prefetched pairs replace the
                    # per-figure Stage-1 LLM call when available.
                    if prefetched_pairs:
                        llm_caption_pairs = prefetched_pairs
                    else:
                        llm_caption_pairs = self._llm_call_with_fallback(
                            self.semantic_engine.parse_caption,
                            caption.caption or "",
                            lang=_compat._resolve_llm_prompt_lang(
                                self.config.extra.get("llm_prompt_lang")
                            ),
                        )
                    llm_diag["stage1_pairs"] = len(llm_caption_pairs)
                # Stage 2: plate classifier — early exit on non-radiolarian
                if self.semantic_engine._stage_enabled(2):
                    llm_plate_cls = self._llm_call_with_fallback(
                        self.semantic_engine.classify_plate, plate_pil
                    )
                    llm_diag["stage2_class"] = llm_plate_cls.to_dict()
                    if not llm_plate_cls.is_radiolarian_plate:
                        # F4 (audit 2026-09-07): caption-evidence override.
                        # A caption carrying >=2 taxon entities or >=3
                        # numbered species clauses is strong a-priori
                        # evidence of a real radiolarian plate; Stage 2's
                        # one-shot vision verdict misfired on exactly this
                        # shape (Munasri_2023: a 19-clause plate rejected
                        # as "diagram"). Only override on strong evidence
                        # — weak/absent captions still take the rejection
                        # (Cenosphaera case: a conodont figure with no
                        # caption evidence must stay rejected).
                        _cap_evidence = max(
                            len(getattr(caption, "entities", []) or []),
                            len(
                                _compat.re.findall(
                                    r"(?:Figs?|Fig\.?|Plate|Pl\.)\s*\d+"
                                    r"|\(\s*\d{1,3}\s*[,–\-]\s*\d{1,3}\s*\)"
                                    r"|\b\d{1,2}\.\d{1,2}\.?\b",
                                    caption.caption or "",
                                )
                            ),
                        )
                        if _cap_evidence >= 2:
                            llm_diag["stage2_overridden"] = True
                            _compat.logger.info(
                                "LLM Stage 2 rejected %s/%s but the caption "
                                "carries strong plate evidence (%d signals); "
                                "overriding and continuing",
                                paper_id,
                                figure_id,
                                _cap_evidence,
                            )
                            # 2026-09-12: when the override was driven by
                            # weak enumeration evidence AND Stage 1 parsed
                            # no caption pairs, the figure is likely a
                            # chart/table (afanasieva2020c Fig. 2) — fire
                            # the range-chart bridge so its species×age
                            # data lands in RunOutput.range_charts. The
                            # plate flow continues unchanged either way.
                            if not llm_diag.get("stage1_pairs"):
                                self._try_range_chart_bridge(
                                    paper_id=paper_id,
                                    figure_id=figure_id,
                                    caption=caption,
                                    region=region,
                                    llm_plate_cls=llm_plate_cls,
                                    llm_diag=llm_diag,
                                )
                        else:
                            _compat.logger.info(
                                "LLM Stage 2: %s/%s rejected (not a radiolarian plate): %s",
                                paper_id,
                                figure_id,
                                llm_plate_cls.reasoning[:120],
                            )
                            self._try_range_chart_bridge(
                                paper_id=paper_id,
                                figure_id=figure_id,
                                caption=caption,
                                region=region,
                                llm_plate_cls=llm_plate_cls,
                                llm_diag=llm_diag,
                            )
                            # Annotate each potential panel as "rejected by classifier"
                            # and return an empty match list with the diagnostic saved.
                            if self.config.save_intermediate:
                                _compat._safe_write_json(
                                    self.config.manifests_dir()
                                    / paper_id
                                    / f"{_compat.slugify(figure_id)}.json",
                                    {
                                        "paper_id": paper_id,
                                        "figure_id": figure_id,
                                        "caption": caption.caption,
                                        "figure_number": caption.figure_number,
                                        "page_index": best_page_index,
                                        "region": _compat.asdict(region),
                                        "llm_diagnostic": llm_diag,
                                        "llm_rejected": True,
                                        "llm_rejection_reason": llm_plate_cls.reasoning,
                                        "panels": [],
                                        "matches": [],
                                    },
                                )
                            return None
                # Stage 3: panel segmentation hint
                if self.semantic_engine._stage_enabled(3):
                    hint = (
                        llm_plate_cls.panel_count_estimate
                        if llm_plate_cls and llm_plate_cls.panel_count_estimate
                        else None
                    )
                    llm_panels = self.semantic_engine.segment_panels(plate_pil, hint_count=hint)
                    llm_diag["stage3_panels"] = [p.to_dict() for p in llm_panels]
            except Exception as exc:
                _compat.logger.exception(
                    "LLM stage 1-3 failed; falling back to classical pipeline: %s", exc
                )
                llm_caption_pairs = []
                llm_panels = []
                llm_plate_cls = None
        return llm_caption_pairs, llm_plate_cls, llm_panels, llm_diag

    def _segment_and_ocr_region(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        figure_index: int,
        best_page_index: int | None,
        llm_panels: list[PanelBox],
        llm_diag: dict[str, Any],
    ) -> tuple[list[Any], list[Any], list[Any], Any, dict[str, Any]]:
        """Segment panels and collect region-level OCR, taxa and scale evidence."""
        # ---- Classical CV: panel segmentation + OCR + rule-based match ----------
        # F7 (audit 2026-09-07): YOLO panel detector — when
        # ``od_panel_detector == "yolo"`` the E2-trained radiolarian-panel
        # weights (24/24 on the Soeka validation plates vs 8/24 for
        # OpenCV) replace the classical connected-component segmenter as
        # the FIRST-choice panel finder on the OD path. Falls back to
        # OpenCV when the weights are missing or inference raises.
        _yolo_panels_used = False
        if (
            self.config.extra.get("od_panel_detector") == "yolo"
            and self.config.use_yolo_figures
            and self.config.yolo_model_path
        ):
            try:
                from ..layout import PageRecord as _YoloPage

                # F7: detect on the region crop when available, else on
                # the full rendered page image.
                _yolo_img_path = getattr(region, "crop_path", None) or ""
                if not _yolo_img_path:
                    raise ValueError("region has no crop_path for YOLO detection")
                _yolo_page = _YoloPage(
                    page_index=best_page_index or 0,
                    image_path=_yolo_img_path,
                    text=caption.caption or "",
                )
                # Use the E2-trained panel weights by default — the
                # yolo_model_path default (radiolarian_yolo_v1.pt) is the
                # FIGURE detector (0/24 on Soeka panels), while
                # panel_detector_v1.pt is the panel detector validated at
                # 24/24. An operator can still point yolo_model_path at a
                # custom panel model explicitly.
                _panel_model = self.config.yolo_model_path
                if not _panel_model or _panel_model.endswith("radiolarian_yolo_v1.pt"):
                    _panel_model = "models/panel_detector_v1.pt"
                _yolo_regions = _compat.detect_figure_regions_yolo(
                    _yolo_page,
                    model_path=_panel_model,
                    conf=max(self.config.yolo_conf_threshold, 0.4),
                    iou=self.config.yolo_iou_threshold,
                    device=self.config.yolo_device,
                )
                panels = [
                    _compat.PanelCandidate(
                        panel_id=f"P{i + 1}",
                        bbox=(int(r.bbox[0]), int(r.bbox[1]), int(r.bbox[2]), int(r.bbox[3])),
                        score=float(r.score),
                        metadata={"method": "yolo_panel_detector"},
                    )
                    for i, r in enumerate(_yolo_regions)
                ]
                _yolo_panels_used = True
                _compat.logger.info(
                    "YOLO panel detector: %d panels on %s (OpenCV would have been used)",
                    len(panels),
                    figure_id,
                )
            except Exception as exc:
                _compat.logger.warning(
                    "YOLO panel detection failed for %s; falling back to OpenCV: %s",
                    figure_id,
                    exc,
                )
                panels = []
        # 2026-12-20 (B): parse the panel count implied by the caption and
        # hand it to the segmenter so missed sub-panels can be recovered
        # via projection-gap splitting. None -> legacy behaviour.
        _expected_panels: int | None = None
        try:
            _expected_panels = _compat.count_expected_panels_from_caption(caption.caption or "")
        except Exception:
            _compat.logger.debug(
                "caption panel-count parse failed for %s", figure_id, exc_info=True
            )
        _seg_diag: dict[str, Any] = {}
        if not _yolo_panels_used:
            with self._seg_lock:
                panels = self.segmenter.segment_image(region_img, expected_count=_expected_panels)
                _seg_diag = dict(getattr(self.segmenter, "last_diagnostics", {}) or {})
        else:
            _seg_diag = {
                "expected_count": _expected_panels,
                "recalled_count": len(panels),
                "status": (
                    "unknown"
                    if not _expected_panels
                    else (
                        "ok"
                        if len(panels) == _expected_panels
                        else ("under" if len(panels) < _expected_panels else "over")
                    )
                ),
                "split_added": 0,
                "method": "yolo_panel_detector",
            }
        # OCR is intentionally not locked at this layer — see __init__ for
        # the rationale. Engine init is protected inside OCRBackend itself.
        if (not panels or len(panels) == 0) and llm_panels:
            h_img, w_img = region_img.shape[:2]
            panels = [
                _compat.PanelCandidate(
                    panel_id=mp.panel_id,
                    bbox=(
                        int(mp.bbox[0]),
                        int(mp.bbox[1]),
                        int(mp.bbox[2]),
                        int(mp.bbox[3]),
                    ),
                    score=mp.confidence,
                    metadata={
                        "method": "llm_stage3",
                        "morphology": mp.morphology,
                        "visible_label": mp.visible_label,
                    },
                )
                for mp in llm_panels
            ]
            _compat.logger.info(
                "LLM Stage 3: substituted %d panels for empty SAM2 result", len(panels)
            )
        # Augment classical panels with LLM's visible_label / morphology hints
        elif llm_panels and panels:
            try:
                panels = _compat._merge_panel_hints(panels, llm_panels)
            except Exception:
                _compat.logger.exception("Failed to merge LLM panel hints")
            # If LLM found substantially more panels than the classical path
            # (e.g. classical CV merged nearby specimens into a single blob
            # while LLM separates them visually), add the unmatched LLM panels
            # so we don't silently lose specimens. This is critical for plates
            # where the radiolarian specimens are touching or weakly separated.
            try:
                added = _compat._add_unmatched_llm_panels(panels, llm_panels, iou_match=0.10)
                if added:
                    _compat.logger.info("LLM Stage 3: added %d unmatched LLM panels", added)
            except Exception:
                _compat.logger.exception("Failed to add unmatched LLM panels")
        if not panels:
            h_img, w_img = region_img.shape[:2]
            panels = [
                _compat.PanelCandidate(
                    panel_id="P1",
                    bbox=(0, 0, int(w_img), int(h_img)),
                    score=0.4,
                    metadata={"fallback": "full_region_panel"},
                )
            ]

        ocr_tokens = _compat.normalize_ocr_tokens(self.ocr.recognize(region_img))
        taxon_entities = self.taxon.predict(caption.caption or "")

        # Scale bar: caption + OCR + visual line detection
        caption_scale = _compat.extract_scale_from_caption(caption.caption or "")
        ocr_text_block = " ".join(tok.text for tok in ocr_tokens)
        ocr_scale = _compat.extract_scale_from_ocr_text(ocr_text_block)
        px_len = _compat.detect_scale_bar_length_px(region_img)
        merged_scale = _compat.merge_scale_info(caption_scale, ocr_scale, pixel_length=px_len)

        # NMS pass on the panel list: merge near-duplicate detections
        # from the segmenter (e.g. SAM2 returned the full specimen and
        # OpenCV returned the same specimen split into two boxes). This
        # must run before per-panel OCR so we don't pay for OCR'ing a
        # duplicate.
        from ..association import deduplicate_panels_nms

        pre = len(panels)
        panels = deduplicate_panels_nms(panels, iou_threshold=0.6, label_match=False)
        if len(panels) != pre:
            _compat.logger.info("NMS dedup: %d → %d panels for %s", pre, len(panels), figure_id)
        # 2026-12-20 (B): record the caption-implied panel recall for this
        # figure (after LLM hints/NMS) and surface under/over recall as
        # run warnings. Over-segmentation is never force-merged.
        if _expected_panels and int(_expected_panels) > 0:
            _final_recall = len(panels)
            if _final_recall < int(_expected_panels):
                _recall_status = "under"
            elif _final_recall > int(_expected_panels):
                _recall_status = "over"
            else:
                _recall_status = "ok"
            _seg_diag["recalled_count"] = _final_recall
            _seg_diag["status"] = _recall_status
            if _recall_status in {"under", "over"}:
                try:
                    from ..utils import record_warning

                    record_warning(
                        f"panel_recall_{_recall_status}",
                        f"{figure_id}: caption implies {_expected_panels} panels, "
                        f"segmented {_final_recall} ({_recall_status})",
                        paper_id=paper_id,
                    )
                except Exception:
                    _compat.logger.debug("panel recall warning failed", exc_info=True)
        try:
            if isinstance(locals().get("llm_diag"), dict):
                llm_diag["panel_recall"] = _seg_diag
        except Exception:
            pass
        return panels, ocr_tokens, taxon_entities, merged_scale, _seg_diag

    def _crop_and_ocr_panels(
        self,
        panels: list[Any],
        region_img: Any,
        paper_id: str,
        figure_id: str,
        figure_index: int,
        panel_name_prefix: str,
        region: FigureRegion,
    ) -> None:
        """Write panel crops and attach panel/label OCR evidence in place."""
        h_img, w_img = region_img.shape[:2]
        for panel_index, panel in enumerate(panels, start=1):
            x, y, w, h = panel.bbox
            # Clip bbox to image bounds. The segmenter occasionally returns
            # coords slightly outside the image (e.g. SAM2 prompts at the edge
            # produce bboxes that go a few pixels past the boundary). Without
            # this clip, numpy would silently produce a smaller crop than the
            # recorded bbox suggests, and the bbox stored on the panel would
            # disagree with the saved panel_path dimensions.
            x0 = max(0, min(int(x), w_img))
            y0 = max(0, min(int(y), h_img))
            x1 = max(x0, min(int(x + w), w_img))
            y1 = max(y0, min(int(y + h), h_img))
            if x1 <= x0 or y1 <= y0:
                # Fully out-of-bounds panel (e.g. from a misaligned LLM hint);
                # skip rather than save an empty image.
                continue
            panel.bbox = (x0, y0, x1 - x0, y1 - y0)
            x, y, w, h = panel.bbox
            crop = region_img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            panel_dir = _compat.ensure_dir(
                self.config.panels_dir() / paper_id / (figure_id or f"fig_{figure_index}")
            )
            # P0 2026-12-14: one caption can select several regions
            # (max_regions_per_caption, default 3) and every region used to
            # write into this SAME directory, restarting at panel_01.png.
            # Region B therefore overwrote region A's crops while the merged
            # rows still pointed at them - panel image and species no longer
            # matched. Regions after the first carry a prefix so filenames
            # stay unique; the first region keeps the canonical
            # panel_NN.png name that evaluate_image_verified.py expects.
            panel_path = panel_dir / f"{panel_name_prefix}panel_{panel_index:02d}.png"
            # Round 15 audit: cv2.imwrite returns False on failure
            # (disk full, invalid path, encoding error) but the previous
            # code stored image_path anyway — leaving the panel referenced
            # in results with no actual crop file on disk.
            if not _compat.imwrite_unicode(panel_path, crop):
                _compat.logger.warning("cv2.imwrite failed for %s; skipping panel", panel_path)
                continue
            panel.image_path = str(panel_path)
            panel.region_id = region.region_id
            panel.source_page = region.page_index
            panel.panel_index = panel_index
            # Per-panel OCR: re-OCR the tight crop and attach to the panel.
            # Falls back silently to the region-level OCR tokens if the
            # backend fails to initialise.
            try:
                panel_tokens = self.ocr.recognize_panel(region_img, (x, y, w, h))
                if panel_tokens:
                    panel.metadata = panel.metadata or {}
                    panel.metadata["panel_ocr_text"] = " ".join(t.text for t in panel_tokens)
                    panel.metadata["panel_ocr_token_count"] = len(panel_tokens)
            except Exception as exc:
                # Audit 2026-08-19 (M-1): OCR backend failures used to
                # vanish silently. Log at debug so operators can see
                # backend drift in the troubleshooting log, but keep
                # the fallback to region-level OCR tokens intact.
                _compat.logger.debug(
                    "per-panel OCR failed for %s: %s",
                    panel_path,
                    exc,
                )
            # Label-region re-read: plate labels ("1", "2a", "Fig. 3")
            # live in a corner of the panel. OCR'ing the full panel
            # dilutes that signal with the specimen's body. Crop the
            # corner band, OCR it, and use the highest-confidence short
            # numeric/alphanumeric token to override the panel's
            # existing panel_id (which came from positional assignment
            # or SAM2 prompt order).
            try:
                label_tokens = self.ocr.recognize_panel_label(
                    region_img,
                    (x, y, w, h),
                    label_corner="adaptive",
                )
                # N10: if corner OCR returned nothing, fall back to the
                # full-panel OCR tokens (which include the whole panel,
                # not just the corner band). This rescued 100% of bandini2011
                # panels where the corner band was too small to OCR.
                if not label_tokens:
                    full_tokens = self.ocr.recognize_panel(region_img, (x, y, w, h))
                    label_tokens = full_tokens
                    if label_tokens:
                        panel.metadata = panel.metadata or {}
                        panel.metadata["label_region_fallback"] = "full_panel"
                if label_tokens:
                    panel.metadata = panel.metadata or {}
                    panel.metadata["label_region_ocr"] = " ".join(t.text for t in label_tokens)
                    # Pick the best short label-like token
                    best = None
                    for tok in label_tokens:
                        t = (tok.text or "").strip()
                        if not t or len(t) > 6:
                            continue
                        if best is None or tok.confidence > best.confidence:
                            best = tok
                    if best is not None:
                        norm = _compat._normalize_panel_label(best.text)
                        # Only override if the OCR'd token is a genuine
                        # panel label shape. The previous check
                        # ``(norm.isdigit() or len(norm) <= 3)`` accepted
                        # any 1-3 char string, so OCR garbage like 'ean',
                        # 'L', 'P1', ',1' became panel_ids — polluting
                        # the figure's label space and colliding with real
                        # labels via positional fallback (N10-class drift).
                        # ``is_valid_panel_label`` rejects those.
                        if norm and _compat.is_valid_panel_label(norm):
                            prev_caption_id = (
                                panel.metadata.get("caption_panel_id") or panel.panel_id
                            )
                            panel.panel_id = norm
                            panel.metadata["caption_panel_id"] = prev_caption_id
                            panel.metadata["printed_panel_id"] = norm
                            panel.metadata["panel_id_source"] = "image_ocr"
                            panel.metadata["label_region_picked"] = best.text
            except Exception as exc:
                # Audit 2026-08-19 (M-1): label-region OCR used to crash
                # silently. Log at debug so the symptom is visible in
                # the troubleshooting log; the panel's positional /
                # SAM2-derived panel_id stays in place as the fallback.
                _compat.logger.debug(
                    "label-region OCR failed for %s: %s",
                    panel_path,
                    exc,
                )

    def _match_and_enrich_classical(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        figure_index: int,
        section_links: dict[str, list[dict[str, Any]]],
        grobid_sections: list[dict[str, str]],
        knowledge_graph: dict[str, Any] | None,
        best_page_index: int | None,
        paper_metadata: PaperMetadata | None = None,
        llm_caption_pairs: list[CaptionPair],
        llm_plate_cls: Any,
        llm_diag: dict[str, Any],
        panels: list[Any],
        ocr_tokens: list[Any],
        taxon_entities: list[Any],
        merged_scale: Any,
        seg_diag: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Match panels, apply LLM stages 4-5, and attach geology/scale data."""
        matches = _compat.match_panels(
            paper_id,
            figure_id,
            caption,
            panels,
            ocr_tokens,
            taxon_entities,
            use_neural_matcher=bool(self.config.extra.get("use_neural_matcher", False)),
            matcher_checkpoint_path=self.config.extra.get("matcher_checkpoint_path"),
            image_shape=region_img.shape[:2],
            paper_metadata=paper_metadata,
            caption_pairs=llm_caption_pairs,
        )

        # Round 12 (Bug 7 fix): classical-path over-emission filter.
        # The segmenter over-segments plates and OCR mis-reads some crop
        # labels, so the classical branch can emit rows whose panel_id
        # is NOT mentioned in the caption. Live smoke on Pouille 2014
        # pl02 found 4 phantom rows (pid=10a/10b/11b/11c) that the
        # caption-derived pair_lookup rejects. Apply the same
        # hallucination filter used for the LLM-first branch (above).
        if matches and (llm_caption_pairs or caption.caption):
            pre = len(matches)
            matches = self._filter_classical_hallucinations(
                matches,
                caption,
                paper_id,
                figure_id,
            )
            dropped = pre - len(matches)
            if dropped:
                _compat.logger.info(
                    "Classical hallucination filter %s/%s: dropped %d/%d "
                    "rows whose panel_id is not in the caption",
                    paper_id,
                    figure_id,
                    dropped,
                    pre,
                )

        # ---- LLM Stage 4 (per-panel matching) with stage 1 caption context ----
        if self.semantic_engine is not None and self.semantic_engine._stage_enabled(4):
            # Skip visual-only stage 4 for non-specimen content. Three cases:
            # 1. Stage 2 already classified the figure as non-radiolarian.
            # 2. Image type is diagram/photo/other with no caption (no signal).
            # 3. Caption itself signals a non-specimen ("auto-generated",
            #    "page header", "placeholder", ...).
            skip_stage4 = False
            skip_reason = ""
            if llm_plate_cls is not None and not llm_plate_cls.is_radiolarian_plate:
                skip_stage4 = True
                skip_reason = f"stage2 rejected (is_radiolarian_plate=False, reasoning={llm_plate_cls.reasoning[:60]!r})"
            elif llm_plate_cls is not None:
                it = (llm_plate_cls.image_type or "").lower()
                if it in {"diagram", "photo", "other"} and not llm_caption_pairs:
                    skip_stage4 = True
                    skip_reason = f"type={it} with no caption"
            if _compat._looks_like_placeholder_caption(caption.caption or ""):
                # Independent of stage 2 — a "Page 1 auto-generated image" caption
                # is a placeholder even if stage 2 accepted the plate.
                skip_stage4 = True
                skip_reason = f"placeholder caption: {caption.caption[:60]!r}"
            if skip_stage4:
                _compat.logger.info(
                    "LLM Stage 4: skipping %s/%s (%s)",
                    paper_id,
                    figure_id,
                    skip_reason,
                )
                llm_diag["stage4_skipped"] = skip_reason
            if not skip_stage4:
                with self._gemma_lock_if_needed():
                    matches = self._apply_llm_stage4(
                        matches=matches,
                        caption_pairs=llm_caption_pairs,
                        caption_text=caption.caption or "",
                        region_img=region_img,
                    )
        elif self.gemma_runtime is not None:
            # Backward-compatible single-stage LLM fallback.
            # 2026-09-17 (speed fix A): use the conditional helper — the
            # blanket _gemma_lock serialized every parallel figure worker
            # on one lock even for stateless API backends, nullifying the
            # parallel dispatch (py-spy: all workers queued on this line).
            with self._gemma_lock_if_needed():
                matches = self._apply_gemma_with_fallback(
                    matches=matches,
                    caption_text=caption.caption or "",
                    ocr_labels=[tok.text for tok in ocr_tokens],
                    paper_id=paper_id,
                    figure_id=str(figure_id or f"fig_{figure_index}"),
                )

        # ---- LLM Stage 5 (cross-panel self-critique) ----------------------------
        if self.semantic_engine is not None and self.semantic_engine._stage_enabled(5) and matches:
            with self._gemma_lock_if_needed():
                matches = self._apply_llm_stage5(
                    matches=matches,
                    caption_pairs=llm_caption_pairs,
                    caption_text=caption.caption or "",
                    region_img=region_img,
                )

        # Attach geology links and scale bar info.
        #
        # Two linking strategies, in order of preference:
        #   1. SPECIES-level: the panel's predicted species (from
        #      ``m.species``) was linked to fulltext sections by
        #      ``link_species_to_geology`` -- the standard path.
        #   2. PANEL-level: when the species-level link is empty
        #      (the panel has no detectable species, e.g. OCR is
        #      unavailable or the figure caption is a generic
        #      placeholder) we extract geology facts from THIS
        #      PANEL'S OWN CAPTION TEXT directly. The previous
        #      implementation fell back to "use the first species'
        #      links for every unmatched panel", which dumped 5
        #      age/formation records onto every panel of a paper
        #      with a generic caption -- a clear bug now fixed.
        from ..geology_extraction import link_panels_to_geology as _link_panels

        # Round 18 audit fix: every panel used to receive the SAME
        # figure-level geology_links because ``panel_captions`` was
        # keyed on panel_id but valued with the same figure-level
        # caption text. The result was a 27-panel Beccaro paper all
        # stamped with the same "Fonzaso Formation" entry — even
        # though only a few panels actually correspond to that
        # formation. The expert reviewer flagged this as fabricated
        # data. The fix: only panels that have a panel-level caption
        # (non-placeholder) get per-panel geology. Panels whose own
        # caption is a placeholder get an EMPTY list and a
        # ``geology_scope="none"`` marker so the operator sees the
        # data gap instead of fabricated content.
        panel_captions: dict[str, str] = {}
        panel_keys: list[str] = []
        _cap_map, _cap_enumerated = _compat._panel_level_captions(
            caption.caption or "", [str(m.panel_id or "") for m in matches]
        )
        for i, m in enumerate(matches):
            base = m.panel_id or f"idx_{i}"
            key = base
            j = 1
            while key in panel_captions:
                key = f"{base}#{j}"
                j += 1
            # 2026-12-14 (audit pipeline_b P1-4): see _panel_level_captions.
            panel_captions[key] = (
                _cap_map.get(str(m.panel_id or "").strip(), "")
                if _cap_enumerated
                else (caption.caption or "")
            )
            panel_keys.append(key)
        panel_geo: dict[str, list[dict[str, Any]]] = {}
        if any(v for v in panel_captions.values()):
            panel_geo = _link_panels(
                panel_captions,
                fallback_sections=grobid_sections or [],
            )
        for i, m in enumerate(matches):
            # 2026-09-15 (caption-first geology): the plate caption is the
            # paper's OWN statement about the material on this figure
            # ("Plate I. Upper Santonian radiolarians from the Petrovića
            # Brdo section (Serbia)"), so caption-derived links win.
            # Species-comparison links from the geological-setting text
            # ("similar to specimens from the Perapedhi Formation, Upper
            # Triassic, Cyprus") previously took priority and contaminated
            # every panel whose species happened to be named in a comparison
            # sentence — external review 2026-09-15 found whole plates where
            # half the rows carried another country's stratigraphy. Section
            # links now only append fields the caption lacked, and only when
            # their age doesn't contradict the caption's age.
            cap_key = panel_keys[i] if i < len(panel_keys) else (m.panel_id or f"idx_{i}")
            cap_links = (
                panel_geo.get(cap_key, [])
                if not _compat._looks_like_placeholder_caption(panel_captions.get(cap_key, ""))
                else []
            )
            sec_links = section_links.get(m.species or "", [])
            cap_age = next(
                (gl.get("age") for gl in cap_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            if cap_links:
                # 2026-10-24: collect age-contradicting links instead of
                # silently dropping them — stamp onto row metadata so the
                # suppression is operator-visible.
                _dropped_conflicts: list[dict[str, Any]] = []
                geo_list = cap_links + _compat.filter_links_consistent_with_anchor(
                    sec_links, cap_age, dropped_out=_dropped_conflicts
                )
                if _dropped_conflicts:
                    m.metadata["age_conflicts_dropped"] = _dropped_conflicts[:3]
                # A figure-level caption applies to the whole plate; only an
                # enumerated caption (or a single-panel figure) is evidence
                # for THIS panel.
                m.metadata["geology_scope"] = (
                    "panel_caption" if _cap_enumerated or len(matches) == 1 else "figure_caption"
                )
            elif sec_links:
                geo_list = sec_links
                m.metadata["geology_scope"] = "section_context"
            else:
                geo_list = []
                m.metadata["geology_scope"] = "none"
            m.metadata["scale_bar"] = merged_scale.to_dict()
            m.metadata["geology_links"] = geo_list[:5]
            m.metadata["llm_diagnostic"] = llm_diag

        # ---- Optional Paleobiology Database (PBDB) enrichment ----------------
        # Audit 2026-09-05 (tier3-D3): this per-figure classical-tail
        # call was removed. PBDB now runs ONCE per paper, at the end of
        # ``_process_one_pdf``, on the finalized rows — the old
        # placement was unreachable for LLM-first rows (the LLM-first
        # branch returns early from ``_process_region``) and double-
        # looked-up species across figures of the same paper.

        results: list[dict[str, Any]] = [m.to_dict() for m in matches]

        # Stage 4.5 plumbing (2026-08-17 follow-on): the per-panel LLM
        # species-ID method reads ``caption_pairs`` and
        # ``page_context_snippet`` directly off each row dict. The
        # upstream ``match_panels()`` step CONSUMES the caption pairs
        # to build a label->species lookup but never propagates the raw
        # list back onto MatchResult, and the per-page body text from
        # ``grobid_sections`` is never sliced onto rows at all. Without
        # this plumbing the Stage 4.5 prompt arrives at LLM with empty
        # context and the model returns uniformly low confidence (0/67
        # high-conf overwrites in the Task 8 smoke). The fix attaches
        # the figure-level caption pairs (serialised) and a ~1500-char
        # slice of the same-page body text so the per-panel call has
        # anchored context to work with. Rows get a fresh copy of the
        # list so the Stage 4.5 filter (match by panel_id) operates on
        # every row independently.
        if results:
            self._attach_stage4_5_context(
                results,
                caption_pairs=llm_caption_pairs,
                grobid_sections=grobid_sections,
                figure_page_index=best_page_index,
            )

        if self.config.save_intermediate:
            _compat._safe_write_json(
                self.config.manifests_dir() / paper_id / f"{_compat.slugify(figure_id)}.json",
                {
                    "paper_id": paper_id,
                    "figure_id": figure_id,
                    "caption": caption.caption,
                    "figure_number": caption.figure_number,
                    "page_index": best_page_index,
                    "region": _compat.asdict(region),
                    "ocr": [_compat.asdict(t) for t in ocr_tokens],
                    "taxa": [_compat.asdict(t) for t in taxon_entities],
                    "fulltext_sections": grobid_sections,
                    "geology_links": section_links,
                    "knowledge_graph": knowledge_graph,
                    "scale_bar": merged_scale.to_dict(),
                    "llm_diagnostic": llm_diag,
                    "panels": [_compat.asdict(p) for p in panels],
                    "matches": results,
                },
            )
        return results
