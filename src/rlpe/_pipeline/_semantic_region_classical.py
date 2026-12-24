"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .semantic_region import Any, CaptionPair, CaptionRecord, FigureRegion, PaperMetadata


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
    from .semantic_region import _compat, asdict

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
                "region": asdict(region),
                "ocr": [asdict(t) for t in ocr_tokens],
                "taxa": [asdict(t) for t in taxon_entities],
                "fulltext_sections": grobid_sections,
                "geology_links": section_links,
                "knowledge_graph": knowledge_graph,
                "scale_bar": merged_scale.to_dict(),
                "llm_diagnostic": llm_diag,
                "panels": [asdict(p) for p in panels],
                "matches": results,
            },
        )
    return results
