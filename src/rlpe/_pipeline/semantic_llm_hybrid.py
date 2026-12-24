from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..types import CaptionRecord, FigureRegion, PaperMetadata
from . import _compat


class SemanticLlmHybridMixin:
    if TYPE_CHECKING:
        _attach_stage4_5_context: Any
        _enrich_llm_first_results: Any
        _llm_call_with_fallback: Any
        _llm_first_extract: Any
        _recover_bboxes_via_segmentation: Any
        config: Any
        gemma_runtime: Any
        semantic_engine: Any

    def _try_llm_first_region(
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
        best_page_index: int | None,
        paper_metadata: PaperMetadata | None = None,
        prefetched_pairs: list | None = None,
    ) -> list[dict[str, Any]] | None:
        """Try the whole-figure LLM path and enrich any accepted rows."""
        # ---- LLM-first path (try before anything else) -------------------------
        use_llm_first = bool(self.config.extra.get("use_llm_first", True))
        if use_llm_first and self.gemma_runtime is not None:
            llm_results = self._llm_first_extract(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=caption,
                region_img=region_img,
                region=region,
                figure_index=figure_index,
                paper_metadata=paper_metadata,
            )
            if llm_results is not None:
                # Hybrid approach: LLM-first found all panels (100%
                # panel_match) but may have left some species=None when
                # the caption was incomplete or the LLM couldn't
                # determine the species from the image alone. Run the
                # caption parser (LLM Stage 1 or regex) to fill in the
                # gaps — this is cheap (text-only, no image) and gives
                # the best of both worlds: LLM-first's panel detection
                # + classical path's species assignment.
                #
                # The hybrid fires when EITHER:
                #   (a) the LLM left any species blank, OR
                #   (b) the LLM returned fewer than 2 panels, OR
                #   (c) the caption parser finds MORE panels than the LLM did.
                # (c) is critical: Gemma-3/LLM frequently caps its output
                # at ~19 panels (it's a soft training-data ceiling) while
                # real plates can have 21-27 panels (baumgartner2008 pl02=21,
                # pl03=27, beccaro2006=35). Without (c), the truncated
                # panels are silently dropped and the figure ends up with
                # fewer panels than the caption actually enumerates.
                #
                # We pre-parse the caption once so the gate can compare
                # LLM count vs caption count without parsing twice.
                missing_species = [r for r in llm_results if not r.get("species")]
                pair_lookup: dict[str, str] = {}
                # 2026-12-14 (pipeline_b P2-10): the caption pairs carry the
                # parser's own confidence, but only the species string survived
                # into ``pair_lookup``. Hybrid-filled rows therefore reported the
                # plate detection confidence instead - a caption-derived species
                # presented as if a vision model had read it.
                pair_conf_lookup: dict[str, float] = {}
                # The regex parser is faster + more reliable for
                # caption species extraction on standard layouts
                # (Pouille, Danelian, Beccaro). LLM stage 1 adds API
                # calls and tends to TRUNCATE long captions
                # (beccaro has 35 species — LLM returned only 33).
                # Use regex as the primary source; only fall back
                # to LLM if regex returns nothing.
                regex_pairs: list = []
                # 2026-12-14 (pipeline_b P2-8): ``caption_pairs`` is assigned in
                # both parser branches below but never when the regex parser
                # produced pairs, so downstream code reached for
                # ``locals().get("caption_pairs")`` - an implicit "which parser
                # ran?" probe that silently degrades to ``None or regex_pairs``
                # and turns a control-flow question into runtime state. Bind it
                # explicitly.
                caption_pairs: list = []
                try:
                    from ..association import _add_label_base_aliases as _alias_bases
                    from ..semantic_engine import _regex_parse_caption as _regex

                    regex_pairs = _regex(caption.caption or "")
                    for cp in regex_pairs:
                        for lbl in cp.labels or []:
                            pair_lookup.setdefault(lbl.strip(), cp.species)
                            pair_conf_lookup.setdefault(
                                lbl.strip(),
                                float(getattr(cp, "confidence", 0.9) or 0.9),
                            )
                        # Round-6 P1: keep the LLM-first path consistent
                        # with the association layer's base-alias rescue
                        # (panel label "14" vs caption key "14b").
                        _alias_bases(cp, pair_lookup)
                except Exception as exc:
                    _compat.logger.debug("Regex caption parser failed: %s", exc)
                    regex_pairs = []
                if not pair_lookup and self.semantic_engine is not None:
                    # speed fix B: consume the pre-fetched batch parse when
                    # available before spending a per-figure LLM call.
                    if prefetched_pairs:
                        caption_pairs = prefetched_pairs
                        for cp in caption_pairs:
                            for lbl in cp.labels or []:
                                pair_lookup.setdefault(lbl.strip(), cp.species)
                                pair_conf_lookup.setdefault(
                                    lbl.strip(),
                                    float(getattr(cp, "confidence", 0.9) or 0.9),
                                )
                            _alias_bases(cp, pair_lookup)
                    else:
                        try:
                            caption_pairs = self._llm_call_with_fallback(
                                self.semantic_engine.parse_caption,
                                caption.caption or "",
                                lang=_compat._resolve_llm_prompt_lang(
                                    self.config.extra.get("llm_prompt_lang")
                                ),
                            )
                            for cp in caption_pairs:
                                for lbl in cp.labels or []:
                                    pair_lookup.setdefault(lbl.strip(), cp.species)
                                    pair_conf_lookup.setdefault(
                                        lbl.strip(),
                                        float(getattr(cp, "confidence", 0.9) or 0.9),
                                    )
                                _alias_bases(cp, pair_lookup)
                        except Exception as exc:
                            _compat.logger.debug("LLM caption parser failed: %s", exc)
                # Gate: fire hybrid when LLM truncated its output.
                # Bound (pair_lookup <= 100) guards against runaway
                # regex over-matching on degenerate captions (rare
                # but seen on wever2006 1918-panel runs).
                caption_has_more = bool(pair_lookup) and len(pair_lookup) > len(llm_results)
                # Audit 2026-09-07 (F12, REVISED after self-review):
                # The previous version of this gate added
                # ``has_none_species`` (redundant — ``missing_species``
                # is the same check as a list) and
                # ``(not llm_results and pair_lookup)`` (useless — the
                # fill loop iterates llm_results which is empty, so it
                # enters the block but does nothing). Both removed.
                # The gate is now back to the original logic but with
                # clearer comments about what each condition covers.
                if (
                    missing_species
                    or len(llm_results) < 2
                    or (caption_has_more and len(pair_lookup) <= 100)
                ):
                    if pair_lookup:
                        # 1) Fill in species for any LLM rows that had None.
                        # Normalize labels for comparison: "1a" and "1A" must
                        # be treated as the same panel, otherwise the
                        # "if lbl in existing_labels" check below would
                        # miss the match and we'd insert a duplicate
                        # row. _normalize_panel_label canonicalises
                        # "00" → "0" and keeps "1a" / "1A" as-is (no
                        # case folding), so we also lowercase.
                        #
                        # Audit 2026-09-01 BL-10: LLM may emit "2-3" /
                        # "sp." / "fig." as panel_id values that
                        # ``_normalize_panel_label`` returns ``None`` for.
                        # The previous set comprehension then crashed on
                        # ``None.strip().lower()``. ``(x or "")`` makes
                        # the None path silently drop the row instead of
                        # crashing the whole pair-lookup dedup pass.
                        existing_labels = {
                            (
                                _compat._normalize_panel_label(
                                    r.get("panel_id") or r.get("label_text") or ""
                                )
                                or ""
                            )
                            .strip()
                            .lower()
                            for r in llm_results
                            if (r.get("panel_id") or r.get("label_text") or "").strip()
                        }
                        filled = 0
                        skipped_invalid = 0
                        for r in llm_results:
                            if r.get("species"):
                                continue
                            label = r.get("panel_id") or r.get("label_text") or ""
                            matched_key = _compat._label_in_pair_lookup(label, pair_lookup)
                            if matched_key:
                                candidate_species = pair_lookup[matched_key]
                                # Phase 61 Plan 4 (Bug 4.2): guard
                                # against LLM / caption-parser hallucinations
                                # like "Foreman species" or "Dubious
                                # species". The species-validity check
                                # blocks author-surname genera and
                                # common placeholder tokens. If
                                # invalid, KEEP the rule result (do
                                # not overwrite) so eval sees the
                                # honest "no species" state.
                                try:
                                    from ..taxon import _is_valid_species

                                    if not _is_valid_species(candidate_species):
                                        skipped_invalid += 1
                                        r.setdefault("metadata", {})["hybrid_species_rejected"] = (
                                            candidate_species
                                        )
                                        continue
                                except Exception:
                                    # If the helper is unavailable for
                                    # any reason we still write the
                                    # species to preserve legacy
                                    # behaviour. Better a noisy
                                    # downstream than a silent fallback.
                                    pass
                                # 2026-09-15 (batch_2020 audit): the
                                # hybrid fill is a species writer — apply
                                # the non-taxon plausibility gate and the
                                # genus-support gate against the caption.
                                from ..semantic_engine import (
                                    _species_candidate_rejected as _scr_h,
                                )

                                if _scr_h(
                                    candidate_species
                                ) or not _compat.species_supported_by_text(
                                    candidate_species, caption.caption or ""
                                ):
                                    skipped_invalid += 1
                                    r.setdefault("metadata", {})["hybrid_species_rejected"] = (
                                        candidate_species
                                    )
                                    continue
                                r["species"] = candidate_species
                                _cap_conf = pair_conf_lookup.get(matched_key)
                                if _cap_conf is not None:
                                    # Caption-derived, not vision-derived: report the
                                    # parser's certainty so the low-confidence review
                                    # flag and the (figure_id, panel_id) dedup no longer
                                    # treat this row as a confident LLM read.
                                    r["confidence"] = float(_cap_conf)
                                    r.setdefault("metadata", {})["confidence_source"] = (
                                        "caption_parser_hybrid"
                                    )
                                r.setdefault("metadata", {})["species_source"] = (
                                    "caption_parser_hybrid"
                                    if self.semantic_engine is not None
                                    else "regex_caption_hybrid"
                                )
                                filled += 1
                        # 2) Add NEW rows for any caption labels the LLM
                        #    didn't return at all. This is the critical
                        #    recovery for "LLM truncated its output to
                        #    panels 1..30 instead of 1..35" — without
                        #    this, panel_match_rate drops from 100% to
                        #    ~85% on beccaro.
                        added = 0
                        for lbl, species in pair_lookup.items():
                            # Audit 2026-09-01 BL-10 (same fix as the
                            # ``existing_labels`` set comprehension above):
                            # ``_normalize_panel_label`` can return ``None``
                            # for non-canonical labels like "2-3" or "sp.".
                            # ``(x or "")`` keeps the loop alive instead of
                            # AttributeError'ing the whole figure.
                            lbl_norm = (
                                ((_compat._normalize_panel_label(lbl) or "") if lbl else "")
                                .strip()
                                .lower()
                            )
                            if lbl_norm and lbl_norm in existing_labels:
                                continue
                            # Phase 54 audit: M7 — use the *normalised*
                            # label for the validity check. The dedup
                            # above runs against ``lbl_norm`` (so "00"
                            # collides with "0"), but the validity check
                            # used the *raw* ``lbl``, and
                            # ``is_valid_panel_label("00")`` returns
                            # False (the digit SHAPE regex rejects
                            # leading zeros). A caption that lists
                            # panel ``00`` therefore lost its species.
                            if not _compat.is_valid_panel_label(lbl_norm):
                                continue
                            # Phase 54 audit: H2 — ``panel_count`` is the
                            # *total* row count for the figure once this
                            # row is appended. The previous code used
                            # ``len(llm_results) + 1`` evaluated AFTER
                            # the ``.append()`` on the line above, so
                            # ``len(llm_results)`` already included the
                            # new row — every new row's panel_count was
                            # one too high. We snapshot the pre-append
                            # length and add 1 explicitly so the value
                            # is the post-append total, not the
                            # post-append total + 1.
                            pre_append_count = len(llm_results)
                            # Phase 61 Plan 4 (Bug 4.2): same validity
                            # guard as the fill loop above — if the
                            # new-row species looks like a hallucinated
                            # author-surname + epithet, DROP the row
                            # rather than appending a polluted entry.
                            try:
                                from ..taxon import _is_valid_species

                                _new_row_species_is_valid = _is_valid_species(species)
                            except Exception:
                                _new_row_species_is_valid = True
                            if not _new_row_species_is_valid:
                                skipped_invalid += 1
                                continue
                            # 2026-09-15 (batch_2020 audit): same double
                            # gate on caption-parser new rows.
                            from ..semantic_engine import (
                                _species_candidate_rejected as _scr_h2,
                            )

                            if _scr_h2(species) or not _compat.species_supported_by_text(
                                species, caption.caption or ""
                            ):
                                skipped_invalid += 1
                                continue
                            # audit 2026-08-05 (Fill Gaps): 1-based
                            # ``pipeline_panel_index`` for this hybrid
                            # caption-enrichment row. Uses the
                            # post-append length so the value is the
                            # final 1-based position within this
                            # figure, matching the classical
                            # OpenCV-segmenter indexing.
                            _hybrid_panel_idx = pre_append_count + 1
                            llm_results.append(
                                _compat.MatchResult(
                                    paper_id=paper_id,
                                    figure_id=str(figure_id),
                                    panel_id=lbl,
                                    species=species,
                                    panel_path=None,
                                    bbox=None,
                                    confidence=0.0,
                                    label_text=lbl,
                                    # Phase 54 audit m11: the
                                    # auto-generated placeholder
                                    # caption ("Auto-generated figure
                                    # for page X") was being sliced
                                    # to an empty string here, which
                                    # looked like a real caption
                                    # snippet to downstream stages.
                                    # Convert the empty slice to None
                                    # so the UI / exporters can
                                    # distinguish "no caption" from
                                    # "empty placeholder".
                                    caption_snippet=(caption.caption or "").strip()[:240] or None,
                                    caption_text=(caption.caption or "").strip()[:4000] or None,
                                    ocr_text=None,
                                    paper_metadata=paper_metadata,
                                    # audit 2026-08-05 (Fill Gaps):
                                    # 1-based position-in-figure so
                                    # PanelRecord.pipeline_panel_index
                                    # is recoverable here too. Phase
                                    # 55's CRITICAL-2 had hard-coded
                                    # None for the same reason as the
                                    # primary LLM-first site.
                                    panel_index=_hybrid_panel_idx,
                                    metadata={
                                        "extraction_method": "llm_first",
                                        "llm_backend": getattr(
                                            self.gemma_runtime,
                                            "backend_name",
                                            "unknown",
                                        ),
                                        "panel_count": pre_append_count + 1,
                                        "figure_number": caption.figure_number,
                                        "page_index": caption.page_index,
                                        "species_source": (
                                            "caption_parser_hybrid"
                                            if self.semantic_engine is not None
                                            else "regex_caption_hybrid_added"
                                        ),
                                        # This row was added because the
                                        # LLM truncated its output but
                                        # the caption parser found it.
                                        # The label is fully caption-
                                        # derived, so:
                                        #   caption_panel_id == panel_id
                                        #   panel_id_source == "caption"
                                        "caption_panel_id": lbl,
                                        "panel_id_source": "caption",
                                    },
                                ).to_dict()
                            )
                            added += 1
                        if filled or added:
                            _compat.logger.info(
                                "LLM-first hybrid for %s/%s: filled %d species, added %d panels from caption",
                                paper_id,
                                figure_id,
                                filled,
                                added,
                            )

                # Phase 59 (Bug 2.6): post-hybrid dedup. The hybrid
                # block above adds NEW rows for caption labels that
                # were not in the LLM output, but if a label slipped
                # past the "if lbl_norm in existing_labels: continue"
                # gate (e.g. because LLM-normalised the label
                # differently than the caption parser), the same
                # (paper_id, figure_id, panel_id) can now appear
                # twice in ``llm_results``. The downstream
                # ``_finalize_rows`` dedups by (figure_id, panel_id)
                # so the higher-confidence row wins, but in this
                # hybrid case the caption-derived row has
                # confidence=0.0 while the LLM row may have 0.8 — so
                # the dedup keeps the LLM row and discards the
                # caption enrichment. That breaks the recovery path.
                #
                # We post-process: for any caption-derived row whose
                # (paper_id, figure_id, panel_id_normalised) already
                # exists in ``llm_results`` (i.e. the LLM did produce
                # that row), drop the caption-derived duplicate and
                # keep the LLM row (it has richer bbox / metadata).
                # The remaining caption-only rows (the LLM
                # truncation case) survive unchanged.
                if llm_results and pair_lookup:
                    seen_panel_keys: dict[tuple[str, str, str], dict[str, Any]] = {}
                    deduped_llm: list[dict[str, Any]] = []
                    for r in llm_results:
                        pid = r.get("panel_id")
                        if pid is None:
                            # No panel_id → can't dedup; keep as-is.
                            deduped_llm.append(r)
                            continue
                        norm = (_compat._normalize_panel_label(str(pid)) or "").strip().lower()
                        if not norm:
                            deduped_llm.append(r)
                            continue
                        key = (paper_id, str(r.get("figure_id", figure_id)), norm)
                        # Caption-derived rows (species_source ends with
                        # ``_hybrid_added`` or ``caption_parser_hybrid``)
                        # drop when an LLM-native row exists; LLM rows
                        # themselves always win.
                        is_caption_added = (r.get("metadata") or {}).get("species_source") in (
                            "caption_parser_hybrid",
                            "regex_caption_hybrid_added",
                        )
                        if is_caption_added and key in seen_panel_keys:
                            # The earlier LLM row wins — drop this duplicate.
                            continue
                        seen_panel_keys[key] = r
                        deduped_llm.append(r)
                    if len(deduped_llm) != len(llm_results):
                        _compat.logger.debug(
                            "Post-hybrid dedup %s/%s: dropped %d caption-duplicate rows",
                            paper_id,
                            figure_id,
                            len(llm_results) - len(deduped_llm),
                        )
                        llm_results = deduped_llm
                # Round 11 (Bug 2 fix): filter LLM-returned panels whose
                # label doesn't appear in the caption-derived pair set.
                # LLM frequently invents panel_ids for plates whose
                # caption enumerates fewer panels than the segmenter
                # finds — e.g. Pouille 2014 has 19 visible panel
                # regions but the caption only lists 6 species, so LLM
                # invents pid=2,4,7,9,10,11,13,14b out of thin air.
                # The hybrid path above fills species from the caption
                # but the panel_id itself stays hallucinated; this filter
                # drops LLM rows whose labels are NOT mentioned in
                # the caption. Tolerant of OCR variants (1 vs 1a vs 01)
                # via numeric/letter prefix match.
                if llm_results and pair_lookup:
                    import re as _re_hallu

                    caption_labels: set[str] = set()
                    for lbl in pair_lookup.keys():
                        n = _compat._normalize_panel_label(lbl) or lbl
                        caption_labels.add(n.strip().lower())

                    def _label_in_caption(n: str) -> bool:
                        nn = (n or "").strip().lower()
                        if not nn:
                            return False
                        if nn in caption_labels:
                            return True
                        m = _re_hallu.match(r"^(\d+)", nn)
                        if m and m.group(1) in caption_labels:
                            return True
                        m = _re_hallu.match(r"^([A-H])", nn, _re_hallu.IGNORECASE)
                        if m and m.group(1).lower() in caption_labels:
                            return True
                        return False

                    pre_filter = len(llm_results)
                    _kept_rows = [
                        r for r in llm_results if _label_in_caption(r.get("panel_id") or "")
                    ]
                    _dropped_rows = [
                        r for r in llm_results if id(r) not in {id(x) for x in _kept_rows}
                    ]
                    dropped = pre_filter - len(_kept_rows)
                    if dropped:
                        # 2026-09-12 (composite-caption tolerance): when the
                        # dropped panels OUTNUMBER the kept ones and the
                        # combined label set is a continuous numeric run
                        # (1..N without holes), the caption parse was almost
                        # certainly INCOMPLETE — composite captions
                        # ("1-5–Sp. A; 6–Sp. B; ...; 12-17–Sp. D") used to
                        # parse only the first group, and the starved caption
                        # set killed 12/17 real panels on Bragin. Keep the
                        # dropped panels: rows with a caption-matched species
                        # keep it; rescued rows carry species=None plus a
                        # review flag so the gap stays auditable.
                        def _numeric_label(r: dict[str, Any]) -> int | None:
                            m_n = _re_hallu.match(r"^(\d{1,3})", (r.get("panel_id") or "").strip())
                            return int(m_n.group(1)) if m_n else None

                        _nums = sorted(
                            n for n in (_numeric_label(r) for r in llm_results) if n is not None
                        )
                        _continuous = bool(_nums) and _nums == list(range(_nums[0], _nums[-1] + 1))
                        if dropped > len(_kept_rows) and _continuous:
                            _compat.logger.warning(
                                "Hallucination filter %s/%s: dropped=%d > kept=%d "
                                "with continuous labels %d..%d — caption parse "
                                "likely incomplete (composite caption); keeping "
                                "all panels, unlabelled ones flagged for review",
                                paper_id,
                                figure_id,
                                dropped,
                                len(_kept_rows),
                                _nums[0],
                                _nums[-1],
                            )
                            for r in _dropped_rows:
                                md_r = r.setdefault("metadata", {})
                                _compat.flag_review(md_r, "caption_parse_incomplete")
                        else:
                            llm_results = _kept_rows
                            _compat.logger.info(
                                "Hallucination filter %s/%s: dropped %d/%d "
                                "panels whose labels are not in the caption set",
                                paper_id,
                                figure_id,
                                dropped,
                                pre_filter,
                            )
                # Enrich LLM-first results with scale_bar + geology_links.
                # Without this, the LLM-first path skips the metadata
                # enrichment that the classical path applies at the end of
                # _process_region, leaving the Web UI's scale/geology panels
                # empty for every LLM-extracted figure.
                llm_results = self._enrich_llm_first_results(
                    llm_results,
                    caption=caption,
                    region_img=region_img,
                    section_links=section_links,
                    grobid_sections=grobid_sections,
                )
                # Stage 4.5 plumbing (2026-08-17 follow-on): the LLM-first
                # path built ``pair_lookup`` from the same regex/LLM caption
                # parser the classical path uses, so we plumb the same
                # caption pairs + page context here. The local var
                # ``pair_lookup`` is keyed on label, so we still have the
                # underlying list in ``regex_pairs`` / ``caption_pairs``.
                # See the classical-path call above for the rationale.
                if llm_results:
                    # ``caption_pairs`` is initialised to ``[]`` next to
                    # ``regex_pairs`` above, so this is a plain read: the LLM
                    # pairs when that branch ran, otherwise the regex pairs.
                    llm_caption_pairs = caption_pairs or regex_pairs
                    self._attach_stage4_5_context(
                        llm_results,
                        caption_pairs=llm_caption_pairs,
                        grobid_sections=grobid_sections,
                        figure_page_index=best_page_index,
                    )
                # Phase 67 (2026-08-18): recover real per-panel bboxes
                # when LLM-first returned rows with no bbox. LLM-first
                # skips the classical crop writer (pipeline.py:5108),
                # so without this fallback image-verified F1 collapses
                # because EasyOCR reads the top-left label on the WHOLE
                # plate image instead of the named panel.
                if llm_results:
                    llm_results = self._recover_bboxes_via_segmentation(
                        llm_results,
                        region_img,
                        paper_id,
                        figure_id or "",
                    )
                return llm_results
            _compat.logger.debug(
                "LLM-first failed for %s/%s, falling back to classical path",
                paper_id,
                figure_id,
            )
        return None
