from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


class IngestionOdTailMixin:
    if TYPE_CHECKING:
        _apply_cross_figure_linker: Any
        _apply_geo_vision: Any
        _apply_llm_per_panel_species_id: Any
        _apply_morphology_enrichment: Any
        _apply_multi_plate_enrichment: Any
        _apply_stage3_bbox_crops: Any
        _attach_caption_unit_geology: Any
        _attach_paper_geology_anchor: Any
        _cross_figure_reassign: Any
        _cross_link_map_and_range_chart: Any
        _finalize_rows: Any
        _link_range_chart_geology: Any
        _od_grobid_depth: Any
        _process_one_pdf_grobid: Any
        _record_od_zero_results_warning: Any
        _verify_panel_pairings: Any
        config: Any
        gemma_runtime: Any
        semantic_engine: Any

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
