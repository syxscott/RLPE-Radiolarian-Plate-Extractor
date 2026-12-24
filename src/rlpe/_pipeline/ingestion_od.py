from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


class IngestionOdMixin:
    if TYPE_CHECKING:
        _cancel_event: Any
        _enter_od_grobid_guard: Any
        _exit_od_grobid_guard: Any
        _grobid_in_progress: Any
        _grobid_lock: Any
        _od_abandoned_papers: Any
        _od_collect_figure_work: Any
        _od_dispatch_plate_work: Any
        _od_fallback_if_needed: Any
        _od_postprocess_results: Any
        _paper_content_flags: Any
        _paper_knowledge_graphs: Any
        _process_one_pdf_grobid: Any
        _set_paper_support_text: Any
        _update_paper_context: Any
        config: Any
        gemma_runtime: Any
        od_extractor: Any
        semantic_engine: Any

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
                        "timestamp": time.time(),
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
