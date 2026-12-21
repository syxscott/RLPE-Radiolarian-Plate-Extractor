from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")

from typing import Any

from ..semantic_engine import CaptionPair, PanelBox, PanelMatch
from ..types import CaptionRecord, FigureRegion, PaperMetadata


class SemanticMixin:


    def _apply_llm_per_panel_species_id(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Stage 4.5 (Phase 2026-08-17): per-panel LLM vision species ID.

        For each result row whose ``panel_path`` (Stage 3 crop) is
        present, fire one LLM vision call carrying the panel crop + the
        row's caption snippet + the same-page systematic-paleontology
        context. When LLM returns a parseable JSON with
        ``confidence >= llm_per_panel_min_conf``, overwrite the row's
        species (which currently came from regex matching) with LLM's
        answer. Otherwise the row's regex species stays.

        Pure additive - every backend failure path (no backend, no
        crop, parse fail, exception) falls through and the regex
        species survives. Per-figure and per-paper caps prevent cost
        runaway on big papers.

        See docs/specs/2026-08-17-llm-per-panel-pipeline-design.md.

        Audit 2026-09-01 (architectural P1 #9 - full sweep): this
        function fires ONE LLM call per panel (typically 200 calls per
        paper). Pre-fix, cancel was only at the top-of-pool loop, so a
        Cancel during this function kept the per-panel pool alive
        until each in-flight LLM call returned - up to 30 s *
        max_concurrent after the user clicked. Cancel check below
        short-circuits the function entry so the pool exits within
        ~100 ms of the click.
        """
        # Top-level cancel check (covers the case where every panel
        # would be skipped because Cancel arrived before we started).
        if self._cancel_event is not None and self._cancel_event.is_set():
            _compat.logger.info(
                "_apply_llm_per_panel_species_id: cancel_event already set on entry "
                "to %s; skipping %d panel calls",
                paper_id,
                len(results),
            )
            return results

        if not self.config.llm_per_panel_enabled:
            return results
        if self.semantic_engine is None or self.semantic_engine.backend is None:
            return results
        if not results:
            return results
        # 1. Build (row, crop_path, caption_for_panel, page_context) tuples.
        items: list[tuple[dict[str, Any], _compat.Path, str, str]] = []
        skipped_no_crop = 0
        missing_caption_pairs = 0
        missing_page_context = 0
        for r in results:
            # 2026-09-15 (Hernandez-Almeida FAIL): abundance charts /
            # diagrams / maps carry figure_type on their rows — they are
            # not specimen plates, so LLM species ID on their panels
            # fabricates taxa from chart labels ("A. setosa" → a real
            # wrong genus). Only plate-family rows qualify.
            _ft = (r.get("metadata") or {}).get("figure_type")
            if _ft and _ft not in ("plate", None):
                skipped_no_crop += 1
                continue
            crop_path = r.get("panel_path")
            if not crop_path:
                skipped_no_crop += 1
                continue
            crop = _compat.Path(crop_path)
            if not crop.is_file():
                skipped_no_crop += 1
                continue
            # CaptionPair has `labels: list[str]` (label tokens like ["1", "a"])
            # and `species` / `modifier` / `notes` / `raw_text` — no
            # `panel_id` / `text` fields. Match by checking if the row's
            # panel_id appears in the caption pair's labels list. Build
            # the caption snippet from species + modifier + notes.
            #
            # Note (Task 6 / 8): raw row dicts do NOT currently carry a
            # `caption_pairs` key — the upstream `match_panels()` step
            # consumes them but only the derived `caption_pairs_used` /
            # `caption_pairs_source` flags end up on MatchResult metadata.
            # For now we surface the miss-rate via logger.debug so we can
            # measure how often caption context is unavailable. Task 6/8
            # will wire production data through this path.
            caption_for_panel = ""
            row_caption_pairs = r.get("caption_pairs")
            if not row_caption_pairs:
                missing_caption_pairs += 1
            else:
                row_pid = r.get("panel_id")
                for cp in row_caption_pairs:
                    cp_labels = (
                        getattr(cp, "labels", None)
                        or (cp.get("labels") if isinstance(cp, dict) else None)
                        or []
                    )
                    # None-equality guard (Important #4): skip the
                    # ``in`` check when row_pid is None — ``None in [...]``
                    # would never be True for a list of strings, but we
                    # make the intent explicit.
                    if row_pid is not None and row_pid in cp_labels:
                        species = (
                            getattr(cp, "species", None)
                            or (cp.get("species") if isinstance(cp, dict) else None)
                            or ""
                        )
                        modifier = (
                            getattr(cp, "modifier", None)
                            or (cp.get("modifier") if isinstance(cp, dict) else None)
                            or ""
                        )
                        raw_text = (
                            getattr(cp, "raw_text", None)
                            or (cp.get("raw_text") if isinstance(cp, dict) else None)
                            or ""
                        )
                        # 2026-09-17 (v4 audit): `notes` are INTERNAL parser
                        # diagnostics ("regex_fallback_composite", …). They
                        # used to be concatenated into the per-panel prompt
                        # context, the LLM parroted them back as a species
                        # ("Archaeodictyomitra regex_fallback_composite"),
                        # and the genus-support gate passed because the
                        # string literally occurred in the context it was
                        # leaked into. Never feed notes to the model.
                        parts = [p for p in [species, modifier] if p]
                        caption_for_panel = " ".join(parts) if parts else raw_text
                        break
            # Eager truncation here matches spec pseudocode (cap at 1500
            # chars before downstream use); also bounds memory if many
            # rows share a large context.
            raw_page_context = r.get("page_context_snippet")
            if not raw_page_context:
                missing_page_context += 1
            page_context = (raw_page_context or "")[:1500]
            items.append((r, crop, caption_for_panel, page_context))
        if not items:
            if skipped_no_crop:
                _compat.logger.debug(
                    "Stage 4.5: skipped %d/%d rows (no panel_path or file missing) for paper=%s",
                    skipped_no_crop,
                    len(results),
                    paper_id,
                )
            else:
                _compat.logger.debug(
                    "Stage 4.5: processed all %d rows (no skips) for paper=%s",
                    len(results),
                    paper_id,
                )
            # Surface the missing-context rate even on the early-exit
            # path so telemetry is consistent.
            if missing_caption_pairs or missing_page_context:
                _compat.logger.debug(
                    "Stage 4.5: missing caption_pairs=%d/%d, page_context_snippet=%d/%d "
                    "(paper=%s) — production wiring deferred to Task 6/8",
                    missing_caption_pairs,
                    len(results),
                    missing_page_context,
                    len(results),
                    paper_id,
                )
            return results
        # Surface the missing-context rate for the non-empty-items path too
        # so partial-skip rates are visible in DEBUG logs.
        if missing_caption_pairs or missing_page_context:
            _compat.logger.debug(
                "Stage 4.5: built %d items, missing caption_pairs=%d/%d, "
                "page_context_snippet=%d/%d (paper=%s) — production wiring "
                "deferred to Task 6/8",
                len(items),
                missing_caption_pairs,
                len(results),
                missing_page_context,
                len(results),
                paper_id,
            )
        else:
            _compat.logger.debug(
                "Stage 4.5: built %d items, all rows had caption context (paper=%s)",
                len(items),
                paper_id,
            )

        # 2. Apply per-figure cap. Group by figure_id.
        per_fig_count: dict[str, int] = {}
        capped_items: list[tuple[dict[str, Any], _compat.Path, str, str]] = []
        for r, crop, cap, ctx in items:
            fid = r.get("figure_id", "__default__")
            if per_fig_count.get(fid, 0) >= self.config.llm_per_panel_max_per_figure:
                continue
            per_fig_count[fid] = per_fig_count.get(fid, 0) + 1
            capped_items.append((r, crop, cap, ctx))
        # Apply per-paper cap.
        capped_items = capped_items[: self.config.llm_per_panel_max_per_paper]

        # 3. Fan out via ThreadPoolExecutor + bounded concurrency.
        backend = self.semantic_engine.backend
        max_conc = 8
        try:
            # Prefer llm_max_concurrent if it's a positive int
            raw = self.config.extra.get("llm_max_concurrent", 8)
            if isinstance(raw, int) and raw > 0:
                max_conc = raw
        except Exception as exc:
            # Audit 2026-08-19 (M-1): config access used to swallow
            # every error. Log at debug so a misconfigured
            # ``llm_max_concurrent`` is at least visible in the
            # troubleshooting log.
            _compat.logger.debug("llm_max_concurrent read failed: %s", exc)
        executor = _compat.ThreadPoolExecutor(max_workers=max_conc)

        # Task 1.4 (2026-12-19): Stage 4.5 batch size. When > 1 the
        # per-panel ``infer_panel`` calls are grouped into chunks and served
        # by ONE multi-image ``identify_panels_batch`` request per chunk.
        try:
            _per_panel_batch_size = max(1, int(getattr(self.config, "llm_per_panel_batch_size", 1)))
        except (TypeError, ValueError):
            _per_panel_batch_size = 1

        def _stamp_and_gate(
            r: dict[str, Any],
            crop: _compat.Path,
            parsed: dict[str, Any],
            dt: float,
        ) -> None:
            """Stamp metadata + gate-overwrite species from a parsed dict.

            Shared by the per-panel worker and the batch path so both
            produce identical row state.
            """
            conf_raw = parsed.get("confidence")
            try:
                conf_val = float(conf_raw) if conf_raw is not None else 0.0
            except (TypeError, ValueError):
                conf_val = 0.0
            # NaN check (NaN != NaN): a garbage confidence must not pass
            # the threshold gate below.
            if conf_val != conf_val:
                conf_val = 0.0
            parsed["confidence"] = max(0.0, min(1.0, conf_val))
            md = r.setdefault("metadata", {})
            md["llm_per_panel"] = {
                "species": parsed.get("species"),
                "label": parsed.get("label"),
                "confidence": parsed["confidence"],
                "reasoning": parsed.get("reasoning"),
                "alternative": parsed.get("alternative"),
                "latency_sec": round(dt, 2),
                "fallback_used": False,
                "image_sha": _compat._sha256_file(crop),
            }
            if parsed["confidence"] >= self.config.llm_per_panel_min_conf:
                # 2026-09-12: validate the LLM's species like every other
                # writer — Stage 4.5 page-context prompts carry geological
                # prose that used to land in the species field verbatim.
                _pp_species = parsed.get("species")
                if _pp_species:
                    try:
                        from ..taxon import _is_valid_species as _ivs45

                        if not _ivs45(_pp_species):
                            _compat.logger.debug(
                                "Stage 4.5: LLM species rejected: %r",
                                _pp_species,
                            )
                            _pp_species = None
                    except Exception:
                        pass
                # NOTE: no genus-support gate here. Stage 4.5 is a VISION
                # path — the model reads the panel crop, so a genus printed
                # on the image need not appear in the caption/page text.
                if _pp_species:
                    r["species"] = _pp_species
                r["label"] = parsed.get("label") or r.get("label")
                # 2026-09-28 (F3): central sanitize fallback + source tag.
                _compat.sanitize_species_for_writer(r, source="vision")

        def _one(
            r: dict[str, Any],
            crop: _compat.Path,
            caption_for_panel: str,
            page_context: str,
        ) -> None:
            """Single-panel worker: call LLM, parse, gate-overwrite species.

            Stamps ``metadata.llm_per_panel`` with provenance on success.
            On any backend error / parse failure / exception, returns
            silently so the regex-matched species survives.
            """
            # 2026-12-14 (pipeline_a P2-7): the dispatch below fans this out
            # over up to ``llm_per_panel_max_per_paper`` (default 200) panels,
            # so the function-entry cancel check alone let a Cancel keep
            # issuing vision calls for minutes - the docstring promises exit
            # within ~100 ms. ``_run_plate`` already guards per item; this is
            # the same short-circuit.
            if self._cancel_event is not None and self._cancel_event.is_set():
                return
            try:
                with _compat.Image.open(crop) as img:
                    panel_img = img.convert("RGB")
                # `img` is closed after the with block, but `panel_img`
                # is the converted RGB copy (independent memory) so it's
                # safe to use after the context exits.
                prompt = (
                    f"[This panel]\n{caption_for_panel.strip()}\n\n"
                    f"[Same-page context]\n{page_context.strip()[:1500]}\n\n"
                    "Identify the radiolarian species in this single panel. "
                    "Output strict JSON: "
                    "{label, species, confidence, reasoning, alternative}."
                )
                t0 = _compat.time.monotonic()
                raw_resp = backend.infer_panel(
                    panel_image=panel_img,
                    caption_text=caption_for_panel,
                    ocr_labels=[r.get("panel_id", "")],
                    system_prompt=_compat._MATCH_PANEL_SYSTEM,
                    user_prompt=prompt,
                )
                dt = _compat.time.monotonic() - t0
                if not isinstance(raw_resp, dict) or raw_resp.get("fallback_used"):
                    return
                parsed = _compat._normalize_panel_dict(raw_resp)
                # Task 1.4: shared with the batch path so both the
                # per-panel worker and the batch path produce identical
                # row state.
                _stamp_and_gate(r, crop, parsed, dt)
            except Exception as exc:
                _compat.logger.warning(
                    "Stage 4.5 LLM per-panel failed for %s/%s: %s",
                    paper_id,
                    r.get("panel_id"),
                    exc,
                )

        def _batch_chunk(
            chunk: list[tuple[dict[str, Any], _compat.Path, str, str]],
        ) -> None:
            """Serve one chunk of items with a single batch request.

            On any failure (exception, wrong-length response) the whole
            chunk falls back to the per-panel worker so no panel is lost.
            """
            if self._cancel_event is not None and self._cancel_event.is_set():
                for _item in chunk:
                    _one(*_item)
                return
            try:
                _images: list[_compat.Image.Image] = []
                _prompts: list[str] = []
                for _r, _crop, _cap, _ctx in chunk:
                    with _compat.Image.open(_crop) as _im:
                        _images.append(_im.convert("RGB"))
                    _prompts.append(
                        f"[This panel]\n{_cap.strip()}\n\n"
                        f"[Same-page context]\n{_ctx.strip()[:1500]}\n\n"
                        "Identify the radiolarian species in this panel. "
                        "Output strict JSON: "
                        "{label, species, confidence, reasoning, alternative}."
                    )
                _t0 = _compat.time.monotonic()
                _out = self.semantic_engine.identify_panels_batch(
                    _images,
                    _prompts,
                    caption_texts=[_cap for _, _, _cap, _ in chunk],
                    ocr_labels=[[str(_r.get("panel_id", ""))] for _r, _, _, _ in chunk],
                )
                _dt = _compat.time.monotonic() - _t0
                if not isinstance(_out, list) or len(_out) != len(chunk):
                    raise ValueError(
                        "identify_panels_batch returned "
                        f"{len(_out) if isinstance(_out, list) else 'non-list'} "
                        f"entries for {len(chunk)} panels"
                    )
            except Exception:
                _compat.logger.exception("Stage 4.5 batch failed; falling back to per-panel for this chunk")
                for _item in chunk:
                    _one(*_item)
                return
            _served = 0
            for (_r, _crop, _cap, _ctx), _parsed in zip(chunk, _out):
                if not isinstance(_parsed, dict) or not _parsed:
                    continue
                if _parsed.pop("_batch_request", False):
                    _served += 1
                _stamp_and_gate(_r, _crop, _parsed, _dt)
            # Review fix 2026-12-19: count only batch-served panels; per-panel
            # fallbacks must not report calls saved.
            if _served:
                self._bump_batch_telemetry(groups=1, saved=max(0, _served - 1))

        if _per_panel_batch_size > 1:
            # The per-panel executor is unused in batch mode; release it
            # before the batch loop so no idle worker pool lingers.
            executor.shutdown(wait=True)
            for _start in range(0, len(capped_items), _per_panel_batch_size):
                _pp_chunk = capped_items[_start : _start + _per_panel_batch_size]
                _batch_chunk(_pp_chunk)
        else:
            try:
                list(executor.map(lambda t: _one(*t), capped_items))
            finally:
                executor.shutdown(wait=True)
        return results


    def _attach_stage4_5_context(
        self,
        rows: list[dict[str, Any]],
        *,
        caption_pairs: list[Any] | None,
        grobid_sections: list[dict[str, Any]] | None,
        figure_page_index: int | None,
    ) -> None:
        """Stage 4.5 plumbing (2026-08-17 follow-on).

        The per-panel LLM species-ID method
        (``_apply_llm_per_panel_species_id``) reads two pieces of context
        directly off each row dict:

          * ``r["caption_pairs"]``        -- a list of dicts (serialised
            ``CaptionPair``) that the worker filters by ``panel_id`` to
            pick the panel-specific caption snippet. Pre-fix the upstream
            ``match_panels()`` step CONSUMED the pairs to build a
            label->species lookup but only stamped the derived
            ``caption_pairs_used`` flag on ``MatchResult.metadata`` -- the
            raw list was never propagated onto the row.

          * ``r["page_context_snippet"]`` -- a ~1500-char slice of the
            same-page body text (systematic-paleontology description).
            The Stage 4.5 worker already truncates to 1500 chars in the
            prompt builder, so we just need to attach SOMETHING anchored
            to the figure's page. Pre-fix this key was never set so
            every LLM call arrived with an empty context block and the
            model returned uniformly low confidence (0/67 high-conf
            overwrites in the Task 8 smoke).

        The helper MUTATES ``rows`` in place (Stage 4.5 already expects
        the dict shape) and is a no-op when either:
          * ``rows`` is empty (the figure produced no panels), or
          * both inputs are empty (LLM disabled, no body text, etc.).

        We do NOT filter the caption pairs by panel_id at this layer --
        the Stage 4.5 worker does the per-row label match in
        ``_apply_llm_per_panel_species_id``, and pushing the filter
        upstream would force every call site to know about the
        panel-id labelling rules.
        """
        if not rows:
            return
        # Serialise the CaptionPair dataclass to plain dicts. The Stage
        # 4.5 worker accepts either shape (it uses ``getattr(cp, ...)``
        # or ``cp.get(...)`` interchangeably) so this is a safe
        # normalisation. Defensive: ``CaptionPair.to_dict`` returns
        # ``asdict(...)`` which is a deep copy, so the caller's list
        # is not mutated.
        serialised_pairs: list[dict[str, Any]] = []
        for cp in caption_pairs or []:
            if cp is None:
                continue
            if hasattr(cp, "to_dict"):
                try:
                    serialised_pairs.append(cp.to_dict())
                    continue
                except Exception:
                    pass
            if isinstance(cp, dict):
                serialised_pairs.append(dict(cp))
        # Build a per-page body-text lookup from the paper's fulltext
        # sections. ``od_result.fulltext_sections`` and
        # ``grobid_result.fulltext_sections`` are both
        # ``list[dict[str, str]]`` with keys ``page_index`` and
        # ``text``; we use a defensive ``get`` so any odd shape is
        # silently skipped rather than raising.
        page_text_lookup: dict[int, str] = {}
        for sec in grobid_sections or []:
            if not isinstance(sec, dict):
                continue
            page_idx = sec.get("page_index")
            text = sec.get("text", "")
            if page_idx is None or not text:
                continue
            try:
                page_text_lookup[int(page_idx)] = text
            except (TypeError, ValueError):
                continue
        # Pick the same-page text when available; fall back to ±1 / ±2
        # windows (the figure may sit on a caption-only page with the
        # actual systematic-paleontology description on the next page),
        # and finally to the full paper blob. The truncation to 1500
        # chars is duplicated in the Stage 4.5 prompt builder (defense
        # in depth) but doing it here too keeps the per-row payload
        # small.
        page_context = ""
        if page_text_lookup:
            chosen = ""
            if figure_page_index is not None:
                for off in (0, -1, 1, -2, 2):
                    cand = page_text_lookup.get(int(figure_page_index) + off)
                    if cand:
                        chosen = cand
                        break
            if not chosen:
                # 2026-09-12 (geology-leak fix): do NOT fall back to the
                # entire paper body. The full blob carries geological-
                # setting prose ("Clay", "Bodrak section") which the
                # Stage 4.5 prompt then presented as panel context — the
                # LLM answered with locality names as species. Nearby
                # pages only; no nearby text → no context (the row keeps
                # its caption_pairs signal, which is the reliable one).
                chosen = ""
            page_context = chosen[:1500]
        # Stamp the new keys on every row. We always overwrite
        # ``caption_pairs`` / ``page_context_snippet`` because the
        # Stage 4.5 worker checks ``r.get(...)`` and a stale value
        # from a prior round would otherwise leak into the new
        # prompt. The fix's correctness depends on these reflecting
        # the figure we just processed.
        for r in rows:
            r["caption_pairs"] = serialised_pairs
            r["page_context_snippet"] = page_context


    # -----------------------------------------------------------------------
    # Audit 2026-08-02 — Stage 6 morphology enrichment (opt-in)
    # -----------------------------------------------------------------------
    def _apply_morphology_enrichment(
        self,
        rows: list[dict[str, Any]],
        paper_id: str,
        fulltext_sections: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Apply LLM morphology extraction to rows.

        For each unique (paper_id, normalised_species) pair, picks a
        source-text excerpt and asks ``SemanticEngine.infer_morphology`` to
        produce a MorphologyRecord. The records are written to
        ``self._paper_morphologies[paper_id]`` (NOT into ``rows``) so
        downstream exporters can pull them via
        ``converters.run_output_from_provenance(..., paper_morphologies=...)``.

        Parameters
        ----------
        rows : list[dict[str, Any]]
            Output rows from the per-figure loop. Used only to derive
            the per-paper species list and to fall back to caption
            text when the body-text locator finds nothing. NEVER
            modified.
        paper_id : str
            Stable paper id; namespaces the morphology_id so two
            papers with the same species don't collide.
        fulltext_sections : list[dict] | None
            Sections from GROBID or OpenDataLoader. Shape:
            ``[{"section_id": str, "title": str, "section_type": str, "text": str}, ...]``.
            ``None`` skips body morphology (caption-only path).

        Returns
        -------
        rows unchanged. The morphology records are stored in
        ``self._paper_morphologies[paper_id]``.

        Notes
        -----
        * Fail-open: any error → log + skip, never modify existing
          species / panel fields.
        * Per-paper dedup: each unique (paper_id, normalised_species)
          called at most once. The cap is
          ``config.llm_morphology_max_species_per_paper`` (default 100).
        * Privacy: if ``data_outbound_policy == "api_redacted"`` we
          skip body morphology (only caption morphology fires). If
          ``"local_only"`` we skip LLM morphology entirely (no API
          calls reach the cloud).
        """
        # Gate: opt-in + backend present.
        if not self.config.llm_stage_6:
            return rows
        if self.semantic_engine is None:
            # Audit 2026-09-05 (tier3-D5): surface the misconfig as a
            # run-level warning. Previously a bare debug log — an
            # operator passing ``--llm-stage-6`` without an LLM engine
            # (e.g. without ``llm_enhanced_mode``) saw zero output with
            # no trace anywhere.
            from ..utils import record_warning

            record_warning(
                "llm_stage6_no_engine",
                "llm_stage_6 is enabled but no LLM engine was built "
                "(requires llm_enhanced_mode=True and a usable LLM "
                "backend); morphology extraction produced nothing this "
                "run",
                paper_id=paper_id,
            )
            _compat.logger.debug(
                "_apply_morphology_enrichment: no LLM engine; skipping paper=%s",
                paper_id,
            )
            return rows
        # Audit 2026-09-04 (BLOCKER-#2 consistency fix): default aligned
        # with AnthropicCompatBackend's ``api_redacted`` dataclass default —
        # this read used the stale ``api_full`` default, silently
        # sending body morphology to the cloud when the operator never
        # chose a policy.
        # 2026-12-14 (P2-10): resolved by the same helper the API uses for the
        # job manifest, so the value recorded as provenance and the value
        # enforced here cannot disagree.
        policy = _compat.data_outbound_policy_of(self.config)
        if policy == "local_only":
            _compat.logger.info(
                "_apply_morphology_enrichment: data_outbound_policy=local_only; "
                "skipping LLM morphology for paper=%s",
                paper_id,
            )
            return rows
        body_allowed = policy != "api_redacted"
        if not body_allowed:
            _compat.logger.info(
                "_apply_morphology_enrichment: data_outbound_policy=api_redacted; "
                "caption-only morphology for paper=%s",
                paper_id,
            )

        # 1. Build per-species dedup set. Prefer the verbatim species
        #    from the row; normalise via the same helper the exporters
        #    use so dedup is stable across re-runs.
        from ..converters import _normalise_species_name, _stable_id

        species_counts: dict[str, int] = {}
        species_caption: dict[str, str] = {}
        for r in rows:
            sp = r.get("species")
            norm = _normalise_species_name(sp)
            if not norm:
                continue
            species_counts[norm] = species_counts.get(norm, 0) + 1
            # Keep the first non-empty caption we see for fallback.
            if norm not in species_caption:
                cap = (
                    r.get("caption_snippet")
                    or (r.get("metadata") or {}).get("caption_text")
                    or (r.get("metadata") or {}).get("caption")
                    or ""
                )
                if cap:
                    species_caption[norm] = cap

        # 2. Cap at llm_morphology_max_species_per_paper.
        cap = int(self.config.llm_morphology_max_species_per_paper)
        ordered_species = sorted(
            species_counts.keys(),
            key=lambda s: (-species_counts[s], s),
        )[:cap]

        records: list[dict[str, Any]] = []
        # Lazy import to keep the per-paper fast path cheap.
        from ..morphology_locator import locate_morphology_context
        from ..schema_models import MorphologyRecord

        max_ctx = int(self.config.llm_morphology_max_context_chars)
        min_caption = int(self.config.llm_morphology_min_caption_chars)

        for species in ordered_species:
            taxon_id = _stable_id("taxon", species)
            morphology_id = _stable_id("morph", paper_id, species)
            ctx_text: str | None = None
            section_id: str | None = None
            section_title: str | None = None
            evidence: str | None = None
            used_source: str = "body_text"
            # Try body-text first (richer context).
            if body_allowed and fulltext_sections:
                try:
                    located = locate_morphology_context(
                        species,
                        fulltext_sections,
                        max_chars=max_ctx,
                    )
                except Exception as exc:
                    _compat.logger.warning(
                        "morphology_locator failed for paper=%s species=%s: %s",
                        paper_id,
                        species,
                        exc,
                    )
                    located = None
                if located:
                    ctx_text = located.get("source_text")
                    section_id = located.get("section_id") or None
                    section_title = located.get("section_title") or None
                    evidence = located.get("evidence_span") or None
                    used_source = "body_text"
            # Fall back to caption if no body anchor.
            if not ctx_text:
                cap_text = species_caption.get(species, "") or ""
                if len(cap_text) >= min_caption:
                    ctx_text = cap_text[:max_ctx]
                    used_source = "caption"
            if not ctx_text:
                # Nothing to send to LLM — skip silently. The pipeline
                # would otherwise be paying for an empty prompt.
                continue
            # 3. Call LLM (fail-open: any backend error → skip).
            try:
                parsed = self.semantic_engine.infer_morphology(
                    species_name=species,
                    source_text=ctx_text,
                    source=used_source,
                    paper_id=paper_id,
                    max_chars=max_ctx,
                )
            except Exception as exc:
                _compat.logger.warning(
                    "_apply_morphology_enrichment: LLM call failed for paper=%s species=%s: %s",
                    paper_id,
                    species,
                    exc,
                )
                continue
            if not parsed:
                continue
            # 4. Build the MorphologyRecord. Use the schema so an
            #    unknown field is rejected (extra="forbid"); this
            #    protects downstream consumers from typos in the
            #    LLM output.
            record_payload: dict[str, Any] = {
                "morphology_id": morphology_id,
                "taxon_id": taxon_id,
                "paper_id": paper_id,
                "source": used_source,
                "section_id": section_id,
                "section_title": section_title,
                "evidence_text": evidence,
                "confidence": float(parsed.get("confidence", 0.0) or 0.0),
            }
            for field_name in (
                "test_shape",
                "test_length_um_min",
                "test_length_um_max",
                "test_width_um_min",
                "test_width_um_max",
                "num_segments",
                "cephalis_shape",
                "thorax_shape",
                "abdomen_shape",
                "pore_pattern",
                "pore_diameter_um_min",
                "pore_diameter_um_max",
                "spines_present",
                "spine_count",
                "apertural_structure",
            ):
                if field_name in parsed:
                    record_payload[field_name] = parsed[field_name]
            feats = parsed.get("diagnostic_features") or []
            if isinstance(feats, list):
                record_payload["diagnostic_features"] = [str(x) for x in feats if str(x).strip()]
            try:
                rec = MorphologyRecord.model_validate(record_payload)
            except Exception as exc:
                _compat.logger.warning(
                    "_apply_morphology_enrichment: dropping malformed "
                    "MorphologyRecord (paper=%s species=%s): %s",
                    paper_id,
                    species,
                    exc,
                )
                continue
            records.append(rec.model_dump())
            # 5. Stamp morphology_ids on the row's metadata so the
            #    per-row fallback in
            #    ``converters.taxon_records_from_matches`` picks it up
            #    even when ``run_output_from_provenance`` is called
            #    without ``paper_morphologies``.
            for r in rows:
                if _normalise_species_name(r.get("species")) == species:
                    md = r.setdefault("metadata", {})
                    mid_list = list(md.get("morphology_ids") or [])
                    if morphology_id not in mid_list:
                        mid_list.append(morphology_id)
                    md["morphology_ids"] = mid_list
                    r["metadata"] = md
        if records:
            self._paper_morphologies[paper_id] = records
            _compat.logger.info(
                "_apply_morphology_enrichment: %d MorphologyRecord(s) for paper=%s",
                len(records),
                paper_id,
            )
        return rows


    # -----------------------------------------------------------------------
    # Phase 65 Plan A.4 — cross-figure linker (plate → strat/litholog/map)
    # -----------------------------------------------------------------------
    def _apply_cross_figure_linker(
        self,
        rows: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Run the 3-strategy cross-figure linker on a paper's rows.

        Phase 65 Plan A.4. Strategy 1 (sample-ID direct match) and
        Strategy 2 (locality share) are pure-Python and always run.
        Strategy 3 (LLM inference) only runs when ``self.semantic_engine`` is
        present — typical smoke / unit tests use ``FakeM3Backend`` so
        the LLM path is exercised without HTTP traffic.

        For each panel row we:
          1. Build the panel-facing view (MatchResult-like dict).
          2. Build the paper-figure index from rows whose figure_type is
             strat_column / litholog_column / paleogeographic_map /
             range_chart. These rows already carry ``geology_links``
             from ``_apply_geo_vision``.
          3. Call ``link_species_to_geology`` to get one ``LinkResult``
             per panel.
          4. Append the new link as a ``geology_links`` entry tagged
             with ``coord_source = "cross_figure_linker:<source>"``
             (the four-valued tag ``sample_match`` / ``locality_match`` /
             ``llm_inference`` / ``unlinked`` lets the export layer and
             the GUI Results tab distinguish the four cases without
             adding a new schema field).

        The function mutates and returns ``rows`` so the caller's
        variable is updated in place; downstream stages see the
        appended links.
        """
        # Lazy import: the linker module pulls in only stdlib + our own
        # sample_id_extractor, so it's cheap, but deferring keeps the
        # import cost off the cold-start path when the linker is off.
        from ..cross_figure_linker import link_species_to_geology

        # Split rows by figure_type. Plates are what we LINK FROM; the
        # rest are the index source.
        plate_rows: list[dict[str, Any]] = []
        paper_figures: list[dict[str, Any]] = []
        for row in rows:
            md = row.get("metadata") or {}
            ftype = str(md.get("figure_type") or row.get("figure_type") or "").lower()
            if ftype in (
                "strat_column",
                "stratigraphic_column",
                "litholog_column",
                "litholog",
                "paleogeographic_map",
                "map",
                "range_chart",
            ):
                paper_figures.append(row)
            elif ftype in ("plate", "") or ftype.startswith("plate"):
                plate_rows.append(row)
            else:
                # Schematic / diagram / etc. are not plates either;
                # leave them alone for now (could link them later).
                pass

        if not plate_rows:
            return rows

        # Build the figure-index view. We pull fields from each row's
        # metadata + the row itself. The linker's figure-shape helpers
        # accept any dict-like, so we feed it a normalised view.
        figure_views: list[dict[str, Any]] = []
        for row in paper_figures:
            md = row.get("metadata") or {}
            # If the row has extracted geology_links, surface the top
            # entry's formation/age/locality so the linker can use them
            # as fallback evidence if the caption alone is empty.
            gl = md.get("geology_links") or []
            formation = None
            age = None
            locality = None
            if gl and isinstance(gl[0], dict):
                formation = gl[0].get("formation")
                age = gl[0].get("age") or gl[0].get("chronostratigraphy")
                locality = gl[0].get("locality")
            figure_views.append(
                {
                    "figure_id": row.get("figure_id") or md.get("figure_id") or "",
                    "paper_id": paper_id,
                    "figure_type": str(md.get("figure_type") or row.get("figure_type") or ""),
                    "caption": md.get("caption_text") or md.get("caption") or "",
                    "formation": formation,
                    "age": age,
                    "locality": locality,
                    # Audit 2026-09-05 (tier3-B4): row-level image path so
                    # ``link_visual_coordinates`` can load the real anchor
                    # figure image (previously it received None and the
                    # LLM visual channel could never fire).
                    "image_path": row.get("panel_path") or md.get("figure_image_path"),
                    # Audit 2026-08-16 (A3): stamp figure_number so
                    # ``_extract_figure_number`` in cross_figure_linker
                    # uses Step 1 (figure_number field) instead of
                    # Step 2 (regex on figure_id). Without this, the
                    # linker extracts "03" from ``..._pl03`` but
                    # ``parse_cross_refs`` returns target_figure_num
                    # "3" — string equality fails and Strategy 4
                    # never fires on production papers.
                    "figure_number": (
                        str(md.get("figure_number") or row.get("figure_number") or "").strip()
                    ),
                }
            )

        # Build panel views. The linker accepts MatchResult-shaped dicts.
        panel_views: list[dict[str, Any]] = []
        for row in plate_rows:
            md = row.get("metadata") or {}
            panel_views.append(
                {
                    "paper_id": paper_id,
                    "figure_id": row.get("figure_id") or md.get("figure_id") or "",
                    "panel_id": row.get("panel_id") or row.get("canonical_panel_id"),
                    "species": row.get("species"),
                    "caption_snippet": (
                        row.get("caption_snippet")
                        or md.get("caption_snippet")
                        or md.get("caption")
                        or ""
                    ),
                    "metadata": md,
                }
            )

        # Run the linker.
        results = link_species_to_geology(
            panels=panel_views,
            paper_figures=figure_views,
            semantic_engine=getattr(self, "semantic_engine", None),
        )

        # Map (figure_id, panel_id) -> LinkResult for quick lookup.
        # Audit fix 2026-07-24 (Agent B M5): key by tuple, not just
        # panel_id. Two plates in the same paper can both carry
        # panel "5" or "1" (Bandini 2011 pl07/pl09 share label
        # "1" through "27"); using panel_id alone caused the
        # second plate's panel to overwrite the first's entry in
        # this dict, so the wrong LinkResult (from the wrong
        # figure) was attached downstream.
        by_panel_id: dict[tuple[str, str], Any] = {}
        for pv, lr in zip(panel_views, results):
            pid = pv.get("panel_id") or ""
            fid = pv.get("figure_id") or ""
            if pid:
                by_panel_id[(fid, pid)] = lr

        # Append each LinkResult as a geology_links entry on the row.
        for row in plate_rows:
            md = row.setdefault("metadata", {})
            pid = row.get("panel_id") or row.get("canonical_panel_id") or ""
            fid = row.get("figure_id") or md.get("figure_id") or ""
            lr = by_panel_id.get((fid, pid))
            if lr is None:
                continue
            # Audit 2026-09-05 (tier3-B3): noise + idempotency guards.
            # (a) An "unlinked" result (no strategy matched) used to
            #     append a junk geology_links entry
            #     ``{confidence: 0.0, evidence_text: "no strategy
            #     matched"}`` to every panel AND overwrite any
            #     link_source an earlier linker pass had stamped; the
            #     junk then leaked into run_output.geology_contexts.
            #     Skip unlinked results entirely.
            # (b) If a real link_source is already present (e.g. the
            #     GROBID path ran the linker pre-finalize), don't
            #     re-link — makes the linker idempotent against double
            #     invocation.
            prev_source = md.get("link_source")
            if prev_source and prev_source != "unlinked":
                continue
            if lr.source == "unlinked":
                continue
            existing = list(md.get("geology_links") or [])
            existing.append(
                {
                    "age": lr.age,
                    "formation": lr.formation,
                    "locality": lr.locality,
                    "confidence": lr.confidence,
                    "evidence_text": lr.evidence,
                    "section_type": "cross_figure_link",
                    "coord_source": f"cross_figure_linker:{lr.source}",
                    # Audit fix 2026-07-24 (Agent B H3): propagate
                    # LinkResult.figure_id so downstream consumers
                    # (Darwin Core archives, GBIF/PBDB audits, the
                    # GUI's "Link source" badge) can trace each link
                    # back to the figure that produced it. Without
                    # this, a geologist auditing the output cannot
                    # tell whether a panel's age came from Figure 3
                    # (strat column) or Figure 7 (paleogeographic
                    # map), making reproduction impossible.
                    "figure_id": lr.figure_id,
                    "link_source": lr.source,
                }
            )
            md["geology_links"] = existing
            # Surface a per-row "link_source" tag so the GUI can
            # badge Strategy 1/2/3/unlinked without parsing the
            # geology_links list.
            md["link_source"] = lr.source
            md["link_confidence"] = float(lr.confidence)
            md["link_figure_id"] = lr.figure_id
            # Also flag for review when LLM was the source and the
            # confidence is at the low end of the band — operators
            # typically want to spot-check these.
            if lr.source == "llm_inference" and lr.confidence < 0.4:
                md.setdefault("needs_review", True)
                reasons = list(md.get("review_reasons") or [])
                if "cross_figure_linker_low_confidence" not in reasons:
                    reasons.append("cross_figure_linker_low_confidence")
                md["review_reasons"] = reasons
            row["metadata"] = md

        # Phase 66 Plan C.4: VISION-coordinate cross-reference linking.
        # Fires for panels whose Phase A Strategy-1 (sample_match) didn't
        # reach confidence 1.0 AND the paper has BOTH a plate figure
        # AND a strat column / paleogeographic-map. The visual links
        # are stored on the row's ``metadata.cross_figure_visual_links``
        # field (Phase C.2 schema). They DON'T replace the Phase A
        # geology_links — they're a precision refinement that the GUI
        # / export layer surfaces when present.
        try:
            from ..cross_figure_linker import link_visual_coordinates

            # The trigger function looks at the FULL set of paper
            # figures (plate + strat + map) to confirm the paper has
            # both kinds. ``figure_views`` only has the strat/map side
            # so we supplement with the plate figures extracted above.
            all_figure_views = list(figure_views)
            for prow in plate_rows:
                pmd = prow.get("metadata") or {}
                all_figure_views.append(
                    {
                        "figure_id": prow.get("figure_id") or pmd.get("figure_id") or "",
                        "paper_id": paper_id,
                        "figure_type": str(pmd.get("figure_type") or "plate"),
                        "caption": pmd.get("caption") or pmd.get("caption_text") or "",
                        # Audit 2026-09-05 (tier3-B4): prefer the full
                        # figure image over an individual panel crop.
                        "image_path": pmd.get("figure_image_path") or prow.get("panel_path"),
                    }
                )

            visual_per_panel = link_visual_coordinates(
                panels=panel_views,
                paper_figures=all_figure_views,
                semantic_engine=getattr(self, "semantic_engine", None),
            )
            # P2-8 fix: guard against link_visual_coordinates returning fewer
            # results than panel_views (zip would silently drop trailing panels).
            if len(visual_per_panel) < len(panel_views):
                _compat.logger.warning(
                    "visual linker returned %d < %d panels — some panels may lack visual links",
                    len(visual_per_panel),
                    len(panel_views),
                )
            for pv, links in zip(panel_views, visual_per_panel):
                pid = pv.get("panel_id") or ""
                fid = pv.get("figure_id") or ""
                if not pid or not links:
                    continue
                # Audit 2026-07-26 M8: match on (figure_id, panel_id)
                # composite key - two plates in the same paper can share
                # panel labels (Bandini 2011 pl07/pl09 both have 1-27);
                # matching on panel_id alone writes cross-plate links to
                # the wrong row. Mirrors the P1-2 fix at line ~2237.
                for row in plate_rows:
                    row_pid = row.get("panel_id") or row.get("canonical_panel_id") or ""
                    row_fid = (
                        row.get("figure_id") or (row.get("metadata") or {}).get("figure_id") or ""
                    )
                    if row_pid == pid and row_fid == fid:
                        md = row.setdefault("metadata", {})
                        existing = list(md.get("cross_figure_visual_links") or [])
                        existing.extend(links)
                        md["cross_figure_visual_links"] = existing
                        row["metadata"] = md
                        break
        except Exception as exc:  # pragma: no cover - defensive
            _compat.logger.warning(
                "visual coordinate linker failed for paper=%s: %s",
                paper_id,
                exc,
            )

        # Audit 2026-08-16 (fill-gaps): stamp the raw parse_cross_refs
        # result on every plate row's metadata so the
        # export.flatten_for_csv path (which lifts metadata.cross_refs
        # to a top-level column) sees the data. The linker chain above
        # already CONSUMED the parse result via Strategy 4, but the
        # raw list of CrossRefs is also useful as audit evidence and
        # downstream tooling (e.g. CLI export, GUI triage).
        try:
            from ..cross_refs import parse_cross_refs

            for row in plate_rows:
                md = row.setdefault("metadata", {})
                if md.get("cross_refs"):
                    continue  # already populated
                cap = (
                    md.get("caption") or md.get("caption_text") or row.get("caption_snippet") or ""
                )
                fig_id = row.get("figure_id") or md.get("figure_id") or ""
                refs = parse_cross_refs(cap, current_fig_id=fig_id)
                if refs:
                    md["cross_refs"] = [r.to_dict() for r in refs]
                    row["metadata"] = md
        except Exception as exc:  # pragma: no cover - defensive
            _compat.logger.debug(
                "cross_refs stamping failed for paper=%s: %s",
                paper_id,
                exc,
            )

        return rows


    def _llm_first_extract(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: CaptionRecord,
        region_img: Any,
        region: FigureRegion,
        figure_index: int,
        paper_metadata: PaperMetadata | None = None,
    ) -> list[dict[str, Any]] | None:
        """Try LLM-first extraction. Returns MatchResult list on success, None on failure.

        On success, the caller should use these results directly and skip
        the classical segmentation→OCR→matching pipeline.
        """
        # 2026-09-11 (LLM-first revival): ``self.gemma_runtime`` is a
        # bare ``GemmaRuntime`` dataclass that has NEVER carried an
        # ``infer_panel`` method — the previous call raised
        # AttributeError on every invocation and the except below
        # swallowed it at DEBUG level, silently reducing the entire
        # LLM-first path to dead code. Delegate through
        # ``.backend.infer_panel`` exactly like
        # ``gemma_postprocess.gemma_match_panel`` does. A runtime-shaped
        # object that itself carries ``infer_panel`` (legacy test/caller
        # shape) is accepted via duck typing.
        backend = getattr(self.gemma_runtime, "backend", None)
        if backend is None and hasattr(self.gemma_runtime, "infer_panel"):
            backend = self.gemma_runtime
        if backend is None:
            return None

        caption_text = caption.caption or ""
        # Phase 55 audit BUG-FIX: previously the LLM-first path returned
        # None immediately for placeholder captions (e.g. "Auto-generated
        # figure for page X"), skipping the LLM call entirely. This
        # silently dropped papers whose GROBID/OD caption extraction
        # failed and fell back to visual-only mode — the LLM was never
        # given a chance to identify species from image morphology.
        #
        # The LLM system prompt already handles placeholder captions
        # correctly: it tries to identify species from image morphology
        # when the caption doesn't mention species. We must let the LLM
        # see the image even with placeholder captions. The only early
        # return is when the image itself cannot be loaded.
        try:
            from PIL import Image as _PILImage

            if hasattr(region_img, "shape"):
                _rgb = _compat.cv2.cvtColor(region_img, _compat.cv2.COLOR_BGR2RGB)
                plate_pil = _PILImage.fromarray(_rgb)
            else:
                with _PILImage.open(str(region_img)) as _im:
                    plate_pil = _im.convert("RGB")
        except Exception as exc:
            _compat.logger.warning("LLM-first image load failed for %s/%s: %s", paper_id, figure_id, exc)
            return None

        # Phase 61 Plan 4 (Bug 4.1): token-aware caption truncation.
        # Previous behaviour hard-truncated at 2000 chars; Bandini 2011
        # pl09 (≈3500 chars) lost the tail species. The helper returns a
        # ``(text, mode)`` tuple so we can stamp the truncation mode in
        # metadata (debug / eval visibility) without re-parsing the
        # prompt afterwards. The cap is 4000 tokens when a tokenizer is
        # available, else 4000 chars as a safe fallback.
        try:
            from .._llm_caption import _truncate_caption_for_llm
        except Exception:  # pragma: no cover - helper is in our package
            _truncate_caption_for_llm = None  # type: ignore[assignment]
        tokenizer = getattr(backend, "tokenizer", None)
        truncation_mode = "char_fallback"
        if _truncate_caption_for_llm is not None:
            try:
                truncated_caption, truncation_mode = _truncate_caption_for_llm(
                    caption_text, tokenizer=tokenizer
                )
            except Exception:
                truncated_caption = caption_text
                truncation_mode = "error"
        else:  # pragma: no cover - defensive
            truncated_caption = (caption_text or "")[:4000]
            truncation_mode = "char_fallback"
        user_prompt = (
            f"Paper: {paper_id}\n"
            f"Figure: {figure_id}\n"
            f"Caption:\n{truncated_caption}\n\n"
            f"Identify all specimen panels in this plate. Return JSON."
        )

        try:
            result = backend.infer_panel(
                panel_image=plate_pil,
                caption_text=caption_text,
                ocr_labels=[],
                system_prompt=self._LLM_FIRST_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            _compat.logger.debug("LLM-first extraction failed: %s", exc)
            return None

        # Audit 2026-09-01 BL-2: ``infer_panel`` may return ``None`` when
        # the backend's HTTP transport is mid-disconnect (no exception,
        # just a None sentinel). The previous code fell straight into
        # ``result.get(...)`` and AttributeError'd the whole figure
        # processing — every panel of the affected plate silently failed.
        # Guard the None case explicitly and record a debug breadcrumb
        # so the live eval-trace can distinguish "transport hiccup" from
        # "model said no".
        if result is None:
            _compat.logger.debug("LLM-first returned None (transport hiccup?)")
            return None

        if result.get("fallback_used") or result.get("error"):
            _compat.logger.debug("LLM-first returned fallback/error, skipping")
            return None

        # Parse the LLM response. The result may contain a "panels" key
        # directly, or the raw JSON may be in result["raw_text"].
        # audit 2026-07-31: the backend ALREADY parsed the model JSON
        # (via parse_json_from_text, tolerant of preambles) — the raw
        # text is only a fallback. The previous code re-parsed raw_text
        # with strict json.loads: when the model emitted a preamble
        # ("Here are the panels: {...}") the backend had succeeded but
        # this strict re-parse failed and the PAID result was silently
        # discarded. Consumption order is now: backend-parsed panels →
        # backend-parsed single panel → robust _safe_json_loads on the
        # raw text.
        #
        # Audit 2026-09-01 (live end-to-end Bandini_2011 test): when the
        # LLM returns a top-level JSON array, ``parse_json_from_text``
        # now sets ``_is_multi_panel=True`` and emits the parsed panels
        # under ``result["panels"]`` (single-element dict wrapping —
        # NOT the loose "panels" key the user might expect). Check
        # that flag first so we use the structured multi-panel payload
        # without falling through to the per-panel single-panel branch
        # below (which would collapse the array back to one row and
        # silently drop every Fig. 2, Fig. 3, ... species).
        if result.get("_is_multi_panel") and isinstance(result.get("panels"), list):
            panels_data = result["panels"]
        else:
            panels_data = result.get("panels") or result.get("answer")
        if panels_data is None:
            # The backend may have parsed a SINGLE panel dict (the
            # model ignored the "output an array" instruction).
            if isinstance(result, dict) and "label" in result:
                panels_data = [result]
        if panels_data is None:
            raw = result.get("raw_text", "")
            if not raw:
                return None
            try:
                from ..semantic_engine import _safe_json_loads

                parsed = _safe_json_loads(raw)
                if isinstance(parsed, dict):
                    panels_data = parsed.get("panels") or parsed.get("answer") or [parsed]
                else:
                    panels_data = parsed
            except Exception:
                return None

        if not isinstance(panels_data, list) or len(panels_data) == 0:
            return None

        # Quality gate: accept 1-panel results only when the LLM is
        # confident. Many real plates are a single SEM micrograph with
        # one specimen; the previous "< 2 → reject" rule silently
        # dropped those and forced the (error-prone) classical path.
        # We still reject a lone panel that the LLM itself rated low.
        if len(panels_data) < 2:
            lone_conf = 0.0
            try:
                lone_conf = float(panels_data[0].get("confidence", 0.0))
            except (TypeError, ValueError, IndexError):
                lone_conf = 0.0
            if lone_conf < self._LLM_FIRST_SINGLE_PANEL_MIN_CONF:
                _compat.logger.debug(
                    "LLM-first found 1 low-confidence panel (%.2f < %.2f), falling back",
                    lone_conf,
                    self._LLM_FIRST_SINGLE_PANEL_MIN_CONF,
                )
                return None

        # Convert to MatchResult dicts
        out: list[dict[str, Any]] = []
        # audit 2026-08-05 (Fill Gaps): use enumerate(..., start=1) so
        # the 1-based ``pipeline_panel_index`` field on PanelRecord
        # carries the LLM's panel position within this figure. Phase
        # 55 had hard-coded ``panel_index=None`` here on the (then
        # correct) ground that no PanelCandidate existed; with schema
        # v1.1.0+ declaring the field as a recoverable integer, the
        # natural position-in-panels_data is the right value to stamp.
        from ..semantic_engine import caption_nomenclature_strength_for_label

        for _panel_idx, p in enumerate(panels_data, start=1):
            # P1 2026-12-14: a malformed entry used to raise right here -
            # a bare string instead of an object (AttributeError),
            # "confidence": null (TypeError from float(None)) or
            # "confidence": "high" (ValueError). Nothing between this loop
            # and the top of the worker catches it, so ONE bad panel
            # collapsed the whole paper into a crash stub and discarded every
            # panel that had already been extracted. Skip the bad entry.
            if not isinstance(p, dict):
                _compat.logger.warning(
                    "LLM-first: non-object panel entry skipped (type=%s, fig=%s)",
                    type(p).__name__,
                    figure_id,
                )
                continue
            try:
                _conf_raw = p.get("confidence", 0.0)
                conf = 0.0 if _conf_raw is None else float(_conf_raw)
            except (TypeError, ValueError):
                conf = 0.0
            # str(None) is the truthy string "None", which used to slip past
            # the empty-label gate below as a genuine panel called "None".
            label = str(p.get("label") or "").strip()
            species = p.get("species")
            # Phase 54 audit M8: drop panels whose label is empty/None.
            # Without this, str(None).strip() would become "None" and
            # survive the gate, polluting downstream stages with a fake
            # panel id "None".
            if not label:
                continue
            panel_id = _compat._normalize_panel_label(label) or label
            # 2026-09-11 None-string guard: cloud backends sometimes
            # return the literal string "None"/"null" for panels they
            # cannot identify. A non-empty string is truthy, so
            # ``species if species else None`` let it through and it
            # ended up in matches.jsonl AND panel image file names
            # ("S._2020_None_panel_01.png"). Normalise here.
            if species is not None and str(species).strip().lower() in {
                "none",
                "null",
                "unknown",
                "n/a",
                "na",
            }:
                species = None
            # 2026-09-15 (Hernandez-Almeida FAIL): require the genus to
            # occur in the caption/page text the LLM saw — a full binomial
            # expanded from an abbreviated caption genus ("A. setosa" →
            # "Acanthodesmia setosa") is model world knowledge, not the
            # paper's taxon. Also apply the non-taxon plausibility gate:
            # LLM-first rows bypass the regex caption parser, so prose
            # look-alikes from garbled captions ("Khivach River basin" →
            # "River basin") reached matches.jsonl through this path.
            if species:
                from ..semantic_engine import _species_candidate_rejected as _scr

                _ctx = (caption.caption or "") if hasattr(caption, "caption") else ""
                _ctx = self._support_context(paper_id, _ctx)
                if _scr(str(species)) or not _compat.species_supported_by_text(str(species), _ctx):
                    _compat.logger.debug(
                        "LLM-first species rejected (plausibility/genus-support): %r (fig=%s label=%s)",
                        species,
                        figure_id,
                        label,
                    )
                    species = None
            else:
                _ctx = ""
            # 2026-12-20 live-test fix: honour the caption's open-nomenclature
            # qualifier even when the LLM dropped it. The caption wording is
            # authoritative; a bare binomial from a "sp. cf. X" caption is
            # demoted to the caption string and its confidence capped.
            _strength = str(p.get("open_nomenclature_strength") or "none").strip().lower()
            if _strength not in {"none", "cf.", "aff.", "ex gr.", "?"}:
                _strength = "none"
            # 2026-12-20: "gen. et sp. indet." carries no uncertainty marker;
            # the LLM's "?" strength must not leak onto it.
            if (
                _strength == "?"
                and species
                and "?" not in str(species)
                and "indet" in str(species).lower()
            ):
                _strength = "none"
            _cap_species, _cap_strength = caption_nomenclature_strength_for_label(
                caption_text, label
            )
            if _cap_strength != "none":
                _strength = _cap_strength
                if _cap_species and (not species or _cap_species.lower() != str(species).lower()):
                    species = _cap_species
                conf = min(conf, 0.50 if _strength == "ex gr." else 0.55)
            m = _compat.MatchResult(
                paper_id=paper_id,
                figure_id=str(figure_id),
                panel_id=panel_id,
                species=species if species else None,
                panel_path=None,
                bbox=None,
                confidence=conf,
                label_text=label,
                caption_snippet=(
                    ((caption.caption or "").strip()[:240] or None)
                    if hasattr(caption, "caption")
                    else None
                ),
                # 2026-09-26 (P0 traceability): store the full caption the
                # LLM saw (up to 4000 chars) so species names can be
                # verified against the evidence downstream.
                caption_text=((caption.caption or "").strip()[:4000] or None)
                if hasattr(caption, "caption")
                else None,
                ocr_text=None,
                paper_metadata=paper_metadata,
                # Audit 2026-08-05 (Fill Gaps): stamp the 1-based
                # panel position so PanelRecord.pipeline_panel_index
                # reflects where in the LLM's panels_data list this
                # row came from. Phase 55's CRITICAL-2 fix
                # (commit ``6defce2``) had hard-coded None because
                # the field was unused; with the v1.1.0+ schema
                # declaring it as a 1-based integer, the natural
                # list position is the right value. The
                # converter (``panel_record_from_match``) reads it
                # via ``getattr(match, 'panel_index', None)``.
                panel_index=_panel_idx,
                metadata={
                    "extraction_method": "llm_first",
                    "open_nomenclature_strength": _strength,
                    "llm_backend": getattr(backend, "backend_name", "unknown"),
                    "panel_count": len(panels_data),
                    "figure_number": caption.figure_number,
                    "page_index": caption.page_index,
                    # Label provenance: the LLM inferred this label from
                    # the caption + image jointly. The honest source is
                    # "llm_first" (not "llm_vision" or "image_ocr") —
                    # the visual-evidence path remains reserved for
                    # true image-OCR / Stage-3 bbox+crop work. We do
                    # NOT set printed_panel_id here; that field is a
                    # claim of pixel-level evidence and would mislead
                    # review tools if stamped on a caption-derived id.
                    "caption_panel_id": panel_id,
                    "panel_id_source": "llm_first",
                    # Phase 61 Plan 4 (Bug 4.1): record which truncation
                    # strategy was applied to the caption before the
                    # LLM call. "none" = no truncation; "token_aware" =
                    # tokeniser-driven; "char_fallback" = 4000-char cap
                    # because no tokenizer; "error" = helper crashed.
                    "caption_truncation_mode": truncation_mode,
                },
            )
            # Round-6 P1: the epithet attestation gate ran on the
            # Stage-4 path only — the DEFAULT LLM-first writer shipped
            # invented epithets on attested genera with no review flag.
            if m.species:
                from ..semantic_engine import stamp_epithet_attestation

                stamp_epithet_attestation(m.metadata, m.species, _ctx)
            out.append(m.to_dict())

        if out:
            _compat.logger.info(
                "LLM-first: %s/%s → %d panels extracted",
                paper_id,
                figure_id,
                len(out),
            )
        return out or None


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

                                if _scr_h(candidate_species) or not _compat.species_supported_by_text(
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
                                ((_compat._normalize_panel_label(lbl) or "") if lbl else "").strip().lower()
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
                        norm = _compat._normalize_panel_label(str(pid)).strip().lower()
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
                            lang=_compat._resolve_llm_prompt_lang(self.config.extra.get("llm_prompt_lang")),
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
                                _compat.sys.modules[_compat.__name__].__dict__["_safe_write_json"](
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
            _compat.logger.debug("caption panel-count parse failed for %s", figure_id, exc_info=True)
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
            _compat.logger.info("LLM Stage 3: substituted %d panels for empty SAM2 result", len(panels))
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
            _compat.sys.modules[_compat.__name__].__dict__["_safe_write_json"](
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


    def _enrich_llm_first_results(
        self,
        rows: list[dict[str, Any]],
        *,
        caption: CaptionRecord,
        region_img: Any,
        section_links: dict[str, list[dict[str, Any]]],
        grobid_sections: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Attach scale_bar + geology_links to LLM-first result rows.

        The LLM-first path returns early from ``_process_region`` before the
        classical enrichment block runs. Without this helper, every
        LLM-extracted figure would have empty ``scale_bar`` and
        ``geology_links`` in its metadata, breaking the Web UI's geology/scale
        panels and the downstream knowledge-graph export.
        """
        caption_scale = _compat.extract_scale_from_caption(caption.caption or "")
        ocr_scale = _compat.extract_scale_from_ocr_text("")  # no OCR tokens available
        px_len = _compat.detect_scale_bar_length_px(region_img)
        merged_scale = _compat.merge_scale_info(caption_scale, ocr_scale, pixel_length=px_len)

        from ..geology_extraction import link_panels_to_geology as _link_panels

        panel_captions: dict[str, str] = {}
        panel_keys: list[str] = []
        _cap_map, _cap_enumerated = _compat._panel_level_captions(
            caption.caption or "", [str(row.get("panel_id") or "") for row in rows]
        )
        for i, row in enumerate(rows):
            base = row.get("panel_id") or f"idx_{i}"
            key = base
            j = 1
            while key in panel_captions:
                key = f"{base}#{j}"
                j += 1
            # 2026-12-14 (audit pipeline_b P1-4): see _panel_level_captions.
            panel_captions[key] = (
                _cap_map.get(str(row.get("panel_id") or "").strip(), "")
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
        for i, row in enumerate(rows):
            md = dict(row.get("metadata") or {})
            sp = row.get("species") or ""
            # 2026-09-15 (caption-first geology): mirror of the classical
            # block above — caption links outrank species/setting links,
            # and inconsistent setting links are dropped. See the long
            # comment there for the failure this fixes.
            key = panel_keys[i] if i < len(panel_keys) else (row.get("panel_id") or f"idx_{i}")
            cap_links = (
                panel_geo.get(key, [])
                if not _compat._looks_like_placeholder_caption(panel_captions.get(key, ""))
                else []
            )
            sec_links = section_links.get(sp, [])
            cap_age = next(
                (gl.get("age") for gl in cap_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            if cap_links:
                _dropped_conflicts: list[dict[str, Any]] = []
                geo_list = cap_links + _compat.filter_links_consistent_with_anchor(
                    sec_links, cap_age, dropped_out=_dropped_conflicts
                )
                if _dropped_conflicts:
                    md["age_conflicts_dropped"] = _dropped_conflicts[:3]
                md["geology_scope"] = (
                    "panel_caption" if _cap_enumerated or len(rows) == 1 else "figure_caption"
                )
            elif sec_links:
                geo_list = sec_links
                md["geology_scope"] = "section_context"
            else:
                geo_list = []
                md["geology_scope"] = "none"
            md["scale_bar"] = merged_scale.to_dict()
            md["geology_links"] = geo_list[:5]
            md.setdefault("llm_diagnostic", {})
            row["metadata"] = md
        return rows


    def _switch_to_fallback_backend(self) -> bool:
        """Build the configured local fallback backend and swap it in.

        Called after a FallbackRecommendedError (LLM 4xx). Uses the
        existing local-fallback builder (llama.cpp → ollama →
        transformers, whichever is configured) and points both the
        pipeline runtime and the LLM engine at the new backend.
        """

        # audit 2026-08-01 (D2): the assignment pair below
        # (``self.gemma_runtime = ...`` + ``self.semantic_engine.backend = ...``)
        # used to be unprotected. Multiple workers can each catch a
        # FallbackRecommendedError at the same time and call this
        # method concurrently — N callers each load a fresh local
        # model in parallel, OOMing the box. Take the module-level
        # lock so the local backend is built and swapped exactly once
        # even under fan-out. The second caller sees the already-
        # swapped runtime and returns immediately.
        with _compat._BACKEND_SWITCH_LOCK:
            new_runtime = self._fallback_gemma_runtime
            if new_runtime is None:
                new_runtime = self._build_local_gemma_fallback()
                if new_runtime is not None:
                    self._fallback_gemma_runtime = new_runtime
            if new_runtime is None:
                _compat.logger.warning(
                    "FallbackRecommendedError but no local backend configured; "
                    "giving up on LLM for this call"
                )
                return False
            self.gemma_runtime = new_runtime
            if self.semantic_engine is not None:
                # SemanticEngine.backend setter replays sampling config.
                self.semantic_engine.backend = new_runtime.backend
            _compat.logger.info("Switched LLM backend to %s", getattr(new_runtime, "backend_name", "?"))
            return True


    def _llm_call_with_fallback(self, fn, *args, **kwargs):
        """Call an SemanticEngine method; on FallbackRecommendedError switch
        to the configured fallback backend once and retry the call.

        audit 2026-07-31: the fallback-backend feature (Phase 61 Plan 4)
        was never wired — 4xx errors were swallowed by generic
        except-Exception handlers and the configured fallback was never
        used. This wrapper is the single interception point.
        """
        from ..llm_backends import FallbackRecommendedError

        try:
            return fn(*args, **kwargs)
        except FallbackRecommendedError as fre:
            _compat.logger.warning(
                "LLM backend requested fallback (%s); switching backends",
                getattr(fre, "recommended_backend", "?"),
            )
            if self._switch_to_fallback_backend():
                return fn(*args, **kwargs)
            raise


    def _gemma_lock_if_needed(self):
        """Return a lock context manager for backends requiring serialization.

        Transformers' ``model.generate()`` shares mutable internal state
        across threads (random state, KV cache), so concurrent calls from
        the ThreadPoolExecutor workers corrupt each other. LLM has its
        own semaphore (``max_concurrent``); Ollama/llama.cpp are stateless
        HTTP calls. Serializing those would kill LLM's throughput for
        no safety benefit, so we only lock for the Transformers backend.
        """
        if (
            self.gemma_runtime is not None
            and str(self.gemma_runtime.backend_name).lower() == "transformers"
        ):
            return self._gemma_lock
        return _compat.nullcontext()


    def _apply_llm_stage4(
        self,
        matches: list,
        caption_pairs: list[CaptionPair],
        caption_text: str,
        region_img: Any,
    ) -> list:
        """Stage 4: re-match each panel via LLM with structured caption context."""
        from PIL import Image as _PILImage

        # If caption parsing found nothing AND the user opted to skip, fall through
        if not caption_pairs and self.semantic_engine.config.get(
            "llm_skip_match_on_empty_caption", True
        ):
            return matches
        # Deduplicate matches by (panel_id, bbox-tuple) before calling
        # LLM stage 4. The pre-fix code called LLM once per match row,
        # but a Stage-3 over-segmentation that produced N copies of
        # the same physical panel (e.g. 4 detections of the same
        # crop region) would all share panel_id="1" and a similar
        # bbox, wasting API calls. We keep the first occurrence
        # (which has the highest panel_score from the classical
        # detector) and skip the rest.
        seen_panel_keys: set[tuple[str | None, tuple[int, ...] | None]] = set()
        deduped_matches: list = []
        for m in matches:
            bbox_tuple = tuple(m.bbox) if m.bbox is not None else None
            key = (m.panel_id, bbox_tuple)
            if key in seen_panel_keys:
                continue
            seen_panel_keys.add(key)
            deduped_matches.append(m)
        # 2026-09-12 (LLM call reduction): build a high-confidence pair
        # lookup ONCE; panels whose label resolves unambiguously to a
        # validated caption species skip their match_panel call — the
        # strict caption-pair evidence already assigned them. On
        # figure-rich papers this removed roughly half of the Stage-4
        # calls (Ozsvart: 95 calls; Bragin: 95).
        strict_pair_lookup: dict[str, str] = {}
        if self.config.extra.get("llm_skip_strict_caption_match", True):
            try:
                from ..taxon import _is_valid_species as _ivs_skip

                for cp in caption_pairs or []:
                    cp_conf = getattr(cp, "confidence", None)
                    cp_species = (getattr(cp, "species", "") or "").strip()
                    if not cp_species or not _ivs_skip(cp_species):
                        continue
                    if cp_conf is not None and float(cp_conf) < 0.7:
                        continue
                    for lbl in getattr(cp, "labels", None) or []:
                        if lbl:
                            strict_pair_lookup[_compat._normalize_panel_label(lbl) or lbl] = cp_species
            except Exception:
                strict_pair_lookup = {}
        # 2026-12-19 (Task 1.3): Stage-4 batch loop. When
        # ``llm_match_batch_size > 1`` the per-panel ``match_panel`` calls
        # are grouped into chunks and served by ONE multi-image
        # ``match_panels_batch`` request per chunk (Tasks 1.1 / 1.2).
        # Rows whose panel file is missing or whose label is already
        # resolved by a strict caption pair are excluded from the batch —
        # the per-row loop below appends them untouched, exactly as before,
        # and any row the batch did not cover falls back to the original
        # per-panel call.
        try:
            _stage4_batch_size = max(1, int(getattr(self.config, "llm_match_batch_size", 1)))
        except (TypeError, ValueError):
            _stage4_batch_size = 1
        _stage4_verdicts: dict[int, Any] = {}
        if _stage4_batch_size > 1 and deduped_matches:
            # Verdicts are keyed by ``id(row)`` so the per-row loop below can
            # stay a plain ``for m in deduped_matches`` (a source-guard test
            # asserts that literal shape).
            _stage4_ready: list[tuple[int, _compat.Path, str | None]] = []
            for m in deduped_matches:
                if strict_pair_lookup:
                    _skip_key = _compat._normalize_panel_label(m.panel_id or "") or (m.panel_id or "")
                    if _skip_key and _skip_key in strict_pair_lookup:
                        continue
                if not m.panel_path or not _compat.Path(m.panel_path).is_file():
                    continue
                _md_i = m.metadata or {}
                _stage4_ready.append(
                    (
                        id(m),
                        _compat.Path(m.panel_path),
                        _md_i.get("llm_visible_label") or _md_i.get("visible_label"),
                    )
                )
            for _start in range(0, len(_stage4_ready), _stage4_batch_size):
                _chunk_meta = _stage4_ready[_start : _start + _stage4_batch_size]
                # Review fix 2026-12-19: load each chunk lazily instead of
                # materialising every panel image for the whole figure up front.
                _chunk: list[tuple[int, Any, str | None]] = []
                for _mkey, _ppath, _sugg in _chunk_meta:
                    try:
                        with _PILImage.open(_ppath) as _im:
                            _chunk.append((_mkey, _im.convert("RGB"), _sugg))
                    except Exception:
                        continue
                if not _chunk:
                    continue
                try:
                    _chunk_out = self.semantic_engine.match_panels_batch(
                        [_img for (_, _img, _) in _chunk],
                        caption_pairs,
                        caption_text,
                        [_sugg for (_, _, _sugg) in _chunk],
                    )
                except Exception:
                    _compat.logger.exception(
                        "Stage 4 batch failed; falling back to per-panel for this chunk"
                    )
                    _chunk_out = None
                if _chunk_out is not None and len(_chunk_out) == len(_chunk):
                    _served = 0
                    for (_mkey, _, _), _pm in zip(_chunk, _chunk_out):
                        _stage4_verdicts[_mkey] = _pm
                        if (
                            isinstance(getattr(_pm, "raw", None), dict)
                            and _pm.raw.get("batch_index") is not None
                        ):
                            _served += 1
                    # Review fix 2026-12-19: count a batch group / saved calls
                    # only after the batch actually served panels. A failed
                    # chunk (full per-panel fallback) and a 1-panel batch
                    # delegated to match_panel must not inflate telemetry.
                    if _served:
                        self._bump_batch_telemetry(groups=1, saved=max(0, _served - 1))
        new_matches = []
        for m in deduped_matches:
            # 2026-09-12: strict caption-pair skip — the label is already
            # authoritatively matched.
            if strict_pair_lookup:
                _skip_key = _compat._normalize_panel_label(m.panel_id or "") or (m.panel_id or "")
                if _skip_key and _skip_key in strict_pair_lookup:
                    md_skip = m.metadata or {}
                    md_skip["llm_stage4_skipped"] = "strict_caption_pair"
                    m.metadata = md_skip
                    new_matches.append(m)
                    continue
            try:
                md = m.metadata or {}
                if _stage4_batch_size > 1 and id(m) in _stage4_verdicts:
                    panel_match: PanelMatch = _stage4_verdicts[id(m)]
                else:
                    if not m.panel_path or not _compat.Path(m.panel_path).is_file():
                        new_matches.append(m)
                        continue
                    with _PILImage.open(m.panel_path) as im:
                        panel_image = im.convert("RGB")
                    # If panel metadata has a visible_label from LLM stage 3, use it
                    suggested = md.get("llm_visible_label") or md.get("visible_label")
                    panel_match = self.semantic_engine.match_panel(
                        panel_image=panel_image,
                        caption_pairs=caption_pairs,
                        caption_text=caption_text,
                        suggested_label=suggested,
                    )
                # Audit 2026-09-01 BL-3: ``match_panel`` returns ``None``
                # on quota exhaustion / network outage / engine early-bail
                # (no exception). The previous code then read
                # ``panel_match.confidence`` on a NoneType and crashed the
                # entire figure loop. Record the failure into per-row
                # metadata so downstream diagnostics see it, and continue
                # to the next match instead of losing every panel on this
                # plate.
                if panel_match is None:
                    md["llm_stage4_error"] = "engine_returned_none"
                    new_matches.append(m)
                    continue
                # Merge: prefer LLM result when its confidence >= 0.40 OR it has
                # a different species from the rule-based guess (LLM sees more).
                llm_conf = panel_match.confidence
                rule_conf = float(m.confidence or 0.0)
                # Always record LLM vote for diagnostic
                md["llm_stage4"] = {
                    "label": panel_match.label,
                    "species": panel_match.species,
                    "confidence": llm_conf,
                    "alternative": panel_match.alternative,
                    "is_radiolarian": panel_match.is_radiolarian,
                    "reasoning": panel_match.reasoning,
                    "votes": (panel_match.raw or {}).get("votes", 1),
                    "agreement": (panel_match.raw or {}).get("agreement", 1.0),
                }
                # Carry LLM telemetry (request id, cost, model version,
                # token usage) from the backend call into MatchResult
                # metadata. Without this plumbing, LLM stage-4 calls never
                # reach /system/llm-status aggregation because the cost
                # only lived transiently inside ``PanelMatch.raw``. /system/
                # llm-status aggregates via match.metadata across the row.
                for tk, tv in (panel_match.raw or {}).items():
                    if tk.startswith("llm_") and tk not in md:
                        md[tk] = tv
                # 2026-10-24 (audit): a missing is_radiolarian verdict is
                # NOT an acceptance. The engine stamps the absence into
                # PanelMatch.raw; refuse to promote an unattested LLM
                # species (fall back to the rule-based read) and surface
                # the gap in metadata.
                _verdict_missing = bool(
                    (panel_match.raw or {}).get("is_radiolarian_verdict_missing")
                )
                if _verdict_missing:
                    md["is_radiolarian_verdict_missing"] = True
                use_m3 = False
                if panel_match.is_radiolarian and panel_match.species and not _verdict_missing:
                    # Use LLM if it's at least moderately confident AND
                    # either it has higher confidence than rules OR it disagrees
                    # (LLM has the visual signal that rules don't).
                    if llm_conf >= 0.40 and (
                        llm_conf > rule_conf
                        or (m.species and panel_match.species.lower() != m.species.lower())
                        or (not m.species)
                    ):
                        use_m3 = True
                if use_m3:
                    # 2026-10-25 (round-6 P2): every other panel_id
                    # writer normalises + shape-gates the label; the raw
                    # LLM string here could be "Fig. 12"/"sp. 2" (row
                    # then SHAPE-dropped at finalize) or a valid-but-
                    # wrong re-key. Accept only normalised valid labels.
                    _lbl_m3 = (
                        _compat._normalize_panel_label(panel_match.label or "")
                        or (panel_match.label or "").strip()
                    )
                    if _lbl_m3 and _compat.is_valid_panel_label(_lbl_m3):
                        m.panel_id = _lbl_m3
                    # 2026-10-24 (audit): persist the model's
                    # open-nomenclature verdict — an exported "cf./aff./?"
                    # determination must be distinguishable from a firm
                    # binomial by data consumers who never read the
                    # reasoning text.
                    if (panel_match.open_nomenclature_strength or "none") not in (
                        "",
                        "none",
                    ):
                        md["open_nomenclature_strength"] = panel_match.open_nomenclature_strength
                    # 2026-09-12: LLM output is not trusted verbatim — run
                    # the same binomial validation the caption paths use.
                    # "After"/"Dimensions"/section-word strings landed in
                    # rows via this site before the guard existed.
                    _llm_species = panel_match.species or m.species
                    if _llm_species:
                        try:
                            from ..taxon import _is_valid_species as _ivs

                            if not _ivs(_llm_species):
                                _compat.logger.debug(
                                    "Stage 4: LLM species rejected (not a plausible taxon): %r",
                                    _llm_species,
                                )
                                _llm_species = None
                        except Exception:
                            # 2026-10-24 (code audit): a scientific gate that
                            # itself errors must not fail open — an unflagged
                            # pass here lets an unvalidated binomial reach
                            # exports with no trace. Keep the species (no
                            # data loss) but flag the row.
                            _compat.logger.warning(
                                "Stage 4: species plausibility gate errored; %r kept but flagged",
                                _llm_species,
                                exc_info=True,
                            )
                            md.setdefault("needs_review", True)
                            _gate_reasons = list(md.get("review_reasons") or [])
                            if "attestation_gate_error" not in _gate_reasons:
                                _gate_reasons.append("attestation_gate_error")
                            md["review_reasons"] = _gate_reasons
                    if _llm_species:
                        # 2026-10-24 (audit): the stage-4 path skipped the
                        # genus-in-context attestation the LLM-first path
                        # applies (species_supported_by_text) — a plausible
                        # but fabricated binomial passed every shape gate.
                        # Require the genus to be attested by the caption /
                        # page text, and flag (keep-but-review) when the
                        # EPITHET is unattested — an invented epithet on a
                        # real genus is the most common hallucination shape.
                        try:
                            from ..semantic_engine import (
                                epithet_supported_by_text as _epithet_supported,
                            )
                            from ..semantic_engine import (
                                species_supported_by_text as _genus_supported,
                            )

                            _ctx4 = self._support_context(
                                str(getattr(m, "paper_id", "") or ""), caption_text or ""
                            )
                            if not _genus_supported(_llm_species, _ctx4):
                                _compat.logger.debug(
                                    "Stage 4: LLM species rejected (genus unsupported by caption/page text): %r",
                                    _llm_species,
                                )
                                _llm_species = None
                            elif _epithet_supported(_llm_species, _ctx4) is False:
                                md.setdefault("needs_review", True)
                                _ep_reasons = list(md.get("review_reasons") or [])
                                if "epithet_not_in_text" not in _ep_reasons:
                                    _ep_reasons.append("epithet_not_in_text")
                                md["review_reasons"] = _ep_reasons
                        except Exception:
                            # 2026-10-24 (code audit): same fail-open hazard
                            # as the plausibility gate above — the genus /
                            # epithet attestation must degrade to a flagged
                            # row, never to a silently unattested pass.
                            _compat.logger.warning(
                                "Stage 4: genus/epithet attestation gate errored; %r kept but flagged",
                                _llm_species,
                                exc_info=True,
                            )
                            md.setdefault("needs_review", True)
                            _gate_reasons = list(md.get("review_reasons") or [])
                            if "attestation_gate_error" not in _gate_reasons:
                                _gate_reasons.append("attestation_gate_error")
                            md["review_reasons"] = _gate_reasons
                    m.species = _llm_species or m.species
                    m.label_text = panel_match.label or m.label_text
                    # Use llm_conf directly, not max(rule_conf, llm_conf). The
                    # two scores come from different scoring systems (rule-
                    # based heuristic vs LLM LLM); combining them with max()
                    # can mask the LLM's lower-but-more-honest score and
                    # inflate downstream thresholds. When LLM is selected we
                    # trust its verdict and use its confidence verbatim.
                    m.confidence = llm_conf
                    md["gemma_used"] = True
                    md["gemma_confidence"] = llm_conf
                    md["gemma_reasoning"] = panel_match.reasoning
                else:
                    md["gemma_used"] = False
                    # IMPORTANT: distinguish three different "LLM didn't produce a
                    # match" cases, each with a different downstream consequence:
                    #   1. Real API / runtime error (raw["error"] set)
                    #      -> gemma_error  -> FallbackHandler popup (user can retry)
                    #   2. LLM said "not a radiolarian specimen"
                    #      -> llm_rejected_non_radiolarian  -> silently dropped
                    #   3. LLM returned low-confidence verdict
                    #      -> gemma_fallback  -> silently dropped (no error UI)
                    llm_error = (panel_match.raw or {}).get("error")
                    if llm_error:
                        md["gemma_error"] = str(llm_error)
                        md["gemma_error_type"] = "SemanticEngineError"
                        md["gemma_reasoning"] = panel_match.reasoning or llm_error
                    elif not panel_match.is_radiolarian:
                        md["llm_rejected_non_radiolarian"] = True
                        md["gemma_reasoning"] = (
                            panel_match.reasoning or "LLM: not a radiolarian specimen"
                        )
                    else:
                        md["gemma_fallback"] = True
                        md["gemma_reasoning"] = panel_match.reasoning or "LLM below threshold"
                m.metadata = md
                new_matches.append(m)
            except Exception as exc:
                _compat.logger.exception("LLM stage 4 failed for one panel: %s", exc)
                md = dict(m.metadata or {})
                md["llm_stage4_error"] = str(exc)
                m.metadata = md
                new_matches.append(m)
        return new_matches


    def _apply_llm_stage5(
        self,
        matches: list,
        caption_pairs: list[CaptionPair],
        caption_text: str,
        region_img: Any,
    ) -> list:
        """Stage 5: cross-validate all panel matches via LLM self-critique."""
        from PIL import Image as _PILImage

        try:
            if hasattr(region_img, "shape"):
                rgb = _compat.cv2.cvtColor(region_img, _compat.cv2.COLOR_BGR2RGB)
                plate_pil = _PILImage.fromarray(rgb)
            else:
                with _PILImage.open(str(region_img)) as _im:
                    plate_pil = _im.convert("RGB")
            panel_matches: list[_compat.PanelMatch] = []
            for idx, m in enumerate(matches, start=1):
                pid = str(m.panel_id or f"P{idx}")
                panel_matches.append(
                    _compat.PanelMatch(
                        panel_id=pid,
                        label=m.label_text,
                        species=m.species,
                        confidence=float(m.confidence or 0.0),
                        reasoning=(m.metadata or {}).get("gemma_reasoning", ""),
                    )
                )
            critiques = self.semantic_engine.critique_matches(
                plate_image=plate_pil,
                matches=panel_matches,
                caption_text=caption_text,
                caption_pairs=caption_pairs,
            )
            _compat.SemanticEngine.apply_critiques(panel_matches, critiques)
            # Back-apply to original matches by INDEX, not by panel_id.
            # ``panel_matches`` and ``matches`` are parallel arrays built in
            # the same loop above, so index correspondence is guaranteed.
            # The previous ``by_id`` dict approach broke when two matches
            # shared a panel_id (OCR duplicates): it kept only the
            # highest-confidence PanelMatch and applied its critique to BOTH
            # matches, corrupting the lower-confidence one's species.
            for idx, m in enumerate(matches):
                pm = panel_matches[idx] if idx < len(panel_matches) else None
                if pm is None:
                    continue
                md = dict(m.metadata or {})
                if "critique" in (pm.raw or {}):
                    md["llm_stage5_critique"] = pm.raw["critique"]
                if pm.species and pm.species != m.species:
                    md["llm_stage5_override"] = {
                        "from": m.species,
                        "to": pm.species,
                    }
                    m.species = pm.species
                    # Guard: m.confidence may be None on rare upstream paths
                    # (e.g. when a sub-pipeline writes a partial MatchResult
                    # before scoring); min(None, ...) raises TypeError.
                    cur = float(m.confidence) if m.confidence is not None else 0.0
                    m.confidence = min(cur, max(0.3, float(pm.confidence or 0.0)))
                m.metadata = md
        except Exception as exc:
            _compat.logger.exception("LLM stage 5 failed: %s", exc)
        return matches


    # ------------------------------------------------------------------ helpers

    def _apply_gemma_with_fallback(
        self,
        matches: list,
        caption_text: str,
        ocr_labels: list[str],
        paper_id: str,
        figure_id: str,
    ) -> list:
        """Call Gemma (possibly LLM) and route errors through FallbackHandler.

        Decision flow when LLM LLM returns ``fallback_used=True`` errors:
            1. Ask ``gemma_fallback_handler`` (CLI popup or callback).
            2. ``"gemma4"`` -> lazy-init local Gemma4 and retry once.
            3. ``"rules"``  -> keep rule-pipeline matches untouched.
            4. ``"stop"``   -> raise so the user sees the failure.
            5. ``"retry"``  -> call LLM once more with same payload.
        """
        conf_threshold = float(self.config.extra.get("gemma_conf_threshold", 0.70))
        prompt_lang = str(self.config.extra.get("gemma_prompt_lang", "zh"))

        def _call_once(runtime):
            return _compat.apply_gemma_to_matches(
                runtime=runtime,
                matches=matches,
                caption_text=caption_text,
                ocr_labels=ocr_labels,
                conf_threshold=conf_threshold,
                prompt_lang=prompt_lang,
            )

        # First attempt with the primary runtime.
        result = _call_once(self.gemma_runtime)
        if not self._matches_have_fallback_error(result):
            return result

        # If we don't have a fallback handler (non-LLM backend), just return.
        if self.gemma_fallback_handler is None:
            return result

        error_info = self._collect_fallback_error_info(result, paper_id, figure_id)
        # Round 18 audit: LLM refuses to extract species from non-specimen
        # figures (bar charts, tables, maps). Surfacing these as popup
        # decisions wastes operator time and asks for a no-op answer.
        # Silently skip the figure when the error text clearly indicates
        # "this is not a specimen image". The figure is still recorded
        # in llm_diagnostic with llm_rejected=True so the operator can
        # audit the skip after the run.
        if error_info.get("is_non_specimen_figure"):
            _compat.logger.info(
                "LLM returned 'non-specimen' refusal for %s/%s; silently skipping (no popup): %s",
                paper_id,
                figure_id,
                (error_info.get("error") or "")[:200],
            )
            for m in result:
                m.metadata["llm_fallback_action"] = "skipped_non_specimen"
            return result
        action = self.gemma_fallback_handler(error_info)

        if action == "stop":
            raise RuntimeError(
                f"[LLM] user stopped pipeline at paper={paper_id} figure={figure_id}: "
                f"{error_info.get('error', '?')}"
            )

        if action == "rules":
            # BUG-4 (audit 2026-09-04): log the actual error text. The
            # bare "API error" message previously hid non-network
            # causes — e.g. a local_only policy short-circuit reads
            # exactly like an outage while no call was ever attempted.
            _compat.logger.warning(
                "[LLM] API error, falling back to rule pipeline for %s/%s: %s",
                paper_id,
                figure_id,
                (error_info.get("error") or "?")[:300],
            )
            for m in result:
                m.metadata["llm_fallback_action"] = "rules"
            return result

        if action == "gemma4":
            _compat.logger.warning(
                "[LLM] API error, switching to local Gemma4 for %s/%s",
                paper_id,
                figure_id,
            )
            # Bug #7 fix: cache the local Gemma4 runtime after the first
            # successful build so subsequent fallbacks don't reload a multi-GB
            # model each time.
            # Round 15 audit: previous unguarded lazy-init could let two
            # concurrent llm-fallback workers both see ``None``, both
            # build the multi-GB Gemma4 model, and OOM the box. Double-
            # checked locking under self._gemma_lock.
            if self._fallback_gemma_runtime is None:
                with self._gemma_lock:
                    if self._fallback_gemma_runtime is None:
                        self._fallback_gemma_runtime = self._build_local_gemma_fallback()
            if self._fallback_gemma_runtime is None:
                _compat.logger.warning("Local Gemma4 fallback unavailable; keeping rule results.")
                for m in result:
                    m.metadata["llm_fallback_action"] = "rules_no_local_gemma"
                return result
            retried = _call_once(self._fallback_gemma_runtime)
            for m in retried:
                m.metadata["llm_fallback_action"] = "gemma4"
            return retried

        if action == "retry":
            _compat.logger.warning("[LLM] API error, retrying once for %s/%s", paper_id, figure_id)
            retried = _call_once(self.gemma_runtime)
            for m in retried:
                m.metadata["llm_fallback_action"] = "retry"
            return retried

        return result


    @staticmethod
    def _matches_have_fallback_error(matches: list) -> bool:
        # Thin wrapper kept for backward compatibility. The real
        # implementation lives in ``text_filters`` so the eval harness
        # and unit tests can import it without pulling torch / gemma.
        from ..text_filters import matches_have_fallback_error

        return matches_have_fallback_error(matches)


    def _build_local_gemma_fallback(self):
        """Try to build a local Gemma4 runtime as fallback target.

        Uses llama.cpp if a host is configured, otherwise transformers.
        Returns None if no local option is available.
        """
        extra = dict(self.config.extra)
        # Override the backend selection to a local one (prefer llama.cpp).
        if extra.get("llama_host") or extra.get("llama_model"):
            extra["llm_backend"] = "llamacpp"
        elif extra.get("ollama_model") or extra.get("ollama_host"):
            extra["llm_backend"] = "ollama"
        elif extra.get("gemma_model_path"):
            extra["llm_backend"] = "transformers"
        else:
            _compat.logger.warning(
                "No local Gemma4 configured (no llama_host / ollama_model / gemma_model_path)."
            )
            return None
        try:
            runtime = _compat.build_gemma_backend_from_config(extra)
            runtime.cancel_event = self._cancel_event
            runtime.backend_name = f"local-{runtime.backend_name}"
            return runtime
        except Exception as exc:
            _compat.logger.warning("Failed to build local Gemma4 fallback: %s", exc)
            return None
