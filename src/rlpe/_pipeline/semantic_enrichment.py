from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class SemanticEnrichmentMixin:
    if TYPE_CHECKING:
        _bump_batch_telemetry: Any
        _cancel_event: Any
        config: Any
        semantic_engine: Any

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
                _compat.logger.exception(
                    "Stage 4.5 batch failed; falling back to per-panel for this chunk"
                )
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
