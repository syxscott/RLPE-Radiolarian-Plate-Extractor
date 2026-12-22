from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..types import CaptionRecord, FigureRegion, PaperMetadata
from . import _compat


class SemanticLlmExtractMixin:
    if TYPE_CHECKING:
        _LLM_FIRST_SINGLE_PANEL_MIN_CONF: Any
        _LLM_FIRST_SYSTEM_PROMPT: Any
        _support_context: Any
        gemma_runtime: Any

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
            _compat.logger.warning(
                "LLM-first image load failed for %s/%s: %s", paper_id, figure_id, exc
            )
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
