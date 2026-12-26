from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..llm_postprocess import set_llm_meta
from ..semantic_engine import CaptionPair, PanelMatch
from . import _compat


class SemanticStagesMixin:
    if TYPE_CHECKING:
        _bump_batch_telemetry: Any
        _collect_fallback_error_info: Any
        _llm_lock: Any
        _support_context: Any
        config: Any
        llm_fallback_handler: Any
        semantic_engine: Any
        _fallback_llm_runtime: Any
        _services: Any

    def _switch_to_fallback_backend(self) -> bool:
        """Build the configured local fallback backend and swap it in.

        Called after a FallbackRecommendedError (LLM 4xx). Uses the
        existing local-fallback builder (llama.cpp → ollama →
        transformers, whichever is configured) and points both the
        pipeline runtime and the LLM engine at the new backend.
        """

        # audit 2026-08-01 (D2): the assignment pair below
        # (``self.llm_runtime = ...`` + ``self.semantic_engine.backend = ...``)
        # used to be unprotected. Multiple workers can each catch a
        # FallbackRecommendedError at the same time and call this
        # method concurrently — N callers each load a fresh local
        # model in parallel, OOMing the box. Take the module-level
        # lock so the local backend is built and swapped exactly once
        # even under fan-out. The second caller sees the already-
        # swapped runtime and returns immediately.
        with _compat._BACKEND_SWITCH_LOCK:
            new_runtime = self._fallback_llm_runtime
            if new_runtime is None:
                new_runtime = self._build_local_llm_fallback()
                if new_runtime is not None:
                    self._fallback_llm_runtime = new_runtime
            if new_runtime is None:
                _compat.logger.warning(
                    "FallbackRecommendedError but no local backend configured; "
                    "giving up on LLM for this call"
                )
                return False
            self._services().llm_runtime = new_runtime
            if self.semantic_engine is not None:
                # SemanticEngine.backend setter replays sampling config.
                self.semantic_engine.backend = new_runtime.backend
            _compat.logger.info(
                "Switched LLM backend to %s", getattr(new_runtime, "backend_name", "?")
            )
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

    def _llm_lock_if_needed(self):
        """Return a lock context manager for backends requiring serialization.

        Transformers' ``model.generate()`` shares mutable internal state
        across threads (random state, KV cache), so concurrent calls from
        the ThreadPoolExecutor workers corrupt each other. LLM has its
        own semaphore (``max_concurrent``); Ollama/llama.cpp are stateless
        HTTP calls. Serializing those would kill LLM's throughput for
        no safety benefit, so we only lock for the Transformers backend.
        """
        if (
            self.llm_runtime is not None
            and str(self.llm_runtime.backend_name).lower() == "transformers"
        ):
            return self._llm_lock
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
                            strict_pair_lookup[_compat._normalize_panel_label(lbl) or lbl] = (
                                cp_species
                            )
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
            _stage4_ready: list[tuple[int, Path, str | None]] = []
            for m in deduped_matches:
                if strict_pair_lookup:
                    _skip_key = _compat._normalize_panel_label(m.panel_id or "") or (
                        m.panel_id or ""
                    )
                    if _skip_key and _skip_key in strict_pair_lookup:
                        continue
                if not m.panel_path or not Path(m.panel_path).is_file():
                    continue
                _md_i = m.metadata or {}
                _stage4_ready.append(
                    (
                        id(m),
                        Path(m.panel_path),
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
                    if not m.panel_path or not Path(m.panel_path).is_file():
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
                    m.metadata = md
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
                    # based heuristic vs LLM verdict); combining them with max()
                    # can mask the LLM's lower-but-more-honest score and
                    # inflate downstream thresholds. When LLM is selected we
                    # trust its verdict and use its confidence verbatim.
                    m.confidence = llm_conf
                    set_llm_meta(md, "llm_used", True)
                    set_llm_meta(md, "llm_confidence", llm_conf)
                    md["llm_reasoning"] = panel_match.reasoning
                else:
                    set_llm_meta(md, "llm_used", False)
                    # IMPORTANT: distinguish three different "LLM didn't produce a
                    # match" cases, each with a different downstream consequence:
                    #   1. Real API / runtime error (raw["error"] set)
                    #      -> llm_error  -> FallbackHandler popup (user can retry)
                    #   2. LLM said "not a radiolarian specimen"
                    #      -> llm_rejected_non_radiolarian  -> silently dropped
                    #   3. LLM returned low-confidence verdict
                    #      -> llm_fallback  -> silently dropped (no error UI)
                    llm_error = (panel_match.raw or {}).get("error")
                    if llm_error:
                        md["llm_error"] = str(llm_error)
                        md["llm_error_type"] = "SemanticEngineError"
                        md["llm_reasoning"] = panel_match.reasoning or llm_error
                    elif not panel_match.is_radiolarian:
                        md["llm_rejected_non_radiolarian"] = True
                        md["llm_reasoning"] = (
                            panel_match.reasoning or "LLM: not a radiolarian specimen"
                        )
                    else:
                        set_llm_meta(md, "llm_fallback", True)
                        md["llm_reasoning"] = panel_match.reasoning or "LLM below threshold"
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
                        reasoning=(m.metadata or {}).get("llm_reasoning", ""),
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

    def _apply_llm_with_fallback(
        self,
        matches: list,
        caption_text: str,
        ocr_labels: list[str],
        paper_id: str,
        figure_id: str,
    ) -> list:
        """Call the LLM (possibly a local model) and route errors through FallbackHandler.

        Decision flow when the LLM returns ``fallback_used=True`` errors:
            1. Ask ``llm_fallback_handler`` (CLI popup or callback).
            2. ``"llm"`` -> lazy-init the local LLM and retry once.
            3. ``"rules"``  -> keep rule-pipeline matches untouched.
            4. ``"stop"``   -> raise so the user sees the failure.
            5. ``"retry"``  -> call LLM once more with same payload.
        """
        conf_threshold = float(self.config.extra.get("local_model_conf_threshold", 0.70))
        prompt_lang = str(self.config.extra.get("local_model_prompt_lang", "zh"))

        def _call_once(runtime):
            return _compat.apply_llm_to_matches(
                runtime=runtime,
                matches=matches,
                caption_text=caption_text,
                ocr_labels=ocr_labels,
                conf_threshold=conf_threshold,
                prompt_lang=prompt_lang,
            )

        # First attempt with the primary runtime.
        result = _call_once(self._services().llm_runtime)
        if not self._matches_have_fallback_error(result):
            return result

        # If we don't have a fallback handler (non-LLM backend), just return.
        if self.llm_fallback_handler is None:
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
        action = self.llm_fallback_handler(error_info)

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

        # Legacy "gemma4" spelling normalised upstream, but be defensive.
        if action == "gemma4":
            action = "llm"
        if action == "llm":
            _compat.logger.warning(
                "[LLM] API error, switching to the local LLM for %s/%s",
                paper_id,
                figure_id,
            )
            # Bug #7 fix: cache the local LLM runtime after the first
            # successful build so subsequent fallbacks don't reload a multi-GB
            # model each time.
            # Round 15 audit: previous unguarded lazy-init could let two
            # concurrent llm-fallback workers both see ``None``, both
            # build the multi-GB local model, and OOM the box. Double-
            # checked locking under self._llm_lock.
            if self._fallback_llm_runtime is None:
                with self._llm_lock:
                    if self._fallback_llm_runtime is None:
                        self._fallback_llm_runtime = self._build_local_llm_fallback()
            if self._fallback_llm_runtime is None:
                _compat.logger.warning("Local LLM fallback unavailable; keeping rule results.")
                for m in result:
                    m.metadata["llm_fallback_action"] = "rules_no_local_llm"
                return result
            retried = _call_once(self._fallback_llm_runtime)
            for m in retried:
                m.metadata["llm_fallback_action"] = "llm"
            return retried

        if action == "retry":
            _compat.logger.warning("[LLM] API error, retrying once for %s/%s", paper_id, figure_id)
            retried = _call_once(self._services().llm_runtime)
            for m in retried:
                m.metadata["llm_fallback_action"] = "retry"
            return retried

        return result

    @staticmethod
    def _matches_have_fallback_error(matches: list) -> bool:
        # Thin wrapper kept for backward compatibility. The real
        # implementation lives in ``text_filters`` so the eval harness
        # and unit tests can import it without pulling torch / LLM.
        from ..text_filters import matches_have_fallback_error

        return matches_have_fallback_error(matches)

    def _build_local_llm_fallback(self):
        """Try to build a local LLM runtime as fallback target.

        Uses llama.cpp if a host is configured, otherwise transformers.
        Returns None if no local option is available.
        """
        extra = dict(self.config.extra)
        # Override the backend selection to a local one (prefer llama.cpp).
        if extra.get("llama_host") or extra.get("llama_model"):
            extra["llm_backend"] = "llamacpp"
        elif extra.get("ollama_model") or extra.get("ollama_host"):
            extra["llm_backend"] = "ollama"
        elif extra.get("local_model_path"):
            extra["llm_backend"] = "transformers"
        else:
            _compat.logger.warning(
                "No local LLM configured (no llama_host / ollama_model / local_model_path)."
            )
            return None
        try:
            runtime = _compat.build_llm_backend_from_config(extra)
            runtime.cancel_event = self._cancel_event
            runtime.backend_name = f"local-{runtime.backend_name}"
            return runtime
        except Exception as exc:
            _compat.logger.warning("Failed to build local LLM fallback: %s", exc)
            return None
