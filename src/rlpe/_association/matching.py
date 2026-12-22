"""Matching helpers for ``rlpe.association``."""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from . import _compat


def _gate_species_candidate(species: str, context_text: str, panel_id: object) -> str | None:
    """Shared writer gate (2026-09-15): non-taxon plausibility + genus
    support against the caption this layer was given. Returns the
    candidate unchanged when it passes, else ``None`` (logged)."""
    try:
        from ..semantic_engine import (
            _species_candidate_rejected,
            species_supported_by_text,
        )

        reason = _species_candidate_rejected(species)
        if reason:
            _compat.logger.debug(
                "match_panels: species candidate rejected (%s): %r (panel %s)",
                reason,
                species,
                panel_id,
            )
            return None
        if not species_supported_by_text(species, context_text):
            _compat.logger.debug(
                "match_panels: species candidate genus not in caption: %r (panel %s)",
                species,
                panel_id,
            )
            return None
    except Exception:  # gates unavailable → keep candidate (shape-validated)
        pass
    return species


def match_panels(
    paper_id: str,
    figure_id: str,
    caption: _compat.CaptionRecord,
    panels: list[_compat.PanelCandidate],
    ocr_tokens: list[_compat.OCRToken],
    taxon_entities: list[_compat.TaxonEntity],
    use_neural_matcher: bool = False,
    matcher_checkpoint_path: str | None = None,
    image_shape: tuple[int, int] | None = None,
    paper_metadata: _compat.PaperMetadata | None = None,
    caption_pairs: list | None = None,
) -> list[_compat.MatchResult]:
    labels = caption.panel_labels or _compat.extract_panel_labels(caption.caption)
    # Audit 2026-09-01 (architectural P0 #25): the previous short-circuit
    # ``taxa = [...] or ...`` only used the caption-extraction branch when
    # entity extraction happened to return empty — the two sources never
    # merged. This made ``taxa`` non-deterministic across runs (entity
    # detection slightly varies run-to-run, but caption parsing is
    # stable), breaking cross-paper evaluation reproducibility. Always run
    # both branches and union with deterministic precedence (entity-first,
    # caption-supplement, dedup by lower-cased full text).
    _ent_taxa = [t.text for t in taxon_entities]
    _cap_taxa = _compat.extract_taxa_from_caption(caption.caption)
    _seen: set[str] = set()
    taxa: list[str] = []
    for _src in (_ent_taxa, _cap_taxa):
        for _t in _src:
            _key = _t.strip().lower()
            if not _key or _key in _seen:
                continue
            _seen.add(_key)
            taxa.append(_t)
    ocr_label_tokens = _compat.label_tokens_from_ocr(ocr_tokens)

    # 1) 默认规则分配（可回退）。
    assigned_labels = _compat.assign_panels_to_labels(panels, labels, ocr_tokens)
    neural_conf = [0.0] * len(panels)

    # Caption is a pipeline placeholder (e.g. "Auto-generated figure for
    # page 17"). We can't extract labels or species from it, and any
    # positional fallback would just tag every panel with the first
    # taxon in the placeholder string ("Auto-generated figure"). Bail
    # out with empty species for all panels — the caller can either
    # skip the figure or fall back to per-panel OCR/vision matching.
    if _compat.is_placeholder_caption(caption.caption):
        # C2 ratchet (2026-11-01): this branch returns at its end, so
        # the main-path ``matches`` below never sees it; the local name
        # is distinct so mypy's flow analysis doesn't read a redef.
        placeholder_matches: list[_compat.MatchResult] = []
        for idx, panel in enumerate(panels):
            raw_id = assigned_labels[idx] if idx < len(assigned_labels) else panel.panel_id
            panel_id = _compat._normalize_panel_label(raw_id)
            # Audit P1-4: drop panels whose label is OCR garbage
            # (single-letter ``S/A/L`` etc.) so they don't show up as
            # spurious pred rows that drag pouille F1 down. Without
            # this guard a Stage-3 over-segmentation producing 60
            # panels with the same first caption token was writing 60
            # rows all sharing panel_id="S".
            # Audit P1-4: when panel_id is OCR garbage (e.g. single-letter
            # "S/A/L"), still emit a MatchResult so no panel is silently
            # dropped.  Use panel_id=None so the caller can distinguish
            # "no label detected" from "valid label".  The main loop
            # (line 831) emits MatchResult for ALL panels regardless of
            # label validity — the placeholder branch must match that
            # behaviour to avoid losing panel data.
            if panel_id is not None and not _compat.is_valid_panel_label(panel_id):
                panel_id = None
            placeholder_matches.append(
                _compat.MatchResult(
                    paper_id=paper_id,
                    figure_id=figure_id,
                    panel_id=panel_id,
                    species=None,
                    label_text=panel_id,
                    panel_path=panel.image_path,
                    bbox=_compat._panel_bbox_corners(panel.bbox),
                    confidence=float(panel.score),
                    caption_snippet=caption.caption[:240] if caption.caption else None,
                    # 2026-09-28 (F5 / P0 traceability): classical path 同步写 caption_text,
                    # 与 LLM-first pipeline.py:2027/2909/3039 同 shape; 留 [:2000] 与已有
                    # _truncate_caption_for_llm 的 4000-token 上限同量级,留余量给 LLM 重读。
                    caption_text=caption.caption[:2000] if caption.caption else None,
                    ocr_text=None,
                    paper_metadata=paper_metadata,
                    # Phase 55 audit fix: propagate panel.panel_index so the
                    # published pipeline_panel_index is no longer permanently
                    # None. getattr guards against PanelCandidates that never
                    # had panel_index set (e.g. callers other than the
                    # classical pipeline path).
                    panel_index=getattr(panel, "panel_index", None),
                    metadata=_compat._panel_metadata(
                        panel,
                        panel_score=panel.score,
                        ocr_count=len(ocr_tokens),
                        taxon_count=len(taxon_entities),
                        figure_number=caption.figure_number,
                        page_index=caption.page_index,
                        matcher_used=False,
                        matcher_type="skipped-placeholder-caption",
                        matcher_conf=0.0,
                        caption_pairs_used=False,
                    ),
                )
            )
        return placeholder_matches

    # 1b) LLM stage-1 caption pairs drive a much more accurate panel→species
    # mapping. If we have structured (label, species) pairs from the LLM caption
    # parser, build a label→species lookup and override the order-based
    # heuristic. Falls back silently if pairs are empty or don't match.
    pair_lookup: dict[str, str] = {}
    caption_pairs_used = False
    if caption_pairs:
        for cp in caption_pairs:
            sp = getattr(cp, "species", None)
            if not sp:
                continue
            lbls = getattr(cp, "labels", None) or []
            for lbl in lbls:
                if lbl:
                    pair_lookup[str(lbl).strip()] = sp
            _compat._add_label_base_aliases(cp, pair_lookup)
        if pair_lookup:
            caption_pairs_used = True
    # Fallback: when LLM didn't run, build the same lookup via the regex
    # caption parser that LLM uses internally. This rescues the common case
    # of "figs 1-2. SpeciesA: ... figs 3-4. SpeciesB: ..." captions where the
    # old order-based heuristic was mapping every panel to taxa[0] (the
    # first species in the caption).
    if not caption_pairs_used and caption.caption:
        try:
            from ..semantic_engine import _regex_parse_caption

            regex_pairs = _regex_parse_caption(caption.caption)
            for cp in regex_pairs:
                sp = getattr(cp, "species", None)
                if not sp:
                    continue
                for lbl in getattr(cp, "labels", None) or []:
                    if lbl:
                        pair_lookup[str(lbl).strip()] = sp
                _compat._add_label_base_aliases(cp, pair_lookup)
            if pair_lookup:
                caption_pairs_used = True
        except Exception as exc:
            _compat.logger.debug("caption regex fallback failed: %s", exc)

    # 1c) Assign species. STRICT mode: only assign if the panel's label
    # (or its leading-zero-normalised form) is in the caption-derived
    # pair_lookup. We deliberately do NOT carry-forward the last seen
    # species to panels whose label is unknown — the previous carry-forward
    # behaviour wrongly tagged 14 SEM-metadata fragments on Feng 2007
    # Plate 1 as "Entactinia reticulata" just because they were sorted
    # after the panel labelled "4". When the caption has only 4 entries
    # (figs 1-4) and we detect 17 panels, the extra 13 should be None,
    # not the last seen species.
    if caption_pairs_used and pair_lookup:
        assigned_species: list[str | None] = []
        for panel_id in assigned_labels:
            matched_key = _compat._label_in_pair_lookup(panel_id, pair_lookup)
            candidate = pair_lookup[matched_key] if matched_key else None
            # 2026-09-11 caption-quality gate: validate heuristic
            # candidates the same way the LLM-first hybrid path does
            # (pipeline._llm_first hybrid fill). "Asselian and"-style
            # prose fragments die here instead of reaching
            # matches.jsonl / panel file names.
            if candidate:
                try:
                    from ..taxon import _is_valid_species

                    if not _is_valid_species(candidate):
                        _compat.logger.debug(
                            "match_panels: heuristic species candidate rejected "
                            "(not a plausible binomial): %r (panel %s)",
                            candidate,
                            panel_id,
                        )
                        candidate = None
                except Exception:  # validator unavailable → keep candidate
                    pass
            # 2026-09-15 (batch_2020 audit): the heuristic caption parse is
            # a species writer too — prose look-alikes from garbled captions
            # ("Khivach River basin" → "River basin", "Siberian abundance"
            # from a title page) reached matches.jsonl through this path
            # with only the shape validator running. Apply the non-taxon
            # plausibility gate and the genus-support gate (context: the
            # caption this layer was given).
            if candidate:
                candidate = _compat._gate_species_candidate(
                    candidate, getattr(caption, "caption", "") or "", panel_id
                )
            assigned_species.append(candidate)
    else:
        # Last-resort fallback: position-based, but DO NOT collapse the tail
        # onto taxa[0]. Any panel beyond the available species list gets
        # None (so the caller can see it's unassigned) rather than a wrong
        # first-species tag.
        # 2026-09-12: validate fallback candidates with the same binomial
        # gate as the strict path — the taxa list comes from a prose
        # entity scan and used to carry fragments like
        # "Sakmarian radiolarians".
        assigned_species = []
        for i in range(len(panels)):
            cand = taxa[i] if i < len(taxa) else None
            if cand:
                try:
                    from ..taxon import _is_valid_species

                    if not _is_valid_species(cand):
                        _compat.logger.debug(
                            "match_panels: position-fallback species candidate "
                            "rejected (not a plausible binomial): %r",
                            cand,
                        )
                        cand = None
                except Exception:  # validator unavailable → keep candidate
                    pass
            # 2026-09-15: same double gate on the position-fallback path.
            if cand:
                cand = _compat._gate_species_candidate(
                    cand, getattr(caption, "caption", "") or "", f"pos{i}"
                )
            assigned_species.append(cand)

    # 2) 可选神经图匹配。未训练权重或缺少checkpoint时跳过。
    matcher_used = False
    if use_neural_matcher and matcher_checkpoint_path:
        try:
            matcher = _compat.NeuralGraphMatcher(checkpoint_path=matcher_checkpoint_path)
            if not matcher.is_trained:
                _compat.logger.warning(
                    "Neural matcher loaded but not trained; falling back to heuristic matching."
                )
            else:
                merged_label_tokens = ocr_label_tokens or [
                    _compat.OCRToken(text=l, confidence=0.5, bbox=(0, 0, 1, 1)) for l in labels
                ]
                n_labels, n_species, n_conf = matcher.match(
                    panels=panels,
                    ocr_label_tokens=merged_label_tokens,
                    taxa=taxa,
                    image_shape=image_shape,
                )
                if any(v is not None for v in n_labels) or any(v is not None for v in n_species):
                    assigned_labels = n_labels
                    assigned_species = n_species
                    neural_conf = n_conf
                    matcher_used = True
        except Exception:
            matcher_used = False

    panel_label_tokens = {tok.text.strip(): tok for tok in ocr_label_tokens}

    matches: list[_compat.MatchResult] = []
    for idx, panel in enumerate(panels):
        raw_id = assigned_labels[idx] if idx < len(assigned_labels) else panel.panel_id
        panel_id = _compat._normalize_panel_label(raw_id)
        best_species = assigned_species[idx] if idx < len(assigned_species) else None
        # 2026-09-28 (F3): neural-matcher best_species 走中央 sanitize 兜底
        # 关键: MatchResult 是 NamedTuple 不可 mutate,必须在构造前 sanitize,
        # 通过临时 dict 走 helper,再把 keep/drop/flag 三态落到构造参数。
        _san_post_meta: dict[str, _compat.Any] = {}
        if best_species:
            _tmp: dict[str, _compat.Any] = {
                "species": best_species,
                "caption_text": caption.caption[:2000] if caption and caption.caption else None,
                "metadata": _san_post_meta,
            }
            _compat.sanitize_species_for_writer(_tmp)
            best_species = _tmp.get("species")
        # Caption-pair override: if LLM gave us a structured (label, species) map
        # and the panel's label (or its leading-zero-stripped form) is in
        # it, prefer that species over the order-based fallback.
        # Audit 2026-09-01 (architectural P0 #7): previously the condition
        # was only ``caption_pairs_used`` — meaning whenever LLM returned
        # ANY caption-pair (even one with low confidence), it would
        # overwrite the neural-matcher's result. This capped the trained
        # matcher at the regex/LLM pair_lookup ceiling, turning the neural
        # head into dead code. Now require BOTH ``caption_pairs_used`` AND
        # ``not matcher_used`` so the neural matcher is honoured when it
        # ran; the pair_lookup only fills gaps where the matcher did not.
        if caption_pairs_used and not matcher_used:
            matched_key = _compat._label_in_pair_lookup(panel_id, pair_lookup)
            if matched_key:
                candidate = pair_lookup[matched_key]
                # 2026-09-17 (parse review): pair_lookup holds RAW parser
                # values. The strict path above already gated its own
                # candidates; re-reading the ungated lookup resurrected
                # species the gates just rejected ("Foreman" surname,
                # formulae, genus-unsupported expansions). Gate here too.
                if candidate and _compat._gate_species_candidate(
                    str(candidate), caption.caption or "", panel_id
                ):
                    best_species = candidate
        ocr_text = " ".join(tok.text for tok in ocr_tokens if _compat._token_in_panel(tok, panel))
        label_text = None
        if panel_id and panel_id in panel_label_tokens:
            label_text = panel_label_tokens[panel_id].text
        confidence = float(panel.score)
        if matcher_used:
            # Phase 54 audit m12: neural-matcher branch was missing the
            # min(0.99, ...) clamp that the rule-based branch applies,
            # so a perfect (1.0) neural score leaked through and
            # polluted downstream filtering. Mirror the rule branch.
            confidence = min(
                0.99,
                max(confidence, float(neural_conf[idx]) if idx < len(neural_conf) else 0.0),
            )
        else:
            if panel_id:
                confidence += 0.08
            if best_species:
                confidence += 0.12
            if ocr_text:
                confidence += 0.03
            confidence = min(0.99, confidence)
        matches.append(
            _compat.MatchResult(
                paper_id=paper_id,
                figure_id=figure_id,
                panel_id=panel_id,
                species=best_species,
                label_text=label_text or panel_id,
                panel_path=panel.image_path,
                bbox=_compat._panel_bbox_corners(panel.bbox),
                confidence=confidence,
                caption_snippet=caption.caption[:240] if caption.caption else None,
                # 2026-09-28 (F5): 同上 classical path 写 caption_text,见 1002 处注释
                caption_text=caption.caption[:2000] if caption.caption else None,
                ocr_text=ocr_text or None,
                paper_metadata=paper_metadata,
                # Phase 55 audit fix: propagate panel.panel_index so
                # pipeline_panel_index is no longer permanently None.
                panel_index=getattr(panel, "panel_index", None),
                metadata={
                    **_compat._panel_metadata(
                        panel,
                        panel_score=panel.score,
                        ocr_count=len(ocr_tokens),
                        taxon_count=len(taxon_entities),
                        figure_number=caption.figure_number,
                        page_index=caption.page_index,
                        matcher_used=matcher_used,
                        matcher_type="neural-graph" if matcher_used else "heuristic",
                        matcher_conf=neural_conf[idx] if idx < len(neural_conf) else 0.0,
                        caption_pairs_used=caption_pairs_used,
                    ),
                    **_san_post_meta,
                },
            )
        )

    if not matches and (taxa or labels):
        # Audit P1-4 (pouille over-segmentation): the placeholder
        # panel_id below used to be ``labels[0]`` unconditionally,
        # so a Stage-3 over-segmentation that produced, say, 60 panels
        # all with the same first caption-token label ended up writing
        # 60 rows sharing panel_id="S" or panel_id="A" — polluting the
        # pred set and dragging pouille2014 string-match F1 from 100%
        # to 0%. The fix validates ``labels[0]`` against
        # ``is_valid_panel_label``; if invalid, fall through to None
        # so the eval treats it as no-pred instead of bad-pred.
        first_label = labels[0] if labels else None
        if first_label and not _compat.is_valid_panel_label(first_label):
            first_label = None
        # 2026-09-12: validate the fallback species like every other
        # writer — prose fragments ("After", "Sel") landed here because
        # the taxa list came from an unfiltered caption scan.
        fallback_species = taxa[0] if taxa else None
        if fallback_species:
            try:
                from ..taxon import _is_valid_species as _ivs_fb

                if not _ivs_fb(fallback_species):
                    _compat.logger.debug(
                        "no-panel fallback species rejected: %r",
                        fallback_species,
                    )
                    fallback_species = None
            except Exception:
                pass
        # 2026-09-28 (F3): no-panel fallback species 走中央 sanitize 兜底
        # MatchResult 不可 mutate species kwarg,构造前 sanitize 通过临时 dict
        _fb_post_meta: dict[str, _compat.Any] = {}
        if fallback_species:
            _tmp_fb: dict[str, _compat.Any] = {
                "species": fallback_species,
                "caption_text": caption.caption[:2000] if caption and caption.caption else None,
                "metadata": _fb_post_meta,
            }
            _compat.sanitize_species_for_writer(_tmp_fb)
            fallback_species = _tmp_fb.get("species")
        matches.append(
            _compat.MatchResult(
                paper_id=paper_id,
                figure_id=figure_id,
                panel_id=first_label,
                species=fallback_species,
                label_text=first_label,
                panel_path=None,
                bbox=None,
                confidence=0.35,
                caption_snippet=caption.caption[:240] if caption.caption else None,
                # 2026-09-28 (F5): 同上 classical path 写 caption_text,见 1002 处注释
                caption_text=caption.caption[:2000] if caption.caption else None,
                # 2026-09-28 (F3): 把 sanitize 的 flag/drop 状态写到 metadata
                metadata=dict(_fb_post_meta),
                # Phase 55 audit fix: no PanelCandidate exists in this path
                # (it is a pure fallback when match_panels produced no
                # results), so panel_index stays None — but the field must
                # still be present so MatchResult.to_dict() is consistent.
            )
        )
    return matches
