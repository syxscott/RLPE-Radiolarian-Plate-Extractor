from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


def _dedup_enabled(config: Any) -> bool:
    """Specimen-level outputs keep one row per panel unless explicitly opted in."""
    return bool(getattr(config, "extra", {}).get("dedup_species_panels", False))


class FinalizeFilterMixin:
    if TYPE_CHECKING:
        _STUB_PANEL_IDS: Any
        _apply_review_corrections: Any
        _apply_scope_and_taxon_flags: Any
        _cleanup_orphan_panel_dirs: Any
        _dedup_species_panels: Any
        _enrich_geology_and_summaries: Any
        _humanize_output_directories: Any
        _recalculate_finalize_confidence: Any
        _rename_panel_images_to_species: Any
        _stamp_finalize_sample_ids: Any
        _stamp_review_and_confidence: Any
        config: Any

    @staticmethod
    def _filter_classical_hallucinations(
        matches: list,
        caption,
        paper_id: str,
        figure_id: str,
    ) -> list:
        """Round 12 (Bug 7): drop classical-path rows whose panel_id
        is not in the caption-derived pair set.

        The classical branch emits one row per segmented panel. When
        the segmenter over-segments a plate (e.g. Pouille 2014 pl02
        has 19 panel regions but the caption only mentions 9 species)
        and OCR mis-reads the printed labels, the resulting rows
        include phantom panel_ids like ``10a``/``10b``/``11b``/``11c``
        that the caption never lists. Pre-fix these rows leaked into
        ``matches.jsonl`` and inflated the row count from the actual
        ~6 visible panels to 11+.

        Strategy: re-use the same caption-derived pair_lookup used
        by the LLM-first branch (round 11 Bug 2 fix) and the
        ``_label_in_caption`` predicate. Tolerant of OCR variants
        (1 vs 1a vs 01) so legitimate sub-ids (5b, 6b, 10a) survive.

        Edge case: the classical branch is taken when LLM stage 1
        failed (so ``llm_caption_pairs`` is empty). In that case we
        call ``_regex_parse_caption`` directly on the caption text to
        recover the caption-derived labels. If both sources are empty
        (no caption text at all), we skip the filter — without a
        caption we have no ground truth to compare against.
        """
        import re as _re_hallu2

        # Build caption-derived label set. Try LLM stage 1 first
        # (already computed in this call), fall back to regex.
        pair_lookup: dict[str, str] = {}
        # Caller passes llm_caption_pairs via closure; if empty, regex
        # parser is the second source.
        from ..association import _add_label_base_aliases as _alias_bases
        from ..semantic_engine import _regex_parse_caption as _regex2

        try:
            for cp in _regex2(caption.caption or ""):
                for lbl in cp.labels or []:
                    pair_lookup.setdefault(lbl.strip(), cp.species)
                # 2026-10-25 (round-6 P1): mirror the association-layer
                # rescue — a caption key "14b" must also admit a panel
                # whose printed label OCR-read as "14". Without the
                # base alias this filter deleted exactly the rows the
                # matcher had deliberately paired via the alias.
                _alias_bases(cp, pair_lookup)
        except Exception:
            # 2026-10-24 (code audit): a caption-parser crash silently
            # emptied the label set — the hallucination filter then ran
            # with no ground truth and could not reject phantom panel
            # ids. Surface it (the range-expansion fallback below still
            # applies).
            _compat.logger.warning(
                "Caption pair regex parse failed; hallucination filter falls back to range expansion",
                exc_info=True,
            )

        if not pair_lookup:
            # 2026-09-14 (CI round12 regression): range-only captions
            # like "figs 1-9." legitimately yield NO species from the
            # caption parser (parser no longer emits garbage species
            # like "Sample"), but this filter only needs the LABEL SET
            # to reject phantom panel_ids. Expand the first bounded
            # numeric range so filtering still applies to captions
            # without parseable species clauses. \b\d{1,2}\b refuses to
            # match inside 4-digit numbers, so page/year ranges
            # ("947-1093", "2020-2021") cannot fire it.
            m = _re_hallu2.search(r"\b(\d{1,2})\s*[-\u2013]\s*(\d{1,2})\b", caption.caption or "")
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                if 0 < lo < hi <= 99:
                    pair_lookup = {str(n): None for n in range(lo, hi + 1)}

        if not pair_lookup:
            return matches  # No caption to filter against — keep all.

        caption_labels: set[str] = set()
        for lbl in pair_lookup.keys():
            n = _compat._normalize_panel_label(lbl) or lbl
            caption_labels.add(n.strip().lower())

        def _label_in_caption2(n: str) -> bool:
            nn = (n or "").strip().lower()
            if not nn:
                return False
            if nn in caption_labels:
                return True
            m = _re_hallu2.match(r"^(\d+)", nn)
            if m and m.group(1) in caption_labels:
                return True
            m = _re_hallu2.match(r"^([A-H])", nn, _re_hallu2.IGNORECASE)
            if m and m.group(1).lower() in caption_labels:
                return True
            return False

        return [m for m in matches if _label_in_caption2(getattr(m, "panel_id", None) or "")]

    def _finalize_rows(
        self,
        rows: list[dict[str, Any]],
        pdf_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Round 11 post-processing for one paper's emitted rows.

        ``pdf_path`` (F16) feeds the paper short-name builder for the
        panel-image rename: when paper_metadata.authors is garbage
        (GROBID sometimes captures a subtitle instead of author
        names, e.g. Soeka 2019 → "(Spesies Baru Radiolaria ...)"),
        the PDF filename stem is used instead.

        Three bug fixes in one pass:

          Bug 1 (panel_id dup with different panel_path): the
            segmenter over-segments real panels and OCR mis-reads
            their labels, so multiple distinct crops end up with the
            same (figure_id, panel_id). Consumers aggregating on
            ``(figure_id, panel_id)`` see them as one panel but our
            rows.jsonl emits N copies. Fix: dedup by (figure_id,
            panel_id) keeping the highest-confidence row. Ties broken
            by panel_score, then row index.

          Bug 3 (MAP_CONTEXT / RANGE_CHART / _ingestion_*): these
            are stub rows from ``_process_map`` / ``_process_range_chart``
            / ingestion-failure paths. Their metadata has been copied
            into the real panel rows by the cross-link pass, so the
            stubs themselves can be safely dropped from ``results``
            without losing information. Without this, eval sees them
            as fake panels with ``species=None``.

          Bug 4 (empty species, no panel_path): when LLM-first path
            returns a row with ``species=None`` AND no ``panel_path``
            (caption-parser-only row that didn't get a match), the row
            carries no signal. Drop it.

          Bug 6 (invalid panel_id format): the parser occasionally
            emits multi-label strings like ``"10, 11"``. The round-9
            panel_id shape regex requires 1-3 digits + optional
            trailing letter — anything that fails the regex is
            almost certainly a parser artifact. Drop these rows.

        Order matters: dedup first (so a duplicate is treated as a
        single row), then drop heuristic noise rows (Phase 1.5) and
        finally drop stubs/invalids.
        """
        # audit 2026-07-31 / 2026-12-14 (pipeline_b P2-6): apply human review
        # corrections to the RAW rows, i.e. before the dedup and Phase-1.5
        # filters below. The overlay used to run on the surviving list only, so a
        # correction whose target had been de-duplicated away (two rows for the
        # same (figure_id, panel_id)) or dropped for low confidence could never
        # take effect: automatic filtering outranked a human decision. Overlaying
        # first also lets the corrected species / label participate in the keys
        # those filters use.
        rows = self._apply_review_corrections(rows)

        # Phase 1 / 1.5: deduplicate and remove low-signal heuristic rows.
        deduped, real_count, stub_count = self._dedup_finalize_rows(rows)
        # Phase 2: sanitize species and reject malformed or empty rows.
        kept, n_species_dropped, n_species_flagged = self._sanitize_finalize_rows(
            deduped, real_count
        )
        # Phase 3: stubs. Cross-link / range-chart linking pass has
        # already merged stub content (location names, range info)
        # into real rows' metadata.matched_location / geology_links.
        # The stub row itself has no species, no real panel_id, and
        # would pollute eval as a fake panel — drop it entirely.
        dropped_stubs = stub_count
        if dropped_stubs:
            _compat.logger.debug(
                "Finalize rows: dropped %d stub rows (MAP_CONTEXT / RANGE_CHART / _ingestion_*)",
                dropped_stubs,
            )

        # Phase 3: enrich identifiers, geology and review evidence.
        self._stamp_finalize_sample_ids(kept)
        self._enrich_geology_and_summaries(kept)
        self._recalculate_finalize_confidence(kept)
        self._humanize_output_directories(kept, pdf_path)
        self._rename_panel_images_to_species(kept, pdf_path)

        # 2026-09-12 (species-panel dedup): when the SAME species with
        # IDENTICAL geology data is linked to many panel images (one
        # plate, many specimens of one species — Bragin Plate 1 figs
        # 12-17 are six G. algidum panels), keep only the FIRST image
        # as the table association; the remaining images move to
        # metadata["additional_panel_paths"] so nothing is lost — the
        # files stay on disk and stay reachable from the single row.
        if (getattr(self, "config", None) is not None) and _dedup_enabled(self.config):
            kept = self._dedup_species_panels(kept)

        # 2026-09-17 (v4 67-paper visual audit): paper-scope + non-plate +
        # non-radiolarian flags. All three stamp needs_review instead of
        # dropping (user decision 2026-09-16: keep rows, flag them).
        kept = self._apply_scope_and_taxon_flags(kept)

        self._stamp_review_and_confidence(kept)

        self._cleanup_orphan_panel_dirs(rows, kept)

        return kept

    def _dedup_finalize_rows(
        self, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Split stubs, deduplicate real rows, and drop heuristic noise."""
        # Phase 1: dedup by (figure_id, panel_id) keeping best row.
        # Skip stub panel_ids — they should be unique (one per figure)
        # but they shouldn't shadow real panel rows. We dedup them
        # separately.
        real_rows: list[dict[str, Any]] = []
        stub_rows: list[dict[str, Any]] = []
        for r in rows:
            if r.get("panel_id") in self._STUB_PANEL_IDS:
                stub_rows.append(r)
            else:
                real_rows.append(r)

        # Phase 59 (Bug 2.4): split real_rows by panel_id presence.
        # ``(figure_id, panel_id=None)`` collapses multiple distinct
        # no-panel rows (caption-parser, layout-only fallback,
        # OD-unpaired stub) into one when keyed on
        # ``(figure_id, panel_id)``. We dedup None-rows separately
        # using ``(figure_id, bbox_tuple, species, panel_index)`` so
        # distinct rows survive.
        none_panel_rows: list[dict[str, Any]] = []
        keyed_rows: list[dict[str, Any]] = []
        for r in real_rows:
            if r.get("panel_id") is None:
                none_panel_rows.append(r)
            else:
                keyed_rows.append(r)

        def _none_panel_key(r: dict[str, Any]) -> tuple:
            """Dedup key for panel_id=None rows: figure + bbox +
            species + panel_index. Two rows with the same key are
            true duplicates; distinct keys represent distinct
            no-panel observations that must be preserved."""
            bbox = r.get("bbox")
            return (
                r.get("figure_id", ""),
                tuple(bbox) if isinstance(bbox, (list, tuple)) else bbox,
                r.get("species"),
                (r.get("metadata") or {}).get("panel_index"),
            )

        best_by_key: dict[tuple, dict[str, Any]] = {}
        # Phase 59 (Bug 2.4): mixed key types — keyed rows use
        # ``(figure_id, panel_id)``; None-panel rows use the richer
        # ``_none_panel_key`` tuple. Python tuples are structural so
        # the two never collide.
        # Phase A: keyed rows — original (figure_id, panel_id) dedup.
        for r in keyed_rows:
            key = (r.get("figure_id", ""), r.get("panel_id"))
            cur = best_by_key.get(key)
            if cur is None:
                best_by_key[key] = r
                continue
            r_conf = float(r.get("confidence") or 0.0)
            c_conf = float(cur.get("confidence") or 0.0)
            if r_conf > c_conf:
                best_by_key[key] = r
            elif r_conf == c_conf:
                r_score = float((r.get("metadata") or {}).get("panel_score") or 0.0)
                c_score = float((cur.get("metadata") or {}).get("panel_score") or 0.0)
                if r_score > c_score:
                    best_by_key[key] = r

        # Phase B: dedup None-panel rows by (figure_id, bbox, species,
        # panel_index). Distinct keys mean distinct rows that must
        # survive (Bug 2.4 fix).
        for r in none_panel_rows:
            key = _none_panel_key(r)
            cur = best_by_key.get(key)
            if cur is None:
                best_by_key[key] = r
                continue
            r_conf = float(r.get("confidence") or 0.0)
            c_conf = float(cur.get("confidence") or 0.0)
            if r_conf > c_conf:
                best_by_key[key] = r
            elif r_conf == c_conf:
                r_score = float((r.get("metadata") or {}).get("panel_score") or 0.0)
                c_score = float((cur.get("metadata") or {}).get("panel_score") or 0.0)
                if r_score > c_score:
                    best_by_key[key] = r

        deduped = list(best_by_key.values())

        # Phase 1.5: drop heuristic-fallback rows with very low
        # confidence. These are rule-pipeline emissions when the LLM
        # refuses (LLM API error). They pollute F1 denominators
        # with no signal.
        # 9/70 rows in Bandini 2011 E2E test had conf<0.30 +
        # heuristic matcher; dropping them cleaned F1 by ~5 pp
        # without breaking real matches.
        # We only drop when ``llm_used`` is False (LLM was not
        # tried) — if the LLM was tried but the rule pipeline was
        # the fallback, low confidence is still meaningful and may
        # reflect a genuinely hard case.
        def _matcher_type_of(r: dict[str, Any]) -> str:
            """Look up ``matcher_type`` from the row or its metadata.

            The canonical location is ``metadata.matcher_type`` but
            tests and some legacy callers pass it at the top level.
            """
            return r.get("matcher_type") or (r.get("metadata") or {}).get("matcher_type") or ""

        before_noise = len(deduped)
        deduped = [
            r
            for r in deduped
            if not (
                float(r.get("confidence") or 0.0) < 0.30
                and _matcher_type_of(r) == "heuristic"
                and not (
                    (r.get("metadata") or {}).get(
                        "llm_used", (r.get("metadata") or {}).get("gemma_used", False)
                    )
                )
            )
        ]
        if before_noise - len(deduped):
            _compat.logger.info(
                "Heuristic noise filter dropped %d low-confidence rows",
                before_noise - len(deduped),
            )
        return deduped, len(real_rows), len(stub_rows)

    def _sanitize_finalize_rows(
        self, deduped: list[dict[str, Any]], real_count: int
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Sanitize species values and reject malformed or empty rows."""
        import re as _re_stub

        # 2026-10-25 (round-6 P2): "0a"/"0b" added — association's
        # _PANEL_LABEL_SHAPE deliberately accepts them (some Triassic
        # papers label transitional top-of-plate panels 0a/0b), but
        # this finalize gate silently dropped those rows.
        SHAPE = _re_stub.compile(r"^(?:[A-H]|[1-9]\d{0,2}[a-z]?|0[a-z]?)$")
        # 2026-12-20 live-test fix: modern plates label panels across the
        # whole alphabet and with compound tags (J, K1, Q2, P, L-O). Those
        # labels are caption- or LLM-derived, not OCR noise. Accept the
        # extended shape ONLY when the row's provenance says so; OCR-derived
        # rows keep the strict legacy SHAPE.
        EXTENDED_LABEL_SHAPE = _re_stub.compile(r"^(?:[A-Z]|[A-Z]{1,2}\d{1,2}[a-z]?)$")
        # Phase 2: drop empty-signal rows and invalid panel_ids.
        # Phase 59 (Bug 2.4): panel_id=None is now a *valid* category
        # (e.g. caption-parser rows, layout-only fallbacks, OD-unpaired
        # figure stubs). Drop only rows where panel_id is a string
        # but fails the SHAPE check.
        #
        # 2026-09-26 (production audit P1): before those checks, run
        # every species value through the central sanitizer.  Several
        # writers (stage-4 merge, stage-4.5 vision, LLM fallback,
        # no-panel association fallback, neural-matcher overwrite)
        # bypass _species_candidate_rejected, so the Ubuntu production
        # export carried table-header words, watermark text, LLM
        # verdict echoes and family names in the species field.
        # Class-based rules only — see taxon.sanitize_species_value.
        kept: list[dict[str, Any]] = []
        n_species_dropped = n_species_flagged = 0
        _title_bad: dict[str, bool] = {}
        for r in deduped:
            # 2026-09-26 (production audit P2): the journal row path
            # never passed through converters' cleanup_paper_metadata,
            # so cover-sheet garbage (PII lines, filenames, bullets)
            # landed verbatim in ~1.5k production titles. Null it here
            # (honest missing) — memoized per paper, rows of one paper
            # share the same paper_metadata object.
            pm = r.get("paper_metadata")
            if isinstance(pm, dict) and pm.get("title"):
                pidx = str(r.get("paper_id") or "")
                if pidx not in _title_bad:
                    _title_bad[pidx] = _compat.looks_like_garbage_title(str(pm["title"]))
                if _title_bad[pidx]:
                    pm["title"] = None
            sp_raw = r.get("species")
            # 2026-10-24 (live validation, Afanasieva 2021): rows whose
            # caption was SYNTHESIZED from systematic-section mentions
            # carry an in-band marker emitted by the caption collector.
            # The synthesized "Plate N" caption is paired by plate
            # NUMBER, and Russian-journal papers number their in-text
            # plate references independently of the journal's figure
            # numbering, so the pairing can attach the wrong species
            # list to a real plate (observed: a Fig. 4 Nazarovispongus
            # plate attributed "Kozurispongus rotundatus", conf 0.99,
            # from the synthesized Plate 4 caption). Synthesized- and
            # backfilled-caption rows are reviewable, never silent.
            _cap_text = f"{r.get('caption_text') or ''}\n{r.get('caption_snippet') or ''}"
            if "(Reconstructed from systematic descriptions)" in _cap_text:
                _syn_md = r.setdefault("metadata", {})
                _compat.flag_review(_syn_md, "synthesized_caption")
            elif "(systematic backfill)" in _cap_text:
                _syn_md = r.setdefault("metadata", {})
                _compat.flag_review(_syn_md, "backfilled_caption_items")
            if sp_raw:
                _san = _compat.sanitize_species_value(
                    str(sp_raw), caption=r.get("caption_snippet") or ""
                )
                if _san.action == "drop":
                    n_species_dropped += 1
                    md = r.setdefault("metadata", {})
                    md["species_dropped_reason"] = _san.reason
                    r["species"] = None
                elif _san.action == "flag":
                    n_species_flagged += 1
                    md = r.setdefault("metadata", {})
                    md.setdefault("needs_review", True)
                    reasons = list(md.get("review_reasons") or [])
                    if _san.reason not in reasons:
                        reasons.append(_san.reason)
                    md["review_reasons"] = reasons
                else:
                    r["species"] = _san.species
            # 2026-10-24 (audit): every LLM-sourced row must carry the model
            # identity even when backend telemetry didn't land on the row
            # (vote paths, quota errors, older backends) — post-hoc
            # adjudication of a suspected hallucination needs to know WHICH
            # model produced the read. Fill from the configured model name.
            _fm_md = r.get("metadata") or {}
            if str(_fm_md.get("extraction_method") or "").startswith("llm") and not _fm_md.get(
                "llm_model_version"
            ):
                _cfg_model = None
                if getattr(self, "config", None) is not None:
                    _cfg_model = (getattr(self.config, "extra", {}) or {}).get("llm_model")
                if _cfg_model:
                    _fm_md2 = r.setdefault("metadata", {})
                    _fm_md2.setdefault("llm_model_version", str(_cfg_model))
            # 2026-11-24: the prompt registry version is written into every
            # LLM result's telemetry but never reached the row — the
            # telemetry subset forwards only request id / model / usage,
            # and the ``_telemetry`` dict itself is stripped as an
            # underscore key. Output drift can't be correlated with a
            # prompt revision without it.
            if (
                str(_fm_md.get("extraction_method") or "").startswith("llm")
                or _fm_md.get("llm_model_version")
                or _fm_md.get("llm_request_id")
            ):
                r.setdefault("metadata", {}).setdefault(
                    "llm_prompt_version", _compat.get_prompt_registry_version()
                )
            pid = r.get("panel_id")
            # Phase 59: only drop rows whose panel_id is a malformed
            # STRING (not a None — None is now allowed through).
            _pid_label_provenance = False
            if isinstance(pid, str):
                _md_pid = r.get("metadata") or {}
                _pid_src = str(_md_pid.get("panel_id_source") or "")
                _cap_pid = str(_md_pid.get("caption_panel_id") or "")
                _ext_method = str(_md_pid.get("extraction_method") or "")
                _pid_label_provenance = bool(
                    _pid_src
                    in {
                        "llm_first",
                        "caption",
                        "phase67_segmentation_recovery",
                    }
                    or (_cap_pid and _cap_pid.strip().lower() == pid.strip().lower())
                    or _ext_method.startswith("llm")
                )
            # Figure-level vision stubs (GEO_VISION_* / SCHEMATIC_*) carry
            # deliberate non-panel ids and no panel_path. They describe a map /
            # column / reconstruction figure and must survive finalize; the
            # shape and empty-signal gates below exist for OCR junk only.
            _is_non_species_stub = _compat.is_non_species_stub_row(r)
            if (
                pid is not None
                and not _is_non_species_stub
                and (
                    not isinstance(pid, str)
                    or not (
                        SHAPE.fullmatch(pid.strip())
                        or (_pid_label_provenance and EXTENDED_LABEL_SHAPE.fullmatch(pid.strip()))
                    )
                )
            ):
                _compat.logger.debug(
                    "Drop row with invalid panel_id=%r (fig=%s)",
                    pid,
                    r.get("figure_id"),
                )
                continue
            # Skip rows with no signal: no species AND no panel_path.
            # (Stub rows already filtered in Phase 1; this catches
            # LLM-first rows where LLM said "not a radiolarian" and
            # the caption-parser couldn't fill in a species either.)
            if not r.get("species") and not r.get("panel_path"):
                # P2-7 fix: preserve ingestion-failed stubs (they have
                # ingestion_warning=True in metadata so they appear in
                # run_output.warnings even when species/panel_path are empty).
                # 2026-12-20 live-test fix: also preserve figure-level vision
                # stubs (paleogeographic map / strat column / schematic) —
                # their signal lives in metadata, not in species/panel_path.
                if not ((r.get("metadata") or {}).get("ingestion_warning") or _is_non_species_stub):
                    _compat.logger.debug(
                        "Drop empty row (no species, no panel_path): fig=%s pid=%s",
                        r.get("figure_id"),
                        pid,
                    )
                    continue
            kept.append(r)

        dropped_real = real_count - len(kept)
        if dropped_real:
            _compat.logger.info(
                "Finalize rows: dropped %d invalid/empty/duplicate rows; kept %d",
                dropped_real,
                len(kept),
            )
        if n_species_dropped or n_species_flagged:
            _compat.logger.info(
                "Finalize rows: species sanitizer dropped %d value(s), flagged %d row(s) for review",
                n_species_dropped,
                n_species_flagged,
            )
        return kept, n_species_dropped, n_species_flagged
