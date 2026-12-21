from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")

from pathlib import Path
from typing import Any


class FinalizeMixin:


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
        self._rename_panel_images_to_species(kept, pdf_path)

        # 2026-09-12 (species-panel dedup): when the SAME species with
        # IDENTICAL geology data is linked to many panel images (one
        # plate, many specimens of one species — Bragin Plate 1 figs
        # 12-17 are six G. algidum panels), keep only the FIRST image
        # as the table association; the remaining images move to
        # metadata["additional_panel_paths"] so nothing is lost — the
        # files stay on disk and stay reachable from the single row.
        if (getattr(self, "config", None) is not None) and self.config.extra.get(
            "dedup_species_panels", True
        ):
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
        # We only drop when ``gemma_used`` is False (LLM was not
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
                and not (r.get("metadata") or {}).get("gemma_used", False)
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
        # writers (stage-4 merge, stage-4.5 vision, gemma fallback,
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
                _san = _compat.sanitize_species_value(str(sp_raw), caption=r.get("caption_snippet") or "")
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

    def _stamp_finalize_sample_ids(self, kept: list[dict[str, Any]]) -> None:
        """Stamp canonical panel ids and specimen/sample identifiers."""
        # Audit 2026-09-05 (tier3-A4/A5): stamp per-panel identifiers
        # that the schema declares but no stage produced.
        #
        # canonical_panel_id: the image-evidence ``printed_panel_id``
        # wins (pixel-level OCR of the printed panel label), otherwise
        # the caption-derived ``caption_panel_id``. When neither exists
        # the converter (``panel_record_from_match``) keeps its legacy
        # ``match.panel_id`` fallback, so we don't stamp anything here.
        #
        # sample_id / sample_ids: ``PanelRecord.sample_id`` reads
        # ``metadata["sample_id"]`` but nothing wrote it, so the field
        # was always None while the top-level ``samples`` view (built
        # by the converter from the same captions) carried the data.
        # "loc"-kind tokens are excluded — they are place names, not
        # specimen identifiers.
        from ..sample_id_extractor import (
            extract_sample_code_ids as _extract_sample_code_ids,
        )
        from ..sample_id_extractor import extract_sample_ids as _extract_sample_ids

        for r in kept:
            md = r.setdefault("metadata", {})
            if not md.get("canonical_panel_id"):
                canonical = md.get("printed_panel_id") or md.get("caption_panel_id")
                if canonical:
                    md["canonical_panel_id"] = str(canonical)
            if not (md.get("sample_id") or md.get("sample_ids")):
                snippet = r.get("caption_snippet") or ""
                if snippet:
                    # Code-form values first (underscore-inclusive, e.g.
                    # "B_DP2"); base extractor values that are mere
                    # truncations of a collected value ("B") are dropped.
                    code_vals = [s.value for s in _extract_sample_code_ids(snippet) if s.value]
                    # 2026-09-14 (Boughdiri): the base extractors miss
                    # bare letter-prefixed sample codes like CH4 / MB4
                    # (CH4 also happens to be a chemical formula, but in
                    # a plate caption context the letter-run+digit token
                    # is the sampling identifier). Scan generically; the
                    # specimen-number demotion below keeps pure digits
                    # from winning, and every candidate stays visible in
                    # sample_ids for operator review.
                    import re as _re_code

                    # 2026-10-24 (live validation): allow a second "-<digits>"
                    # block so hyphenated field samples ("KR01-06") keep
                    # their hole/subsample level — the previous pattern
                    # truncated them to "KR01", silently merging distinct
                    # samples. The converter-level prefix-list pattern
                    # already accepted the second block; this generic scan
                    # now agrees with it.
                    for _cm in _re_code.finditer(
                        r"\b([A-Z]{1,3})(\d{1,4}(?:\.\d+)?)(?:-(\d{1,4}))?\b", snippet
                    ):
                        _cand = (
                            _cm.group(1)
                            + _cm.group(2)
                            + (f"-{_cm.group(3)}" if _cm.group(3) else "")
                        )
                        if (
                            _cand not in {v.split("_", 1)[-1] for v in code_vals if "_" in v}
                            and _cand not in code_vals
                        ):
                            code_vals.append(_cand)
                    lowered = {v.casefold() for v in code_vals}
                    ids: list[str] = list(code_vals)
                    # 2026-09-14 (P2b): the base extractor can emit bare
                    # prose words ("sample number" → value "number") that
                    # survive its own stopword table on some shapes. They
                    # are not identifiers — drop them here.
                    from ..sample_id_extractor import (
                        _SAMPLE_CODE_STOPWORDS as _sample_stopwords,
                    )

                    for s in _extract_sample_ids(snippet):
                        if s.kind not in ("sample", "id") or not s.value:
                            continue
                        if s.value.strip().casefold() in _sample_stopwords:
                            continue
                        key = s.value.casefold()
                        if key in lowered or any(k.startswith(key) for k in lowered):
                            continue
                        lowered.add(key)
                        ids.append(s.value)
                    if ids:
                        # 2026-09-14 (Boughdiri sample_id fix): specimen
                        # numbers ("specimen 7" / bare digits) are the
                        # plate-internal photo number, NOT the sample —
                        # demote them below any letter-bearing sample
                        # code (CH4, MB4, Mg-100) so sample_id resolves
                        # to the real sampling identifier.
                        def _is_specimen_like(v: str) -> bool:
                            import re as _re_s

                            return (
                                bool(_re_s.match(r"^(R_)?specimen[ _]?\d+$", v, _re_s.I))
                                or v.isdigit()
                            )

                        ids = sorted(ids, key=_is_specimen_like)
                        md["sample_ids"] = ids
                        md["sample_id"] = ids[0]
                        # 2026-09-12 (geology linkage): propagate the
                        # row-level sample onto every geology link so
                        # ``geology_contexts_from_matches`` can fill
                        # GeologyContextRecord.sample_id — the field
                        # existed in the schema but no producer ever
                        # wrote it, leaving every context unjoined.
                        for gl in md.get("geology_links") or []:
                            if isinstance(gl, dict):
                                gl.setdefault("sample_id", ids[0])

    def _recalculate_finalize_confidence(self, kept: list[dict[str, Any]]) -> None:
        """Recalculate confidence from row evidence and flag review needs."""
        # audit 2026-07-31: low-confidence rows must be flagged for
        # review. A confidence < 0.5 row previously shipped with
        # needs_review=0 — half-trusted data flowed into the research
        # chain unmarked (real runs: 18/36 rows < 0.5, zero flagged).
        for r in kept:
            try:
                conf = float(r.get("confidence") or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            # 2026-09-12 (confidence recalibration): the exported value
            # used to be whatever the last writer left — the Stage-4
            # prompt cap (0.55), 0.0 from hybrid-added rows (which then
            # escaped the review flag since the rule is 0.0 < conf), or
            # the panel-detection score. Recompute from the row's own
            # evidence, strongest first:
            #   Stage 4.5 per-panel vision > Stage 4 LLM match >
            #   strict caption-pair match > detection score.
            # Evidence that DISAGREES with the row's species (LLM said X,
            # caption said Y) is ignored; evidence never lowers conf.
            md = r.setdefault("metadata", {})
            _sp_now = (r.get("species") or "").strip()
            _sp_low = _sp_now.lower()
            _evidence: list[float] = []
            _lp = md.get("llm_per_panel") or {}
            if isinstance(_lp, dict):
                _lp_conf = _lp.get("confidence")
                _lp_sp = (_lp.get("species") or "").strip().lower()
                if isinstance(_lp_conf, (int, float)) and _sp_now and _lp_sp == _sp_low:
                    _evidence.append(float(_lp_conf))
            _s4 = md.get("llm_stage4") or {}
            if isinstance(_s4, dict):
                _s4_conf = _s4.get("confidence")
                _s4_sp = (_s4.get("species") or "").strip().lower()
                if isinstance(_s4_conf, (int, float)) and _sp_now and _s4_sp == _sp_low:
                    _evidence.append(float(_s4_conf))
            if not _evidence and md.get("caption_pairs_used") and _sp_now:
                _pair_confs = [
                    cp.get("confidence")
                    for cp in (r.get("caption_pairs") or [])
                    if isinstance(cp, dict) and isinstance(cp.get("confidence"), (int, float))
                ]
                if _pair_confs:
                    _evidence.append(max(_pair_confs))
            if _evidence:
                conf = max([conf] + _evidence)
                r["confidence"] = round(min(0.99, conf), 4)
            elif _sp_now and conf == 0.0:
                # hybrid-added rows: caption parse existed but the row
                # carried 0.0 — give it the caption-evidence floor so the
                # review rule (0.0 < conf < 0.5) can see it.
                conf = 0.4
                r["confidence"] = 0.4
            # 2026-09-12 observability: a row with no caption text at all
            # (e.g. caption-band OCR died on an oversized scan) can never
            # carry a species — mark it so the gap is visible in exports
            # instead of a silent "species: null".
            has_caption_text = bool((r.get("caption_snippet") or "").strip()) or bool(
                (r.get("ocr_text") or "").strip()
            )
            if not has_caption_text:
                md = r.setdefault("metadata", {})
                _compat.flag_review(md, "missing_caption_text")
            # F19 production review: heuristic-fallback rows with a
            # low-confidence species are frequently OCR misreads of
            # non-Latin text (Cyrillic-latinised garbage like
            # "HAKOmJeHMA taKTHYeCKHX" from Soviet-language papers).
            # Keep the row but flag it for review — never silently
            # present it as extraction-grade data.
            md0 = r.get("metadata") or {}
            if (
                (md0.get("extraction_method") or "") == "heuristic"
                and (r.get("species") or "").strip()
                and 0.0 < conf < 0.7
            ):
                md = r.setdefault("metadata", {})
                _compat.flag_review(md, "heuristic_low_conf_species")
            if 0.0 < conf < 0.5:
                md = r.setdefault("metadata", {})
                _compat.flag_review(md, "low_confidence")


    def _rename_panel_images_to_species(
        self, rows: list[dict[str, Any]], pdf_path: _compat.Path | None
    ) -> None:
        """F15: rename panel images to include species / paper / author + year.

        A file named "Bandini_2011_Dictyomitra_formosa_panel_05.png" is immediately
        identifiable without cross-referencing the JSONL. Species=None or empty keeps
        the original name; rename failures are logged and the original is kept.
        """
        # F15 (audit 2026-09-08): rename panel images to include their
        # species name. The user requested this for database building —
        # a file named "Dictyomitra_formosa_panel_05.png" is immediately
        # identifiable without cross-referencing the JSONL.
        #
        # Naming: {paper_short}_{safe_species}_{original_basename}
        #   e.g. "Bandini_2011_Dictyomitra_formosa_panel_05.png"
        # The paper short name (first author + year) is extracted from
        # paper_metadata so images from different papers are clearly
        # distinguishable in a flat database directory.
        # Species=None or empty → keep original name (no rename).
        # Rename failures (permissions, path too long) are logged and
        # the original name is kept.

        # Build per-paper short names (first author + year) once.
        paper_short_names: dict[str, str] = {}
        for r in rows:
            pid = r.get("paper_id") or ""
            if pid in paper_short_names:
                continue
            pm = r.get("paper_metadata") or {}
            paper_short_names[pid] = self._paper_short_name(pm, pdf_path)

        for r in rows:
            sp = (r.get("species") or "").strip()
            pp = r.get("panel_path")
            # 2026-09-11 None-string guard: a literal "None"/"null" from
            # an LLM response is NOT a species — renaming the panel to
            # "..._None_panel_01.png" (observed on afanasieva2020c) makes
            # the file unusable and misleading.
            if sp.lower() in {"none", "null", "unknown", "n/a", "na"}:
                continue
            if not sp or not pp:
                continue
            old = _compat.Path(pp)
            if not old.exists():
                continue
            # Build prefix: paper short name for disambiguation
            pid = r.get("paper_id") or ""
            prefix = paper_short_names.get(pid, "")
            # Sanitise species for use in a filename: drop subgenus
            # parentheses ("Cyrtocapsa (Mirineis) amphora" →
            # "Cyrtocapsa amphora"), then drop characters that are
            # Build new name: 属_种_年份_作者_短名_原文件名 (2026-09-12
            # user-requested format). Each field is optional except the
            # original basename; empty segments are skipped so the name
            # degrades gracefully (e.g. no year → genus_species_author).
            sp_parts = sp.split()
            genus = sp_parts[0].rstrip(".,;:?!") if sp_parts else ""
            epithet = "_".join(sp_parts[1:]).strip("_") if len(sp_parts) > 1 else ""
            pm = r.get("paper_metadata") or {}
            year_s = str(pm.get("year") or "").strip()
            if not _compat.re.fullmatch(r"\d{4}", year_s or ""):
                year_s = ""
            author_tok = ""
            authors = pm.get("authors") or []
            if authors and isinstance(authors, list) and authors[0]:
                _words = str(authors[0]).split()
                cand = _words[0].rstrip(",").strip()
                if len(_words) > 1 and _compat.re.fullmatch(r"(?:[^\W\d_]\.)+", cand, _compat.re.UNICODE):
                    cand = _words[1].rstrip(",").strip()
                if self._plausible_name_token(cand):
                    author_tok = cand
            parts = []
            if genus:
                parts.append(genus)
            if epithet:
                parts.append(epithet)
            if year_s:
                parts.append(year_s)
            if author_tok:
                parts.append(author_tok)
            if prefix:
                parts.append(prefix)
            parts.append(old.name)
            new_name = "_".join(parts)
            new_path = old.parent / new_name
            if new_path == old:
                continue
            _collision = 2
            while new_path.exists():
                new_path = old.parent / f"{old.stem}_{_collision}{old.suffix}"
                _collision += 1
            try:
                old.rename(new_path)
                r["panel_path"] = str(new_path)
                if r.get("metadata", {}).get("panel_local_path"):
                    r["metadata"]["panel_local_path"] = str(new_path)
            except OSError as exc:
                _compat.logger.debug("panel rename failed for %s: %s", pp, exc)


    def _stamp_review_and_confidence(self, rows: list[dict[str, Any]]) -> None:
        """Stamp the calibrated confidence profile and review_tier on each row.

        Shared rlpe.review helpers keep matches.jsonl, run_output.json panels and
        figures consistent (2026-12-20 C).
        """
        # 2026-09-26 (review_tier): classify each row into a quality tier
        # so downstream consumers can filter without reading individual
        # review_reasons. Purely additive (new metadata key), does not
        # change needs_review or any other field.
        # 2026-12-20 (C): single-source review tier + confidence profile.
        # The shared rlpe.review helpers are used here and by converters so
        # matches.jsonl, run_output.json panels and figures agree.
        for r in rows:
            md = r.setdefault("metadata", {})
            _caption = (
                r.get("caption_text")
                or md.get("caption_text")
                or r.get("caption_snippet")
                or md.get("caption_snippet")
            )
            _profile = _compat.compute_confidence_profile(
                raw_confidence=r.get("confidence", md.get("confidence", 0.0)),
                species=r.get("species"),
                caption=_caption,
                panel_path=r.get("panel_path"),
                panel_id=r.get("panel_id") or md.get("panel_id"),
                meta=md,
            )
            _comps = _profile["confidence_components"]
            md["confidence_raw"] = _profile["confidence_raw"]
            md["confidence_calibrated"] = _profile["confidence_calibrated"]
            md["species_confidence"] = _profile["species_confidence"]
            md["panel_association_confidence"] = _profile["panel_association_confidence"]
            md["caption_confidence"] = _profile["caption_confidence"]
            md["confidence_components"] = _comps
            _tier = _compat.compute_review_tier(
                needs_review=bool(md.get("needs_review", False)),
                review_reasons=list(md.get("review_reasons") or []),
                has_species=bool((r.get("species") or "").strip()),
                has_image=bool((r.get("panel_path") or "").strip()),
                species_in_caption=_comps.get("species_in_caption"),
                panel_label_matches=_comps.get("panel_label_match"),
                confidence_calibrated=_profile["confidence_calibrated"],
            )
            md["review_tier"] = _tier
            r["review_tier"] = _tier
            r["confidence_raw"] = _profile["confidence_raw"]
            r["confidence_calibrated"] = _profile["confidence_calibrated"]
            r["confidence_components"] = _comps


    def _cleanup_orphan_panel_dirs(
        self, rows: list[dict[str, Any]], kept: list[dict[str, Any]]
    ) -> None:
        """Remove panel directories that no surviving row references."""
        # 2026-12-20 live-test fix (Liang 2021): panel crops are written during
        # segmentation, BEFORE a figure's rows are validated. A figure whose
        # rows are all dropped (false plate / zero species) left an orphan
        # panels/<paper_id>/<figure_id>/ directory that looks like a real
        # plate to downstream tooling. Remove panel directories that no kept
        # row references.
        try:
            import shutil as _shutil

            _cfg = getattr(self, "config", None)
            _panels_dir = _cfg.panels_dir() if _cfg is not None else None
            if _panels_dir is not None and _compat.Path(_panels_dir).is_dir():
                _ref_parents: dict[str, set[str]] = {}
                for _r in kept:
                    _pp = _r.get("panel_path")
                    if not _pp:
                        continue
                    _rp = _compat.Path(_pp).resolve()
                    _ref_parents.setdefault(str(_r.get("paper_id") or ""), set()).add(
                        str(_rp.parent)
                    )
                # Scope the sweep to the papers present in this call's rows:
                # _finalize_rows also runs per-paper inside pool workers, and
                # sweeping every directory would delete other papers' panels.
                _scope_papers = {str(_r.get("paper_id") or "") for _r in rows}
                for _pdir in _compat.Path(_panels_dir).iterdir():
                    if not _pdir.is_dir() or _pdir.name not in _scope_papers:
                        continue
                    _refs = _ref_parents.get(_pdir.name, set())
                    for _fdir in _pdir.iterdir():
                        if not _fdir.is_dir():
                            continue
                        if str(_fdir.resolve()) not in _refs:
                            _shutil.rmtree(_fdir, ignore_errors=True)
                            _compat.logger.debug(
                                "removed orphan panel directory %s (no kept row references it)",
                                _fdir,
                            )
        except Exception:
            _compat.logger.debug("orphan panel cleanup failed", exc_info=True)


    def _apply_scope_and_taxon_flags(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Stamp paper-scope, non-plate-figure, and taxon-group review flags.

        Three v4-audit failure classes, all resolved by STAMPING (rows are
        kept, per user decision 2026-09-16 — non-paleo papers stay in the
        table but every row is flagged for review):

        1. paper_type: modern-oceanography / genomics / methods / art papers
           have no specimen-plate structure, yet the pipeline minted rows
           from their charts and maps. Classified once per paper from the
           serialized paper_metadata (title + abstract) that every row
           carries; non-paleo papers get every row flagged.
        2. non-plate figures: rows whose figure_type is a map/chart/column
           cannot hold specimen micrographs.
        3. non-radiolarian taxa: conodont / foraminifer genera mixed into
           radiolarian tables get a taxon_group label.
        """
        for r in rows:
            md = r.setdefault("metadata", {})
            # 1. paper scope (classify once per paper via first row seen)
            if not md.get("paper_type"):
                pm = r.get("paper_metadata") or {}
                md["paper_type"] = _compat._classify_paper_scope(pm)
            if md.get("paper_type") == "non_paleo":
                md["needs_review"] = True
                reasons = list(md.get("review_reasons") or [])
                if "non_paleontological_paper" not in reasons:
                    reasons.append("non_paleontological_paper")
                md["review_reasons"] = reasons
            # 2. non-plate figure types
            ft = (md.get("figure_type") or "").lower()
            if ft in {
                "map",
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
                "diagram",
                "photo",
                "phylogenetic",
                "schematic",
                "reconstruction",
                "range_chart",
                "other",
            }:
                md["needs_review"] = True
                reasons = list(md.get("review_reasons") or [])
                if "non_plate_figure" not in reasons:
                    reasons.append("non_plate_figure")
                md["review_reasons"] = reasons
            # 3. companion taxon group (2026-12-20 D: single source via
            # rlpe.taxon_groups; "Radiolaria" is the default and explicit).
            sp = (r.get("species") or "").strip()
            if sp:
                group = _compat.taxon_group_for_species(sp, md)
                md["taxon_group"] = group
                if group != "Radiolaria":
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "non_radiolarian_taxon" not in reasons:
                        reasons.append("non_radiolarian_taxon")
                    if f"non_radiolarian_taxon:{group}" not in reasons:
                        reasons.append(f"non_radiolarian_taxon:{group}")
                    md["review_reasons"] = reasons
        return rows


    @staticmethod
    def _dedup_species_panels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse rows describing the same (species, geology) record
        into one row whose ``panel_path`` is the first image and whose
        ``metadata["additional_panel_paths"]`` holds the rest.

        Grouping key: (paper_id, figure_id, species, canonical
        geology_summary). 2026-10-25 (round-6 P1): figure_id is now in
        the key — the previous (paper, species, geology) key merged the
        SAME species figured on two DIFFERENT plates into one row, and
        the second occurrence lost its figure/plate attribution (the
        collapsed ``additional_panel_paths`` carries no figure_id), so
        exported occurrence tables showed one figured specimen where
        the paper shows two. The intended "one plate, many specimens"
        collapse (Bragin Plate 1 figs 12-17) still works — those rows
        share the figure_id.

        Rows without a species or without a panel image are never
        merged (no identity / nothing to preserve), and stub rows
        (``_ingestion_*`` / RANGE_CHART anchors) are excluded — they
        are not specimen panels.
        """
        import json as _json

        def _is_stub(r: dict[str, Any]) -> bool:
            fid = r.get("figure_id") or ""
            return (
                fid.startswith("_ingestion")
                or (r.get("panel_id") == "RANGE_CHART")
                or not (r.get("panel_path") or "").strip()
            )

        def _geo_key(r: dict[str, Any]) -> str:
            gs = r.get("metadata", {}).get("geology_summary") or {}
            try:
                return _json.dumps(gs, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                return ""

        first_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for r in rows:
            sp = (r.get("species") or "").strip()
            if _is_stub(r) or not sp:
                continue
            key = (
                r.get("paper_id") or "",
                r.get("figure_id") or "",
                sp,
                _geo_key(r),
            )
            primary = first_by_key.get(key)
            if primary is None:
                first_by_key[key] = r
            else:
                extra = primary.setdefault("metadata", {}).setdefault("additional_panel_paths", [])
                pp = r.get("panel_path")
                if pp and pp not in extra:
                    extra.append(pp)
                # Preserve panel ids for traceability (panel 12, 13, ...).
                pid = r.get("panel_id")
                if pid:
                    pids = primary["metadata"].setdefault("additional_panel_ids", [])
                    if pid not in pids:
                        pids.append(pid)
                # Review flags: a merged-away row's review reasons must
                # not silently vanish.
                src_md = r.get("metadata") or {}
                if src_md.get("needs_review"):
                    dst_md = primary.setdefault("metadata", {})
                    dst_md.setdefault("needs_review", True)
                    reasons = list(dst_md.get("review_reasons") or [])
                    for reason in src_md.get("review_reasons") or []:
                        if reason not in reasons:
                            reasons.append(reason)
                    dst_md["review_reasons"] = reasons

        out: list[dict[str, Any]] = []
        seen_passthrough: set[int] = set()
        for r in rows:
            sp = (r.get("species") or "").strip()
            if _is_stub(r) or not sp:
                if id(r) not in seen_passthrough:
                    seen_passthrough.add(id(r))
                    out.append(r)
                continue
            key = (
                r.get("paper_id") or "",
                r.get("figure_id") or "",
                sp,
                _geo_key(r),
            )
            if first_by_key.get(key) is r:
                out.append(r)
        n_before = len(rows)
        n_after = len(out)
        if n_after < n_before:
            _compat.logger.info(
                "species-panel dedup: %d rows collapsed to %d "
                "(same species + same geology; extra panel images kept in "
                "metadata.additional_panel_paths)",
                n_before,
                n_after,
            )
        return out


    @staticmethod
    def _plausible_name_token(token: str) -> bool:
        """True when *token* looks like a person/institution name
        usable in a filename.

        Accepts Unicode letters with internal dots/hyphens/apostrophes
        ("Müller", "Sanz-López", "O'Dogherty"); rejects empty strings,
        tokens starting with an opening bracket (Soeka 2019's
        GROBID-parsed subtitle "(Spesies Baru ...)" → token "(Spesies"),
        tokens containing digits (page numbers, "Input2" author
        markers), and degenerate lengths. 2026-09-12: also rejects
        STRUCTURAL section names that OD metadata extraction sometimes
        leaks into the author field ("Abstract" → "Abstract_2020_..."
        panel prefixes on Thassanapak) — these are generic heading
        words no journal uses as author names.
        """
        raw = token.strip().strip(",;")
        if raw.startswith(("(", "[", "{")):
            return False
        t = raw.strip("()[]{}\"'“”«»")
        if not (2 <= len(t) <= 40):
            return False
        if any(ch.isdigit() for ch in t):
            return False
        if t.lower() in {
            "abstract",
            "highlights",
            "keywords",
            "contents",
            "graphical",
            "introduction",
            "conclusion",
            "conclusions",
        }:
            return False
        # Allow internal separators between letters only.
        core = _compat.re.sub(r"[.\-'’]", "", t)
        if not core or not core.replace(" ", "").isalpha():
            return False
        return True


    def _paper_short_name(
        self,
        paper_meta: dict[str, Any] | None,
        pdf_path: Path | None,
    ) -> str:
        """Human-readable citation prefix for panel image filenames.

        Preference order (F16): first author's first word + year
        ("Bandini_2011") → PDF filename stem before the first " - "
        ("Soeka_2019 - ... .pdf" → "Soeka_2019") → year alone → "".
        Every candidate is passed through ``_plausible_name_token``;
        the paper_id hash remains the authoritative key in the JSONL
        either way, so a skipped prefix never misattributes rows.
        """
        pm = paper_meta or {}
        year = pm.get("year")
        year_s = str(year).strip() if year else ""
        if not _compat.re.fullmatch(r"\d{4}", year_s or ""):
            year_s = ""

        authors = pm.get("authors") or []
        if authors and isinstance(authors, list) and authors[0]:
            words = str(authors[0]).split()
            first = words[0].rstrip(",").strip() if words else ""
            # 2026-09-11: a leading dotted-initial word ("M." in
            # "M. Afanasieva", "M.S." in "M.S. Afanasieva") is not a
            # usable filename token — prefer the surname that follows
            # it ("Afanasieva_2020", not "M._2020").
            if len(words) > 1 and _compat.re.fullmatch(r"(?:[^\W\d_]\.)+", first, _compat.re.UNICODE):
                first = words[1].rstrip(",").strip()
            if self._plausible_name_token(first):
                return f"{first}_{year_s}" if year_s else first

        if pdf_path is not None:
            head = pdf_path.stem.split(" - ")[0].strip()
            # Split a trailing year off the head so "Soeka_2019" stays
            # "Soeka_2019" instead of duplicating the metadata year
            # ("Soeka_2019_2019"), and so the digits don't fail the
            # name plausibility check.
            m = _compat.re.match(r"^(.*?)[_\s-]?((?:19|20)\d{2})$", head)
            stem_name = (m.group(1) if m else head).strip("_ ")
            stem_year = m.group(2) if m else ""
            use_year = year_s or stem_year
            # Journal-style multi-word heads ("Scientific Contributions
            # Oil and Gas") collapse to their first word.
            words = stem_name.split()
            if len(words) > 2:
                stem_name = words[0]
            if self._plausible_name_token(stem_name):
                return f"{stem_name}_{use_year}" if use_year else stem_name
            if use_year:
                return use_year

        return year_s


    def _apply_review_corrections(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Overlay human review corrections on finalized rows.

        Reads ``<work_dir>/corrections/corrections.jsonl`` (one JSON
        object per line, shape of the ``ReviewCorrection`` API model).
        A correction matches rows whose ``paper_id`` and ``figure_id``
        equal the entry and whose identity the entry names: a given
        ``panel_id`` must equal the row's ``panel_id``, otherwise a
        given ``panel_path`` must name the same panel file. 2026-12-14:
        the web stores ``/jobs/<id>/files/...`` URLs while rows carry
        absolute paths, so the match compares file names; the previous
        ``startswith`` prefix test that this docstring promised never
        matched a web correction (and matched the wrong rows for a
        directory-style entry). An entry with neither field keeps the
        legacy figure-wide semantics used by the CLI corrections file.
        ``corrected_species`` and ``corrected_label`` override the row
        fields; matched rows get
        ``metadata.review_corrected = True`` so the provenance trail
        shows the overlay.

        Audit 2026-09-01 CR-38: the previous ``work.parent /
        "corrections" / "corrections.jsonl"`` was off-by-one for
        ``work_dir = <project_root>/service_work`` — ``work.parent``
        resolved to ``<project_root>/service_work/..`` = ``<project_root>``,
        so the file was looked for at ``<project_root>/corrections/
        corrections.jsonl``. The CLI / GUI ``corrections`` workflow
        actually writes to ``<project_root>/service_work/corrections/
        corrections.jsonl``. Look in both locations (try the
        service_work-resident one first — that's the production
        write path; the project-root one was a Phase 53 leftover).
        """
        cfg = getattr(self, "config", None)
        if cfg is None:
            return rows
        work = _compat.Path(getattr(cfg, "work_dir", "") or cfg.resolved_output_dir())
        corr_candidates = [
            work / "corrections" / "corrections.jsonl",  # production path
            work.parent / "corrections" / "corrections.jsonl",  # legacy Phase 53 path
        ]
        corr_path: _compat.Path | None = None
        for candidate in corr_candidates:
            if candidate.exists():
                corr_path = candidate
                break
        if corr_path is None:
            return rows
        # P1 2026-12-14: submit_correction rotates corrections.jsonl once it
        # grows past 1 MB (.1 = newest ... .5 = oldest) and its own comment
        # says a restart replays that file. This loader only ever opened the
        # live file, so every rotation silently retired the history behind
        # it - human review decisions disappeared with no warning at all.
        # Replay oldest-first so a later entry still wins over an earlier one.
        corr_paths = [corr_path.with_suffix(corr_path.suffix + f".{i}") for i in range(5, 0, -1)]
        corr_paths.append(corr_path)
        corrections: list[dict[str, Any]] = []
        for one_path in corr_paths:
            if not one_path.exists():
                continue
            try:
                with one_path.open(encoding="utf-8") as fh:
                    corrections.extend(_compat.json.loads(line) for line in fh if line.strip())
            except (OSError, _compat.json.JSONDecodeError):
                _compat.logger.warning("Review corrections file unreadable: %s", one_path)
        if not corrections:
            return rows
        applied = 0
        verified = 0
        for row in rows:
            # 2026-12-14: ``panel_id`` is BOTH the match key and the
            # payload -- ``corrected_label`` below rewrites
            # ``row["panel_id"]``. Matching against the live field meant a
            # label correction changed which rows the NEXT correction
            # matched: a row relabelled "2" was then hit by the "2"
            # correction meant for another panel (both rows ended up with
            # the same species), and a species-only correction could be
            # dropped because its comparison ran against an already
            # rewritten label. Snapshot the row identity once, before any
            # overlay, and match against the snapshot.
            row_panel_id = str(row.get("panel_id") or "")
            row_panel_name = _compat._correction_basename(row.get("panel_path"))
            # 2026-12-14 (P2-10 / pipeline_b P2-7): one shared predicate, so
            # the replay agrees with the API's live flip. ``allow_suffix``
            # tolerates the exporter rename: a correction captured against
            # ``panel_01.png`` in a previous export is addressed to a row that
            # this run will name ``{属}_{种}_{年}_{作者}_{短名}_panel_01.png``.
            # Without it the documented ``panel_path`` matching silently
            # missed with no warning at all.
            for c in corrections:
                if not _compat.row_matches_correction(
                    c,
                    paper_id=str(row.get("paper_id") or ""),
                    figure_id=str(row.get("figure_id") or ""),
                    panel_id=row_panel_id,
                    panel_name=row_panel_name,
                    allow_suffix=True,
                ):
                    continue
                changed = False
                # 2026-12-14 (pipeline_b P2-5): this was ``if c.get(
                # "corrected_species")``, i.e. a truthiness test, so an empty
                # string could never clear a wrong species - the row kept the
                # OCR/LLM value no matter what the reviewer submitted.
                # The API writes ``model_dump()``, which emits
                # ``"corrected_species": null`` on every correction that has no
                # species opinion (an image-verified-only row), so ``None`` must
                # keep meaning "no opinion" or every verification would wipe the
                # species. ``""`` is the API's explicit "this row has no
                # species" signal and now clears the field.
                if c.get("corrected_species") is not None:
                    _new_species = str(c["corrected_species"]).strip()
                    row["species"] = _new_species
                    if _new_species:
                        # 2026-09-28 (F3): 用户手工 corrected_species 走中央 sanitize
                        # 二次校验,避免人工值带 watermark/verdict echo 渗入导出
                        _compat.sanitize_species_for_writer(row)
                    changed = True
                if c.get("corrected_label"):
                    row["panel_id"] = c["corrected_label"]
                    changed = True
                # 2026-11-01 (W0-1): replay the human verification bit too.
                # The API writes ``image_verified`` into every corrections
                # row (ReviewCorrection.model_dump), but this replay only
                # restored species/label — a re-run lost every "Mark
                # verified" decision, so the verification state survived
                # only in the live API cache. Mirror the API cache-flip
                # semantics: None = no opinion, True/False = set the bit.
                if c.get("image_verified") is not None:
                    md0 = row.setdefault("metadata", {})
                    md0["image_verified"] = bool(c["image_verified"])
                    verified += 1
                    changed = True
                if changed:
                    md = row.setdefault("metadata", {})
                    md["review_corrected"] = True
                    applied += 1
        if applied:
            _compat.logger.info(
                "Applied %d review corrections (%d image_verified flips) from %s",
                applied,
                verified,
                corr_path,
            )
        return rows
