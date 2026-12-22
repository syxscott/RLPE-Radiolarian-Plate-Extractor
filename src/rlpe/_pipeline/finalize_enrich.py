from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class FinalizeEnrichMixin:
    if TYPE_CHECKING:
        _paper_short_name: Any
        _plausible_name_token: Any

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
                if len(_words) > 1 and _compat.re.fullmatch(
                    r"(?:[^\W\d_]\.)+", cand, _compat.re.UNICODE
                ):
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
