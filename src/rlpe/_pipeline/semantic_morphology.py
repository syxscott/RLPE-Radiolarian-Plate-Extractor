from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class SemanticMorphologyMixin:
    if TYPE_CHECKING:
        _paper_morphologies: Any
        config: Any
        semantic_engine: Any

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
