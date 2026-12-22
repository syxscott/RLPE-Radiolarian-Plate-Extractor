from __future__ import annotations

from typing import Any

from . import _compat


class SemanticCrossFigureMixin:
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
