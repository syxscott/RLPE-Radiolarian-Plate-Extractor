from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat
from ._geology_multi_plate import (
    _apply_multi_plate_enrichment as _impl_apply_multi_plate_enrichment,
)


class GeologyMixin:
    if TYPE_CHECKING:
        _llm_call_with_fallback: Any
        _resolve_paper_unit_geology: Any
        config: Any
        semantic_engine: Any

    def _attach_caption_unit_geology(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
        figure_captions: dict[str, str],
        sections: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Prepend a unit-resolution geology link to rows whose caption
        item cites a sample code / stratigraphic unit.

        The synthetic link carries the paper's OWN reading of the unit's
        age ("UAZ A" → "early?–mid Bathonian – early Callovian pars") and
        the section-code locality, and is PREPENDED so _finalize_rows'
        best-link pick (first link with age/locality) prefers it over
        the proximity linker's paper-level dump.
        """
        if not results:
            return results
        from ..geology_extraction import extract_caption_item_context, sample_codes_match

        wanted_units: set[str] = set()
        wanted_samples: set[str] = set()
        contexts: dict[int, dict[str, Any]] = {}
        for i, r in enumerate(results):
            cap = figure_captions.get(r.get("figure_id") or "")
            if not cap:
                continue
            ctx = extract_caption_item_context(cap, r.get("panel_id"))
            # P1: per-ROW sample codes come only from the row's own
            # caption item — scanning the whole plate snippet here would
            # attach another item's sample to this row (a wrong claim,
            # not a resolution).
            if ctx["unit_token"] or ctx["sample_code"]:
                contexts[i] = ctx
                if ctx["unit_token"]:
                    wanted_units.add(ctx["unit_token"])
                if ctx["sample_code"]:
                    wanted_samples.add(str(ctx["sample_code"]).strip().upper())
        # 2026-09-15 (Ozkan audit): the unit may live in the SYSTEMATIC
        # section rather than the caption — the proximity linker already
        # stamped biozone="UAZ 9" onto these rows' links, but with the
        # paper-level age. Harvest those unit tokens into the wanted set
        # so the unit→age resolution can prepend a corrected link; the
        # row keeps its proximity locality but gets the prose age.
        import re as _re_units

        _UNIT_LINK_RE = _re_units.compile(
            r"^(UAZ|Subzone|Zone|Unit|Assemblage|Bed)\s+([A-Z]|\d+|[IVX]+)$",
            _re_units.IGNORECASE,
        )
        for i, r in enumerate(results):
            if i in contexts:
                continue
            md_i = r.get("metadata") or {}
            for g in md_i.get("geology_links") or []:
                if not isinstance(g, dict):
                    continue
                bz = str(g.get("biozone") or "").strip()
                m_u = _UNIT_LINK_RE.match(bz)
                if m_u:
                    tok = f"{m_u.group(1).upper()} {m_u.group(2).upper()}"
                    contexts[i] = {
                        "unit_token": tok,
                        "sample_code": g.get("sample_code"),
                        "section_code": None,
                        "from_proximity": True,
                    }
                    wanted_units.add(tok)
                    break
        if not contexts:
            return results

        resolution = self._resolve_paper_unit_geology(
            paper_id, sections, wanted_units, wanted_samples=wanted_samples
        )
        section_codes = (getattr(self, "_paper_unit_geology_sections", {}) or {}).get(
            paper_id
        ) or {}
        sample_map = (getattr(self, "_paper_sample_unit_geology", {}) or {}).get(paper_id) or {}

        def _norm_ukey(s: str) -> str:
            import re as _re_u

            return _re_u.sub(r"\s*[–—-]\s*", "-", _re_u.sub(r"\s+", " ", str(s or "")).upper())

        resolution_by_norm = {_norm_ukey(k): v for k, v in (resolution or {}).items()}
        for i, ctx in contexts.items():
            r = results[i]
            md = r.get("metadata") or {}
            unit = ctx["unit_token"]
            entry = resolution.get(unit or "")
            link: dict[str, Any] = {
                "label": "caption_unit_geology",
                "biozone": unit,
                "sample_code": ctx.get("sample_code"),
                "confidence": 0.75,
                "evidence_text": (
                    f"caption item {r.get('panel_id')}: sample "
                    f"{ctx.get('sample_code')}; unit {unit}"
                    + (f" → {entry.get('age_text')}" if entry else " (age unresolved)")
                ),
            }
            if entry:
                link["age"] = entry.get("age_text")
                link["chronostratigraphy"] = entry.get("chronostratigraphy")
                if entry.get("ma_top") is not None:
                    link["ma_top"] = entry["ma_top"]
                if entry.get("ma_base") is not None:
                    link["ma_base"] = entry["ma_base"]
            sec_code = ctx.get("section_code")
            if sec_code and sec_code in section_codes:
                link["locality"] = section_codes[sec_code]
            # P1 (sample→unit→age): the caption cites a SAMPLE, the prose
            # assigns the unit to it ("Sample CHA4 … attributed to UAZ
            # 5-7 of latest Bajocian–early Callovian age"). When the
            # caption's own unit (if any) stayed unresolved, resolve the
            # age through the sample chain instead of leaving the row
            # ageless.
            sample_link: dict[str, Any] | None = None
            if not entry and ctx.get("sample_code") and sample_map:
                sc = str(ctx["sample_code"]).strip().upper()
                sentry = next(
                    (v for k, v in sample_map.items() if sample_codes_match(sc, k)),
                    None,
                )
                if sentry and sentry.get("unit"):
                    ukey = str(sentry["unit"])
                    uentry = resolution.get(ukey) or resolution_by_norm.get(_norm_ukey(ukey))
                    # The sample regex captured the age tail from the SAME
                    # sentence ("… attributed to UAZ 5-7 of latest
                    # Bajocian–early Callovian age") — use it when the
                    # unit→age map has no entry for the unit (papers may
                    # assign units to samples in prose only).
                    sentry_age = str(sentry.get("age_text") or "").strip()
                    age_text = (uentry or {}).get("age_text") or sentry_age or None
                    chrono = (uentry or {}).get("chronostratigraphy")
                    if age_text or chrono:
                        prose_key = next((k for k in sample_map if sample_codes_match(sc, k)), sc)
                        sample_link = {
                            "label": "sample_unit_geology",
                            "biozone": ukey,
                            "sample_code": sc,
                            "confidence": 0.7,
                            "age": age_text,
                            "chronostratigraphy": chrono,
                            "evidence_text": (
                                f"sample {sc} (prose: {prose_key}) → unit {ukey} → {age_text}"
                            ),
                        }
                        if (uentry or {}).get("ma_top") is not None:
                            sample_link["ma_top"] = uentry["ma_top"]
                        if (uentry or {}).get("ma_base") is not None:
                            sample_link["ma_base"] = uentry["ma_base"]
            if not entry and sample_link is None:
                md.setdefault("needs_review", True)
                reasons = list(md.get("review_reasons") or [])
                if "unresolved_unit_age" not in reasons:
                    reasons.append("unresolved_unit_age")
                md["review_reasons"] = reasons
            links = list(md.get("geology_links") or [])
            links.insert(0, link)
            if sample_link is not None:
                # Prepend so the finalize best-link pick (first link with
                # an age) prefers the resolved sample chain over the
                # unresolved caption-unit link.
                links.insert(0, sample_link)
            md["geology_links"] = links
            r["metadata"] = md
        return results

    def _attach_paper_geology_anchor(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
        sections: list[dict[str, str]] | None,
    ) -> list[dict[str, Any]]:
        """Give rows with NO geology links the paper's own study-area facts.

        External review 2026-09-15 (Bragin 2020 Omolon): papers whose plate
        captions are bare ("Plate 1. 1–5. Praenanina? hirsuta …") and whose
        species never appear in the geological-setting text shipped with
        every metadata field empty — the paper states its age and locality
        plainly in the abstract / setting, but nothing propagated. For such
        rows we extract ONE paper-level record from the title / abstract /
        geological-setting sections (regex-verified fields only — no LLM,
        no fabrication) and attach it as a ``paper_anchor`` link. Rows that
        already carry caption/section/unit links are untouched.

        Returns ``results`` unchanged when every row already has links or
        the paper yields no verifiable geology.
        """
        if not results:
            return results
        empty_rows = [r for r in results if not ((r.get("metadata") or {}).get("geology_links"))]
        if not empty_rows:
            return results
        secs = [
            s
            for s in (sections or [])
            if (s.get("section_type") or "").lower() == "geological_setting"
        ]
        if not secs:
            # Papers that don't use typed sections: any non-reference,
            # non-systematic text may carry the study-area statement.
            secs = [
                s
                for s in (sections or [])
                if (s.get("section_type") or "").lower()
                not in {"references", "systematic_paleontology"}
            ]
        recs = _compat.extract_geology_from_sections(secs[:3])
        anchor: dict[str, Any] = {}
        for rec in recs:
            d = rec.to_dict() if hasattr(rec, "to_dict") else dict(rec)
            fields = {
                k: d.get(k)
                for k in (
                    "age",
                    "chronostratigraphy",
                    "chronostratigraphy_rank",
                    "ma_top",
                    "ma_base",
                    "formation",
                    "lithology",
                    "locality",
                    "country",
                    "biozone",
                )
                if d.get(k) is not None
            }
            # Prefer a record that at least dates the material; the first
            # section is usually the headline statement (abstract/intro).
            if fields.get("age") or fields.get("locality"):
                anchor = fields
                break
            anchor = anchor or fields
        if not anchor:
            return results
        for r in empty_rows:
            md = r.setdefault("metadata", {})
            link = dict(anchor)
            link["section_type"] = "paper_anchor"
            link.setdefault("confidence", 0.5)
            md["geology_links"] = [link]
            md["geology_scope"] = "paper_anchor"
        _compat.logger.info(
            "paper_geology_anchor %s: attached %d-field paper-level record to %d unlinked rows",
            paper_id,
            len(anchor),
            len(empty_rows),
        )
        return results

    def _apply_multi_plate_enrichment(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
        *,
        od_fulltext_sections: list[dict[str, Any]] | None = None,
        od_figures: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Round 7 multi-plate enrichment pass.

        For each OD figure that is either (a) MISSING from ``results``
        entirely (the loop crashed or skipped it before any row was
        emitted) or (b) present but under-populated (zero rows with
        both species and panel_id), fire a second-pass LLM vision call
        asking for the full panel list. The new panels are appended to
        ``results`` so downstream eval can score them.

        Trigger conditions (any one):
          * OD returned a figure whose ``figure_id`` does NOT appear in
            any result row (the loop crashed or skipped it).
          * Figure has zero rows.
          * Figure has rows but every row has ``panel_id=None`` AND
            ``species=None``.

        Cost: 1 LLM vision call per qualifying figure (~¥0.01-0.02).
        Gated on ``llm_multi_plate_enrich=True`` to avoid silent spend.
        """
        return _impl_apply_multi_plate_enrichment(
            self,
            results,
            paper_id,
            od_fulltext_sections=od_fulltext_sections,
            od_figures=od_figures,
        )

    _apply_multi_plate_enrichment.__dict__["__wrapped__"] = _impl_apply_multi_plate_enrichment

    def _link_range_chart_geology(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach range-chart geology context to matching panel records.

        Iterates over all paper-level RangeChartResult objects produced
        in this run; for each one, calls
        ``build_geology_links_for_panels`` against the non-stub panel
        records in the same paper and appends the resulting links to
        each panel's ``metadata.geology_links``.

        Stub records (panel_id="RANGE_CHART") are passed through
        unchanged; their chart context already lives in
        ``metadata.range_chart``.
        """
        from ..range_chart_extractor import (
            BiozoneRecord,
            RangeChartResult,
            RangeChartSection,
            SpeciesRange,
        )

        # Index range-chart results by paper_id.
        rc_by_paper: dict[str, list[RangeChartResult]] = {}
        for r in results:
            if str(r.get("panel_id")) != "RANGE_CHART":
                continue
            # Rebuild a RangeChartResult from the stub's stored metadata
            # so the linker can consume the original dataclass API.
            md = r.get("metadata") or {}
            rc_dict = md.get("range_chart")
            if not rc_dict:
                continue
            chart = RangeChartResult(
                figure_id=rc_dict.get("figure_id", ""),
                paper_id=rc_dict.get("paper_id", ""),
                image_path=rc_dict.get("image_path", ""),
                caption=rc_dict.get("caption", ""),
                confidence=float(rc_dict.get("confidence", 0.0)),
            )
            for sec in rc_dict.get("sections") or []:
                # Audit M5: a hand-edited or malformed upstream JSON may
                # have ``sections=[None, {...}, None]``. Guard each item
                # so a None entry doesn't crash ``sec.get(...)`` below.
                if not isinstance(sec, dict):
                    continue
                chart.sections.append(
                    RangeChartSection(
                        **{
                            k: sec.get(k, "")
                            for k in (
                                "name",
                                "age_range",
                                "formation_thickness_m",
                                "coordinates",
                            )
                        },
                        formations=list(sec.get("formations") or []),
                    )
                )
            for sr in rc_dict.get("species_ranges") or []:
                # Same M5 guard for species_ranges — a None item would
                # raise ``sr.get(...)`` AttributeError.
                if not isinstance(sr, dict):
                    continue
                chart.species_ranges.append(
                    SpeciesRange(
                        **{
                            k: sr.get(k, "")
                            for k in (
                                "species",
                                "section",
                                "range_top",
                                "range_base",
                                "biozone",
                            )
                        },
                        # 2026-10-25 (round-6 P2): carry the parsed
                        # numeric Ma through the stub rebuild — the
                        # rebuild previously reset them to None, killing
                        # the only numeric-age signal a range chart can
                        # contribute to GeologyLinkRecord.ma_*.
                        range_top_ma=sr.get("range_top_ma"),
                        range_base_ma=sr.get("range_base_ma"),
                    )
                )
            for bz in rc_dict.get("biozones") or []:
                # Same M5 guard for biozones.
                if not isinstance(bz, dict):
                    continue
                chart.biozones.append(
                    BiozoneRecord(**{k: bz.get(k, "") for k in ("name", "age", "thickness_m")})
                )
            chart.other_fossils = list(rc_dict.get("other_fossils") or [])
            rc_by_paper.setdefault(chart.paper_id, []).append(chart)

        if not rc_by_paper:
            return results

        for r in results:
            if str(r.get("panel_id")) == "RANGE_CHART":
                continue
            paper_id = r.get("paper_id")
            charts = rc_by_paper.get(paper_id)
            if not charts:
                continue
            md = r.setdefault("metadata", {})
            existing_links = list(md.get("geology_links") or [])
            for chart in charts:
                new_links = _compat.build_geology_links_for_panels(chart, [r])
                if new_links:
                    md["geology_links"] = existing_links + new_links
                    existing_links = md["geology_links"]
        return results

    def _apply_geo_vision(
        self,
        results: list[dict[str, Any]],
        paper_id: str,
    ) -> list[dict[str, Any]]:
        """Run cloud-LLM vision extraction on each result row.

        ``SemanticEngine.extract_geology()`` reads a figure image + caption
        and emits structured geology fields (lithology, formation,
        member, group, country, biozone, Ma range, coordinates). We
        append the returned records to ``metadata.geology_links`` so
        downstream consumers (Web UI, DwC export) see them automatically.

        Per-row figure-type routing is driven by metadata keys that
        earlier stages already wrote:

        * ``extraction_source == "range_chart"`` -> ``figure_type="range_chart"``
        * ``extraction_source == "map"`` (or legacy "map_caption_heuristic",
          "map_context") -> ``figure_type="map"``
        * ``figure_type`` itself when already classified by OpenDataLoader

        Rows without a figure image are skipped silently — vision on a
        missing image is pure cost. Rows for which the user's
        ``geo_vision_figure_types`` allowlist excludes the figure type
        are also skipped.

        Cost is aggregated by the existing ``AnthropicCompatBackend.cost_summary()``
        path, so the run-level ``llm_usage.json`` sidecar will reflect
        the additional spend automatically.
        """
        allowed: list[str] = list(
            self.config.extra.get("geo_vision_figure_types", [])
            or [
                "plate",
                "range_chart",
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
            ]
        )
        for r in results:
            md = r.get("metadata") or {}
            # Audit Bug 4: Skip rows that Round 5's inline block
            # already processed (they have geo_vision_used=True in
            # metadata). Without this guard, enabling both
            # use_geo_vision=True and Round 5's inline routing would
            # call extract_geology TWICE for the same figure —
            # wasting API calls and producing duplicate links.
            if md.get("geo_vision_used"):
                continue
            figure_type = md.get("figure_type")
            # Backfill figure_type from extraction_source where the older
            # stages didn't already tag it.
            # Round 9 (Bug-M1): the map figure path actually writes
            # ``_process_map`` (line ~530) writes
            # ``extraction_source="map"`` (NOT "map_caption_heuristic"
            # which is the extraction_method). Without matching "map"
            # here, ``figure_type`` never gets the "map" backfill and
            # geo vision silently skips every map figure. Also accept
            # the legacy "map_caption_heuristic" / "map_context" strings
            # for backwards compatibility with callers that hand-stamped
            # those values before the fix.
            if not figure_type:
                src = md.get("extraction_source")
                if src == "range_chart":
                    figure_type = "range_chart"
                elif src in ("map", "map_caption_heuristic", "map_context"):
                    figure_type = "map"
            if not figure_type or figure_type not in allowed:
                continue

            image_path = (
                r.get("panel_path")
                or md.get("primary_image")
                or md.get("image_path")
                or md.get("figure_image_path")
            )
            if not image_path or not Path(image_path).is_file():
                # Audit M4: ``Path.exists()`` returns True for directories
                # too, which would crash ``PIL.Image.open()`` with
                # IsADirectoryError. ``is_file()`` is the correct guard —
                # it follows symlinks but rejects directories, FIFOs,
                # and missing paths uniformly.
                continue
            caption_text = md.get("caption_text") or md.get("caption") or ""
            try:
                from PIL import Image as _PILImage

                with _PILImage.open(image_path) as im:
                    panel_image = im.convert("RGB")
                geo_links = self._llm_call_with_fallback(
                    self.semantic_engine.extract_geology,
                    image=panel_image,
                    caption=caption_text,
                    figure_type=figure_type,
                    paper_id=paper_id,
                    figure_id=r.get("figure_id") or md.get("figure_id") or "",
                )
            except Exception as exc:  # pragma: no cover - defensive
                _compat.logger.warning(
                    "geo_vision failed for paper=%s figure=%s: %s",
                    paper_id,
                    r.get("figure_id") or "?",
                    exc,
                )
                continue
            if not geo_links:
                continue
            existing = list(md.get("geology_links") or [])
            md["geology_links"] = existing + geo_links
            # Tag the source so review tools can distinguish vision
            # links from text-derived ones.
            md["geo_vision_used"] = True
            md["geo_vision_figure_type"] = figure_type
            r["metadata"] = md
        return results

    def _enrich_geology_and_summaries(self, rows: list[dict[str, Any]]) -> None:
        """Paleogeographic enrichment + flat geology_summary / join-id stamping."""
        # Audit 2026-09-05 (tier3-D4): paleogeographic enrichment for
        # every row's geology_links, on BOTH extraction paths. The only
        # call site used to be the GROBID chain, so the default OD path
        # — and every LLM-first row — shipped without paleo coordinates.
        # Idempotent (see the guard in
        # ``paleo_reconstruction.enrich_geology_record``); a no-op when
        # modern coords / age / plate inference are missing (it never
        # guesses).
        from ..paleo_reconstruction import enrich_geology_record as _enrich_geo

        for r in rows:
            md = r.get("metadata") or {}
            geo_links = md.get("geology_links")
            if not geo_links:
                continue
            for gl in geo_links:
                if isinstance(gl, dict):
                    _enrich_geo(gl)
            # 2026-09-12 (geology linkage): per-row flat summary +
            # stable join ids, so a matches.jsonl reader sees
            # age/locality/country/coordinates alongside the species
            # without recomputing the dim hashes. The summary takes
            # the highest-confidence link (links are already ordered
            # best-first by the extractors); fields the link lacks
            # stay absent rather than being fabricated as None noise.
            # 2026-09-15 (summary consistency): the summary inherits the
            # first age-bearing link. Links are ordered best-first by the
            # enrichment blocks (caption > section), but a later writer
            # appending an age-contradicting link must never win the pick.
            # Walk links in order and take the first whose age doesn't
            # contradict the first age seen.
            _anchor_age = next(
                (gl.get("age") for gl in geo_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            best = None
            for gl in geo_links:
                if not isinstance(gl, dict) or not (gl.get("age") or gl.get("locality")):
                    continue
                if _compat.ages_consistent(gl.get("age"), _anchor_age):
                    best = gl
                    break
            if best is None:
                best = next(
                    (
                        gl
                        for gl in geo_links
                        if isinstance(gl, dict) and (gl.get("age") or gl.get("locality"))
                    ),
                    None,
                )
            if best is not None:
                summary_keys = (
                    "age",
                    "chronostratigraphy",
                    "ma_top",
                    "ma_base",
                    "formation",
                    "member",
                    "group",
                    "lithology",
                    "locality",
                    "country",
                    "region",
                    "modern_latitude",
                    "modern_longitude",
                    "paleo_latitude",
                    "paleo_longitude",
                    "plate_id",
                    "coord_source",
                    "reconstruction_model",
                    "biozone",
                )
                md["geology_summary"] = {
                    k: best[k] for k in summary_keys if best.get(k) is not None
                }
                try:
                    from ..converters import _geology_context_id, _locality_id

                    md["geology_context_id"] = _geology_context_id(best)
                    if best.get("locality"):
                        md["locality_id"] = _locality_id(best, r.get("paper_id") or "")
                except Exception:  # join ids must never break finalize
                    _compat.logger.debug("geology join-id stamping failed", exc_info=True)
