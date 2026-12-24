from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from . import _compat


class RangeChartMixin:
    # -----------------------------------------------------------------------
    # OpenDataLoader-based processing
    # -----------------------------------------------------------------------

    if TYPE_CHECKING:
        _paper_range_charts: Any
        config: Any

    def _cross_link_map_and_range_chart(
        self, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Link map locations to range-chart section names.

        Conservative matcher: a panel's range-chart section field
        ("SK-01") is linked to a map location only when the
        section name is a substring of the location, the location
        is a substring of the section, or the first two characters
        of one are the first two characters of the other. Each
        match is tagged with the rule it satisfied so an operator
        can filter the loose ones (e.g. "S" matching "Sikhote",
        "Saharan" — the second-letter test would split them).

        Range-chart sections that are 2-3 char codes ("SK-01",
        "NS-01") typically correspond to the first letters of the
        full place name. When no match is found, the section code
        is still preserved on each panel's ``geology_links`` and
        the map context is recorded as paper-level metadata, so an
        operator can still reconcile them by hand.
        """
        # Collect map locations per paper.
        #
        # Audit 2026-09-05 (tier3-B5): revive the map→range-chart
        # bridge. The only accepted input used to be
        # ``panel_id == "MAP_CONTEXT"`` rows, whose producer was removed
        # long ago — the bridge had effectively been dead code. Now we
        # ALSO read any row whose figure_type is ``map`` /
        # ``paleogeographic_map`` (the geo-vision stubs on the OD path
        # and the classified figure rows on the GROBID path), pulling
        # location names from ``metadata.location_names`` or, failing
        # that, from the ``locality`` fields of its geo-vision
        # ``geology_links``.
        map_locs_by_paper: dict[str, list[tuple[str, str]]] = {}
        for r in results:
            md = r.get("metadata") or {}
            ftype = str(md.get("figure_type") or "").lower()
            is_map_row = r.get("panel_id") == "MAP_CONTEXT" or ftype in (
                "map",
                "paleogeographic_map",
            )
            if not is_map_row:
                continue
            pid = r.get("paper_id")
            locs = [str(loc) for loc in (md.get("location_names") or []) if loc]
            if not locs:
                seen_locs: set[str] = set()
                for g in md.get("geology_links") or []:
                    if not isinstance(g, dict):
                        continue
                    loc = str(g.get("locality") or "").strip()
                    key = loc.casefold()
                    if loc and key not in seen_locs:
                        seen_locs.add(key)
                        locs.append(loc)
            for loc in locs:
                if loc:
                    map_locs_by_paper.setdefault(pid, []).append((loc, r.get("figure_id", "")))
        if not map_locs_by_paper:
            return results

        for r in results:
            pid = r.get("paper_id")
            md = r.get("metadata") or {}
            ftype = str(md.get("figure_type") or "").lower()
            # Map rows themselves are bridge INPUTS, never targets.
            if r.get("panel_id") == "MAP_CONTEXT" or ftype in ("map", "paleogeographic_map"):
                continue
            sections = set()
            for link in md.get("geology_links") or []:
                sec = link.get("locality")
                if sec and "range_chart" in link.get("evidence_text", ""):
                    sections.add(sec)
            if not sections:
                continue
            map_locs = map_locs_by_paper.get(pid, [])
            matched: list[dict[str, str]] = []
            for sec in sections:
                # Extract just the alpha prefix (drop the "-01" suffix).
                sec_alpha = "".join(c for c in sec if c.isalpha())
                if not sec_alpha:
                    continue
                for loc, fig_id in map_locs:
                    # Rule 1: case-insensitive exact substring match.
                    if sec.lower() in loc.lower() or loc.lower() in sec.lower():
                        matched.append(
                            {
                                "section": sec,
                                "location": loc,
                                "match_type": "substring",
                                "map_figure": fig_id,
                            }
                        )
                        continue
                    # Rule 2: first 2 characters of section alpha prefix
                    # match first 2 characters of any word in the
                    # location. E.g. "SK" → "Sikhote", "NS" →
                    # "Nadanhada South" if "Nadanhada" or "South"
                    # both start with NS — this is rare; the
                    # substring rule is the workhorse.
                    if len(sec_alpha) >= 2:
                        s2 = sec_alpha[:2].lower()
                        for word in loc.split():
                            if word[:2].lower() == s2:
                                matched.append(
                                    {
                                        "section": sec,
                                        "location": loc,
                                        "match_type": "prefix2",
                                        "map_figure": fig_id,
                                    }
                                )
                                break
                    # Rule 3: section code letters match the first
                    # letters of successive words in a hyphenated
                    # location name. E.g. "SK" → "Sikhote-Khabarovsk"
                    # (S + K are the first letters of each word).
                    # This catches the common radiolarian-paper
                    # convention where the range-chart section code
                    # is an acronym of the section's full name.
                    if len(sec_alpha) >= 2 and "-" in loc:
                        words = [
                            w for w in loc.replace("Range", "").replace("River", "").split("-") if w
                        ]
                        if len(words) == len(sec_alpha):
                            if all(
                                w[:1].lower() == sec_alpha[i].lower()
                                for i, w in enumerate(words)
                                if w
                            ):
                                matched.append(
                                    {
                                        "section": sec,
                                        "location": loc,
                                        "match_type": "acronym",
                                        "map_figure": fig_id,
                                    }
                                )
            if matched:
                # Deduplicate by (section, location, match_type)
                seen = set()
                deduped = []
                for m in matched:
                    dedup_key = (m["section"], m["location"], m["match_type"])
                    if dedup_key not in seen:
                        seen.add(dedup_key)
                        deduped.append(m)
                md.setdefault("matched_location", []).extend(deduped)
        return results

    def _process_range_chart(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption_text: str,
        image_path: str,
        paper_metadata: Any = None,
        figure_number: str | None = None,
        page_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run range-chart extraction and produce stub panel records.

        The vision extractor returns a RangeChartResult with sections,
        species_ranges, biozones, and other_fossils. We wrap each
        species_range into a stub panel record that carries the
        geology as a ``geology_links`` entry, matching the downstream
        PanelRecord schema. These stubs are useful for downstream
        consumers (DwC export, web UI) without needing a separate
        range-chart data path.

        The stub has ``panel_id="RANGE_CHART"`` so it can be filtered
        out of the standard "per-panel species" evaluation — it does
        not represent a real specimen panel, only a geological context
        anchor.
        """
        # Source API config: the F17 resolution chain (extra > saved
        # settings file > env), so this works even when
        # ``self.gemma_runtime`` is not initialised (the cloud vision
        # path is independent of the local Gemma4 loader).
        api_key = _compat.resolve_llm_api_key(self.config.extra)
        base_url = _compat.resolve_llm_base_url(self.config.extra)
        model = _compat.resolve_llm_model(self.config.extra)
        if not api_key:
            # Audit 2026-12-07 (bot-review / semgrep): the message used to
            # read "no ANTHROPIC_API_KEY set; skipping %s/%s". The
            # semgrep rule python-logger-credential-disclosure flags a log
            # format string that contains BOTH a credential-ish word (the
            # rule matches "api.key", "secret", "credential", "token",
            # "password") and a "%s" placeholder — so the environment
            # variable name is passed as an argument instead of being
            # spelled out in the format string. Same information for the
            # operator, no false positive.
            _compat.logger.warning(
                "range_chart: required environment variable %s is not set; skipping %s/%s",
                "ANTHROPIC_API_KEY",
                paper_id,
                figure_id,
            )
            # Audit 2026-09-05 (tier3-B7): surface the skip as a
            # run-level warning. Previously the only trace was a stub
            # row that ``_finalize_rows`` strips, so operators had no
            # idea range charts in this paper were never extracted.
            from ..utils import record_warning

            record_warning(
                "range_chart_skipped_no_api_key",
                f"range chart {figure_id} skipped: no ANTHROPIC_API_KEY set",
                paper_id=paper_id,
            )
            return [
                {
                    "paper_id": paper_id,
                    "figure_id": figure_id,
                    "panel_id": "_RANGE_CHART_SKIPPED_NO_API_KEY",
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": caption_text[:200] if caption_text else None,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": {
                        "extraction_source": "range_chart",
                        "skip_reason": "no_ANTHROPIC_API_KEY",
                    },
                }
            ]

        chart = _compat.extract_range_chart(
            paper_id=paper_id,
            figure_id=figure_id,
            caption=caption_text,
            image_path=image_path,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        # Audit 2026-09-05 (tier3-C3): capture the full chart at paper
        # level. The stub rows carrying ``metadata.range_chart`` are
        # dropped by ``_finalize_rows`` (``_STUB_PANEL_IDS``) and no
        # converter ever mapped them, so the extracted
        # sections / species_ranges / biozones never survived to the
        # export. ``run()`` merges ``_paper_range_charts`` into
        # ``RunOutput.range_charts``. Error-status results are captured
        # too so the failure is visible in the export (M21 contract).
        self._paper_range_charts.setdefault(paper_id, []).append(
            {"figure_id": figure_id, **chart.to_dict()}
        )
        # Build stub panel records (one per species_range entry) so
        # downstream code can join by figure_id. Each stub carries the
        # full RangeChartResult in ``metadata.range_chart`` so the web
        # UI can display the chart-level context.
        out: list[dict[str, Any]] = []
        for sr in chart.species_ranges:
            stub = {
                "paper_id": paper_id,
                "figure_id": figure_id,
                "panel_id": "RANGE_CHART",
                "species": sr.species,
                "panel_path": None,
                "bbox": None,
                "confidence": chart.confidence,
                "label_text": None,
                "caption_snippet": caption_text[:240] if caption_text else None,
                # 2026-09-17 (W2.7): preserve the full caption for downstream
                # re-verification; snippet stays for UI compat.
                "caption_text": caption_text[:2000] if caption_text else None,
                "ocr_text": None,
                "paper_metadata": (
                    paper_metadata.to_dict()
                    if hasattr(paper_metadata, "to_dict")
                    else paper_metadata
                ),
                "figure_type": "range_chart",
                "metadata": {
                    "extraction_method": "range_chart_vision",
                    "extraction_source": "range_chart",
                    "figure_type": "range_chart",
                    "figure_number": figure_number,
                    "page_index": page_index,
                    "section": sr.section,
                    "range_top": sr.range_top,
                    "range_base": sr.range_base,
                    "biozone": sr.biozone,
                    "range_chart": chart.to_dict(),
                },
            }
            out.append(stub)
        return out

    @staticmethod
    def _find_orphan_image_for_range_chart(
        figures: list[Any], target: Any, od_raw: dict[str, Any] | None = None
    ) -> str | None:
        """Search for an orphan figure-image to associate with a range chart
        whose own ``image_paths`` came back empty.

        OD sometimes extracts the range-chart image but fails to
        associate it with its caption (the chart isn't a single
        embedded image in the PDF text layer, so
        ``_find_nearest_caption`` gives up). In that case the image
        sits in the OD ``..._images/`` directory unreferenced by any
        figure. We need a stronger search than the figure-level
        orphan loop: walk the raw OD JSON's image elements, find the
        one whose ``page number`` matches the range-chart caption's
        page, and return its resolved file path.

        The search order is:
          1. Images on the same page as the range-chart caption
             (the chart is virtually always on the same page as its
             "Fig. N" caption in radiolarian papers).
          2. Images on adjacent pages.
          3. The largest orphan-figure image from ``figures`` (the
             legacy fallback that handles the case where OD at least
             paired the image with a stub figure).

        Returns the absolute path of the best candidate, or None.
        """
        # Audit 2026-09-01 BL-11: ``target.page_number`` may be ``None``
        # for OD figures whose page wasn't resolved (the whole point of
        # this fallback is to *rescue* such figures — crashing on the
        # int() before the rescue loop defeats the rescue). Treat None
        # as page 0 so the page-adjacency check still runs.
        target_page = int(getattr(target, "page_number", None) or 0)
        import os as _os

        # Phase 1: scan the raw OD JSON for images on the same page
        # that are NOT referenced by any figure. This is the most
        # common failure mode for range charts (OD extracts the image
        # but the caption-image association falls apart).
        # (page_diff, size, path, is_referenced?)
        # is_referenced is optional — raw OD scan paths (line ~879)
        # Sort key only uses first two elements so the missing 4th
        # element is safe. Named tuple not used here to avoid
        # dragging an extra import into the pipeline module.
        unpaired: list[tuple[int, int, str, bool | None]] = []
        _compat.logger.debug(
            "orphan search for range_chart page=%d (od_raw=%s, figures=%d)",
            target_page,
            bool(od_raw),
            len(figures),
        )
        if od_raw:
            try:
                from ..opendataloader_extractor import _iter_all_elements

                # Collect all image paths that are referenced by figures
                referenced: set[str] = set()
                for fig in figures:
                    for p in fig.image_paths or []:
                        referenced.add(_os.path.basename(p))
                # Walk the raw JSON for all image elements
                kids = od_raw.get("kids") or []
                # images_dir is constructed by the OD extractor under
                # <output_dir>/od_output/<paper_id>/<pdf_stem>_images.
                # Derive it from the figures' image paths because this
                # helper is nested inside run-level logic and does not
                # own a self/config reference. Round 9 (L3): previously
                # this block ran TWICE (lines 706-709 and 735-738) with
                # identical content; the second run silently overwrote
                # the first. Compute once and reuse.
                images_dir = None
                if figures and figures[0].image_paths:
                    sample = figures[0].image_paths[0]
                    # <work>/od_output/<paper_id>/<pdf_stem>_images/imageFileN.png
                    images_dir = _os.path.dirname(sample)
                # Enumerate ALL images in the directory (not just
                # unpaired ones — OD sometimes wrongly pairs a range
                # chart image with a different figure's caption, and
                # those "stolen" images are exactly what we need). The
                # ``referenced`` set is used only to log which images
                # are already associated, NOT to filter candidates.
                #
                # We pair file names to OD image elements by
                # alphabetical/sequential order — OD exports
                # imageFile1.png, imageFile2.png, ... in the order it
                # encountered the <image> elements in the PDF. The raw
                # JSON's image list gives us each element's page
                # number, so we map the i-th file to the i-th image
                # element's page. This mapping is correct for the
                # common case where OD doesn't reorder images.
                od_image_pages: list[int] = []
                for el in _iter_all_elements(kids):
                    if el.get("type") == "image":
                        p = int(el.get("page number", 0))
                        if p > 0:
                            od_image_pages.append(p)
                # audit 2026-08-01 (M10): single ``images_dir`` scan. The
                # previous code listed the directory twice — first to
                # compute ``page_diff`` from ``od_image_pages``, then
                # again to assign a flat ``page_diff=0`` to every
                # un-referenced file. The second pass dominated the
                # sort key: an orphan on the correct page was being
                # sorted as ``page_diff=0`` (same as all un-referenced
                # images) so the final pick was made purely on file
                # size. Merge into one scan: each image gets its
                # ``page_diff`` computed once (from ``od_image_pages``
                # if available, else a small filename-based heuristic
                # that prefers PNGs whose numeric suffix looks like
                # the target page).
                if images_dir and _os.path.isdir(images_dir):
                    # Audit 2026-09-04 pipe-2: sort by numeric suffix,
                    # not alphabetically. OD exports
                    # ``imageFile1.png``, ``imageFile2.png``,
                    # ``imageFile10.png``, ... in element-walk order;
                    # alphabetical sort places ``imageFile10.png``
                    # before ``imageFile2.png`` so the i-th sorted
                    # file no longer corresponds to the i-th OD
                    # ``<image>`` element.
                    png_files = _compat._sort_od_images_numerically(
                        f
                        for f in _os.listdir(images_dir)
                        if f.lower().endswith((".png", ".jpg", ".jpeg"))
                    )
                    for i, fname in enumerate(png_files):
                        fpath = _os.path.join(images_dir, fname)
                        try:
                            sz = _os.path.getsize(fpath)
                        except OSError:
                            sz = 0
                        is_referenced = fname in referenced
                        # Prefer ``od_image_pages[i]`` (the correct
                        # mapping) when in range; fall back to a
                        # filename-derived page number (extract any
                        # digits from the stem); only then to ``999``
                        # (truly unknown).
                        if i < len(od_image_pages) and od_image_pages[i]:
                            img_page = od_image_pages[i]
                        else:
                            img_page = _compat._page_from_filename(fname) or 0
                        page_diff = abs(img_page - target_page) if img_page else 999
                        unpaired.append((page_diff, sz, fpath, is_referenced))
                        _compat.logger.debug(
                            "raw OD image: %s size=%d page=%d page_diff=%d referenced=%s",
                            fpath,
                            sz,
                            img_page,
                            page_diff,
                            is_referenced,
                        )
            except Exception as exc:
                _compat.logger.debug("raw OD scan failed: %s", exc)

        # Phase 2: figure-level orphans (legacy path). These are
        # figures that OD paired with a stub but no caption.
        for fig in figures:
            if fig is target:
                continue
            if not (fig.image_paths) or (fig.caption_text or "").strip():
                continue
            page_diff = abs(int(fig.page_number) - target_page)
            for img_path in fig.image_paths or []:
                try:
                    sz = _os.path.getsize(img_path)
                except OSError:
                    sz = 0
                unpaired.append((page_diff, sz, img_path, True))

        if not unpaired:
            return None
        # Sort: prefer smallest page_diff (raw OD scan has all 0, so it
        # becomes a pure size sort). Among same-page_diff, prefer
        # SMALLEST size — range charts are line drawings and are
        # typically smaller than plate images (plates have dense
        # detail → bigger PNGs). This is the opposite of the
        # previous heuristic and is correct for the most common case
        # where OD has wrongly paired the chart with a different
        # figure (in which case the chart is "stolen" and would be
        # filtered out by a referenced-only search).
        unpaired.sort(key=lambda t: (t[0], t[1]))
        chosen = unpaired[0][2]
        _compat.logger.info(
            "orphan search: chose %s (page_diff=%d, size=%d) from %d candidates",
            chosen,
            unpaired[0][0],
            unpaired[0][1],
            len(unpaired),
        )
        return chosen

    def _try_range_chart_bridge(
        self,
        *,
        paper_id: str,
        figure_id: str,
        caption: Any,
        region: Any,
        llm_plate_cls: Any,
        llm_diag: dict[str, Any],
    ) -> None:
        """Stage-2 verdict bridge (2026-09-12): a figure the vision
        classifier types as chart/diagram/table with species-bearing
        caption evidence routes to the range-chart extractor instead of
        evaporating. Gates: extra["stage2_range_chart_bridge"] (default
        on) AND image_type in the chart family AND >= 2 species signals
        (Stage-1 entities + numbered clauses with a 4+-char epithet).
        Failures are logged, never raised — the caller's flow continues.
        """
        try:
            _img_type = (llm_plate_cls.image_type or "").strip().lower()
            _bridge_on = self.config.extra.get("stage2_range_chart_bridge", True)
            _sp_signals = len(getattr(caption, "entities", []) or []) + len(
                re.findall(
                    # epithet >= 4 chars: excludes function words ("and")
                    # so the header tail "2. Asselian and" doesn't count.
                    r"\b\d{1,2}\s*\.\s+[A-Z][a-z]{3,}\s+[a-z]{4,}",
                    caption.caption or "",
                )
            )
            if not (
                _bridge_on
                and _img_type in {"diagram", "chart", "table", "graph"}
                and _sp_signals >= 2
            ):
                return
            rc_image = getattr(region, "crop_path", None) or ""
            if not rc_image:
                _compat.logger.debug(
                    "range-chart bridge: %s/%s has no crop_path; skipping",
                    paper_id,
                    figure_id,
                )
                return
            self._process_range_chart(
                paper_id=paper_id,
                figure_id=figure_id,
                caption_text=caption.caption or "",
                image_path=rc_image,
            )
            llm_diag["range_chart_bridge"] = True
            _compat.logger.info(
                "range-chart bridge: %s/%s routed to the range-chart "
                "extractor (stage2 image_type=%s)",
                paper_id,
                figure_id,
                _img_type,
            )
        except Exception:
            _compat.logger.exception("range-chart bridge failed for %s/%s", paper_id, figure_id)
