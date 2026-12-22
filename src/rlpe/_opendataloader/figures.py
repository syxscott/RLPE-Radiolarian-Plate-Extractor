from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._compat import compat

if TYPE_CHECKING:
    from ..opendataloader_extractor import FigureCaptionPair


class FigureExtractionMixin:
    if TYPE_CHECKING:
        caption_window: Any
        cross_page_captions: Any
        merge_gap_pt: Any

    def _extract_unpaired_captions(
        self,
        data: dict[str, Any],
        existing_figures: list[FigureCaptionPair],
        output_dir: Path,
        paper_id: str,
    ) -> list[FigureCaptionPair]:
        """Rescue Fig. N captions that ``_extract_figures`` dropped.

        OD's caption-image pairing is fragile for figures that aren't
        embedded as single images (location maps drawn with vector
        graphics, paleogeographic maps split across two columns,
        range charts composed of multiple panels). When the
        caption-image association fails, ``_extract_figures`` either
        drops the figure entirely or merges it with a neighbouring
        plate.

        This walker:
          1. Walks the raw OD JSON ``kids`` tree and collects every
             caption whose text starts with ``Fig.`` / ``Figure`` /
             ``FIGURE``.
          2. Filters out captions whose text is already represented in
             ``existing_figures`` (so we don't double-emit).
          3. For each remaining caption, looks for the nearest
             image on the same page; falls back to no-image (the
             downstream ``_find_orphan_image_for_range_chart`` path
             can recover the chart image from the raw OD directory
             using page-number matching).
          4. Returns a list of FigureCaptionPair objects the
             downstream pipeline treats identically to a normal
             plate figure.

        Heuristic only — figures rescued here are subject to the
        same quality controls as the main path (range_chart
        classifier, hybrid species lookup, etc.).
        """
        kids = data.get("kids") or []
        if not kids:
            return []

        # 1) Collect every Fig./Figure/FIGURE caption in the document.
        all_captions: list[dict[str, Any]] = []
        for el in compat._iter_all_elements(kids):
            if el.get("type") != "caption":
                continue
            content = compat._normalize_od_caption_text((el.get("content") or "").strip())
            low = content.lower()
            # Phase 27: use the shared predicate so JA 図 markers
            # also pass this filter (line 1192 area of
            # ``_looks_like_fig_caption`` keeps its English-only
            # behaviour; only the routing filter is extended).
            if not compat._is_caption_kind_marker(low):
                continue
            if not content:
                continue
            all_captions.append(el)

        # 2) Build the set of caption texts already represented in
        #    the existing figures so we don't double-emit.
        #
        # Round 21 sampling: a stub ``FigureCaptionPair`` with
        # ``image_paths == []`` AND ``caption_text == None`` from
        # the FALLBACK branch would silently mask the real
        # ``Fig. N`` caption in this dedup — the stub's empty
        # caption_text was treated as "no caption" and the rescue
        # would skip the real Fig. caption when its 60-char prefix
        # matched an empty string (which it does, vacuously).
        # Fix: only add to the dedup set when the existing pair
        # has BOTH a non-empty caption AND non-empty image_paths.
        # Stubs (no caption, no image, or either empty) are not
        # treated as "represented" and the real Fig. caption
        # always wins.
        existing_caption_snippets = compat._represented_caption_snippets(existing_figures)

        # 3) Build a page -> images index for the same-page lookup.
        page_to_images: dict[int, list[dict[str, Any]]] = {}
        for el in compat._iter_all_elements(kids):
            if el.get("type") == "image":
                p = int(el.get("page number", 0))
                if p > 0:
                    page_to_images.setdefault(p, []).append(el)

        # audit 2026-09-04 pipe-1: an image already owned by a REAL
        # existing figure (a plate pair, or a FALLBACK pair that carries
        # both a caption and an image) must not be re-attached to a
        # rescued ``Fig. N`` caption. Before this guard the rescue picked
        # ``max(same_page_imgs, key=area)`` with no knowledge of what the
        # existing figures owned, so the same physical plate PNG ended up
        # in 2-3 different ``image_paths`` lists. The pipeline iterates
        # figures with no image-path dedup, so that PNG was segmented once
        # per caption and each pass applied a *different* caption's
        # species list to the same panels — duplicate occurrence rows and
        # species credited to a caption that never printed them. This is
        # the same protection ``_rescue_missing_images`` already
        # implements via ``claimed_basenames``.
        #
        # The ownership test mirrors the Round 21 dedup above: only a pair
        # with BOTH a non-empty caption AND non-empty image_paths counts as
        # an owner. A stub (empty caption) does not block the rescue, so
        # the real Fig. caption can still win the image it describes.
        claimed_basenames: set[str] = set()
        for fig in existing_figures:
            if isinstance(fig, dict):
                cap = (fig.get("caption_text") or "").strip()
                imgs = fig.get("image_paths") or []
            else:
                cap = (fig.caption_text or "").strip()
                imgs = list(fig.image_paths or [])
            if not (cap and imgs):
                continue
            for ip in imgs:
                try:
                    claimed_basenames.add(Path(ip).name)
                except (OSError, ValueError):
                    # Defensive: a malformed path string should not crash
                    # the whole rescue; just skip it.
                    continue

        # ...and two rescued captions in this same call must not share an
        # image either (mirrors ``rescued_used_keys`` in
        # ``_rescue_missing_images``). A caption left with no image at all
        # is emitted with ``image_paths == []`` so the downstream
        # range-chart / orphan-image path can still act on it — that is
        # strictly better than re-processing the same PNG under a foreign
        # caption.
        used_basenames: set[str] = set()

        def _img_key(el: dict[str, Any]) -> str:
            """Best-effort filesystem basename for an OD image element.

            Uses the same approximation as ``_rescue_missing_images``:
            the ``source`` field when present, else OD's
            ``imageFile{N}.png`` convention. The chosen image is re-checked
            against the *resolved* basename below, so a wrong approximation
            can only cost a lookup, never a duplicate attachment.
            """
            src = el.get("source") or ""
            if src:
                return Path(src).name
            try:
                img_id = int(el.get("id", -1) or -1)
            except (TypeError, ValueError):
                return ""
            return f"imageFile{img_id}.png" if img_id >= 0 else ""

        def _claimable(el: dict[str, Any]) -> bool:
            key = _img_key(el)
            return bool(key) and key not in claimed_basenames and key not in used_basenames

        rescued: list[FigureCaptionPair] = []
        for cap in all_captions:
            text = (cap.get("content") or "").strip()
            if not text:
                continue
            # Skip if already represented (exact 60-char prefix match
            # after stripping handles whitespace mismatches without
            # the false-positive prefix-match of the previous
            # ``text[:60] in ec or ec in text[:60]`` bidirectional
            # substring check — see Round 9 fix L4).
            if text[:60] in existing_caption_snippets:
                continue
            page = int(cap.get("page number", 0))
            # Image-selection strategy:
            #   1. Same-page images (largest by bbox area) — the common
            #      case for inline figures where the caption lives
            #      immediately under the plate.
            #   2. **Cross-page** images within ±2 pages, weighted by
            #      inverse page distance. This rescues "appendix"
            #      layouts where the paper body (and its "Fig. N"
            #      captions) is on early pages and the actual figures
            #      live on plates in the back of the PDF (e.g. some
            #      Chinese radiolarian papers put all plates on the
            #      last 5–10 pages). Without this branch those figures
            #      are silently dropped (no image → no panel rows →
            #      no downstream LLM-first / range-chart match).
            chosen_img = None
            same_page_imgs = [el for el in page_to_images.get(page, []) if _claimable(el)]
            if same_page_imgs:
                # audit 2026-07-26: bbox is [left,bottom,right,top];
                # area = (right-left)*(top-bottom), not right*top.
                chosen_img = max(
                    same_page_imgs,
                    key=lambda el: (
                        (
                            int((el.get("bounding box") or [0, 0, 0, 0])[2] or 0)
                            - int((el.get("bounding box") or [0, 0, 0, 0])[0] or 0)
                        )
                        * (
                            int((el.get("bounding box") or [0, 0, 0, 0])[3] or 0)
                            - int((el.get("bounding box") or [0, 0, 0, 0])[1] or 0)
                        )
                    ),
                )
            if chosen_img is None:
                # Search a window of pages around the caption. Phase 28:
                # the window size comes from ``self.caption_window``
                # (default 5, set by ``OpenDataLoaderExtractor.__init__``
                # or ``PipelineConfig.od_caption_window``). The legacy
                # hard-coded ±2 limit was too tight for appendix-style
                # layouts (body pp. 1–30, plates pp. 50–80) where
                # Fig. N captions can be many pages away from their
                # figures. We score each candidate by 1/(1 + page_distance)
                # so the closest image still wins, regardless of window.
                candidates: list[tuple[float, dict[str, Any]]] = []
                w = int(self.caption_window)
                # Build the offsets list once: ±1, ±2, …, ±w. Two
                # passes (positive then negative) keep the scoring
                # order intuitive — closest first.
                offsets = list(range(1, w + 1)) + list(range(-1, -w - 1, -1))
                for offset in offsets:
                    for img in page_to_images.get(page + offset, []):
                        # pipe-1: never score an image that is already owned
                        # by a real figure or claimed by an earlier rescue.
                        if not _claimable(img):
                            continue
                        score = 1.0 / (1.0 + abs(offset))
                        # Slight bonus for a large image, since
                        # appendix figures tend to be big plate pages.
                        # audit 2026-07-26: area = (right-left)*(top-bottom).
                        _bb = img.get("bounding box") or [0, 0, 0, 0]
                        area = (int(_bb[2] or 0) - int(_bb[0] or 0)) * (
                            int(_bb[3] or 0) - int(_bb[1] or 0)
                        )
                        score *= 1.0 + area / 1_000_000
                        candidates.append((score, img))
                if candidates:
                    chosen_img = max(candidates, key=lambda c: c[0])[1]
            image_paths = compat._resolve_image_paths(
                [chosen_img] if chosen_img else [], output_dir
            )
            # pipe-1 belt-and-braces: the ``_img_key`` approximation above
            # guesses the basename for source-less elements. Re-check the
            # basename OD actually resolved to, so a guessed key that
            # happens to differ from the real file can never produce a
            # duplicate attachment.
            image_paths = [
                p
                for p in image_paths
                if Path(p).name not in claimed_basenames and Path(p).name not in used_basenames
            ]
            used_basenames.update(Path(p).name for p in image_paths)
            plate_imgs = [chosen_img] if image_paths else []
            merged_bbox = compat._union_bbox(plate_imgs) if plate_imgs else None
            rescued.append(
                compat.FigureCaptionPair(
                    figure_id=(
                        f"od_fig_{paper_id}_p{page:03d}_"
                        f"{len(rescued) + len(existing_figures) + 1:02d}"
                    ),
                    page_number=page,
                    image_paths=image_paths,
                    caption_text=text,
                    merged_bbox=merged_bbox,
                    metadata={"rescued": True},
                )
            )
        if rescued:
            compat.logger.info(
                "_extract_unpaired_captions: rescued %d Fig. captions "
                "that the main pairing missed (e.g. maps, range charts, "
                "schematic diagrams).",
                len(rescued),
            )
        return rescued

    def _extract_figures(
        self, data: dict[str, Any], output_dir: Path, paper_id: str
    ) -> list[FigureCaptionPair]:
        kids: list[dict[str, Any]] = data.get("kids") or []
        if not kids:
            return []
        # 2026-12-20 live-test fix: OD splits one caption across several elements
        # and mangles the Fig.N prefix; stitch + normalize BEFORE collecting.
        kids = compat._stitch_caption_blocks(kids)
        data = {**data, "kids": kids}

        images: list[dict[str, Any]] = []
        captions: list[dict[str, Any]] = []
        for el in compat._iter_all_elements(kids):
            etype = el.get("type", "")
            if etype == "image":
                images.append(el)
            elif etype == "caption":
                captions.append(el)

        if not images:
            return []

        # PREFER: explicit "Plate N" / "Explanation of Plate N" caption paragraphs.
        # Most OA radiolarian papers use this convention; OpenDataLoader does not
        # link captions to images reliably, so we do the plate association here
        # by anchoring the figure_id to the plate number.
        plate_captions = compat._find_plate_captions(
            kids,
            caption_window=self.caption_window,
            cross_page=self.cross_page_captions,
        )
        if plate_captions:
            plate_pairs, claimed_image_ids = compat._build_figures_from_plate_captions(
                plate_captions,
                images,
                output_dir,
                paper_id,
                caption_window=self.caption_window,
            )
            # Always also include plate-less figures (so the geological/stratigraphic
            # index figures, like "Fig. 2 distribution map", still get processed).
            # Use the exact claimed image IDs (not just their page numbers) so an
            # image on a "plate page" but linked to a different plate is not
            # accidentally re-surfaced as a leftover.
            #
            # Round 21 sampling: Boughdiri 2007's non-plate images on
            # p2-p7 (strat column, litholog sections, location map,
            # outcrop photos) were silently dropped because OD's image
            # IDs are sometimes non-integer strings like ``"p011f1"``,
            # and ``int(img.get("id", -1))`` raised ``ValueError`` which
            # the broad ``except`` clause below swallowed. We now use
            # opaque string-keyed IDs (matching by the string the OD
            # JSON actually emits) so the lookup doesn't crash.
            _claimed_str: set[str] = set()
            for cid in claimed_image_ids:
                _claimed_str.add(str(cid))
            leftover_images = [img for img in images if str(img.get("id", -1)) not in _claimed_str]
            if leftover_images:
                # Build a single fallback figure for unassigned images so the
                # index-map / Fig. 2 distribution etc. still flow through the
                # matcher instead of being silently dropped.
                plate_imgs = compat._merge_nearby_images(leftover_images, gap_pt=self.merge_gap_pt)
                for plate_idx, plate_images in enumerate(plate_imgs, start=1):
                    # Build a caption lookup keyed by linked_content_id.
                    # Round 21: keys are strings (not ints) so the
                    # dict lookup survives string image IDs like
                    # ``"p011f1"``. OD emits ``linked content id`` as
                    # an integer in some versions and a string in
                    # others — we coerce both sides to ``str`` so the
                    # lookup is format-agnostic.
                    caption_for_image = compat._caption_lookup(captions)
                    plate_cap_list: list[str] = []
                    for img in plate_images:
                        img_id = img.get("id")
                        cap_text = compat._linked_caption(caption_for_image, img_id)
                        if cap_text:
                            plate_cap_list.append(cap_text)
                    caption_text = " ".join(plate_cap_list) if plate_cap_list else None
                    if not caption_text:
                        page = plate_images[0].get("page number", 1)
                        caption_text = compat._find_nearest_caption(plate_images, captions, page)
                    image_paths = compat._resolve_image_paths(plate_images, output_dir)
                    merged_bbox = compat._union_bbox(plate_images)
                    plate_pairs.append(
                        compat.FigureCaptionPair(
                            figure_id=f"od_fig_{paper_id}_p{plate_images[0].get('page number', 1):03d}_{plate_idx:02d}",
                            page_number=int(plate_images[0].get("page number", 1)),
                            image_paths=image_paths,
                            caption_text=caption_text,
                            merged_bbox=merged_bbox,
                            metadata={"unassigned": True},
                        )
                    )

        # FALLBACK: no plate captions found. Use the original spatial-merge +
        # linked-content caption association.
        else:
            plates = compat._merge_nearby_images(images, gap_pt=self.merge_gap_pt)
            pairs: list[FigureCaptionPair] = []
            for plate_idx, plate_images in enumerate(plates, start=1):
                # Build a caption lookup keyed by linked_content_id.
                # Round 21: keys are strings (not ints) so non-
                # integer image IDs (e.g. ``"p011f1"``) link to
                # captions correctly. See the plate-captions branch
                # above for the full rationale.
                caption_for_image = compat._caption_lookup(captions)

                plate_caps: list[str] = []
                for img in plate_images:
                    img_id = img.get("id")
                    cap_text = compat._linked_caption(caption_for_image, img_id)
                    if cap_text:
                        plate_caps.append(cap_text)

                caption_text = " ".join(plate_caps) if plate_caps else None

                if not caption_text:
                    page = plate_images[0].get("page number", 1)
                    caption_text = compat._find_nearest_caption(plate_images, captions, page)

                image_paths = compat._resolve_image_paths(plate_images, output_dir)
                merged_bbox = compat._union_bbox(plate_images)
                pairs.append(
                    compat.FigureCaptionPair(
                        figure_id=f"od_fig_{paper_id}_p{plate_images[0].get('page number', 1):03d}_{plate_idx:02d}",
                        page_number=int(plate_images[0].get("page number", 1)),
                        image_paths=image_paths,
                        caption_text=caption_text,
                        merged_bbox=merged_bbox,
                    )
                )

            # Post-process: there are two classes of figure that the
            # standard paths above MISSED entirely:
            #
            #   (a) Captions that have NO nearby image on the same page.
            #       The plate-caption path requires a "Plate N" caption,
            #       and the merge-by-image fallback requires at least
            #       one image element. So a caption that is on page 2 but
            #       whose image lives on page 18 ("appendix layout")
            #       produces ZERO pairs — the caption silently disappears.
            #       ``_rescue_unmatched_captions`` walks the kids tree for
            #       every "Fig. N" caption that doesn't yet belong to a
            #       pair, creates a stub pair, then delegates to
            #       ``_rescue_missing_images`` for the cross-page image
            #       attach.
            #
            #   (b) Pairs that have an empty ``image_paths`` because the
            #       fallback ``_find_nearest_caption`` only searches the
            #       same page. ``_rescue_missing_images`` attaches the
            #       nearest cross-page orphan image.
        if plate_captions:
            pairs = plate_pairs
        pairs = compat._rescue_unmatched_captions(pairs, kids, output_dir, paper_id)
        # Phase 28: forward the caption-window so the rescue hard cap
        # scales with the operator's choice (default 5 → cap 20,
        # matching the legacy behaviour).
        pairs = compat._rescue_missing_images(
            pairs, kids, output_dir, paper_id, caption_window=self.caption_window
        )
        # 2026-12-20 live-test invariant: one plate image may describe only
        # one figure; a shared basename means a caption was paired to a
        # foreign image. Keep the first claim and flag the duplicate.
        seen_basenames: set[str] = set()
        for _p in pairs:
            _kept: list[str] = []
            for _ip in _p.image_paths or []:
                _bn = Path(_ip).name
                if _bn in seen_basenames:
                    _p.metadata = dict(_p.metadata or {})
                    _p.metadata["image_pairing_conflict"] = True
                    compat.logger.warning(
                        "_extract_figures: %s shares image %s with an earlier figure — dropping the duplicate",
                        _p.figure_id,
                        _bn,
                    )
                    continue
                seen_basenames.add(_bn)
                _kept.append(_ip)
            _p.image_paths = _kept
            if not _kept:
                _p.metadata = dict(_p.metadata or {})
                _p.metadata["image_unpaired"] = True
        # 2026-12-20 live-test fix (A2): OD sometimes emits the same caption
        # twice (Liang 2021 Fig. 9: "Fig. 9 ...\n\nFig. 9 ...\nFig. 10 ...").
        # Collapse duplicate segments for every pair right before returning —
        # covers plate pairs, fallback pairs and rescued caption stubs.
        for _p in pairs:
            _cap = _p.caption_text
            if not _cap:
                continue
            _deduped = compat._dedup_caption_text(_cap)
            if _deduped != _cap:
                _p.caption_text = _deduped
                _p.metadata = dict(_p.metadata or {})
                _p.metadata["caption_deduplicated"] = True
        return pairs


def _images_within_page_range(
    images: list[dict[str, Any]], page_lo: int, page_hi: int
) -> list[dict[str, Any]]:
    """Return images whose page number is in [page_lo, page_hi] (inclusive)."""
    out = []
    for img in images:
        p = int(img.get("page number", 0) or 0)
        if page_lo <= p <= page_hi:
            out.append(img)
    return out


def _bbox_of_element(el: dict[str, Any] | None) -> tuple[float, float, float, float] | None:
    if not isinstance(el, dict):
        return None
    bb = el.get("bounding box")
    if not bb or len(bb) < 4:
        return None
    return float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])


def _select_caption_adjacent_image(
    candidates: list[dict[str, Any]], cap: dict[str, Any]
) -> list[dict[str, Any]]:
    """Pick the single image visually adjacent to a fig-kind caption.

    2026-12-20 live-test fix (Ito 2021): Fig.3 and Fig.4 captions share page 4.
    The old fig-kind pass claimed EVERY unclaimed same-page image, so Fig.3
    swallowed imageFile4 (Fig.4's plate). We now claim only the image above
    the caption (closest vertical gap), else the nearest image by vertical
    distance. Without bbox evidence we still claim just the first candidate.
    """
    if not candidates:
        return []
    cap_bb = compat._bbox_of_element(cap.get("element"))
    if cap_bb is None or len(candidates) == 1:
        return [candidates[0]]
    cap_top = cap_bb[3]

    def _score(img: dict[str, Any]) -> tuple[int, float]:
        bb = compat._bbox_of_element(img)
        if bb is None:
            return (2, float("inf"))
        if bb[1] >= cap_top - 2:
            return (0, abs(bb[1] - cap_top))
        return (1, abs(cap_top - bb[3]))

    return [min(candidates, key=_score)]


def _build_figures_from_plate_captions(
    plate_captions: list[dict[str, Any]],
    images: list[dict[str, Any]],
    output_dir: Path,
    paper_id: str,
    caption_window: int = 5,
) -> tuple[list[FigureCaptionPair], set[int]]:
    """Build FigureCaptionPair list by linking each plate caption to nearby images.

    The convention we use for linking:
      * The plate caption is on page ``P`` (or P-1; some papers print the
        figure on the left page and the caption on the facing right page).
      * The figure images for that plate are on page ``P`` (caption below
        figure) or on page ``P+1`` (figure on the next page).
      * The next plate caption's page is **not** a hard barrier — if Plate B's
        caption is on the same page as Plate A's figure, A still claims the
        figure. We process plates in caption order and skip images already
        claimed by an earlier plate.

    Returns a tuple of (pairs, claimed_image_ids) so the caller can
    exclude the *exact* images that have already been linked from the
    leftover / unassigned bucket — not just the page number, which is
    too coarse when a plate caption on page P uses images spanning
    [P, P+1] (Bandini 2011 plate 1: caption p12, actual plate image p13).

    BUG-2 (audit 2026-09-04, Zhang 2014): assignment runs in TWO passes.
    Fig-kind captions ("Fig. N" charts / maps) go first and claim their
    **same-page** images only (widening to the standard forward window
    only when the caption page has no image at all); plate-kind captions
    ("Explanation of Plate N") then take the remaining unclaimed images
    with the classic window logic. The old single pass let a plate
    caption that shares a page with a Fig. N chart steal the chart (and
    leave the fig caption with ``no_images=True``). Captions without a
    ``kind`` key (legacy fixtures / reconstructed plates) are treated as
    plate-kind, which keeps their behaviour identical to the old pass.
    """
    pairs: list[FigureCaptionPair] = []
    claimed_image_ids: set[int] = set()

    def _unclaimed_in_range(page_lo: int, page_hi: int) -> list[dict[str, Any]]:
        """Images in [page_lo, page_hi] not already claimed by an
        earlier caption."""
        out: list[dict[str, Any]] = []
        for img in images:
            p = int(img.get("page number", 0) or 0)
            if page_lo <= p <= page_hi:
                # Phase 54 audit: H3 — guard ``int()`` against non-numeric
                # ``id`` values. Some OD JSON versions write ids as
                # strings like ``"p011f1"`` (observed in Boughdiri 2007);
                # the previous ``int(img.get("id", -1))`` raised
                # ``ValueError`` that propagated up to ``extract()``'s
                # outer ``except`` and turned the entire PDF into
                # ``success=False`` with 0 figures. Round 21 fixed the
                # same pattern in ``_extract_figures`` but missed this
                # second call site.
                try:
                    img_id = int(img.get("id", -1))
                except (TypeError, ValueError):
                    img_id = -1
                if img_id not in claimed_image_ids:
                    out.append(img)
        return out

    # BUG-2 two-pass order: fig-kind first (precise same-page anchor),
    # then plate-kind (window-based). Within each pass the captions
    # keep document order.
    ordered = [c for c in plate_captions if c.get("kind") == "fig"] + [
        c for c in plate_captions if c.get("kind") != "fig"
    ]
    n = len(ordered)
    for idx, cap in enumerate(ordered):
        is_fig = cap.get("kind") == "fig"
        page_lo = cap["page_number"]
        # Phase 28: forward window now configurable via
        # ``caption_window`` (default 5 on PipelineConfig / OD
        # extractor). Covers the caption-below-figure and
        # figure-on-next-page layouts, plus appendix-style layouts
        # where plates sit a few pages after their caption. The next-
        # caption clamp below prevents Plate A from stealing images
        # that belong to Plate B even when the window is wide.
        page_hi = compat._caption_page_upper_bound(page_lo, caption_window)
        if idx + 1 < n:
            next_cap_page = ordered[idx + 1]["page_number"]
            # Clamp the forward window when the next caption is at
            # least 2 pages beyond page_lo. The conditions
            # ``next_cap_page > page_lo + 1`` and
            # ``next_cap_page >= page_lo + 2`` are mathematically
            # equivalent — there is no behavior change between them.
            # This block was previously edited to ``>=`` on the theory
            # that the original ``>`` was wrong; mutation testing
            # showed both forms are identical, so the edit is
            # reverted to keep the code minimal and the comments
            # honest.
            if next_cap_page > page_lo + 1:
                page_hi = min(page_hi, next_cap_page - 1)
            # 2026-09-12 (Bragin): ADJACENT captions must not have their
            # images swallowed either. The old condition skipped the
            # clamp when next_cap_page == page_lo + 1, so Plate 1 (p5)
            # claimed the p6 image that belongs to Plate 2 (p6) —
            # adjacent full-bleed plates starved every second plate.
            # A caption's reach now always stops before the next
            # caption's page; same-page caption pairs are protected by
            # the ``max(page_hi, page_lo)`` floor below.
            page_hi = min(page_hi, max(next_cap_page - 1, page_lo))
        page_hi = max(page_hi, page_lo)  # never invert

        if is_fig:
            # Fig-kind precision anchor (BUG-2): charts and maps are
            # captioned on the image's own page, so claim same-page
            # images first and only widen to the window when the
            # caption page has no unclaimed image at all.
            candidates = compat._select_caption_adjacent_image(
                _unclaimed_in_range(page_lo, page_lo), cap
            )
            if not candidates:
                # 2026-09-12: when widening, skip pages claimed by a
                # cross-page journal caption — those full-bleed pages
                # belong to the plate whose caption prints on the NEXT
                # page ("Fig. 4. Morphology ..." on p9 must not steal
                # the p10 plate that p11's "Figs. 1–11. ..." explains).
                _xp_pages = {
                    c.get("page_number")
                    for c in plate_captions
                    if c.get("recovered_via") == "journal_cross_page"
                }
                # 2026-09-12 (Bragin): widening is capped at the ADJACENT
                # page. A fig/map caption whose own page has no image is
                # an inline body figure; images 2+ pages away are almost
                # always full-bleed PLATES that the plate pass must
                # claim ("Fig.2. geological map" on p3 claiming the p5/p6
                # plates starved Plate 1/2 to imgs=0). Fig captions that
                # genuinely point 2+ pages ahead are rare and are better
                # served by _rescue_missing_images than by theft.
                _widen_hi = min(page_lo + 1, page_hi)
                candidates = compat._select_caption_adjacent_image(
                    [
                        im
                        for im in _unclaimed_in_range(page_lo, _widen_hi)
                        if int(im.get("page number", 0) or 0) not in _xp_pages
                    ],
                    cap,
                )
        else:
            # Candidate images: in [page_lo, page_hi], not already claimed.
            candidates = _unclaimed_in_range(page_lo, page_hi)

        if not candidates:
            # No images found for this plate caption; skip but record the caption
            # so the downstream matcher still sees the text.
            pairs.append(
                compat.FigureCaptionPair(
                    figure_id=f"od_plate_{paper_id}_p{page_lo:03d}_pl{cap['plate_number']:02d}",
                    page_number=page_lo,
                    image_paths=[],
                    caption_text=cap["content"],
                    merged_bbox=None,
                    metadata={"plate_number": cap["plate_number"], "no_images": True},
                )
            )
            continue

        # Mark these image IDs as claimed so the next plate's forward search
        # doesn't re-grab them.
        for img in candidates:
            # Phase 54 audit: H3 — see comment above. Skip non-numeric
            # ids entirely; the ``claimed_image_ids`` set only exists to
            # avoid double-grabbing, so dropping one is harmless.
            try:
                img_id = int(img.get("id", -1))
            except (TypeError, ValueError):
                continue
            if img_id >= 0:
                claimed_image_ids.add(img_id)

        image_paths = compat._resolve_image_paths(candidates, output_dir, paper_id=paper_id)
        merged_bbox = compat._union_bbox(candidates)
        # Anchor the figure_id on the first image's page.
        first_page = int(candidates[0].get("page number", page_lo))
        pairs.append(
            compat.FigureCaptionPair(
                figure_id=f"od_plate_{paper_id}_p{first_page:03d}_pl{cap['plate_number']:02d}",
                page_number=first_page,
                image_paths=image_paths,
                caption_text=cap["content"],
                merged_bbox=merged_bbox,
                metadata={
                    "plate_number": cap["plate_number"],
                    # 2026-09-12: propagate the caption-strategy tag
                    # (e.g. "journal_cross_page") so downstream stages
                    # get the same fig_type protection as the OCR
                    # rescue paths (pipeline reads this key).
                    **(
                        {
                            "caption_recovered_via": cap["recovered_via"],
                            "caption_recovered_confidence": 0.65,
                        }
                        if cap.get("recovered_via")
                        else {}
                    ),
                },
            )
        )
    return pairs, claimed_image_ids


def _resolve_image_paths(
    images: list[dict[str, Any]],
    output_dir: Path,
    paper_id: str | None = None,
) -> list[str]:
    """Resolve the absolute file path of each image element.

    Two strategies are tried in order:

    1. **Direct source field** (preferred when OD populated it): if
       the image element carries a ``source`` key, the path is built
       relative to ``output_dir``. Some OD builds emit a relative
       source like ``".../foo_images/imageFile1.png"``; we resolve
       that against ``output_dir`` whether the prefix is present or
       not.
    2. **Position-based fallback** (the common case for our corpus):
       the image elements from ``_iter_all_elements`` are returned in
       the same order OD exported them, and OD's exporter names them
       ``imageFile1.png``, ``imageFile2.png``, … in that order. The
       ``_<pdf_stem>_images/`` directory is found by walking
       ``output_dir``. Each image element's 1-based position in
       the full walk maps to ``imageFile{N}.png`` (e.g. the 3rd
       image in walk order → ``imageFile3.png``).

    The previous version relied solely on strategy 1; the new
    fallback rescues papers where the source field is absent (e.g.
    Uchino 2017 — the image elements have id/page/bbox but no
    ``source``).
    """
    paths: list[str] = []
    seen: set[str] = set()

    # Strategy 1: per-image ``source`` field.
    for img in images:
        src = img.get("source")
        if not src:
            continue
        candidate = output_dir / src
        if candidate.exists() and str(candidate) not in seen:
            paths.append(str(candidate))
            seen.add(str(candidate))
    if paths:
        return paths

    # Strategy 2: position-based fallback. We need the
    # ``<images_dir>`` (the directory OD exported to) which is
    # under ``output_dir/od_output/<paper_id>/<pdf_stem>_images/``.
    # When ``paper_id`` is known we scope the search to the
    # paper-specific subdirectory so a multi-paper work_dir picks
    # the correct paper's images instead of alphabetically-first.
    images_dir: Path | None = None
    if paper_id:
        scoped = output_dir / "od_output" / paper_id
        if scoped.is_dir():
            for candidate in sorted(scoped.glob("*_images")):
                if candidate.is_dir() and (candidate / "imageFile1.png").exists():
                    images_dir = candidate
                    break
    if images_dir is None:
        for candidate in output_dir.rglob("*_images"):
            if candidate.is_dir() and (candidate / "imageFile1.png").exists():
                images_dir = candidate
                break
    if images_dir is None:
        return paths  # empty
    # imageFileN.png was exported by OD in the same order the
    # image elements appear in the kids tree (``_iter_all_elements``
    # yields them depth-first). The mapping is: N-th image in the
    # depth-first walk → imageFileN.png. We therefore need to
    # compute the *absolute* index of each image in the full walk,
    # not the relative index within the ``images`` argument (which
    # may be a subset). The full walk is recovered via
    # ``_collect_images_from_output_dir``.
    all_images = compat._collect_images_from_output_dir(output_dir, images_dir, paper_id=paper_id)
    # Use (page, id) as the key — ``id(img)`` is the Python object
    # identity, which is NOT stable across re-reads of the JSON
    # (each ``json.load`` produces fresh dict objects). (page, id)
    # uniquely identifies an image element across reads.
    # Audit 2026-07-26 B3: ``id`` may be a non-numeric string (e.g.
    # "p011f1" in Boughdiri 2007); use str() so the key is stable
    # across all_images construction and lookup without raising
    # ValueError on int().
    full_index: dict[tuple[int, str], int] = {
        (int(img.get("page number", 0) or 0), str(img.get("id", 0) or 0)): idx
        for idx, img in enumerate(all_images, start=1)
    }
    for img in images:
        key = (int(img.get("page number", 0) or 0), str(img.get("id", 0) or 0))
        idx = full_index.get(key)
        if idx is None:
            continue
        candidate = images_dir / f"imageFile{idx}.png"
        if candidate.exists() and str(candidate) not in seen:
            paths.append(str(candidate))
            seen.add(str(candidate))
    return paths


def _collect_images_from_output_dir(
    output_dir: Path,
    images_dir: Path | None = None,
    paper_id: str | None = None,
) -> list[dict[str, Any]]:
    """Collect every image element from the OD JSON under output_dir.

    Mirrors what ``OpenDataLoaderExtractor.extract`` writes: a single
    JSON under ``<output_dir>/od_output/<paper_id>/<pdf_stem>.json``.
    Used by :func:`_resolve_image_paths` to compute the absolute
    imageFileN index for a given image element.

    When ``images_dir`` is provided, the JSON is looked up next to
    it (the same parent directory and the same paper_id). This
    prevents a multi-paper ``work_dir`` from returning another
    paper's JSON. Returns [] when no JSON is found.

    When ``paper_id`` is provided (without images_dir), we scope
    the recursive search to the paper-specific subdirectory so
    multi-paper ``work_dir``s return the correct paper's images
    instead of merging all papers (which collides on (page, id)
    keys). Returns [] when no JSON is found.
    """
    if images_dir is not None:
        # The JSON file shares the parent of ``images_dir``. We
        # glob for the first ``*.json`` in the same directory and
        # accept it. (More than one PDF in the same paper_id is
        # unusual and would have produced multiple _images dirs.)
        parent = images_dir.parent
        for path in sorted(parent.glob("*.json")):
            if "_images" in str(path):
                continue
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            kids = data.get("kids") or []
            return compat._collect_images(kids)
        return []
    # Fallback: scope to paper_id subdirectory when known so a
    # multi-paper work_dir resolves the right paper's JSON.
    if paper_id:
        paper_dir = output_dir / "od_output" / paper_id
        if paper_dir.is_dir():
            for path in sorted(paper_dir.glob("*.json")):
                if "_images" in str(path):
                    continue
                try:
                    with path.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                except (OSError, ValueError):
                    continue
                kids = data.get("kids") or []
                return compat._collect_images(kids)
        return []
    # No paper_id and no images_dir — search the whole output_dir.
    # Single-paper case: take the only/first JSON. Multi-paper case
    # with no paper_id hint: fall back to merging all (suboptimal
    # because (page, id) keys can collide; callers should pass
    # paper_id when possible).
    json_files = sorted(output_dir.rglob("*.json"))
    collected: list[dict[str, Any]] = []
    for path in json_files:
        if "_images" in str(path):
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        kids = data.get("kids") or []
        collected.extend(compat._collect_images(kids))
    return collected


def _find_nearest_caption(
    plate_images: list[dict[str, Any]],
    all_captions: list[dict[str, Any]],
    page: int,
) -> str | None:
    """Find the caption closest (vertically) to the plate on the same page.

    Ties are broken by the caption's spatial-info availability: a caption
    with a real ``bounding box`` wins over one without (the no-bbox case
    is the common OpenDataLoader quirk where OD parses the caption text
    but didn't expose its layout coords). Pre-fix, all no-bbox captions
    tied at ``dist = plate_bottom - 0 = plate_bottom`` and the winner was
    whichever appeared first in ``all_captions`` — essentially random,
    often the wrong figure's caption.
    """
    if not plate_images:
        return None
    plate_bottom = min(compat._bbox_bottom(img) for img in plate_images)

    best_dist = float("inf")
    best_has_bbox = False
    best_text: str | None = None
    for cap in all_captions:
        if cap.get("page number") != page:
            continue
        cap_bottom = compat._bbox_bottom(cap)
        cap_has_bbox = bool(cap.get("bounding box"))
        # Prefer captions just below the plate
        if cap_bottom > plate_bottom:
            continue
        dist = plate_bottom - cap_bottom
        # Tighten the tie-break: lower distance wins; if equal, the caption
        # with a bounding box wins; if still tied, first-encountered wins.
        # We model "first-encountered wins" by leaving best_* unchanged
        # when the new candidate is strictly worse on (dist, has_bbox).
        is_better = dist < best_dist or (dist == best_dist and cap_has_bbox and not best_has_bbox)
        if is_better:
            best_dist = dist
            best_has_bbox = cap_has_bbox
            best_text = cap.get("content")
    return best_text


def _bbox_bottom(el: dict[str, Any]) -> float:
    bb = el.get("bounding box")
    return float(bb[1]) if bb and len(bb) >= 4 else 0.0
