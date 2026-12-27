"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .figures import Any, Path
    from .types import FigureCaptionPair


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
    from .figures import compat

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
    # then plate-kind (window-based). Explicit facing-page plates are
    # processed first because their adjacent-page image may share a page
    # with a chart caption; the facing-page statement is stronger evidence
    # than the chart's generic same-page heuristic.
    def _is_facing_plate(cap: dict) -> bool:
        return (
            (cap.get("kind") != "fig" or cap.get("plate_like", False))
            and "facing page" in str(cap.get("content") or "").lower()
        )

    ordered = [c for c in plate_captions if _is_facing_plate(c)] + [
        c
        for c in plate_captions
        if c.get("kind") == "fig" and not c.get("plate_like", False)
    ] + [
        c
        for c in plate_captions
        if not _is_facing_plate(c)
        and not (c.get("kind") == "fig" and not c.get("plate_like", False))
    ]
    n = len(ordered)
    for idx, cap in enumerate(ordered):
        is_fig = cap.get("kind") == "fig" and not cap.get("plate_like", False)
        is_facing_plate = _is_facing_plate(cap)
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
        if is_facing_plate:
            # The facing page is the explicitly named target. Do not let a
            # caption printed on that same adjacent page clamp the window
            # away before the plate can claim its image.
            page_hi = max(page_hi, page_lo + 1)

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
            # Plate captions may describe a full-bleed plate on the facing
            # page. Search one page back as well as forward. A plate can be
            # exported as several image components, so once the target page
            # is selected keep every component on that page rather than
            # silently dropping all but the largest image.
            def _area(img: dict) -> int:
                bb = img.get("bounding box") or [0, 0, 0, 0]
                return max(0, int(bb[2] or 0) - int(bb[0] or 0)) * max(
                    0, int(bb[3] or 0) - int(bb[1] or 0)
                )

            if is_facing_plate:
                window = _unclaimed_in_range(max(1, page_lo - 1), min(page_hi, page_lo + 1))
            else:
                window = _unclaimed_in_range(max(1, page_lo - 1), page_hi)
            same_page = [im for im in window if int(im.get("page number", 0) or 0) == page_lo]
            adjacent = [im for im in window if int(im.get("page number", 0) or 0) != page_lo]

            def _page_area_score(page: int) -> tuple[int, int]:
                page_images = [im for im in adjacent if int(im.get("page number", 0) or 0) == page]
                # Prefer the page carrying the most plate area; break ties
                # toward the following page, the common facing-page layout.
                return sum(_area(im) for im in page_images), 1 if page == page_lo + 1 else 0

            if is_facing_plate and adjacent:
                target_page = max(
                    {int(im.get("page number", 0) or 0) for im in adjacent},
                    key=_page_area_score,
                )
                candidates = [
                    im for im in adjacent if int(im.get("page number", 0) or 0) == target_page
                ]
            elif same_page:
                candidates = same_page
            elif adjacent:
                target_page = max(
                    {int(im.get("page number", 0) or 0) for im in adjacent},
                    key=_page_area_score,
                )
                candidates = [
                    im for im in adjacent if int(im.get("page number", 0) or 0) == target_page
                ]
            else:
                candidates = window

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
    from .figures import compat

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
