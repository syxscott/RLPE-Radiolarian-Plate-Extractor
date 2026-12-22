from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._compat import compat

if TYPE_CHECKING:
    from ..opendataloader_extractor import FigureCaptionPair

_RESCUE_CAPTION_MARKER_RE = re.compile(
    r"(?:Plate|Figs?|Figure|図版|図|图版|图)\s*\.?\s*[^\d]{0,3}\d",
    re.IGNORECASE,
)

# Clause-list heuristic for band OCR that lost its header entirely
# (observed on Soeka p10: EasyOCR read "Spongatractus pachystylus
# (Ehrenberg) 8. Amphicraspedum prolixum ... 9. Actinoma panujui ..."
# — the species clauses survived but every "Figs."/“Plate” token was
# dropped). A real plate caption lists numbered clauses; requiring 3+
# number-prefixed capitalized words keeps body-text bands from firing.
_RESCUE_CLAUSE_LIST_RE = re.compile(r"\b\d{1,2}\s*\.?\s+[A-Z][a-z]{3,}")


def _rescue_orphan_plate_pages_marker_check(recovered: str) -> tuple[bool, str]:
    """Decide whether band-OCR ``recovered`` text looks like a figure
    caption. Returns ``(ok, probe)`` — ``probe`` is the truncated text
    the caller may reuse for logging / plate-number extraction.

    Lenient by design (audit 2026-09-05, Soeka incident): OCR text
    often starts mid-caption ("Figs. 1-2. Species ..." — the plural
    form defeats both _PLATE_CAPTION_RE's "Plate" anchor and
    _FIG_CAPTION_RE's singular "Fig" shape; the "Plate N" header itself
    may sit ABOVE the image bbox and never reach the band; OCR noise
    can corrupt the digit, e.g. "Figs. [-2"), so:

    1. SEARCH (don't anchor) for a caption marker within the first
       120 chars, allowing up to 3 noise chars before the digit.
    2. OR accept a header-less species-clause list: 3+ matches of
       ``\\d{1,2}.? Capitalized-word`` anywhere in the text.
    """
    probe = recovered.lstrip()[:120]
    if compat._RESCUE_CAPTION_MARKER_RE.search(probe):
        return True, probe
    if len(compat._RESCUE_CLAUSE_LIST_RE.findall(recovered)) >= 3:
        return True, probe
    return False, probe


def _rescue_unmatched_captions(
    pairs: list[FigureCaptionPair],
    kids: list[dict[str, Any]],
    output_dir: Path,
    paper_id: str,
) -> list[FigureCaptionPair]:
    """Create stub FigureCaptionPair entries for Fig. captions that
    the main ``_extract_figures`` paths dropped.

    Both standard paths derive pairs from the IMAGES (plate captions
    attached to plate figures, or merge-by-image fallback when there
    is no plate caption). A caption that has no associated image at
    all never becomes a pair and is silently lost. This is the
    classic "text and figures separated into front matter and
    appendix" layout: body text + "Fig. 1." captions on pages 1-10,
    actual figures on pages 11-20.

    The function walks the kids tree for every caption that starts
    with "Fig. N" or "FIGURE" and whose text isn't already attached
    to a pair (matched by a 60-character prefix snippet, the same
    heuristic used by ``_extract_unpaired_captions``). Each
    unmatched caption becomes a new FigureCaptionPair with
    empty ``image_paths``; ``_rescue_missing_images`` (called
    immediately after) attaches the nearest cross-page image.
    """
    # Build the set of caption snippets that are already attached.
    #
    # Round 21 sampling: stubs with empty ``caption_text`` (e.g. the
    # FALLBACK branch's no-caption pair) must NOT block this rescue
    # from emitting the real ``Fig. N`` caption. Only count pairs
    # that have a non-empty caption (i.e. real, not stubs) when
    # building the dedup set. Round 9 (L4) noted that the previous
    # bidirectional substring check ``text[:60] in s or s in text[:60]``
    # over-matched ("Fig. 1" is a prefix of "Fig. 10 ..."); the
    # new check uses exact 60-char prefix equality like
    # ``_extract_unpaired_captions``.
    existing_snippets: set[str] = set()
    for p in pairs:
        cap = (p.caption_text or "").strip()
        if cap:
            existing_snippets.add(cap[:60])
    # Walk captions.
    rescued: list[FigureCaptionPair] = []
    all_caps = [el for el in compat._iter_all_elements(kids) if el.get("type") == "caption"]
    for cap_el in all_caps:
        text = compat._normalize_od_caption_text((cap_el.get("content") or "").strip())
        low = text.lower()
        # Phase 27: shared predicate — JA 図 markers now pass this
        # filter alongside English Fig./Figure prefixes. See
        # ``_is_caption_kind_marker`` for the canonical list.
        if not compat._is_caption_kind_marker(low):
            continue
        if not text:
            continue
        # Round 21: use exact 60-char prefix match (NOT the
        # bidirectional substring check that was retired in
        # Round 9 L4). This avoids spurious "Fig. 1" / "Fig. 10"
        # collisions and over-matches on empty strings.
        if text[:60] in existing_snippets:
            continue
        page = int(cap_el.get("page number", 0))
        existing_snippets.add(text[:60])
        rescued.append(
            compat.FigureCaptionPair(
                figure_id=(f"od_fig_{paper_id}_p{page:03d}_{len(pairs) + len(rescued) + 1:02d}"),
                page_number=page,
                image_paths=[],
                caption_text=text,
                merged_bbox=None,
                metadata={"rescued_caption": True},
            )
        )
    if rescued:
        compat.logger.info(
            "_rescue_unmatched_captions: created %d Fig. caption stub(s) "
            "for appendix-style layouts (text on early pages, plates on "
            "later pages).",
            len(rescued),
        )
    return list(pairs) + rescued


def _rescue_missing_images(
    pairs: list[FigureCaptionPair],
    kids: list[dict[str, Any]],
    output_dir: Path,
    paper_id: str,
    caption_window: int = 5,
) -> list[FigureCaptionPair]:
    """Pair caption-only figures with the nearest cross-page image.

    The main ``_extract_figures`` path pairs captions with images on
    the SAME page. When the paper body is on early pages and the
    actual plates are appended at the end (common in Chinese
    radiolarian journals — "图版 I/II/III" at the back), the same-
    page lookup finds nothing and the figure is emitted with an
    empty ``image_paths``. Without this rescue the figure is
    silently dropped downstream and the user gets no panel rows.

    The rescue:
      1. Walk the kids tree for every image that is NOT already
         referenced by a figure's image_paths (i.e. an "orphan" image).
      2. Walk the pairs list for every figure whose image_paths is
         empty AND that has a non-empty caption.
      3. For each orphan caption, find the nearest orphan image by
         ``1/(1 + |page_diff|)`` weighted by image area, within a
         ±3 page window. (Same heuristic used in
         ``_extract_unpaired_captions``.)
      4. Resolve the image to a filesystem path via
         ``_resolve_image_paths``.

    Returns the (possibly augmented) pairs list. Existing image_paths
    are not disturbed.
    """
    # Cross-page rescue: each caption-only pair needs the closest
    # orphan image. 2026-12-20 live-test fix (Ito 2021): an image is
    # claimed AT MOST ONCE across the whole paper. The old comment
    # allowed reuse of plate-pair images, which attached imageFile5 to
    # both Fig.4 and Fig.5 — Fig.4's caption then described Fig.5's
    # pixels. A caption with no available image stays image-less and is
    # stamped ``image_unpaired`` instead of borrowing a foreign plate.
    rescued_used_keys: set[tuple[int, int]] = set()

    # Round 9 (Bug-H3): collect the basenames of every image_path
    # already attached to a pair (plate figures, prior rescues, anything).
    # Without this, the orphan pool below included plate-pair images and
    # a caption-only rescue would happily steal them — causing the same
    # physical image to be attached to two different figures downstream.
    claimed_basenames: set[str] = set()
    for p in pairs:
        for ip in p.image_paths or []:
            try:
                claimed_basenames.add(Path(ip).name)
            except (OSError, ValueError):
                # Defensive: a malformed path string should not crash
                # the whole rescue; just skip it.
                pass

    # Collect every image element in the document, then drop the
    # already-paired ones (by file basename — the (page, id) approach
    # would also work but doesn't survive a re-read of the JSON where
    # ids can collide across pages in pathological cases).
    orphan_imgs: list[dict[str, Any]] = []
    for el in compat._iter_all_elements(kids):
        if el.get("type") != "image":
            continue
        page = int(el.get("page number", 0) or 0)
        # Audit 2026-07-26 B3: guard ``int()`` against non-numeric ``id``
        # values (e.g. "p011f1" in Boughdiri 2007). Mirrors the Phase 54
        # H3 fix at lines 1887-1889; without this the ValueError killed
        # the entire PDF extraction via _extract_figures -> _rescue.
        try:
            img_id = int(el.get("id", -1) or -1)
        except (TypeError, ValueError):
            img_id = -1
        if (page, img_id) in rescued_used_keys:
            continue
        # Skip images already attached to a pair. We approximate by
        # basename — for OD exports this is "imageFileN.png" so the
        # match is deterministic. A more sophisticated check would
        # resolve the image to its filesystem path first, but that
        # requires the same lookup logic as ``_resolve_image_paths``
        # and would be O(N*M); basename match is O(N+M) and correct
        # for OD's naming convention.
        src = el.get("source") or ""
        basename = Path(src).name if src else f"imageFile{img_id}.png"
        if basename and basename in claimed_basenames:
            continue
        orphan_imgs.append(el)

    if not orphan_imgs:
        return pairs

    def _bbox_area(el: dict[str, Any]) -> int:
        bb = el.get("bounding box") or [0, 0, 0, 0]
        # bb = [left, bottom, right, top]; area = width * height.
        # audit 2026-07-26: was bb[2]*bb[3] (right*top), not the area.
        w = int(bb[2] or 0) - int(bb[0] or 0)
        h = int(bb[3] or 0) - int(bb[1] or 0)
        return max(0, w) * max(0, h)

    out_pairs: list[FigureCaptionPair] = []
    for p in pairs:
        if p.image_paths:
            out_pairs.append(p)
            continue
        if not (p.caption_text or "").strip():
            out_pairs.append(p)
            continue
        # This is a caption-only figure — try to attach the nearest
        # orphan image within ±3 pages.
        cap_page = int(p.page_number or 0)
        best_score: float = -1.0
        best_img: dict[str, Any] | None = None
        for img in orphan_imgs:
            img_page = int(img.get("page number", 0) or 0)
            try:
                img_id = int(img.get("id", -1) or -1)
            except (TypeError, ValueError):
                img_id = -1
            # Skip images already attached to another stub pair in
            # THIS rescue call, and images claimed by any earlier pair
            # (including ones picked earlier in this same loop).
            if (img_page, img_id) in rescued_used_keys:
                continue
            src = img.get("source") or ""
            basename = Path(src).name if src else (f"imageFile{img_id}.png" if img_id >= 0 else "")
            if basename and basename in claimed_basenames:
                continue
            page_diff = abs(img_page - cap_page)
            # Phase 28: rescue hard cap is now ``caption_window * 4``.
            # At the default ``caption_window=5`` the cap remains at
            # 20 (= 5×4) — fully backward compatible. Operators who
            # widen ``--od-caption-window`` to 10 get a ±40 rescue
            # radius (covers "plates clustered at end" of a 50-page
            # paper) without needing a separate flag. The 4× factor
            # keeps the rescue radius proportionally larger than the
            # Fig.-caption window, which is appropriate because
            # rescue is a last-chance catch-all rather than the
            # primary pairing path.
            if not compat._within_rescue_window(page_diff, caption_window):
                continue
            # Inverse-page-distance weight × area bonus (prefer the
            # largest image on the closest page).
            score = 1.0 / (1.0 + page_diff) * (1.0 + _bbox_area(img) / 1_000_000)
            if score > best_score:
                best_score = score
                best_img = img
        if best_img is not None:
            resolved = compat._resolve_image_paths([best_img], output_dir)
            if resolved:
                p.image_paths = resolved
                p.metadata = dict(p.metadata or {})
                p.metadata["cross_page_rescue"] = True
                p.metadata["rescue_page_diff"] = abs(
                    int(best_img.get("page number", 0) or 0) - cap_page
                )
                # The image is now used — mark it so a later pair
                # doesn't try to grab the same image.
                try:
                    _rescued_id = int(best_img.get("id", -1) or -1)
                except (TypeError, ValueError):
                    _rescued_id = -1
                rescued_used_keys.add((int(best_img.get("page number", 0) or 0), _rescued_id))
                _src = best_img.get("source") or ""
                _picked_bn = Path(_src).name if _src else f"imageFile{_rescued_id}.png"
                claimed_basenames.add(_picked_bn)
                claimed_basenames.add(Path(resolved[0]).name)
        if not p.image_paths:
            p.metadata = dict(p.metadata or {})
            p.metadata["image_unpaired"] = True
            compat.logger.warning("_rescue_missing_images: %s has no available image", p.figure_id)
        out_pairs.append(p)
    return out_pairs


class OrphanPlateRescueMixin:
    if TYPE_CHECKING:
        _get_or_init_ocr_engine: Any
        merge_gap_pt: Any
        ocr_lang: Any
        ocr_zoom: Any
        rescue_ocr: Any
        rescue_ocr_inprocess: Any

    def _rescue_orphan_plate_pages(
        self,
        pdf_path: Path,
        figures: list[FigureCaptionPair],
        data: dict[str, Any],
        output_dir: Path,
        paper_id: str,
    ) -> list[FigureCaptionPair]:
        """Promote image-bearing pages that NO figure pair covers into
        figures, using OCR on the page's caption band.

        2026-09-12: the rescue's full-page OCR is the native-crash
        hotspot on this machine (EasyOCR CRAFT + torch conv access
        violation inside the multi-DLL pipeline process — see the
        faulthandler stack). ``rescue_ocr=False`` (extra key
        ``od_orphan_rescue_ocr``) skips the OCR-based rescue entirely;
        orphan pages then stay unrescued but the run survives.

        Audit 2026-09-05 (completeness test, Soeka_2019 incident): the
        standard paths all depend on the PDF text layer —
        ``_find_plate_captions`` regex-matches "Plate N" text, and the
        merge-by-image fallback relies on OD's caption/image linkage.
        When a caption page's text layer is missing or uses a shifted
        font encoding (observed: "Plate" stored as "3ODWH", ASCII +29),
        those pages never become figures and every panel on them is
        silently lost — ``_ocr_missing_captions`` cannot help because
        it only fires for figures that already exist with an empty
        caption.

        This pass is the LAST-chance net:

        1. Collect every ``image`` element from the OD tree; compute
           the set of pages already covered by extracted figures.
        2. For each uncovered page, merge its images spatially
           (``_merge_nearby_images``) and skip groups whose union
           bbox is under 15% of the page area (logos, decorations).
        3. Render the caption band under the image group and OCR it
           (same machinery as ``_ocr_missing_captions``). The page is
           promoted ONLY when the OCR text starts with a recognisable
           caption marker (``Plate N`` / ``Fig. N`` / 図版 N / 图版 N) —
           otherwise the page is left alone (no fabricated captions).
        4. Promoted figures carry
           ``metadata["caption_recovered_via"] = "ocr_page_rescue"``
           so downstream stages (and auditors) can trace their origin.

        Cost: one OCR call per uncovered image page (~seconds each on
        EasyOCR CPU). Rescuing nothing (no uncovered pages, EasyOCR
        unavailable, or no caption-looking OCR) returns the input
        unchanged.
        """
        # Bail out early on missing optional deps, mirroring
        # _ocr_missing_captions' conservative dependency handling.
        if not self.rescue_ocr:
            compat.logger.info(
                "orphan-page rescue OCR disabled (od_orphan_rescue_ocr=false); "
                "skipping the native-crash-prone full-page OCR"
            )
            return figures
        try:
            import easyocr  # noqa: F401
            import fitz  # noqa: F401  # PyMuPDF
            import numpy as np
        except Exception:
            compat.logger.info("EasyOCR/PyMuPDF unavailable; skipping orphan-page rescue")
            return figures
        ocr_engine = self._get_or_init_ocr_engine()
        if ocr_engine is None:
            return figures

        kids: list[dict[str, Any]] = (data or {}).get("kids") or []
        if not kids:
            return figures
        all_images = [el for el in compat._iter_all_elements(kids) if el.get("type") == "image"]
        if not all_images:
            return figures

        covered_pages = {fig.page_number for fig in figures if fig.page_number >= 1}
        by_page: dict[int, list[dict[str, Any]]] = {}
        for img in all_images:
            try:
                page = int(img.get("page number", 0) or 0)
            except (TypeError, ValueError):
                continue
            if page >= 1 and page not in covered_pages:
                by_page.setdefault(page, []).append(img)
        if not by_page:
            return figures

        existing_ids = {fig.figure_id for fig in figures}
        rescued: list[FigureCaptionPair] = []
        try:
            doc = compat.fitz.open(str(pdf_path))
        except Exception:
            compat.logger.warning(
                "PyMuPDF could not open %s; orphan-page rescue disabled", pdf_path
            )
            return figures

        # 2026-09-12 (subprocess isolation): phase 1 — collect OCR jobs
        # WITHOUT running any OCR. The grouping / coverage decisions are
        # pure geometry, safe in-process; the crash-prone part is only
        # the EasyOCR inference, which phase 2 runs in an isolated worker
        # (one model load for the whole batch; a native crash kills at
        # most the rescue, never the pipeline).
        ocr_jobs: list[dict[str, Any]] = []
        job_meta: list[tuple[int, int, list[dict[str, Any]]]] = []
        for page in sorted(by_page):
            page_images = by_page[page]
            page_index = page - 1
            if page_index >= len(doc):
                continue
            # Skip small decorations: a group must cover >= 15% of
            # the page area to be worth an OCR call.
            groups = compat._merge_nearby_images(page_images, gap_pt=self.merge_gap_pt)
            page_area = float(doc[page_index].rect.width) * float(doc[page_index].rect.height)
            for group_idx, group in enumerate(groups, start=1):
                bbox = compat._union_bbox(group)
                if bbox is None:
                    continue
                left, bottom, right, top = bbox
                if (right - left) * (top - bottom) < 0.15 * page_area:
                    continue
                # F1 (audit 2026-09-06): full-page scanned plates —
                # when the image group covers >60% of the page there
                # is no caption band "below" the figure; the caption
                # is printed ON the plate itself. OCR the whole page.
                coverage = (right - left) * (top - bottom) / page_area
                mode = "full" if coverage > 0.6 else "band"
                ocr_jobs.append({"page_index": page_index, "mode": mode, "bbox": list(bbox)})
                job_meta.append((page, group_idx, group))

        # Phase 2 — batch OCR. Default: isolated worker subprocess
        # (native-crash containment). In-process fallback only when the
        # operator explicitly opts in (used by tests).
        inprocess = bool(self.rescue_ocr_inprocess)
        if inprocess:
            texts = []
            for job in ocr_jobs:
                try:
                    if job["mode"] == "full":
                        texts.append(
                            compat._ocr_full_page(
                                doc, job["page_index"], ocr_engine, np, zoom=self.ocr_zoom
                            )
                        )
                    else:
                        texts.append(
                            compat._ocr_caption_band(
                                doc, job["page_index"], job["bbox"], ocr_engine, np
                            )
                        )
                except Exception:
                    texts.append(None)
        else:
            texts = compat._run_rescue_ocr_batch(
                pdf_path, ocr_jobs, self.ocr_lang, output_dir, zoom=self.ocr_zoom
            )
        if not texts or all(t is None for t in texts):
            if ocr_jobs:
                compat.logger.info(
                    "orphan-page rescue: %d OCR job(s) yielded no text; "
                    "rescue degraded (worker crash or no caption markers)",
                    len(ocr_jobs),
                )
            return figures

        # Phase 3 — promotion checks (marker / dedup / id assignment),
        # unchanged from the original single-loop implementation.
        recovered_by_job = list(zip(job_meta, texts))
        for (page, group_idx, group), recovered in recovered_by_job:
            if not recovered:
                continue
            if True:
                ok, probe = compat._rescue_orphan_plate_pages_marker_check(recovered)
                if not ok:
                    compat.logger.debug(
                        "orphan-page rescue: page %d OCR text %r lacks a caption marker; skipping",
                        page,
                        probe[:40],
                    )
                    continue
                # Duplicate-caption guard: OD sometimes leaves a
                # stray image on a neighbouring page whose caption
                # band reads the SAME caption as an existing pair
                # (observed on Soeka p3, duplicating p4's Figure 2
                # chart caption). Near-identical text = same
                # figure, not a new one.
                is_dup = False
                for existing in figures:
                    ratio = difflib.SequenceMatcher(
                        None,
                        recovered[:200].lower(),
                        (existing.caption_text or "")[:200].lower(),
                    ).ratio()
                    if ratio >= 0.8:
                        is_dup = True
                        break
                if is_dup:
                    compat.logger.debug(
                        "orphan-page rescue: page %d OCR caption duplicates "
                        "an existing figure's caption; skipping",
                        page,
                    )
                    continue
                image_paths = compat._resolve_image_paths(group, output_dir, paper_id)
                if not image_paths:
                    continue
                # figure_id: prefer an OCR'd "Plate N" number so the
                # id matches the paper's own numbering; else fall
                # back to a page-scoped rescue id.
                plate_m = re.search(r"Plate\s+(\d+)", probe, re.IGNORECASE)
                if plate_m:
                    figure_id = f"od_plate_{paper_id}_p{page:03d}_pl{int(plate_m.group(1)):02d}"
                else:
                    figure_id = f"od_plate_{paper_id}_p{page:03d}_ocr{group_idx}"
                # Dedup against existing and previously rescued ids.
                base_id = figure_id
                suffix = 2
                while figure_id in existing_ids:
                    figure_id = f"{base_id}_r{suffix}"
                    suffix += 1
                existing_ids.add(figure_id)
                rescued.append(
                    compat.FigureCaptionPair(
                        figure_id=figure_id,
                        page_number=page,
                        image_paths=image_paths,
                        caption_text=recovered,
                        merged_bbox=bbox,
                        metadata={
                            "caption_recovered_via": "ocr_page_rescue",
                            "caption_recovered_confidence": 0.55,
                            "orphan_rescue_group": group_idx,
                        },
                    )
                )
                compat.logger.info(
                    "orphan-page rescue: page %d promoted to %s "
                    "(caption recovered via OCR, %d chars)",
                    page,
                    figure_id,
                    len(recovered),
                )
        doc.close()
        if rescued:
            compat.logger.info(
                "orphan-page rescue recovered %d figure(s) for paper=%s",
                len(rescued),
                paper_id,
            )
        return figures + rescued

    # -- internals ----------------------------------------------------------
