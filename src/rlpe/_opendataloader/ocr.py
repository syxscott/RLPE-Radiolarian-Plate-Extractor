from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._compat import compat

if TYPE_CHECKING:
    from ..opendataloader_extractor import FigureCaptionPair


def _normalise_ocr_lang(lang: Any) -> list[str]:
    if isinstance(lang, (list, tuple)):
        out = [str(s).strip() for s in lang if str(s).strip()]
    elif isinstance(lang, str):
        out = [s.strip() for s in lang.split(",") if s.strip()]
    else:
        out = ["en"]
    return out or ["en"]


_OCR_MAX_SIDE_PX = 2000


def _downscale_for_ocr(img_bgr: Any) -> Any:
    """Cap the longest side of *img_bgr* before EasyOCR inference.

    EasyOCR's CRAFT detector allocates feature tensors that scale with
    the input area: a 3x-zoom caption band on a scanned plate (~2700 px
    wide) attempted a 1.3 GB conv allocation and crashed the worker
    (RuntimeError on torch 2.14, hard segfault on 2.8). 2000 px on the
    long side keeps caption text legible while bounding the allocation.
    """
    try:
        h, w = img_bgr.shape[:2]
        max_side = max(h, w)
        if max_side <= compat._OCR_MAX_SIDE_PX:
            return img_bgr
        scale = compat._OCR_MAX_SIDE_PX / max_side
        import cv2

        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(img_bgr, new_size, interpolation=cv2.INTER_AREA)
    except Exception:
        return img_bgr


_DEFAULT_OCR_FULL_PAGE_ZOOM = 2.0


def _ocr_full_page_zoom(zoom: Any) -> float:
    """Normalise the full-page OCR render zoom.

    Task 4.3 (2026-12-19): the zoom is operator-configurable
    (``PipelineConfig.od_ocr_zoom``). A non-positive or non-numeric value
    falls back to 2.0 so a bad config never renders a 0×0 pixmap or
    raises inside fitz.
    """
    try:
        value = float(zoom)
    except (TypeError, ValueError):
        return compat._DEFAULT_OCR_FULL_PAGE_ZOOM
    if not math.isfinite(value) or value <= 0.0:  # NaN/inf or non-positive
        return compat._DEFAULT_OCR_FULL_PAGE_ZOOM
    return value


def _ocr_full_page(
    doc: Any,
    page_index: int,
    ocr_engine: Any,
    np_module: Any,
    zoom: float = 2.0,
) -> str | None:
    """Render the WHOLE page and OCR it.

    F1 (audit 2026-09-06): full-page scanned plates have no caption band
    "below" the figure — the caption is printed ON the plate. Renders at
    *zoom* (default 2x: a 595×842pt page → 1190×1684px, comfortable for
    EasyOCR) and returns the OCR text joined in reading order. Caller
    applies the caption-marker / clause-list checks.
    """
    zoom = compat._ocr_full_page_zoom(zoom)
    try:
        page = doc[page_index]
        mat = compat.fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, colorspace=compat.fitz.csRGB, alpha=False)
        img = np_module.frombuffer(pix.samples, dtype=np_module.uint8).reshape(
            pix.height, pix.width, 3
        )
        import cv2

        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img_bgr = compat._downscale_for_ocr(img_bgr)
        try:
            results = ocr_engine.readtext(img_bgr)
        except Exception:
            return None
        if not results:
            return None
        results = sorted(
            [r for r in results if r[2] >= 0.2],
            key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])),
        )
        text = " ".join(r[1] for r in results).strip()
        return text or None
    except Exception:
        return None


def _ocr_caption_band(
    doc: Any,
    page_index: int,
    merged_bbox_pdf: tuple[float, float, float, float],
    ocr_engine: Any,
    np_module: Any,
) -> str | None:
    """Render the page band below ``merged_bbox_pdf`` and OCR it for a
    caption.

    Parameters
    ----------
    doc
        An open ``fitz.Document``.
    page_index
        0-based page index.
    merged_bbox_pdf
        ``(left, bottom, right, top)`` in PDF-native points (origin at
        bottom-left, y axis pointing up).
    ocr_engine
        An ``easyocr.Reader`` instance.
    np_module
        The ``numpy`` module (passed in to keep this function import-
        free so the fallback can be skipped when numpy isn't available).

    Returns
    -------
    The recovered caption text, or ``None`` if OCR didn't produce
    anything that looks like a caption.
    """
    try:
        page = doc[page_index]
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
        left, bottom, right, top = merged_bbox_pdf
        # The caption sits BELOW the figure in PDF-native coords, i.e.
        # y < ``bottom`` (since y axis points up). In PyMuPDF's top-
        # left origin that's ``y > page_h - bottom``. We render from
        # the bottom of the figure down to ~30pt above the page bottom.
        cap_top_pdf = max(0.0, bottom - 200.0)  # 200pt max caption height
        cap_bottom_pdf = max(0.0, bottom - 8.0)  # 8pt gap below figure
        # Convert to PyMuPDF y (top-left origin, y going down).
        y0 = page_h - cap_bottom_pdf
        y1 = page_h - cap_top_pdf
        x0 = max(0.0, left - 4.0)
        x1 = min(page_w, right + 4.0)
        if y1 <= y0 or x1 <= x0:
            return None
        clip = compat.fitz.Rect(x0, y0, x1, y1)
        # 3x scale so EasyOCR has enough resolution on small fonts.
        mat = compat.fitz.Matrix(3.0, 3.0)
        pix = page.get_pixmap(matrix=mat, clip=clip, colorspace=compat.fitz.csRGB, alpha=False)
        img = np_module.frombuffer(pix.samples, dtype=np_module.uint8).reshape(
            pix.height, pix.width, 3
        )
        # EasyOCR expects BGR.
        import cv2

        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img_bgr = compat._downscale_for_ocr(img_bgr)
        try:
            results = ocr_engine.readtext(img_bgr)
        except Exception:
            return None
        if not results:
            return None
        # Sort by y then x and join with spaces; drop very low-confidence
        # detections (EasyOCR occasionally returns junk at <0.2).
        results = sorted(
            [r for r in results if r[2] >= 0.2],
            key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])),
        )
        text = " ".join(r[1] for r in results).strip()
        if not text:
            return None
        # Heuristic: a real figure caption has multiple words and is at
        # least ~30 chars. Anything shorter is probably a stray number
        # or scale bar misread.
        if len(text) < 25:
            return None
        return text
    except Exception:
        return None


class OCRCcaptionMixin:
    if TYPE_CHECKING:
        _ocr_engine_lock: Any
        ocr_lang: Any
        ocr_zoom: Any
        rescue_ocr_inprocess: Any
        _ocr_engine: Any

    def _get_or_init_ocr_engine(self) -> Any:
        """Return the cached EasyOCR reader, initialising it on first call.

        Returns ``None`` if EasyOCR is unavailable or init failed; the
        caller should treat that as "fallback disabled for this paper".
        Concurrent threads may race on first call, but EasyOCR's own
        internal state is set up such that one thread wins and the
        loser just does a redundant init that we discard.

        audit 2026-08-19 phase 6E NIT-5: added ``-> Any`` return-type
        annotation. ``self._ocr_engine`` is either ``None`` or an
        ``easyocr.Reader``; both round-trip through ``Any``.
        """
        if self._ocr_engine is not None:
            return self._ocr_engine
        with self._ocr_engine_lock:
            if self._ocr_engine is not None:
                return self._ocr_engine
            try:
                import easyocr

                self._ocr_engine = easyocr.Reader(
                    # Phase 27: pass the configured OCR language list
                    # through. ``self.ocr_lang`` may be a comma-string
                    # (legacy callers via pipeline.py) or already a
                    # list — normalise both forms.
                    compat._normalise_ocr_lang(self.ocr_lang),
                    gpu=False,
                    verbose=False,
                    quantize=False,
                )
            except Exception:
                compat.logger.warning(
                    "EasyOCR init failed; caption OCR fallback disabled",
                    exc_info=True,
                )
                self._ocr_engine = None
        return self._ocr_engine

    def _ocr_missing_captions(
        self,
        figures: list[FigureCaptionPair],
        pdf_path: Path,
        output_dir: Path | None = None,
    ) -> list[FigureCaptionPair]:
        """For any figure with an empty ``caption_text``, render the page
        area below the figure and OCR it to recover the caption.

        OpenDataLoader frequently returns figures whose caption text is
        empty — typically when the PDF text layer is missing or when
        the caption paragraph is rendered as a path/glyph rather than
        as selectable text. Without a caption the downstream
        caption_parser has nothing to work with, so every panel of
        that figure ends up with ``species=None`` (or, worse, with
        the placeholder "Auto-generated figure" species).

        The fix is conservative: only OCR when the upstream caption
        is missing AND the figure has a ``merged_bbox`` we can use
        to locate the caption on the page. The cropped region is
        the band immediately below the figure, plus a small overlap
        at the bottom in case the caption wraps over the image.
        """
        if not figures:
            return figures
        # Bail out early if EasyOCR isn't installed.
        try:
            import easyocr  # noqa: F401
        except Exception:
            compat.logger.info("EasyOCR unavailable; skipping caption OCR fallback")
            return figures

        try:
            import fitz  # noqa: F401  # PyMuPDF
            import numpy as np
        except Exception:
            compat.logger.info("PyMuPDF unavailable; skipping caption OCR fallback")
            return figures

        # 2026-09-12: subprocess mode needs NO in-process engine — the
        # worker loads its own. Initialising it here was the crash
        # hotspot (quantized-LSTM init on hybrid CPUs).
        ocr_engine = None
        if self.rescue_ocr_inprocess:
            ocr_engine = self._get_or_init_ocr_engine()
            if ocr_engine is None:
                # Init failed (already logged in ``_get_or_init_ocr_engine``);
                # skip the OCR fallback for this paper.
                return figures

        try:
            doc = compat.fitz.open(str(pdf_path))
        except Exception:
            compat.logger.warning(
                "PyMuPDF could not open %s; caption OCR fallback disabled", pdf_path
            )
            return figures

        out: list[FigureCaptionPair] = []
        # Cache the OCR result by (page_index, bbox_key) so we don't
        # re-render and re-OCR the same page band multiple times.
        ocr_cache: dict[tuple[int, str], str | None] = {}

        # 2026-09-12 (subprocess isolation, phase 1): collect OCR jobs
        # by geometry only. The EasyOCR inference itself runs in an
        # isolated worker subprocess (phase 2) — the in-process call on
        # a worker THREAD is the native-crash hotspot (Arrow Lake).
        jobs: list[dict[str, Any]] = []
        job_idx_by_cache: dict[tuple[int, str], int] = {}
        pending: list[tuple[FigureCaptionPair, tuple[int, str]]] = []
        for fig in figures:
            if fig.caption_text and fig.caption_text.strip():
                out.append(fig)
                continue
            if not fig.merged_bbox or fig.page_number < 1:
                out.append(fig)
                continue
            page_index = fig.page_number - 1  # PyMuPDF is 0-indexed
            if page_index < 0 or page_index >= len(doc):
                out.append(fig)
                continue
            bbox_key = f"{fig.merged_bbox[0]:.1f},{fig.merged_bbox[1]:.1f},{fig.merged_bbox[2]:.1f},{fig.merged_bbox[3]:.1f}"
            cache_key = (fig.page_number, bbox_key)
            if cache_key in ocr_cache:
                pending.append((fig, cache_key))
                continue
            # F1 (audit 2026-09-06): full-page figures (scanned plates
            # covering >60% of the page) have no caption band below —
            # OCR the whole page instead.
            l0, b0, r0, t0 = fig.merged_bbox
            _page_area = float(doc[page_index].rect.width) * float(doc[page_index].rect.height)
            mode = "full" if (r0 - l0) * (t0 - b0) > 0.6 * _page_area else "band"
            job_idx_by_cache[cache_key] = len(jobs)
            jobs.append({"page_index": page_index, "mode": mode, "bbox": list(fig.merged_bbox)})
            pending.append((fig, cache_key))

        # Phase 2 — batch OCR (isolated worker by default).
        if jobs:
            if self.rescue_ocr_inprocess:
                texts = []
                for job in jobs:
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
                                    doc, job["page_index"], tuple(job["bbox"]), ocr_engine, np
                                )
                            )
                    except Exception:
                        texts.append(None)
            else:
                _scratch = (output_dir or pdf_path.parent) / "od_output"
                texts = compat._run_rescue_ocr_batch(
                    pdf_path, jobs, self.ocr_lang, _scratch, zoom=self.ocr_zoom
                )
            for (page_index, bbox_key), text in zip(job_idx_by_cache.keys(), texts):
                ocr_cache[(page_index, bbox_key)] = text

        # Phase 3 — emit in the original figure order.
        for fig in figures:
            if fig.caption_text and fig.caption_text.strip():
                out.append(fig)
                continue
            if not fig.merged_bbox or fig.page_number < 1:
                out.append(fig)
                continue
            page_index = fig.page_number - 1
            if page_index < 0 or page_index >= len(doc):
                out.append(fig)
                continue
            bbox_key = f"{fig.merged_bbox[0]:.1f},{fig.merged_bbox[1]:.1f},{fig.merged_bbox[2]:.1f},{fig.merged_bbox[3]:.1f}"
            cache_key = (fig.page_number, bbox_key)
            recovered = ocr_cache.get(cache_key)
            if recovered:
                fig.metadata = dict(fig.metadata or {})
                fig.metadata["caption_recovered_via"] = "ocr_fallback"
                fig.metadata["caption_recovered_confidence"] = 0.6
                fig = compat.FigureCaptionPair(
                    figure_id=fig.figure_id,
                    page_number=fig.page_number,
                    image_paths=fig.image_paths,
                    caption_text=recovered,
                    merged_bbox=fig.merged_bbox,
                    metadata=fig.metadata,
                )
            out.append(fig)
        doc.close()
        return out
