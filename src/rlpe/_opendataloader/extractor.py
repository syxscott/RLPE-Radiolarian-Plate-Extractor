from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._compat import compat

if TYPE_CHECKING:
    from ..opendataloader_extractor import OpenDataLoaderResult


class ExtractorCoreMixin:
    if TYPE_CHECKING:
        _extract_figures: Any
        _extract_unpaired_captions: Any
        _find_json: Any
        _ocr_missing_captions: Any
        _rescue_orphan_plate_pages: Any
        _run_opendataloader: Any

    def __init__(
        self,
        use_ocr: bool = False,
        ocr_lang: str = "en",
        image_format: str = "png",
        merge_gap_pt: float = 72.0,
        caption_window: int = 5,
        rescue_ocr: bool = True,
        cross_page_captions: bool = True,
        rescue_ocr_inprocess: bool = False,
        ocr_zoom: float = 2.0,
    ) -> None:
        self.use_ocr = use_ocr
        self.ocr_lang = ocr_lang
        # Task 4.3 (2026-12-19): render zoom for the full-page rescue OCR
        # pass; non-positive / non-numeric values fall back to 2.0.
        self.ocr_zoom = compat._ocr_full_page_zoom(ocr_zoom)
        self.image_format = image_format
        # 2026-09-12: journal-style cross-page caption binding
        # (multi-evidence gated; see _bind_journal_cross_page_captions).
        self.cross_page_captions = bool(cross_page_captions)
        # 2026-09-12: rescue OCR runs in an isolated worker subprocess
        # by default (native-crash containment); in-process only for
        # tests via this flag.
        self.rescue_ocr_inprocess = bool(rescue_ocr_inprocess)
        # 2026-09-12: the rescue's full-page OCR is the native-crash
        # hotspot in multi-DLL processes (see _rescue_orphan_plate_pages).
        self.rescue_ocr = bool(rescue_ocr)
        # Audit 2026-09-01 (architectural P1 #19): enforce a hard
        # upper bound on ``merge_gap_pt``. The previous code accepted
        # any non-negative float — a value like ``10000`` merged the
        # entire page into a single phantom figure; ``-1`` triggered
        # silent mis-merge of every panel pair. Clamp to ``(0, 1000]``
        # pt so the F1 only drops due to a *visible* misconfiguration,
        # not because the system ate an unrelated setting.
        if not (0.0 < merge_gap_pt <= 1000.0):
            raise ValueError(f"merge_gap_pt must be in (0, 1000] (got {merge_gap_pt})")
        self.merge_gap_pt = merge_gap_pt
        # Phase 28: stash the caption-pairing window. All OD path
        # functions that hard-coded a page-distance limit read this
        # instead. See module docstring + tests/test_round28_*.
        caption_window = int(caption_window)
        # Audit 2026-09-01 (architectural P1 #19): enforce BOTH a
        # lower bound (``>= 1``) and an upper bound (``<= 50``). The
        # lower bound already existed (caption_window=0 silently
        # degenerated the rescue window to ``max_page_diff = 0``).
        # The upper bound is new: a value like ``10000`` caused
        # ``max_page_diff = 40000`` and Fig.1's caption was paired
        # with a Fig.200 image 400 pages later — silently degrading
        # F1 with no warning. Cap at 50 (50 * 4 = 200 pages, the
        # longest single-paper tail in the eval corpus).
        if not (1 <= caption_window <= 50):
            raise ValueError(f"caption_window must be in [1, 50] (got {caption_window})")
        self.caption_window = caption_window
        self._available: bool | None = None
        # Lazy EasyOCR engine + lock. The previous implementation
        # declared these as locals inside ``_ocr_missing_captions`` and
        # the engine was therefore re-instantiated on every call —
        # EasyOCR model load is several seconds and ~200MB of RAM, so
        # this turned a single-figure PDF into a multi-second stall
        # per figure. Cache the engine on the instance instead, with
        # a double-checked lock so concurrent threads don't double-init.
        self._ocr_engine = None
        self._ocr_engine_lock = threading.Lock()

    # -- availability -------------------------------------------------------

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import opendataloader_pdf  # noqa: F401

            self._available = True
        except ImportError:
            compat.logger.warning("opendataloader-pdf not installed; OpenDataLoader unavailable")
            self._available = False
        return self._available

    # -- public API ---------------------------------------------------------

    def extract(self, pdf_path: Path, output_dir: Path) -> OpenDataLoaderResult:
        paper_id = compat.stable_id(pdf_path)
        out = compat.ensure_dir(output_dir / "od_output" / paper_id)

        if not self.is_available():
            return compat.OpenDataLoaderResult(
                paper_id=paper_id,
                json_data=None,
                output_dir=out,
                figures=[],
                fulltext_sections=[],
                success=False,
                error="opendataloader-pdf not installed",
            )

        before = {
            path: (path.stat().st_mtime_ns, path.stat().st_size) for path in out.glob("*.json")
        }
        try:
            self._run_opendataloader(pdf_path, out)
            json_path = self._find_json(out)
            if json_path is None:
                return compat.OpenDataLoaderResult(
                    paper_id=paper_id,
                    json_data=None,
                    output_dir=out,
                    figures=[],
                    fulltext_sections=[],
                    success=False,
                    error="No JSON output produced by OpenDataLoader",
                )
            try:
                after = (json_path.stat().st_mtime_ns, json_path.stat().st_size)
            except OSError as exc:
                raise RuntimeError(
                    f"OpenDataLoader JSON disappeared during extraction: {exc}"
                ) from exc
            if before.get(json_path) == after:
                raise RuntimeError(
                    "OpenDataLoader did not produce a new JSON report; refusing to reuse stale output"
                )
            data = compat._load_json(json_path)
            # 2026-12-20 live-test fix: stitch split captions once on the loaded
            # JSON so every downstream walker (pairing, unpaired-caption rescue,
            # orphan-page rescue, fulltext) sees the complete caption text.
            if isinstance(data.get("kids"), list):
                data["kids"] = compat._stitch_caption_blocks(data["kids"])
            figures = self._extract_figures(data, out, paper_id) or []
            # Supplement: rescue Fig. N captions that ``_extract_figures``
            # dropped (e.g. because they weren't paired with an image
            # by OD's caption-image association). These are often
            # location maps, paleogeographic maps, range charts, and
            # lithologic columns that the downstream pipeline needs
            # even when no embedded image was paired.
            figures = list(figures) + self._extract_unpaired_captions(data, figures, out, paper_id)
            sections = compat._extract_fulltext_sections(data)
            paper_metadata = compat._extract_paper_metadata_from_json(data, sections)
            # OCR caption fallback: many PDFs (Pouille 2014, Wever 2006)
            # produce figures with empty ``caption_text`` because the
            # PDF text layer doesn't include the figure caption. For
            # any figure with an empty caption, OCR the area below
            # the figure on the page so downstream caption parsing
            # has something to work with.
            figures = self._ocr_missing_captions(figures, pdf_path, output_dir)
            # Audit 2026-09-05 (completeness test): page-level rescue for
            # orphan plate pages. Soeka_2019 lost BOTH SEM plates (24
            # panels, 19 caption clauses) because the caption pages'
            # text layer uses a shifted encoding ("Plate" → "3ODWH"),
            # so ``_find_plate_captions`` found nothing and those pages
            # never became figure entries — ``_ocr_missing_captions``
            # only fires for figures that EXIST with an empty caption.
            # This pass renders the caption band of any page that
            # carries images but no figure pair, OCRs it, and promotes
            # the page to a figure when the OCR text looks like a real
            # caption (Plate/Fig marker).
            figures = self._rescue_orphan_plate_pages(pdf_path, figures, data, out, paper_id)
            return compat.OpenDataLoaderResult(
                paper_id=paper_id,
                json_data=data,
                output_dir=out,
                figures=figures,
                fulltext_sections=sections,
                success=True,
                paper_metadata=paper_metadata,
            )
        except Exception as exc:
            compat.logger.exception("OpenDataLoader extraction failed for %s", pdf_path)
            return compat.OpenDataLoaderResult(
                paper_id=paper_id,
                json_data=None,
                output_dir=out,
                figures=[],
                fulltext_sections=[],
                success=False,
                error=str(exc),
            )

    # -- caption OCR fallback ------------------------------------------------
