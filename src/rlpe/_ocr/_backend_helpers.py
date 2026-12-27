"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .backend import OCRToken, Path, np


def _lazy_init(self):
    from .backend import logger

    if self._engine is not None:
        return self._engine
    with self._lock:
        if self._engine is not None:
            return self._engine
        if self.backend is None:
            # Explicitly disabled (legacy ``self.backend = None``
            # contract, still used by tests and by callers that want
            # OCR off). Not a failure: never retry.
            return None
        now = time.monotonic()
        if self._init_failures and now < self._init_retry_at:
            # Cooling down after a failed init: skip the (expensive)
            # import/construct attempt and report unavailable.
            return None
        if self._init_failures:
            # A new retry window: restart from the CONFIGURED backend
            # instead of the last-resort one the failure cascade left
            # behind (so PaddleOCR gets another chance if that is what
            # the operator asked for).
            self.backend = self._configured_backend
            logger.info(
                "OCRBackend: retrying engine init (previous failures: %d)",
                self._init_failures,
            )
        attempted = False
        last_error: str | None = None
        if self.backend == "paddleocr":
            attempted = True
            try:
                # PaddleOCR 2.7 accepts **kwargs and silently ignores the
                # 3.x-only options, so a TypeError-only fallback never
                # passes use_gpu=False. Detect the constructor contract
                # directly: 2.x exposes use_gpu, 3.x exposes device.
                import inspect

                from paddleocr import PaddleOCR

                device_kw = "cpu" if not self.use_gpu else "gpu"
                paddle_lang = self._paddle_lang()
                legacy_constructor = "use_gpu" in inspect.signature(PaddleOCR).parameters
                if legacy_constructor:
                    self._engine = PaddleOCR(
                        use_angle_cls=True,
                        lang=paddle_lang,
                        use_gpu=self.use_gpu,
                    )
                else:
                    try:
                        # 2026-09-16 (py-spy diagnosis): PaddleOCR 3.x runs
                        # page-level dewarping by default, which burned
                        # hours on flat scans. Disable it; keep per-line
                        # orientation (cheap).
                        self._engine = PaddleOCR(
                            use_doc_orientation_classify=False,
                            use_doc_unwarping=False,
                            use_textline_orientation=True,
                            lang=paddle_lang,
                            device=device_kw,
                        )
                    except (TypeError, ValueError):
                        self._engine = PaddleOCR(
                            use_angle_cls=True,
                            lang=paddle_lang,
                            use_gpu=self.use_gpu,
                        )
                return self._engine
            except Exception as exc:
                logger.warning(
                    "PaddleOCR init failed (%s: %s); falling back to EasyOCR",
                    type(exc).__name__,
                    exc,
                )
                last_error = f"PaddleOCR init failed: {type(exc).__name__}: {exc}"
                self.backend = "easyocr"
        if self.backend == "easyocr":
            attempted = True
            try:
                import easyocr

                # EasyOCR natively accepts a list of lang codes and
                # handles multi-lang in one Reader (it downloads each
                # model's weights on first use). Phase 27: pass the
                # full configured lang list, not a hard-coded ["en"].
                # audit 2026-07-31: EasyOCR has NO "zh" code — only
                # ch_sim / ch_tra. Passing "zh" made Reader() raise,
                # and the except below silently DISABLED OCR for
                # users who explicitly asked for Chinese.
                easyocr_langs = ["ch_sim" if l == "zh" else l for l in self.lang]
                # 2026-09-12 (Arrow Lake): quantize=False — the
                # quantized LSTM segfaults on this hybrid CPU.
                self._engine = easyocr.Reader(easyocr_langs, gpu=self.use_gpu, quantize=False)
                self._init_error = None
                return self._engine
            except Exception as exc:
                last_error = f"EasyOCR init failed: {type(exc).__name__}: {exc}"
                # 2026-12-14 (P1): was ``self.backend = None`` - one
                # failure disabled OCR permanently for the process.
                # Keep the backend so the cooldown retry can re-attempt.
                self._engine = None
        if attempted:
            self._init_failures += 1
            cooldown = min(60.0 * (2 ** (self._init_failures - 1)), 3600.0)
            self._init_retry_at = time.monotonic() + cooldown
            self._init_error = last_error or "OCR engine unavailable"
            # WARNING (not debug): an unavailable engine makes every
            # panel label empty for the whole run. Downstream code can
            # also query ``engine_available`` / ``unavailable_reason``
            # to mark the run as OCR-degraded instead of a clean
            # success.
            logger.warning(
                "OCR engine unavailable (%s); labels will be empty. Retry #%d in %.0fs",
                self._init_error,
                self._init_failures,
                cooldown,
            )
    return self._engine


def recognize_panel_label(
    self,
    image: np.ndarray | str | Path,
    bbox: tuple[int, int, int, int],
    label_corner: str = "tl",
) -> list[OCRToken]:
    """OCR the small label area inside a single panel.

    Plate labels ("1", "2a", "Fig. 3") are usually a short text in one
    of the panel's corners. OCR'ing the full panel image dilutes that
    signal with the specimen's body — EasyOCR/PaddleOCR sometimes
    returns the body's texture as a higher-confidence token than the
    actual label. Cropping a tight corner band gives a much cleaner
    label read.

    ``label_corner``: ``"tl"`` (top-left), ``"tr"``, ``"bl"``, ``"br"``,
    ``"auto"`` (try all four corners), or ``"adaptive"`` (same as
    ``"auto"`` — runs all four corners; the two-pass behaviour described
    in older documentation was never implemented). The
    default is ``"tl"`` because the vast majority of radiolarian
    plates have their numeric labels in the top-left corner; pass
    ``"adaptive"`` for papers (e.g. bandini2011 plate 1) that put
    labels in a different corner.

    N10 fix: the band is now 50% of the shorter side, floored at
    40px and capped at 160px. The previous 25% / 80px cap was too
    small for typical bandini2011 panels (102x117 → 25px band,
    too small for EasyOCR to read the label reliably). The wider
    band still concentrates on the corner while being large enough
    for OCR to lock on.
    """
    from .backend import OCRToken, Path, imread_unicode

    if self.isolated:
        # 2026-12-20 (live-test fix Task 10): the whole corner sweep
        # (up to 4 corners + 2x upscale fallback + best-token scoring)
        # runs in ONE child process so a crash costs one panel label,
        # not 8 separate spawns.
        if isinstance(image, (str, Path)):
            image = imread_unicode(str(image))
        if image is None or getattr(image, "size", 0) == 0:
            return []
        return self._run_isolated_worker(
            "recognize_panel_label", image, bbox=bbox, label_corner=label_corner
        )
    engine = self._lazy_init()
    if engine is None:
        return []
    if isinstance(image, (str, Path)):
        import cv2

        image = imread_unicode(str(image))
    if image is None:
        return []
    import cv2

    h_img, w_img = image.shape[:2]
    x, y, w, h = bbox
    # Crop the panel first
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(w_img, int(x + w))
    y1 = min(h_img, int(y + h))
    if x1 <= x0 or y1 <= y0:
        return []
    panel = image[y0:y1, x0:x1]
    if panel.size == 0:
        return []
    ph, pw = panel.shape[:2]
    # N10: 50% of shorter side, floored at 40, capped at 160. The
    # previous 25% / 80px was too small for sub-200px panels.
    band = max(40, min(int(min(ph, pw) * 0.50), 160))
    corners: list[tuple[str, tuple[int, int, int, int]]] = [
        ("tl", (0, 0, band, band)),
        ("tr", (max(0, pw - band), 0, pw, band)),
        ("bl", (0, max(0, ph - band), band, ph)),
        ("br", (max(0, pw - band), max(0, ph - band), pw, ph)),
    ]
    if label_corner in {"tl", "tr", "bl", "br"}:
        corners = [c for c in corners if c[0] == label_corner]
    # "adaptive" = try all four corners (corners already contains
    # all 4 from the list above). The previous code appended a
    # filtered copy of corners, producing a 7-element list
    # [tl, tr, bl, br, tr, bl, br] and wasting 3 OCR calls per
    # panel.
    best_tokens: list[OCRToken] = []
    best_score: float = -1.0
    # Try a 2x upscaled version of the corner band as a fallback. Many
    # bandini-style panels (e.g. 233x129 with a 1- or 2-digit label in
    # the corner) have labels too small for EasyOCR to read at native
    # resolution; cv2.INTER_CUBIC upscaling recovers ~78% of those
    # labels without introducing new false positives. We only run
    # this fallback on a corner band (not the full panel) to keep
    # the cost modest.
    for name, (cx0, cy0, cx1, cy1) in corners:
        sub = panel[cy0:cy1, cx0:cx1]
        if sub.size == 0:
            continue
        tokens = self._ocr_array(sub)
        if not tokens:
            # 2x fallback: upscale the band and retry. Skip if the
            # panel is already very large — for 500px+ panels the
            # native corner band is already well above OCR's
            # comfortable input size, so upscaling brings no real
            # benefit and just doubles the OCR cost.
            if min(ph, pw) < 500:
                # cv2 already imported at function scope (line 334)
                sh, sw = sub.shape[:2]
                up = cv2.resize(sub, (sw * 2, sh * 2), interpolation=cv2.INTER_CUBIC)
                # ``image`` came from cv2.imread (already BGR), so
                # ``sub`` is BGR — we must NOT apply RGB→BGR here
                # (the previous version did, which silently swapped
                # R and B channels before OCR). Only convert when
                # the input is a grayscale slice; in that case
                # GRAY→BGR makes the 3-channel structure both
                # PaddleOCR and EasyOCR expect.
                if up.ndim == 2:
                    up = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
                tokens = self._ocr_array(up)
                if tokens:
                    # Mark these tokens as coming from a 2x fallback
                    # and remap their bboxes back to corner coords.
                    tokens = [
                        OCRToken(
                            text=t.text,
                            confidence=t.confidence * 0.9,
                            bbox=(
                                t.bbox[0] // 2,
                                t.bbox[1] // 2,
                                t.bbox[2] // 2,
                                t.bbox[3] // 2,
                            ),
                            metadata={"label_corner": name, "upscaled": "2x"},
                        )
                        for t in tokens
                    ]
        if not tokens:
            continue
        # Score: max confidence of any short text token (looks label-like)
        score = 0.0
        for tok in tokens:
            t = tok.text.strip()
            if not t or len(t) > 8:
                continue
            # Boost numeric / alphanumeric labels
            if any(ch.isdigit() for ch in t):
                score = max(score, tok.confidence + 0.1)
            else:
                score = max(score, tok.confidence)
        if score > best_score:
            best_score = score
            # Translate bboxes back to image coordinates. The
            # ``label_corner`` field always needs to reflect the
            # corner that produced the winning token, even if the
            # token already carried metadata from a prior call
            # (e.g. the 2x upscaled fallback stamps its own
            # ``{"label_corner": name, "upscaled": "2x"}`` on
            # tokens). The previous ``tok.metadata or
            # {"label_corner": name}`` only set ``label_corner``
            # when metadata was None — any non-None metadata
            # (including the empty-dict from a fresh token) would
            # pass through untouched and lose the corner info.
            # Use an ``is not None`` check and merge in the corner
            # so existing fields are preserved.
            best_tokens = [
                OCRToken(
                    text=tok.text,
                    confidence=tok.confidence,
                    bbox=(
                        x0 + cx0 + tok.bbox[0],
                        y0 + cy0 + tok.bbox[1],
                        tok.bbox[2],
                        tok.bbox[3],
                    ),
                    metadata=(
                        {**tok.metadata, "label_corner": name}
                        if tok.metadata is not None
                        else {"label_corner": name}
                    ),
                    # Phase 61 Plan 4 (Bug 4.4): stamp every
                    # output of ``recognize_panel_label`` as a
                    # "label" token. The downstream matcher uses
                    # this to prefer label-shaped text over
                    # generic OCR noise when picking the panel id.
                    token_type="label",
                )
                for tok in tokens
            ]
    return best_tokens


def _get_worker_pool(self):
    if self._worker_pool is None:
        with self._worker_pool_lock:
            if self._worker_pool is None:
                from .worker_pool import OCRWorkerPool

                self._worker_pool = OCRWorkerPool(
                    backend=self.backend,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                    ocr_max_side_px=self.ocr_max_side_px,
                    timeout_sec=self.ocr_call_timeout_sec,
                    pool_size=self.worker_pool_size,
                    gpu_id=self.worker_gpu_id,
                    env=self._ocr_worker_env(),
                )
    return self._worker_pool


def _close_worker_pool(self) -> None:
    pool = getattr(self, "_worker_pool", None)
    if pool is not None:
        pool.close()
        self._worker_pool = None


def _try_worker_pool(self, method, image, bbox=None, label_corner=None):
    from .backend import logger

    try:
        pool = self._get_worker_pool()
        crashes_before = pool.crash_count
        tokens = pool.recognize(
            image,
            method=method,
            bbox=bbox,
            label_corner=label_corner,
        )
        self.crash_count = pool.crash_count
        if pool.crash_count == crashes_before:
            return tokens
        logger.warning(
            "Persistent OCR worker crashed (method=%s); falling back to one-shot isolation",
            method,
        )
    except Exception as exc:
        self.crash_count += 1
        logger.warning(
            "Persistent OCR worker unavailable (%s: %s); falling back to one-shot isolation",
            type(exc).__name__,
            exc,
        )
    return None
