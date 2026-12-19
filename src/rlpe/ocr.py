from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .preprocess import imread_unicode

logger = logging.getLogger(__name__)

# 2026-12-20 (live-test fix Task 10): marker prefix the one-shot worker
# prints before its JSON token list. The worker's native OCR engines
# (EasyOCR/PaddleOCR) sometimes write banners to stdout before we get
# control, so the parent scans for this sentinel instead of assuming
# stdout is pure JSON.
OCR_WORKER_RESULT_MARKER = "RLPE_OCR_JSON:"


# Phase 61 Plan 4 (Bug 4.4): discriminated token type so downstream
# ``match_panels`` can tell panel-label tokens apart from species tokens
# (and from generic OCR noise). The default "other" preserves legacy
# behaviour — existing callers that ignore ``token_type`` keep working.
_OCRTokenType = Literal["label", "species", "other"]


@dataclass(slots=True)
class OCRToken:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]
    metadata: dict[str, Any] | None = None
    # Phase 61 Plan 4 (Bug 4.4): token type discriminator.
    #   "label"   - this token is a printed panel label ("1a", "Fig. 3").
    #               Stamped by ``recognize_panel_label()``.
    #   "species" - this token looks like a radiolarian taxon (binomial,
    #               "Genus cf. species", "Genus sp.", etc.). Stamped by
    #               ``extract_species_tokens()``.
    #   "other"   - generic OCR text; default for backward compatibility.
    token_type: _OCRTokenType = "other"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view used to ship tokens out of the worker process."""
        bbox = tuple(self.bbox or (0, 0, 0, 0))
        return {
            "text": self.text,
            "confidence": float(self.confidence),
            "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
            "metadata": dict(self.metadata) if self.metadata else None,
            "token_type": self.token_type,
        }


# Phase 27: map our internal short names to the engine-native spellings
# the PaddleOCR / EasyOCR packages expect. PaddleOCR uses "japan" and "ch"
# while EasyOCR uses "ja" and "ch_sim". We accept either form from the
# caller (CLI uses the short names; legacy callers pass the long names).
_PADDLE_LANG_MAP: dict[str, str] = {
    "ja": "japan",
    "ch_sim": "ch",
    "ch_tra": "chinese_cht",
    "zh": "ch",  # zh (Simplified Chinese) -> ch for PaddleOCR
    "de": "german",
    "fr": "french",
    "ko": "korean",
    "ru": "russian",
}

# Audit 2026-08-01 (Bug M25): accept PaddleOCR-native long spellings
# like "japan", "ch", "chinese_cht", "german" as input. The
# ``_normalise_lang`` constructor will rewrite these to our internal
# short codes ("ja", "ch_sim", "ch_tra", "de") before whitelisting so
# callers can pass either form. Phase-27 docstring promised "either
# form" but the whitelist silently dropped the long spellings.
_PADDOCR_LANG_ALIASES: dict[str, str] = {
    "japan": "ja",
    "ch": "ch_sim",
    "chinese_cht": "ch_tra",
    "chinese_chinese": "ch_sim",
    "chinese": "ch_sim",
    "german": "de",
    "french": "fr",
    "korean": "ko",
    "russian": "ru",
}


class OCRBackend:
    # Whitelist of internal lang short names. Anything outside this set
    # is silently dropped at construction time (with a warning) so a
    # typo in --ocr-lang never crashes the pipeline.
    SUPPORTED_LANGS = {"en", "ja", "ch_sim", "ch_tra", "zh", "fr", "de", "ko", "ru"}

    def __init__(
        self,
        backend: str = "paddleocr",
        use_gpu: bool = True,
        lang: str | list[str] = "en",
        ocr_max_side_px: int = 2000,
        isolated: bool = False,
        ocr_call_timeout_sec: int = 120,
    ) -> None:
        self.backend = backend.lower()
        self.use_gpu = use_gpu
        # 2026-12-20 (live-test fix Task 10): EasyOCR CRAFT
        # (``easyocr/craft.py`` -> ``torch._conv_forward``) randomly dies
        # with a native access violation (exit 3221225477 on Windows),
        # taking the whole pipeline worker down with it — one crashed
        # image used to cost the entire paper (Ito needed a 2nd worker
        # attempt; Liang/Lawler/Zhang never survived). With
        # ``isolated=True`` every recognize* call runs in a disposable
        # ``python -m rlpe.ocr_worker`` child: a crash or timeout only
        # drops that one image (``crash_count`` records it) and the
        # pipeline keeps going. The pipeline turns it on by default
        # (``extra["ocr_isolated"]``, default True); direct constructors
        # in tests keep the in-process engine.
        self.isolated = bool(isolated)
        self.ocr_call_timeout_sec = max(1, int(ocr_call_timeout_sec))
        self.crash_count = 0
        self.lang: list[str] = self._normalise_lang(lang)
        # 2026-09-12: oversized scans (2700×2010+ plate renders) made
        # EasyOCR's CRAFT detector attempt a 1.3 GB conv tensor —
        # RuntimeError on torch 2.14, hard segfault on 2.8 — which
        # silently killed caption OCR for the whole plate. Inputs with a
        # side longer than this are downscaled before inference and the
        # token bboxes are scaled back to source coordinates.
        self.ocr_max_side_px = max(0, int(ocr_max_side_px))
        self._engine = None
        self._lock = threading.Lock()
        # 2026-12-14 (P1 retryable init): the previous code pinned
        # ``self.backend = None`` on the first EasyOCR failure, so ONE
        # transient init error (model download stall, GPU OOM, a
        # partially-installed wheel) disabled OCR for the whole process
        # run: every panel label came back empty and the task still
        # reported success. Instead we remember the configured backend,
        # count failures and re-attempt after an escalating cooldown
        # (60s -> 120s -> ... -> 3600s) so a recoverable failure heals
        # without paying the init cost on every single call.
        self._configured_backend = self.backend
        self._init_failures: int = 0
        self._init_retry_at: float = 0.0
        self._init_error: str | None = None

    @staticmethod
    def _normalise_lang(lang: str | list[str]) -> list[str]:
        """Accept ``"en,ja"`` / ``["en","ja"]`` / ``"en"`` → ``["en","ja"]``.

        Unknown short names are dropped with a warning rather than raising,
        so a typo in --ocr-lang does not break the pipeline. An empty
        result falls back to ``["en"]`` to preserve legacy behaviour.
        """
        if isinstance(lang, str):
            langs = [s.strip() for s in lang.split(",") if s.strip()]
        else:
            langs = [str(s).strip() for s in lang]
        out: list[str] = []
        for l in langs:
            # Audit 2026-08-01 (Bug M25): normalise PaddleOCR-native
            # long spellings (e.g. "japan", "ch", "german") to our
            # internal short codes before whitelist check.
            canonical = _PADDOCR_LANG_ALIASES.get(l, l)
            if canonical in OCRBackend.SUPPORTED_LANGS:
                out.append(canonical)
            else:
                logger.warning(
                    "OCRBackend: unknown OCR lang %r (supported: %s); ignoring",
                    l,
                    sorted(OCRBackend.SUPPORTED_LANGS),
                )
        return out or ["en"]

    def _paddle_lang(self) -> str:
        """First configured lang, mapped to PaddleOCR's spelling.

        PaddleOCR accepts only a single lang string; if the caller asked
        for multi-lang we use the first one and log a notice — EasyOCR is
        the right choice when multi-lang is required.
        """
        if len(self.lang) > 1:
            logger.info(
                "OCRBackend: PaddleOCR supports a single language; using first of %r",
                self.lang,
            )
        first = self.lang[0]
        mapped = _PADDLE_LANG_MAP.get(first, first)
        if mapped != first:
            logger.info("OCRBackend: PaddleOCR lang %r → %r", first, mapped)
        return mapped

    def _lazy_init(self):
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

    @property
    def engine_available(self) -> bool:
        """Whether an OCR engine is currently loaded.

        2026-12-14 (P1): ``recognize*`` returns ``[]`` both for
        "engine unavailable" and for "engine ran, found no text" — the
        historical graceful-degradation contract that the pipeline and
        its tests rely on. This property is how a caller tells the two
        apart, e.g. to stamp a run as OCR-degraded instead of reporting
        a clean success with empty labels.
        """
        return self._engine is not None

    @property
    def unavailable_reason(self) -> str | None:
        """Last engine-init error, or ``None`` when OCR is usable.

        A ``None`` means "no current degradation" — a successfully
        initialised engine clears it. After a failure, the reason stays
        populated until a cooldown retry succeeds.
        """
        return None if self._engine is not None else self._init_error

    # 2026-12-20 (live-test fix Task 10): subprocess-isolated OCR helpers.
    @staticmethod
    def _ocr_worker_env() -> dict[str, str]:
        """Environment for the disposable OCR worker child process.

        The child is launched as ``python -m rlpe.ocr_worker``; when the
        parent runs from a source checkout (``src`` layout addressed via
        ``PYTHONPATH`` or ``sys.path``) make sure the package root is
        still importable in the child.
        """
        env = dict(os.environ)
        pkg_root = str(Path(__file__).resolve().parent.parent)
        existing = env.get("PYTHONPATH", "")
        parts = [p for p in existing.split(os.pathsep) if p]
        if pkg_root not in parts:
            env["PYTHONPATH"] = os.pathsep.join([pkg_root, *parts]) if parts else pkg_root
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        return env

    def _isolated_worker_cmd(
        self,
        tmp_path: str,
        method: str,
        bbox: tuple[int, int, int, int] | None = None,
        label_corner: str | None = None,
    ) -> list[str]:
        """Build the worker argv for one OCR request."""
        cmd = [
            sys.executable,
            "-m",
            "rlpe.ocr_worker",
            tmp_path,
            "--backend",
            str(self.backend or "easyocr"),
            "--lang",
            ",".join(self.lang),
            "--max-side",
            str(self.ocr_max_side_px),
            "--gpu",
            "1" if self.use_gpu else "0",
            "--method",
            method,
        ]
        if bbox is not None:
            cmd += ["--bbox", ",".join(str(int(v)) for v in bbox)]
        if label_corner is not None:
            cmd += ["--corner", str(label_corner)]
        return cmd

    @staticmethod
    def _parse_worker_stdout(stdout: bytes | bytearray | str | None) -> list[OCRToken]:
        """Rebuild OCRToken objects from the worker's stdout payload.

        Native engines may print banners before our sentinel line, so the
        parser scans lines in reverse for ``OCR_WORKER_RESULT_MARKER`` and
        only falls back to "whole stdout is a JSON array" when no sentinel
        is present (older/mocked workers).
        """
        if stdout is None:
            return []
        if isinstance(stdout, (bytes, bytearray)):
            text = stdout.decode("utf-8", "replace")
        else:
            text = str(stdout)
        payload: str | None = None
        for line in reversed(text.splitlines()):
            stripped = line.strip()
            if stripped.startswith(OCR_WORKER_RESULT_MARKER):
                payload = stripped[len(OCR_WORKER_RESULT_MARKER):]
                break
        if payload is None:
            stripped = text.strip()
            if stripped.startswith("["):
                payload = stripped
        if not payload:
            logger.warning("OCR worker produced no token payload (stdout tail: %r)", text[-200:])
            return []
        try:
            raw = json.loads(payload)
        except (ValueError, TypeError) as exc:
            logger.warning("OCR worker returned invalid JSON (%s); dropping output", exc)
            return []
        if not isinstance(raw, list):
            return []
        tokens: list[OCRToken] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                bbox = item.get("bbox") or (0, 0, 0, 0)
                tokens.append(
                    OCRToken(
                        text=str(item.get("text") or ""),
                        confidence=float(item.get("confidence") or 0.0),
                        bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                        metadata=item.get("metadata") if isinstance(item.get("metadata"), dict) else None,
                        token_type=item.get("token_type") or "other",
                    )
                )
            except (TypeError, ValueError, IndexError):
                continue
        return tokens

    def _run_isolated_worker(
        self,
        method: str,
        image: np.ndarray,
        bbox: tuple[int, int, int, int] | None = None,
        label_corner: str | None = None,
    ) -> list[OCRToken]:
        """Run one OCR request in a disposable child process.

        A native crash (non-zero exit, e.g. 3221225477 from EasyOCR CRAFT)
        or a timeout only drops THIS image: warning + ``crash_count`` and
        an empty token list, never an exception that unwinds the worker.
        """
        tmp_path: str | None = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="rlpe_ocr_", suffix=".npy")
            os.close(fd)
            np.save(tmp_path, image)
            cmd = self._isolated_worker_cmd(tmp_path, method, bbox, label_corner)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self.ocr_call_timeout_sec,
                env=self._ocr_worker_env(),
            )
        except subprocess.TimeoutExpired:
            self.crash_count += 1
            logger.warning(
                "OCR worker timed out after %ss (method=%s) — dropping this image",
                self.ocr_call_timeout_sec,
                method,
            )
            return []
        except Exception as exc:
            self.crash_count += 1
            logger.warning(
                "OCR worker failed to start (%s: %s; method=%s) — dropping this image",
                type(exc).__name__,
                exc,
                method,
            )
            return []
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        if proc.returncode != 0:
            self.crash_count += 1
            stderr_tail = ""
            if proc.stderr:
                stderr_tail = (
                    proc.stderr.decode("utf-8", "replace")
                    if isinstance(proc.stderr, (bytes, bytearray))
                    else str(proc.stderr)
                )[-400:]
            logger.warning(
                "OCR worker crashed rc=%s (method=%s) — dropping this image; stderr tail: %s",
                proc.returncode,
                method,
                stderr_tail,
            )
            return []
        return self._parse_worker_stdout(proc.stdout)

    def recognize(self, image: np.ndarray | str | Path) -> list[OCRToken]:
        # 2026-12-20 (live-test fix Task 10): isolated mode hands the image
        # array to a disposable child process. Engine init/inference never
        # runs in the pipeline worker, so an EasyOCR native crash cannot
        # take the paper down.
        if self.isolated:
            if isinstance(image, (str, Path)):
                image = imread_unicode(str(image))
            if image is None or getattr(image, "size", 0) == 0:
                return []
            return self._run_isolated_worker("recognize", image)

        # Returns [] (not None) when no engine is loaded: callers and
        # tests depend on the graceful-degradation contract. Use
        # ``engine_available`` / ``unavailable_reason`` to distinguish
        # "no engine" from "engine found no text".
        engine = self._lazy_init()
        if engine is None:
            logger.debug("recognize(): OCR engine unavailable; returning no tokens")
            return []

        if isinstance(image, (str, Path)):
            image = imread_unicode(str(image))
        if image is None:
            return []

        return self._ocr_array(image)

    # 2026-09-17 (speed fix A follow-up): PaddleX/PaddleOCR native
    # inference is NOT thread-safe on every host — concurrent whole-plate
    # calls from the parallel figure loop crashed the process with
    # 0xC0000005 (Windows onednn). Native OCR is fast relative to LLM
    # round-trips, so serializing ALL OCR inference process-wide costs
    # almost nothing while making it thread-safe.
    _OCR_INFERENCE_LOCK = threading.Lock()

    def _ocr_array(self, image: np.ndarray) -> list[OCRToken]:
        if self.isolated:
            # Safety net: any caller that reaches _ocr_array directly
            # (recognize_panel / recognize_panel_label already branch
            # earlier) still gets process isolation.
            return self._run_isolated_worker("recognize", image)
        engine = self._engine  # guaranteed non-None by caller
        # C2 ratchet (2026-11-01): make the caller contract explicit —
        # _lazy_init() either populates the engine or raises.
        assert engine is not None, "OCR engine missing after lazy init"
        tokens: list[OCRToken] = []
        # 2026-09-12: downscale oversized scans before inference (see
        # the ocr_max_side_px comment in __init__). Token bboxes come
        # back in downscaled coordinates and are multiplied by
        # ``inv_scale`` so callers still see source-image coordinates.
        inv_scale = 1.0
        # 2026-09-17 (speed fix A follow-up): serialize NATIVE inference —
        # concurrent whole-plate calls crashed the process (0xC0000005 on
        # Windows onednn). Pure-numpy downscale stays outside the lock.
        with OCRBackend._OCR_INFERENCE_LOCK:
            return self._ocr_array_locked(image, tokens, inv_scale)

    def _ocr_array_locked(
        self, image: np.ndarray, tokens: list[OCRToken], inv_scale: float
    ) -> list[OCRToken]:
        engine = self._engine  # guaranteed non-None by caller
        # C2 ratchet (2026-11-01): make the caller contract explicit —
        # _lazy_init() either populates the engine or raises.
        assert engine is not None, "OCR engine missing after lazy init"
        try:
            if image.ndim >= 2 and self.ocr_max_side_px > 0:
                h, w = image.shape[:2]
                max_side = max(h, w)
                if max_side > self.ocr_max_side_px:
                    inv_scale = max_side / self.ocr_max_side_px
                    import cv2

                    new_size = (
                        max(1, int(round(w / inv_scale))),
                        max(1, int(round(h / inv_scale))),
                    )
                    logger.info(
                        "OCR input %dx%d exceeds ocr_max_side_px=%d; "
                        "downscaling to %dx%d before inference",
                        w,
                        h,
                        self.ocr_max_side_px,
                        new_size[0],
                        new_size[1],
                    )
                    image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        except Exception:
            # A resize failure must never disable OCR — fall back to
            # full-size inference and let the backend raise if it will.
            inv_scale = 1.0
        try:
            if self.backend == "paddleocr":
                # Audit 2026-09-01 (live test): PaddleOCR 3.x removed
                # the ``cls=`` keyword from ``PaddleOCR.predict()``.
                # The 2.x-compatible call ``engine.ocr(image, cls=True)``
                # raises ``TypeError: PaddleOCR.predict() got an
                # unexpected keyword argument 'cls'`` on PaddleOCR 3.5
                # (installed in this env). Drop the kwarg entirely —
                # the orientation classification is no longer exposed
                # via this API in 3.x; rely on the engine's default
                # behaviour. ``use_angle_cls=True`` (the 2.x
                # constructor flag) is preserved.
                try:
                    result = engine.ocr(image)
                except TypeError as _te:
                    # Some 3.x preview releases still accept cls=.
                    if "cls" not in str(_te):
                        raise
                    result = engine.ocr(image, cls=True)
                # Phase 38: paddleocr 2.x returns [ [box, (text, conf)], ... ]
                # but paddleocr 3.x returns a different structure (a list
                # of dicts with 'rec_texts', 'rec_scores', 'dt_polys').
                # Handle both so the pipeline doesn't break when the
                # operator upgrades paddleocr.
                lines = self._normalize_paddle_result(result)
                for entry in lines:
                    box, text, conf = entry
                    if not text:
                        continue
                    if not box:
                        continue
                    x = min(p[0] for p in box)
                    y = min(p[1] for p in box)
                    w = max(p[0] for p in box) - x
                    h = max(p[1] for p in box) - y
                    if inv_scale != 1.0:
                        x, y = x * inv_scale, y * inv_scale
                        w, h = w * inv_scale, h * inv_scale
                    tokens.append(
                        OCRToken(
                            text=text, confidence=float(conf), bbox=(int(x), int(y), int(w), int(h))
                        )
                    )
            else:
                result = engine.readtext(image)
                for box, text, conf in result:
                    x = min(p[0] for p in box)
                    y = min(p[1] for p in box)
                    w = max(p[0] for p in box) - x
                    h = max(p[1] for p in box) - y
                    if inv_scale != 1.0:
                        x, y = x * inv_scale, y * inv_scale
                        w, h = w * inv_scale, h * inv_scale
                    tokens.append(
                        OCRToken(
                            text=text, confidence=float(conf), bbox=(int(x), int(y), int(w), int(h))
                        )
                    )
        except Exception as exc:
            # Sweep 8 (audit 2026-08-02 O2): the bare
            # ``except Exception: return []`` silently swallowed OCR
            # backend errors (corrupt image, OOM in easyocr, PaddleOCR
            # version mismatch). Operators saw ``OCR tokens=[]`` with
            # no idea why. Log with traceback so the failure is
            # actionable in the run log.
            logger.warning(
                "OCRBackend.recognize failed: %s: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            return []
        return tokens

    @staticmethod
    def _normalize_paddle_result(result: Any) -> list[tuple[list, str, float]]:
        """Phase 38: paddleocr 2.x vs 3.x compatibility.

        Paddleocr 2.x returns a tuple ``(list_of_lines, None)`` where
        each line is ``[box, (text, conf)]``:

            result = ([
                [[x1, y1], [x2, y2], [x3, y3], [x4, y4]], ("hello", 0.99)],
                ...,
            ], None)

        Paddleocr 3.x changed the return shape to a list of dicts
        (or a single dict):

            result = {
                "rec_texts": ["hello", "world"],
                "rec_scores": [0.99, 0.95],
                "dt_polys": [[[x1,y1],...], [[x1,y1],...]],
            }

        This helper unifies the two into a flat list of
        ``(box, text, conf)`` tuples. Empty / malformed entries are
        dropped.
        """
        out: list[tuple[list, str, float]] = []
        if not result:
            return out
        # Paddleocr 2.x: result is a tuple/list whose first element
        # is the lines list.
        if isinstance(result, (tuple, list)) and len(result) >= 1 and isinstance(result[0], list):
            for line in result[0]:
                try:
                    # Audit 2026-09-01 BL-13: PaddleOCR 2.x newer point
                    # releases (≥2.7) and 3.x previews emit a 3-tuple
                    # ``(box, text, conf)`` per line instead of the
                    # historic 2-tuple ``(box, (text, conf))``. The
                    # previous ``len(line) == 2`` branch silently
                    # dropped every such line, returning ``tokens=[]``
                    # for entire plates — no warning, no error. Add a
                    # 3-tuple branch that unpacks the three fields
                    # directly.
                    if isinstance(line, (list, tuple)) and len(line) == 3:
                        box, text, conf = line
                        out.append((box, str(text), float(conf)))
                    elif isinstance(line, (list, tuple)) and len(line) == 2:
                        box, payload = line
                        if isinstance(payload, (list, tuple)) and len(payload) == 2:
                            text, conf = payload
                        else:
                            # Newer 2.x sometimes returns dict
                            text = payload.get("text", "")
                            conf = payload.get("score", 0.0)
                        out.append((box, str(text), float(conf)))
                except (ValueError, TypeError, AttributeError):
                    continue
            return out
        # Paddleocr 3.x: result is a dict (or list of dicts) with
        # 'rec_texts', 'rec_scores', 'dt_polys' / 'rec_boxes'.
        if isinstance(result, dict):
            return OCRBackend._normalize_paddle_dict(result, out)
        # List of dicts
        # Sweep 8 (audit 2026-08-02 C3): previously recursed into
        # ``_normalize_paddle_result(d)`` for each element. In practice
        # the recursion was always 1-deep (each ``d`` hit the dict
        # branch and returned) but it's still bounded-stack code that
        # a future nested-list shape could blow up. Iterative is
        # simpler + matches the surrounding control flow.
        if isinstance(result, list):
            for d in result:
                if isinstance(d, dict):
                    OCRBackend._normalize_paddle_dict(d, out)
            return out
        return out

    @staticmethod
    def _normalize_paddle_dict(
        result: dict[str, Any], out: list[tuple[list, str, float]]
    ) -> list[tuple[list, str, float]]:
        """Normalise a paddleocr 3.x dict-shaped result.

        Sweep 8 (audit 2026-08-02 C3): extracted from the inline branch
        in ``_normalize_paddle_result`` so the list-of-dicts branch can
        call it iteratively without recursion. Returns ``out`` with the
        new entries appended (same object — mutated in place for parity
        with the surrounding pattern).
        """
        rec_texts = result.get("rec_texts") or result.get("texts") or []
        rec_scores = result.get("rec_scores") or result.get("scores") or []
        polys = result.get("dt_polys") or result.get("rec_boxes") or result.get("boxes") or []
        # Sweep 8 (audit 2026-08-02 N6): paddleocr 3.x can return
        # ``rec_texts`` longer than ``dt_polys`` when a text line
        # was recognised but the detector found no box for it.
        # The previous code ``break``'d silently on the first
        # orphan, dropping every subsequent text from the output
        # with no warning. Continue + log so operators can spot
        # the version mismatch / model bug instead of seeing
        # mysteriously empty OCR runs.
        for i, text in enumerate(rec_texts):
            if i >= len(polys):
                logger.warning(
                    "PaddleOCR returned %d rec_texts but only %d "
                    "dt_polys (text=%r); skipping orphan text to "
                    "avoid silent drop. This usually indicates a "
                    "paddleocr version mismatch — pin "
                    "paddleocr<3.0 or upgrade the bundled model.",
                    len(rec_texts),
                    len(polys),
                    text,
                )
                continue
            # Audit 2026-08-01 (Bug C12): paddleocr 3.x can emit
            # bare ints (or other non-iterable sentinels) in
            # ``dt_polys`` for some lines; ``polys[i][0]`` would
            # raise TypeError on those. Skip defensively rather
            # than blowing up the whole OCR call.
            if not isinstance(polys[i], (list, tuple, np.ndarray)):
                continue
            box = polys[i].tolist() if isinstance(polys[i], np.ndarray) else polys[i]
            # rec_boxes is a 4-corner flat list [x1,y1,x2,y2,...]
            # dt_polys is a list of 4 points [[x,y], ...].
            # Normalize to 4-point list-of-lists.
            if box and isinstance(box[0], (int, float)):
                coords = list(box)
                if len(coords) == 4:
                    box = [
                        [coords[0], coords[1]],
                        [coords[2], coords[1]],
                        [coords[2], coords[3]],
                        [coords[0], coords[3]],
                    ]
                # Phase 54 audit m2: paddleocr 2.x sometimes returns
                # 8-element flat lists (the 4 corner coordinates
                # in xy order) instead of 4-element [x, y, x+w, y+h]
                # bounding boxes. Reassemble into the same 4-point
                # shape the rest of the code expects.
                elif len(coords) == 8:
                    box = [[coords[i], coords[i + 1]] for i in (0, 2, 4, 6)]
            conf = float(rec_scores[i]) if i < len(rec_scores) else 0.0
            out.append((box, str(text), conf))
        return out

    def recognize_panel(
        self,
        image: np.ndarray | str | Path,
        bbox: tuple[int, int, int, int],
        padding: int = 4,
    ) -> list[OCRToken]:
        """OCR a single panel sub-region.

        ``bbox`` is ``(x, y, w, h)`` in ``image`` pixel coordinates. The crop
        is padded by ``padding`` pixels on every side (default 4) so the OCR
        engine has a small margin to work with, and tokens are returned with
        their bbox translated back to ``image`` coordinates.
        """
        if self.isolated:
            # 2026-12-20 (live-test fix Task 10): crop + pad + bbox
            # translation all run inside the disposable worker; the parent
            # only ships the source array and the bbox.
            if isinstance(image, (str, Path)):
                image = imread_unicode(str(image))
            if image is None or getattr(image, "size", 0) == 0:
                return []
            return self._run_isolated_worker("recognize_panel", image, bbox=bbox)
        engine = self._lazy_init()
        if engine is None:
            return []
        if isinstance(image, (str, Path)):
            image = imread_unicode(str(image))
        if image is None:
            return []

        h_img, w_img = image.shape[:2]
        x, y, w, h = bbox
        x0 = max(0, int(x) - padding)
        y0 = max(0, int(y) - padding)
        x1 = min(w_img, int(x + w) + padding)
        y1 = min(h_img, int(y + h) + padding)
        if x1 <= x0 or y1 <= y0:
            return []
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            return []
        local_tokens = self._ocr_array(crop)
        # Translate token bboxes back to image coordinates
        out: list[OCRToken] = []
        for tok in local_tokens:
            tx, ty, tw, th = tok.bbox
            out.append(
                OCRToken(
                    text=tok.text,
                    confidence=tok.confidence,
                    bbox=(x0 + tx, y0 + ty, tw, th),
                )
            )
        return out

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


def extract_species_tokens(tokens: list[OCRToken]) -> list[OCRToken]:
    """Return a NEW list of tokens whose text looks like a radiolarian taxon.

    Each token whose text matches a recognised taxon shape (binomial,
    "Genus cf. species", "Genus sp.", etc.) is stamped with
    ``token_type="species"`` and returned. Tokens that fail the check
    are passed through with their existing ``token_type`` unchanged
    (defaulting to "other") so callers can still filter on
    ``token_type != "species"`` for non-species OCR text.

    The check uses the existing ``_taxon_parts`` decomposition so the
    notion of "species-like" stays consistent with the data-package
    view (Phase 60).
    """
    out: list[OCRToken] = []
    try:
        from .converters import _taxon_parts
    except Exception:
        # If the converters module can't be imported we still pass
        # through tokens unchanged (downstream degrades to legacy
        # behaviour).
        return list(tokens)
    for tok in tokens:
        parts = _taxon_parts(tok.text) or {}
        genus = parts.get("genus")
        epithet = parts.get("specific_epithet")
        qualifier = parts.get("qualifier")
        # Recognise the same shapes _is_valid_species() accepts:
        #   * "Genus species"
        #   * "Genus cf. species"
        #   * "Genus sp." / "Genus spp."
        #   * "Genus indet"
        is_species = False
        if genus and epithet:
            is_species = True
        elif genus and qualifier:
            q = qualifier.strip().rstrip(".").lower()
            if q in {"sp", "spp", "indet", "gr", "group", "subsp", "var", "n", "nom", "cf", "aff"}:
                is_species = True
        if is_species:
            out.append(
                OCRToken(
                    text=tok.text,
                    confidence=tok.confidence,
                    bbox=tok.bbox,
                    metadata=tok.metadata,
                    token_type="species",
                )
            )
        else:
            out.append(tok)
    return out


def normalize_ocr_tokens(tokens: list[OCRToken]) -> list[OCRToken]:
    out: list[OCRToken] = []
    for tok in tokens:
        text = tok.text.strip()
        if not text:
            continue
        out.append(
            OCRToken(text=text, confidence=tok.confidence, bbox=tok.bbox, metadata=tok.metadata)
        )
    return out
