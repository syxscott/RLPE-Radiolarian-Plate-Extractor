from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

from . import _compat

if TYPE_CHECKING:
    pass


class RuntimeLifecycleMixin:
    if TYPE_CHECKING:
        _last_run_rows: Any
        run_streaming: Any
        _services: Any

    def run(self) -> list[dict[str, Any]]:
        """Return the run's merged aggregate as a list (unchanged contract).

        Task 2.1: the body lives in :meth:`run_streaming`. The generator
        streams rows as they are produced, but its raw yields are NOT the
        aggregate: the resume merge can drop stub-only current rows and
        prepend prior-run rows. ``run()`` therefore drains the generator
        and returns the final merged list it recorded, exactly matching
        the pre-change return value (order and stub exclusion included).
        """
        for _ in self.run_streaming():
            pass
        return self._last_run_rows

    def close(self) -> None:
        """Release GPU/CPU resources held by this pipeline instance.

        Audit 2026-09-01 (systemic #2 — GPU/CPU resource cleanup):
        Phase 69 (commit f200929) added ``PanelSegmenter.unload_sam2()``
        but only the web/API ``_run_job`` finally block called it. CLI /
        GUI / batch paths ran the pipeline and then went out of scope,
        leaving SAM2 (~900 MB VRAM), PaddleOCR engine, the local
        Gemma runtime, and the LLM engine's LLM-side buffer on the
        GPU. With 24 GB VRAM, sequential jobs OOM'd on the 4th-5th
        invocation.

        ``close()`` is idempotent and safe to call when the pipeline
        was never used (e.g. tests that construct it without running).
        Also drops the YOLO model cache (set by ``layout.detect_figure_regions_yolo``
        as a function attribute) so a long-lived web server doesn't
        accumulate symlinked weight variants.

        Pair with ``__enter__`` / ``__exit__`` so callers can write::

            with RadiolarianPipeline(cfg) as pipeline:
                pipeline.run()
        """
        try:
            # SAM2 ImagePredictor + cuML weights (~900 MB on RTX 4090).
            seg = getattr(self, "segmenter", None)
            if seg is not None and hasattr(seg, "unload_sam2"):
                try:
                    seg.unload_sam2()
                except Exception:
                    _compat.logger.debug("SAM2 unload raised", exc_info=True)
            # PaddleOCR engine + EasyOCR reader (if any).
            ocr = getattr(self, "ocr", None)
            if ocr is not None and hasattr(ocr, "unload"):
                try:
                    ocr.unload()
                except Exception:
                    _compat.logger.debug("OCR unload raised", exc_info=True)
            # Local Gemma / fallback runtime (heavy transformer weights).
            for attr in ("_fallback_gemma_runtime", "gemma_runtime"):
                runtime = getattr(self, attr, None)
                if runtime is None:
                    continue
                # Drop the model handle if the runtime exposes one.
                model = getattr(runtime, "model", None)
                if model is not None:
                    try:
                        del model
                    except Exception:
                        pass
                setattr(self, attr, None)
            # LLM engine + backend state.
            llm = getattr(self, "semantic_engine", None)
            if llm is not None:
                backend = getattr(llm, "backend", None)
                if backend is not None and hasattr(backend, "unload"):
                    try:
                        backend.unload()
                    except Exception:
                        _compat.logger.debug("LLM backend unload raised", exc_info=True)
                self._services().semantic_engine = None
            # YOLO model cache (module-level function attribute).
            try:
                from ..layout import detect_figure_regions_yolo as _yolo_fn

                for attr in list(vars(_yolo_fn).keys()):
                    if attr.startswith("_yolo_model_"):
                        try:
                            delattr(_yolo_fn, attr)
                        except Exception:
                            pass
            except Exception:
                _compat.logger.debug("YOLO cache clear raised", exc_info=True)
            # Best-effort CUDA cache release.
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                # torch missing or CUDA unavailable — nothing to free.
                pass
        finally:
            # Force GC to release any lingering Python refs to the
            # torch modules before the next job constructs a new pipeline.
            try:
                import gc

                gc.collect()
            except Exception:
                pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
