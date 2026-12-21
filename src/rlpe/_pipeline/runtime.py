from __future__ import annotations

import importlib as _importlib

from .services import PipelineServices

_compat = _importlib.import_module("rlpe.pipeline")

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import PipelineConfig
from ..semantic_engine import SemanticEngine

if TYPE_CHECKING:
    from ..pipeline import RadiolarianPipeline


class RuntimeMixin:

    def _services(self) -> PipelineServices:
        """Return the live service container, creating it for bare test instances."""
        services = getattr(self, "__dict__", {}).get("services")
        config = getattr(self, "config", None)
        if services is None:
            services = PipelineServices(config=config)
            self.services = services
        else:
            services.config = config
        return services

    @property
    def grobid(self):
        return self._services().grobid_client

    @grobid.setter
    def grobid(self, value) -> None:
        self._services().grobid_client = value

    @property
    def ocr(self):
        return self._services().ocr_backend

    @ocr.setter
    def ocr(self, value) -> None:
        self._services().ocr_backend = value

    @property
    def taxon(self):
        return self._services().taxon_recognizer

    @taxon.setter
    def taxon(self, value) -> None:
        self._services().taxon_recognizer = value

    @property
    def segmenter(self):
        return self._services().panel_segmenter

    @segmenter.setter
    def segmenter(self, value) -> None:
        self._services().panel_segmenter = value

    @property
    def _od_extractor(self):
        return self._services().od_extractor

    @_od_extractor.setter
    def _od_extractor(self, value) -> None:
        self._services().od_extractor = value

    @property
    def gemma_runtime(self):
        return self._services().gemma_runtime

    @gemma_runtime.setter
    def gemma_runtime(self, value) -> None:
        self._services().gemma_runtime = value

    @property
    def semantic_engine(self):
        return self._services().semantic_engine

    @semantic_engine.setter
    def semantic_engine(self, value) -> None:
        self._services().semantic_engine = value

    def __init__(
        self,
        config: PipelineConfig,
        progress_callback=None,
        cancel_event: _compat.threading.Event | None = None,
    ) -> None:
        self.config = config
        self.services = PipelineServices(config=config)
        self._paper_context_state = _compat.threading.local()
        # Task 4.1 (2026-12-19): make ``image_decode_cache_mb`` effective at
        # runtime. ``preprocess._DECODE_CACHE`` defaults to 256 MB; push the
        # configured cap so a job that sets 0 (disable) or a larger cap
        # actually changes the cache. 0 clears and disables the cache. The
        # store is process-global: concurrent pipelines share one cache and
        # the most recent ``set_decode_cache_limit_mb`` wins.
        _compat.set_decode_cache_limit_mb(self.config.image_decode_cache_mb)
        # Plan D: explicit --use-neural-matcher gate. Setting the flag
        # without --matcher-checkpoint-path silently falls back to the
        # heuristic matcher (the NeuralGraphMatcher class is real but
        # inaccessible without a trained checkpoint). Warn loudly so
        # operators don't think the neural path is engaged when it isn't.
        if bool(self.config.extra.get("use_neural_matcher", False)) and not self.config.extra.get(
            "matcher_checkpoint_path"
        ):
            _compat.logger.warning(
                "--use-neural-matcher set but no --matcher-checkpoint-path provided; "
                "falling back to heuristic matcher. Train one via "
                "scripts/train/train_matcher.py to enable the neural path."
            )
        # Optional progress callback: ``cb(current, total, message)``.
        # ``current`` and ``total`` are 0-indexed ints; the API uses
        # ``current/total`` to map a real pipeline position onto the 30-90%
        # band of the job progress.
        self._progress_cb = progress_callback
        # Phase 42: cooperative cancellation. When set, ``run()`` polls
        # this event between PDFs and between progress ticks; if the
        # event is set (e.g. the GUI's Cancel button), ``run()`` cancels
        # in-flight futures and returns the rows processed so far
        # instead of raising KeyboardInterrupt. This lets the GUI
        # show a clean "cancelled" state and free the worker thread.
        self._cancel_event = cancel_event
        # 2026-09-17 (speed fix D): shared plate-OCR token cache so the
        # read-back verifier reuses pass-0's whole-plate tokens instead
        # of re-OCR'ing the same image. Keyed (paper_id, figure_id);
        # inprocess mode shares self across paper threads → lock needed.
        self._plate_ocr_tokens_cache: dict[tuple[str, str], list] = {}
        self._plate_ocr_cache_lock = _compat.threading.Lock()
        self._pass0_diag_by_fig: dict[str, dict] = {}
        # 2026-09-12 (Arrow Lake): clamp torch's intra-op thread pool
        # BEFORE any OCR backend initialises. The hybrid-core CPU
        # (Intel Ultra 225H) segfaults inside torch's conv kernels when
        # the default thread pool fans out across P-cores and E-cores
        # (EasyOCR CRAFT + quantized LSTM were the observed victims).
        # The same clamp demonstrably fixed the rescue-OCR worker; the
        # env var (OMP_NUM_THREADS) set via .env does NOT cover the
        # init window because dotenv loads after torch.
        # 2026-09-12 (perf research): the clamp value is now tunable —
        # True → 1 thread (max stability, ~4x slower OCR), an integer
        # N → N threads (measured: 4 threads is 3.2x faster than 1 and
        # empirically stable on this machine), False → no clamp.
        _clamp = self.config.extra.get("clamp_torch_threads", True)
        _clamp_n = 1 if _clamp is True else int(_clamp or 0)
        if _clamp_n > 0:
            try:
                import torch as _torch

                _torch.set_num_threads(_clamp_n)
                _compat.logger.info(
                    "torch intra-op threads clamped to %d (Arrow Lake conv stability)", _clamp_n
                )
            except Exception:  # torch absent / clamp refused — proceed
                pass
        # Phase 29: forward retry + timeout knobs from the config
        # ``extra`` dict. Defaults match legacy behaviour (3 retries,
        # 300s timeout) — only operators who pass ``--grobid-max-retries``
        # or ``--grobid-timeout`` see different behaviour.
        self.grobid = _compat.GrobidClient(
            server_url=config.grobid_url,
            timeout=int(self.config.extra.get("grobid_timeout", 300)),
            max_retries=int(self.config.extra.get("grobid_max_retries", 3)),
            # Phase 59 (Bug 2.2): forward cancel_event so the GROBID
            # retry loop honours user cancellation.
            cancel_event=cancel_event,
        )
        # Phase 29: cycle guard. ``_process_one_pdf_grobid`` may now
        # call ``_process_one_pdf_od`` on failure, and ``_process_one_pdf_od``
        # calls ``_process_one_pdf_grobid`` on its own failure. Without
        # this set, GROBID-down + OD-down would loop indefinitely.
        # The set tracks paper_ids currently in the GROBID code path
        # so OD can detect re-entry and skip the recursive GROBID call.
        self._grobid_in_progress: set[str] = set()
        # Phase 59 (Bug 2.1): ``_grobid_in_progress`` is read at L861 and
        # modified at L1960/L1967 from ``ThreadPoolExecutor`` workers
        # without any ``threading.Lock``. Race conditions can: (a) miss
        # cycle detection, (b) leak entries, (c) cause GROBID↔OD
        # infinite recursion. All reads and writes to the cycle-guard
        # set MUST go through ``self._grobid_lock``.
        self._grobid_lock = _compat.threading.Lock()
        # audit 2026-07-31: per-thread fallback depth for the
        # GROBID↔OD recursion. The ``_grobid_in_progress`` guard only
        # covers the OD-failure branch (L956); the OD "success but
        # zero results" branches (L1017, L1490) re-enter GROBID
        # without any guard, so GROBID-down + OD-empty looped
        # indefinitely (RecursionError after hours). The depth
        # counter bounds the whole fallback chain to one
        # GROBID→OD→GROBID hop (depth 1 → 2 → 3 is refused).
        self._od_grobid_depth = _compat.threading.local()
        # Phase 27: forward the configured OCR language list. Default
        # ``"en"`` keeps the legacy English-only flow identical. JA
        # papers pass ``--ocr-lang en,ja`` and EasyOCR / PaddleOCR both
        # see the JA model. See ``src/rlpe/ocr.py`` for the
        # normalisation logic and the PaddleOCR ``ja → japan`` mapping.
        # 2026-12-20 (live-test fix Task 10): run OCR in a disposable
        # subprocess by default so an EasyOCR native crash (exit
        # 3221225477) only drops one image instead of the whole paper.
        # Opt out with extra["ocr_isolated"] = False (tests/in-process).
        self.ocr = _compat.OCRBackend(
            backend=config.ocr_backend,
            use_gpu=config.use_gpu,
            lang=config.extra.get("ocr_lang", "en"),
            ocr_max_side_px=int(config.extra.get("ocr_max_side_px", 2000)),
            isolated=bool(config.extra.get("ocr_isolated", True)),
            ocr_call_timeout_sec=int(config.extra.get("ocr_call_timeout_sec", 120)),
        )
        self.taxon = _compat.TaxonRecognizer(
            model=config.taxon_model,
            hf_model_path=config.extra.get("taxon_hf_model_path"),
            lexicon_path=config.extra.get("taxon_lexicon_path"),
        )
        self.segmenter = _compat.PanelSegmenter(
            config=_compat.SegmentationConfig(
                score_threshold=config.min_panel_score,
                grid_size=int(config.extra.get("sam2_grid_size", 6)),
                max_point_prompts=int(config.extra.get("sam2_max_point_prompts", 48)),
                max_box_prompts=int(config.extra.get("sam2_max_box_prompts", 24)),
            ),
            checkpoint=config.extra.get("sam2_checkpoint"),
            model_cfg=config.extra.get("sam2_model_cfg"),
        )
        self._od_extractor = None
        self._od_lock = _compat.threading.Lock()
        self.gemma_runtime = None
        # SemanticEngine: 5-stage semantic engine. Initialized only when LLM backend
        # is available AND the user explicitly opts in via
        # ``llm_enhanced_mode = True`` (Round 16 audit: was asymmetric — ON
        # by default for LLM, opt-in for others; now opt-in for all).
        self.semantic_engine: SemanticEngine | None = None
        # BLOCKER BL-1 (audit 2026-09-01): must be RLock, not Lock.
        # The Gemma4 fallback path acquires _gemma_lock inside
        # ``_apply_gemma_with_fallback`` *while already holding* the same
        # lock from the outer ``_process_region`` call. A plain ``Lock``
        # deadlocks the worker pool silently (no exception, no log).
        # ``matcher_used`` semantics + the swap-to-fallback branch both
        # pass through this nested acquisition; reverting to Lock here
        # will resurrect the Gemma4 deadlock.
        self._gemma_lock = _compat.threading.RLock()
        # NOTE: no shared _ocr_lock here. PaddleOCR (the default backend) is
        # thread-safe for concurrent .ocr() calls — the engine serializes its
        # own internal state and per-call locks would just serialize our
        # workers for no benefit. EasyOCR is the exception; for that backend,
        # ``OCRBackend.recognize`` uses its own engine-instance lock. The
        # segmenter (SAM2) and gemma runtimes are NOT concurrent-safe, so
        # they retain per-pipeline locks.
        self._seg_lock = _compat.threading.Lock()
        # Audit 2026-08-02: paper-level morphology records produced
        # by Stage 6 enrichment. Keyed by paper_id so the run() loop
        # can merge them into the canonical ``run_output.json`` after
        # all per-paper processing completes. The accumulator is
        # populated by ``_apply_morphology_enrichment`` (only fires
        # when ``llm_stage_6=True`` and a LLM backend is available) and
        # drained by ``run()`` when assembling ``run_output_dict``.
        # Plain dict — single-threaded accumulation (per-paper work
        # is serialised by the executor), drained in ``run()`` once
        # the workers have all returned.
        self._paper_morphologies: dict[str, list[dict[str, Any]]] = {}
        # Audit 2026-09-05 (tier3-C1): paper-level capture for the
        # knowledge graph and range-chart extractors, mirroring the
        # ``_paper_morphologies`` pattern. Both payloads were computed
        # per paper but had no persistence channel — the knowledge
        # graph was passed to ``_process_region`` which only wrote it
        # to ``save_intermediate`` manifests, and the RangeChartResult
        # lived solely on stub rows that ``_finalize_rows`` strips.
        # Drained by ``run()`` into ``RunOutput.knowledge_graphs`` /
        # ``RunOutput.range_charts``.
        self._paper_knowledge_graphs: dict[str, dict[str, Any]] = {}
        self._paper_range_charts: dict[str, list[dict[str, Any]]] = {}
        # F6 (audit 2026-09-07): captions already processed through the
        # range-chart path — dedups OD's duplicate range-chart figures
        # (Munasri p007_09/p007_10 burned one LLM call each).
        # 2026-12-14 (audit pipeline_a P1-3): the scope is ONE PAPER. This
        # used to be a single set cleared at every paper boundary, but the
        # default inprocess batch isolation runs N worker threads against
        # this one instance (num_workers defaults to 4), so paper B's clear
        # wiped paper A's keys (re-processing and re-charging the same
        # chart) while paper A's keys leaked into B (silently skipping B's
        # identically-captioned chart, e.g. the generic "Fig. 5.
        # Stratigraphic distribution of radiolarians"). Keyed by paper_id
        # now, so no cross-paper clearing is needed.
        self._seen_range_chart_captions: dict[str, set[str]] = {}
        # 2026-12-20: per-paper figure content counters. Used to tell a
        # genuinely empty/no-plate paper (paper_status="no_content") apart
        # from a processing failure when 0 rows are produced.
        self._paper_content_flags: dict[str, dict[str, int]] = {}
        # 2026-12-14 (audit pipeline_a P1-2): papers whose OD extraction was
        # ABANDONED by the depth guard. They get a zero-rows stub upstream,
        # and that stub must NOT earn a .done marker (see _process_one_pdf).
        self._od_abandoned_papers: set[str] = set()
        # Phase 59 (Bug 2.5): serialise progress-callback invocations.
        # Multiple worker threads can finish PDFs concurrently and
        # invoke ``_progress_cb`` simultaneously; without this lock,
        # Qt signal dispatch in the GUI can interleave updates.
        self._progress_lock = _compat.threading.Lock()
        # Fallback handler for LLM API errors (None when not using LLM)
        self.gemma_fallback_handler = None
        # Secondary Gemma runtime used as fallback target (lazy-init on first error)
        self._fallback_gemma_runtime = None
        # Round 18 audit: ANTHROPIC_API_KEY is the project's documented
        # .env key (Claude-Code-compatible name). If the user has
        # ANTHROPIC_API_KEY but no explicit llm_api_key, inject the
        # env var into the pipeline config so downstream LLM backend
        # builders can see it. Done here so _try_init_gemma (which
        # builds the AnthropicCompatBackend) picks it up automatically.
        # (F17: resolve_llm_api_key also checks the saved settings file
        # and the legacy MiniMax_* env names, so this injection is only
        # a convenience for code that reads extra directly.)
        # 2026-09-11 priority fix: the documented resolution order is
        # per-run explicit option > ~/.rlpe/llm_api.json active preset >
        # environment. The previous unconditional injection let a stale
        # .env ANTHROPIC_API_KEY shadow the GUI-saved preset key
        # (resolve_llm_api_key sees extra set and skips the preset).
        # Now the env var is injected ONLY when the active preset
        # carries no key of its own.
        if not self.config.extra.get("llm_api_key"):
            _env_key = _compat.os.environ.get("ANTHROPIC_API_KEY")
            if _env_key:
                _preset_key = ""
                try:
                    from ..llm_settings import load_llm_settings

                    _preset_key = load_llm_settings().api_key
                except Exception:  # settings file corrupt/missing → env wins
                    _preset_key = ""
                if not _preset_key:
                    self.config.extra["llm_api_key"] = _env_key
                    _compat.logger.info(
                        "Pipeline: using ANTHROPIC_API_KEY as llm_api_key (Anthropic env-var fallback)"
                    )
        # Audit 2026-09-06 (truthfulness audit, fake-flag A1/A2): wire
        # ``--deterministic`` / ``--deterministic-seed``. The helper
        # ``llm_backends.resolve_deterministic_kwargs`` was fully
        # implemented (temperature=0, greedy decode, RNG seeding) but
        # had ZERO callers — both CLI flags were silent no-ops. Apply
        # it here, before any LLM runtime is constructed: seed the
        # python/numpy/torch RNGs and force the LLM sampling params to
        # temperature 0 (SemanticEngine._apply_config_sampling_params reads
        # ``llm_temperature`` from this extra dict at construction).
        if self.config.extra.get("deterministic"):
            from ..llm_backends import (
                DEFAULT_DETERMINISTIC_SEED,
                resolve_deterministic_kwargs,
            )

            seed_raw = self.config.extra.get("deterministic_seed")
            try:
                seed = int(seed_raw) if seed_raw is not None else DEFAULT_DETERMINISTIC_SEED
            except (TypeError, ValueError):
                seed = DEFAULT_DETERMINISTIC_SEED
            resolve_deterministic_kwargs(deterministic=True, seed=seed)
            self.config.extra.setdefault("deterministic_seed", seed)
            self.config.extra["llm_temperature"] = 0.0
            _compat.logger.info(
                "Deterministic mode enabled: RNGs seeded with %d, llm_temperature forced to 0.0",
                seed,
            )
        # 2026-09-17 (speed fix E): in inprocess mode ALL paper threads share
        # ONE backend instance, so the de-facto global LLM concurrency equals
        # that backend's semaphore. Honour --llm-global-max-concurrent there
        # too (previously it was subprocess-only, leaving inprocess runs
        # unbounded). Must run BEFORE _try_init_gemma builds the backend.
        if str(self.config.extra.get("batch_isolation", "inprocess")) == "inprocess":
            _gcap = int(self.config.extra.get("llm_global_max_concurrent", 0) or 0)
            if _gcap > 0:
                # 2026-09-17 (self-review): SET, not min(). The global cap IS
                # the total desired in-flight calls, and in inprocess mode the
                # shared backend semaphore IS that total — min() silently
                # refused to raise a low per-worker default (8) to the
                # operator's requested 64.
                self.config.extra["llm_max_concurrent"] = _gcap
                _compat.logger.info(
                    "run: inprocess isolation — llm_global_max_concurrent=%d "
                    "applied as the shared backend's llm_max_concurrent",
                    _gcap,
                )
        self._try_init_gemma()


    @property
    def od_extractor(self):
        """Lazy-init OpenDataLoader extractor."""
        if self._od_extractor is None:
            with self._od_lock:
                if self._od_extractor is None:
                    from ..opendataloader_extractor import OpenDataLoaderExtractor

                    self._od_extractor = OpenDataLoaderExtractor(
                        use_ocr=bool(self.config.extra.get("od_use_ocr", False)),
                        ocr_lang=str(self.config.extra.get("od_ocr_lang", "en")),
                        merge_gap_pt=float(self.config.extra.get("od_merge_gap_pt", 72.0)),
                        # Task 4.3 (2026-12-19): forward the full-page OCR
                        # render zoom (PipelineConfig.od_ocr_zoom, default 2.0).
                        ocr_zoom=float(self.config.od_ocr_zoom),
                        # Phase 28: forward the OD path page-distance
                        # limit. Default 5 on PipelineConfig; CLI
                        # overrides via ``--od-caption-window``.
                        caption_window=self.config.od_caption_window,
                        # 2026-09-12: the rescue's full-page OCR is the
                        # native-crash hotspot on multi-DLL Windows
                        # processes (torch/easyocr access violation);
                        # operators can disable it via this extra key.
                        rescue_ocr=bool(self.config.extra.get("od_orphan_rescue_ocr", True)),
                        # 2026-09-12: journal-style cross-page caption
                        # binding (multi-evidence gated, default on).
                        cross_page_captions=bool(
                            self.config.extra.get("od_cross_page_captions", True)
                        ),
                    )
        return self._od_extractor


    def _try_init_gemma(self) -> None:
        # Two distinct initialization paths:
        #   1. Local Gemma4 / llama.cpp / Ollama — requires use_gemma4=True
        #      or an explicit model_path (legacy behavior).
        #   2. LLM cloud backend — requires ONLY a LLM API key;
        #      does NOT need use_gemma4=True.  The previous version
        #      incorrectly required use_gemma4=True for ALL backends,
        #      which meant LLM (the default cloud path) silently
        #      produced zero LLM calls unless the user also passed
        #      --use-gemma4.
        anthropic_backends = {"anthropic", "minimax", "minimax-m3", "minimax_api"}
        backend_name = str(self.config.extra.get("llm_backend") or "").lower() or "transformers"
        # F17: "anthropic" is the canonical cloud-backend name; the
        # pre-F17 vendor aliases still select it (with a notice).
        if backend_name in {"minimax", "minimax-m3", "minimax_api"}:
            _compat.logger.info(
                "llm_backend=%r is a legacy alias (F17 rename); treating it as 'anthropic'",
                backend_name,
            )
            backend_name = "anthropic"
            self.config.extra["llm_backend"] = "anthropic"
        has_llm_key = _compat.resolve_llm_api_key(self.config.extra) is not None
        # LLM path: either explicit backend name, OR no local model
        # path but a LLM API key present (the common "just give me
        # a key and hit the cloud" flow). ``resolve_llm_api_key``
        # covers extra, the saved settings file and the env chain.
        has_local_model = bool(
            self.config.extra.get("gemma_model_path")
            or self.config.extra.get("ollama_model")
            or self.config.extra.get("llama_model")
        )
        use_cloud_llm = backend_name in anthropic_backends or (has_llm_key and not has_local_model)
        if not use_cloud_llm and not self.config.extra.get("use_gemma4", False):
            return
        model_path = self.config.extra.get("gemma_model_path") or self.config.extra.get(
            "ollama_model"
        )
        if not use_cloud_llm and not model_path and backend_name not in {"ollama"}:
            return
        try:
            # If we detected LLM heuristically (API key present, no
            # local model), make sure the builder sees backend=llm.
            # Otherwise build_gemma_backend_from_config defaults to
            # "transformers", which triggers load_gemma4_model →
            # BitsAndBytes import → crash in envs without the
            # transformers stack.
            if use_cloud_llm and backend_name not in anthropic_backends:
                self.config.extra["llm_backend"] = "anthropic"
                backend_name = "anthropic"  # sync local for FallbackHandler gate below
            self.gemma_runtime = _compat.build_gemma_backend_from_config(self.config.extra)
            self.gemma_runtime.cancel_event = getattr(self, "_cancel_event", None)
            # audit 2026-07-31: wire the configured fallback backend
            # name into the backend so a 4xx error can raise
            # FallbackRecommendedError with the name attached. Without
            # this the fallback feature was dead code (nothing ever
            # called set_fallback_backend).
            fb_name = self.config.extra.get("fallback_llm_backend")
            if fb_name and hasattr(self.gemma_runtime, "backend"):
                setter = getattr(self.gemma_runtime.backend, "set_fallback_backend", None)
                if setter is not None:
                    try:
                        setter(fb_name)
                    except Exception:
                        _compat.logger.debug("set_fallback_backend unavailable", exc_info=True)
            # If LLM backend, attach a FallbackHandler. The handler is
            # invoked ONLY from ``_apply_gemma_with_fallback``; we intentionally
            # do NOT also wire it into ``backend.on_error`` to avoid the
            # handler being called twice for the same error.
            if backend_name in anthropic_backends:
                external = self.config.extra.get("_llm_external_handler")
                if external is not None:
                    handler = external
                else:
                    from ..llm_backends import FallbackHandler

                    default_action = str(self.config.extra.get("llm_fallback_default", "rules"))
                    handler = FallbackHandler(default_action=default_action)
                    if bool(self.config.extra.get("llm_interactive", False)):
                        from ..llm_backends import cli_fallback_prompt

                        handler.on_error = cli_fallback_prompt
                self.gemma_fallback_handler = handler
                # 2026-09-15 (v4 rerun diagnosis): the resolved model /
                # endpoint were never logged, so an env leak
                # (ANTHROPIC_MODEL=MiniMax-M2.7-highspeed overriding the
                # intended model) ran for hours before anyone noticed.
                # Print the resolved identity + call knobs on every init.
                _b = getattr(self.gemma_runtime, "backend", None)
                _compat.logger.info(
                    "Anthropic-compatible LLM backend ready "
                    "(model=%s base_url=%s thinking=%s budget=%s max_concurrent=%s "
                    "default_fallback=%s interactive=%s)",
                    getattr(_b, "model", "") or "?",
                    getattr(_b, "base_url", "") or "?",
                    bool(getattr(_b, "enable_thinking", False)),
                    getattr(_b, "thinking_budget_tokens", 0),
                    getattr(_b, "max_concurrent", "?"),
                    handler.default_action,
                    bool(self.config.extra.get("llm_interactive", False)),
                )
        except Exception as exc:
            self.gemma_runtime = None
            self.config.extra["gemma_init_error"] = str(exc)
            _compat.logger.warning("Gemma4 backend init failed: %s", exc)
            # Audit 2026-09-07: surface in run_output.warnings (was a
            # dead letter — written to config.extra but never consumed).
            from ..utils import record_warning

            record_warning(
                "gemma_init_error",
                f"LLM backend init failed: {exc}",
            )
            return

        # Build the LLM semantic engine (5-stage). Round 16 audit: was
        # asymmetric — auto-enabled for LLM backend, opt-in for
        # others. Made symmetric: opt-in for ALL backends via
        # ``llm_enhanced_mode = True`` so no vendor gets a privileged
        # default. Users who previously relied on the LLM auto-
        # enable must set llm_enhanced_mode=True in their config.
        if self.gemma_runtime is not None:
            want_m3 = self.config.extra.get("llm_enhanced_mode", False)
            if want_m3:
                llm_cfg = {k: v for k, v in self.config.extra.items() if k.startswith("llm_")}
                # If user didn't set stage toggles, enable all 5 by default.
                llm_cfg.setdefault("llm_stage_1", True)
                llm_cfg.setdefault("llm_stage_2", True)
                llm_cfg.setdefault("llm_stage_3", True)
                llm_cfg.setdefault("llm_stage_4", True)
                llm_cfg.setdefault("llm_stage_5", True)
                # Diagnostic dump directory (overridable from env)
                import os as _os

                diag = _os.environ.get("RLPE_M3_DIAG_DIR")
                if diag:
                    llm_cfg.setdefault("llm_diagnostic_dir", diag)
                self.semantic_engine = _compat.SemanticEngine(
                    backend=self.gemma_runtime.backend,
                    config=llm_cfg,
                    # audit 2026-08-01 (M16): forward the pipeline's
                    # cancel_event so the engine's retry-loop back-off
                    # honours user cancellation. Without this, the
                    # engine sits out 30s+ sleeps per failed call while
                    # the user waits for a Cancel that already
                    # arrived. ``None`` for callers that don't
                    # construct with a cancel_event (e.g. legacy
                    # tests / single-shot CLI invocations).
                    cancel_event=self._cancel_event,
                )
                _compat.logger.info(
                    "SemanticEngine initialized (stages 1-5: %s/%s/%s/%s/%s, diag=%s)",
                    llm_cfg.get("llm_stage_1"),
                    llm_cfg.get("llm_stage_2"),
                    llm_cfg.get("llm_stage_3"),
                    llm_cfg.get("llm_stage_4"),
                    llm_cfg.get("llm_stage_5"),
                    llm_cfg.get("llm_diagnostic_dir"),
                )


    def prepare_dirs(self) -> None:
        _compat.ensure_dir(self.config.resolved_output_dir())
        _compat.ensure_dir(self.config.tei_dir())
        _compat.ensure_dir(self.config.figures_dir())
        _compat.ensure_dir(self.config.panels_dir())
        _compat.ensure_dir(self.config.manifests_dir())


    def _emit_progress(self, current: int, total: int, message: str) -> None:
        # Phase 59 (Bug 2.5): hold ``_progress_lock`` so concurrent
        # worker threads serialise callback invocations. Without the
        # lock, multiple workers finishing PDFs at the same time can
        # call into Qt's signal dispatcher in parallel, leading to
        # interleaved updates and progress-bar regressions
        # ("Completed 3/4" before "Completed 1/4").
        if self._progress_cb is not None:
            with self._progress_lock:
                self._progress_cb(current, total, message)


    def _collect_llm_usage(self) -> dict[str, Any] | None:
        """Thin wrapper around :func:`rlpe.llm_usage.collect_llm_usage`.

        Kept as a method so test code can construct a pipeline via
        ``__new__`` and inject a runtime attribute, without running the
        full ``__init__`` chain.
        """
        from ..llm_usage import collect_llm_usage

        return collect_llm_usage(getattr(self, "gemma_runtime", None))


    def _bump_batch_telemetry(self, *, groups: int = 0, saved: int = 0) -> None:
        """Record batch-call telemetry on the shared LLM backend (Task 1.6).

        The counters deliberately live on the *backend* object rather than
        on the pipeline: collect_llm_usage reads the backend, and the
        worker-subprocess sidecar (python -m rlpe.worker) is written from
        collect_llm_usage calls that never see the pipeline instance.
        Storing them here is what lets llm_usage.json carry
        batch_calls_saved / batch_groups in BOTH the in-process and the
        subprocess isolation modes without touching worker.py.

        batch_groups counts batch requests issued; batch_calls_saved
        counts the sequential per-panel calls those requests replaced
        (N - 1 for a chunk of N panels).
        """
        backend = getattr(getattr(self, "semantic_engine", None), "backend", None)
        if backend is None:
            return
        for attr, delta in (
            ("batch_groups", int(groups)),
            ("batch_calls_saved", int(saved)),
        ):
            if delta <= 0:
                continue
            try:
                current = getattr(backend, attr, 0)
                if isinstance(current, bool) or not isinstance(current, int):
                    current = 0
                setattr(backend, attr, current + delta)
            except Exception:
                _compat.logger.debug("batch telemetry: could not bump %s", attr, exc_info=True)


    def run_streaming(self) -> Iterator[dict[str, Any]]:
        """Yield the pipeline result rows one at a time.

        Task 2.1 of the 2026-12-19 backend-extraction plan: the former
        ``run()`` body lives here and yields each row as soon as its paper
        finishes, so a caller that only persists rows (the web API, task
        2.2) never has to hold the whole batch in memory. ``run()`` stays
        the list-returning wrapper.

        The resume merge, the ``matches.jsonl`` write and the
        ``run_output.json`` / ``llm_usage.json`` / ``manifest.json``
        sidecars all still run exactly once, after every row has been
        yielded. ``seen`` tracks the rows already handed to the caller so
        the resume merge only re-yields the prior-run rows it carries in
        (never a row the caller has already seen). The generator's raw
        yields are the streamed rows; the final merged aggregate that
        ``run()`` returns is recorded on ``self._last_run_rows``.
        """
        # Task 2.1 (fix): the final merged row list. ``run()`` returns this
        # aggregate (stub-only exclusion + carried-first ordering) while this
        # generator still streams rows incrementally to streaming callers.
        self._last_run_rows: list[dict[str, Any]] = []
        self.prepare_dirs()
        pdf_files = sorted(self.config.pdf_dir.glob("*.pdf"))
        if not pdf_files:  # empty batch: nothing to stream
            return

        # Phase 42: cooperative cancellation. If the caller passes
        # a ``cancel_event`` (threading.Event), we check it between
        # PDFs. Setting the event causes us to cancel all in-flight
        # futures and return the rows processed so far — much
        # friendlier than raising KeyboardInterrupt.
        cancel_event = self._cancel_event

        rows: list[dict[str, Any]] = []
        # Task 2.1: ids of the rows already yielded to the caller, so the
        # resume merge at the end never re-yields a row it has seen.
        seen: set[int] = set()
        total = len(pdf_files)
        completed = 0
        # F19: wall-clock timing for job_meta.json (the GUI / web job
        # lists read this to show the real duration of historical runs).
        run_started_at = _compat.time.time()
        # Fire one initial tick so the UI can show "started" before the first
        # PDF actually finishes.
        self._emit_progress(0, total, f"Starting pipeline ({total} PDF(s))")
        # Phase 59 (Bug 2.3): pool lifecycle is now manual so the
        # cancel branch can call ``pool.shutdown(wait=False,
        # cancel_futures=True)``. The previous ``with ThreadPoolExecutor(...)``
        # form called ``shutdown(wait=True)`` on exit, which blocked
        # until every running worker (especially long LLM API calls)
        # had finished — a 30s sleep per PDF meant 4 PDFs blocked for
        # 2 minutes after the user clicked Cancel.
        cancelled_fast = False  # audit 2026-07-26 M6: set by the cancel branch
        # 2026-09-13 (high-parallelism guardrails): isolation is read
        # BEFORE pool creation so the memory guard can cap the pool —
        # under subprocess isolation each paper is a full python
        # process (torch + OCR + SAM2), and a worker count beyond what
        # RAM supports just thrashes the page file. inprocess mode
        # shares one process, so the guard does not apply there.
        isolation = str(self.config.extra.get("batch_isolation", "inprocess"))
        pool_workers = max(1, int(self.config.num_workers))
        if isolation == "subprocess":
            mem_raw = self.config.extra.get("batch_worker_memory_mb", 2048)
            try:
                per_worker_mb = int(mem_raw or 0)
            except (TypeError, ValueError):
                _compat.logger.debug(
                    "run: bad batch_worker_memory_mb=%r — falling back to 2048",
                    mem_raw,
                )
                per_worker_mb = 2048
            total_mb = _compat._total_physical_memory_mb()
            capped = _compat._memory_capped_workers(pool_workers, total_mb, per_worker_mb)
            if capped < pool_workers:
                _compat.logger.warning(
                    "run: memory guard reduced batch workers %d -> %d "
                    "(total RAM %s MB, per-worker estimate %d MB; "
                    "set batch_worker_memory_mb=0 to disable the guard)",
                    pool_workers,
                    capped,
                    total_mb,
                    per_worker_mb,
                )
                pool_workers = capped
        pool = _compat.ThreadPoolExecutor(max_workers=pool_workers)
        try:
            # Audit 2026-09-01 (architectural P0 #4): per-paper
            # checkpoint + --resume. Read each ``_checkpoints/<stem>.done``
            # marker BEFORE submitting the future so an interrupted
            # previous run can pick up where it left off. Use
            # ``extra[\"resume\"] = False`` (default) to opt out for
            # clean reruns. The marker is written by
            # ``_process_one_pdf`` after a successful PDF completion.
            checkpoint_dir = self.config.work_dir / "_checkpoints"
            done_markers: dict[str, Path] = {}
            for p in pdf_files:
                stem = _compat.stable_id(p)
                marker = checkpoint_dir / f"{stem}.done"
                done_markers[stem] = marker
            resume = bool(self.config.extra.get("resume", False))
            pending_pdfs = []
            # 2026-09-15 (external review): the same paper uploaded twice
            # under different filenames ("… Omolon Massif [Rev Micropal
            # 67].pdf" vs "… boreal radiolarians.pdf") hashes to two
            # paper_ids (stable_id is a content hash of the FILE, and the
            # scans differ byte-wise) and produced two identical extraction
            # sets. Pre-flight each pending PDF's first pages and skip one
            # of a title-fingerprint collision. The fingerprint store is
            # persisted next to the manifests so per-paper worker runs
            # (one PDF per invocation) still see earlier papers.
            _fp_store_path = self.config.work_dir / "manifests" / ".title_fingerprints.json"
            _title_fps: dict[str, str] = {}
            try:
                if _fp_store_path.exists():
                    _title_fps = _compat.json.loads(_fp_store_path.read_text(encoding="utf-8"))
            except Exception:
                _title_fps = {}
            _fps_dirty = False
            for p in pdf_files:
                stem = _compat.stable_id(p)
                if resume and done_markers[stem].exists():
                    _compat.logger.info(
                        "run: skipping %s — checkpoint exists at %s (resume=True)",
                        p.name,
                        done_markers[stem],
                    )
                    continue
                # F19 perf: papers already checkpointed were skipped
                # ABOVE, so this fingerprint read only runs for pending
                # PDFs (a restart used to re-hash every completed PDF
                # — thousands of parses — before any new work).
                _fp = _compat._pdf_title_fingerprint(p)
                if _fp:
                    _prior = _title_fps.get(_fp)
                    if _prior and _prior != stem:
                        _compat.logger.warning(
                            "run: skipping %s — title fingerprint matches already-"
                            "processed paper %s (duplicate upload of the same article)",
                            p.name,
                            _prior,
                        )
                        from ..utils import _WARNINGS, _WARNINGS_LOCK  # noqa: PLC0415

                        with _WARNINGS_LOCK:
                            _WARNINGS.append(
                                {
                                    "label": "duplicate_paper_skipped",
                                    "paper_id": stem,
                                    "message": (
                                        f"{p.name} is a duplicate upload of paper {_prior} "
                                        "(same title fingerprint); skipped"
                                    ),
                                    "timestamp": _compat.time.time(),
                                }
                            )
                        # Mark done so --resume doesn't retry it.
                        try:
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            done_markers[stem].write_text("duplicate", encoding="utf-8")
                        except Exception:
                            _compat.logger.debug("duplicate checkpoint write failed", exc_info=True)
                        continue
                    if _prior != stem:
                        _title_fps[_fp] = stem
                        _fps_dirty = True
                pending_pdfs.append(p)
            if _fps_dirty:
                try:
                    _fp_store_path.parent.mkdir(parents=True, exist_ok=True)
                    _fp_store_path.write_text(
                        _compat.json.dumps(_title_fps, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                except Exception:
                    _compat.logger.debug("title fingerprint store write failed", exc_info=True)
            if not pending_pdfs:
                _compat.logger.info("run: all PDFs already checkpointed; nothing new to process")
            # F19: batch isolation. "subprocess" runs each paper in a
            # dedicated ``python -m rlpe.worker`` process so a native
            # crash (the recurring PaddleOCR SIGSEGV) kills at most ONE
            # paper instead of the whole batch; the parent collects rows
            # from every paper and writes the aggregate once.
            # (2026-09-13: ``isolation`` is now read before pool creation
            # for the memory guard; reused here.)
            if isolation == "subprocess":
                worker_config_path = self._dump_worker_config(effective_workers=pool_workers)
                submit_fn = lambda p: self._process_one_pdf_in_subprocess(  # noqa: E731
                    p, worker_config_path
                )
            else:
                submit_fn = self._process_one_pdf
            # 2026-09-13 (high-parallelism): stagger the initial wave of
            # subprocess spawns (auto: 15s at 8+ workers) so N workers
            # don't import torch / load OCR+SAM2 checkpoints at the same
            # instant. cancel_event is polled between spawns so a cancel
            # during the ramp stops submitting immediately.
            stagger_raw = self.config.extra.get("batch_spawn_stagger_sec", -1)
            try:
                stagger = _compat._effective_spawn_stagger(float(stagger_raw), isolation, pool_workers)
            except (TypeError, ValueError):
                _compat.logger.debug(
                    "run: bad batch_spawn_stagger_sec=%r — falling back to auto",
                    stagger_raw,
                )
                stagger = _compat._effective_spawn_stagger(-1.0, isolation, pool_workers)
            futures: dict = {}
            if stagger > 0 and isolation == "subprocess":
                _compat.logger.info(
                    "run: staggering subprocess spawns by %.0fs (ramping up %d workers)",
                    stagger,
                    len(pending_pdfs),
                )
                for i, p in enumerate(pending_pdfs):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    # Stagger only the INITIAL wave: submissions beyond
                    # pool_workers just sit in the queue anyway, and
                    # sleeping between them would delay queueing (and
                    # cancel responsiveness) by stagger × (pending-pool)
                    # for large batches — ~22 min at 88 papers / N=16.
                    if 0 < i < pool_workers:
                        _compat.time.sleep(stagger)
                    futures[pool.submit(submit_fn, p)] = p
            else:
                futures = {pool.submit(submit_fn, p): p for p in pending_pdfs}
            try:
                # Phase 42: also check cancel_event at the top of the
                # loop so a Cancel that arrives BEFORE any PDF
                # completes still short-circuits the run.
                for fut in _compat.as_completed(futures):
                    if cancel_event is not None and cancel_event.is_set():
                        # Phase 59 (Bug 2.3): fast shutdown. Cancel
                        # any futures that haven't started yet and
                        # return immediately — don't wait for running
                        # workers (they may be stuck in an LLM API
                        # call with a 30s+ timeout).
                        self._emit_progress(
                            completed,
                            total,
                            f"Cancelled by user after {completed}/{total} PDFs",
                        )
                        # Audit 2026-07-26 M6+M7: mark fast-shutdown so
                        # the finally block does NOT call shutdown(wait=True).
                        # Do NOT replace matches.jsonl here: running workers may
                        # still hold append handles, and late appends would land
                        # in the old inode on POSIX or fail replacement on
                        # Windows. The per-paper journal is the durable handoff
                        # for the next --resume merge.
                        cancelled_fast = True
                        pool.shutdown(wait=False, cancel_futures=True)
                        for done_fut in list(futures):
                            if not done_fut.done() or done_fut.cancelled():
                                continue
                            try:
                                for _r in done_fut.result():
                                    rows.append(_r)
                                    seen.add(id(_r))
                                    yield _r
                            except Exception:
                                _compat.logger.debug("cancelled worker result discarded", exc_info=True)
                        # 2026-12-14 (audit pipeline_a P1-1): the old code
                        # returned right here, so nothing was merged, stamped
                        # or written: the returned rows were not the rows on
                        # disk, yet both gui/pipeline_worker.py and
                        # gui/main_window.py document this path as having
                        # written matches.jsonl already. Workers append their
                        # own rows to matches.jsonl as they finish, so give
                        # in-flight appenders a bounded grace period and then
                        # fall through to the SAME tail as a normal run -
                        # matches.jsonl, the manifest and run_output.json then
                        # describe exactly the rows we hand back. Workers that
                        # outlive the grace period keep the old behaviour (the
                        # per-paper journal is the durable --resume handoff).
                        if _compat._drain_pool_writers(futures, _compat._CANCEL_DRAIN_TIMEOUT):
                            break
                        _compat.logger.warning(
                            "cancel: %d paper(s) still running after %.0fs; "
                            "leaving the aggregate to the per-paper journal",
                            _compat._pending_futures(futures),
                            _compat._CANCEL_DRAIN_TIMEOUT,
                        )
                        # Generator: the rows above were already yielded; ending
                        # the generator here skips the aggregate tail exactly as
                        # the old early ``return rows`` did. ``run()`` returns
                        # these rows, so record them.
                        self._last_run_rows = rows
                        return
                    pdf = futures[fut]
                    if fut.cancelled():
                        # Future was cancelled (e.g. the API sent a cancel
                        # request and the executor pre-empted the worker).
                        # Don't try to extract a result and don't log a
                        # spurious "PDF processing failed" line.
                        completed += 1
                        continue
                    try:
                        result_rows = fut.result()
                    except (KeyboardInterrupt, SystemExit, _compat.PipelineCancelledError):
                        # User-initiated cancellation or PipelineCancelledError.
                        # Cancel in-flight workers and propagate so the CLI exits
                        # with a proper traceback and the API can flip the job
                        # to ``cancelled`` (the API's own cancel path doesn't
                        # go through ``run()``, but the API may also be
                        # wrapping this method).
                        cancelled_fast = True  # audit M6: don't let finally wait=True
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    except Exception:
                        _compat.logger.exception("PDF processing failed; continuing with remaining PDFs")
                        # 2026-10-24 (code audit D1): a failed PDF used to be
                        # log-and-skip — the only recovery was a manual
                        # --resume. Transient failures (LLM network blip,
                        # GROBID warm-up OOM) are the common case, so retry
                        # each failed paper exactly once, synchronously, and
                        # only while the run is not being cancelled. A
                        # deterministic failure (corrupt PDF) just pays one
                        # extra attempt before the stub/`--resume` path.
                        if not (cancel_event is not None and cancel_event.is_set()):
                            try:
                                retry_rows = submit_fn(pdf)
                            except Exception:
                                _compat.logger.exception(
                                    "retry also failed for %s; giving up (use --resume)",
                                    pdf.name,
                                )
                            else:
                                for _r in retry_rows:
                                    rows.append(_r)
                                    seen.add(id(_r))
                                    yield _r
                    else:
                        for _r in result_rows:
                            rows.append(_r)
                            seen.add(id(_r))
                            yield _r
                    completed += 1
                    self._emit_progress(
                        completed,
                        total,
                        f"Processed {pdf.name} ({len(rows)} matches so far)",
                    )
            except (KeyboardInterrupt, SystemExit):
                # Same handling if the cancel happens between ``as_completed``
                # yields (e.g. signal handler fires while we're idle waiting
                # for the next future).
                cancelled_fast = True  # audit M6: don't let finally wait=True
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        finally:
            # Audit 2026-07-26 M6: honour the cancel branch's
            # fast-shutdown intent - use wait=False when cancelled so
            # we don't block on in-flight LLM calls; otherwise wait=True
            # so remaining futures drain cleanly.
            try:
                pool.shutdown(wait=not cancelled_fast)
            except Exception:
                # shutdown may already have been called from the cancel
                # branch — ignore the resulting RuntimeError.
                pass
            if isolation == "subprocess":
                # The worker config contains resolved credentials. It is
                # only needed while child processes are running.
                try:
                    worker_config_path = getattr(self, "_worker_config_path", None)
                    if worker_config_path is not None:
                        worker_config_path.unlink(missing_ok=True)
                except OSError:
                    _compat.logger.debug("worker config cleanup failed", exc_info=True)

        manifest_path = self.config.manifests_dir() / "matches.jsonl"
        # F19: resume merge FIRST so the aggregate (matches.jsonl AND
        # run_output.json, built from ``rows`` below) carries prior
        # attempts' papers too.
        rows = self._merge_resume_rows(manifest_path, rows)
        # Task 2.1 (fix): ``run()`` returns the merged aggregate, not the raw
        # stream — the merge drops stub-only current rows and prepends carried
        # prior rows, which the pre-change ``run()`` also did.
        self._last_run_rows = rows
        # Task 2.1: the merge may carry prior-run rows for papers this run
        # did not reprocess. Those were never yielded, so hand them to the
        # caller now; the rows this run produced were already streamed.
        for _row in rows:
            if id(_row) not in seen:
                yield _row
        # 2026-11-24: a row published or merged on its own must say which
        # code produced it — run_output.json records that only once per run,
        # and matches.jsonl is what the production exports consume.
        # ``setdefault`` keeps the stamps of the run that produced a
        # resumed row.
        for _row in rows:
            _compat.stamp_row(_row)
        _compat.write_jsonl(manifest_path, rows)
        self._write_job_meta(manifest_path.parent, run_started_at)
        # Canonical data package (matches.jsonl is raw per-row; run_output.json
        # is the validated, deduped, schema-shaped bundle that downstream
        # consumers — web UI, CSV/DwC-A exporters, ML splits — read from).
        # We swallow any error here so a broken ``run_output.json`` never
        # invalidates the row-level ``matches.jsonl`` that other tooling
        # already depends on.
        run_output_path = manifest_path.parent / "run_output.json"
        if rows:
            try:
                match_results = [_compat.match_result_from_dict(d) for d in rows]
                provenance_internal = _compat.build_provenance(self.config, pdf_files)
                # 2026-12-20 live-test fix (Liang 2021): manifest.json read
                # self._git_commit which nothing ever assigned, so every
                # manifest said git_commit=null while run_output.provenance
                # carried the commit. Mirror the provenance values.
                self._git_commit = getattr(provenance_internal, "git_commit", None)
                self._git_dirty = getattr(provenance_internal, "git_dirty", None)
                provenance_record = _compat.ProvenanceRecord(**provenance_internal.to_dict())
                # Audit 2026-08-02: forward Stage-6 morphology records
                # collected by ``_apply_morphology_enrichment`` into
                # the canonical RunOutput. ``_paper_morphologies`` is
                # keyed by paper_id; flatten into a single list. An
                # empty list is the no-op path (Stage 6 off / no
                # paper-level work fired).
                paper_morphologies: list[dict[str, Any]] = []
                for recs in self._paper_morphologies.values():
                    paper_morphologies.extend(recs)
                # 2026-12-19 (P2): the per-paper dicts are drained into the
                # lists above; drop them so a large batch does not hold both.
                self._paper_morphologies.clear()
                # Audit 2026-09-05 (tier3-C4): drain the knowledge-graph
                # and range-chart captures into the canonical RunOutput.
                paper_knowledge_graphs: list[dict[str, Any]] = [
                    kg for kg in self._paper_knowledge_graphs.values() if kg
                ]
                paper_range_charts: list[dict[str, Any]] = []
                for charts in self._paper_range_charts.values():
                    paper_range_charts.extend(charts)
                self._paper_knowledge_graphs.clear()
                self._paper_range_charts.clear()
                # 2026-12-19 (P2): stream the panels array instead of
                # materialising the whole RunOutput dict + its serialised
                # string. The writer returns the data-inventory counts the
                # manifest needs, so nothing is lost.
                from ..converters import write_run_output_streaming

                _run_output_inventory = write_run_output_streaming(
                    run_output_path,
                    provenance_record,
                    match_results,
                    paper_morphologies=paper_morphologies,
                    paper_knowledge_graphs=paper_knowledge_graphs,
                    paper_range_charts=paper_range_charts,
                    # 2026-11-24: batch-level engine composition — an LLM
                    # outage degrades rows to the classical engine with only
                    # a per-row label; this makes "mostly fallback" visible.
                    engine_mix=_compat.engine_mix(rows),
                )
                del match_results
            except Exception:
                # Never leave a previous run's bundle behind after the
                # current bundle failed: downstream readers would otherwise
                # present stale results as if they belonged to this run.
                try:
                    run_output_path.unlink(missing_ok=True)
                except OSError:
                    _compat.logger.warning("Failed to remove stale run_output.json", exc_info=True)
                _compat.logger.exception("Failed to write run_output.json; matches.jsonl is unaffected")
            # Run-level LLM usage sidecar. Independent of RunOutput schema
            # so /system/llm-status and the audit trail can see the actual
            # LLM call / token / cost totals even before the per-row
            # propagation lands. Failures here must NEVER invalidate
            # matches.jsonl / run_output.json.
            try:
                from ..llm_usage import merge_llm_usage

                summary = self._collect_llm_usage()
                # 2026-09-11 usage-reporting fix: under
                # batch_isolation="subprocess" the real LLM calls (and
                # their counters) live in the worker children; merge the
                # per-paper sidecars the parent collected so the
                # sidecar reflects the true run totals instead of an
                # all-zeros record from the parent's untouched backend.
                worker_usages = getattr(self, "_worker_llm_usages", None) or []
                if worker_usages:
                    summary = merge_llm_usage([summary, *worker_usages])
                if summary:
                    _compat.sys.modules[_compat.__name__].__dict__["_safe_write_json"](
                        manifest_path.parent / "llm_usage.json", summary
                    )
            except Exception:
                _compat.logger.exception("Failed to write llm_usage.json; matches.jsonl is unaffected")
        # Audit 2026-09-01 (Step 2): drain the _safe_call warnings
        # accumulated during this run and (a) write a top-level
        # ``manifest.json`` next to ``run_output.json`` so a triage
        # grep can spot the failure surface without loading the
        # whole run, and (b) merge the warning list into the
        # in-memory RunOutput so the manifest.json warnings block
        # reflects the same data the export scripts would see. The
        # manifest is intentionally small and
        # HUMAN-READABLE — it complements ``run_output.json`` which is
        # machine-readable schema.
        try:
            import time as _t

            # Audit 2026-09-03 (BLOCKER-#2 follow-up #2): the
            # operator's 21:39 zhang2014 re-run had ``n_rows=0`` but
            # ``warnings=[]`` because OpenDataLoader *did* extract 6
            # images and 2 captions — the bug was downstream in the
            # figure-caption pairing or panel-matching stage where
            # no row survived. The OD-only check we added earlier
            # (`if not figures: emit warning`) is insufficient when
            # figures exist but every downstream stage rejects them.
            # Emit a catch-all warning here whenever we processed
            # papers yet produced 0 rows — that covers the pairing,
            # matching, species-name-resolution, and OD-FIGURE-
            # EMPTY failure modes in one place. The operator will see
            # ``pipeline_finished_zero_rows`` in ``manifest.warnings``
            # and immediately know that the run did NOT fail at the
            # ``finished_ok.emit`` layer (PySide6 GUI sees status=done)
            # but also did NOT produce usable data.
            if total > 0 and not rows:
                try:
                    from ..utils import _WARNINGS as _W
                    from ..utils import _WARNINGS_LOCK as _L

                    _w_msg = (
                        f"Pipeline processed {total} PDF(s) but produced "
                        f"0 result rows. Downstream figure-caption pairing, "
                        f"panel-matching, or species-name resolution may "
                        f"have rejected every detected figure. Check "
                        f"{self.config.resolved_output_dir() / 'od_output'} "
                        f"for the structural tree and "
                        f"``matches.jsonl`` (likely empty) for the actual "
                        f"stage that produced zero output."
                    )
                    with _L:
                        _W.append(
                            {
                                "label": "pipeline_finished_zero_rows",
                                "paper_id": None,
                                "message": _w_msg,
                                "timestamp": _t.time(),
                            }
                        )
                    _compat.logger.warning(_w_msg)
                except Exception:
                    # 2026-10-24 (code audit): failing to RECORD a warning
                    # must not itself be silent — the run would otherwise
                    # look clean while a diagnostic was lost.
                    _compat.logger.warning(
                        "Failed to append pipeline_finished_zero_rows warning to the run journal",
                        exc_info=True,
                    )

            import platform as _platform

            from .. import __version__ as _rlpe_version
            from ..utils import drain_warnings as _drain_warnings

            _run_warnings = _drain_warnings()
            _manifest = {
                "schema_version": "1.0",
                "n_papers": total,
                "n_rows": len(rows),
                "completed_at": _t.time(),
                "warnings": _run_warnings,
                # 2026-11-24: this read a ``_config_hash`` attribute that
                # nothing ever defined, so every manifest said None.
                "config_hash": _compat.config_hash(self.config),
                "engine_mix": _compat.engine_mix(rows),
                # Git commit + ( snapshot — the previous ``run_output.json``
                # carried these via the ProvenanceRecord but the
                # manifest didn't, so a 5-paper batch run looked
                # identical in the manifest regardless of which
                # commit produced it. Pulled here from
                # ``build_provenance`` so the manifest is
                # self-describing for audit purposes.
                "git_commit": getattr(self, "_git_commit", None),
                "git_dirty": getattr(self, "_git_dirty", None),
                # 2026-12-20 (D): self-describing provenance — package
                # version, interpreter, prompt registry, OCR/LLM settings
                # and determinism knobs. Never records credentials.
                "rlpe_version": _rlpe_version,
                "python_version": _platform.python_version(),
                "prompt_registry_version": _compat.get_prompt_registry_version(),
                "ocr_backend": getattr(self.config, "ocr_backend", None),
                "ocr_lang": self.config.extra.get("ocr_lang"),
                "llm_backend": self.config.extra.get("llm_backend"),
                "llm_model": self.config.extra.get("llm_model"),
                "llm_max_output_tokens": self.config.extra.get("llm_max_output_tokens"),
                "deterministic": self.config.extra.get("deterministic"),
                "deterministic_seed": self.config.extra.get("deterministic_seed"),
            }
            # 2026-09-12 (data inventory): count EVERY output dimension,
            # not just matches rows — a run whose matches.jsonl is thin
            # may still have produced taxa / geology contexts /
            # localities / paleo coordinates / knowledge-graph edges /
            # range charts. Previously "how much data did I get" could
            # only be answered by opening run_output.json and counting
            # by hand.
            try:
                # 2026-12-19 (P2): the streaming writer returns the same
                # counts, so the manifest no longer needs the document.
                _inv = locals().get("_run_output_inventory")
                if not isinstance(_inv, dict):
                    _inv = {"matches_rows": len(rows)}
                _manifest["data_inventory"] = _inv
                # 2026-09-14 (ruff F821): this used to call cli.py's
                # ``_flush_print`` without importing it — a latent
                # NameError silently eaten by the except below.
                _compat.logger.info(
                    "data_inventory: " + ", ".join(f"{k}={v}" for k, v in _inv.items() if v)
                )
            except Exception:
                _compat.logger.debug("data_inventory build failed", exc_info=True)
            _compat.sys.modules[_compat.__name__].__dict__["_safe_write_json"](
                manifest_path.parent / "manifest.json", _manifest
            )
        except Exception:
            _compat.logger.exception("Failed to write manifest.json; run_output.json is unaffected")
        self._emit_progress(total, total, f"Done — {len(rows)} matches")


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
                self.semantic_engine = None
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


    def __enter__(self) -> RadiolarianPipeline:
        return self


    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
