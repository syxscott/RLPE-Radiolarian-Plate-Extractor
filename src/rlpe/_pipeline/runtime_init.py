from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from ..config import PipelineConfig
from . import _compat
from .services import PipelineServices

if TYPE_CHECKING:
    pass


def _parse_thread_count(raw: object) -> int | None:
    """Best-effort integer parse for a configured thread count.

    Returns None when the value cannot be read as an integer so the caller
    can treat the setting as "not configured" instead of raising during
    pipeline init (extra is user-writable JSON).
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _resolve_torch_threads(extra: dict) -> tuple[int, str]:
    """Resolve the effective torch intra-op thread count.

    Returns (count, source) where count is the number of threads to apply
    (0 means "unlimited") and source names where the value came from:
    "resolved" for an explicitly configured torch_threads value,
    "legacy clamp fallback" for the legacy clamp_torch_threads knob.
    """
    raw = extra.get("torch_threads")
    if raw is not None:
        parsed = _parse_thread_count(raw)
        if parsed is not None:
            if parsed < 0:
                _compat.logger.warning(
                    "Invalid torch_threads value %r: expected a non-negative integer; "
                    "treating it as 0 (unlimited)",
                    raw,
                )
                return 0, "resolved"
            return parsed, "resolved"
        _compat.logger.warning(
            "Invalid torch_threads value %r: expected an integer; ignoring the setting",
            raw,
        )
    # No usable explicit value: the legacy clamp knob decides.
    clamp = extra.get("clamp_torch_threads", True)
    if clamp is True:
        return 1, "legacy clamp fallback"
    if not clamp:
        return 0, "legacy clamp fallback"
    parsed = _parse_thread_count(clamp)
    if parsed is None or parsed < 0:
        _compat.logger.warning(
            "Invalid clamp_torch_threads value %r: expected an integer; "
            "falling back to the default clamp of 1 thread",
            clamp,
        )
        return 1, "legacy clamp fallback"
    return parsed, "legacy clamp fallback"


def _resolve_cv2_threads(extra: dict) -> int | None:
    """Resolve the configured OpenCV thread limit.

    Returns None when no usable limit is configured (OpenCV is left
    untouched). An invalid value is reported and treated as "not
    configured"; the stale key is dropped so no later consumer sees it.
    """
    raw = extra.get("cv2_threads")
    if raw is None:
        return None
    parsed = _parse_thread_count(raw)
    if parsed is None:
        _compat.logger.warning(
            "Invalid cv2_threads value %r: expected an integer; ignoring the setting",
            raw,
        )
        extra.pop("cv2_threads", None)
        return None
    if parsed < 0:
        _compat.logger.warning(
            "Invalid cv2_threads value %r: expected a non-negative integer; "
            "treating it as 0 (unlimited)",
            raw,
        )
        return 0
    return parsed


class RuntimeInitMixin:
    if TYPE_CHECKING:
        _services: Any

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
        # Resolved hardware profiles may set explicit torch/OpenCV thread
        # counts. Keep the legacy torch clamp as a fallback only when
        # torch_threads is absent; leave OpenCV unchanged unless cv2_threads
        # is explicitly resolved.
        # 2026-12-26 (review fix): resolve the thread limits defensively and
        # PUBLISH the effective torch count back into config.extra. The
        # subprocess batch workers read extra["torch_threads"]
        # (batch._build_worker_env) to set OMP/MKL/OPENBLAS_NUM_THREADS and
        # fell back to 1 thread whenever the key was absent - so a parent
        # running with N threads spawned single-threaded workers. A
        # published count of 0 means "unlimited".
        torch_threads, torch_source = _resolve_torch_threads(self.config.extra)
        cv2_threads = _resolve_cv2_threads(self.config.extra)
        self.config.extra["torch_threads"] = torch_threads
        if cv2_threads is not None:
            self.config.extra["cv2_threads"] = cv2_threads
        if torch_threads > 0:
            try:
                import torch

                torch.set_num_threads(torch_threads)
            except Exception as exc:
                _compat.logger.warning("Torch thread limit not applied: %s", exc)
            else:
                _compat.logger.info(
                    "torch intra-op threads set to %d (source: %s)",
                    torch_threads,
                    torch_source,
                )
        else:
            _compat.logger.info(
                "torch intra-op threads unlimited (count=%d, source: %s)",
                torch_threads,
                torch_source,
            )
        if cv2_threads is not None and cv2_threads > 0:
            try:
                import cv2
            except Exception as exc:
                _compat.logger.warning("OpenCV thread limit not applied: %s", exc)
            else:
                try:
                    cv2.setNumThreads(cv2_threads)
                except Exception as exc:
                    _compat.logger.warning("OpenCV thread limit not applied: %s", exc)
                else:
                    _compat.logger.info("OpenCV intra-op threads set to %d", cv2_threads)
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
            worker_pool_size=int(config.extra.get("ocr_worker_pool_size", 2)),
            worker_gpu_id=int(config.extra.get("ocr_worker_gpu_id", 0)),
        )
        self.taxon = _compat.TaxonRecognizer(
            model=config.taxon_model,
            hf_model_path=config.extra.get("taxon_hf_model_path"),
            lexicon_path=config.extra.get("taxon_lexicon_path"),
        )
        self.segmenter = _compat.PanelSegmenter(
            config=_compat.SegmentationConfig(
                score_threshold=config.min_panel_score,
                sam2_device=config.sam2_device,
                grid_size=int(config.extra.get("sam2_grid_size", 6)),
                max_point_prompts=int(config.extra.get("sam2_max_point_prompts", 48)),
                max_box_prompts=int(config.extra.get("sam2_max_box_prompts", 24)),
            ),
            checkpoint=config.extra.get("sam2_checkpoint"),
            model_cfg=config.extra.get("sam2_model_cfg"),
        )
        self._services().od_extractor = None
        self._od_lock = _compat.threading.Lock()
        self._services().llm_runtime = None
        # SemanticEngine: 5-stage semantic engine. Initialized only when LLM backend
        # is available AND the user explicitly opts in via
        # ``llm_enhanced_mode = True`` (Round 16 audit: was asymmetric — ON
        # by default for LLM, opt-in for others; now opt-in for all).
        self._services().semantic_engine = None
        # BLOCKER BL-1 (audit 2026-09-01): must be RLock, not Lock.
        # The local-LLM fallback path acquires _llm_lock inside
        # ``_apply_llm_with_fallback`` *while already holding* the same
        # lock from the outer ``_process_region`` call. A plain ``Lock``
        # deadlocks the worker pool silently (no exception, no log).
        # ``matcher_used`` semantics + the swap-to-fallback branch both
        # pass through this nested acquisition; reverting to Lock here
        # will resurrect the local-LLM deadlock.
        self._llm_lock = _compat.threading.RLock()
        # NOTE: no shared _ocr_lock here. PaddleOCR (the default backend) is
        # thread-safe for concurrent .ocr() calls — the engine serializes its
        # own internal state and per-call locks would just serialize our
        # workers for no benefit. EasyOCR is the exception; for that backend,
        # ``OCRBackend.recognize`` uses its own engine-instance lock. The
        # segmenter (SAM2) and LLM runtimes are NOT concurrent-safe, so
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
        self.llm_fallback_handler = None
        # Secondary LLM runtime used as fallback target (lazy-init on first error)
        self._fallback_llm_runtime = None
        # Round 18 audit: ANTHROPIC_API_KEY is the project's documented
        # .env key (Claude-Code-compatible name). If the user has
        # ANTHROPIC_API_KEY but no explicit llm_api_key, inject the
        # env var into the pipeline config so downstream LLM backend
        # builders can see it. Done here so _try_init_llm (which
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
            _env_key = os.environ.get("ANTHROPIC_API_KEY")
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
        # unbounded). Must run BEFORE _try_init_llm builds the backend.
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
        self._try_init_llm()

    def _try_init_llm(self) -> None:
        # Two distinct initialization paths:
        #   1. Local LLM / llama.cpp / Ollama — requires use_llm=True
        #      or an explicit model_path (legacy behavior).
        #   2. LLM cloud backend — requires ONLY a LLM API key;
        #      does NOT need use_llm=True.  The previous version
        #      incorrectly required use_llm=True for ALL backends,
        #      which meant LLM (the default cloud path) silently
        #      produced zero LLM calls unless the user also passed
        #      --use-llm.
        anthropic_backends = {"anthropic", "minimax", "minimax-m3", "minimax_api", "openai"}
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
            self.config.extra.get("local_model_path")
            or self.config.extra.get("ollama_model")
            or self.config.extra.get("llama_model")
        )
        use_cloud_llm = backend_name in anthropic_backends or (has_llm_key and not has_local_model)
        if not use_cloud_llm and not self.config.extra.get("use_llm", False):
            return
        model_path = self.config.extra.get("local_model_path") or self.config.extra.get(
            "ollama_model"
        )
        if not use_cloud_llm and not model_path and backend_name not in {"ollama"}:
            return
        try:
            # If we detected LLM heuristically (API key present, no
            # local model), make sure the builder sees backend=llm.
            # Otherwise build_llm_backend_from_config defaults to
            # "transformers", which triggers load_local_model →
            # BitsAndBytes import → crash in envs without the
            # transformers stack.
            if use_cloud_llm and backend_name not in anthropic_backends:
                self.config.extra["llm_backend"] = "anthropic"
                backend_name = "anthropic"  # sync local for FallbackHandler gate below
            self._services().llm_runtime = _compat.build_llm_backend_from_config(self.config.extra)
            self._services().llm_runtime.cancel_event = getattr(self, "_cancel_event", None)
            # audit 2026-07-31: wire the configured fallback backend
            # name into the backend so a 4xx error can raise
            # FallbackRecommendedError with the name attached. Without
            # this the fallback feature was dead code (nothing ever
            # called set_fallback_backend).
            fb_name = self.config.extra.get("fallback_llm_backend")
            if fb_name and hasattr(self._services().llm_runtime, "backend"):
                setter = getattr(self._services().llm_runtime.backend, "set_fallback_backend", None)
                if setter is not None:
                    try:
                        setter(fb_name)
                    except Exception:
                        _compat.logger.debug("set_fallback_backend unavailable", exc_info=True)
            # If LLM backend, attach a FallbackHandler. The handler is
            # invoked ONLY from ``_apply_llm_with_fallback``; we intentionally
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
                self.llm_fallback_handler = handler
                # 2026-09-15 (v4 rerun diagnosis): the resolved model /
                # endpoint were never logged, so an env leak
                # (ANTHROPIC_MODEL=MiniMax-M2.7-highspeed overriding the
                # intended model) ran for hours before anyone noticed.
                # Print the resolved identity + call knobs on every init.
                _b = getattr(self._services().llm_runtime, "backend", None)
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
            self._services().llm_runtime = None
            self.config.extra["local_model_init_error"] = str(exc)
            _compat.logger.warning("Local LLM backend init failed: %s", exc)
            # Audit 2026-09-07: surface in run_output.warnings (was a
            # dead letter — written to config.extra but never consumed).
            from ..utils import record_warning

            record_warning(
                "local_model_init_error",
                f"LLM backend init failed: {exc}",
            )
            return

        # Build the LLM semantic engine (5-stage). Round 16 audit: was
        # asymmetric — auto-enabled for LLM backend, opt-in for
        # others. Made symmetric: opt-in for ALL backends via
        # ``llm_enhanced_mode = True`` so no vendor gets a privileged
        # default. Users who previously relied on the LLM auto-
        # enable must set llm_enhanced_mode=True in their config.
        if self._services().llm_runtime is not None:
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
                self._services().semantic_engine = _compat.SemanticEngine(
                    backend=self._services().llm_runtime.backend,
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

        return collect_llm_usage(getattr(self, "llm_runtime", None))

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
