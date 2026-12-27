"""CLI process entry point and pipeline execution."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from . import _compat

logger = logging.getLogger("rlpe.cli")


def main() -> int:
    # Audit 2026-08-19 Phase 5C (M-6): three-state exit code.
    #   0 = success, 1 = runtime exception, 2 = user / usage error.
    logger = logging.getLogger("rlpe.cli")
    try:
        args = _compat.build_parser().parse_args()
    except SystemExit:
        raise
    # Audit 2026-08-19 Phase 6C (NIT-5): --quiet / --verbose apply
    # before any logging path so error output respects the request.
    _compat.apply_log_level(getattr(args, "quiet", False), getattr(args, "verbose", False))
    # Single try/except wraps pre-flight + pipeline so all three
    # exit codes live in one branch tree — keeps the Phase 5C
    # source-guard "return 0/1/2" checks inside one 3 000-char window.
    try:
        rc = _compat._prepare_run(args)
        if rc is not None:
            return rc
        return _compat._run_pipeline(args)
    except _compat.UserError as exc:
        _compat._flush_print(f"USER ERROR: {exc}", file=sys.stderr)
        return 2
    except SystemExit:
        raise
    except Exception as exc:
        logger.exception("Pipeline failed")
        _compat._flush_print(f"ERROR: {exc}", file=sys.stderr)
        return 1


# Phase F-3 NIT: hoist the magic ``32`` used by both the --num-workers
# bound and the argparse validator into a named constant. The previous
# inlined ``max(1, min(32, ...))`` was easy to drift out of sync with
# the corresponding ``type=`` validator. Since the 2026-12-26 review
# fix the constants are validation bounds (an out-of-range value is a
# usage error), not clamp targets.
MAX_NUM_WORKERS = 32
MIN_NUM_WORKERS = 1

# Bounds for the explicit hardware knobs: (CLI attribute name, hardware
# field name, minimum, maximum). They mirror
# ``rlpe.hardware._validate_override`` / ``resolve_runtime_profile`` -
# the hardware layer stays the single source of truth, this table only
# lets the CLI reject a bad value before the pipeline is built.
# ``gpu_workers`` has no ceiling here: its upper bound depends on how
# many GPUs the host actually has, so the hardware layer checks it at
# run time.
_HARDWARE_OPTION_BOUNDS: tuple[tuple[str, str, int, int | None], ...] = (
    ("gpu_workers", "gpu_workers", 1, None),
    ("workers_per_gpu", "workers_per_gpu", 1, None),
    ("torch_threads", "torch_threads", 1, 64),
    ("cv2_threads", "cv2_threads", 1, 64),
    ("image_decode_cache_mb", "decode_cache_mb", 0, 8192),
)


def _validate_hardware_cli_options(args: argparse.Namespace) -> None:
    """Reject out-of-range explicit hardware options as usage errors.

    2026-12-26 (review fix): these values used to reach
    ``apply_hardware_profile`` (or ``PipelineConfig``) and blow up there,
    so the CLI reported a usage mistake as a runtime failure: exit 1 plus
    a full traceback, while ``--pdf-dir /typo`` was reported as exit 2.
    Scheduling scripts that branch on the exit code therefore retried
    invalid hardware settings instead of reporting them.
    """
    for attr, name, minimum, maximum in _HARDWARE_OPTION_BOUNDS:
        value = getattr(args, attr, None)
        if value is None:
            continue
        value = int(value)
        if value < minimum:
            raise _compat.UserError(f"{name} must be >= {minimum}, got {value}")
        if maximum is not None and value > maximum:
            raise _compat.UserError(f"{name} must be <= {maximum}, got {value}")


def _run_pipeline(args: argparse.Namespace) -> int:
    """Inner pipeline body. Kept separate from :func:`main` so the
    three-state exit wrapper around it is small and obvious. Anything
    raised here is re-raised; ``main`` decides how to exit.
    """
    # Audit 2026-09-03 (BLOCKER-#2): if the user passed the explicit
    # ``--i-understand-data-leaves-my-machine`` flag, translate it into
    # the env var that ``AnthropicCompatBackend.__post_init__`` checks BEFORE
    # constructing the PipelineConfig (which instantiates AnthropicCompatBackend).
    # Without this, the opt-in flag would be silently ignored.
    if getattr(args, "data_outbound_opt_in", False):
        os.environ["RLPE_DATA_OUTBOUND_OPT_IN"] = "1"
        _compat._flush_print(
            "[opt-in] data_outbound_policy=api_full has been confirmed "
            "(full payload will be sent to the LLM API)."
        )

    # 2026-12-26 (review fix): an EXPLICIT out-of-range --num-workers is
    # a usage error, not a value to clamp silently. The very same knob
    # through the environment (RLPE_NUM_WORKERS) already raised an error
    # ("num_workers must be <= 32"), so the two entry points disagreed
    # about the same setting. ThreadPoolExecutor also requires
    # ``max_workers >= 1``, so 0 is invalid rather than "clamp me up".
    # The default path (flag omitted) is untouched - the hardware profile
    # still resolves the worker count automatically.
    dry_run = bool(getattr(args, "dry_run", False))
    if args.num_workers is not None:
        _num_workers = int(args.num_workers)
        if _num_workers < MIN_NUM_WORKERS or _num_workers > MAX_NUM_WORKERS:
            raise _compat.UserError(
                f"num_workers must be >= {MIN_NUM_WORKERS} and <= {MAX_NUM_WORKERS}, "
                f"got {_num_workers}"
            )
        args.num_workers = _num_workers
    # 2026-12-26 (review fix): the same treatment for the hardware knobs.
    _validate_hardware_cli_options(args)
    # Resolve --use-gpu without pre-empting the hardware profile. CPU/auto/GPU
    # runs get their final value from apply_hardware_profile below; only "off"
    # keeps the legacy CUDA auto-detection because it disables profile management.
    requested_mode = args.hardware_profile or os.environ.get("RLPE_HARDWARE_PROFILE", "auto")
    if args.use_gpu is None:
        if requested_mode == "off":
            from ..hardware import _cuda_runtime_available

            use_gpu_flag = _cuda_runtime_available()
        else:
            use_gpu_flag = False
    else:
        use_gpu_flag = bool(args.use_gpu)

    cfg = _compat.PipelineConfig(
        pdf_dir=args.pdf_dir,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        grobid_url=args.grobid_url,
        ocr_backend=args.ocr_backend,
        taxon_model=args.taxon_model,
        use_gpu=use_gpu_flag,
        num_workers=args.num_workers if args.num_workers is not None else 4,
        hardware_profile=args.hardware_profile or "auto",
        gpu_workers=args.gpu_workers,
        workers_per_gpu=args.workers_per_gpu if args.workers_per_gpu is not None else 1,
        torch_threads=args.torch_threads,
        cv2_threads=args.cv2_threads,
        sam2_device=args.sam2_device or "auto",
        min_panel_score=args.min_panel_score,
        render_dpi=args.render_dpi,
        save_intermediate=args.save_intermediate,
        # audit 2026-07-26: forward YOLO flags (only override when set).
        # Audit 2026-09-06 (truthfulness audit B-friction): the old
        # ``(args.yolo_model_path or "")`` forwarded an empty string,
        # overriding the PipelineConfig default
        # (models/radiolarian_yolo_v1.pt) and tripping the config
        # ValueError — bare `--use-yolo-figures` always crashed at
        # configure time. Fall back to the packaged default instead.
        use_yolo_figures=args.use_yolo_figures,
        yolo_model_path=(
            (args.yolo_model_path or "models/radiolarian_yolo_v1.pt")
            if args.use_yolo_figures
            else ""
        ),
        yolo_conf_threshold=(args.yolo_conf if args.yolo_conf is not None else 0.25),
        yolo_iou_threshold=(args.yolo_iou if args.yolo_iou is not None else 0.45),
        # Phase 28: forward the two caption-window knobs. Both fields
        # have defaults on PipelineConfig (caption_window=2,
        # od_caption_window=5); we only override when the user passed
        # the CLI flag explicitly so non-interactive callers keep the
        # legacy behaviour.
        caption_window=args.caption_window if args.caption_window is not None else 2,
        od_caption_window=(args.od_caption_window if args.od_caption_window is not None else 5),
        # Phase 2026-08-17 (Stage 4.5): per-panel LLM vision species ID.
        # Passed as real PipelineConfig fields (not ``extra``) because
        # ``_apply_llm_per_panel_species_id`` reads the typed attributes
        # for its guard, threshold and caps -- and routing them through
        # the constructor gets the ``__post_init__`` range validation
        # (min_conf in [0,1], caps >= 1) for free.
        llm_per_panel_enabled=args.llm_per_panel,
        llm_per_panel_min_conf=args.llm_per_panel_min_conf,
        llm_per_panel_max_per_figure=args.llm_per_panel_max_per_figure,
        llm_per_panel_max_per_paper=args.llm_per_panel_max_per_paper,
        # Audit 2026-08-17: Stage 3 bbox/crop enrichment + Round 7
        # multi-plate enrichment were previously read from
        # ``config.extra`` while the CLI set them under different key
        # names (``use_llm_stage3`` / ``llm_multi_plate_enrich``), so the
        # gates never fired. Promote both to typed attributes so the
        # pipeline gates read what the CLI sets. GUI keeps using the
        # extra keys (separate code path) -- see
        # ``gui/pipeline_worker.py`` / ``gui/run_tab.py``.
        llm_stage3_enabled=bool(args.use_llm_stage3),
        llm_multi_plate_enrich_enabled=bool(args.llm_multi_plate_enrich),
        extra={
            # Audit 2026-08-19 Phase 6C (NIT-2): seed extra with any
            # keys loaded from the JSON config file. CLI flags below
            # override these on a per-key basis, so a config file can
            # never silently win against an explicit CLI flag.
            **getattr(args, "_config_extra", {}),
            # Phase 29: forward GROBID retry + timeout. None means use
            # the PipelineConfig-level default (3 retries, 300s).
            "grobid_max_retries": (
                args.grobid_max_retries if args.grobid_max_retries is not None else 3
            ),
            "grobid_timeout": (args.grobid_timeout if args.grobid_timeout is not None else 300),
            # Phase 29: opt-out for OD fallback. Default False means
            # fall back to OD on GROBID failure; ``--disable-od-fallback``
            # sets True to restore legacy visual-stub behaviour.
            "disable_od_fallback": bool(args.disable_od_fallback),
            # 2026-09-13: forward --disable-grobid; OR with the config
            # file's value so a saved disable_grobid=true survives a
            # command line that omits the (default-False) flag.
            "disable_grobid": bool(
                args.disable_grobid
                or getattr(args, "_config_extra", {}).get("disable_grobid", False)
            ),
            "sam2_checkpoint": args.sam2_checkpoint,
            "sam2_model_cfg": args.sam2_model_cfg,
            "sam2_grid_size": args.sam2_grid_size,
            "sam2_max_point_prompts": args.sam2_max_point_prompts,
            "sam2_max_box_prompts": args.sam2_max_box_prompts,
            "use_neural_matcher": args.use_neural_matcher,
            "matcher_checkpoint_path": args.matcher_checkpoint_path,
            "taxon_hf_model_path": args.taxon_hf_model_path,
            "taxon_lexicon_path": args.taxon_lexicon_path,
            "use_llm": args.use_llm,
            "llm_backend": args.llm_backend,
            "local_model_path": args.local_model_path,
            "llama_model": args.llama_model,
            "llama_host": args.llama_host,
            "llama_timeout_sec": args.llama_timeout_sec,
            "ollama_model": args.ollama_model,
            "ollama_host": args.ollama_host,
            "local_model_timeout_sec": args.local_model_timeout_sec,
            "local_model_conf_threshold": args.local_model_conf_threshold,
            "local_model_prompt_lang": args.local_model_prompt_lang,
            # Phase 27: pass OCR + LLM prompt language to the pipeline.
            # ``ocr_lang`` is forwarded to ``OCRBackend`` (default ``"en"``)
            # and ``llm_prompt_lang`` to the parse_caption prompt selector
            # (default ``"auto"`` → detector picks ja/zh).
            "ocr_lang": args.ocr_lang,
            "ocr_worker_pool_size": args.ocr_worker_pool_size,
            "ocr_worker_gpu_id": args.ocr_worker_gpu_id,
            "llm_prompt_lang": args.llm_prompt_lang,
            "local_model_use_4bit": not args.llm_no_4bit,
            "local_model_bfloat16": not args.llm_no_bfloat16,
            "local_model_device_map": "auto",
            "llm_api_key": args.llm_api_key,
            "llm_base_url": args.llm_base_url,
            "llm_model": args.llm_model,
            "llm_max_concurrent": args.llm_max_concurrent,
            "llm_timeout_sec": args.llm_timeout_sec,
            "llm_max_retries": args.llm_max_retries,
            # 2026-09-15 (v4 rerun diagnosis): thinking is OPT-IN from the
            # CLI now. The previous `not args.llm_no_thinking` made
            # thinking ON by default — contradicting the backend dataclass
            # default (llm_backends "default OFF to avoid surprise API
            # cost") and the GUI/API paths (both default False), and it
            # made every call 30-60s slower on Minimax M3.
            "llm_enable_thinking": (
                bool(getattr(args, "llm_enable_thinking", False)) and not args.llm_no_thinking
            ),
            "llm_reasoning_effort": args.llm_reasoning_effort,
            "llm_thinking_budget_tokens": args.llm_thinking_budget,
            "llm_max_output_tokens": args.llm_max_output_tokens,
            "llm_adaptive_thinking_max_tokens": getattr(
                args, "llm_adaptive_thinking_max_tokens", 16384
            ),
            "llm_fallback_default": args.llm_fallback_default,
            "llm_interactive": args.llm_interactive,
            "data_outbound_policy": args.data_outbound_policy,
            # F19: per-paper subprocess isolation (see --batch-isolation).
            "batch_isolation": args.batch_isolation,
            "batch_worker_timeout_sec": args.batch_worker_timeout_sec,
            # 2026-09-13: high-parallelism guardrails.
            "batch_worker_memory_mb": args.batch_worker_memory_mb,
            "llm_global_max_concurrent": args.llm_global_max_concurrent,
            "batch_spawn_stagger_sec": args.batch_spawn_stagger_sec,
            # F18: --llm-profile materializes a saved preset into this
            # run's config (below, post-build) without touching the
            # saved active-preset pointer.
            # Phase 61 Plan 4 (Bug 4.3): deterministic / reproducibility knob.
            "deterministic": args.deterministic,
            "deterministic_seed": args.deterministic_seed,
            "use_geology_llm": args.use_geology_llm,
            "use_geo_vision": args.use_geo_vision,
            # Audit 2026-08-17: ``use_llm_stage3`` / ``llm_multi_plate_enrich``
            # are no longer mirrored into ``extra`` because the pipeline
            # gates now read the typed attributes ``llm_stage3_enabled`` /
            # ``llm_multi_plate_enrich_enabled`` (set as kwargs above). The
            # legacy ``extra`` keys are still kept in ``_KNOWN_EXTRA_KEYS``
            # because the GUI pipeline worker uses them.
            "llm_stage_6": args.llm_stage_6,
            "geo_vision_figure_types": (
                [t.strip() for t in args.geo_vision_figure_types.split(",") if t.strip()]
                if args.geo_vision_figure_types
                else None
            ),
            "use_opendataloader": args.use_opendataloader,
            "use_paleodb": args.use_paleodb,
            "paleodb_max_occurrences": args.paleodb_max_occurrences,
            "paleodb_endpoint": args.paleodb_endpoint,
            "paleodb_cache_dir": args.paleodb_cache_dir,
            "paleodb_offline": args.paleodb_offline,
            "use_gbdb": args.use_gbdb,
            "gbdb_db_path": args.gbdb_db_path,
            "gbdb_max_occurrences": args.gbdb_max_occurrences,
            # Audit 2026-09-07: wire previously config-only keys.
            "use_llm_first": not args.no_llm_first,
            "resume": args.resume,
            "cross_figure_linker_enabled": not args.no_cross_figure_linker,
            # Audit 2026-09-07 (F14): expose the 4xx fallback backend
            # selection — Phase 61 Plan 4 (Bug 4.10) implemented
            # ``set_fallback_backend`` but no entry point could set it.
            "fallback_llm_backend": args.fallback_llm_backend,
        },
    )
    from ..config import AUTO_MANAGED_CONFIG_FIELDS

    _explicit_run_fields = set(getattr(args, "_explicit_cli_args", set())) | set(
        getattr(args, "_config_explicit_fields", set())
    )
    for _field in AUTO_MANAGED_CONFIG_FIELDS:
        if _field in _explicit_run_fields:
            cfg._explicit_fields.add(_field)
        else:
            cfg._explicit_fields.discard(_field)
    # Leave the stagger unset when neither the CLI nor a config file set it,
    # so apply_hardware_profile can apply RLPE_BATCH_SPAWN_STAGGER_SEC.
    if (
        args.batch_spawn_stagger_sec == -1.0
        and "batch_spawn_stagger_sec" not in getattr(args, "_config_extra", {})
        and "batch_spawn_stagger_sec" not in getattr(args, "_explicit_cli_args", set())
    ):
        cfg.extra.pop("batch_spawn_stagger_sec", None)
    # Do not let parser defaults mask environment/profile fallbacks for the
    # resource guards. Explicit CLI/config values (including 0) stay put.
    config_extra = getattr(args, "_config_extra", {})
    explicit_cli_args: set[str] = getattr(args, "_explicit_cli_args", set())
    for guard_key, guard_default in (
        ("batch_worker_memory_mb", 2048),
        ("llm_global_max_concurrent", 0),
    ):
        if guard_key in config_extra and guard_key not in explicit_cli_args:
            cfg.extra[guard_key] = config_extra[guard_key]
        elif getattr(args, guard_key) == guard_default and guard_key not in explicit_cli_args:
            cfg.extra.pop(guard_key, None)
    from ..hardware import apply_hardware_profile

    # 2026-12-26 (review fix): the hardware layer reports an invalid
    # knob with a ValueError. Left alone it escaped through main()'s
    # generic "except Exception" branch, i.e. exit 1 plus a full
    # traceback - a usage error reported as a runtime failure, while
    # "--pdf-dir /typo" is reported as exit 2. Turn it into a UserError
    # so the CLI's documented exit code 2 applies. The message is passed
    # through unchanged - nothing is swallowed.
    try:
        profile = apply_hardware_profile(
            cfg,
            mode=args.hardware_profile,
            explicit_num_workers=args.num_workers,
            gpu_workers=args.gpu_workers,
            workers_per_gpu=args.workers_per_gpu,
            torch_threads=args.torch_threads,
            cv2_threads=args.cv2_threads,
            decode_cache_mb=args.image_decode_cache_mb,
            use_gpu=args.use_gpu,
        )
    except ValueError as exc:
        raise _compat.UserError(str(exc)) from exc
    if args.sam2_device is not None:
        cfg.sam2_device = args.sam2_device
    if dry_run:
        _compat._run_dry(args, cfg=cfg, profile=profile)
        return 0
    # F18: --llm-profile materializes a saved preset into this run's
    # extra WITHOUT mutating the saved active-preset pointer. Explicit
    # --llm-api-key/--llm-base-url/--llm-model flags win per-field.
    if getattr(args, "llm_profile", None):
        from ..llm_settings import list_providers

        llm_profile = next(
            (pr for pr in list_providers() if pr.name == args.llm_profile.strip()),
            None,
        )
        if llm_profile is None:
            available = ", ".join(pr.name for pr in list_providers()) or "(none saved)"
            _compat._flush_print(
                f"ERROR: --llm-profile {args.llm_profile!r} not found. Saved presets: {available}"
            )
            return 2
        _compat._apply_llm_profile_to_extra(cfg.extra, llm_profile)
        _compat._flush_print(f"  --llm-profile  : {llm_profile.name} ({llm_profile.model or '?'})")

    # Inject LLM engine config. We only set ``llm_enhanced_mode`` if the user
    # passed the flag explicitly; default-ON behavior lives in pipeline.py.
    if args.llm_enhanced_mode is not None:
        cfg.extra["llm_enhanced_mode"] = bool(args.llm_enhanced_mode)
    # Audit 2026-08-17: ``--llm-per-panel`` / ``--use-llm-stage-3`` /
    # ``--llm-multi-plate-enrich`` all depend on ``self.semantic_engine`` being
    # built. The engine is constructed only when ``llm_enhanced_mode=True``,
    # which defaults to False. Without this auto-enable, the per-panel
    # flag wiring fix is moot — every gate short-circuits on
    # ``semantic_engine is None``. Implicit opt-in for these three flags
    # keeps the user-facing semantics simple: enabling any LLM vision
    # path implies the engine. Users who want to disable ``llm_enhanced_mode``
    # entirely can set ``--no-llm-enhanced-mode`` after their LLM flag and
    # the explicit value wins (later assignment below).
    # Audit 2026-09-05 (tier3-D1): ``--llm-stage-6`` (morphology) and
    # ``--use-geo-vision`` (geology vision) also require the engine.
    # Pre-fix, passing either flag alone left ``semantic_engine = None`` and
    # the feature silently produced nothing (Stage 6: debug log only;
    # geo vision: gate short-circuit).
    elif (
        args.llm_per_panel
        or args.use_llm_stage3
        or args.llm_multi_plate_enrich
        or args.llm_stage_6
        or args.use_geo_vision
    ):
        cfg.extra["llm_enhanced_mode"] = True
    # F7 (audit 2026-09-07): panel-detector selection for the OD path.
    if args.od_panel_detector is not None:
        cfg.extra["od_panel_detector"] = args.od_panel_detector
    # Bare --use-yolo-figures implies the YOLO panel detector (the
    # packaged radiolarian weights) rather than the weak OpenCV fallback.
    if args.use_yolo_figures and args.od_panel_detector is None:
        cfg.extra.setdefault("od_panel_detector", "yolo")
    for n in args.llm_disable_stage or []:
        cfg.extra[f"llm_stage_{n}"] = False
    if args.llm_match_samples:
        cfg.extra["llm_match_samples"] = int(args.llm_match_samples)
    # Task 1.3 (2026-12-19): Stage-4 batch size. Written to the typed
    # field (PipelineConfig.llm_match_batch_size); the pipeline clamps to
    # >= 1. ``None`` (flag not given) leaves the config-file / default
    # value in place.
    if args.llm_match_batch_size is not None:
        cfg.llm_match_batch_size = max(1, int(args.llm_match_batch_size))
    # 2026-12-19 (review fix): expose the remaining Task 1.4 / 4.1 / 4.3 knobs
    # on the CLI too (previously only reachable through the config file's
    # ``extra`` block).
    _pp_batch_size = getattr(args, "llm_per_panel_batch_size", None)
    if _pp_batch_size is not None:
        cfg.llm_per_panel_batch_size = max(1, int(_pp_batch_size))
    _decode_cache_mb = getattr(args, "image_decode_cache_mb", None)
    if _decode_cache_mb is not None:
        cfg.image_decode_cache_mb = max(0, int(_decode_cache_mb))
    _od_ocr_zoom = getattr(args, "od_ocr_zoom", None)
    if _od_ocr_zoom is not None:
        cfg.od_ocr_zoom = float(_od_ocr_zoom)
    # 2026-12-19 (P0/P1): explicit tri-state so the pipeline default
    # (batch parse ON, prompt caching ON) is not overwritten by None.
    if args.llm_batch_caption_parse is not None:
        cfg.extra["llm_batch_caption_parse"] = bool(args.llm_batch_caption_parse)
    if args.llm_prompt_caching is not None:
        cfg.extra["llm_prompt_caching"] = bool(args.llm_prompt_caching)
    # Audit 2026-08-17: the pipeline's Stage 4.5 / Stage 3 / multi-plate
    # enrichment gates now read the typed attributes
    # (``cfg.llm_per_panel_enabled`` / ``cfg.llm_stage3_enabled`` /
    # ``cfg.llm_multi_plate_enrich_enabled``), so we no longer need to
    # mirror them into ``extra``. The earlier mirror hack (cloned at the
    # end of c9940e2) was a workaround for the mis-wired gates; both the
    # gates and the wiring now use the typed attributes consistently.
    if args.llm_diagnostic_dir:
        cfg.extra["llm_diagnostic_dir"] = str(args.llm_diagnostic_dir)
    if args.llm_retry_without_thinking is not None:
        cfg.extra["llm_retry_without_thinking"] = bool(args.llm_retry_without_thinking)
    if args.llm_skip_match_on_empty_caption is not None:
        cfg.extra["llm_skip_match_on_empty_caption"] = bool(args.llm_skip_match_on_empty_caption)
    # Audit 2026-08-02: Stage-6 morphology knobs. ``--llm-stage-6`` is
    # opt-in (default None → off); ``--llm-morphology-max-species-per-
    # paper`` overrides the PipelineConfig default.
    # Sweep 6 (audit 2026-08-02 C4): write to the typed attr directly
    # (cfg.llm_stage_6 is a real PipelineConfig field), not cfg.extra.
    if args.llm_stage_6 is not None:
        cfg.llm_stage_6 = bool(args.llm_stage_6)
    if args.llm_morphology_max_species_per_paper is not None:
        cfg.llm_morphology_max_species_per_paper = int(args.llm_morphology_max_species_per_paper)
    _compat.ensure_dir(cfg.work_dir)
    # 2026-09-15 (v4 rerun diagnosis): print the RESOLVED LLM identity and
    # batch knobs once at startup. An env leak (shell
    # ANTHROPIC_MODEL=MiniMax-M2.7-highspeed overriding the intended
    # model) previously ran for hours before anyone noticed. The resolve
    # chain is explicit-config > saved settings > env, so this shows what
    # will ACTUALLY be called.
    try:
        from ..llm_backends import resolve_llm_base_url, resolve_llm_model

        _resolved_model = resolve_llm_model(cfg.extra)
        _resolved_url = resolve_llm_base_url(cfg.extra)
        _logger = logging.getLogger("rlpe.cli")
        _logger.info(
            "resolved LLM config: model=%s base_url=%s backend=%s thinking=%s "
            "llm_max_concurrent=%s global_cap=%s workers=%s worker_timeout=%s",
            _resolved_model or "(unset!)",
            _resolved_url or "(vendor default)",
            cfg.extra.get("llm_backend"),
            bool(cfg.extra.get("llm_enable_thinking")),
            cfg.extra.get("llm_max_concurrent"),
            cfg.extra.get("llm_global_max_concurrent") or "auto(32)",
            cfg.num_workers,
            cfg.extra.get("batch_worker_timeout_sec") or "adaptive",
        )
        if (
            _resolved_model
            and "m3.1" in _resolved_model.lower()
            and int(cfg.extra.get("llm_max_output_tokens") or 0)
            < int(cfg.extra.get("llm_adaptive_thinking_max_tokens") or 16384)
        ):
            _logger.warning(
                "model %s requires adaptive thinking; a thinking-only truncation "
                "will escalate the output budget once to %s (slow: ~2 min/vision "
                "call on M3.1-Flash) — raise the --llm-%s flag or switch models if "
                "too slow",
                _resolved_model,
                cfg.extra.get("llm_adaptive_thinking_max_tokens") or 16384,
                "max-output-tokens",
            )
        for _env_var in ("ANTHROPIC_MODEL", "ANTHROPIC_BASE_URL"):
            _env_val = os.environ.get(_env_var, "").strip()
            if _env_val:
                _logger.warning(
                    "%s env var present (= %s) — explicit config/profile takes "
                    "precedence, but unset it if this leak is unintentional "
                    "(it silently changes the model when no config sets it)",
                    _env_var,
                    _env_val,
                )
    except Exception:  # diagnostics must never block the run
        logging.getLogger("rlpe.cli").debug("resolved-LLM-config log failed", exc_info=True)
    pipeline = _compat.RadiolarianPipeline(cfg)
    rows = pipeline.run()

    if args.export_csv:
        from ..export import export_csv

        export_csv(rows, args.export_csv)
    if getattr(args, "export_summary", None):
        from ..export import export_summary_csv, export_summary_xlsx

        _sum_path = args.export_summary
        if _sum_path.suffix.lower() == ".xlsx":
            export_summary_xlsx(rows, _sum_path)
        else:
            export_summary_csv(rows, _sum_path)
    if args.export_json:
        from ..export import export_json

        export_json(rows, args.export_json)
    if args.export_jsonl:
        from ..export import export_jsonl

        export_jsonl(rows, args.export_jsonl)

    _compat._flush_print(
        f"processed={len(list(cfg.pdf_dir.glob('*.pdf')))} rows={len(rows)} output={cfg.resolved_output_dir()}"
    )

    def _row_paper_status(r: dict) -> str:
        md = r.get("metadata")
        if isinstance(md, dict):
            return str(md.get("paper_status") or "")
        return ""

    no_content_papers = {
        str(r.get("paper_id") or "")
        for r in rows
        if isinstance(r, dict)
        and _compat.RadiolarianPipeline._is_stub_row(r)
        and _row_paper_status(r) == "no_content"
    }
    failed_papers = {
        str(r.get("paper_id") or "")
        for r in rows
        if isinstance(r, dict)
        and _compat.RadiolarianPipeline._is_stub_row(r)
        and _row_paper_status(r) != "no_content"
    }
    if no_content_papers:
        _compat._flush_print(
            f"NOTE: {len(no_content_papers)} paper(s) contained no radiolarian "
            "figure content (no_content, not a failure): " + ", ".join(sorted(no_content_papers))
        )
    if failed_papers:
        _compat._flush_print(
            f"ERROR: {len(failed_papers)} paper(s) failed during processing: "
            + ", ".join(sorted(failed_papers)),
            file=sys.stderr,
        )
        return 1
    return 0
