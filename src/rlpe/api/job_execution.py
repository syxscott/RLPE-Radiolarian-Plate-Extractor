from __future__ import annotations

import json
import logging
import os
import threading
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote

from ..utils import ensure_dir
from . import _compat

# ``PipelineConfig`` and ``RadiolarianPipeline`` are resolved through the
# ``_compat`` bridge instead of being imported directly.
#
# ``_run_job`` used to live in ``api/app.py``, where the module-level
# ``PipelineConfig`` binding was the very object the tests patch
# (``monkeypatch.setattr(app_module, "PipelineConfig", FakeConfig)``).
# Moving the job runner into this module while keeping a direct
# ``from ..config import PipelineConfig`` silently broke that contract: the
# facade patch no longer reached the implementation, so the real config
# validated the fake YOLO path and the job died before the test could
# assert on the forwarded kwargs.
#
# The bridge re-reads the facade attribute on every access, so a patch
# applied to ``rlpe.api.app`` is picked up here.

logger = logging.getLogger("rlpe.api")

# Attributes the hardware resolver reads (or writes) on the config
# object. ``_explicit_fields`` is part of the list because
# ``apply_hardware_profile`` discards the auto-managed keys from it at
# the end of the call.
_HARDWARE_PROFILE_FIELDS = (
    "use_gpu",
    "num_workers",
    "image_decode_cache_mb",
    "extra",
    "_explicit_fields",
)


def _supports_hardware_profile(cfg: Any) -> bool:
    """Return True when *cfg* carries everything the hardware resolver needs.

    ``apply_hardware_profile`` reads ``cfg.use_gpu`` / ``cfg.num_workers`` /
    ``cfg.image_decode_cache_mb`` / ``cfg.extra`` and updates
    ``cfg._explicit_fields``. A config object without them (a test double
    patched onto the facade) cannot be resolved, so the caller must skip
    that step instead of letting the job crash.
    """
    return all(hasattr(cfg, name) for name in _HARDWARE_PROFILE_FIELDS)


def _run_job(job_id: str, pdf_path: Path, options: dict[str, Any] | None = None) -> None:
    options = options or {}
    import time as _time

    t_start = _time.time()
    stop_hb = threading.Event()

    def _heartbeat_loop() -> None:
        # Background thread that refreshes elapsed_sec every second so the
        # UI shows "alive" progress even when the pipeline is mid-figure and
        # hasn't called its own progress_cb tick.
        while not stop_hb.is_set():
            try:
                # Hold ``RESULT_LOCK`` so the heartbeat's elapsed write
                # can't race the cancel endpoint's status flip. The
                # write is a single dict key update, so contention
                # stays near-zero.
                with _compat.RESULT_LOCK:
                    if job_id in _compat.RESULT_CACHE:
                        _compat.RESULT_CACHE[job_id]["elapsed_sec"] = int(_time.time() - t_start)
            except Exception:
                pass
            stop_hb.wait(_compat._HEARTBEAT_TICK_SEC)

    # Pre-flight cancel check: if the user hit /jobs/{id}/cancel between
    # the upload's "queued" registration and the moment our worker thread
    # actually started running, the cancel endpoint set status="cancelled".
    # The unconditional "running" flip below would clobber that signal,
    # and the in-pipeline progress callback (which polls status) would
    # never see "cancelled" again. The result: the job would run to
    # completion, then silently transition cancelled → done. Bail out
    # before doing any work. Both the read-check AND the status-flip
    # must happen under RESULT_LOCK so /cancel cannot slip in between
    # them and have its "cancelled" write clobbered by our "running".
    # Sweep 7 (audit 2026-08-02 O5): the heartbeat thread was
    # previously spawned BEFORE this check; a cancelled job wasted a
    # Thread + RESULT_CACHE[jid] reference for the 1s tick before
    # ``stop_hb.set()`` cleaned it up. Spawn AFTER the pre-flight so
    # cancelled-during-queue never starts the thread.
    with _compat.RESULT_LOCK:
        cur = _compat.RESULT_CACHE.get(job_id, {})
        if cur.get("status") == "cancelled":
            return
        if job_id not in _compat.RESULT_CACHE:
            # The /jobs/{id} delete endpoint refuses to drop "queued"
            # entries, but if it ever does (or if a future code path
            # races with us), bail rather than KeyError below.
            return
        # Transition out of "queued" so the UI stops showing the waiting
        # spinner once the worker thread has actually started running.
        _compat.RESULT_CACHE[job_id]["status"] = "running"
    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name=f"rlpe-hb-{job_id[:8]}")
    hb_thread.start()
    try:
        ensure_dir(_compat.APP_ROOT / "static")
        pdf_dir = ensure_dir(_compat.WORK_DIR / job_id / "pdfs")
        moved_path = pdf_dir / pdf_path.name
        # 2026-12-14: one blob per distinct content + a hard link for this
        # job, instead of a private copy. See _store_uploaded_pdf.
        _compat._store_uploaded_pdf(pdf_path, moved_path, job_id)
        with _compat.RESULT_LOCK:
            if job_id in _compat.RESULT_CACHE:
                _compat.RESULT_CACHE[job_id]["progress"] = 20
                _compat.RESULT_CACHE[job_id]["stage"] = "构建配置…"

        # Build extra config, allowing the web client to inject LLM options.
        extra: dict[str, Any] = {"use_llm": False}
        # Audit 2026-10-22: the PBDB endpoint is caller-supplied and
        # the pipeline makes outbound HTTP requests to it
        # (``rlpe.paleodb`` → ``urllib.request.urlopen``). Re-run the
        # SSRF guard here — i.e. immediately BEFORE the value is
        # forwarded into ``extra`` and therefore before the first
        # outbound PBDB request. The ``JobOptions`` validator already
        # checked the URL when the request arrived; re-checking at the
        # point of use keeps the guarantee even if the option reaches
        # the pipeline through a path that bypassed the model
        # validation (same rationale as the ``grobid_url`` re-check
        # further down).
        if options.get("paleodb_endpoint"):
            _compat._validate_outbound_url(
                str(options["paleodb_endpoint"]), what="paleodb_endpoint"
            )
        # NOTE: keep this list in sync with the CLI flags in cli.py
        for key in (
            "llm_backend",
            "llm_api_key",
            "llm_base_url",
            "llm_model",
            "batch_isolation",
            "hardware_profile",
            "gpu_workers",
            "workers_per_gpu",
            "torch_threads",
            "cv2_threads",
            "llm_enable_thinking",
            "llm_thinking_budget_tokens",
            "llm_max_output_tokens",
            "llm_max_concurrent",
            "llm_timeout_sec",
            "llm_max_retries",
            "llm_fallback_default",
            "data_outbound_policy",
            "llm_interactive",
            # Local LLM backends (llamacpp / ollama). The web UI exposes
            # these in the LLM config panel; if the user fills in a custom
            # host, it must reach the pipeline (previously silently dropped).
            "llama_host",
            "llama_model",
            "llama_timeout_sec",
            "ollama_host",
            "ollama_model",
            "local_model_timeout_sec",
            # PDF figure extractor
            "use_opendataloader",
            # LLM 5-stage engine toggles
            "llm_enhanced_mode",
            "llm_stage_1",
            "llm_stage_2",
            "llm_stage_3",
            "llm_stage_4",
            "llm_stage_5",
            "llm_match_samples",
            # Task 1.3 (2026-12-19): Stage-4 batch size — promoted onto
            # the typed PipelineConfig field by __post_init__.
            "llm_match_batch_size",
            "llm_per_panel_batch_size",
            "image_decode_cache_mb",
            "od_ocr_zoom",
            "llm_batch_caption_parse",
            "llm_prompt_caching",
            "llm_diagnostic_dir",
            # Audit 2026-08-02: Stage-6 morphology knobs.
            "llm_stage_6",
            # Paleobiology Database (opt-in)
            "use_paleodb",
            "paleodb_max_occurrences",
            "paleodb_endpoint",
            "paleodb_cache_dir",
            "paleodb_offline",
            # GBDB offline reference index (opt-in; 2026-10-25)
            "use_gbdb",
            "gbdb_db_path",
            "gbdb_max_occurrences",
            # Round 18 multi-modal geology vision
            "use_geo_vision",
            "geo_vision_figure_types",
            # Audit 2026-09-06 (truthfulness audit A2/A3): these two
            # JobOptions fields were collected by the web form and read
            # by the pipeline from ``config.extra`` — but were missing
            # from this forwarding list, so the web path silently
            # dropped them (the CLI forwards both). local_model_conf_threshold
            # is read at pipeline.py:6949; llm_prompt_lang at
            # pipeline.py:5708/6106.
            "local_model_conf_threshold",
            "llm_prompt_lang",
            # 2026-12-13: declared on JobOptions and read from
            # config.extra by the pipeline, but missing from this
            # forwarding list, so API callers silently lost them.
            "grobid_max_retries",
            "grobid_timeout",
            "disable_od_fallback",
            # Audit 2026-09-06 (B11): deterministic decode parity.
            "deterministic",
            "deterministic_seed",
        ):
            if key in options and options[key] is not None:
                extra[key] = options[key]
        # Re-check at the point of use as well as in JobOptions: this path
        # may be reached by callers that bypassed Pydantic validation.
        if options.get("paleodb_cache_dir"):
            extra["paleodb_cache_dir"] = _compat._safe_paleodb_cache_dir(
                str(options["paleodb_cache_dir"])
            )
        if options.get("use_llm"):
            extra["use_llm"] = True
        # Audit 2026-09-05 (tier3-D2): mirror the CLI's implicit
        # llm_enhanced_mode opt-in (cli.py). ``use_geo_vision`` defaults
        # to True in JobOptions while ``llm_enhanced_mode`` defaults to
        # None — which ``model_dump(exclude_none=True)`` drops before
        # it reaches this dict — so the pipeline never received
        # llm_enhanced_mode and never built the LLM engine: geo vision
        # and Stage-6 morphology silently no-op'd on every default web
        # job despite the "Default ON" field default. An explicit
        # ``llm_enhanced_mode=False`` from the client still wins.
        if options.get("use_geo_vision") or options.get("llm_stage_6"):
            extra.setdefault("llm_enhanced_mode", True)
        # For web mode, we never block on stdin; default to non-interactive.
        extra.setdefault("llm_interactive", False)

        # Auto-detect GPU; user can override via options.use_gpu
        try:
            import torch

            default_use_gpu = bool(torch.cuda.is_available())
        except ImportError:
            default_use_gpu = False
        use_gpu_flag = bool(options.get("use_gpu", default_use_gpu))

        # Build kwargs for the top-level (non-extra) PipelineConfig fields so
        # the web form's grobid-url / ocr-backend / num-workers / min-panel-score
        # actually reach the pipeline (they previously sat in the JobOptions
        # model unused and were dropped on the floor).
        pipeline_kwargs: dict[str, Any] = {
            "pdf_dir": pdf_dir,
            "work_dir": _compat.WORK_DIR / job_id,
            "output_dir": None,
            "save_intermediate": bool(options.get("save_intermediate", False)),
            "use_gpu": use_gpu_flag,
            "extra": extra,
        }
        # 2026-12-13: JobOptions declares these top-level PipelineConfig
        # fields, but the upload endpoint never forwarded them, so an API
        # caller's value was validated and silently ignored.
        # 2026-12-14 (P2-9): the YOLO knobs are forwarded as one block below,
        # only when detection is enabled, so they are deliberately absent from
        # the route table - listing them here as well made one option have two
        # writers.
        _compat._apply_job_option_routes(options, extra, pipeline_kwargs)
        if options.get("grobid_url"):
            # Audit 2026-10-21 (B3): re-run the SSRF guard here, i.e.
            # immediately BEFORE the pipeline starts and therefore
            # before the first outbound GROBID request (the /api/isalive
            # probe and every processPdf retry). The JobOptions
            # validator already checked the URL when the request
            # arrived; re-checking at the point of use keeps the
            # guarantee even if the option reaches the pipeline through
            # a path that bypassed the model validation. A rejected URL
            # fails the job — no request is ever sent to it.
            _compat._validate_outbound_url(str(options["grobid_url"]), what="grobid_url")
            pipeline_kwargs["grobid_url"] = options["grobid_url"]
        if options.get("ocr_backend"):
            pipeline_kwargs["ocr_backend"] = options["ocr_backend"]
        # ``num_workers`` / ``min_panel_score`` / the two caption-page-distance
        # windows are routed by ``_apply_job_option_routes`` above.
        # YOLO figure detection is opt-in; forward its complete configuration
        # only when enabled so the PipelineConfig defaults remain unchanged.
        # Audit 2026-09-06 (truthfulness audit B2): an empty
        # yolo_model_path used to be forwarded verbatim, overriding the
        # PipelineConfig default (models/radiolarian_yolo_v1.pt) and
        # tripping the config ValueError — every web YOLO job failed at
        # configure time. Fall back to the packaged default instead.
        if options.get("use_yolo_figures"):
            pipeline_kwargs["use_yolo_figures"] = True
            pipeline_kwargs["yolo_model_path"] = (
                options.get("yolo_model_path") or "models/radiolarian_yolo_v1.pt"
            )
            pipeline_kwargs["yolo_conf_threshold"] = float(options.get("yolo_conf_threshold", 0.25))
            pipeline_kwargs["yolo_iou_threshold"] = float(options.get("yolo_iou_threshold", 0.45))
            pipeline_kwargs["yolo_device"] = options.get("yolo_device", "auto")
        # Phase 29 / Audit 2026-08-02: the GROBID retry + timeout +
        # OD-fallback knobs (extras) and the Stage-6 morphology int overrides
        # (first-class ``PipelineConfig`` fields) used to be written here a
        # second time. ``_apply_job_option_routes`` above owns them now, and
        # it runs before the coercion-sensitive ``PipelineConfig`` call.
        cfg = _compat.PipelineConfig(**pipeline_kwargs)
        # 2026-12-26 (review fix): cfg is whatever object the _compat
        # bridge currently exposes, i.e. callers may have patched the
        # facade (monkeypatch.setattr(app_module, "PipelineConfig",
        # FakeConfig)) with a stub that only carries the constructor
        # kwargs. The previous code dereferenced cfg._explicit_fields
        # unconditionally and then let apply_hardware_profile touch
        # cfg.num_workers / cfg.image_decode_cache_mb / cfg.use_gpu /
        # cfg.extra, so every patched job died with
        # "'FakeConfig' object has no attribute '_explicit_fields'" and
        # ended as status="failed".
        #
        # Both steps therefore run only when the object actually supports
        # them; otherwise the job keeps its pre-hardware-profile behaviour
        # instead of crashing.
        explicit_fields = getattr(cfg, "_explicit_fields", None)
        if explicit_fields is not None and hasattr(explicit_fields, "add"):
            from ..config import AUTO_MANAGED_CONFIG_FIELDS

            for _field in AUTO_MANAGED_CONFIG_FIELDS:
                if options.get(_field) is not None:
                    explicit_fields.add(_field)
                else:
                    explicit_fields.discard(_field)

        if _supports_hardware_profile(cfg):
            from ..hardware import apply_hardware_profile

            profile = apply_hardware_profile(
                cfg,
                mode=options.get("hardware_profile"),
                explicit_num_workers=options.get("num_workers"),
                gpu_workers=options.get("gpu_workers"),
                workers_per_gpu=options.get("workers_per_gpu"),
                torch_threads=options.get("torch_threads"),
                cv2_threads=options.get("cv2_threads"),
                decode_cache_mb=options.get("image_decode_cache_mb"),
            )
            if profile.mode == "gpu" and options.get("batch_isolation") is None:
                cfg.extra["batch_isolation"] = "subprocess"

        # If using LLM, register a web-popup fallback handler.
        if str(extra.get("llm_backend", "")).lower() in {
            "anthropic",
            "minimax",
            "minimax-m3",
            "minimax_api",
        }:
            from ..llm_backends import FallbackHandler

            _default_action = str(extra.get("llm_fallback_default", "rules"))
            if _default_action == "gemma4":  # legacy spelling
                _default_action = "llm"
            handler = FallbackHandler(default_action=_default_action)

            def _web_fallback_popup(error_info: dict[str, Any]) -> str:
                import threading

                event = threading.Event()
                # Register the pending decision under the same lock
                # that cancel_job and post_llm_fallback hold, so
                # the user can't race a cancel against the popup
                # registering.
                with _compat.RESULT_LOCK:
                    _compat.FALLBACK_PENDING[job_id] = {
                        "error_info": error_info,
                        "event": event,
                        "decision": None,
                        # Phase F-3 NIT-4: stamp the entry so the
                        # opportunistic TTL cleanup can evict stale
                        # entries on a server that's been running for
                        # hours with orphaned jobs.
                        "_created_at": _compat._time_for_pending.time(),
                    }
                    _compat.RESULT_CACHE[job_id]["status"] = "awaiting_user_decision"
                    _compat.RESULT_CACHE[job_id]["detail"] = (
                        f"LLM API error: {error_info.get('error_type', '?')} - "
                        f"{error_info.get('error', '?')[:200]}"
                    )
                # Poll for cancellation during the wait. A single
                # 300-second blocking wait would prevent the user from
                # cancelling the job while the popup is open — the cancel
                # endpoint does set the event, but we still want to
                # short-circuit if the user backs out of the popup (e.g.
                # closes the browser tab). A 0.5s tick keeps the wait
                # responsive without burning CPU.
                waited_ms = 0
                # Phase F-3 NIT: hoist the magic 300_000 / 500 ms
                # values to module-level constants (FALLBACK_POPUP_*
                # near the top of this module) so the polling budget
                # is visible at a glance and easy to tweak.
                TIMEOUT_MS = _compat.FALLBACK_POPUP_TIMEOUT_MS
                TICK_MS = _compat.FALLBACK_POPUP_TICK_MS
                while waited_ms < TIMEOUT_MS:
                    if event.wait(timeout=TICK_MS / 1000):
                        break  # user posted a decision (or cancelled)
                    waited_ms += TICK_MS
                    # Cancellation check: if /cancel ran, the event was
                    # set AND FALLBACK_PENDING[job_id] was popped.
                    # 2026-12-14 (P2-8): this used to RETURN
                    # ``handler.default_action``, i.e. the cancellation was
                    # turned into "carry on with the rules fallback". The
                    # pipeline then kept extracting, writing images and
                    # calling the LLM until the next progress tick happened
                    # to notice - and if no tick came soon enough, the 30 s
                    # grace period in ``_purge_job`` expired first and a
                    # delete started rmtree while the worker was alive.
                    # ``_JobCancelledError`` derives from
                    # ``FallbackCancelled`` (a BaseException) precisely so
                    # the handler's ``except Exception`` and the pipeline's
                    # retry blocks cannot swallow it.
                    if job_id not in _compat.FALLBACK_PENDING:
                        raise _compat._JobCancelledError(
                            f"Job {job_id} cancelled while awaiting a fallback decision"
                        )
                # Race fix: ``FALLBACK_PENDING.pop(job_id, {})`` was
                # dropping the user's decision when ``post_llm_fallback``
                # had already popped the entry on another thread (the
                # ``/llm-fallback`` handler pops, then this block also
                # pops, and the second pop returns ``{}`` which silently
                # overrides the real decision with ``default_action``).
                # Read the decision WITHOUT popping; the cleanup is
                # idempotent. If the entry was already removed, ``.get``
                # returns ``{}`` and the ``or`` falls back to the default
                # action — but only when no real decision was posted, which
                # is the correct behaviour.
                entry = _compat.FALLBACK_PENDING.get(job_id) or {}
                decision = entry.get("decision") or handler.default_action
                # Sweep 7 (audit 2026-08-02 C2): use ``.pop(..., None)``
                # for parity with the other 3 FALLBACK_PENDING cleanup
                # sites (lines 1132, 1248, and the read-without-pop fix
                # at 2478). ``del`` raises KeyError if another thread
                # already removed the entry, so we wrapped it in
                # try/except — ``.pop(..., None)`` is one line and
                # doesn't need the exception guard.
                _compat.FALLBACK_PENDING.pop(job_id, None)
                return decision

            handler.on_error = _web_fallback_popup
            cfg.extra["_llm_external_handler"] = handler
            with _compat.RESULT_LOCK:
                if job_id in _compat.RESULT_CACHE:
                    _compat.RESULT_CACHE[job_id]["llm_fallback_handler"] = handler
        with _compat.RESULT_LOCK:
            if job_id in _compat.RESULT_CACHE:
                _compat.RESULT_CACHE[job_id]["progress"] = 30
                _compat.RESULT_CACHE[job_id]["stage"] = "开始处理 PDF…"

        # Build the pipeline with a progress callback that maps the pipeline's
        # (current, total) onto the 30-90% band of the job progress bar. This
        # is the missing piece that was making the UI look "stuck at 30%".
        def _on_progress(current: int, total: int, message: str) -> None:
            if total <= 0:
                pct = 50  # unknown total → sit in the middle
            else:
                pct = 30 + int(60 * current / total)
            # Hold RESULT_LOCK so the cancel endpoint cannot pop the
            # entry under us between the read and the writes. The lock
            # also serialises this with the heartbeat thread's elapsed_sec
            # write — both touch the same dict in unrelated threads.
            with _compat.RESULT_LOCK:
                entry = _compat.RESULT_CACHE.get(job_id)
                if entry is None:
                    # Job was deleted while we were running. Treat as
                    # cancellation so the worker exits cleanly.
                    raise _compat._JobCancelledError(f"Job {job_id} was deleted")
                if entry.get("status") == "cancelled":
                    raise _compat._JobCancelledError(f"Job {job_id} cancelled by user")
                # 2026-12-14 (UI audit): the pipeline feeds FOUR different
                # (current, total) domains through this one callback —
                # per-PDF in run(), per-figure in the extraction loop,
                # per-caption, and per-region. Mapping them all into the
                # same 30-89 band made the bar jump BACKWARDS whenever a
                # finer-grained domain restarted at 1/N (e.g. PDF 2 of 5
                # sits at 42%, then its first figure emits 1/9 -> 36%).
                # ``_emit_progress`` only serialises callbacks, it does
                # not promise monotonicity, so clamp here.
                new_pct = max(30, min(89, pct))
                prev_pct = entry.get("progress") or 0
                entry["progress"] = max(prev_pct, new_pct)
                entry["stage"] = message

        # Phase 69 (2026-08-18, audit N5): bind the pipeline into a
        # local so the ``finally`` block below can release the SAM2
        # predictor's GPU memory even when ``run()`` raises (cancelled,
        # pipeline failure, OOM during inference).
        _pipeline = _compat.RadiolarianPipeline(cfg, progress_callback=_on_progress)
        if cfg.stream_rows:
            # Task 2.2 (2026-12-19): streaming opt-in. Consume the
            # generator one row at a time so the job's result cache grows
            # incrementally instead of holding the whole batch in memory.
            # NOTE: run_streaming() yields RAW rows, including the stub-only
            # current rows the resume merge later drops, so the streamed
            # yields are only the incremental progress view. The FINAL
            # result is the merged aggregate recorded on
            # _pipeline._last_run_rows (the same list run() returns),
            # persisted below through the normalised-rows path.
            rows = []
            for row in _pipeline.run_streaming():
                rows.append(row)
                with _compat.RESULT_LOCK:
                    _stream_entry = _compat.RESULT_CACHE.get(job_id)
                    if _stream_entry is not None:
                        if not isinstance(_stream_entry.get("result"), list):
                            _stream_entry["result"] = []
                        _stream_entry["result"].append(row)
            # Persist the merged aggregate, not the raw yields (see above).
            rows = _pipeline._last_run_rows
        else:
            rows = _pipeline.run()
        # Audit 2026-09-06 (truthfulness audit A4): the xlsx export
        # reads geology_contexts / localities / paleo_coordinates from
        # the job dict, but nothing ever wrote them — both sheets were
        # permanently empty for web jobs. Load the pipeline's canonical
        # run_output.json (written by run()) and cache the three
        # paper-level views alongside the rows.
        # 2026-12-14: reuse the startup loader so a live job and the same
        # job after a restart hand the exporter the same views. The old
        # inline copy always supplied three keys (or []), which made a live
        # job claim "canonical empty" while a reloaded one fell back to the
        # per-panel geology links.
        paper_views: dict[str, list] = _compat._load_paper_views_from_disk(
            _compat.WORK_DIR / job_id
        )
        normalized_rows: list[dict[str, Any]] = []
        job_root = (_compat.WORK_DIR / job_id).resolve()
        for row in rows:
            normalized = _compat._sanitize_row(
                asdict(row) if hasattr(row, "__dataclass_fields__") else dict(row)
            )
            panel_path = normalized.get("panel_path")
            if panel_path:
                # Resolve relative panel_paths against job_root, NOT against
                # the process CWD. Previously `Path(p).resolve()` would silently
                # fail to map CLI-generated `work/...` paths back to /jobs/{id}/files/...
                # when the server was started from a non-project directory.
                panel_abs = _compat._resolve_under(panel_path, job_root)
                try:
                    rel = panel_abs.relative_to(job_root)
                    normalized["panel_local_path"] = str(panel_abs)
                    # Phase 63 Plan 6.11 (Bug 6.11): URL-encode the
                    # relative-path segments so a paper whose figure
                    # folder is ``図版1`` or contains a space / percent
                    # / non-ASCII char produces a valid URL. ``safe='/'``
                    # preserves the directory separators (so the URL
                    # still reads ``/jobs/{id}/files/foo/bar.png`` and
                    # not ``/jobs%2F%7Bid%7D%2Ffiles%2Ffoo%2Fbar.png``).
                    # The frontend uses ``path.split('/')`` after
                    # decoding, so the URL structure stays the same.
                    normalized["panel_path"] = (
                        f"/jobs/{job_id}/files/{_url_quote(rel.as_posix(), safe='/')}"
                    )
                except ValueError:
                    # Keep original path when file is outside this job workspace.
                    pass
            normalized_rows.append(normalized)
        completion_flags_dir = None
        with _compat.RESULT_LOCK:
            entry = _compat.RESULT_CACHE.get(job_id)
            if entry is not None:
                # Audit 2026-09-06 (A4): cache the paper-level views
                # for the xlsx exporter (previously never written →
                # localities / paleo_coordinates sheets always empty).
                if paper_views:
                    entry.update(paper_views)
                # If a cancel/delete slipped in between run() returning and
                # this lock, don't resurrect the job into "done".
            if entry is not None and entry.get("status") not in {"cancelled"}:
                entry["progress"] = 90
                entry["status"] = "done"
                entry["result"] = normalized_rows
                if normalized_rows:
                    entry["detail"] = f"Generated {len(normalized_rows)} result rows"
                else:
                    entry["detail"] = "Pipeline finished but no panels/matches were produced"
                entry["progress"] = 100
                # 2026-12-14 (P2-7): the flag writes that used to live here
                # ran INSIDE this global lock. RESULT_LOCK is one lock for the
                # whole process, so a slow disk (Windows Defender, a large
                # directory) turned every completion into a multi-hundred-ms
                # stall for /jobs, /jobs/{id}/status, /results and the
                # heartbeat thread - and concurrent completions multiplied it.
                # The state transition above is the part that must be atomic;
                # the flag file only has to land afterwards, so the two writes
                # are emitted below, outside the lock.
                completion_flags_dir = _compat.WORK_DIR / job_id / "output" / "manifests"
        # Audit 2026-08-01 W1 / M18: drop the complete.flag so a future
        # restart of the server (or a _load_existing_jobs_from_disk call)
        # loads this job with status=done rather than status=partial. The flag
        # is written AFTER the cache transition so a crash between the two just
        # shows the job as partial on next load (safe under-reporting) - never
        # done with stale rows (unsafe over-reporting).
        if completion_flags_dir is not None:
            try:
                ensure_dir(completion_flags_dir)
                (completion_flags_dir / "complete.flag").write_text(
                    datetime.now().isoformat(), encoding="utf-8"
                )
                # Audit 2026-09-03 (BLOCKER-#2): also write a structured
                # manifest.json capturing the provenance downstream audit / IRB
                # review can rely on, especially the data_outbound_policy actually
                # used at runtime (the default flipped from api_full to
                # api_redacted so external reviewers can confirm what data left the
                # machine for THIS job - a paid LLM API receipt is the kind of
                # thing you need on hand when an editor asks whether this
                # paper's panel image left the lab).
                try:
                    (completion_flags_dir / "manifest.json").write_text(
                        json.dumps(
                            {
                                "job_id": job_id,
                                "completed_at_utc": datetime.now().isoformat(),
                                "schema_version": "rlpe-manifest-1.0",
                                "data_outbound_policy_used": _compat._manifest_data_outbound_policy(
                                    locals().get("cfg")
                                ),
                                "host_bind": os.environ.get("RLPE_HOST", "127.0.0.1"),
                                "api_auth_required": bool(os.environ.get("RLPE_API_KEY")),
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    # Manifest is informational, never break the job.
                    logger.exception("Failed to write manifest.json for job %s", job_id)
            except Exception:
                # Flag is a hint, not a contract - never let it break a
                # successful job.
                logger.exception("Failed to write complete.flag for job %s", job_id)
    except _compat._JobCancelledError:
        # Cancellation raised from the progress callback. Keep the
        # "cancelled" status that /jobs/{id}/cancel set; don't overwrite it
        # with "failed" (which would have been the previous behaviour for
        # any uncaught exception in the pipeline).
        with _compat.RESULT_LOCK:
            entry = _compat.RESULT_CACHE.get(job_id)
            if entry is not None:
                entry["status"] = "cancelled"
                entry["detail"] = "Cancelled by user"
                entry["progress"] = entry.get("progress", 0)
    except Exception as exc:
        # audit 2026-08-19 phase 1e: do NOT stash the Python
        # traceback in the per-job entry — that data is returned
        # verbatim to the SPA and leaks site-packages absolute
        # paths, the Python version, and dependency module names.
        # Log it server-side for ops, but only ship a sanitized
        # ``error`` string to the client.
        tb = traceback.format_exc(limit=8)
        err = str(exc)
        if "object has no attribute 'route'" in err and "Starlette" in err:
            err = (
                f"{err}. Possible PyMuPDF/fitz package conflict. "
                "Install `pymupdf` and uninstall non-PyMuPDF `fitz`."
            )
        # 2026-12-14 (P2-6): keep the message, drop the absolute paths it
        # quotes. The traceback stays server-side (it always did).
        err = _compat._strip_host_paths(err)
        logger.error("Pipeline failed for %s: %s\n%s", job_id, exc, tb)
        with _compat.RESULT_LOCK:
            entry = _compat.RESULT_CACHE.get(job_id)
            if entry is not None:
                entry["status"] = "failed"
                entry["error"] = err
                entry["detail"] = "Pipeline execution failed"
                entry["progress"] = 0
    finally:
        # Phase 69 (2026-08-18, audit N5): release the SAM2 predictor's
        # GPU memory before the next job constructs a new pipeline.
        # ``_pipeline`` may be unbound if cfg validation failed earlier
        # — guard the NameError so the cleanup never crashes the
        # finally block. Best-effort: any exception inside unload_sam2
        # is swallowed because a hang here would leak a job slot.
        _pipeline_for_cleanup = locals().get("_pipeline")
        if _pipeline_for_cleanup is not None:
            try:
                _pipeline_for_cleanup.segmenter.unload_sam2()
            except Exception:
                logger.exception("SAM2 unload failed for job %s", job_id)
        # Sweep 7 (audit 2026-08-02 N2): drop the llm-fallback
        # handler closure so the cancelled job's ``_web_fallback_popup``
        # (which captures ``error_info``, the threading.Event, and a
        # back-reference to ``_run_job``'s frame) doesn't pin the entry
        # in ``FALLBACK_PENDING`` for up to 5 minutes after the worker
        # exits. ``llm_fallback_handler`` lives on
        # ``RESULT_CACHE[job_id]``; clearing it here releases the
        # closure as soon as the worker finishes, regardless of which
        # exit path got us here (success / cancel / failure). Also
        # unconditionally pop FALLBACK_PENDING so a worker that exited
        # via the exception path (the user's 5-minute popup timeout)
        # doesn't leak the entry forever.
        with _compat.RESULT_LOCK:
            entry = _compat.RESULT_CACHE.get(job_id)
            if entry is not None:
                entry.pop("llm_fallback_handler", None)
        _compat.FALLBACK_PENDING.pop(job_id, None)
        # Stop the heartbeat thread so it doesn't keep a reference to the
        # job entry in RESULT_CACHE forever.
        # Phase 54 audit: B6 — join the thread instead of just setting
        # the stop event. The previous version only flipped the event;
        # the thread was ``daemon=True`` so the process wouldn't hang on
        # exit, but each ``cancel`` / ``delete`` leaked one Thread
        # object plus its closure over ``_run_job``'s frame for up to
        # 1 second (the ``stop_hb.wait(1.0)`` tick). For batch
        # operations processing many short-lived jobs this accumulated
        # Thread objects and held onto per-job memory.
        try:
            stop_hb.set()
        except Exception:
            pass
        hb_thread.join(timeout=2.0)
