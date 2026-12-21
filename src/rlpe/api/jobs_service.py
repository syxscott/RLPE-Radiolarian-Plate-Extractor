from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        FastAPI,
    )
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")

import importlib as _importlib

from .. import file_store
from ..config import PipelineConfig, data_outbound_policy_of

# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.
from ..llm_backends import FallbackCancelled
from ..pipeline import RadiolarianPipeline
from ..utils import ensure_dir
from . import retention

_compat = _importlib.import_module("rlpe.api._compat")

import contextlib


def _run_retention_pass() -> None:
    """Delete job directories past RLPE_JOB_RETENTION_DAYS; no-op by default.

    2026-12-14: the API could delete one job on request, but nothing bounded
    the pile -- the dev box reached 489.8 MB / 1739 files across 51 jobs.
    Retention is opt-in because deleting finished results is irreversible and
    re-running cannot restore them; with the variable unset this returns
    immediately, so a default install never loses a job.
    """
    days = retention.ttl_days_from_env()
    if days <= 0:
        return
    with _compat.RESULT_LOCK:
        active = {
            job_id
            for job_id, job in _compat.RESULT_CACHE.items()
            if job.get("status") in {"running", "queued", "awaiting_user_decision"}
        }
    victims = retention.plan(_compat.WORK_DIR, days, active_ids=active)
    deleted = 0
    freed = 0
    for root in victims:
        try:
            _files, nbytes = retention.remove(root)
        except OSError as exc:
            logger.warning("retention: could not delete %s (%s)", root.name, exc)
            continue
        with _compat.RESULT_LOCK:
            _compat.RESULT_CACHE.pop(root.name, None)
        if not root.name.startswith("cli_"):
            _compat._remember_deleted_job(root.name)
        deleted += 1
        freed += nbytes
    if not deleted:
        return
    # Reclaim the PDF blobs those jobs held. A blob that no job links to any
    # more has a link count of 1, so this can only touch orphans.
    blobs = 0
    blob_bytes = 0
    try:
        blobs, blob_bytes = file_store.sweep_unreferenced(_compat.PDF_BLOB_DIR, min_age_sec=0)
    except OSError:
        pass
    logger.info(
        "retention: deleted %d job(s) older than %d day(s), freed %d bytes, "
        "reclaimed %d PDF blob(s) (%d bytes)",
        deleted,
        days,
        freed,
        blobs,
        blob_bytes,
    )


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    n = _compat._load_existing_jobs_from_disk()
    if n:
        import logging as _log

        _log.getLogger("rlpe.api").info("Loaded %d existing job(s) from disk", n)
    # 2026-12-14: opt-in age-based retention. Runs after the disk scan so an
    # in-flight job is known and excluded, and before the blob sweep so the
    # blobs it orphans are reclaimed in the same pass. No-op unless
    # RLPE_JOB_RETENTION_DAYS is set to a positive number of days.
    # 2026-12-14 (P2-5): reclaim uploads whose job never made it into the
    # cache (restart between upload and worker start, or a crash before
    # matches.jsonl). Runs before the retention pass so a job the retention
    # pass is about to remove keeps its upload only if it is still known.
    _compat._sweep_orphan_uploads()
    _compat._run_retention_pass()
    # 2026-12-14: reclaim PDF blobs orphaned by a crash (a delete that
    # never reached the post-rmtree sweep, or a killed upload). Cheap: one
    # stat per blob, no job directory is walked.
    try:
        swept, freed = file_store.sweep_unreferenced(_compat.PDF_BLOB_DIR)
        if swept:
            import logging as _log_blob

            _log_blob.getLogger("rlpe.api").info(
                "Startup blob sweep freed %d PDF blob(s), %d bytes", swept, freed
            )
    except OSError:
        pass
    # Phase F-3 NIT-4 (TTL cleanup): one full sweep at startup so
    # any stale FALLBACK_PENDING entries left over from a previous
    # server process are evicted before the first request lands.
    evicted = _compat._purge_stale_fallback_pending()
    if evicted:
        import logging as _log2

        _log2.getLogger("rlpe.api").info(
            "Startup TTL sweep evicted %d stale FALLBACK_PENDING entry/entries",
            evicted,
        )
    yield


def _get_package_version() -> str:
    """Best-effort lookup of the rlpe package version.

    Prefers ``importlib.metadata`` (works for installed packages and most
    editable installs); falls back to reading the project pyproject.toml so
    a source-checkout run from a non-installed tree still shows the right
    version instead of a stale literal.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("rlpe")
        except PackageNotFoundError:
            pass
    except Exception:
        pass
    # Source-checkout fallback. tomllib lands in Python 3.11; fall back to
    # tomli for older interpreters that still need to serve the API.
    try:
        try:
            import tomllib  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]
        pyproject = _compat.APP_ROOT / "pyproject.toml"
        if pyproject.exists():
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            return str(data.get("project", {}).get("version") or "unknown")
    except Exception:
        pass
    return "unknown"


def _manifest_data_outbound_policy(cfg: Any) -> str:
    """Return the policy actually stored on a ``PipelineConfig``.

    2026-12-14 (P2-10): this used to be a second implementation of a
    resolution the pipeline performs itself, with a different default
    (``unknown`` here, ``api_redacted`` there) - two possible answers in one
    provenance record. Both now call :func:`rlpe.config.data_outbound_policy_of`.
    """
    return data_outbound_policy_of(cfg)


def _strip_host_paths(text: str) -> str:
    """Replace absolute filesystem paths in *text* with ``<path>``.

    2026-12-14 (P2-6): ``str(exc)`` on a ``FileNotFoundError`` / ``OSError``
    carries the absolute path that failed - e.g. a caller-supplied
    ``yolo_model_path`` - so the job status body handed the client the
    server's directory layout and account name. The surrounding message is
    kept (it is what makes the failure actionable); only the path is hidden.
    """
    if not text:
        return text
    return _compat._HOST_PATH_RE.sub("<path>", text)


def _safe_value(v: Any, _depth: int = 0) -> Any:
    """Recursively convert numpy / non-JSON-native types to Python builtins.

    Handles (in priority order):
      * Python primitives — pass through unchanged
      * numpy scalars (int / float / bool) — unwrap to Python equivalents
      * numpy arrays — tolist() and recurse on each element
      * ``tuple`` / ``set`` / ``frozenset`` — recurse and emit as ``list``
        (JSON has no tuple; sets round-trip deterministically via sorted
        list when stable order is needed, otherwise set order is fine
        because the caller doesn't need to read this back).
      * ``datetime`` — ISO 8601 string
      * ``Path`` — ``str(path)``
      * ``bytes`` / ``bytearray`` — UTF-8 with replacement (binary
        payloads in a JSON field are always a bug, but we don't want to
        500 on them)
      * Last resort — ``str(v)`` so the API response is always
        JSON-serialisable.

    The previous version stringified tuple / set / list values, which
    silently corrupted nested bboxes and tag lists into repr-like
    strings (e.g. ``(0, 1, 2, 3)`` became the literal 13-character
    string ``"(0, 1, 2, 3)"``). Frontend code that expected a list
    (e.g. ``r.bbox[0]``) would then read the first character of the
    string instead. This now recurses instead of stringifying.

    Audit 2026-09-01 BL-9: recursion depth is bounded by
    ``_SAFE_VALUE_MAX_DEPTH`` (default 64) so a single request carrying
    a deeply nested dict (e.g. a maliciously crafted JSON file dropped
    into ``uploads/``) cannot trigger a ``RecursionError`` that 500s
    the whole FastAPI worker. Beyond the cap we emit the literal string
    ``"<truncated>"`` — the caller sees an obviously-broken value
    rather than the whole response failing.
    """
    # Fast path: already JSON-native
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    # Recursion depth guard (BL-9).
    if _depth >= _compat._SAFE_VALUE_MAX_DEPTH:
        return "<truncated>"
    # numpy
    try:
        import numpy as np

        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.ndarray):
            return [_safe_value(x, _depth + 1) for x in v.tolist()]
    except Exception:
        pass
    # Container types — recurse and emit as JSON-compatible list.
    # We don't sort sets by default because order is usually not the
    # caller's concern; if stable ordering is needed, the caller can
    # convert to a sorted list before storing.
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_safe_value(x, _depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe_value(val, _depth + 1) for k, val in v.items()}
    # datetime
    try:
        import datetime as _dt

        if isinstance(v, (_dt.datetime, _dt.date)):
            return v.isoformat()
    except Exception:
        pass
    # pathlib
    try:
        from pathlib import Path as _Path

        if isinstance(v, _Path):
            return str(v)
    except Exception:
        pass
    # bytes
    if isinstance(v, (bytes, bytearray)):
        try:
            return v.decode("utf-8", errors="replace")
        except Exception:
            return repr(v)
    # Last-resort: stringify. ``repr`` of arbitrary objects round-trips
    # through JSON so the API never 500s on an unknown scalar type.
    try:
        return str(v)
    except Exception:
        try:
            return repr(v)
        except Exception:
            return "<unserializable>"


class _JobCancelledError(FallbackCancelled):
    """Raised when the user cancels a running job.

    Two raisers: the progress callback, which polls
    ``RESULT_CACHE[job_id]["status"]`` and sees ``"cancelled"`` (set by
    ``/jobs/{id}/cancel``), and ``_web_fallback_popup``, which is woken by
    the same cancel while the job waits on a human decision.

    Derives from :class:`rlpe.llm_backends.FallbackCancelled`, i.e. from
    ``BaseException``, so neither the fallback handler's ``except
    Exception`` nor the pipeline's per-call retry blocks can downgrade a
    cancellation into "continue with the default action" (audit 2026-12-14
    P2-8). The outer try/except in ``_run_job`` still catches it and writes
    a "cancelled" terminal state without re-marking the job as failed.
    """


def _resolve_under(path_like: str | Path, base: Path) -> Path:
    """Resolve ``path_like`` against ``base`` if it's relative.

    The previous code used ``Path(p).resolve()`` directly, which depends on
    the process CWD — if the server was started from a different directory
    than the one that produced ``matches.jsonl``, relative panel_paths in
    the jsonl silently fail to resolve (their `relative_to(root)` raises
    ValueError, panel_path stays relative, and the browser tries to fetch
    `/work/...` which has no route → 404 thumbnail).
    """
    p = Path(path_like)
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def _sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Recursively convert numpy types in a result row."""
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, dict):
            out[k] = _compat._sanitize_row(v)
        elif isinstance(v, list):
            out[k] = [
                _compat._sanitize_row(item) if isinstance(item, dict) else _compat._safe_value(item) for item in v
            ]
        else:
            out[k] = _compat._safe_value(v)
    return out


def _store_uploaded_pdf(pdf_path: Path, moved_path: Path, job_id: str) -> None:
    """Place the uploaded PDF in the job, storing its bytes once per content.

    2026-12-14: this used to be a bare ``shutil.move``, so re-running the same
    paper wrote another full copy -- the dev box held 228.2 MB of stored PDFs
    whose unique content was 17.0 MB. The bytes now live in
    ``PDF_BLOB_DIR`` once and the job gets a hard link. Extracted from
    ``_run_job`` so deduplication can be tested without running the whole
    pipeline.

    Never leaves the job without a PDF: a hard link that the volume refuses
    degrades to a copy, and an unusable blob store degrades to the original
    move.
    """
    blob: Path | None = None
    try:
        blob, digest = file_store.adopt(pdf_path, _compat.PDF_BLOB_DIR)
        mode = file_store.link_or_copy(blob, moved_path)
        logger.info(
            "pdf digest=%s mode=%s job=%s bytes=%d",
            digest[:12],
            mode,
            job_id,
            moved_path.stat().st_size,
        )
    except Exception as exc:
        logger.warning(
            "content-addressed store unavailable for %s (%s: %s); "
            "falling back to a plain copy/move",
            job_id,
            type(exc).__name__,
            exc,
        )
        if blob is not None and Path(blob).exists():
            # adopt() already consumed the upload; rebuild the job copy from
            # the blob rather than losing the PDF. Always rewrite: a copy
            # that failed midway leaves a TRUNCATED moved_path behind, and
            # skipping the rebuild on "it exists" would hand the job a
            # corrupt PDF.
            shutil.copyfile(str(blob), str(moved_path))
        elif pdf_path.exists():
            shutil.move(str(pdf_path), moved_path)
        else:
            raise


def _apply_job_option_routes(
    options: dict[str, Any],
    extra: dict[str, Any],
    pipeline_kwargs: dict[str, Any],
) -> None:
    """Route :data:`_JOB_OPTION_ROUTES` from the request into the config dicts.

    Runs AFTER the blanket ``extra`` copy so a coerced value always wins over
    the raw one, and BEFORE ``PipelineConfig(**pipeline_kwargs)`` so
    ``__post_init__`` validates the coerced value.
    """
    for name, dest, kind in _compat._JOB_OPTION_ROUTES:
        if name not in options:
            continue
        value = options[name]
        if value is None:
            continue
        if kind == "true":
            if not value:
                continue
            (extra if dest == "extra" else pipeline_kwargs)[name] = True
            continue
        (extra if dest == "extra" else pipeline_kwargs)[name] = _compat._coerce_job_option(value, kind)


def _coerce_job_option(value: Any, kind: str) -> Any:
    """Coerce a JSON-supplied option to the type the pipeline expects."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "str":
        return str(value)
    return value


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
        extra: dict[str, Any] = {"use_gemma4": False}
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
            _compat._validate_outbound_url(str(options["paleodb_endpoint"]), what="paleodb_endpoint")
        # NOTE: keep this list in sync with the CLI flags in cli.py
        for key in (
            "llm_backend",
            "llm_api_key",
            "llm_base_url",
            "llm_model",
            "batch_isolation",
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
            "gemma_timeout_sec",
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
            # dropped them (the CLI forwards both). gemma_conf_threshold
            # is read at pipeline.py:6949; llm_prompt_lang at
            # pipeline.py:5708/6106.
            "gemma_conf_threshold",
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
            extra["paleodb_cache_dir"] = _compat._safe_paleodb_cache_dir(str(options["paleodb_cache_dir"]))
        if options.get("use_gemma4"):
            extra["use_gemma4"] = True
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
        cfg = PipelineConfig(**pipeline_kwargs)

        # If using LLM, register a web-popup fallback handler.
        if str(extra.get("llm_backend", "")).lower() in {
            "anthropic",
            "minimax",
            "minimax-m3",
            "minimax_api",
        }:
            from ..llm_backends import FallbackHandler

            handler = FallbackHandler(default_action=extra.get("llm_fallback_default", "rules"))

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
        _pipeline = RadiolarianPipeline(cfg, progress_callback=_on_progress)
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
        paper_views: dict[str, list] = _compat._load_paper_views_from_disk(_compat.WORK_DIR / job_id)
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


_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/](?:[^\s\"'<>|:*?]+[\\/])*[^\s\"'<>|:*?]*"
    r"|/(?:[^\s\"'<>|:*?/]+/)+[^\s\"'<>|:*?]*)"
)


_JOB_OPTION_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("ocr_backend", "top", "str"),
    ("num_workers", "top", "int"),
    ("min_panel_score", "top", "float"),
    ("caption_window", "top", "int"),
    ("od_caption_window", "top", "int"),
    ("llm_morphology_max_species_per_paper", "top", "int"),
    ("llm_morphology_max_context_chars", "top", "int"),
    ("llm_morphology_min_caption_chars", "top", "int"),
    ("grobid_max_retries", "extra", "int"),
    ("grobid_timeout", "extra", "int"),
    ("disable_od_fallback", "extra", "true"),
    # Task 2.2: streaming rows opt-in -> first-class PipelineConfig field.
    ("stream_rows", "top", "true"),
)

