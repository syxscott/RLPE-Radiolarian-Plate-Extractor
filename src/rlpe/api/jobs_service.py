from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        FastAPI,
    )
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")

import importlib as _importlib

from .. import file_store
from ..config import data_outbound_policy_of

# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.
from ..llm_backends import FallbackCancelled
from . import retention

_compat = _importlib.import_module("rlpe.api._compat")

import contextlib

from .job_execution import _run_job  # noqa: F401 - compatibility re-export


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


def _configured_worker_count() -> int:
    try:
        return int(os.environ.get("WEB_CONCURRENCY") or os.environ.get("UVICORN_WORKERS") or "1")
    except ValueError:
        return 1


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    workers = _configured_worker_count()
    if workers > 1:
        import logging as _log_workers

        _log_workers.getLogger("rlpe.api").warning(
            "RLPE API runtime state is process-local; %d workers will diverge. "
            "Run one worker until an external job store is introduced.",
            workers,
        )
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
                _compat._sanitize_row(item) if isinstance(item, dict) else _compat._safe_value(item)
                for item in v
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
        (extra if dest == "extra" else pipeline_kwargs)[name] = _compat._coerce_job_option(
            value, kind
        )


def _coerce_job_option(value: Any, kind: str) -> Any:
    """Coerce a JSON-supplied option to the type the pipeline expects."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "str":
        return str(value)
    return value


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
