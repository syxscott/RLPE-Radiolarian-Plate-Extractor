from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        HTTPException,
    )
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")


# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.
import importlib as _importlib

from ..review_match import correction_basename, job_id_from_files_url
from ..utils import ensure_dir

_compat = _importlib.import_module("rlpe.api._compat")


def _env_int(name: str, default: int) -> int:
    """Read an int from an env var, falling back to ``default`` on
    any parse error or non-positive value. Audit 2026-08-01 W1 / M14."""
    try:
        v = int(os.environ.get(name, str(default)))
        return v if v > 0 else default
    except (TypeError, ValueError):
        return default


def _validate_job_id(job_id: str) -> str:
    """Return ``job_id`` when it matches the safe whitelist, else 400.

    Only ``[A-Za-z0-9_-]`` (1..64 chars) is accepted. That covers the
    UUID4 job ids minted by ``upload_pdf`` (``8-4-4-4-12`` hex +
    dashes) and the ``cli_<md5[:12]>`` ids minted by
    ``_load_existing_jobs_from_disk``, while rejecting ``..``, ``.``,
    path separators, NUL bytes and every other traversal payload.
    """
    if not isinstance(job_id, str) or not _compat._JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job id.")
    return job_id


def _job_base_dirs() -> list[Path]:
    """Directories a job's on-disk root is allowed to live in.

    ``WORK_DIR`` holds the web-uploaded jobs; ``<project>/work`` holds
    the CLI runs discovered at server start-up. Nothing else is a
    legitimate job root, so a resolved root outside these bases is
    refused.
    """
    bases = [_compat.WORK_DIR.resolve()]
    cli_work = (_compat.APP_ROOT / "work").resolve()
    if cli_work.exists():
        bases.append(cli_work)
    return bases


def _resolve_job_root_for_read(job_id: str) -> Path:
    """Resolve a job's on-disk root, refusing anything out of bounds.

    The caller MUST have run ``_validate_job_id(job_id)`` first (the
    whitelist is checked before the id is joined to a path). This
    helper adds the containment backstop: after ``resolve()`` the root
    must still sit under one of the known work directories, which also
    defeats a job directory that is a symlink pointing elsewhere.
    """
    job = _compat.RESULT_CACHE.get(job_id)
    if job and job.get("_root"):
        job_root = Path(job["_root"]).resolve()
    else:
        job_root = (_compat.WORK_DIR / job_id).resolve()
    if not any(job_root.is_relative_to(base) for base in _compat._job_base_dirs()):
        raise HTTPException(status_code=400, detail="Invalid job id.")
    return job_root


def _is_known_job(job_id: str) -> bool:
    """True when *job_id* names a job this server actually knows about.

    ``_validate_job_id`` only proves the id is well formed, so every
    alphanumeric directory under ``WORK_DIR`` used to pass the job-scoped
    endpoints: ``GET /jobs/corrections/files/corrections.jsonl`` was served
    the GLOBAL review log and its ``.1``-``.5`` rotations, i.e. every job's
    human species corrections and verification bits (audit 2026-12-14 P2-4).

    A job is known when it is in ``RESULT_CACHE`` or when its directory
    carries a job artefact (``output/manifests`` or ``matches.jsonl``), which
    covers a run that finished before this process started and has not been
    loaded into the cache yet.
    """
    if job_id in _compat.RESULT_CACHE:
        return True
    root = _compat.WORK_DIR / job_id
    return (root / "output" / "manifests").is_dir() or (root / "matches.jsonl").is_file()


def _sweep_orphan_uploads(max_age_sec: int | None = None) -> tuple[int, int]:
    """Delete uploaded PDFs whose job this process does not know about.

    ``POST /jobs/upload`` streams the body to ``UPLOAD_DIR/<job>_<name>.pdf``
    and only the worker moves it into the job directory. A restart between
    the two — or a crash before the pipeline wrote ``matches.jsonl`` — left
    that copy behind forever: the job never enters ``RESULT_CACHE``, so
    ``DELETE /jobs/{id}`` returned 404 before reaching its ``UPLOAD_DIR``
    cleanup, and nothing on the startup path ever looked at ``UPLOAD_DIR``
    (audit 2026-12-14 P2-5). One such file per restart, up to
    ``RLPE_MAX_UPLOAD_MB`` each, with no way to reclaim it.

    Only files whose name does not start with ``<known job id>_`` AND whose
    mtime is older than ``RLPE_ORPHAN_UPLOAD_MAX_AGE_HOURS`` (default 24) are
    removed, so an upload that is still queued behind a restart is never
    deleted out from under its job. Returns ``(files_removed, bytes_freed)``.
    """
    if max_age_sec is None:
        try:
            hours = float(os.environ.get("RLPE_ORPHAN_UPLOAD_MAX_AGE_HOURS", "24"))
        except ValueError:
            hours = 24.0
        max_age_sec = int(max(hours, 0.0) * 3600)
    known = tuple(_compat.RESULT_CACHE.keys())
    now = datetime.now().timestamp()
    removed = 0
    freed = 0
    try:
        candidates = list(_compat.UPLOAD_DIR.glob("*"))
    except OSError:
        return (0, 0)
    for path in candidates:
        try:
            if not path.is_file() or path.name.startswith("."):
                continue
            if any(path.name.startswith(f"{jid}_") for jid in known):
                continue
            stat = path.stat()
            if now - stat.st_mtime < max_age_sec:
                continue
            path.unlink()
            removed += 1
            freed += stat.st_size
        except OSError:
            continue
    if removed:
        logger.info(
            "Startup upload sweep removed %d orphan upload(s), %d bytes",
            removed,
            freed,
        )
    return (removed, freed)


def _safe_paleodb_cache_dir(value: str | None) -> str | None:
    """Normalize an API-supplied PBDB cache path inside ``WORK_DIR``."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = _compat.WORK_DIR / candidate
    resolved = candidate.resolve()
    work_root = _compat.WORK_DIR.resolve()
    if not resolved.is_relative_to(work_root):
        raise ValueError("paleodb_cache_dir must stay within the server work directory.")
    return str(resolved)


def _purge_stale_fallback_pending() -> int:
    """Best-effort eviction of FALLBACK_PENDING entries older than the
    TTL. Returns the count of entries evicted.

    Called opportunistically from access paths (cheaper than a
    dedicated background thread) plus once at lifespan startup. The
    lock is held for the duration of the sweep so no race with
    concurrent registrations.
    """
    now = _compat._time_for_pending.time()
    stale: list[str] = []
    with _compat.RESULT_LOCK:
        for jid, entry in _compat.FALLBACK_PENDING.items():
            created = entry.get("_created_at")
            if created is None:
                # Back-compat: older entries (still in memory from
                # before the TTL upgrade) don't have a timestamp;
                # treat them as "infinitely old" and evict to force
                # the next request to re-register if the worker is
                # still alive.
                stale.append(jid)
                continue
            if (now - float(created)) > _compat.FALLBACK_PENDING_TTL_SEC:
                stale.append(jid)
        for jid in stale:
            _compat.FALLBACK_PENDING.pop(jid, None)
    return len(stale)


def _deleted_jobs_path() -> Path:
    """Path of the persisted "deleted job" tombstone list.

    DELETE /jobs/{id}?delete_files=false only drops the in-memory cache
    entry, so the next startup scan used to resurrect the job from its
    on-disk matches.jsonl. The tombstone records those ids so a restart
    keeps the user's deletion.
    """

    return _compat.WORK_DIR / ".deleted_jobs.json"


def _salvage_deleted_job_ids(path: Path) -> set[str]:
    """Recover whatever ids survive in a damaged tombstone.

    A truncated write must not silently resurrect every job the operator
    deleted: the file only ever holds ids, so the quoted strings that are
    still intact are exactly the ones worth keeping.
    """

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return set()
    return {match for match in _compat._DELETED_JOB_ID_RE.findall(text) if match.strip()}


def _load_deleted_job_ids() -> set[str]:
    path = _compat._deleted_jobs_path()
    try:
        if not path.is_file():
            return set()
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        salvaged = _compat._salvage_deleted_job_ids(path)
        logger.warning(
            "deleted-job tombstone %s is unreadable; recovered %d id(s) from it",
            path,
            len(salvaged),
        )
        return salvaged
    if isinstance(data, list):
        return {str(item) for item in data if isinstance(item, str)}
    return set()


def _remember_deleted_job(job_id: str) -> None:
    ids = _compat._load_deleted_job_ids()
    ids.add(job_id)
    path = _compat._deleted_jobs_path()
    try:
        ensure_dir(path.parent)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(sorted(ids), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        logger.exception("could not persist deleted-job tombstone for %s", job_id)


def _load_paper_views_from_disk(root: Path) -> dict[str, list[Any]]:
    """Load the paper-level collections the xlsx export needs.

    _run_job reads these from run_output.json for live jobs, but the
    startup loader used to skip them, so after a restart the
    geology_contexts / localities / paleo_coordinates sheets came out
    empty. Only keys that carry data are returned, so the exporter can
    still fall back to per-panel geology links when a collection is empty.
    """

    path = root / "output" / "manifests" / "run_output.json"
    if not path.is_file():
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        logger.warning("could not read %s; paper-level views stay empty", path)
        return {}
    if not isinstance(data, dict):
        return {}
    views: dict[str, list[Any]] = {}
    for key in ("geology_contexts", "localities", "paleo_coordinates"):
        value = data.get(key)
        # 2026-12-14: an EMPTY list is not data. run_output.json always
        # carries the three keys, so keying the exporter fallback on
        # "key present" left 34 of 36 real jobs exporting three empty
        # sheets while their rows held 70 geology links.
        if isinstance(value, list) and value:
            views[key] = value
    return views


def _panel_basename(value: Any) -> str:
    """Return the file name of a panel path, tolerating URL forms."""

    # Audit 2026-12-14 (P2-10): the pipeline carries a byte-identical copy of
    # this helper (``_correction_basename``) and the two had to agree for a
    # correction to mean the same thing live and on replay. One implementation
    # now lives in ``rlpe.review_match``; this is a thin alias so existing
    # callers and tests keep working.
    return correction_basename(value)


def _job_id_from_files_url(value: Any) -> str:
    """Recover the job id from a /jobs/<id>/files/... panel URL."""

    return job_id_from_files_url(value)


def _load_existing_jobs_from_disk() -> int:
    """Scan WORK_DIR and PROJECT_ROOT/work for completed jobs and populate
    RESULT_CACHE so the Web UI's results view shows them after a server restart.

    Returns the number of jobs loaded.
    """
    from datetime import datetime as _dt

    loaded = 0
    # Candidate roots: service_work/<job_id>/output/manifests/matches.jsonl
    # and the dev work/ directory at project root.
    roots: list[tuple[Path, str]] = []
    if _compat.WORK_DIR.exists():
        for child in sorted(_compat.WORK_DIR.iterdir()):
            # 2026-12-14: skip helper directories such as "_pdf_blobs"
            # (the content-addressed PDF store); they never hold a job.
            if child.is_dir() and not child.name.startswith("_"):
                roots.append((child, child.name))
    # Also scan project root work/ for ad-hoc CLI runs.
    cli_work = _compat.APP_ROOT / "work"
    if cli_work.exists() and cli_work.resolve() != _compat.WORK_DIR.resolve():
        # Synthesize a stable job_id from a hash of the path so it can be referenced.
        import hashlib

        jid = (
            "cli_"
            + hashlib.md5(str(cli_work.resolve()).encode(), usedforsecurity=False).hexdigest()[:12]
        )
        roots.append((cli_work, jid))

    deleted_jids = _compat._load_deleted_job_ids()
    for root, jid in roots:
        # 2026-12-14: a CLI id names the shared work/ directory, so an
        # older tombstone entry must not hide a brand-new CLI run.
        if jid in deleted_jids and not jid.startswith("cli_"):
            continue
        matches_path = root / "output" / "manifests" / "matches.jsonl"
        if not matches_path.exists():
            continue
        try:
            rows: list[dict[str, Any]] = []
            with matches_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        except Exception as exc:
            # Phase F-3 NIT: was a bare ``except Exception: continue``
            # which silently dropped every corrupt jsonl line — the
            # operator had no way to know the file was malformed. Log
            # at WARNING so it surfaces in the API log without
            # spamming at INFO.
            logger.warning(
                "Skipping job %s: matches.jsonl could not be parsed (%s: %s)",
                root.name,
                type(exc).__name__,
                exc,
            )
            continue
        if not rows:
            continue
        # audit 2026-08-01 W1 / M18: distinguish COMPLETED jobs from
        # jobs that were interrupted mid-run and left a partial
        # ``matches.jsonl`` behind. The previous code marked every
        # job-with-matches as ``status="done"``, so an interrupted
        # pipeline looked complete to the UI. A ``complete.flag`` is
        # written by ``_run_job`` once the worker has flushed the
        # final progress tick + moved to ``status="done"``. Without
        # the flag, the runs are "partial" — the UI can still show
        # whatever rows happen to exist, but the status is honest.
        completed_flag = root / "output" / "manifests" / "complete.flag"
        # Locate the original PDF (best-effort) and remember the row count.
        pdf_name: str | None = None
        pdfs_dir = root / "pdfs"
        if pdfs_dir.exists():
            pdfs = list(pdfs_dir.glob("*.pdf"))
            if pdfs:
                pdf_name = pdfs[0].name
        # Try to get a creation timestamp from filesystem.
        try:
            ts = _dt.fromtimestamp(matches_path.stat().st_mtime).isoformat()
        except Exception:
            ts = _dt.now().isoformat()
        # F19: prefer the persisted duration (job_meta.json) so the web
        # UI shows the real elapsed time for disk-loaded jobs instead
        # of 0.
        elapsed_from_meta: int | None = None
        try:
            meta_path = matches_path.parent / "job_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                value = meta.get("elapsed_sec")
                if isinstance(value, (int, float)) and value >= 0:
                    elapsed_from_meta = int(value)
        except (OSError, ValueError):
            elapsed_from_meta = None
        _compat.RESULT_CACHE[jid] = {
            "status": "done" if completed_flag.exists() else "partial",
            "result": rows,
            "error": None,
            "detail": f"loaded from disk ({len(rows)} rows)",
            "created_at": ts,
            "filename": pdf_name,
            "progress": 100,
            "elapsed_sec": elapsed_from_meta,
            "_root": str(root.resolve()),
        }
        # 2026-12-13: a restart used to drop the paper-level collections
        # the xlsx exporter reads, silently emptying three sheets.
        _paper_views = _compat._load_paper_views_from_disk(root)
        if _paper_views:
            _compat.RESULT_CACHE[jid].update(_paper_views)
        # Rewrite absolute panel_path to a URL the browser can fetch
        # (frontend's resolveAssetUrl treats /-prefixed paths as API URLs).
        for row in rows:
            p = row.get("panel_path")
            if p and not str(p).startswith("/jobs/"):
                try:
                    rel = _compat._resolve_under(p, root).relative_to(root.resolve())
                    row["panel_path"] = f"/jobs/{jid}/files/{_url_quote(rel.as_posix(), safe='/')}"
                except ValueError:
                    # path is outside the job root; leave it as-is
                    pass
        loaded += 1
    return loaded


PROJECT_ROOT = Path(__file__).resolve().parents[3]


APP_ROOT = PROJECT_ROOT


import contextvars as _contextvars


@dataclass
class ApiRuntimeState:
    """Explicit owner of the API's process-local runtime state.

    Uppercase module attributes remain compatibility aliases for the historical
    ``rlpe.api.app`` patch surface. New code should depend on this container or
    ``app.state.rlpe_runtime`` instead of reconstructing state from imports.
    """

    work_dir: Path
    upload_dir: Path
    pdf_blob_dir: Path
    result_cache: dict[str, Any]
    result_lock: Any
    fallback_pending: dict[str, Any]
    stream_request_ref: Any
    job_concurrency: Any
    max_jobs: int
    job_queue_timeout: float
    grobid_url: str
    web_dir: Path | None


def _refresh_runtime_bindings() -> None:
    """Recreate import-time bindings when the compatibility facade reloads.

    The pre-split ``rlpe.api.app`` recomputed every module-level runtime
    binding on ``importlib.reload``.  Keep that observable contract while
    leaving the extracted module itself cached, so function/class identities
    and the ``_compat`` bridge remain stable.
    """
    global _RLPE_API_TEST_TMP, UPLOAD_DIR, WORK_DIR, PDF_BLOB_DIR
    global RESULT_CACHE, RESULT_LOCK, FALLBACK_PENDING, _stream_request_ref
    global _RLPE_MAX_JOBS, JOB_CONCURRENCY, _JOB_QUEUE_TIMEOUT, GROBID_URL, WEB_DIR
    global RUNTIME_STATE, _JOB_ID_RE, _DELETED_JOB_ID_RE, _candidate

    ensure_dir(APP_ROOT / "static")

    test_tmp = os.environ.get("RLPE_API_TEST_TMP")
    _RLPE_API_TEST_TMP = Path(test_tmp) if test_tmp else None
    if _RLPE_API_TEST_TMP is not None:
        _RLPE_API_TEST_TMP.mkdir(parents=True, exist_ok=True)
        UPLOAD_DIR = ensure_dir(_RLPE_API_TEST_TMP / "uploads")
        WORK_DIR = ensure_dir(_RLPE_API_TEST_TMP / "service_work")
    else:
        UPLOAD_DIR = ensure_dir(APP_ROOT / "uploads")
        WORK_DIR = ensure_dir(APP_ROOT / "service_work")
    PDF_BLOB_DIR = ensure_dir(WORK_DIR / "_pdf_blobs")

    RESULT_CACHE = {}
    RESULT_LOCK = threading.Lock()
    _RLPE_MAX_JOBS = _env_int("RLPE_MAX_JOBS", 4)
    JOB_CONCURRENCY = threading.Semaphore(_RLPE_MAX_JOBS)
    _JOB_QUEUE_TIMEOUT = float(_env_int("RLPE_JOB_QUEUE_TIMEOUT", 60))
    GROBID_URL = os.environ.get("GROBID_URL") or "http://localhost:8070"

    WEB_DIR = None
    for _candidate in (
        APP_ROOT / "web",
        PROJECT_ROOT / "web",
        Path(sys.prefix) / "share" / "rlpe" / "web",
    ):
        if _candidate.exists() and (_candidate / "index.html").exists():
            WEB_DIR = _candidate
            break

    FALLBACK_PENDING = {}
    _stream_request_ref = _contextvars.ContextVar("rlpe_stream_request", default=None)
    _JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
    _DELETED_JOB_ID_RE = re.compile(r'"([^"\\\r\n]{1,128})"')
    RUNTIME_STATE = ApiRuntimeState(
        work_dir=WORK_DIR,
        upload_dir=UPLOAD_DIR,
        pdf_blob_dir=PDF_BLOB_DIR,
        result_cache=RESULT_CACHE,
        result_lock=RESULT_LOCK,
        fallback_pending=FALLBACK_PENDING,
        stream_request_ref=_stream_request_ref,
        job_concurrency=JOB_CONCURRENCY,
        max_jobs=_RLPE_MAX_JOBS,
        job_queue_timeout=_JOB_QUEUE_TIMEOUT,
        grobid_url=GROBID_URL,
        web_dir=WEB_DIR,
    )


_refresh_runtime_bindings()


_SSE_POLL_INTERVAL_SEC: float = 1.0


_WS_POLL_INTERVAL_SEC: float = 0.5


_HEARTBEAT_TICK_SEC: float = 1.0


FALLBACK_POPUP_TIMEOUT_MS: int = 30_000


FALLBACK_POPUP_TICK_MS: int = 500


_SAFE_VALUE_MAX_DEPTH: int = 64


FALLBACK_PENDING_TTL_SEC: int = (
    3600  # 1 hour — popup's max wait is 5 min, so stale by 1h means orphaned
)
