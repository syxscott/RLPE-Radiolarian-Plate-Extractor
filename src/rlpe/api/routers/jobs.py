from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        BackgroundTasks,
        Depends,
        File,
        Form,
        HTTPException,
        Request,
        UploadFile,
    )
    from fastapi.responses import FileResponse, Response
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")

# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.
import importlib as _importlib

from ... import file_store

_compat = _importlib.import_module("rlpe.api._compat")

from fastapi import APIRouter

router = APIRouter()

from ..schemas import BatchDeleteRequest, FallbackDecisionRequest, JobStatus
from ..security import require_api_key


@router.post("/jobs/upload", response_model=JobStatus)
async def upload_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    options: str | None = Form(None),
    _auth: None = Depends(require_api_key),
):
    original_filename = file.filename or ""
    safe_filename = Path(original_filename).name
    if (
        not safe_filename
        or safe_filename != original_filename
        or "/" in original_filename
        or "\\" in original_filename
    ):
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    # Optional: parse JSON options from form field (use_gemma4, llm_backend, llm_*).
    # Even when no options field is supplied, instantiate JobOptions so
    # direct API/Swagger uploads get the same defaults as the web UI
    # (notably use_opendataloader=True).
    raw_options: Any = {}
    if options:
        try:
            raw_options = json.loads(options)
        except Exception:
            raise HTTPException(status_code=400, detail="`options` must be valid JSON.")
    try:
        validated = _compat.JobOptions(**(raw_options if isinstance(raw_options, dict) else {}))
        job_options = validated.model_dump(exclude_none=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid options: {exc}")
    # audit 2026-07-31: pre-check Content-Length BEFORE reading the
    # body into memory — a 2 GB upload used to be fully buffered
    # (2 GB RAM) before the 413 was raised.
    # audit 2026-08-19 phase 1e (B-13): also reject malformed
    # Content-Length headers (400) instead of silently falling
    # through, and stream the body in 1 MB chunks so 4 concurrent
    # uploads at 256 MB peak stay under 1 GB RAM.
    max_size = _compat.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            cl = int(content_length)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if cl < 0 or cl > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {_compat.MAX_UPLOAD_SIZE_MB} MB limit.",
            )
    # Stream the upload in 1 MB chunks straight to disk with a hard
    # size cap.
    #
    # Audit 2026-10-21 (B2): the previous implementation read the whole
    # body into a ``chunks`` list and then joined it into ONE bytes
    # object (``content = b"".join(chunks)``) before writing the file
    # — so a 150 MB upload was held in RAM twice (chunk list + joined
    # buffer) before a single byte reached the disk. The size cap was
    # therefore only enforced *after* the memory had been spent. The
    # body is now written chunk-by-chunk into a temporary file and
    # atomically renamed into place, so the peak RAM per upload is
    # ~1 MB regardless of the file size and the cap aborts the write
    # as soon as it is exceeded.
    job_id = str(uuid.uuid4())
    save_path = _compat.UPLOAD_DIR / f"{job_id}_{safe_filename}"
    part_path = save_path.with_name(save_path.name + ".part")
    total = 0
    chunk_size = 1024 * 1024  # 1 MB
    try:
        with part_path.open("wb") as f:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {_compat.MAX_UPLOAD_SIZE_MB} MB limit.",
                    )
                f.write(chunk)
        # Atomic publish: the pipeline never sees a half-written PDF.
        part_path.replace(save_path)
    except BaseException:
        # Never leave a partial upload behind: when the size cap fires
        # the first N chunks have already been flushed to the .part
        # file, so it has to be removed explicitly.
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    now = datetime.now().isoformat()
    with _compat.RESULT_LOCK:
        _compat.RESULT_CACHE[job_id] = {
            "status": "queued",
            "result": None,
            "error": None,
            "detail": None,
            "created_at": now,
            "filename": safe_filename,
            "progress": 0,
            # audit 2026-07-31: ``_root`` was only ever set for
            # CLI-discovered jobs, so ``delete_files=true`` silently
            # left uploaded jobs' files on disk while the API claimed
            # "deleted". Web uploads run under ``service_work/<jid>/``;
            # record that root so ``_purge_job`` can remove it (the
            # safe-root / CLI-shared checks below still apply).
            # Sweep 7 (audit 2026-08-02 C5): ``.resolve()`` for parity
            # with the CLI-discovered path in ``_load_existing_jobs``
            # (just above) which stores ``str(root.resolve())``.
            # Readers elsewhere in the module call ``.resolve()``
            # defensively but a stable string form makes cached
            # comparisons + audit-log output match.
            "_root": str((_compat.WORK_DIR / job_id).resolve()),
        }

    # audit 2026-08-01 W1 / M14: BackgroundTasks runs ``_run_job`` on
    # Starlette's shared anyio worker pool (40 tokens). Wrap with the
    # ``JOB_CONCURRENCY`` semaphore so a flood of uploads cannot
    # monopolise the pool and stall /jobs/{id}/status, /results etc.
    # The args are forwarded positionally so that tests asserting
    # ``bg.calls[0][1][2]`` (the 3rd positional arg = job_options dict)
    # keep working.
    # Sweep 7 (audit 2026-08-02 N3): the bare ``acquire()`` blocked
    # forever if ``RLPE_MAX_JOBS`` was lower than the upload burst.
    # The 5th concurrent job sat in "queued" indefinitely with no
    # timeout, no client-side cancellation, and no health-check.
    # Bounded acquire + a terminal state lets the client retry instead
    # of waiting forever.
    #
    # 2026-12-14 (audit api P1-2): the old comment on this wrapper
    # promised a 503. That contract never existed - Starlette runs
    # BackgroundTasks AFTER the response has been sent, so this function
    # cannot touch the HTTP status of the upload anymore. The observable
    # contract is the terminal ``queued_timeout`` state instead:
    # /jobs/{id}/status, the SSE stream and the WebSocket all report it
    # with ``retryable=True``, and web/js/app.js renders it as
    # "排队超时，任务从未开始" with a delete affordance.
    def _run_job_with_concurrency(*args, **kwargs) -> None:
        if not _compat.JOB_CONCURRENCY.acquire(timeout=_compat._JOB_QUEUE_TIMEOUT):
            # Slot unavailable within the deadline. Nothing here can
            # change the already-sent response, so record the terminal
            # state the polling clients read (see the P1-2 note above).
            with _compat.RESULT_LOCK:
                entry = _compat.RESULT_CACHE.get(args[0])
                if entry is not None:
                    entry["status"] = "queued_timeout"
                    entry["detail"] = (
                        f"Server at max concurrency (RLPE_MAX_JOBS="
                        f"{_compat._RLPE_MAX_JOBS}); could not acquire slot "
                        f"within {_compat._JOB_QUEUE_TIMEOUT}s. Retry."
                    )
                    entry["progress"] = 0
            return
        try:
            return _compat._run_job(*args, **kwargs)
        finally:
            _compat.JOB_CONCURRENCY.release()

    background_tasks.add_task(_run_job_with_concurrency, job_id, save_path, job_options)
    return _compat.JobStatus(job_id=job_id, status="queued", created_at=now, filename=safe_filename)


@router.get("/jobs/{job_id}/status", response_model=JobStatus)
def job_status(job_id: str, _auth: None = Depends(require_api_key)):
    with _compat.RESULT_LOCK:
        job = dict(_compat.RESULT_CACHE.get(job_id) or {})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _compat.JobStatus(
        job_id=job_id,
        status=job["status"],
        detail=job.get("error") or job.get("detail"),
        created_at=job.get("created_at"),
        filename=job.get("filename"),
        progress=job.get("progress", 0),
        stage=job.get("stage"),
        elapsed_sec=job.get("elapsed_sec"),
        retryable=job.get("status") == "queued_timeout",
    )


@router.get("/jobs")
def list_jobs(_auth: None = Depends(require_api_key)) -> list[JobStatus]:
    """List all jobs with their current status."""
    with _compat.RESULT_LOCK:
        items = [(job_id, dict(job)) for job_id, job in _compat.RESULT_CACHE.items()]
    return [
        JobStatus(
            job_id=job_id,
            status=job["status"],
            detail=job.get("error") or job.get("detail"),
            created_at=job.get("created_at"),
            filename=job.get("filename"),
            progress=job.get("progress", 0),
            stage=job.get("stage"),
            elapsed_sec=job.get("elapsed_sec"),
        )
        for job_id, job in items
    ]


@router.get("/jobs/{job_id}/files/{file_path:path}")
def job_file(
    job_id: str,
    file_path: str,
    # Audit 2026-10-21 (B1): this endpoint serves files from the
    # server's own work directory — including, via a crafted
    # ``job_id``, files OUTSIDE it (the repo's ``.env`` with its API
    # keys, the server's source code). It now requires the same API
    # key as the other job-scoped endpoints.
    _auth: None = Depends(require_api_key),
):
    # Audit 2026-10-21 (B1): the job id is caller-controlled and is
    # joined to a directory name, so it MUST be whitelisted BEFORE it
    # reaches the filesystem. ``%2e%2e`` ("..") used to escape the
    # work dir and serve arbitrary host files.
    _compat._validate_job_id(job_id)
    # 2026-12-14 (P2-4): the id whitelist alone does NOT make this a
    # job-scoped endpoint. ``corrections`` passes it and has no cache entry,
    # so the root fell back to ``WORK_DIR/corrections`` and the global review
    # log was served. Require proof that the id names a known job.
    if not _compat._is_known_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    # Path-traversal defense (audit): reject literal traversal payloads
    # BEFORE filesystem resolution so the safe-input contract is
    # obvious from a quick read of the function.
    if (
        ".." in file_path.split("/")
        or ".." in file_path.split("\\")
        or file_path.startswith(("/", "\\"))
    ):
        raise HTTPException(status_code=400, detail="Invalid file path")
    # Resolve the actual job root: standard jobs live in WORK_DIR, but
    # CLI/imported jobs (e.g. loaded from work/) may live elsewhere.
    # Audit 2026-10-21 (B1): the resolution now goes through
    # ``_resolve_job_root_for_read``, which re-checks that the resolved
    # root is still inside a known work directory (backstop behind the
    # job-id whitelist above).
    job_root = _compat._resolve_job_root_for_read(job_id)
    if not job_root.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    target = (job_root / file_path).resolve()
    # ``strict=True`` makes relative_to raise ValueError when target is
    # outside job_root. Without strict=True, a symlink inside the
    # job's working directory pointing OUTSIDE would silently pass
    # the check and let the API serve an arbitrary host file.
    # Verify ``target`` is inside ``job_root``. ``relative_to`` raises
    # ValueError when target is not a subpath of job_root — that's the
    # security guard we want. (PurePath.relative_to's ``strict=True``
    # kwarg was added in Python 3.12; we deliberately don't pass it so
    # this works on 3.10 too.)
    try:
        target.relative_to(job_root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file path")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    # Belt-and-braces symlink guard.
    if target.is_symlink():
        real = target.resolve(strict=True)
        try:
            real.relative_to(job_root)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid file path")
    return FileResponse(target)


@router.get("/jobs/{job_id}/result")
def job_result(
    job_id: str,
    _auth: None = Depends(require_api_key),
):
    job = _compat.RESULT_CACHE.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    # ``cancelled`` is a terminal state — return the (likely empty) payload
    # so the UI can stop polling. The previous version only treated
    # ``done`` / ``failed`` as terminal, which made the frontend's
    # adaptive-poll loop spin forever on cancelled jobs (it kept seeing
    # 202 "not finished" and never closed the poll). Surfacing cancelled
    # here also lets the UI render a "this run was cancelled at X" view
    # instead of an infinite spinner.
    if job["status"] not in {"done", "partial", "failed", "cancelled", "queued_timeout"}:
        raise HTTPException(status_code=202, detail="Job not finished")
    # audit 2026-07-26: return a shallow copy so concurrent mutation
    # of the cached job dict (e.g. a worker finalising the result list)
    # can't race with the response serialisation.
    # audit 2026-07-31: strip non-JSON-serialisable internal plumbing.
    # ``RESULT_CACHE[job_id]["llm_fallback_handler"]`` holds a
    # FallbackHandler dataclass whose ``on_error`` field is a function;
    # serialising it raised TypeError → 500 on every LLM run, so
    # the Web UI could never display results. UI-facing fields are
    # all in the whitelist below.
    _UI_FIELDS = (
        "job_id",
        "status",
        "detail",
        "created_at",
        "filename",
        "progress",
        "stage",
        "elapsed_sec",
    )
    view = {k: job[k] for k in _UI_FIELDS if k in job}
    view["result"] = list(job.get("result") or [])
    return view


@router.get("/jobs/{job_id}/export.xlsx")
def export_job_xlsx(
    job_id: str,
    paper_ids: str | None = None,
    species: str | None = None,
    panel_ids: str | None = None,
    search: str | None = None,
    _auth: None = Depends(require_api_key),
):
    """Download a multi-sheet .xlsx for one job.

    Round 24: the user requested an Excel export that captures
    ALL data (Round 23 CSV is one sheet; this endpoint produces
    5 sheets — panels, geology_contexts, localities,
    paleo_coordinates, legend). The endpoint streams the bytes
    via ``StreamingResponse`` so a 10⁵-row workbook doesn't
    block the worker thread.

    Sheets are produced by ``rlpe.exporters.xlsx.write_xlsx``
    which already sanitises formula-injection (CWE-1236) and
    uses ``openpyxl`` (transitive via the install env at
    version 3.1.5).

    audit 2026-08-17 (WEB-B5): the optional ``paper_ids`` /
    ``species`` / ``panel_ids`` / ``search`` query parameters
    row-filter the panels sheet so the .xlsx download can mirror
    the operator's UI filter (without these, the export always
    produced the full job and silently disagreed with the
    visible table). Each list param is comma-separated; values
    are matched case-insensitively. ``search`` does a substring
    match across paper_id, species, panel_id, figure_id, the
    caption_snippet and the first geology-link's
    formation/locality/country/age/lithology.
    """
    job = _compat.RESULT_CACHE.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") not in {"done", "partial"}:
        raise HTTPException(
            status_code=409,
            detail=f"Job {job_id} is not finished (status={job.get('status')})",
        )
    if not job.get("result"):
        raise HTTPException(status_code=404, detail=f"Job {job_id} has no result")
    # Parse comma-separated filters into Python lists. Empty / None
    # entries are dropped so a ``?paper_ids=&species=`` request
    # behaves the same as no filter at all.
    paper_id_list = _compat._split_csv(paper_ids)
    species_list = _compat._split_csv(species)
    panel_id_list = _compat._split_csv(panel_ids)
    search_term = (search or "").strip().lower()
    try:
        from ...exporters.xlsx import write_xlsx

        def _panel_filter(p: dict[str, Any]) -> bool:
            # Audit 2026-09-06 (A7): paper/species/panel filters are now
            # case-insensitive, matching the endpoint docstring's claim
            # (the free-text search_term already lowercased its blob).
            if paper_id_list and str(p.get("paper_id") or "").casefold() not in {
                s.casefold() for s in paper_id_list
            }:
                return False
            if species_list and str(p.get("species") or "").casefold() not in {
                s.casefold() for s in species_list
            }:
                return False
            if panel_id_list and str(p.get("panel_id") or "") not in panel_id_list:
                return False
            if search_term:
                # audit 2026-10-22: the field set MUST mirror the
                # frontend's ``filterRows`` (``web/js/app.js``), which
                # searches paper_id / species / panel_id / figure_id /
                # the first geology link's fields / caption_snippet.
                # ``caption_snippet`` was missing here, so a search
                # term that only occurred in a caption exported ZERO
                # rows while the on-screen table showed the matches
                # — the classic "what I see is not what I get" bug.
                blob = " ".join(
                    str(x or "").lower()
                    for x in [
                        p.get("paper_id"),
                        p.get("species"),
                        p.get("panel_id"),
                        p.get("figure_id"),
                        p.get("caption_snippet"),
                    ]
                )
                md = p.get("metadata") or {}
                gl0 = (
                    (md.get("geology_links") or [{}])[0]
                    if isinstance(md.get("geology_links"), list) and md.get("geology_links")
                    else {}
                )
                if isinstance(gl0, list):
                    gl0 = gl0[0] if gl0 else {}
                blob += " " + " ".join(
                    str(x or "").lower()
                    for x in [
                        gl0.get("formation"),
                        gl0.get("locality"),
                        gl0.get("country"),
                        gl0.get("age"),
                        gl0.get("chronostratigraphy"),
                        gl0.get("lithology"),
                    ]
                )
                if search_term not in blob:
                    return False
            return True

        # 2026-12-13: only forward the paper-level views the job actually
        # carries. write_xlsx falls back to the panels
        # metadata.geology_links when a key is absent; always supplying an
        # empty list defeated that fallback, so a job reloaded from disk
        # exported three empty sheets even though its rows carried links.
        run_output: dict[str, Any] = {"panels": job["result"]}
        for _view_key in ("geology_contexts", "localities", "paleo_coordinates"):
            # 2026-12-14: an empty collection is treated as absent so the
            # exporter fallback still runs; otherwise the jobs that carry
            # [] exported three empty sheets.
            if job.get(_view_key):
                run_output[_view_key] = job[_view_key]
        xlsx_bytes = write_xlsx(run_output, panel_filter=_panel_filter)
    except Exception as exc:
        logger.exception("xlsx export failed for %s", job_id)
        raise HTTPException(
            status_code=500,
            detail=f"xlsx export failed: {exc}",
        ) from exc

    # Round 24: use the paper_id + job_id for the filename so
    # multiple exports land in different files.
    paper_id = (job.get("result", [{}])[0] or {}).get("paper_id", job_id[:8])
    # audit 2026-08-19 phase 1e (M-3): whitelist paper_id before
    # splicing it into a Content-Disposition header. Without this
    # a malicious paper_id (CR/LF, path-traversal, quotes) lets
    # the caller inject arbitrary response headers or coerce the
    # browser to write to a sensitive path.
    safe_paper_id = re.sub(r"[^\w.\-]", "_", str(paper_id)) or "job"
    filename = f"rlpe_{safe_paper_id}_{job_id[:8]}.xlsx"

    # ``media_type`` for .xlsx is the OOXML spec:
    # application/vnd.openxmlformats-officedocument.spreadsheetml.sheet
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _split_csv(
    raw: str | None,
    *,
    max_items: int = 1000,
    field_name: str = "csv",
) -> list[str]:
    """Split a comma-separated query parameter into a clean list.

    audit 2026-08-17 (WEB-B5): trim whitespace, drop empties, return
    an empty list for ``None`` so callers can do
    ``if my_list and ...`` without an extra None-check.

    audit 2026-08-19 phase 6b (NIT-1): ``max_items`` caps the result to
    prevent DoS via attacker-controlled huge CSV (e.g. ``?paper_ids=a,b,c,...
    with 10**6 entries``); ``field_name`` is included in the 400 detail
    so the operator can tell which query parameter was rejected.
    """
    if not raw:
        return []
    out = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if len(out) > max_items:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{field_name} has {len(out)} items; max is {max_items}. "
                "Narrow your query or split the request."
            ),
        )
    return out


@router.post("/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    _auth: None = Depends(require_api_key),
):
    """Cancel a pending or running job.

    Returns ``was_running`` (True if the job was already past the "queued"
    state when cancelled) and ``cancelled_at`` (ISO timestamp) so the UI
    can distinguish "user cancel" from "server auto-cancel" and show a
    sensible toast.
    """
    # All the read-check-write sequences below touch shared cache
    # state, and the heartbeat thread / progress callback / fallback
    # popup worker can be writing to the same per-job dict at the
    # same moment we are. Hold ``RESULT_LOCK`` for the whole cancel
    # sequence so the status flip + FALLBACK_PENDING release are
    # atomic with respect to the worker thread.
    with _compat.RESULT_LOCK:
        job = _compat.RESULT_CACHE.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] not in {"queued", "running", "awaiting_user_decision"}:
            raise HTTPException(status_code=400, detail="Cannot cancel a finished job")
        was_running = job["status"] == "running"
        job["status"] = "cancelled"
        job["cancelled_at"] = datetime.now().isoformat()
        # If the pipeline is currently blocked in _web_fallback_popup
        # waiting on a user decision, release the event so the popup
        # returns the default action immediately. Without this, the
        # popup's 5-minute timeout keeps the worker thread alive even
        # though the user has already decided to abort.
        pending = _compat.FALLBACK_PENDING.get(job_id)
        if pending is not None:
            ev = pending.get("event")
            if ev is not None:
                ev.set()
            _compat.FALLBACK_PENDING.pop(job_id, None)
    return {
        "status": "cancelled",
        "job_id": job_id,
        "was_running": was_running,
        "cancelled_at": job["cancelled_at"],
    }


def _is_relative_to(p: Path, base: Path) -> bool:
    """Compat helper: True if p is the same as or under base."""
    try:
        p.relative_to(base)
        return True
    except ValueError:
        return False


def _resolve_job_root(job_id: str) -> Path | None:
    """Return the on-disk root directory for a job, or None if not found."""
    job = _compat.RESULT_CACHE.get(job_id)
    if not job:
        return None
    # Prefer the recorded root (used by jobs loaded from disk);
    # fall back to WORK_DIR/job_id for normal uploaded jobs.
    if job.get("_root"):
        return Path(job["_root"]).resolve()
    return (_compat.WORK_DIR / job_id).resolve()


def _purge_job(job_id: str, delete_files: bool) -> dict[str, Any]:
    """Delete a single job. Returns a per-job status dict.

    Lock discipline (audit 2026-08-01 W1 / M17):

    ``RESULT_LOCK`` is a SINGLE GLOBAL lock shared across all job IDs.
    The Phase 54 implementation held it across ``root.rglob + rmtree``,
    so deleting an 80k-file / 20 GB job blocked every other ``/jobs/*``
    endpoint for the rmtree duration. We now only hold the lock for
    the cheap / short state-machine reads and the final cache-pop. File
    ops run LOCK-FREE so other endpoints stay responsive while the
    directory is being walked + deleted.
    """
    # (a) SHORT critical section: state validation + snapshot of fields
    # the slow file ops below need.
    with _compat.RESULT_LOCK:
        job = _compat.RESULT_CACHE.get(job_id)
        if not job:
            return {"job_id": job_id, "status": "not_found"}
        # Refuse to delete a running OR queued job. For "running": the
        # background thread is still alive and will keep writing to
        # RESULT_CACHE[job_id] (heartbeat, progress, status transitions,
        # final result). Popping the entry from under it surfaces as
        # KeyError in the worker thread — and the except handler in
        # _run_job also reads from RESULT_CACHE[job_id], so the failure
        # propagates as an unhandled error. For "queued": the background
        # task is scheduled but hasn't started yet; when it does, its
        # first line of work is `RESULT_CACHE[job_id]["status"] =
        # "running"`, which raises KeyError on the deleted entry, then the
        # except handler tries the same write and raises again.
        # For "awaiting_user_decision": the background thread is BLOCKED
        # inside ``_web_fallback_popup`` waiting on an event. Popping the
        # cache entry under it releases the wait (via the "if jid not in
        # FALLBACK_PENDING" check) but the thread will then return to
        # ``_apply_gemma_with_fallback`` and eventually try to write back
        # to ``RESULT_CACHE[job_id]`` — KeyError. To safely delete, the
        # user must cancel the job first (which sets status="cancelled");
        # the worker thread sees this in its progress callback, raises
        # _JobCancelledError, and exits cleanly.
        if job.get("status") in {"running", "queued", "awaiting_user_decision"}:
            return {
                "job_id": job_id,
                "status": "refused",
                "error": (
                    f"Job is currently {job.get('status')}; cancel it first via "
                    f"/jobs/{job_id}/cancel, then delete."
                ),
            }
        if job.get("status") == "cancelled":
            # audit 2026-07-31: cancellation is cooperative — the
            # worker thread may still be mid-API-call right after the
            # cancel, so rmtree under it would delete files it is
            # about to write. After a grace period the worker has
            # surely exited (its progress callback raises
            # _JobCancelledError on the next tick) and deletion is
            # safe. Without the grace period, cancelled jobs could
            # NEVER be deleted (their status never changes again) —
            # the UI dead-locked on cleanup.
            try:
                cancelled_at = datetime.fromisoformat(job.get("cancelled_at") or "")
            except (ValueError, TypeError):
                cancelled_at = None
            if cancelled_at is None or (datetime.now() - cancelled_at).total_seconds() < 30:
                return {
                    "job_id": job_id,
                    "status": "refused",
                    "error": (
                        "Job was just cancelled; the worker may still be "
                        "exiting. Try again in a few seconds."
                    ),
                }
        # Snapshot the on-disk root + the original PDF (D19) BEFORE
        # releasing the lock so a concurrent state mutation (e.g.
        # /resume) cannot shift the root out from under us mid-rmtree.
        cached_root_str = job.get("_root")
        upload_filename = job.get("filename") or ""
        # audit 2026-08-01 W1 / M17: we POP the cache entry BEFORE the
        # slow file ops. If a worker tries to write back during rmtree
        # it'll KeyError, exactly like the old behaviour, but
        # ``/jobs/{id}/status`` (which is the endpoint every UI polls)
        # will see 404 immediately and stop hammering us.
        _compat.RESULT_CACHE.pop(job_id, None)
        _compat.FALLBACK_PENDING.pop(job_id, None)
        # Keep the deletion across a restart even when the files stay.
        # 2026-12-14: never record a CLI-derived id. cli_<md5(path)> names
        # the SHARED work/ directory, not one run, so a tombstone for it
        # would hide every future CLI result forever.
        if not job_id.startswith("cli_"):
            _compat._remember_deleted_job(job_id)

    # (b) Lock-free file operations. At worst this races with a worker
    # whose ``_run_job`` hasn't entered the pre-flight cancel check
    # yet, but the cancel-check + the new cache-pop above means the
    # worker either sees the entry (and proceeds safely; its _root is
    # untouched) or sees ``not_found`` (and exits via the pre-flight
    # branch in ``delete_job`` further below). Directory deletions are
    # captured locally so
    # we don't re-read RESULT_CACHE.
    files_removed = False
    bytes_freed = 0
    cli_loaded = False
    cleanup_error: str | None = None
    if delete_files:
        # D19: also drop the original uploaded PDF in ``UPLOAD_DIR``
        # (in addition to the job's working dir). Previously a job
        # cancelled pre-flight, or one whose upload was orphaned by a
        # server restart while the queue was non-empty, left the PDF
        # behind forever. The file is named ``<job_id>_<safe_filename>``
        # in ``upload_pdf`` (above, in the same module); we glob by
        # prefix so a missing/renamed filename still gets cleaned.
        for pdf in _compat.UPLOAD_DIR.glob(f"{job_id}_*"):
            try:
                bytes_freed += pdf.stat().st_size
                pdf.unlink()
                files_removed = True
            except Exception as exc:
                cleanup_error = str(exc)

        if cached_root_str:
            root = Path(cached_root_str).resolve()
            if root.exists():
                # Refuse to delete CLI-loaded jobs' files. Those jobs were
                # discovered by ``_load_existing_jobs_from_disk`` from a
                # previous ``rlpe.cli`` run whose on-disk layout lives at
                # ``APP_ROOT/work`` — a DIRECTORY SHARED ACROSS ALL CLI
                # RUNS. The previous code allowed ``shutil.rmtree(root)``
                # to wipe the entire dev work/ tree (including any
                # unrelated CLI runs the user has done since the server
                # started). For CLI-loaded jobs we drop the in-memory
                # cache entry but leave the on-disk files alone; the user
                # can still delete them from a normal shell.
                if root == (_compat.APP_ROOT / "work").resolve():
                    cli_loaded = True
                else:
                    # Only allow deletion under known safe roots.
                    safe_roots = [_compat.WORK_DIR.resolve()]
                    if not any(_is_relative_to(root, sr) for sr in safe_roots):
                        return {
                            "job_id": job_id,
                            "status": "refused",
                            "error": f"root {root} not under safe dirs",
                        }
                    if cleanup_error is None:
                        try:
                            # Compute size before deletion for reporting.
                            # 2026-12-14: a hard-linked PDF shares its
                            # bytes with the blob store, so counting it
                            # here would overstate what this delete freed.
                            # Only unshared files count.
                            for _f in root.rglob("*"):
                                try:
                                    if not _f.is_file():
                                        continue
                                    _st = _f.stat()
                                    if _st.st_nlink > 1:
                                        continue
                                    bytes_freed += _st.st_size
                                except OSError:
                                    continue
                            shutil.rmtree(root)
                            files_removed = True
                            # Reclaim blobs whose last job link just went
                            # away. The sweep is bounded by link count and
                            # a one-hour grace window, so a paper the user
                            # is about to re-upload is not re-copied.
                            try:
                                _swept, _freed = file_store.sweep_unreferenced(_compat.PDF_BLOB_DIR)
                                if _swept:
                                    logger.info(
                                        "blob sweep freed %d PDF blob(s), %d bytes",
                                        _swept,
                                        _freed,
                                    )
                            except OSError:
                                logger.debug("blob sweep failed", exc_info=True)
                        except Exception as exc:
                            cleanup_error = str(exc)
                    else:
                        # D19 stage already failed; skip the rmtree so the
                        # user sees ONE error rather than two competing
                        # ones.
                        pass
        # Suppress the unused-variable lint; ``upload_filename`` is
        # snapshotted so a re-read of RESULT_CACHE isn't needed.
        _ = upload_filename
    if cleanup_error is not None:
        return {
            "job_id": job_id,
            "status": "file_error",
            "error": cleanup_error,
        }
    return {
        "job_id": job_id,
        # ``deleted`` = removed from cache. For CLI-loaded jobs we
        # additionally set ``files_skipped`` so the UI can surface
        # "removed from list, but on-disk files preserved (shared
        # with other CLI runs)" rather than a confusing generic
        # success toast.
        "status": "deleted",
        "files_removed": files_removed,
        "files_skipped": cli_loaded and delete_files,
        "bytes_freed": bytes_freed,
    }


@router.delete("/jobs/{job_id}")
def delete_job(
    job_id: str,
    delete_files: bool = True,
    _auth: None = Depends(require_api_key),
):
    """Delete a single job. Use ``?delete_files=false`` to keep on-disk data."""
    return _compat._purge_job(job_id, delete_files=delete_files)


@router.post("/jobs/batch-delete")
def batch_delete_jobs(
    req: BatchDeleteRequest,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Delete multiple jobs in one call. Returns a per-job status list."""
    if not req.job_ids:
        raise HTTPException(status_code=400, detail="job_ids must not be empty")
    # The ``max_length=200`` on ``BatchDeleteRequest.job_ids``
    # (declared just below) already enforces the upper bound; Pydantic
    # raises 422 before this function runs. The previous redundant
    # ``len(req.job_ids) > 200`` check here was dead code (Phase F-3 NIT).
    # audit 2026-08-01 W1 / M17: serial rmtree across 200 jobs would
    # block for many minutes on a small VPS. Now ``_purge_job`` keeps
    # ``RESULT_LOCK`` only during the short state-machine read + final
    # cache-pop, so it's safe to run several in parallel. Each
    # ``_purge_job`` call touches the lock for <1ms (only the small
    # read + pop), so 4 workers in parallel complete in roughly
    # ceil(N/4) * single-time rather than N * single-time.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda jid: _purge_job(jid, delete_files=req.delete_files),
                req.job_ids,
            )
        )
    return {
        "delete_files": req.delete_files,
        "requested": len(req.job_ids),
        "deleted": sum(1 for r in results if r["status"] == "deleted"),
        "files_removed_count": sum(1 for r in results if r.get("files_removed")),
        "bytes_freed": sum(r.get("bytes_freed", 0) for r in results),
        "results": results,
    }


@router.get("/jobs/{job_id}/llm-fallback")
@router.get("/jobs/{job_id}/MiniMax-fallback", include_in_schema=False, deprecated=True)
def get_llm_fallback(
    job_id: str,
    # Audit 2026-09-01 (architectural P1 #22): the GET counterpart of
    # the decision endpoint must enforce the same API-key auth as the
    # POST counterpart below — the GET reveals the same error_info
    # payload (including backend failure messages) and lets any LAN
    # caller probe job state. The POST already used
    # ``Depends(require_api_key)``; the GET silently did not.
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Frontend polls this endpoint to detect when LLM API needs a user decision."""
    # Phase 54 audit: B5 — hold ``RESULT_LOCK`` around the read so we
    # can't race ``cancel_job`` (which pops under the same lock) or
    # ``_web_fallback_popup`` (which inserts under the same lock).
    # Without the lock, the dict.get is GIL-atomic for the single key,
    # but the subsequent ``pending.get("error_info", {})`` reads other
    # fields on the returned value — if cancel pops the entry between
    # those two reads, the response is a mix of pre- and post-pop state.
    # ``dict(pending)`` snapshots the values so the response is consistent
    # even if the entry is mutated by the worker thread while we are
    # serialising it.
    #
    # Phase F-3-E NIT-4: opportunistic stale-pending cleanup. The
    # frontend polls this endpoint every ``_WS_POLL_INTERVAL_SEC``
    # (0.5s), so we piggyback a TTL sweep here rather than spawning a
    # dedicated background thread. The sweep is O(N) over the
    # ``FALLBACK_PENDING`` dict and runs under the same lock, so it's
    # safe and bounded by the number of jobs in flight.
    # ``_purge_stale_fallback_pending`` acquires RESULT_LOCK itself. Calling
    # it while already holding this non-reentrant lock deadlocked every poll.
    _compat._purge_stale_fallback_pending()
    with _compat.RESULT_LOCK:
        pending = _compat.FALLBACK_PENDING.get(job_id)
        if not pending:
            return {"status": "none", "job_id": job_id}
        snapshot = {
            "error_info": dict(pending.get("error_info", {})),
        }
    return {
        "status": "awaiting_decision",
        "job_id": job_id,
        "error_info": snapshot["error_info"],
        "options": ["gemma4", "rules", "stop", "retry"],
    }


@router.post("/jobs/{job_id}/llm-fallback")
@router.post("/jobs/{job_id}/MiniMax-fallback", include_in_schema=False, deprecated=True)
def post_llm_fallback(
    job_id: str,
    req: FallbackDecisionRequest,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Frontend posts the user's choice; releases the pipeline."""
    if req.action not in {"gemma4", "rules", "stop", "retry"}:
        raise HTTPException(status_code=400, detail=f"Invalid action: {req.action}")
    # Hold ``RESULT_LOCK`` across the read of FALLBACK_PENDING and
    # the subsequent decision write + status flip so we can't race
    # cancel_job (which would pop the entry under the same lock).
    with _compat.RESULT_LOCK:
        pending = _compat.FALLBACK_PENDING.get(job_id)
        if not pending:
            raise HTTPException(status_code=404, detail="No pending fallback for this job.")
        pending["decision"] = req.action
        ev = pending.get("event")
        if ev is not None:
            ev.set()
        # Restore status to running
        if job_id in _compat.RESULT_CACHE:
            _compat.RESULT_CACHE[job_id]["status"] = "running"
    return {"status": "ok", "job_id": job_id, "action": req.action}

