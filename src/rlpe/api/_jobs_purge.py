"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import file_store
from . import _compat

if TYPE_CHECKING:
    from .routers.jobs import Any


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
    from .routers.jobs import _is_relative_to

    logger = logging.getLogger("rlpe.api")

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
