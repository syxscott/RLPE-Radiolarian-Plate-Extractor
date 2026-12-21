from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote as _url_unquote

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        Depends,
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

from ...export import _atomic_write_text
from ...review_match import row_matches_correction
from ...utils import ensure_dir

_compat = _importlib.import_module("rlpe.api._compat")

from fastapi import APIRouter

router = APIRouter()

from ..schemas import DeleteRowsRequest, ResultRecord, ReviewCorrection
from ..security import require_api_key


@router.post("/review/correction")
def submit_correction(
    payload: ReviewCorrection,
    _auth: None = Depends(require_api_key),
):
    corrections_dir = ensure_dir(_compat.WORK_DIR / "corrections")
    target = corrections_dir / "corrections.jsonl"
    # audit 2026-08-01 W1 / D9 — rotate the corrections log before
    # appending if it has grown past 1 MB. Without rotation a long-
    # running server accumulates one unbounded ``corrections.jsonl``
    # that becomes slow to grep and impossible to inspect. Keep at
    # most 5 historical rotations: ``corrections.jsonl``,
    # ``corrections.jsonl.1`` ... ``corrections.jsonl.5``. The newest
    # rotation is ``.1`` (Python's ``logging.handlers.RotatingFileHandler``
    # convention).
    MAX_BYTES = 1024 * 1024
    KEEP = 5
    try:
        if target.exists() and target.stat().st_size > MAX_BYTES:
            # Drop the oldest if it's still around.
            oldest = target.with_suffix(target.suffix + f".{KEEP}")
            if oldest.exists():
                oldest.unlink()
            # Shift .N -> .(N+1) from the top down.
            for i in range(KEEP - 1, 0, -1):
                src = target.with_suffix(target.suffix + f".{i}")
                if src.exists():
                    src.rename(target.with_suffix(target.suffix + f".{i + 1}"))
            # Rename current -> .1
            target.rename(target.with_suffix(target.suffix + ".1"))
    except Exception:
        # Rotation is best-effort; never let a rotate failure block
        # the user's submission. The next request will retry.
        logger.exception("corrections.jsonl rotation failed")
    row = {**payload.model_dump(), "timestamp": datetime.now().isoformat()}
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # audit 2026-08-05 (Fill Gaps): if the caller asked to flip
    # ``image_verified``, mutate the in-memory RESULT_CACHE so the
    # next /results read returns the updated value. We persist via
    # the corrections.jsonl row above (already written) so a server
    # restart can replay it; no separate run_output rewrite is
    # needed for the cache hit, which keeps this handler fast and
    # avoids touching the immutable matches.jsonl artefact.
    # 2026-12-13: the flip is now persisted to the job's matches.jsonl
    # too. The old comment claimed a server restart could replay the
    # corrections file, but nothing on the startup path ever read it,
    # so every human verification vanished on restart.
    applied: int | None = None
    if payload.image_verified is not None:
        applied = _compat._flip_image_verified_in_cache(payload)
    # 2026-12-14 (P2-6): this used to be ``str(target)``, i.e. the server's
    # absolute path (``...\\service_work\\corrections\\corrections.jsonl``),
    # which let a client enumerate the deployment layout and the account
    # name. The file name identifies the log well enough for the UI.
    response_body: dict[str, Any] = {"status": "ok", "saved_to": target.name}
    if applied is not None:
        response_body["image_verified_applied"] = applied
        if applied == 0:
            # 2026-12-14: the flag used to return 200 while nothing was
            # marked. Say so instead of letting the caller believe the
            # human verification landed.
            response_body["status"] = "saved_only"
            response_body["warning"] = (
                "no cached result row matched this correction; the flag was "
                "recorded in corrections.jsonl but not applied to any row"
            )
    return response_body


def _flip_image_verified_in_cache(payload: ReviewCorrection) -> int:
    """Flip ``image_verified`` for every (paper_id, figure_id, panel_path)
    tuple across all loaded RESULT_CACHE entries that matches.

    Returns the count of mutated rows so the caller / tests can assert
    it worked. Audit 2026-08-05 (Fill Gaps): the v1.1.0 schema field
    ``PanelRecord.image_verified`` is HUMAN-controlled; this helper
    is the single point where human review actions land on the
    cache.

    2026-10-24 (frontend audit F1): every production writer stores
    ``entry["result"]`` as a LIST of panel rows — ``_run_job`` assigns
    ``normalized_rows`` and the disk loader assigns ``rows``. The old
    code only accepted ``{"panels": [...]}`` dicts, so the isinstance
    guard skipped every real job and the flip silently matched
    NOTHING: /results never reflected a verification until the next
    pipeline run replayed corrections.jsonl. The list is now the
    primary shape; the dict-with-"panels" form is still accepted
    (legacy callers / the original 2026-08-05 fixtures used it).

    2026-12-14 (audit api P1-1 / P1-3): the job scope is now REQUIRED
    and the whole read-modify-write - including the ``matches.jsonl``
    rewrite - runs under ``RESULT_LOCK``. See the two comments in the
    body for the trigger of each change.
    """
    flipped = 0
    target_panel = _compat._panel_basename(payload.panel_path)
    target_panel_id = str(payload.panel_id) if payload.panel_id else ""
    # 2026-12-13: a web correction always carries a panel id or a path.
    # With neither we cannot tell which row the operator meant, and the
    # old behaviour (flip every panel of the figure) silently verified
    # rows the user never saw. Require an identifier.
    if not target_panel and not target_panel_id:
        return 0
    # 2026-12-14 (audit api P1-1): the job scope is now REQUIRED. A panel
    # id is only unique inside one job, so the previous fallback - a full
    # RESULT_CACHE scan - also flipped the matching row of every unrelated
    # job: the same PDF uploaded twice, or two papers whose captions both
    # read "Fig. 1 / 1". The polluted bit then rode along in THOSE jobs'
    # own matches.jsonl rewrites, so a later delete/reload of an innocent
    # job permanently recorded a verification the operator never made.
    # With no job id and no /jobs/<id>/files/ URL the row's owner is
    # unprovable, so refuse instead of guessing. The caller sees
    # image_verified_applied == 0 and the "saved_only" warning - the same
    # contract as the missing-identifier branch above.
    scope = (payload.job_id or "").strip() or _compat._job_id_from_files_url(payload.panel_path)
    if not scope:
        logger.warning(
            "review correction has no job scope; image_verified not applied "
            "(paper_id=%s figure_id=%s panel_id=%s panel_path=%s)",
            payload.paper_id,
            payload.figure_id,
            target_panel_id or "-",
            payload.panel_path or "-",
        )
        return 0
    # 2026-12-14 (audit api P1-3): the read-modify-write below is one
    # critical section. The previous code read entry["result"] with no
    # lock and then rewrote matches.jsonl from that snapshot, so an
    # interleaved DELETE /results/batch rewrote the file with the rows it
    # had just removed (resurrection on the next restart); the opposite
    # order silently dropped the human verification (last writer wins).
    # RESULT_LOCK is a plain (non-reentrant) lock: this helper must never
    # be called while the caller already holds it.
    with _compat.RESULT_LOCK:
        entry = _compat.RESULT_CACHE.get(scope)
        if not isinstance(entry, dict):
            return 0
        result = entry.get("result")
        if isinstance(result, dict):
            panels = result.get("panels") or []
        elif isinstance(result, list):
            panels = result
        else:
            return 0
        # 2026-12-14 (P2-10): the match predicate is shared with the
        # pipeline's corrections replay (``rlpe.review_match
        # .row_matches_correction``). The two sides used to be hand-copied and
        # had already diverged once, so one correction could apply to the live
        # view and silently miss on the next run.
        correction = payload.model_dump()
        for panel in panels:
            if not isinstance(panel, dict):
                continue
            if not row_matches_correction(
                correction,
                paper_id=str(panel.get("paper_id") or ""),
                figure_id=str(panel.get("figure_id") or ""),
                panel_id=str(panel.get("panel_id") or ""),
                panel_name=_compat._panel_basename(panel.get("panel_path")),
            ):
                continue
            meta = panel.get("metadata") or {}
            meta["image_verified"] = bool(payload.image_verified)
            panel["metadata"] = meta
            flipped += 1
        if not flipped:
            return 0
        # Rewrite the job's matches.jsonl from the list just mutated, with
        # the lock still held so a concurrent delete cannot interleave
        # between our snapshot and our write.
        _compat._persist_results_to_disk(scope, entry.get("_root"), list(panels))
    return flipped


@router.get("/results")
def get_results(
    limit: int = 500,
    offset: int = 0,
    _auth: None = Depends(require_api_key),
) -> list[ResultRecord]:
    """Get all accumulated results from completed jobs.

    Round 23 audit: this endpoint previously returned the FULL
    result set with no pagination. With 1000+ panels across many
    jobs, the response could be huge (causing frontend lag or
    timeouts). The new ``?limit=N&offset=M`` query params enable
    pagination. ``limit`` is capped at 5000 to prevent abuse.

    2026-10-24 (frontend audit F15): the rows are iterated in
    RESULT_CACHE INSERTION order (jobs in the order the cache learned
    them; rows in the order the pipeline produced them). That order
    is stable within a request sequence as long as no job is added
    or deleted BETWEEN two page fetches — an interleaved job
    deletion shifts later pages and can duplicate or skip rows at a
    page boundary. The previous docstring claimed a
    (job_id, paper_id, figure_id, panel_id) sort that the
    implementation never performed; if global-sort stability ever
    becomes a contract, sort the collected rows before paginating
    (materialising every row per request) — not done today because
    the common case (frontend pulling pages back-to-back) is already
    consistent. The response headers are NOT extended with a
    total-count link because computing it would require walking all
    rows anyway; the frontend asks for the next page until an empty
    page is returned (length 0) — implicit pagination.
    """
    # Round 23 audit: clamp limit/offset to safe ranges.
    # Phase 6b NIT-2: replaced silent clamp with strict validation —
    # negative / zero / over-cap values are 400s so the caller learns
    # about the bad input instead of getting a quietly-truncated
    # response. ``limit=0`` was a no-op (returned []) so it is rejected.
    try:
        limit_i = int(limit)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"limit must be an integer, got {limit!r}")
    try:
        offset_i = int(offset)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"offset must be an integer, got {offset!r}")
    if limit_i < 1 or limit_i > 5000:
        raise HTTPException(
            status_code=400,
            detail=f"limit must be between 1 and 5000, got {limit_i}",
        )
    if offset_i < 0:
        raise HTTPException(
            status_code=400,
            detail=f"offset must be >= 0, got {offset_i}",
        )
    limit = limit_i
    offset = offset_i
    results: list[_compat.ResultRecord] = []
    skipped = 0  # rows skipped before reaching the offset window
    with _compat.RESULT_LOCK:
        items = [(job_id, dict(job)) for job_id, job in _compat.RESULT_CACHE.items()]
    # Whitelist the row fields the public schema knows about. The
    # pipeline writes additional internal fields (panel_local_path,
    # diagnostic flags, ...) that are not part of the API contract
    # and would either inflate the response or trip future strict
    # parsers downstream. ``ResultRecord.model_fields`` is the
    # authoritative list — keeping the filter here means adding a
    # new field to the schema is the only change needed.
    allowed = set(_compat.ResultRecord.model_fields.keys()) - {"job_id", "row_id"}
    for job_id, job in items:
        if job.get("status") not in {"done", "partial"} or not job.get("result"):
            continue
        seen_rows: dict[str, int] = {}
        for row_index, row in enumerate(job["result"]):
            if not isinstance(row, dict):
                continue
            # 2026-12-14: number the content-fingerprint occurrences
            # BEFORE the offset skip. Counting per page would hand the
            # same row a different row_id on every page and
            # ``delete_results_batch`` numbers occurrences over the
            # whole job, so a row selected on page 2 either deleted a
            # sibling or came back not_found.
            occurrence: int | None = None
            if not row.get("panel_id") and not row.get("bbox"):
                digest = _compat._row_fingerprint(row)
                occurrence = seen_rows.get(digest, 0)
                seen_rows[digest] = occurrence + 1
            # Skip the first ``offset`` rows so callers can paginate.
            if skipped < offset:
                skipped += 1
                continue
            if limit is not None and len(results) >= limit:
                # Reached the requested page size; bail out early so
                # we don't build a 10000-row response when the
                # caller only asked for 500.
                return results
            filtered = {k: v for k, v in row.items() if k in allowed}
            # ``paper_id`` and ``figure_id`` are required fields;
            # if a sanitiser ever produces a row missing them,
            # skip rather than 500 the whole endpoint.
            if "paper_id" not in filtered or "figure_id" not in filtered:
                continue
            # confidence is required (non-optional float). Default
            # to 0.0 so a partial row still serialises.
            filtered.setdefault("confidence", 0.0)
            # Inject the synthetic row_id so the frontend can
            # address rows for /results/batch DELETE. ``occurrence``
            # was computed above, before the pagination skip.
            filtered["row_id"] = _compat._row_id(job_id, row, row_index, occurrence)
            try:
                results.append(_compat.ResultRecord(job_id=job_id, **filtered))
            except Exception as exc:
                logger.warning(
                    "Skipping malformed result row in job=%s: %s",
                    job_id,
                    exc,
                )
    return results


def _row_fingerprint(row: dict[str, Any]) -> str:
    """Content digest for a row that carries neither panel_id nor bbox."""

    import hashlib

    marker = chr(31).join(
        str(row.get(key) or "")
        for key in (
            "paper_id",
            "figure_id",
            "species",
            "label_text",
            "caption_snippet",
            "panel_path",
            "confidence",
        )
    )
    return hashlib.sha1(marker.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def _row_id(
    job_id: str,
    row: dict[str, Any],
    index: int | None = None,
    occurrence: int | None = None,
) -> str:
    """Stable identifier for one result row.

    The default key is ``(job_id, paper_id, figure_id, panel_id)``
    which is unique per (job, panel). When ``panel_id`` is missing
    (LLM-first paths, panel_index=None, caption parser gave up),
    the figure might still contain multiple distinct rows; we fall
    back to ``bbox`` so two panels in the same figure that lack a
    panel id are still distinguishable. The last resort is the row's
    content fingerprint plus its occurrence among identical rows, which
    stays valid when a sibling row is deleted.
    """
    panel_id = row.get("panel_id")
    if panel_id:
        return f"{job_id}:{row.get('paper_id', '')}:{row.get('figure_id', '')}:{panel_id}"
    bbox = row.get("bbox")
    if bbox:
        return (
            f"{job_id}:{row.get('paper_id', '')}:{row.get('figure_id', '')}:"
            f"bbox:{','.join(str(v) for v in bbox)}"
        )
    # 2026-12-13: duplicate rows used to collapse onto one hash id, so
    # selecting one row deleted every copy.
    # 2026-12-14: a positional key is not stable - deleting one row shifts
    # every later index, so an id captured before that delete removed a
    # DIFFERENT row. Key on the content plus the row's occurrence among
    # identical rows instead; both survive a sibling deletion.
    if occurrence is not None:
        return (
            f"{job_id}:{row.get('paper_id', '')}:{row.get('figure_id', '')}:"
            f"fp:{_compat._row_fingerprint(row)}:{occurrence}"
        )
    if index is not None:
        return f"{job_id}:{row.get('paper_id', '')}:{row.get('figure_id', '')}:row:{index}"
    import hashlib

    blob = repr(sorted(row.items())).encode("utf-8")
    digest = hashlib.sha1(blob, usedforsecurity=False).hexdigest()[:12]
    return f"{job_id}:{row.get('paper_id', '')}:{row.get('figure_id', '')}:hash:{digest}"


def _restore_panel_paths(
    job_id: str, root: Path, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return copies of rows with browser URLs mapped back to paths.

    The in-memory cache stores panel_path as /jobs/<id>/files/... so the
    browser can fetch it. matches.jsonl is a filesystem artefact:
    downstream consumers (GUI preview, CLI export, the converters) open
    the value directly. Writing the URL back made every remaining row of
    that job unreadable on disk.
    """

    prefix = f"/jobs/{job_id}/files/"
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            out.append(row)
            continue
        copy = dict(row)
        raw = copy.get("panel_path")
        if isinstance(raw, str) and raw.startswith(prefix):
            local = copy.get("panel_local_path")
            if isinstance(local, str) and local:
                copy["panel_path"] = local
            else:
                rel = _url_unquote(raw[len(prefix) :])
                try:
                    copy["panel_path"] = str((root / rel).resolve())
                except (OSError, ValueError):
                    copy["panel_path"] = rel
        out.append(copy)
    return out


def _persist_results_to_disk(job_id: str, root_str: str | None, rows: list[dict[str, Any]]) -> bool:
    """Rewrite ``matches.jsonl`` for ``job_id`` from the in-memory ``rows``.

    audit 2026-08-01 W1 / M19: returns True iff a file was actually
    re-written. ``DELETE /results`` and ``DELETE /results/batch``
    mutate ``job["result"]`` in memory; this helper makes the
    deletion survive a server restart.

    Behaviour:

    - If the job has no recorded ``_root`` (in-memory-only job), skip.
    - If the job's root does not contain an ``output/manifests`` dir,
      skip (the job hasn't actually written pipeline output yet).
    - Uses :func:`rlpe.export._atomic_write_text` so a crash mid-write
      leaves the previous good ``matches.jsonl`` intact.
    - If ``_atomic_write_text`` raises, swallow the error so a failed
      disk write doesn't roll back the in-memory delete — losing the
      ``matches.jsonl`` rewrite is a minor annoyance (rows resurrect
      on restart) but rolling back the delete in memory is much worse.
    """
    if not root_str:
        return False
    root = Path(root_str).resolve()
    matches_path = root / "output" / "manifests" / "matches.jsonl"
    if not matches_path.parent.exists():
        # Pipeline hasn't written manifests yet — leave a freshly-loaded
        # (or in-memory-only) job's on-disk state untouched.
        return False
    try:
        persisted_rows = _compat._restore_panel_paths(job_id, root, rows)
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in persisted_rows)
        if text:
            text += "\n"
        _atomic_write_text(matches_path, text, encoding="utf-8")
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("M19: failed to persist matches.jsonl for job %s: %s", job_id, exc)
        return False


@router.delete("/results")
def delete_all_results(
    _auth: None = Depends(require_api_key),
) -> dict[str, int]:
    """Clear every result row across every done job.

    Keeps the job metadata (so ``/jobs`` listings, ``/system/info``
    totals, and any in-flight pipeline runs are unaffected). Returns
    the total number of rows removed.

    audit 2026-08-01 W1 / M19: now also rewrites ``matches.jsonl``
    for each affected job so a server restart reloads the empty
    state. Previously only ``job["result"]`` was mutated in memory,
    so the on-disk ``matches.jsonl`` retained the rows and the next
    ``_load_existing_jobs_from_disk()`` call would resurrect them
    on restart — confusing for the operator who tried to clear the
    table.
    """
    total_removed = 0
    with _compat.RESULT_LOCK:
        for job_id, job in _compat.RESULT_CACHE.items():
            # Only terminal jobs: a running job's partial rows were never
            # shown in the table, so wiping them deleted data the operator
            # had never seen (and the docstring promises the done ones).
            if job.get("status") not in {
                "done",
                "partial",
                "failed",
                "cancelled",
                "queued_timeout",
            }:
                continue
            result_list = job.get("result")
            if isinstance(result_list, list):
                total_removed += len(result_list)
                job["result"] = []
                _compat._persist_results_to_disk(job_id, job.get("_root"), [])
    return {"removed": total_removed}


@router.delete("/results/batch")
def delete_results_batch(
    payload: DeleteRowsRequest,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Delete specific result rows by ``row_id``.

    Request body: ``{"row_ids": ["job_id:paper:figure:panel", ...]}``.
    Rows whose row_id is unknown are silently skipped (idempotent).
    Returns the number of rows actually removed and the not-found count.

    audit 2026-08-01 W1 / M19: persists the new ``job["result"]``
    back to ``matches.jsonl`` for each touched job so a restart
    doesn't undo the deletion.
    """
    row_ids = set(payload.row_ids or [])
    if not row_ids:
        return {"removed": 0, "not_found": 0}
    removed = 0
    not_found: list[str] = []
    matched_ids: set[str] = set()
    # audit 2026-08-01 W1 / M19: track which jobs' ``result`` lists
    # actually changed so we only rewrite their ``matches.jsonl``
    # (writing every job's file on every request is wasteful).
    touched_jobs: set[str] = set()
    with _compat.RESULT_LOCK:
        for job_id, job in _compat.RESULT_CACHE.items():
            result_list = job.get("result")
            if not isinstance(result_list, list):
                continue
            kept: list[dict[str, Any]] = []
            job_touched = False
            seen_rows: dict[str, int] = {}
            for row_index, row in enumerate(result_list):
                if not isinstance(row, dict):
                    kept.append(row)
                    continue
                occurrence: int | None = None
                if not row.get("panel_id") and not row.get("bbox"):
                    digest = _compat._row_fingerprint(row)
                    occurrence = seen_rows.get(digest, 0)
                    seen_rows[digest] = occurrence + 1
                rid = _compat._row_id(job_id, row, row_index, occurrence)
                if rid in row_ids:
                    removed += 1
                    matched_ids.add(rid)
                    job_touched = True
                else:
                    kept.append(row)
            if job_touched:
                job["result"] = kept
                touched_jobs.add(job_id)
    # Persist each touched job's matches.jsonl. Done OUTSIDE the lock
    # for the same reason as ``_purge_job`` (M17): the write can be
    # slow on many rows and shouldn't block other endpoints.
    #
    # Audit 2026-09-01 BL-7: between releasing the loop lock above and
    # re-acquiring it per touched_job below, ``_purge_job`` or a
    # concurrent ``DELETE /jobs/{id}`` can pop the entry from
    # ``RESULT_CACHE`` entirely. The previous code then called
    # ``_persist_results_to_disk(job_id, "", [])`` — writing an empty
    # row list to that job's matches.jsonl, silently destroying any
    # in-flight progress from a parallel cancel. Now we re-validate
    # inside the per-job lock and skip persist if the job has been
    # purged in the meantime.
    for job_id in touched_jobs:
        with _compat.RESULT_LOCK:
            job = _compat.RESULT_CACHE.get(job_id)
            if job is None:
                # Job was purged between batch-delete and persist;
                # matches.jsonl was already removed by ``_purge_job``,
                # so there's nothing to write. Skip silently.
                continue
            snapshot_result = list(job.get("result") or [])
            snapshot_root = job.get("_root")
        _compat._persist_results_to_disk(job_id, snapshot_root, snapshot_result)
    not_found = sorted(row_ids - matched_ids)
    return {"removed": removed, "not_found": len(not_found)}

