from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        Depends,
        HTTPException,
        WebSocket,
        WebSocketDisconnect,
    )
    from fastapi.responses import StreamingResponse
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")


# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.

import importlib as _importlib

_compat = _importlib.import_module("rlpe.api._compat")

from fastapi import APIRouter

router = APIRouter()

from .security import require_api_key


def _job_status_payload(job_id: str) -> dict[str, Any] | None:
    """Build the JSON-serialisable status payload for ``job_id``.

    Returns ``None`` when the job is unknown so callers can decide how
    to surface the missing case (the SSE stream emits a sentinel
    ``{"status": "not_found"}`` event; the WebSocket handler closes
    with a 1008 code).

    audit 2026-08-19 phase 5e (M-25 / M-27): the SSE + WebSocket
    progress endpoints share the same payload shape as ``/status``
    so the existing UI JobStatus model can consume either stream.
    """
    with _compat.RESULT_LOCK:
        job = dict(_compat.RESULT_CACHE.get(job_id) or {})
    if not job:
        return None
    return {
        "job_id": job_id,
        "status": job.get("status"),
        "detail": job.get("error") or job.get("detail"),
        "created_at": job.get("created_at"),
        "filename": job.get("filename"),
        "progress": job.get("progress", 0),
        "stage": job.get("stage"),
        "elapsed_sec": job.get("elapsed_sec"),
        "retryable": job.get("status") == "queued_timeout",
    }


@router.get("/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str, _auth: None = Depends(require_api_key)):
    """Server-Sent Events stream of job progress.

    audit 2026-08-19 phase 5e (M-25): the polling ``/jobs/{id}/status``
    endpoint above is fine for the dev console but not for the live
    web UI — a 1-5s polling cadence wastes a connection per tab and
    misses progress updates between polls. SSE pushes every status
    change the moment the worker writes it, and ``EventSource`` is
    built into every browser (no library needed).

    Wire format: ``text/event-stream`` with one event per status tick:

        data: {"job_id": "...", "status": "running", "progress": 42, ...}\\n\\n

    The stream closes after the job reaches a terminal state
    (``done`` / ``failed`` / ``cancelled``). 404 jobs emit one
    ``not_found`` event then close. Clients should treat any
    stream-closed event as "stop polling".
    """
    import asyncio as _asyncio

    # If the job doesn't exist we still want to return a valid SSE
    # response (with a single not_found event) so the EventSource
    # client doesn't fall over on a hard 404 — that would be
    # indistinguishable from a server crash in the UI.
    first_payload = _compat._job_status_payload(job_id)
    if first_payload is None:
        first_payload = {"job_id": job_id, "status": "not_found"}
        terminal_states = {"not_found"}
    else:
        terminal_states = {"done", "failed", "cancelled", "queued_timeout", "not_found"}

    async def _event_stream():
        # Audit 2026-09-01 CR-23: detect client disconnection and
        # exit the SSE loop early. The previous implementation just
        # polled forever — when a browser tab was closed mid-job,
        # the async generator kept yielding events that no one read,
        # pinning an anyio worker for the remainder of the job (up to
        # 30 minutes for a slow paper). ``request.is_disconnected()``
        # is the canonical FastAPI/Starlette signal — the framework
        # sets it when the underlying ASGI send raises on a closed
        # connection.

        # Capture the request from the closure if available. The
        # ``stream_job_progress`` endpoint above passes ``request``
        # implicitly through Starlette's dependency injection.
        req = _compat._stream_request_ref.get()
        payload = first_payload
        # Emit the initial event immediately so the client sees the
        # job's current state on connect (no 1-second wait).
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        if payload.get("status") in terminal_states:
            return
        while True:
            await _asyncio.sleep(_compat._SSE_POLL_INTERVAL_SEC)
            # Fast-path exit when the client has gone away.
            if req is not None and getattr(req, "is_disconnected", None):
                try:
                    if req.is_disconnected():
                        logger.debug(
                            "SSE client disconnected from job %s; stopping event stream",
                            job_id,
                        )
                        return
                except Exception:
                    # Defensive: if the disconnect check itself raises
                    # (extremely rare — only on transport-layer races),
                    # keep streaming rather than killing the stream.
                    pass
            payload = _compat._job_status_payload(job_id)
            if payload is None:
                payload = {"job_id": job_id, "status": "not_found"}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if payload.get("status") in terminal_states:
                return

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        # Disable proxy buffering so the events reach the browser
        # immediately. uvicorn / nginx defaults are 200ms+ of
        # buffering which defeats the whole point of SSE.
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.websocket("/ws/jobs/{job_id}")
async def websocket_job_progress(websocket: WebSocket, job_id: str):
    """WebSocket push of job progress at 500ms cadence.

    audit 2026-08-19 phase 5e (M-27): the SSE stream above is
    sufficient for read-only progress watchers, but the GUI client
    wants bidirectional control (cancel, fallback decisions,
    result-row deletes) without re-establishing an EventSource on
    every command. A WebSocket endpoint lets the GUI mux progress
    + commands over one connection with sub-second latency.

    Wire format: one JSON message per status tick (same shape as the
    SSE ``data:`` payload). After the job reaches a terminal state
    (``done`` / ``failed`` / ``cancelled``) we send one final
    message and close with code 1000. 404 jobs close with code
    1008 (policy violation — unknown job_id).

    The handler tolerates ``WebSocketDisconnect`` (the client closed
    without us asking) and any send failure (the client went away
    mid-tick). We never raise out of the loop — an unhandled
    exception in a WebSocket handler would 1006 the connection on
    every transient hiccup.
    """
    import asyncio as _asyncio

    api_key, accepted_subprotocol = _compat._websocket_api_key(websocket)
    try:
        _compat.require_api_key(x_api_key=api_key)
    except HTTPException as exc:
        close_code = 1008 if exc.status_code == 403 else 1011
        reason = "invalid_api_key" if close_code == 1008 else "api_auth_unavailable"
        await websocket.close(code=close_code, reason=reason)
        return

    await websocket.accept(subprotocol=accepted_subprotocol)
    try:
        payload = _compat._job_status_payload(job_id)
        if payload is None:
            # Unknown job — close per RFC 6455: 1008 = policy
            # violation (here: "job_id not found"). The GUI treats
            # this as "remove this tab" rather than "retry".
            await websocket.close(code=1008, reason="job_not_found")
            return
        terminal_states = {"done", "failed", "cancelled", "queued_timeout", "not_found"}
        await websocket.send_json(payload)
        if payload.get("status") in terminal_states:
            await websocket.close(code=1000)
            return
        while True:
            await _asyncio.sleep(_compat._WS_POLL_INTERVAL_SEC)
            payload = _compat._job_status_payload(job_id)
            if payload is None:
                payload = {"job_id": job_id, "status": "not_found"}
            try:
                await websocket.send_json(payload)
            except Exception:
                # Client disconnected mid-send — exit the loop
                # without raising; the outer ``except
                # WebSocketDisconnect`` is the canonical way to
                # detect this, but some Starlette versions raise
                # a different exception here.
                break
            if payload.get("status") in terminal_states:
                break
    except WebSocketDisconnect:
        # Client closed the connection cleanly. Nothing to do —
        # the server-side state machine doesn't care.
        pass
    except Exception:
        # Anything else (CancelledError, RuntimeError on a closed
        # socket, etc.) — log and close so the worker thread
        # doesn't leak.
        logger.exception("WebSocket handler for job %s crashed", job_id)
        try:
            await websocket.close(code=1011)
        except Exception:
            pass

