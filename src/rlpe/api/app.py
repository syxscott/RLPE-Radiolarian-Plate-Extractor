from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import sys
import threading
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote as _url_quote
from urllib.parse import unquote as _url_unquote
from urllib.parse import urlsplit

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        BackgroundTasks,
        Depends,
        FastAPI,
        File,
        Form,
        Header,
        HTTPException,
        Request,
        UploadFile,
        WebSocket,
        WebSocketDisconnect,
    )
    from fastapi.exceptions import RequestValidationError
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")

from .. import file_store
from ..config import PipelineConfig, data_outbound_policy_of

# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.
from ..export import _atomic_write_text
from ..llm_backends import FallbackCancelled
from ..llm_settings import settings_path as llm_settings_path
from ..pipeline import RadiolarianPipeline
from ..review_match import correction_basename, job_id_from_files_url, row_matches_correction
from ..utils import ensure_dir
from . import retention

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Use project root so dirs are predictable regardless of launch directory.
APP_ROOT = PROJECT_ROOT
ensure_dir(APP_ROOT / "static")
# audit 2026-07-31: RLPE_API_TEST_TMP overrides the work/upload roots so
# the API test suite runs in an isolated temp dir. The tests already set
# this env var but app.py never READ it — the "sandbox" was fake: uploads
# and pipeline output went to the REAL project dirs and the tests could
# trigger real paid API calls. Note the env var is read at import time,
# so fixtures must set it before importing the module (as the tests do).
_RLPE_API_TEST_TMP = (
    Path(os.environ["RLPE_API_TEST_TMP"]) if os.environ.get("RLPE_API_TEST_TMP") else None
)
if _RLPE_API_TEST_TMP is not None:
    _RLPE_API_TEST_TMP.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR = ensure_dir(_RLPE_API_TEST_TMP / "uploads")
    WORK_DIR = ensure_dir(_RLPE_API_TEST_TMP / "service_work")
else:
    UPLOAD_DIR = ensure_dir(APP_ROOT / "uploads")
    WORK_DIR = ensure_dir(APP_ROOT / "service_work")

# 2026-12-14: content-addressed store for uploaded PDFs. Every upload used
# to become a private copy under ``service_work/<job>/pdfs/``, so re-running
# the same paper paid its full size again: on the dev box the 489.8 MB of
# ``service_work`` held 228.2 MB of PDFs whose unique content was 17.0 MB
# (one paper was stored 12 times, another 34 times). Blobs live BESIDE the
# jobs, never inside one, so ``_purge_job`` can never walk them.
PDF_BLOB_DIR = ensure_dir(WORK_DIR / "_pdf_blobs")


def _env_int(name: str, default: int) -> int:
    """Read an int from an env var, falling back to ``default`` on
    any parse error or non-positive value. Audit 2026-08-01 W1 / M14."""
    try:
        v = int(os.environ.get(name, str(default)))
        return v if v > 0 else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------
# Audit 2026-10-21 (B1): job-id whitelist + path-containment guard
# ------------------------------------------------------------------
# ``job_id`` is fully caller-controlled and is joined to a directory
# name to build on-disk paths (``WORK_DIR / job_id``). Without a
# whitelist, ``%2e%2e`` (i.e. "..") escaped the work directory and
# ``GET /jobs/{job_id}/files/{file_path}`` served arbitrary host
# files — the repository's ``.env`` (API keys included) and the
# server's own source code. The whitelist below is the FIRST line of
# defence and runs BEFORE the id ever reaches the filesystem; the
# containment check in ``_resolve_job_root_for_read`` is the second
# one (it also covers a symlinked / relocated work directory).
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_job_id(job_id: str) -> str:
    """Return ``job_id`` when it matches the safe whitelist, else 400.

    Only ``[A-Za-z0-9_-]`` (1..64 chars) is accepted. That covers the
    UUID4 job ids minted by ``upload_pdf`` (``8-4-4-4-12`` hex +
    dashes) and the ``cli_<md5[:12]>`` ids minted by
    ``_load_existing_jobs_from_disk``, while rejecting ``..``, ``.``,
    path separators, NUL bytes and every other traversal payload.
    """
    if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job id.")
    return job_id


def _job_base_dirs() -> list[Path]:
    """Directories a job's on-disk root is allowed to live in.

    ``WORK_DIR`` holds the web-uploaded jobs; ``<project>/work`` holds
    the CLI runs discovered at server start-up. Nothing else is a
    legitimate job root, so a resolved root outside these bases is
    refused.
    """
    bases = [WORK_DIR.resolve()]
    cli_work = (APP_ROOT / "work").resolve()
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
    job = RESULT_CACHE.get(job_id)
    if job and job.get("_root"):
        job_root = Path(job["_root"]).resolve()
    else:
        job_root = (WORK_DIR / job_id).resolve()
    if not any(job_root.is_relative_to(base) for base in _job_base_dirs()):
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
    if job_id in RESULT_CACHE:
        return True
    root = WORK_DIR / job_id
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
    known = tuple(RESULT_CACHE.keys())
    now = datetime.now().timestamp()
    removed = 0
    freed = 0
    try:
        candidates = list(UPLOAD_DIR.glob("*"))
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
        candidate = WORK_DIR / candidate
    resolved = candidate.resolve()
    work_root = WORK_DIR.resolve()
    if not resolved.is_relative_to(work_root):
        raise ValueError("paleodb_cache_dir must stay within the server work directory.")
    return str(resolved)


# ------------------------------------------------------------------
# Audit 2026-10-21 (B3): SSRF guard for caller-supplied URLs
# ------------------------------------------------------------------
# ``JobOptions.grobid_url`` is supplied by the API caller and the
# server then makes outbound HTTP requests to it. Without a guard the
# endpoint doubles as an internal-network prober (cloud metadata at
# 169.254.169.254, RFC1918 hosts, localhost services, ...). The guard
# below runs on EVERY request that carries such a URL — never once at
# start-up — because the URL travels with the request.
#
# Operators who legitimately run GROBID on their own machine (the
# usual deployment: http://localhost:8070) are ALLOWED by default —
# loopback and RFC1918 addresses are not blocked, mirroring the
# ``rlpe.llm_backends._validate_llm_host`` policy for local LLM servers.
# ``RLPE_STRICT_GROBID_SSRF=1`` enables the hardened policy (blocks
# loopback / private as well); ``RLPE_ALLOW_ANY_GROBID_URL=1`` skips the
# address check entirely. The scheme / credential checks always apply.
# The blocked ranges are the ones that make an SSRF genuinely dangerous:
# the cloud metadata endpoint (link-local), the "this network" address,
# multicast and reserved space.
#
# 2026-10-21 (policy correction): the first version of this guard also
# blocked loopback and the whole RFC1918 space.  That is the WRONG
# default for this product: GROBID is a LOCAL service — the web form
# (``web/index.html``) pre-fills ``http://localhost:8070`` and sends it
# with every upload — so a strict default silently disabled the whole
# GROBID path for every default deployment.
#
# The policy now mirrors the repo's own SSRF guard for LLM hosts
# (``rlpe.llm_backends._validate_llm_host``): permissive for loopback
# and RFC1918 (local services), strict for link-local (the actual SSRF
# prize — 169.254.169.254 / fd00:ec2::254 are cloud metadata) and for
# non-HTTP schemes.  Operators who want the hardened policy can set
# ``RLPE_STRICT_GROBID_SSRF=1``; ``RLPE_ALLOW_ANY_GROBID_URL=1``
# disables the address check entirely (mirroring
# ``RLPE_LLM_ALLOW_ANY_HOST``).
_BLOCKED_V4_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "169.254.0.0/16",  # link-local — cloud metadata endpoint
        "0.0.0.0/8",  # "this network"
        "224.0.0.0/4",  # multicast
        "240.0.0.0/4",  # reserved
    )
)
_BLOCKED_V6_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "fe80::/10",  # link-local
        "::/128",  # unspecified
        "ff00::/8",  # multicast
    )
)
# Blocked only when the operator opts into the hardened policy.
_STRICT_V4_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "10.0.0.0/8",  # RFC1918
        "172.16.0.0/12",  # RFC1918
        "192.168.0.0/16",  # RFC1918
        "127.0.0.0/8",  # loopback
    )
)
_STRICT_V6_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "::1/128",  # loopback
        "fc00::/7",  # unique local
    )
)


def _is_blocked_ip(ip_text: str, *, strict: bool = False) -> bool:
    """True when ``ip_text`` must not be contacted.

    Loopback and RFC1918 addresses are ALLOWED by default (local
    services are the intended target); they are blocked only under
    ``strict=True``.  Link-local / unspecified / multicast / reserved
    are always blocked.
    """
    try:
        addr = ipaddress.ip_address(ip_text)
    except ValueError:
        # Not an IP literal at all — treat as blocked (fail closed).
        return True
    # An IPv4-mapped IPv6 address (::ffff:127.0.0.1) must be judged by
    # its IPv4 payload, otherwise the wrapper slips through.
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    # Loopback is decided FIRST: Python reports ::1 as ``is_reserved``
    # (the whole ::/8 block is reserved) AND as ``is_loopback``.  A
    # local GROBID on 127.0.0.1 / ::1 is the intended target, so the
    # loopback verdict must not be shadowed by the reserved-space
    # check further down.
    if addr.is_loopback:
        return strict
    if addr.version == 4:
        if any(addr in net for net in _BLOCKED_V4_NETWORKS):
            return True
        if strict and any(addr in net for net in _STRICT_V4_NETWORKS):
            return True
    else:
        if any(addr in net for net in _BLOCKED_V6_NETWORKS):
            return True
        if strict and any(addr in net for net in _STRICT_V6_NETWORKS):
            return True
    return bool(addr.is_link_local or addr.is_unspecified or addr.is_multicast or addr.is_reserved)


def _validate_outbound_url(url: str, *, what: str = "URL") -> str:
    """Return ``url`` when it is safe to fetch, else raise ``ValueError``.

    Checks, in order:

    1. the scheme must be ``http`` / ``https`` (rejects ``file://``,
       ``gopher://``, ``ftp://``, ``data:`` ...);
    2. the URL must not carry credentials (``user:pass@host``);
    3. the host must resolve — via ``socket.getaddrinfo`` — and NONE
       of the returned addresses may be a link-local / unspecified /
       multicast / reserved address. A hostname that resolves to
       ``169.254.169.254`` is the classic SSRF bypass, so the DNS
       answer is what gets judged, not the name.

    Loopback and RFC1918 addresses are permitted by default (GROBID is
    a local service and the web form pre-fills ``http://localhost:8070``);
    set ``RLPE_STRICT_GROBID_SSRF=1`` to block those too, or
    ``RLPE_ALLOW_ANY_GROBID_URL=1`` to skip the address check entirely.
    Checks 1 and 2 always apply.
    """
    parsed = urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"{what} must use the http or https scheme, got {scheme!r}.")
    if parsed.username or parsed.password:
        raise ValueError(f"{what} must not embed credentials.")
    hostname = parsed.hostname or ""
    if not hostname:
        raise ValueError(f"{what} has no hostname.")
    if "%" in hostname:
        # IPv6 zone-id (``fe80::1%eth0``): some resolvers strip the
        # zone and the address then routes to the local link-local
        # segment. Block it at the boundary.
        raise ValueError(f"{what} must not carry an IPv6 zone-id ('%'-suffix).")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"{what} has an invalid port.") from exc
    if os.environ.get("RLPE_ALLOW_ANY_GROBID_URL") == "1":
        # Operator opt-in: contact any host (scheme + credential checks
        # above still apply).
        return url
    strict = os.environ.get("RLPE_STRICT_GROBID_SSRF") == "1"
    try:
        infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise ValueError(f"{what} host {hostname!r} could not be resolved.") from exc
    if not infos:
        raise ValueError(f"{what} host {hostname!r} could not be resolved.")
    for info in infos:
        ip_text = info[4][0]
        if _is_blocked_ip(ip_text, strict=strict):
            raise ValueError(
                f"{what} resolves to a blocked address ({ip_text}); refusing to "
                "contact it (SSRF guard). Set RLPE_STRICT_GROBID_SSRF=1 to also "
                "block loopback / private addresses, or RLPE_ALLOW_ANY_GROBID_URL=1 "
                "to disable the address check."
            )
    return url


# audit 2026-08-19 phase 5b (M-2): default upload cap lowered from 256
# to 100 MB (per task spec). Operators can override with
# ``RLPE_MAX_UPLOAD_MB`` (e.g. ``RLPE_MAX_UPLOAD_MB=512``). The 1 MB
# streaming chunk and the in-loop hard cap are still in place — this
# just changes the *number*, not the streaming contract.
MAX_UPLOAD_SIZE_MB = _env_int("RLPE_MAX_UPLOAD_MB", 100)


class _RequestBodyTooLarge(HTTPException):
    """Internal 413 signal raised while streaming an oversized request body."""


class _UploadSizeLimitMiddleware:
    """Stop oversized multipart uploads before FastAPI spools the whole body.

    FastAPI resolves ``UploadFile`` parameters before entering the endpoint, so
    the endpoint's own ``file.read()`` cap is too late for chunked requests:
    Starlette may already have spooled the entire upload to a temporary file.
    This ASGI wrapper enforces the same limit on the raw request stream.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("path") != "/jobs/upload":
            await self.app(scope, receive, send)
            return

        max_size = MAX_UPLOAD_SIZE_MB * 1024 * 1024
        content_length = next(
            (value for key, value in scope.get("headers", []) if key.lower() == b"content-length"),
            None,
        )
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = None
            if declared_size is not None and declared_size > max_size:
                await self._reject(send)
                return

        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            if message.get("type") == "http.request":
                total += len(message.get("body", b""))
                if total > max_size:
                    raise _RequestBodyTooLarge(
                        status_code=413,
                        detail=f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit.",
                    )
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestBodyTooLarge:
            await self._reject(send)

    async def _reject(self, send) -> None:
        body = json.dumps(
            {"detail": f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit."},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


# audit 2026-08-19 phase 5e (M-26): default CORS origins — loopback
# only. The previous wildcard ``allow_origins=["*"]`` advertised
# permissive CORS to every site the operator visits and (combined
# with the no-credentials default) silently dropped the
# ``Allow-Credentials`` header in browsers. The list here is the
# safe minimum: the two loopback ports the API commonly serves on
# (8000 default, 8080 alternate). Operators that genuinely need a
# wider allow-list set ``RLPE_CORS_ALLOWED_ORIGINS`` (comma-separated)
# BEFORE the server starts — there's no runtime UI for it because
# editing a CORS allow-list at runtime is a recipe for accidental
# origins staying open forever.
_DEFAULT_CORS_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
)


def _resolve_cors_allowed_origins() -> list[str]:
    """Resolve the CORS allow-list from env var, falling back to
    the loopback defaults defined above.

    Reads ``RLPE_CORS_ALLOWED_ORIGINS`` as a comma-separated list of
    full origins (``scheme://host[:port]``). Empty tokens and
    whitespace-only tokens are dropped. An unset or empty env var
    returns the safe loopback default.

    audit 2026-08-19 phase 5e (M-26): operators explicitly choose to
    expand the allow-list — the default is the loopback-only minimum.
    """
    raw = os.environ.get("RLPE_CORS_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(_DEFAULT_CORS_ALLOWED_ORIGINS)
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if not tokens:
        return list(_DEFAULT_CORS_ALLOWED_ORIGINS)
    # Refuse the literal "*" — the previous version silently accepted
    # it which defeats the whole point of having an explicit allow-list.
    if any(t == "*" for t in tokens):
        logger.warning(
            "RLPE_CORS_ALLOWED_ORIGINS contains '*'; this is rejected for safety. "
            "Falling back to loopback defaults."
        )
        return list(_DEFAULT_CORS_ALLOWED_ORIGINS)
    return tokens


RESULT_CACHE: dict[str, dict[str, Any]] = {}

# Polling-interval constants. These were previously inlined as
# ``await _asyncio.sleep(1.0)`` etc. and were easy to drift out of
# sync between the SSE stream and the WebSocket stream (the SSE path
# was 1.0s, the WebSocket path was 0.5s — a single source of truth
# keeps the per-channel latency profile visible at a glance).
_SSE_POLL_INTERVAL_SEC: float = 1.0
_WS_POLL_INTERVAL_SEC: float = 0.5
# Heartbeat tick — also inlined as ``stop_hb.wait(1.0)`` previously.
_HEARTBEAT_TICK_SEC: float = 1.0
# Fallback popup (Phase 5B): how long the worker waits for the
# operator to pick an action before defaulting. TICK_MS is the
# responsiveness granularity for the cancel check during the wait.
#
# Audit 2026-09-01 (BL-8): the original 300_000 ms (5 min) blocked any
# thread that hit the fallback simultaneously — 4 concurrent jobs that
# all hit a LLM outage would each pin a BackgroundTasks worker for
# 5 minutes, freezing the entire FastAPI process. The frontend typically
# responds in <30 s (the popup is in-page). Lowering the default to 30 s
# preserves the UX (frontend always has time to decide) while bounding
# the worst-case blocking to 30 s per concurrent failure.
FALLBACK_POPUP_TIMEOUT_MS: int = 30_000
FALLBACK_POPUP_TICK_MS: int = 500
# Audit 2026-09-01 BL-9: maximum recursion depth for ``_safe_value``.
# Beyond this we emit the literal sentinel ``"<truncated>"`` so a single
# deeply-nested payload can't RecursionError the whole worker.
_SAFE_VALUE_MAX_DEPTH: int = 64
# Audit 2026-09-01 CR-23: SSE request-reference context-var. The
# ``_event_stream`` async generator doesn't receive the ``Request``
# object via dependency injection (FastAPI doesn't pass it through
# to a generator). Use a context var that the endpoint wrapper
# ``stream_job_progress`` SETS before handing off to the generator,
# so the generator can call ``req.is_disconnected()`` to short-
# circuit a closed browser tab and free the anyio worker.
import contextvars as _contextvars

_stream_request_ref: _contextvars.ContextVar = _contextvars.ContextVar(
    "rlpe_stream_request", default=None
)
# All compound writes to ``RESULT_CACHE`` and ``FALLBACK_PENDING`` go
# through this lock. The GIL makes individual dict operations atomic,
# but the cancel / progress / heartbeat / fallback-popup paths all
# do read-check-write sequences on the same per-job dict; without
# the lock, a status flip from cancel can race a progress callback
# and the job can end up in a state the API can't reason about
# (e.g. status=cancelled but progress=80%). Single GLOBAL lock keeps
# the invariants simple — the job-state machine is small enough that
# contention isn't a real cost. NOTE: this is a single ``threading.Lock()``
# shared across ALL job_ids, not per-job. Phase 54 wrapped _purge_job's
# rmtree call inside this lock, so deleting a large job directory
# (e.g. 80k files, 20 GB) blocks ALL other concurrent
# /jobs/{any_id}/* endpoints globally for the rmtree duration.
RESULT_LOCK = threading.Lock()


# audit 2026-08-01 W1 / M14: cap concurrent pipeline runs so the
# BackgroundTasks thread (which shares Starlette's anyio worker
# pool with all sync endpoints) cannot exhaust the 40-token pool
# with multi-minute CPU-bound GROBID / OD / LLM work. Without
# this cap a user uploading 30 PDFs back-to-back can starve
# /jobs/{id}/status, /results, etc. Default 4 (matches a typical
# laptop core count for CPU-bound IO); override with RLPE_MAX_JOBS.
_RLPE_MAX_JOBS = _env_int("RLPE_MAX_JOBS", 4)
JOB_CONCURRENCY = threading.Semaphore(_RLPE_MAX_JOBS)
# Sweep 7 (audit 2026-08-02 N3): max seconds a queued job waits to
# acquire a JOB_CONCURRENCY slot before giving up with status
# "queued_timeout". Without this, the 5th concurrent upload sat in
# "queued" forever when RLPE_MAX_JOBS=1. 60s is conservative — well
# above typical pipeline runtimes but short enough that a stuck
# client gets actionable feedback instead of an indefinite hang.
_JOB_QUEUE_TIMEOUT = float(_env_int("RLPE_JOB_QUEUE_TIMEOUT", 60))


# Cached GROBID URL — read from the GROBID_URL env var once at
# module load. The previous version re-read the env var on every
# /system/info request, which is wasteful and also has a subtle
# correctness issue: if a user updates the env var mid-session, the
# pipeline keeps using the old URL. Caching at startup makes the
# behaviour predictable. The fallback matches PipelineConfig's
# default ("http://localhost:8070").
GROBID_URL: str = os.environ.get("GROBID_URL") or "http://localhost:8070"

WEB_DIR: Path | None = None
for _candidate in (APP_ROOT / "web", PROJECT_ROOT / "web"):
    if _candidate.exists() and (_candidate / "index.html").exists():
        WEB_DIR = _candidate
        break


class JobStatus(BaseModel):
    job_id: str
    status: str
    detail: str | None = None
    created_at: str | None = None
    filename: str | None = None
    progress: int = 0
    stage: str | None = None  # human-readable "what is the pipeline doing right now"
    elapsed_sec: int | None = None  # how long the job has been running
    # 2026-12-14 (audit api P1-2): ``queued_timeout`` means the job never
    # started because no concurrency slot freed up in time. Say so in a
    # machine-readable way so a client can re-submit without string
    # matching ``detail``.
    retryable: bool = False


class ReviewCorrection(BaseModel):
    # ``extra="forbid"`` makes the API surface honest: if the
    # frontend sends a typo (``panelpath`` instead of ``panel_path``),
    # the user gets a 400 instead of a silently-dropped field that
    # would have produced a no-op review entry. Pydantic v2's default
    # is ``extra="ignore"`` which silently dropped reviewer notes.
    model_config = ConfigDict(extra="forbid")
    paper_id: str
    figure_id: str
    panel_path: str | None = None
    corrected_species: str | None = None
    corrected_label: str | None = None
    reviewer: str | None = None
    notes: str | None = None
    # audit 2026-08-05 (Fill Gaps): the v1.1.0 ``image_verified``
    # flag on PanelRecord is a HUMAN-controlled bit (it records
    # "a human has looked at the panel image and confirmed the
    # species assignment"). The pipeline can never set it to True
    # on its own. We extend the existing POST /review/correction
    # endpoint to flip it instead of standing up a parallel
    # PATCH endpoint — keeps the API surface small and reuses the
    # existing JSONL rotation behaviour.
    image_verified: bool | None = None
    # 2026-12-13: the web UI sends the row's panel_id so a correction can
    # address one panel even when the row has no panel image/path. The
    # replay prefers it over the (URL-rewritten) panel_path.
    panel_id: str | None = None
    # 2026-12-14: the row's job. Without it a correction for a panel that
    # appears in two jobs (the same PDF uploaded twice, or two papers
    # whose captions both read "Fig. 1 / 1") mutated - and now persisted -
    # the human verification bit into both matches.jsonl files.
    job_id: str | None = None


class ResultRecord(BaseModel):
    # ``extra="ignore"`` means callers can extend the pipeline output
    # without breaking the public results endpoint. The earlier
    # ``extra="forbid"`` was good in theory (surfaces unknown fields
    # as 422) but in practice the pipeline accumulated several rows
    # the schema didn't yet declare (``panel_local_path``, custom
    # corrections, fallback metadata) and ``ResultRecord(**row)``
    # crashed the whole /results endpoint with a 500. Silent ignore
    # keeps the API surface honest (every declared field is what
    # we promise) without taking the whole endpoint down for a new
    # internal field. The /system/info endpoint logs the JobOptions
    # drop list so frontend typos are still observable.
    model_config = ConfigDict(extra="ignore")
    # ``row_id`` is the stable identity used by /results/batch DELETE.
    # Computed in get_results() as ``f"{job_id}:{paper_id}:{figure_id}:{panel_id}"``.
    row_id: str | None = None
    job_id: str | None = None
    paper_id: str
    figure_id: str
    panel_id: str | None = None
    species: str | None = None
    confidence: float
    panel_path: str | None = None
    panel_local_path: str | None = None
    label_text: str | None = None
    bbox: list[int] | None = None
    caption_snippet: str | None = None
    ocr_text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    paper_metadata: dict[str, Any] | None = None


class JobOptions(BaseModel):
    """Per-job overrides for the pipeline configuration.

    Validated server-side; invalid values are rejected with HTTP 400.
    """

    use_gemma4: bool = False
    llm_backend: str | None = None  # "transformers" | "ollama" | "llamacpp" | "anthropic"
    gemma_conf_threshold: float = 0.70
    # Local LLM backends (llamacpp / ollama). Optional host overrides
    # for when the LLM server runs on a different machine.
    llama_host: str | None = None
    llama_model: str | None = None
    llama_timeout_sec: int | None = None
    ollama_host: str | None = None
    ollama_model: str | None = None
    gemma_timeout_sec: int | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    batch_isolation: str | None = None  # "subprocess" | "inprocess" (F19)
    llm_enable_thinking: bool = False  # default OFF to avoid surprise API cost
    llm_thinking_budget_tokens: int = 1024
    llm_max_output_tokens: int | None = None
    llm_max_concurrent: int | None = None
    llm_timeout_sec: int | None = None
    llm_max_retries: int | None = None
    llm_fallback_default: str = "rules"  # gemma4 | rules | stop | retry
    # Audit 2026-09-01 (P0 A3 / architectural P1 #21): LLM prompt
    # language selector. Default ``"auto"`` so the pipeline picks the
    # right prompt template based on caption-language detection
    # (Phase 27's ``semantic_engine._detect_caption_lang``). The CLI has
    # had ``--llm-prompt-lang`` for a year (Phase 27 JA caption
    # routing) — the API field was missing, so a Japanese paper
    # uploaded via the web UI silently fell through to the
    # Chinese-prompt template and F1 dropped by 10-15 pp on
    # beccaro/takahashi. Field added to fix the silent default.
    llm_prompt_lang: str = "auto"  # auto | en | zh | ja | fr | de | ru
    data_outbound_policy: str = "api_redacted"  # api_full | api_redacted | local_only
    # Audit 2026-09-06 (B1): the web form sends this field on every LLM
    # upload; declaring it stops the "dropped unknown fields" warning
    # noise (the extra builder already setdefaults it to False for web
    # jobs — web mode never blocks on stdin).
    llm_interactive: bool | None = None
    # Audit 2026-09-06 (B11): parity with the CLI's --deterministic /
    # --deterministic-seed (previously web jobs could not opt into
    # reproducible decode; the pipeline now honours these keys).
    deterministic: bool | None = None
    deterministic_seed: int | None = None
    # Default to api_redacted (caption text + plate region; sensitive
    # fields stripped before sending) so the web UI does not
    # silently send the full PDF text to the LLM backend. Operators
    # who want the previous behaviour can set api_full explicitly.
    # ---- PDF figure extractor (GROBID vs OpenDataLoader) ----
    # Default to OpenDataLoader: it runs in-process and doesn't need a
    # separate GROBID server. Override to False to use GROBID explicitly.
    use_opendataloader: bool = True
    # 2026-12-14: disk-footprint knob. ``_run_job`` used to hardcode
    # ``save_intermediate=True`` for EVERY server job, which turns on the
    # per-region / per-figure JSON dump that ``config.py`` documents as
    # ~9000 files / ~117 GB on a 5-paper 200-page run. Nothing in the API
    # reads those files: the review UI, the exporters and ``--resume`` all
    # consume ``manifests/matches.jsonl`` + ``run_output.json``. The
    # default is therefore OFF, and a caller that really wants the
    # per-figure dump opts in through the ``options`` JSON.
    save_intermediate: bool | None = None
    # ---- LLM 5-stage engine overrides ----
    llm_enhanced_mode: bool | None = None
    llm_stage_1: bool | None = None
    llm_stage_2: bool | None = None
    llm_stage_3: bool | None = None
    llm_stage_4: bool | None = None
    llm_stage_5: bool | None = None
    llm_match_samples: int | None = None
    # Task 1.3 (2026-12-19): Stage-4 batch size. None = pipeline default
    # (1 = one match_panel call per panel; >1 batches panels per call).
    llm_match_batch_size: int | None = None
    # 2026-12-19 (review fix): Stage-4.5 batch size, decode-cache cap, and
    # OpenDataLoader full-page OCR zoom. Without these JobOptions fields
    # (pydantic extra="ignore"), API callers' values were silently dropped.
    llm_per_panel_batch_size: int | None = None
    image_decode_cache_mb: int | None = None
    od_ocr_zoom: float | None = None
    # 2026-12-19 (P0/P1): batch caption parsing and provider prompt caching.
    # None = pipeline default (both ON).
    llm_batch_caption_parse: bool | None = None
    llm_prompt_caching: bool | None = None
    # ---- Audit 2026-08-02: LLM morphology Stage-6 (opt-in) ----
    # When True, the pipeline asks LLM for one MorphologyRecord per
    # unique (paper, species) pair with an anchorable Description /
    # Diagnosis section. Privacy: api_redacted → caption-only;
    # local_only → skip entirely.
    llm_stage_6: bool | None = None
    llm_morphology_max_species_per_paper: int | None = None
    llm_morphology_max_context_chars: int | None = None
    llm_morphology_min_caption_chars: int | None = None
    # ---- Paleobiology Database (opt-in) ----
    use_paleodb: bool = False
    paleodb_max_occurrences: int = 25
    paleodb_endpoint: str | None = None
    paleodb_cache_dir: str | None = None
    paleodb_offline: bool = False
    # ---- GBDB offline reference index (opt-in; 2026-10-25) ----
    # Complements PBDB with Chinese-literature occurrence data. Purely
    # local SQLite — no network. See rlpe.gbdb module docstring.
    use_gbdb: bool = False
    gbdb_db_path: str | None = None
    gbdb_max_occurrences: int = 25
    # ---- Round 18 multi-modal geology vision ----
    # When True, SemanticEngine.extract_geology() reads each figure image +
    # caption and emits a structured GeologyLinkRecord. Default ON so
    # web-UI users get all 25 published geology fields populated
    # without having to flip an obscure flag. Operators who don't
    # want the per-figure API cost can pass use_geo_vision=False.
    use_geo_vision: bool = True
    geo_vision_figure_types: list[str] | None = None
    # ---- Core pipeline overrides (previously rendered in the web form but
    # silently dropped by the API) ----
    grobid_url: str | None = None
    ocr_backend: str | None = None  # "paddleocr" | "easyocr"
    num_workers: int | None = None  # 1..32
    min_panel_score: float | None = None  # 0.0..1.0
    # ---- Phase 28 caption-pairing page-distance windows ----
    # caption_window: GROBID path lookup window (default 2). Increase
    # when figure numbers in body text are far from the figure.
    # od_caption_window: OpenDataLoader path cross-page limit
    # (default 5). Increase when plates are clustered at the end of
    # the paper or captions sit on the page adjacent to the figure.
    caption_window: int | None = None  # 1..50
    od_caption_window: int | None = None  # 1..200
    # ---- YOLO figure detection ----
    use_yolo_figures: bool = False
    yolo_model_path: str = ""
    yolo_conf_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45
    yolo_device: str = "auto"
    # ---- Phase 29 GROBID retry + OD-fallback knobs ----
    # ``grobid_max_retries`` is the total HTTP attempts; ``grobid_timeout``
    # is the per-attempt request timeout. ``disable_od_fallback`` is the
    # escape hatch for operators who want strict legacy behaviour (visual
    # stub on GROBID failure, no OD retry). Defaults match CLI defaults.
    grobid_max_retries: int | None = None  # 1..10
    grobid_timeout: int | None = None  # 10..3600
    disable_od_fallback: bool = False
    # Task 2.2 (2026-12-19): opt in to incremental row streaming. When
    # True, ``_run_job`` consumes ``RadiolarianPipeline.run_streaming()``
    # and persists each row to the job's result cache as it arrives; the
    # final result is the merged aggregate on ``pipe._last_run_rows``.
    stream_rows: bool = False

    @field_validator("llm_backend")
    @classmethod
    def _validate_backend(cls, v: str | None) -> str | None:
        if v is None:
            return v
        allowed = {
            "transformers",
            "ollama",
            "llamacpp",
            "anthropic",
            # legacy vendor aliases (F17) — accepted and treated as
            # "anthropic" by the pipeline heuristic.
            "MiniMax",
            "MiniMax-m3",
            "minimax",
            "minimax_api",
        }
        if v not in allowed:
            raise ValueError(f"llm_backend must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("llm_fallback_default")
    @classmethod
    def _validate_fallback(cls, v: str) -> str:
        allowed = {"gemma4", "rules", "stop", "retry"}
        if v not in allowed:
            raise ValueError(f"llm_fallback_default must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("data_outbound_policy")
    @classmethod
    def _validate_policy(cls, v: str) -> str:
        allowed = {"api_full", "api_redacted", "local_only"}
        if v not in allowed:
            raise ValueError(f"data_outbound_policy must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("gemma_conf_threshold")
    @classmethod
    def _validate_threshold(cls, v: float) -> float:
        # 0.0 means "always trust LLM"; 1.0 means "never trust LLM"
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"gemma_conf_threshold must be in [0.0, 1.0], got {v!r}")
        return v

    @field_validator("batch_isolation")
    @classmethod
    def _validate_batch_isolation(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if v not in {"subprocess", "inprocess"}:
            raise ValueError(f"batch_isolation must be 'subprocess' or 'inprocess', got {v!r}")
        return v

    @field_validator("llm_thinking_budget_tokens")
    @classmethod
    def _validate_thinking_budget(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"llm_thinking_budget_tokens must be >= 0, got {v!r}")
        if v > 131_072:
            raise ValueError(f"llm_thinking_budget_tokens must be <= 131072 (128K), got {v!r}")
        return v

    @field_validator(
        "llm_max_output_tokens",
        "llm_max_concurrent",
        "llm_timeout_sec",
        "llm_max_retries",
    )
    @classmethod
    def _validate_positive_int(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v <= 0:
            raise ValueError(f"must be a positive integer, got {v!r}")
        return v

    @field_validator("num_workers")
    @classmethod
    def _validate_num_workers(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 32:
            raise ValueError(f"num_workers must be 1..32, got {v!r}")
        return v

    # Phase 28: caption-window validators. Both default to None which
    # lets the pipeline fall back to its own field defaults (caption_window=2
    # for GROBID, od_caption_window=5 for OpenDataLoader).
    @field_validator("caption_window")
    @classmethod
    def _validate_caption_window(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 50:
            raise ValueError(f"caption_window must be 1..50, got {v!r}")
        return v

    @field_validator("od_caption_window")
    @classmethod
    def _validate_od_caption_window(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 200:
            raise ValueError(f"od_caption_window must be 1..200, got {v!r}")
        return v

    @field_validator("min_panel_score")
    @classmethod
    def _validate_min_panel_score(cls, v: float | None) -> float | None:
        if v is None:
            return v
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"min_panel_score must be in [0.0, 1.0], got {v!r}")
        return v

    @field_validator("ocr_backend")
    @classmethod
    def _validate_ocr_backend(cls, v: str | None) -> str | None:
        if v is None:
            return v
        allowed = {"paddleocr", "easyocr"}
        if v not in allowed:
            raise ValueError(f"ocr_backend must be one of {sorted(allowed)}, got {v!r}")
        return v

    # Phase 29: GROBID retry + timeout validators
    @field_validator("grobid_max_retries")
    @classmethod
    def _validate_grobid_max_retries(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 10:
            raise ValueError(f"grobid_max_retries must be 1..10, got {v!r}")
        return v

    @field_validator("grobid_timeout")
    @classmethod
    def _validate_grobid_timeout(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 10 or v > 3600:
            raise ValueError(f"grobid_timeout must be 10..3600, got {v!r}")
        return v

    # Audit 2026-10-21 (B3): the GROBID URL is supplied by the API
    # caller and the server then makes outbound HTTP requests to it.
    # It is therefore validated on EVERY request (never once at
    # start-up): non-http(s) schemes and credential-bearing URLs are
    # always refused, and any host that resolves to a link-local /
    # unspecified / multicast / reserved address is refused too (the
    # classic SSRF payload: the cloud metadata endpoint at
    # 169.254.169.254).
    #
    # Loopback and RFC1918 are ALLOWED by default: GROBID is a local
    # service and the web form pre-fills http://localhost:8070, so
    # blocking them would silently disable the whole GROBID path.
    # RLPE_STRICT_GROBID_SSRF=1 enables the hardened policy (blocks
    # loopback / private as well); RLPE_ALLOW_ANY_GROBID_URL=1 waives
    # the address check entirely. See _validate_outbound_url().
    @field_validator("grobid_url")
    @classmethod
    def _validate_grobid_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        _validate_outbound_url(v, what="grobid_url")
        return v

    # Audit 2026-10-22: the PBDB endpoint is supplied by the API
    # caller and the server then makes outbound HTTP requests to it
    # (``rlpe.paleodb`` builds ``{endpoint}/taxa/list.json`` URLs and
    # calls ``urllib.request.urlopen``). It therefore gets the SAME
    # guard as ``grobid_url`` — it was previously UNVALIDATED, so the
    # endpoint doubled as an internal-network prober (the cloud
    # metadata address 169.254.169.254, RFC1918 hosts, localhost
    # services, ...). Reusing ``_validate_outbound_url`` keeps a
    # single SSRF policy for every caller-supplied URL.
    #
    # An empty / whitespace-only value means "use the default PBDB
    # endpoint" (``rlpe.paleodb.DEFAULT_ENDPOINT``) — it is
    # normalised to ``None`` so the field is dropped from the
    # ``model_dump(exclude_none=True)`` payload exactly as before.
    @field_validator("paleodb_endpoint")
    @classmethod
    def _validate_paleodb_endpoint(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v:
            return None
        _validate_outbound_url(v, what="paleodb_endpoint")
        return v

    @field_validator("paleodb_cache_dir")
    @classmethod
    def _validate_paleodb_cache_dir(cls, v: str | None) -> str | None:
        return _safe_paleodb_cache_dir(v)

    @model_validator(mode="before")
    @classmethod
    def _log_unknown_fields(cls, values: Any) -> Any:
        # Pydantic v2 defaults to ``extra="ignore"`` which silently
        # drops unknown keys — a frontend typo (e.g. ``llm_api_kay``
        # instead of ``llm_api_key``) would run the pipeline without
        # the API key with no visible failure. Surface the dropped
        # keys at warning level so the typo is at least visible in
        # the server logs. (We don't use ``extra="forbid"`` because
        # the public API surface is allowed to grow over time, and
        # breaking every consumer on each new field is worse than
        # the silent-drop risk once the warning is in place.)
        if isinstance(values, dict):
            known = set(cls.model_fields.keys())
            unknown = sorted(set(values.keys()) - known)
            if unknown:
                logger.warning(
                    "JobOptions dropped unknown fields: %s (check the frontend / caller for typos)",
                    unknown,
                )
        return values


class FallbackDecisionRequest(BaseModel):
    """User response when LLM LLM API errors and the pipeline is paused."""

    job_id: str
    action: str  # "gemma4" | "rules" | "stop" | "retry"


# In-memory fallback-request registry: job_id -> (error_info, threading.Event, decision)
# WARNING: this dict is PER-PROCESS. If you run uvicorn with --workers N>1, the
# frontend may poll a different worker than the one running the job. To support
# multi-worker mode, set RLPE_REDIS_URL and use the redis-backed registry below.
FALLBACK_PENDING: dict[str, dict[str, Any]] = {}

# Phase F-3 NIT-4 (TTL cleanup): the previous version had no
# mechanism to evict stale entries — a worker that crashed
# mid-wait (e.g. SIGKILL, OOM, container restart) would leave
# the FALLBACK_PENDING entry behind forever, bloating the dict
# on long-running API servers. We now stamp every entry with a
# ``_created_at`` timestamp and evict entries older than
# ``FALLBACK_PENDING_TTL_SEC`` opportunistically on every miss
# (cheap, runs on a user-driven path that already touches the
# dict). The lifespan startup hook also does a single full sweep
# so a server restart recovers the full state.
import time as _time_for_pending

FALLBACK_PENDING_TTL_SEC: int = (
    3600  # 1 hour — popup's max wait is 5 min, so stale by 1h means orphaned
)


def _purge_stale_fallback_pending() -> int:
    """Best-effort eviction of FALLBACK_PENDING entries older than the
    TTL. Returns the count of entries evicted.

    Called opportunistically from access paths (cheaper than a
    dedicated background thread) plus once at lifespan startup. The
    lock is held for the duration of the sweep so no race with
    concurrent registrations.
    """
    now = _time_for_pending.time()
    stale: list[str] = []
    with RESULT_LOCK:
        for jid, entry in FALLBACK_PENDING.items():
            created = entry.get("_created_at")
            if created is None:
                # Back-compat: older entries (still in memory from
                # before the TTL upgrade) don't have a timestamp;
                # treat them as "infinitely old" and evict to force
                # the next request to re-register if the worker is
                # still alive.
                stale.append(jid)
                continue
            if (now - float(created)) > FALLBACK_PENDING_TTL_SEC:
                stale.append(jid)
        for jid in stale:
            FALLBACK_PENDING.pop(jid, None)
    return len(stale)


# ``lifespan`` replaces the deprecated ``on_event("startup")`` (removed in
# FastAPI 0.110+). The previous decorator still works on 0.111.0 but
# triggers a ``DeprecationWarning`` and is gone in 0.120+. The context
# manager form is the recommended one and works across all supported
# FastAPI versions.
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
    with RESULT_LOCK:
        active = {
            job_id
            for job_id, job in RESULT_CACHE.items()
            if job.get("status") in {"running", "queued", "awaiting_user_decision"}
        }
    victims = retention.plan(WORK_DIR, days, active_ids=active)
    deleted = 0
    freed = 0
    for root in victims:
        try:
            _files, nbytes = retention.remove(root)
        except OSError as exc:
            logger.warning("retention: could not delete %s (%s)", root.name, exc)
            continue
        with RESULT_LOCK:
            RESULT_CACHE.pop(root.name, None)
        if not root.name.startswith("cli_"):
            _remember_deleted_job(root.name)
        deleted += 1
        freed += nbytes
    if not deleted:
        return
    # Reclaim the PDF blobs those jobs held. A blob that no job links to any
    # more has a link count of 1, so this can only touch orphans.
    blobs = 0
    blob_bytes = 0
    try:
        blobs, blob_bytes = file_store.sweep_unreferenced(PDF_BLOB_DIR, min_age_sec=0)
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
    n = _load_existing_jobs_from_disk()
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
    _sweep_orphan_uploads()
    _run_retention_pass()
    # 2026-12-14: reclaim PDF blobs orphaned by a crash (a delete that
    # never reached the post-rmtree sweep, or a killed upload). Cheap: one
    # stat per blob, no job directory is walked.
    try:
        swept, freed = file_store.sweep_unreferenced(PDF_BLOB_DIR)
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
    evicted = _purge_stale_fallback_pending()
    if evicted:
        import logging as _log2

        _log2.getLogger("rlpe.api").info(
            "Startup TTL sweep evicted %d stale FALLBACK_PENDING entry/entries",
            evicted,
        )
    yield


app = FastAPI(
    title="RLPE API - Radiolarian Plate Extractor",
    version="1.1.0",
    description="Web API for radiolarian figure extraction from PDF literature",
    lifespan=_lifespan,
)

# Enable CORS for frontend. Browsers reject
# ``Access-Control-Allow-Origin: *`` combined with
# ``Access-Control-Allow-Credentials: true`` (per the CORS spec), so
# credentials must be ``False`` unless we list a specific origin set.
# For a research tool that is normally served from the same origin
# via FastAPI's StaticFiles, wildcard origin + no credentials is the
# correct pairing — the previous combination silently dropped the
# ``Allow-Credentials`` header in browsers, breaking any cookie-based
# auth and confusing the operator about why logins weren't sticking.
app.add_middleware(
    CORSMiddleware,
    # audit 2026-08-19 phase 5e (M-26): origins resolved from
    # ``RLPE_CORS_ALLOWED_ORIGINS`` (comma-separated). Default is
    # the loopback-only safe set defined in
    # ``_DEFAULT_CORS_ALLOWED_ORIGINS`` above; the wildcard ``*``
    # is REJECTED by ``_resolve_cors_allowed_origins``.
    #
    # audit 2026-10-22: the methods allow-list was tightened from
    # ``["*"]`` to ``["GET","POST"]`` on the (wrong) assumption that
    # every endpoint in this service is one of those two — but the
    # router also serves four DELETE endpoints (``DELETE /jobs/{id}``,
    # ``DELETE /results``, ``DELETE /results/batch`` and
    # ``DELETE /system/llm-providers/{id}``). A cross-origin
    # preflight for DELETE therefore failed with
    # ``400 Disallowed CORS method`` and the web SPA could never
    # delete anything from another origin. The list now names the
    # methods the router actually serves; PUT / PATCH are listed for
    # completeness but no endpoint uses them today. A wildcard
    # methods list is still avoided — it would let any allowed
    # origin drive every verb against the jobs router.
    # Headers are restricted to the two the frontend actually
    # sends: ``X-API-Key`` for the optional key header and
    # ``Content-Type`` for the JSON / multipart uploads.
    allow_origins=_resolve_cors_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "PUT", "PATCH"],
    allow_headers=["X-API-Key", "Content-Type"],
)
app.add_middleware(_UploadSizeLimitMiddleware)


# ------------------------------------------------------------------
# Security headers — audit 2026-08-19 phase 5b (M-5)
# ------------------------------------------------------------------
# The Content-Security-Policy below is the SINGLE source of truth for
# the response header. ``web/index.html`` carries the SAME policy in a
# ``<meta http-equiv="Content-Security-Policy">`` tag; the two must
# stay identical because a browser enforces the INTERSECTION of the
# meta policy and the response header (the header wins where they
# disagree), so a stricter header silently overrides the page's own
# policy.
#
# audit 2026-10-22: the previous value was the bare
# ``default-src 'self'``. That is far too strict for the web SPA:
#
#   * ``style-src`` fell back to ``default-src 'self'``, so every
#     inline ``style="..."`` attribute in the page was BLOCKED — the
#     buttons collapsed from a row into a column, the progress bars
#     lost their widths and the error banners lost their colours.
#   * ``script-src`` fell back to ``default-src 'self'`` too, so the
#     inline event attributes (``onclick="..."``) were blocked as well.
#   * ``connect-src`` fell back to ``default-src 'self'``, which would
#     break the operator who points the SPA at a different API origin
#     in the settings panel.
#
# The explicit policy below keeps the same-origin default while
# allowing the inline styles the page actually uses and letting the
# operator configure an arbitrary API base URL. ``script-src`` stays
# at ``'self'`` (no ``'unsafe-inline'``) — the frontend moves its
# inline event attributes to delegated listeners instead.
# ``frame-ancestors`` is only honoured in a response header (a ``meta``
# tag is ignored for it), so it stays here.
_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' http: https:; "
    "font-src 'self'; "
    "frame-ancestors 'none'"
)


#
# Three "best-practice" headers that cost nothing and shut off the
# most common browser-side attack vectors:
#
# * X-Content-Type-Options: nosniff — disable MIME sniffing so a
#   crafted response can't be reinterpreted as a script.
# * X-Frame-Options: DENY — never allow this API to be framed
#   (clickjacking defence; the API has no UI to embed anyway).
# * Referrer-Policy: no-referrer — don't leak the request URL
#   (which can include ``?job_id=...`` tokens) to third parties.
#
# Implemented via the ``@app.middleware("http")`` decorator
# (FastAPI's native middleware API) rather than
# ``starlette.middleware.base.BaseHTTPMiddleware``. The Starlette
# class has a well-known issue where exceptions from the inner app
# propagate through ``call_next`` and bypass the ``response.headers``
# assignment — so a 500 from the global exception handler would
# miss these headers. FastAPI's ``@app.middleware("http")`` form
# wraps the response in a way that runs the post-processing code
# on the actual response object (success OR exception-handler
# response), so the headers are applied uniformly.
@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    # Phase 6b NIT-4: HSTS tells browsers to only use HTTPS for the
    # next year. The API runs on loopback in dev, so this is a
    # no-op for dev users; it activates once the operator fronts the
    # app with a TLS-terminating proxy.
    response.headers.setdefault(
        "Strict-Transport-Security",
        "max-age=31536000; includeSubDomains",
    )
    # Phase 6b NIT-4: CSP locks down what the API's responses can be
    # used for in a browser context — none of the API endpoints are
    # meant to be embedded in a third-party page. The explicit policy
    # is defined once in ``_CSP_POLICY`` (see the comment above).
    response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
    return response


# ------------------------------------------------------------------
# Global exception handler — audit 2026-08-19 phase 5b (M-1)
# ------------------------------------------------------------------
# Catches any uncaught exception and returns a sanitised 500. The
# default FastAPI behaviour is to return a JSON body that includes
# ``"traceback"`` for ``debug=True``, OR an opaque ``Internal Server
# Error`` for ``debug=False``. Neither is ideal here:
#
# * With ``debug=False`` the response is bare and the traceback
#   vanishes from the operator's view.
# * With ``debug=True`` the traceback leaks site-packages absolute
#   paths, the Python version, and dependency module names to anyone
#   who can trigger an exception.
#
# The handler below explicitly logs the full traceback server-side
# (via ``logger.exception``) and ships a sanitised payload to the
# client — just ``"Internal server error"`` plus the exception type
# name so the operator can correlate with the log line.
#
# The security headers are also attached here directly. Starlette's
# ``BaseHTTPMiddleware`` (which ``@app.middleware("http")`` uses
# internally) has a known issue where exceptions propagating
# through ``call_next`` bypass the post-processing code, so a 500
# from THIS handler would miss the X-Content-Type-Options /
# X-Frame-Options / Referrer-Policy headers set by the security
# middleware. Setting them here makes the contract hold for BOTH
# the success path (handled by the middleware) AND the exception
# path (handled by this handler).
@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "type": type(exc).__name__,
        },
        headers={
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            # Phase 6b NIT-4: HSTS + CSP — see security middleware
            # comment for rationale.
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
            "Content-Security-Policy": _CSP_POLICY,
        },
    )


# Audit 2026-08-19: the ``/system/test-llm`` endpoint must accept
# empty / partial bodies (e.g. ``{}``) without raising HTTP 422.
# The frontend posts ``{}`` when the user just wants to test the
# .env-loaded key.  FastAPI's default RequestValidationError maps to
# 422, which the test does not expect.  We override here so that any
# validation error on this endpoint returns 200 with a JSON error
# body — the same shape the handler itself uses for logical failures
# (missing key, auth error, …).
@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Audit 2026-09-01 (architectural P0 #6): this handler was registered
    # globally because ``/system/test-llm`` *intentionally* accepts
    # partial / empty bodies — a 422 there would block the frontend's
    # connectivity test. But because FastAPI exception handlers are
    # process-wide, the same handler was also masking real 422s on every
    # other endpoint with a 200 + {"ok": false}, breaking:
    #   - frontend ``if (status === 200) → success`` checks
    #   - Prometheus / uptime monitoring that alerts on 4xx
    #   - OpenAPI clients that retry on 5xx
    # Now scoped: only the ``/system/test-llm`` endpoint gets the
    # "always-200 with structured error" response; every other route
    # gets the default 422 the framework already provides.
    path = request.url.path
    if path != "/system/test-llm":
        # Re-raise so FastAPI's default handler emits the standard 422
        # response (matches the OpenAPI schema).
        from fastapi.exceptions import RequestValidationError as _RVE

        raise _RVE(exc.errors())
    logger.debug("RequestValidationError on %s %s: %s", request.method, path, exc)
    return JSONResponse(
        status_code=200,
        content={
            "ok": False,
            "error": f"invalid_body: {exc}",
            "error_type": "ValidationError",
        },
        headers={
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
            "Content-Security-Policy": _CSP_POLICY,
        },
    )


# ------------------------------------------------------------------
# API key auth — audit 2026-08-19 phase 5b (M-4) + 2026-09-03 (BLOCKER-#3)
# ------------------------------------------------------------------
# The API runs a paid LLM LLM / Anthropic key and can spend real
# money in minutes if anyone on the LAN can hit ``/jobs/upload`` or
# ``/system/test-llm``. When ``RLPE_API_KEY`` is set in the server's
# environment, every sensitive endpoint requires the same credential.
# HTTP clients send it in the ``X-API-Key`` request header; browser
# WebSocket clients use the ``rlpe-api-key`` subprotocol convention below.
#
# When ``RLPE_API_KEY`` is NOT set:
#   * If the server is bound to a loopback interface (the
#     ``run_web_server.py`` default; see ``RLPE_HOST``), the dependency
#     is a no-op so existing workflows (tests, the SPA on loopback)
#     keep working without configuration. The SPA's "Settings -> API
#     access key" input then simply stays empty.
#   * If the server is bound to a LAN-reachable interface
#     (``RLPE_HOST=0.0.0.0`` or a routable IP), ``require_api_key``
#     fails fast with HTTP 503 — there is no silent auth-free mode for
#     remote bindings. This is the fail-secure posture (BLOCKER-#3)
#     closing the historical opt-in LAN exposure.
#
# Opt-in: set ``RLPE_API_KEY`` to a known string in the server's env.
# The client then sends the same string in the ``X-API-Key`` request
# header (the only channel this dependency reads — there is no query
# parameter fallback). The web SPA stores it in localStorage under the
# key ``rlpe.apiAccessKey`` and injects it into every request.
def _is_loopback_bind() -> bool:
    """Return True iff the configured server host is a loopback interface.

    Honours ``RLPE_HOST`` (the same env var ``run_web_server.py`` reads)
    and falls back to 127.0.0.1 — matching the audit-fixed default in
    ``run_web_server.py`` line 129. IPv6 loopback ``::1`` and
    ``localhost`` are also recognised. Numeric catch-all binds
    (``0.0.0.0``, ``::``) are NOT loopback (audit BLOCKER-#3).
    """
    host = os.environ.get("RLPE_HOST", "127.0.0.1").strip().lower()
    if host in ("127.0.0.1", "::1", "localhost", "[::1]"):
        return True
    # Catch-all binds (0.0.0.0, ::) explicitly exclude — they reach the LAN.
    return False


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """FastAPI dependency enforcing the optional ``RLPE_API_KEY`` gate.

    The key is read from the ``X-API-Key`` REQUEST HEADER — the
    parameter below is bound to it via ``alias="X-API-Key"``. There is
    deliberately no query-parameter fallback: a key in the URL leaks
    into browser history, proxy logs and ``Referer`` headers. The web
    SPA sends the header on every request (the "Settings -> API access
    key" input, localStorage key ``rlpe.apiAccessKey``).
    """
    expected = os.environ.get("RLPE_API_KEY") or None
    if expected is not None and not expected.strip():
        expected = None
    if expected is None:
        if not _is_loopback_bind():
            # Audit 2026-09-03 (BLOCKER-#3): fail-secure on LAN-exposed bind.
            # The previous behaviour was a silent no-op, which let a
            # ``uvicorn ... --host 0.0.0.0`` deployment accept any LAN
            # request as if auth were configured. We close that path with
            # an explicit 503 — the operator must set RLPE_API_KEY to
            # bind to a non-loopback interface.
            raise HTTPException(
                status_code=503,
                detail=(
                    "API requires RLPE_API_KEY when bound to a non-loopback "
                    "host (current RLPE_HOST="
                    + os.environ.get("RLPE_HOST", "")
                    + "). Set RLPE_API_KEY=<secret> before binding 0.0.0.0 or "
                    "any routable interface."
                ),
                headers={"WWW-Authenticate": "ApiKey"},
            )
        # Loopback bind + no key — return early so the dependency is a
        # no-op for the local dev / test case. The web SPA does NOT
        # need a key in this mode: it has a "Settings -> API access key"
        # input (localStorage key ``rlpe.apiAccessKey``) whose value is
        # sent as the ``X-API-Key`` header, and that input simply stays
        # empty when the server has no ``RLPE_API_KEY`` configured.
        # (``run_web_server.py`` still prints an ephemeral key to stderr
        # at startup, but only as a convenience for operators who want
        # to switch auth ON without restarting — the server never
        # requires it and no SPA banner asks for it.)
        return
    if x_api_key is None:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    # Constant-time comparison guards against timing side-channels.
    if not hmac.compare_digest(str(x_api_key).encode("utf-8"), str(expected).encode("utf-8")):
        raise HTTPException(
            status_code=403,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


_WS_AUTH_PROTOCOL = "rlpe-api-key"


def _websocket_api_key(websocket: WebSocket) -> tuple[str | None, str | None]:
    """Return the WebSocket credential and the protocol to acknowledge.

    Browsers cannot add ``X-API-Key`` to a WebSocket handshake. The SPA
    therefore offers ``rlpe-api-key`` followed by a base64url-encoded key
    as two subprotocol tokens. The server acknowledges only the marker,
    never the credential-bearing token, and the key never appears in the
    URL (so it cannot leak through URL/access logs). Non-browser clients
    may still use the ordinary ``X-API-Key`` header.
    """
    offered = [
        item.strip()
        for item in websocket.headers.get("sec-websocket-protocol", "").split(",")
        if item.strip()
    ]
    selected = _WS_AUTH_PROTOCOL if _WS_AUTH_PROTOCOL in offered else None

    header_key = websocket.headers.get("x-api-key")
    if header_key is not None:
        return header_key, selected

    if selected is None:
        return None, None

    marker_index = offered.index(selected)
    if marker_index + 1 >= len(offered):
        return None, selected
    token = offered[marker_index + 1]
    try:
        padded = token + "=" * (-len(token) % 4)
        raw = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
        return raw.decode("utf-8"), selected
    except (UnicodeEncodeError, UnicodeDecodeError, binascii.Error, ValueError):
        return None, selected


if WEB_DIR is not None:
    # No-cache headers for the dev-mode static files so JS / CSS edits
    # propagate without the operator having to hard-refresh. Cache
    # busting is also wired into the script/link tags in index.html
    # so a stale browser still re-fetches the new content. The
    # trade-off (no intermediate cache) is fine for a research tool
    # served from a single dev box.
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request as _Req

    class _NoCacheStatic(BaseHTTPMiddleware):
        async def dispatch(self, request: _Req, call_next):
            response = await call_next(request)
            if request.url.path.startswith("/web/"):
                response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
                response.headers["Pragma"] = "no-cache"
                response.headers["Expires"] = "0"
            return response

    app.add_middleware(_NoCacheStatic)
    app.mount("/web", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


# ------------------------------------------------------------------
# Startup: load previously completed jobs from disk into RESULT_CACHE
# ------------------------------------------------------------------
def _deleted_jobs_path() -> Path:
    """Path of the persisted "deleted job" tombstone list.

    DELETE /jobs/{id}?delete_files=false only drops the in-memory cache
    entry, so the next startup scan used to resurrect the job from its
    on-disk matches.jsonl. The tombstone records those ids so a restart
    keeps the user's deletion.
    """

    return WORK_DIR / ".deleted_jobs.json"


_DELETED_JOB_ID_RE = re.compile(r'"([^"\\\r\n]{1,128})"')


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
    return {match for match in _DELETED_JOB_ID_RE.findall(text) if match.strip()}


def _load_deleted_job_ids() -> set[str]:
    path = _deleted_jobs_path()
    try:
        if not path.is_file():
            return set()
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        salvaged = _salvage_deleted_job_ids(path)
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
    ids = _load_deleted_job_ids()
    ids.add(job_id)
    path = _deleted_jobs_path()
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
    if WORK_DIR.exists():
        for child in sorted(WORK_DIR.iterdir()):
            # 2026-12-14: skip helper directories such as "_pdf_blobs"
            # (the content-addressed PDF store); they never hold a job.
            if child.is_dir() and not child.name.startswith("_"):
                roots.append((child, child.name))
    # Also scan project root work/ for ad-hoc CLI runs.
    cli_work = APP_ROOT / "work"
    if cli_work.exists() and cli_work.resolve() != WORK_DIR.resolve():
        # Synthesize a stable job_id from a hash of the path so it can be referenced.
        import hashlib

        jid = (
            "cli_"
            + hashlib.md5(str(cli_work.resolve()).encode(), usedforsecurity=False).hexdigest()[:12]
        )
        roots.append((cli_work, jid))

    deleted_jids = _load_deleted_job_ids()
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
        RESULT_CACHE[jid] = {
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
        _paper_views = _load_paper_views_from_disk(root)
        if _paper_views:
            RESULT_CACHE[jid].update(_paper_views)
        # Rewrite absolute panel_path to a URL the browser can fetch
        # (frontend's resolveAssetUrl treats /-prefixed paths as API URLs).
        for row in rows:
            p = row.get("panel_path")
            if p and not str(p).startswith("/jobs/"):
                try:
                    rel = _resolve_under(p, root).relative_to(root.resolve())
                    row["panel_path"] = f"/jobs/{jid}/files/{_url_quote(rel.as_posix(), safe='/')}"
                except ValueError:
                    # path is outside the job root; leave it as-is
                    pass
        loaded += 1
    return loaded


@app.get("/")
def root():
    if WEB_DIR is not None:
        index_path = WEB_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
    return {"status": "ok", "service": "rlpe-api", "docs": "/docs", "web": "/web"}


@app.get("/css/{file_path:path}")
def web_css(file_path: str):
    if WEB_DIR is None:
        raise HTTPException(status_code=404, detail="Web assets not found")
    # Path-traversal defense (audit): reject literal "..", "\\", and
    # absolute-path payloads BEFORE any filesystem resolution so the
    # safe-input contract is obvious from a quick read of the
    # function.
    if (
        ".." in file_path.split("/")
        or ".." in file_path.split("\\")
        or file_path.startswith(("/", "\\"))
    ):
        raise HTTPException(status_code=400, detail="Invalid asset path")
    css_root = (WEB_DIR / "css").resolve()
    target = (css_root / file_path).resolve()
    # ``strict=True`` makes relative_to raise ValueError when target is
    # outside css_root (the default behavior). The previous version
    # only raised when the result needed normalization, so a symlink
    # under css_root/ pointing OUTSIDE the root would silently pass
    # the check and serve an arbitrary file. Resolving both paths
    # BEFORE the relative_to check further reduces the
    # symlink-bypass surface.
    try:
        # audit 2026-07-26 M15: do NOT pass strict=True - it is only
        # available on Python 3.12+ (raises TypeError on 3.11) and
        # requires the path to exist, which would turn a missing-file
        # 404 below into a 400. Both paths are already resolve()d
        # above, so a plain relative_to is sufficient for the
        # symlink-bypass guard.
        target.relative_to(css_root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid asset path")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    # Refuse symlinks whose target resolves outside css_root.
    # ``resolve()`` already follows symlinks; if ``target`` was a
    # symlink pointing outside the root, the relative_to check above
    # would have raised (since ``target`` was already resolved), but
    # belt-and-braces guards against any future relaxation.
    if target.is_symlink():
        real = target.resolve(strict=True)
        try:
            real.relative_to(css_root, strict=True)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid asset path")
    return FileResponse(target)


@app.get("/js/{file_path:path}")
def web_js(file_path: str):
    if WEB_DIR is None:
        raise HTTPException(status_code=404, detail="Web assets not found")
    # Path-traversal defense (audit): reject literal "..", "\\", and
    # absolute-path payloads BEFORE any filesystem resolution so the
    # safe-input contract is obvious from a quick read of the
    # function. Mirrors the same guards used by ``web_css`` above.
    if (
        ".." in file_path.split("/")
        or ".." in file_path.split("\\")
        or file_path.startswith(("/", "\\"))
    ):
        raise HTTPException(status_code=400, detail="Invalid asset path")
    js_root = (WEB_DIR / "js").resolve()
    target = (js_root / file_path).resolve()
    # ``strict=True`` makes relative_to raise ValueError when target is
    # outside js_root (the default behavior). The previous version
    # only raised when the result needed normalization, so a symlink
    # under js_root/ pointing OUTSIDE the root would silently pass
    # the check and serve an arbitrary file. Resolving both paths
    # BEFORE the relative_to check further reduces the
    # symlink-bypass surface.
    try:
        # audit 2026-07-26 M15: do NOT pass strict=True - it is only
        # available on Python 3.12+ (raises TypeError on 3.11) and
        # requires the path to exist, which would turn a missing-file
        # 404 below into a 400. Both paths are already resolve()d
        # above, so a plain relative_to is sufficient for the
        # symlink-bypass guard. (The previous version of this handler
        # inconsistently passed strict=True here even though the
        # sibling web_css handler deliberately does not.)
        target.relative_to(js_root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid asset path")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    # Refuse symlinks whose target resolves outside js_root.
    # ``resolve()`` already follows symlinks; if ``target`` was a
    # symlink pointing outside the root, the relative_to check above
    # would have raised (since ``target`` was already resolved), but
    # belt-and-braces guards against any future relaxation.
    if target.is_symlink():
        real = target.resolve(strict=True)
        try:
            # strict=True is safe here because ``real`` came from
            # ``resolve(strict=True)`` above and is guaranteed to
            # exist; we use it to raise ValueError when the symlink
            # chain points outside js_root.
            real.relative_to(js_root, strict=True)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid asset path")
    return FileResponse(target)


@app.get("/favicon.ico")
def favicon():
    if WEB_DIR is None:
        return Response(status_code=204)
    target = WEB_DIR / "favicon.ico"
    if not target.exists() or not target.is_file():
        return Response(status_code=204)
    return FileResponse(target)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


# Phase 6b NIT-5: CORS preflight fallback for paths that don't have
# their own OPTIONS handler. Without this, browsers see ``405 Method
# Not Allowed`` from the FastAPI router for cross-origin requests to
# any path that doesn't define OPTIONS explicitly — which breaks
# ``fetch(..., {method: 'GET'})`` from the LAN SPA in some preflight
# edge cases (e.g. custom headers that the SPA occasionally sends).
# Returning ``204`` with the full security-header set lets the browser
# proceed with the actual request.
@app.options("/{path:path}", include_in_schema=False)
def options_preflight(path: str) -> Response:  # noqa: ARG001  (path consumed by route)
    return Response(
        status_code=204,
        headers={
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
            "Content-Security-Policy": _CSP_POLICY,
        },
    )


@app.post("/jobs/upload", response_model=JobStatus)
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
        validated = JobOptions(**(raw_options if isinstance(raw_options, dict) else {}))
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
    max_size = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            cl = int(content_length)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if cl < 0 or cl > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit.",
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
    save_path = UPLOAD_DIR / f"{job_id}_{safe_filename}"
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
                        detail=f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit.",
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
    with RESULT_LOCK:
        RESULT_CACHE[job_id] = {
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
            "_root": str((WORK_DIR / job_id).resolve()),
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
        if not JOB_CONCURRENCY.acquire(timeout=_JOB_QUEUE_TIMEOUT):
            # Slot unavailable within the deadline. Nothing here can
            # change the already-sent response, so record the terminal
            # state the polling clients read (see the P1-2 note above).
            with RESULT_LOCK:
                entry = RESULT_CACHE.get(args[0])
                if entry is not None:
                    entry["status"] = "queued_timeout"
                    entry["detail"] = (
                        f"Server at max concurrency (RLPE_MAX_JOBS="
                        f"{_RLPE_MAX_JOBS}); could not acquire slot "
                        f"within {_JOB_QUEUE_TIMEOUT}s. Retry."
                    )
                    entry["progress"] = 0
            return
        try:
            return _run_job(*args, **kwargs)
        finally:
            JOB_CONCURRENCY.release()

    background_tasks.add_task(_run_job_with_concurrency, job_id, save_path, job_options)
    return JobStatus(job_id=job_id, status="queued", created_at=now, filename=safe_filename)


@app.get("/jobs/{job_id}/status", response_model=JobStatus)
def job_status(job_id: str, _auth: None = Depends(require_api_key)):
    with RESULT_LOCK:
        job = dict(RESULT_CACHE.get(job_id) or {})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(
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
    with RESULT_LOCK:
        job = dict(RESULT_CACHE.get(job_id) or {})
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


@app.get("/jobs/{job_id}/stream")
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
    first_payload = _job_status_payload(job_id)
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
        req = _stream_request_ref.get()
        payload = first_payload
        # Emit the initial event immediately so the client sees the
        # job's current state on connect (no 1-second wait).
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        if payload.get("status") in terminal_states:
            return
        while True:
            await _asyncio.sleep(_SSE_POLL_INTERVAL_SEC)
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
            payload = _job_status_payload(job_id)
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


@app.websocket("/ws/jobs/{job_id}")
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

    api_key, accepted_subprotocol = _websocket_api_key(websocket)
    try:
        require_api_key(x_api_key=api_key)
    except HTTPException as exc:
        close_code = 1008 if exc.status_code == 403 else 1011
        reason = "invalid_api_key" if close_code == 1008 else "api_auth_unavailable"
        await websocket.close(code=close_code, reason=reason)
        return

    await websocket.accept(subprotocol=accepted_subprotocol)
    try:
        payload = _job_status_payload(job_id)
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
            await _asyncio.sleep(_WS_POLL_INTERVAL_SEC)
            payload = _job_status_payload(job_id)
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


@app.get("/jobs")
def list_jobs(_auth: None = Depends(require_api_key)) -> list[JobStatus]:
    """List all jobs with their current status."""
    with RESULT_LOCK:
        items = [(job_id, dict(job)) for job_id, job in RESULT_CACHE.items()]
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


@app.get("/jobs/{job_id}/files/{file_path:path}")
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
    _validate_job_id(job_id)
    # 2026-12-14 (P2-4): the id whitelist alone does NOT make this a
    # job-scoped endpoint. ``corrections`` passes it and has no cache entry,
    # so the root fell back to ``WORK_DIR/corrections`` and the global review
    # log was served. Require proof that the id names a known job.
    if not _is_known_job(job_id):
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
    job_root = _resolve_job_root_for_read(job_id)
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


@app.get("/jobs/{job_id}/result")
def job_result(
    job_id: str,
    _auth: None = Depends(require_api_key),
):
    job = RESULT_CACHE.get(job_id)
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


@app.get("/jobs/{job_id}/export.xlsx")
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
    job = RESULT_CACHE.get(job_id)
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
    paper_id_list = _split_csv(paper_ids)
    species_list = _split_csv(species)
    panel_id_list = _split_csv(panel_ids)
    search_term = (search or "").strip().lower()
    try:
        from ..exporters.xlsx import write_xlsx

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


@app.post("/jobs/{job_id}/cancel")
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
    with RESULT_LOCK:
        job = RESULT_CACHE.get(job_id)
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
        pending = FALLBACK_PENDING.get(job_id)
        if pending is not None:
            ev = pending.get("event")
            if ev is not None:
                ev.set()
            FALLBACK_PENDING.pop(job_id, None)
    return {
        "status": "cancelled",
        "job_id": job_id,
        "was_running": was_running,
        "cancelled_at": job["cancelled_at"],
    }


# ------------------------------------------------------------------
# Delete: remove one or more jobs from RESULT_CACHE and (optionally)
# delete their on-disk files. Hardened against path traversal.
# ------------------------------------------------------------------
def _is_relative_to(p: Path, base: Path) -> bool:
    """Compat helper: True if p is the same as or under base."""
    try:
        p.relative_to(base)
        return True
    except ValueError:
        return False


def _resolve_job_root(job_id: str) -> Path | None:
    """Return the on-disk root directory for a job, or None if not found."""
    job = RESULT_CACHE.get(job_id)
    if not job:
        return None
    # Prefer the recorded root (used by jobs loaded from disk);
    # fall back to WORK_DIR/job_id for normal uploaded jobs.
    if job.get("_root"):
        return Path(job["_root"]).resolve()
    return (WORK_DIR / job_id).resolve()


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
    with RESULT_LOCK:
        job = RESULT_CACHE.get(job_id)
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
        RESULT_CACHE.pop(job_id, None)
        FALLBACK_PENDING.pop(job_id, None)
        # Keep the deletion across a restart even when the files stay.
        # 2026-12-14: never record a CLI-derived id. cli_<md5(path)> names
        # the SHARED work/ directory, not one run, so a tombstone for it
        # would hide every future CLI result forever.
        if not job_id.startswith("cli_"):
            _remember_deleted_job(job_id)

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
        for pdf in UPLOAD_DIR.glob(f"{job_id}_*"):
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
                if root == (APP_ROOT / "work").resolve():
                    cli_loaded = True
                else:
                    # Only allow deletion under known safe roots.
                    safe_roots = [WORK_DIR.resolve()]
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
                                _swept, _freed = file_store.sweep_unreferenced(PDF_BLOB_DIR)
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


class BatchDeleteRequest(BaseModel):
    # Phase 54 audit: M16 — cap per-id length and validate the shape.
    # A previous version accepted up to 200 ids of any length, so a
    # single 800 KB payload (200 × 4 KB strings) could trigger 200
    # concurrent ``root.rglob("*")`` walks. 64 chars matches the
    # hex/UUID lengths RLPE actually generates; the regex keeps typos
    # from accidentally matching valid jobs in subsequent operations.
    model_config = ConfigDict(extra="forbid")
    job_ids: list[str] = Field(..., max_length=200)
    delete_files: bool = True

    @field_validator("job_ids")
    @classmethod
    def _validate_job_ids(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        for jid in v:
            if not isinstance(jid, str) or len(jid) > 64 or len(jid) == 0:
                raise ValueError(f"job_id must be a non-empty string ≤ 64 chars, got {jid!r}")
            # Phase 55 audit MEDIUM-2 fix: reject duplicate job_ids.
            # Previously duplicates passed validation, causing _purge_job to be
            # called twice with the same id — the second call would return
            # 'not_found', making aggregate metrics misleading and the per-id
            # results list show inconsistent states for the same job_id.
            if jid in seen:
                raise ValueError(f"duplicate job_id: {jid!r}")
            seen.add(jid)
        return v


@app.delete("/jobs/{job_id}")
def delete_job(
    job_id: str,
    delete_files: bool = True,
    _auth: None = Depends(require_api_key),
):
    """Delete a single job. Use ``?delete_files=false`` to keep on-disk data."""
    return _purge_job(job_id, delete_files=delete_files)


@app.post("/jobs/batch-delete")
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


@app.get("/jobs/{job_id}/llm-fallback")
@app.get("/jobs/{job_id}/MiniMax-fallback", include_in_schema=False, deprecated=True)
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
    _purge_stale_fallback_pending()
    with RESULT_LOCK:
        pending = FALLBACK_PENDING.get(job_id)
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


@app.post("/jobs/{job_id}/llm-fallback")
@app.post("/jobs/{job_id}/MiniMax-fallback", include_in_schema=False, deprecated=True)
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
    with RESULT_LOCK:
        pending = FALLBACK_PENDING.get(job_id)
        if not pending:
            raise HTTPException(status_code=404, detail="No pending fallback for this job.")
        pending["decision"] = req.action
        ev = pending.get("event")
        if ev is not None:
            ev.set()
        # Restore status to running
        if job_id in RESULT_CACHE:
            RESULT_CACHE[job_id]["status"] = "running"
    return {"status": "ok", "job_id": job_id, "action": req.action}


@app.post("/review/correction")
def submit_correction(
    payload: ReviewCorrection,
    _auth: None = Depends(require_api_key),
):
    corrections_dir = ensure_dir(WORK_DIR / "corrections")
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
        applied = _flip_image_verified_in_cache(payload)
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
    target_panel = _panel_basename(payload.panel_path)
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
    scope = (payload.job_id or "").strip() or _job_id_from_files_url(payload.panel_path)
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
    with RESULT_LOCK:
        entry = RESULT_CACHE.get(scope)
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
                panel_name=_panel_basename(panel.get("panel_path")),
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
        _persist_results_to_disk(scope, entry.get("_root"), list(panels))
    return flipped


@app.get("/results")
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
    results: list[ResultRecord] = []
    skipped = 0  # rows skipped before reaching the offset window
    with RESULT_LOCK:
        items = [(job_id, dict(job)) for job_id, job in RESULT_CACHE.items()]
    # Whitelist the row fields the public schema knows about. The
    # pipeline writes additional internal fields (panel_local_path,
    # diagnostic flags, ...) that are not part of the API contract
    # and would either inflate the response or trip future strict
    # parsers downstream. ``ResultRecord.model_fields`` is the
    # authoritative list — keeping the filter here means adding a
    # new field to the schema is the only change needed.
    allowed = set(ResultRecord.model_fields.keys()) - {"job_id", "row_id"}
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
                digest = _row_fingerprint(row)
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
            filtered["row_id"] = _row_id(job_id, row, row_index, occurrence)
            try:
                results.append(ResultRecord(job_id=job_id, **filtered))
            except Exception as exc:
                logger.warning(
                    "Skipping malformed result row in job=%s: %s",
                    job_id,
                    exc,
                )
    return results


# ---------------------------------------------------------------------------
# Result-row delete endpoints (Round 16 UI addition).
#
# The /results table shows one row per panel extraction. Rows live inside a
# job's ``result`` list; they don't have their own top-level identity in
# RESULT_CACHE. We synthesise a stable ``row_id`` from the unique tuple
# ``(job_id, paper_id, figure_id, panel_id)`` and delete rows by filtering
# the job's result list against the requested row_ids.
#
# These endpoints deliberately only delete result rows — the job metadata
# and the on-disk pipeline output are kept so the operator can re-run or
# inspect after a clean-up pass.
# ---------------------------------------------------------------------------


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
            f"fp:{_row_fingerprint(row)}:{occurrence}"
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
        persisted_rows = _restore_panel_paths(job_id, root, rows)
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in persisted_rows)
        if text:
            text += "\n"
        _atomic_write_text(matches_path, text, encoding="utf-8")
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("M19: failed to persist matches.jsonl for job %s: %s", job_id, exc)
        return False


@app.delete("/results")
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
    with RESULT_LOCK:
        for job_id, job in RESULT_CACHE.items():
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
                _persist_results_to_disk(job_id, job.get("_root"), [])
    return {"removed": total_removed}


class DeleteRowsRequest(BaseModel):
    # Phase 54 audit: M15 — typed Pydantic request model. The previous
    # raw ``dict[str, list[str]]`` accepted ``{"row_ids": "abc"}`` (a
    # single string) and silently bypassed ``payload.get("row_ids") or
    # []`` — the string flowed straight into ``set(...)`` and then
    # ``if rid in row_ids`` did substring-style membership, producing
    # nonsense "not_found" counts. Pydantic v2 raises 422 on type
    # mismatch and a missing ``row_ids`` becomes a clear validation
    # error rather than a silent no-op.
    model_config = ConfigDict(extra="forbid")
    row_ids: list[str] = Field(default_factory=list)


@app.delete("/results/batch")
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
    with RESULT_LOCK:
        for job_id, job in RESULT_CACHE.items():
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
                    digest = _row_fingerprint(row)
                    occurrence = seen_rows.get(digest, 0)
                    seen_rows[digest] = occurrence + 1
                rid = _row_id(job_id, row, row_index, occurrence)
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
        with RESULT_LOCK:
            job = RESULT_CACHE.get(job_id)
            if job is None:
                # Job was purged between batch-delete and persist;
                # matches.jsonl was already removed by ``_purge_job``,
                # so there's nothing to write. Skip silently.
                continue
            snapshot_result = list(job.get("result") or [])
            snapshot_root = job.get("_root")
        _persist_results_to_disk(job_id, snapshot_root, snapshot_result)
    not_found = sorted(row_ids - matched_ids)
    return {"removed": removed, "not_found": len(not_found)}


@app.get("/system/info")
def system_info() -> dict[str, Any]:
    """Get system and configuration information."""
    with RESULT_LOCK:
        jobs = [dict(j) for j in RESULT_CACHE.values()]
    return {
        # Pull version from the rlpe package metadata so it stays in lock-step
        # with pyproject.toml (the previous hard-coded "1.1.0" silently
        # drifted whenever the package version was bumped).
        "version": _get_package_version(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "grobid_url": GROBID_URL,
        "active_jobs": sum(
            1 for j in jobs if j["status"] in {"queued", "running", "awaiting_user_decision"}
        ),
        "total_jobs": len(jobs),
        "completed_jobs": sum(1 for j in jobs if j["status"] == "done"),
        "failed_jobs": sum(1 for j in jobs if j["status"] == "failed"),
    }


# ---------------------------------------------------------------------------
# LLM status / test endpoints — used by the frontend onboarding panel to
# show "API Key configured / not configured" without leaking the key, and
# to let the operator click "Test API Key" before paying for a real run.
# ---------------------------------------------------------------------------


def _mask_api_key(key: str | None) -> str | None:
    """Return a non-revealing preview of an API key.

    ``sk-or-v1-abc...xyz`` becomes ``sk-...xyz`` so the operator can see
    *which* key is configured without us echoing it back. Empty / missing
    keys return None so the frontend can render the "not configured"
    state cleanly.

    Phase F-3 NIT: a key shorter than the ``MIN_KEY_LEN_FOR_MASK``
    threshold cannot be safely truncated without revealing most of it,
    so we return a distinct sentinel ``"(short)"`` instead of ``"***"``
    — that way the frontend can tell the operator "your key is set but
    is too short to preview safely" rather than conflating it with the
    "not configured" state.
    """
    MIN_KEY_LEN_FOR_MASK = 8  # less than this and the preview leaks most of the key
    if not key:
        return None
    s = str(key).strip()
    if not s:
        return None
    if len(s) < MIN_KEY_LEN_FOR_MASK:
        # Phase F-3 NIT: distinguish "configured-but-too-short" from
        # "not configured". The frontend renders the former with a
        # warning hint instead of a "configure your key" CTA.
        return "(short)"
    if len(s) == MIN_KEY_LEN_FOR_MASK:
        # Edge case: 8-char key — show only the first 2 chars as a hint.
        return f"{s[:2]}…"
    return f"{s[:3]}...{s[-4:]}"


@app.get("/system/llm-status")
def llm_status(
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Report whether the Anthropic-compatible LLM API is configured.

    Resolution order (F17): saved settings (``~/.rlpe/llm_api.json``,
    editable from the Web settings tab or the desktop GUI) first, then
    environment variables (``ANTHROPIC_API_KEY``, legacy vendor names
    still honoured as read-only fallbacks).

    Never returns the raw key. The masked preview helps operators
    confirm WHICH key is loaded. Returns aggregated call/token usage
    for completed jobs (cost accounting was removed in F17).
    """
    from ..llm_backends import resolve_llm_base_url, resolve_llm_model
    from ..llm_settings import load_llm_settings

    saved = load_llm_settings()
    env_key = (
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("MiniMax_API_KEY")
        or os.environ.get("MINIMAX_API_KEY")
        or ""
    ).strip()
    if saved.api_key:
        api_key = saved.api_key
        key_source = "saved:~/.rlpe/llm_api.json"
    elif env_key:
        api_key = env_key
        key_source = (
            "env:ANTHROPIC_API_KEY"
            if os.environ.get("ANTHROPIC_API_KEY")
            else (
                "env:MiniMax_API_KEY"
                if os.environ.get("MiniMax_API_KEY")
                else "env:MINIMAX_API_KEY"
            )
        )
    else:
        api_key = ""
        key_source = None
    key_configured = bool(api_key)

    # Aggregate LLM call counts across completed jobs. Each LLM API
    # call may generate multiple panel match rows (one per panel) that
    # share the same ``llm_request_id``; dedup on it so the call
    # counter is exact (1 per real API invocation).
    seen_requests: set[str] = set()
    no_id_count = 0  # fallback when request_id is missing
    total_input_tokens = 0
    total_output_tokens = 0
    with RESULT_LOCK:
        for job in RESULT_CACHE.values():
            if job.get("status") != "done":
                continue
            rows = job.get("result") or []
            for r in rows:
                md = (r or {}).get("metadata") or {}
                # F17 compat: rows produced before the rename carry the
                # vendor-branded key; reading both keeps the call counter
                # honest for old artifacts (one batch call = one count,
                # not one count per panel row).
                req_id = md.get("llm_request_id") or md.get("MiniMax_request_id")
                if not req_id:
                    no_id_count += 1
                    continue
                if req_id in seen_requests:
                    continue
                seen_requests.add(req_id)
                usage = md.get("llm_usage") or md.get("MiniMax_usage")  # F17 legacy fallback
                if isinstance(usage, dict):
                    try:
                        total_input_tokens += int(usage.get("input_tokens") or 0)
                    except (TypeError, ValueError):
                        pass
                    try:
                        total_output_tokens += int(usage.get("output_tokens") or 0)
                    except (TypeError, ValueError):
                        pass
    total_calls = len(seen_requests) + no_id_count

    # Resolved endpoint / model — what the pipeline will actually use
    # given saved settings + env. Empty string means "not configured"
    # (there is deliberately no vendor default since F17).
    probe_extra: dict[str, Any] = {}
    active_endpoint = resolve_llm_base_url(probe_extra)
    active_model = resolve_llm_model(probe_extra)
    saved_view = load_llm_settings()

    return {
        "key_configured": key_configured,
        "key_preview": _mask_api_key(api_key) if key_configured else None,
        "key_source": key_source,
        "active_endpoint": active_endpoint,
        "active_model": active_model,
        "active_profile": saved_view.profile_name,
        "base_url_configured": bool(active_endpoint),
        "model_configured": bool(active_model),
        "total_calls": total_calls,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        # Audit 2026-09-03 (BLOCKER-#2): surface the outbound policy
        # actually used at runtime so the SPA can render a consent
        # banner BEFORE the user uploads a PDF. ``host_bind`` and
        # ``api_auth_required`` mirror the fail-secure posture
        # (BLOCKER-#3) so a 0.0.0.0 listener without an API key is
        # impossible to miss in the UI.
        "data_outbound_policy_default": "api_redacted",
        "data_outbound_opt_in_set": bool(os.environ.get("RLPE_DATA_OUTBOUND_OPT_IN", "").strip()),
        "host_bind": os.environ.get("RLPE_HOST", "127.0.0.1"),
        "api_auth_required": bool(os.environ.get("RLPE_API_KEY")),
        "api_key_configured": key_configured,
    }


class LLMConfigRequest(BaseModel):
    """Body for POST /system/llm-config (F17).

    All fields optional:
      - ``base_url`` / ``model``: ``None`` = leave unchanged; a string
        (possibly empty) overwrites.
      - ``api_key``: ``None`` = leave the saved key untouched (so the
        frontend can edit the model without re-typing the key);
        ``""`` = explicitly clear the saved key; a non-empty string
        replaces it.
    """

    model_config = ConfigDict(extra="forbid")
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None


@app.get("/system/llm-config")
def get_llm_config(
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Return the persisted API configuration for the settings UI.

    The raw API key is NEVER returned — only a masked preview and a
    boolean so the UI can show "saved" vs "not set".
    """
    from ..llm_settings import load_llm_settings

    saved = load_llm_settings()
    return {
        "base_url": saved.base_url,
        "model": saved.model,
        "api_key_set": bool(saved.api_key),
        "api_key_preview": _mask_api_key(saved.api_key) if saved.api_key else None,
        "updated_at": saved.updated_at,
        "settings_path": str(llm_settings_path()),
    }


@app.post("/system/llm-config")
def post_llm_config(
    req: LLMConfigRequest,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Persist the API configuration (base_url / api_key / model).

    Writes ``~/.rlpe/llm_api.json`` (mode 0600). Subsequent job runs
    fall back to these values when the per-run options omit them.
    """
    from ..llm_settings import load_llm_settings, save_llm_settings

    saved = load_llm_settings()
    if req.base_url is not None:
        saved.base_url = req.base_url.strip()
    if req.model is not None:
        saved.model = req.model.strip()
    if req.api_key is not None:
        saved.api_key = req.api_key.strip()  # "" clears the key
    if saved.base_url:
        from urllib.parse import urlparse

        parsed = urlparse(saved.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise HTTPException(
                status_code=400,
                detail=f"base_url must include an http(s) scheme and host, got {saved.base_url!r}",
            )
    if req.api_key and not saved.base_url:
        raise HTTPException(
            status_code=400,
            detail="base_url is required when saving an api_key "
            "(no vendor default exists — fill in the API address first).",
        )
    save_llm_settings(saved)
    return get_llm_config()


class LLMProviderRequest(BaseModel):
    """Body for POST /system/llm-providers (F18 multi-provider presets).

    - With ``id``: update that preset in place. Without: create one.
    - ``api_key``: ``None`` = keep the stored key on update (required on
      create); ``""`` = explicitly clear it; non-empty = replace.
    - ``name`` / ``base_url`` / ``model`` overwrite when provided.
    - audit 2026-10-22: a missing / empty ``api_key`` on CREATE is
      refused with ``400`` (it used to raise an AttributeError and
      surface as a bare ``500``).
    """

    model_config = ConfigDict(extra="forbid")
    id: str | None = None
    name: str = ""
    base_url: str = ""
    api_key: str | None = None
    model: str = ""


def _provider_entry(p: Any, *, is_current: bool) -> dict[str, Any]:
    """Serialise a ProviderConfig for the API — the raw key NEVER leaves
    the process; only a masked preview and a boolean."""
    return {
        "id": p.id,
        "name": p.name,
        "base_url": p.base_url,
        "model": p.model,
        "api_key_set": bool(p.api_key),
        "api_key_preview": _mask_api_key(p.api_key) if p.api_key else None,
        "updated_at": p.updated_at,
        "current": is_current,
    }


@app.get("/system/llm-providers")
def list_llm_providers(
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """List all saved provider presets with the active one flagged."""
    from ..llm_settings import current_provider_id, list_providers

    providers = list_providers()
    current = current_provider_id()
    return {
        "current": current,
        "providers": [_provider_entry(p, is_current=(p.id == current)) for p in providers],
    }


@app.post("/system/llm-providers")
def save_llm_provider(
    req: LLMProviderRequest,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Create or update a provider preset (F18).

    Update semantics: fields overwrite; an absent (None) ``api_key``
    keeps the stored key so the model/address can be edited without
    re-typing the secret. Creating the first preset auto-activates it.

    audit 2026-10-22: a missing / empty ``api_key`` on CREATE is
    refused with ``400`` and an explicit message — the storage layer
    cannot store a ``None`` key (``rlpe.llm_settings`` calls
    ``provider.api_key.strip()``) and the resulting AttributeError used
    to surface as an opaque ``500``.
    """
    from ..llm_settings import ProviderConfig, get_provider, upsert_provider

    existing = get_provider(req.id) if req.id else None
    if req.id and existing is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider id: {req.id}")
    # audit 2026-10-22: creating a preset WITHOUT an api_key used to
    # crash with an AttributeError (``NoneType`` has no attribute
    # ``api_key``) and surface as a bare
    # ``500 {"detail": "Internal server error"}`` — the preset was
    # never created and the operator saw no reason why. The contract
    # documented on ``LLMProviderRequest`` already says the key is
    # required on create ("None = keep the stored key on update
    # (required on create)"), so refuse it explicitly with a 400
    # instead of letting it reach the storage layer
    # (``rlpe.llm_settings.upsert_provider`` calls
    # ``provider.api_key.strip()`` and would raise on ``None``).
    #
    # An EMPTY api_key is refused on create for the same reason: there
    # is nothing to "keep" and no stored key to clear, so the preset
    # would be born unusable. On UPDATE the semantics are unchanged —
    # an omitted (None) api_key keeps the stored secret and an empty
    # string explicitly clears it.
    if existing is None and not (req.api_key or "").strip():
        raise HTTPException(
            status_code=400,
            detail=(
                "api_key is required when creating a new provider preset. "
                "Send a non-empty api_key, or include the provider id to "
                "update an existing preset (an omitted api_key then keeps "
                "the stored key)."
            ),
        )
    api_key = existing.api_key if req.api_key is None else req.api_key.strip()
    # F19 review: reject scheme-less addresses at save time instead of
    # letting the run fail later with the SSRF-guard error.
    from urllib.parse import urlparse

    effective_base = req.base_url.strip() or (existing.base_url if existing else "")
    if effective_base:
        parsed = urlparse(effective_base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise HTTPException(
                status_code=400,
                detail=f"base_url must include an http(s) scheme and host, got {effective_base!r}",
            )
    if req.api_key and not (req.base_url.strip() or (existing and existing.base_url)):
        raise HTTPException(
            status_code=400,
            detail="base_url is required when saving an api_key "
            "(no vendor default exists — fill in the API address first).",
        )
    stored = upsert_provider(
        ProviderConfig(
            name=req.name.strip() or (existing.name if existing else ""),
            base_url=req.base_url.strip() or (existing.base_url if existing else ""),
            api_key=api_key,
            model=req.model.strip() or (existing.model if existing else ""),
            id=req.id or "",
        ),
        activate=False,
    )
    from ..llm_settings import current_provider_id

    entry = _provider_entry(stored, is_current=(stored.id == current_provider_id()))
    return entry


@app.post("/system/llm-providers/{provider_id}/activate")
def activate_llm_provider(
    provider_id: str,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Switch the active provider preset (F18 "随时切换")."""
    from ..llm_settings import set_current_provider

    if not set_current_provider(provider_id):
        raise HTTPException(status_code=404, detail=f"Unknown provider id: {provider_id}")
    return {"current": provider_id, "ok": True}


@app.delete("/system/llm-providers/{provider_id}")
def delete_llm_provider(
    provider_id: str,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Remove a preset; deleting the active one promotes the first
    remaining preset (or leaves the file empty)."""
    from ..llm_settings import delete_provider

    if not delete_provider(provider_id):
        raise HTTPException(status_code=404, detail=f"Unknown provider id: {provider_id}")
    return {"deleted": provider_id, "ok": True}


class TestLLMRequest(BaseModel):
    """Body for /system/test-llm — all fields optional, falls back to env.

    Phase F-3 NIT: was ``extra="ignore"`` which silently accepted
    typos like ``api_kye`` (rather than ``api_key``) — the test would
    then proceed with the typo'd field ignored, making the request
    fall back to the env var and pass even when the operator thought
    they had entered a custom key. Aligned with the project's
    general ``extra="forbid"`` convention (e.g. ``BatchDeleteRequest``
    declared further above) so typos surface as a 422 instead.
    """

    model_config = ConfigDict(extra="forbid")
    api_key: str | None = None
    endpoint: str | None = None
    model: str | None = None


@app.post("/system/test-llm")
def test_llm(
    req: TestLLMRequest | None = None,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Send a minimal request to the LLM LLM endpoint to verify the key.

    The response shape matches the frontend's expectations:
        {"ok": true,  "latency_ms": 412, "model": "<vendor model>"}
        {"ok": false, "error": "401 Unauthorized: ..."}

    The test payload is intentionally tiny — a single "Reply OK" prompt
    with a 64-token output cap — so a successful call costs <¥0.001.
    Failures return ok=false with the exception type so the frontend
    can render a useful message ("Key invalid", "Network error", ...).
    """
    body = req or TestLLMRequest()
    # F17 resolution chain: request body > saved settings > env
    # (``resolve_llm_*`` covers saved settings + env including legacy
    # vendor names).
    body_extra: dict[str, Any] = {
        "llm_api_key": body.api_key,
        "llm_base_url": body.endpoint,
        "llm_model": body.model,
    }
    from ..llm_backends import (
        resolve_llm_api_key,
        resolve_llm_base_url,
        resolve_llm_model,
    )

    api_key = (
        body_extra["llm_api_key"]
        or resolve_llm_api_key({k: v for k, v in body_extra.items() if k != "llm_api_key"})
        or ""
    )
    api_key = str(api_key).strip()
    if not api_key:
        return {
            "ok": False,
            "error": "no API key provided (request body empty, no saved API "
            "settings, and ANTHROPIC_API_KEY env var not set)",
            "error_type": "MissingKey",
        }
    endpoint = (
        str(body_extra["llm_base_url"] or "").strip()
        or resolve_llm_base_url({"llm_base_url": None})
    ).strip()
    model = (
        str(body_extra["llm_model"] or "").strip() or resolve_llm_model({"llm_model": None})
    ).strip()
    if not endpoint or not model:
        return {
            "ok": False,
            "error": "endpoint/model not configured (no vendor default exists "
            "since F17): save them in the API settings or set "
            "ANTHROPIC_BASE_URL / ANTHROPIC_MODEL",
            "error_type": "MissingConfig",
        }

    import time as _time

    t0 = _time.time()
    try:
        from ..llm_backends import AnthropicCompatBackend

        backend = AnthropicCompatBackend(
            api_key=api_key,
            base_url=endpoint,
            model=model,
            max_output_tokens=64,
            thinking_budget_tokens=0,
            enable_thinking=False,
            timeout_sec=15,
            max_retries=1,
            max_concurrent=1,
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": f"backend init failed: {exc}",
            "error_type": type(exc).__name__,
        }

    try:
        # The minimal prompt: ask the model to reply with "OK". We do NOT
        # require the response to be JSON — only that the HTTP layer
        # succeeded (no auth/network/quota error). AnthropicCompatBackend's
        # ``_make_result`` returns ``fallback_used=True`` for ANY
        # exception, including JSON-parse failures on a non-JSON reply
        # like "OK". For a connection test that's a false negative — the
        # API actually worked. We therefore inspect ``error_type`` and
        # treat ``JSONParseError`` as success.
        result = backend.infer_text(
            system_prompt="You are a connection test. Reply with exactly: OK",
            user_prompt="ping",
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "latency_ms": int((_time.time() - t0) * 1000),
        }

    latency_ms = int((_time.time() - t0) * 1000)
    err_type = (result.get("error_type") or "").lower()
    fallback = bool(result.get("fallback_used"))
    # JSON-parse-on-non-JSON-reply is still a success for a connection
    # test: the API responded, charged us tokens, and returned text. We
    # only care that auth / quota / network worked.
    is_json_parse_only = err_type in {"jsonparseerror", "valueerror"} and (
        result.get("raw_text") or ""
    )
    if fallback and not is_json_parse_only:
        return {
            "ok": False,
            "error": result.get("error") or "API returned fallback_used=True",
            "error_type": result.get("error_type") or "Unknown",
            "latency_ms": latency_ms,
        }
    # ``result.get("usage") or {}`` was wrong: when the API returns
    # ``usage = {"input_tokens": 0, "output_tokens": 0}`` (a valid
    # zero-token response) the ``or {}`` treats the dict as falsy and
    # replaces it with {}, which then crashes the .get("input_tokens")
    # call below when the dict literal is in fact correct. Use an
    # explicit type check instead.
    usage_raw = result.get("usage")
    usage = usage_raw if isinstance(usage_raw, dict) else {}
    return {
        "ok": True,
        "latency_ms": latency_ms,
        "model": result.get("model_version") or model,
        "request_id": result.get("request_id"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        # Surface a JSON-parse note so the frontend can show a subtle
        # "API working (reply was not JSON, that's expected for /test)"
        # rather than nothing.
        "note": "Reply was non-JSON, treated as success for connection test."
        if is_json_parse_only
        else None,
    }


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
        pyproject = APP_ROOT / "pyproject.toml"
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


# An absolute Windows (C:\...) or POSIX (/a/b/...) path inside an error
# message. Used to redact the deployment layout before a message reaches an
# API client; the message itself stays, only the path is replaced.
_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/](?:[^\s\"'<>|:*?]+[\\/])*[^\s\"'<>|:*?]*"
    r"|/(?:[^\s\"'<>|:*?/]+/)+[^\s\"'<>|:*?]*)"
)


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
    return _HOST_PATH_RE.sub("<path>", text)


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
    if _depth >= _SAFE_VALUE_MAX_DEPTH:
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
            out[k] = _sanitize_row(v)
        elif isinstance(v, list):
            out[k] = [
                _sanitize_row(item) if isinstance(item, dict) else _safe_value(item) for item in v
            ]
        else:
            out[k] = _safe_value(v)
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
        blob, digest = file_store.adopt(pdf_path, PDF_BLOB_DIR)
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


# 2026-12-14 (P2-9): the ten fields below used to be written TWICE - once by
# a blanket copy loop and once by a per-field special case with its own
# coercion - so the two copies had to be kept in sync by hand. They were not:
# three options silently stopped reaching the pipeline that way
# (``gemma_conf_threshold``, ``llm_prompt_lang``, ``caption_window``), and the
# API validated every other new ``JobOptions`` field while quietly dropping it
# on the floor. One table now decides both the destination and the coercion.
#
# Each entry is (JobOptions field, destination, coercion):
#   destination  "top"   -> a first-class ``PipelineConfig`` field
#                "extra" -> an ``extra`` key the pipeline reads at runtime
#   coercion     "int" | "float" | "str" | "true" (one-way flag: forwarded
#                only when the caller turned it on, otherwise skipped)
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
    for name, dest, kind in _JOB_OPTION_ROUTES:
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
        (extra if dest == "extra" else pipeline_kwargs)[name] = _coerce_job_option(value, kind)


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
                with RESULT_LOCK:
                    if job_id in RESULT_CACHE:
                        RESULT_CACHE[job_id]["elapsed_sec"] = int(_time.time() - t_start)
            except Exception:
                pass
            stop_hb.wait(_HEARTBEAT_TICK_SEC)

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
    with RESULT_LOCK:
        cur = RESULT_CACHE.get(job_id, {})
        if cur.get("status") == "cancelled":
            return
        if job_id not in RESULT_CACHE:
            # The /jobs/{id} delete endpoint refuses to drop "queued"
            # entries, but if it ever does (or if a future code path
            # races with us), bail rather than KeyError below.
            return
        # Transition out of "queued" so the UI stops showing the waiting
        # spinner once the worker thread has actually started running.
        RESULT_CACHE[job_id]["status"] = "running"
    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name=f"rlpe-hb-{job_id[:8]}")
    hb_thread.start()
    try:
        ensure_dir(APP_ROOT / "static")
        pdf_dir = ensure_dir(WORK_DIR / job_id / "pdfs")
        moved_path = pdf_dir / pdf_path.name
        # 2026-12-14: one blob per distinct content + a hard link for this
        # job, instead of a private copy. See _store_uploaded_pdf.
        _store_uploaded_pdf(pdf_path, moved_path, job_id)
        with RESULT_LOCK:
            if job_id in RESULT_CACHE:
                RESULT_CACHE[job_id]["progress"] = 20
                RESULT_CACHE[job_id]["stage"] = "构建配置…"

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
            _validate_outbound_url(str(options["paleodb_endpoint"]), what="paleodb_endpoint")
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
            extra["paleodb_cache_dir"] = _safe_paleodb_cache_dir(str(options["paleodb_cache_dir"]))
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
            "work_dir": WORK_DIR / job_id,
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
        _apply_job_option_routes(options, extra, pipeline_kwargs)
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
            _validate_outbound_url(str(options["grobid_url"]), what="grobid_url")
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
                with RESULT_LOCK:
                    FALLBACK_PENDING[job_id] = {
                        "error_info": error_info,
                        "event": event,
                        "decision": None,
                        # Phase F-3 NIT-4: stamp the entry so the
                        # opportunistic TTL cleanup can evict stale
                        # entries on a server that's been running for
                        # hours with orphaned jobs.
                        "_created_at": _time_for_pending.time(),
                    }
                    RESULT_CACHE[job_id]["status"] = "awaiting_user_decision"
                    RESULT_CACHE[job_id]["detail"] = (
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
                TIMEOUT_MS = FALLBACK_POPUP_TIMEOUT_MS
                TICK_MS = FALLBACK_POPUP_TICK_MS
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
                    if job_id not in FALLBACK_PENDING:
                        raise _JobCancelledError(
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
                entry = FALLBACK_PENDING.get(job_id) or {}
                decision = entry.get("decision") or handler.default_action
                # Sweep 7 (audit 2026-08-02 C2): use ``.pop(..., None)``
                # for parity with the other 3 FALLBACK_PENDING cleanup
                # sites (lines 1132, 1248, and the read-without-pop fix
                # at 2478). ``del`` raises KeyError if another thread
                # already removed the entry, so we wrapped it in
                # try/except — ``.pop(..., None)`` is one line and
                # doesn't need the exception guard.
                FALLBACK_PENDING.pop(job_id, None)
                return decision

            handler.on_error = _web_fallback_popup
            cfg.extra["_llm_external_handler"] = handler
            with RESULT_LOCK:
                if job_id in RESULT_CACHE:
                    RESULT_CACHE[job_id]["llm_fallback_handler"] = handler
        with RESULT_LOCK:
            if job_id in RESULT_CACHE:
                RESULT_CACHE[job_id]["progress"] = 30
                RESULT_CACHE[job_id]["stage"] = "开始处理 PDF…"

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
            with RESULT_LOCK:
                entry = RESULT_CACHE.get(job_id)
                if entry is None:
                    # Job was deleted while we were running. Treat as
                    # cancellation so the worker exits cleanly.
                    raise _JobCancelledError(f"Job {job_id} was deleted")
                if entry.get("status") == "cancelled":
                    raise _JobCancelledError(f"Job {job_id} cancelled by user")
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
                with RESULT_LOCK:
                    _stream_entry = RESULT_CACHE.get(job_id)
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
        paper_views: dict[str, list] = _load_paper_views_from_disk(WORK_DIR / job_id)
        normalized_rows: list[dict[str, Any]] = []
        job_root = (WORK_DIR / job_id).resolve()
        for row in rows:
            normalized = _sanitize_row(
                asdict(row) if hasattr(row, "__dataclass_fields__") else dict(row)
            )
            panel_path = normalized.get("panel_path")
            if panel_path:
                # Resolve relative panel_paths against job_root, NOT against
                # the process CWD. Previously `Path(p).resolve()` would silently
                # fail to map CLI-generated `work/...` paths back to /jobs/{id}/files/...
                # when the server was started from a non-project directory.
                panel_abs = _resolve_under(panel_path, job_root)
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
        with RESULT_LOCK:
            entry = RESULT_CACHE.get(job_id)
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
                completion_flags_dir = WORK_DIR / job_id / "output" / "manifests"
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
                                "data_outbound_policy_used": _manifest_data_outbound_policy(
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
    except _JobCancelledError:
        # Cancellation raised from the progress callback. Keep the
        # "cancelled" status that /jobs/{id}/cancel set; don't overwrite it
        # with "failed" (which would have been the previous behaviour for
        # any uncaught exception in the pipeline).
        with RESULT_LOCK:
            entry = RESULT_CACHE.get(job_id)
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
        err = _strip_host_paths(err)
        logger.error("Pipeline failed for %s: %s\n%s", job_id, exc, tb)
        with RESULT_LOCK:
            entry = RESULT_CACHE.get(job_id)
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
        with RESULT_LOCK:
            entry = RESULT_CACHE.get(job_id)
            if entry is not None:
                entry.pop("llm_fallback_handler", None)
        FALLBACK_PENDING.pop(job_id, None)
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
