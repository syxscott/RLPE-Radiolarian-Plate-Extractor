# ruff: noqa: F401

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

import importlib as _importlib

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

_compat = _importlib.import_module("rlpe.api._compat")

_security = _importlib.import_module("rlpe.api.security")
_state = _importlib.import_module("rlpe.api.state")

# ``importlib.reload(rlpe.api.app)`` must keep the original import-time
# semantics even though implementation modules stay cached.  Refresh their
# env-derived bindings and runtime containers without reloading the modules
# themselves (which would invalidate the stable ``_compat`` bridge).
_state._refresh_runtime_bindings()
_security._refresh_runtime_bindings()

import contextlib
import time as _time_for_pending

from .jobs_service import (
    _HOST_PATH_RE,
    _JOB_OPTION_ROUTES,
    _apply_job_option_routes,
    _coerce_job_option,
    _get_package_version,
    _JobCancelledError,
    _lifespan,
    _manifest_data_outbound_policy,
    _resolve_under,
    _run_job,
    _run_retention_pass,
    _safe_value,
    _sanitize_row,
    _store_uploaded_pdf,
    _strip_host_paths,
)
from .routers.jobs import (
    _is_relative_to,
    _purge_job,
    _resolve_job_root,
    _split_csv,
    batch_delete_jobs,
    cancel_job,
    delete_job,
    export_job_xlsx,
    get_llm_fallback,
    job_file,
    job_result,
    job_status,
    list_jobs,
    post_llm_fallback,
    upload_pdf,
)
from .routers.results import (
    _flip_image_verified_in_cache,
    _persist_results_to_disk,
    _restore_panel_paths,
    _row_fingerprint,
    _row_id,
    delete_all_results,
    delete_results_batch,
    get_results,
    submit_correction,
)
from .routers.static_routes import (
    favicon,
    health,
    options_preflight,
    root,
    web_css,
    web_js,
)
from .routers.system import (
    _mask_api_key,
    _provider_entry,
    activate_llm_provider,
    delete_llm_provider,
    get_llm_config,
    list_llm_providers,
    llm_status,
    post_llm_config,
    save_llm_provider,
    system_info,
    test_llm,
)
from .schemas import (
    BatchDeleteRequest,
    DeleteRowsRequest,
    FallbackDecisionRequest,
    JobOptions,
    JobStatus,
    LLMConfigRequest,
    LLMProviderRequest,
    ResultRecord,
    ReviewCorrection,
    TestLLMRequest,
)
from .security import (
    _BLOCKED_V4_NETWORKS,
    _BLOCKED_V6_NETWORKS,
    _DEFAULT_CORS_ALLOWED_ORIGINS,
    _STRICT_V4_NETWORKS,
    _STRICT_V6_NETWORKS,
    _WS_AUTH_PROTOCOL,
    MAX_UPLOAD_SIZE_MB,
    _is_blocked_ip,
    _is_loopback_bind,
    _RequestBodyTooLarge,
    _resolve_cors_allowed_origins,
    _security_headers_middleware,
    _unhandled_exception_handler,
    _UploadSizeLimitMiddleware,
    _validate_outbound_url,
    _validation_error_handler,
    _websocket_api_key,
    require_api_key,
)
from .state import (
    _DELETED_JOB_ID_RE,
    _HEARTBEAT_TICK_SEC,
    _JOB_ID_RE,
    _JOB_QUEUE_TIMEOUT,
    _RLPE_API_TEST_TMP,
    _RLPE_MAX_JOBS,
    _SAFE_VALUE_MAX_DEPTH,
    _SSE_POLL_INTERVAL_SEC,
    _WS_POLL_INTERVAL_SEC,
    APP_ROOT,
    FALLBACK_PENDING,
    FALLBACK_PENDING_TTL_SEC,
    FALLBACK_POPUP_TICK_MS,
    FALLBACK_POPUP_TIMEOUT_MS,
    GROBID_URL,
    JOB_CONCURRENCY,
    PDF_BLOB_DIR,
    PROJECT_ROOT,
    RESULT_CACHE,
    RESULT_LOCK,
    UPLOAD_DIR,
    WEB_DIR,
    WORK_DIR,
    _candidate,
    _deleted_jobs_path,
    _env_int,
    _is_known_job,
    _job_base_dirs,
    _job_id_from_files_url,
    _load_deleted_job_ids,
    _load_existing_jobs_from_disk,
    _load_paper_views_from_disk,
    _panel_basename,
    _purge_stale_fallback_pending,
    _remember_deleted_job,
    _resolve_job_root_for_read,
    _safe_paleodb_cache_dir,
    _salvage_deleted_job_ids,
    _stream_request_ref,
    _sweep_orphan_uploads,
    _validate_job_id,
)
from .streaming import (
    _job_status_payload,
    stream_job_progress,
    websocket_job_progress,
)

# FastAPI application wiring remains here so the module keeps its public app object.
app = FastAPI(
    title="RLPE API - Radiolarian Plate Extractor",
    version="1.1.0",
    description="Web API for radiolarian figure extraction from PDF literature",
    lifespan=_lifespan,
)
app.state.rlpe_runtime = _state.RUNTIME_STATE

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

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' http: https:; "
    "font-src 'self'; "
    "frame-ancestors 'none'"
)

app.middleware("http")(_security_headers_middleware)
app.add_exception_handler(Exception, _unhandled_exception_handler)
app.add_exception_handler(RequestValidationError, _validation_error_handler)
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

from .routers import (
    annotation_exports,
    annotation_tables,
    annotations,
    jobs,
    results,
    static_routes,
    system,
)
from .streaming import router as streaming_router

app.include_router(static_routes.router)
app.include_router(annotation_exports.router)
app.include_router(annotations.router)
app.include_router(annotation_tables.router)
app.include_router(jobs.router)
app.include_router(results.router)
app.include_router(system.router)
app.include_router(streaming_router)

__all__ = [
    "APP_ROOT",
    "BatchDeleteRequest",
    "DeleteRowsRequest",
    "FALLBACK_PENDING",
    "FALLBACK_PENDING_TTL_SEC",
    "FALLBACK_POPUP_TICK_MS",
    "FALLBACK_POPUP_TIMEOUT_MS",
    "FallbackDecisionRequest",
    "GROBID_URL",
    "JOB_CONCURRENCY",
    "JobOptions",
    "JobStatus",
    "LLMConfigRequest",
    "LLMProviderRequest",
    "MAX_UPLOAD_SIZE_MB",
    "PDF_BLOB_DIR",
    "PROJECT_ROOT",
    "RESULT_CACHE",
    "RESULT_LOCK",
    "ResultRecord",
    "ReviewCorrection",
    "TestLLMRequest",
    "UPLOAD_DIR",
    "WEB_DIR",
    "WORK_DIR",
    "_BLOCKED_V4_NETWORKS",
    "_BLOCKED_V6_NETWORKS",
    "_CSP_POLICY",
    "_DEFAULT_CORS_ALLOWED_ORIGINS",
    "_DELETED_JOB_ID_RE",
    "_HEARTBEAT_TICK_SEC",
    "_HOST_PATH_RE",
    "_JOB_ID_RE",
    "_JOB_OPTION_ROUTES",
    "_JOB_QUEUE_TIMEOUT",
    "_JobCancelledError",
    "_RLPE_API_TEST_TMP",
    "_RLPE_MAX_JOBS",
    "_RequestBodyTooLarge",
    "_SAFE_VALUE_MAX_DEPTH",
    "_SSE_POLL_INTERVAL_SEC",
    "_STRICT_V4_NETWORKS",
    "_STRICT_V6_NETWORKS",
    "_UploadSizeLimitMiddleware",
    "_WS_AUTH_PROTOCOL",
    "_WS_POLL_INTERVAL_SEC",
    "_apply_job_option_routes",
    "_candidate",
    "_coerce_job_option",
    "_deleted_jobs_path",
    "_env_int",
    "_flip_image_verified_in_cache",
    "_get_package_version",
    "_is_blocked_ip",
    "_is_known_job",
    "_is_loopback_bind",
    "_is_relative_to",
    "_job_base_dirs",
    "_job_id_from_files_url",
    "_job_status_payload",
    "_lifespan",
    "_load_deleted_job_ids",
    "_load_existing_jobs_from_disk",
    "_load_paper_views_from_disk",
    "_manifest_data_outbound_policy",
    "_mask_api_key",
    "_panel_basename",
    "_persist_results_to_disk",
    "_provider_entry",
    "_purge_job",
    "_purge_stale_fallback_pending",
    "_remember_deleted_job",
    "_resolve_cors_allowed_origins",
    "_resolve_job_root",
    "_resolve_job_root_for_read",
    "_resolve_under",
    "_restore_panel_paths",
    "_row_fingerprint",
    "_row_id",
    "_run_job",
    "_run_retention_pass",
    "_safe_paleodb_cache_dir",
    "_safe_value",
    "_salvage_deleted_job_ids",
    "_sanitize_row",
    "_security_headers_middleware",
    "_split_csv",
    "_store_uploaded_pdf",
    "_stream_request_ref",
    "_strip_host_paths",
    "_sweep_orphan_uploads",
    "_unhandled_exception_handler",
    "_validate_job_id",
    "_validate_outbound_url",
    "_validation_error_handler",
    "_websocket_api_key",
    "activate_llm_provider",
    "app",
    "batch_delete_jobs",
    "cancel_job",
    "delete_all_results",
    "delete_job",
    "delete_llm_provider",
    "delete_results_batch",
    "export_job_xlsx",
    "favicon",
    "get_llm_config",
    "get_llm_fallback",
    "get_results",
    "health",
    "job_file",
    "job_result",
    "job_status",
    "list_jobs",
    "list_llm_providers",
    "llm_status",
    "options_preflight",
    "post_llm_config",
    "post_llm_fallback",
    "require_api_key",
    "root",
    "save_llm_provider",
    "stream_job_progress",
    "submit_correction",
    "system_info",
    "test_llm",
    "upload_pdf",
    "web_css",
    "web_js",
    "websocket_job_progress",
]
