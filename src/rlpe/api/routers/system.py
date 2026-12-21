from __future__ import annotations

import logging
import os
import sys
from typing import Any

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

from ...llm_settings import settings_path as llm_settings_path

_compat = _importlib.import_module("rlpe.api._compat")

from fastapi import APIRouter

router = APIRouter()

from ..schemas import LLMConfigRequest, LLMProviderRequest, TestLLMRequest
from ..security import require_api_key


@router.get("/system/info")
def system_info() -> dict[str, Any]:
    """Get system and configuration information."""
    with _compat.RESULT_LOCK:
        jobs = [dict(j) for j in _compat.RESULT_CACHE.values()]
    return {
        # Pull version from the rlpe package metadata so it stays in lock-step
        # with pyproject.toml (the previous hard-coded "1.1.0" silently
        # drifted whenever the package version was bumped).
        "version": _compat._get_package_version(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "grobid_url": _compat.GROBID_URL,
        "active_jobs": sum(
            1 for j in jobs if j["status"] in {"queued", "running", "awaiting_user_decision"}
        ),
        "total_jobs": len(jobs),
        "completed_jobs": sum(1 for j in jobs if j["status"] == "done"),
        "failed_jobs": sum(1 for j in jobs if j["status"] == "failed"),
    }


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


@router.get("/system/llm-status")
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
    from ...llm_backends import resolve_llm_base_url, resolve_llm_model
    from ...llm_settings import load_llm_settings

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
    with _compat.RESULT_LOCK:
        for job in _compat.RESULT_CACHE.values():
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
        "key_preview": _compat._mask_api_key(api_key) if key_configured else None,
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


@router.get("/system/llm-config")
def get_llm_config(
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Return the persisted API configuration for the settings UI.

    The raw API key is NEVER returned — only a masked preview and a
    boolean so the UI can show "saved" vs "not set".
    """
    from ...llm_settings import load_llm_settings

    saved = load_llm_settings()
    return {
        "base_url": saved.base_url,
        "model": saved.model,
        "api_key_set": bool(saved.api_key),
        "api_key_preview": _compat._mask_api_key(saved.api_key) if saved.api_key else None,
        "updated_at": saved.updated_at,
        "settings_path": str(llm_settings_path()),
    }


@router.post("/system/llm-config")
def post_llm_config(
    req: LLMConfigRequest,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Persist the API configuration (base_url / api_key / model).

    Writes ``~/.rlpe/llm_api.json`` (mode 0600). Subsequent job runs
    fall back to these values when the per-run options omit them.
    """
    from ...llm_settings import load_llm_settings, save_llm_settings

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
    return _compat.get_llm_config()


def _provider_entry(p: Any, *, is_current: bool) -> dict[str, Any]:
    """Serialise a ProviderConfig for the API — the raw key NEVER leaves
    the process; only a masked preview and a boolean."""
    return {
        "id": p.id,
        "name": p.name,
        "base_url": p.base_url,
        "model": p.model,
        "api_key_set": bool(p.api_key),
        "api_key_preview": _compat._mask_api_key(p.api_key) if p.api_key else None,
        "updated_at": p.updated_at,
        "current": is_current,
    }


@router.get("/system/llm-providers")
def list_llm_providers(
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """List all saved provider presets with the active one flagged."""
    from ...llm_settings import current_provider_id, list_providers

    providers = list_providers()
    current = current_provider_id()
    return {
        "current": current,
        "providers": [_provider_entry(p, is_current=(p.id == current)) for p in providers],
    }


@router.post("/system/llm-providers")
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
    from ...llm_settings import ProviderConfig, get_provider, upsert_provider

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
    from ...llm_settings import current_provider_id

    entry = _compat._provider_entry(stored, is_current=(stored.id == current_provider_id()))
    return entry


@router.post("/system/llm-providers/{provider_id}/activate")
def activate_llm_provider(
    provider_id: str,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Switch the active provider preset (F18 "随时切换")."""
    from ...llm_settings import set_current_provider

    if not set_current_provider(provider_id):
        raise HTTPException(status_code=404, detail=f"Unknown provider id: {provider_id}")
    return {"current": provider_id, "ok": True}


@router.delete("/system/llm-providers/{provider_id}")
def delete_llm_provider(
    provider_id: str,
    _auth: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Remove a preset; deleting the active one promotes the first
    remaining preset (or leaves the file empty)."""
    from ...llm_settings import delete_provider

    if not delete_provider(provider_id):
        raise HTTPException(status_code=404, detail=f"Unknown provider id: {provider_id}")
    return {"deleted": provider_id, "ok": True}


@router.post("/system/test-llm")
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
    body = req or _compat.TestLLMRequest()
    # F17 resolution chain: request body > saved settings > env
    # (``resolve_llm_*`` covers saved settings + env including legacy
    # vendor names).
    body_extra: dict[str, Any] = {
        "llm_api_key": body.api_key,
        "llm_base_url": body.endpoint,
        "llm_model": body.model,
    }
    from ...llm_backends import (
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
        from ...llm_backends import AnthropicCompatBackend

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

