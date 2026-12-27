from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import json
import logging
import os
import socket
from email.message import Message
from email.parser import BytesHeaderParser
from urllib.parse import urlsplit

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        Header,
        HTTPException,
        Request,
        WebSocket,
    )
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")


# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.

import importlib as _importlib

_compat = _importlib.import_module("rlpe.api._compat")

from .state import _env_int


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
        if any(addr in net for net in _compat._BLOCKED_V4_NETWORKS):
            return True
        if strict and any(addr in net for net in _compat._STRICT_V4_NETWORKS):
            return True
    else:
        if any(addr in net for net in _compat._BLOCKED_V6_NETWORKS):
            return True
        if strict and any(addr in net for net in _compat._STRICT_V6_NETWORKS):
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
        if _compat._is_blocked_ip(ip_text, strict=strict):
            raise ValueError(
                f"{what} resolves to a blocked address ({ip_text}); refusing to "
                "contact it (SSRF guard). Set RLPE_STRICT_GROBID_SSRF=1 to also "
                "block loopback / private addresses, or RLPE_ALLOW_ANY_GROBID_URL=1 "
                "to disable the address check."
            )
    return url


class _RequestBodyTooLarge(HTTPException):
    """Internal 413 signal raised while streaming an oversized file part."""


class _MultipartMetadataTooLarge(HTTPException):
    """Internal 400 signal for oversized multipart metadata or form fields."""


_MAX_MULTIPART_HEADER_BYTES = 128 * 1024
_MAX_MULTIPART_METADATA_BYTES = 60 * 1024
_MAX_MULTIPART_EPILOGUE_BYTES = 64 * 1024
_MAX_MULTIPART_FILENAME_UTF16_UNITS = 255


class _MultipartLimitParser:
    """Count file bytes without treating multipart framing as file content."""

    def __init__(self, boundary: bytes, max_file_size: int, max_size_mb: int):
        self.marker = b"--" + boundary
        self.delimiter = b"\r\n" + self.marker
        self.max_file_size = max_file_size
        self.max_size_mb = max_size_mb
        self.buffer = bytearray()
        self.state = "preamble"
        self.is_file = False
        self.file_size = 0
        self.metadata_size = 0
        self.epilogue_size = 0

    def feed(self, body: bytes, *, final: bool = False) -> None:
        self.buffer.extend(body)
        while True:
            if self.state == "preamble":
                index = self.buffer.find(self.marker)
                if index < 0:
                    keep = len(self.marker) - 1
                    if len(self.buffer) > keep:
                        discarded = len(self.buffer) - keep
                        self.metadata_size += discarded
                        del self.buffer[:discarded]
                        self._check_metadata()
                    return
                self.metadata_size += index
                self._check_metadata()
                del self.buffer[: index + len(self.marker)]
                self.state = "boundary"
            elif self.state == "boundary":
                if len(self.buffer) < 2:
                    return
                if self.buffer.startswith(b"--"):
                    del self.buffer[:2]
                    self.state = "done"
                    continue
                if not self.buffer.startswith(b"\r\n"):
                    raise _MultipartMetadataTooLarge(
                        status_code=400, detail="Malformed multipart body."
                    )
                del self.buffer[:2]
                self.state = "headers"
            elif self.state == "headers":
                index = self.buffer.find(b"\r\n\r\n")
                if index < 0:
                    if len(self.buffer) > _MAX_MULTIPART_HEADER_BYTES:
                        raise _MultipartMetadataTooLarge(
                            status_code=400, detail="Multipart filename or headers are too large."
                        )
                    return
                if index > _MAX_MULTIPART_HEADER_BYTES:
                    raise _MultipartMetadataTooLarge(
                        status_code=400, detail="Multipart filename or headers are too large."
                    )
                header = bytes(self.buffer[:index])
                del self.buffer[: index + 4]
                self._start_part(header)
                self.metadata_size += len(header) + 4
                self._check_metadata()
                self.state = "data"
            elif self.state == "data":
                index = self.buffer.find(self.delimiter)
                if index >= 0:
                    self._count_data(bytes(self.buffer[:index]))
                    del self.buffer[: index + len(self.delimiter)]
                    self.state = "boundary"
                    continue
                keep = len(self.delimiter) - 1
                countable = max(0, len(self.buffer) - keep)
                if countable:
                    self._count_data(bytes(self.buffer[:countable]))
                    del self.buffer[:countable]
                if final:
                    self._count_data(bytes(self.buffer))
                    self.buffer.clear()
                    self.state = "done"
                return
            else:
                self.epilogue_size += len(self.buffer)
                self.buffer.clear()
                if self.epilogue_size > _MAX_MULTIPART_EPILOGUE_BYTES:
                    raise _RequestBodyTooLarge(
                        status_code=413,
                        detail=f"File exceeds {self.max_size_mb} MB limit.",
                    )
                return

    def _start_part(self, header: bytes) -> None:
        headers = BytesHeaderParser().parsebytes(header + b"\r\n\r\n")
        params = dict(headers.get_params(header="content-disposition", unquote=True) or [])
        name = params.get("name")
        filename = params.get("filename")
        if isinstance(name, tuple):
            name = name[2]
        if isinstance(filename, tuple):
            filename = filename[2]
        if name is not None and len(str(name).encode("utf-16-le")) // 2 > 255:
            raise _MultipartMetadataTooLarge(
                status_code=400, detail="Multipart field name is too large."
            )
        if (
            filename is not None
            and len(str(filename).encode("utf-16-le")) // 2 > _MAX_MULTIPART_FILENAME_UTF16_UNITS
        ):
            raise _MultipartMetadataTooLarge(
                status_code=400, detail="Upload filename is too large."
            )
        self.is_file = filename is not None

    def _count_data(self, data: bytes) -> None:
        if self.is_file:
            self.file_size += len(data)
            if self.file_size > self.max_file_size:
                raise _RequestBodyTooLarge(
                    status_code=413,
                    detail=f"File exceeds {self.max_size_mb} MB limit.",
                )
        else:
            self.metadata_size += len(data)
            self._check_metadata()

    def _check_metadata(self) -> None:
        if self.metadata_size > _MAX_MULTIPART_METADATA_BYTES:
            raise _MultipartMetadataTooLarge(
                status_code=400, detail="Multipart form field is too large."
            )


class _UploadSizeLimitMiddleware:
    """Enforce exact file limits while bounding multipart metadata separately."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        upload_paths = {"/jobs/upload", "/annotations/documents", "/annotations/import"}
        limited_paths = upload_paths | {"/annotations/events", "/annotations/export/rlpe"}
        if scope.get("type") != "http" or scope.get("path") not in limited_paths:
            await self.app(scope, receive, send)
            return

        max_size = _compat.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        is_upload = scope.get("path") in upload_paths
        received_bytes = 0
        parser = None
        content_type = next(
            (value for key, value in scope.get("headers", []) if key.lower() == b"content-type"),
            b"",
        ).decode("latin-1")
        message = Message()
        message["content-type"] = content_type
        boundary = message.get_boundary()
        if is_upload and boundary:
            parser = _MultipartLimitParser(
                boundary.encode("latin-1"), max_size, _compat.MAX_UPLOAD_SIZE_MB
            )
        body_limit = None if parser is not None else max_size + (64 * 1024 if is_upload else 0)

        async def limited_receive():
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                if parser is not None:
                    parser.feed(
                        body,
                        final=not message.get("more_body", False),
                    )
                received_bytes += len(body)
                if body_limit is not None and received_bytes > body_limit:
                    detail = (
                        f"File exceeds {_compat.MAX_UPLOAD_SIZE_MB} MB limit."
                        if is_upload
                        else f"Request body exceeds {_compat.MAX_UPLOAD_SIZE_MB} MB limit."
                    )
                    raise _RequestBodyTooLarge(status_code=413, detail=detail)
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestBodyTooLarge as exc:
            await self._reject(send, exc)
        except _MultipartMetadataTooLarge as exc:
            await self._reject(send, exc)

    async def _reject(self, send, exc: HTTPException) -> None:
        body = json.dumps({"detail": exc.detail}, ensure_ascii=False).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": exc.status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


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
        return list(_compat._DEFAULT_CORS_ALLOWED_ORIGINS)
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if not tokens:
        return list(_compat._DEFAULT_CORS_ALLOWED_ORIGINS)
    # Refuse the literal "*" — the previous version silently accepted
    # it which defeats the whole point of having an explicit allow-list.
    if any(t == "*" for t in tokens):
        logger.warning(
            "RLPE_CORS_ALLOWED_ORIGINS contains '*'; this is rejected for safety. "
            "Falling back to loopback defaults."
        )
        return list(_compat._DEFAULT_CORS_ALLOWED_ORIGINS)
    return tokens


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
    response.headers.setdefault("Content-Security-Policy", _compat._CSP_POLICY)
    return response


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
            "Content-Security-Policy": _compat._CSP_POLICY,
        },
    )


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
            "Content-Security-Policy": _compat._CSP_POLICY,
        },
    )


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
        if not _compat._is_loopback_bind():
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
    selected = _compat._WS_AUTH_PROTOCOL if _compat._WS_AUTH_PROTOCOL in offered else None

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


def _refresh_runtime_bindings() -> None:
    """Recreate the env-derived upload cap when the facade reloads."""
    global MAX_UPLOAD_SIZE_MB
    MAX_UPLOAD_SIZE_MB = _env_int("RLPE_MAX_UPLOAD_MB", 100)


_refresh_runtime_bindings()


_DEFAULT_CORS_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
)


_WS_AUTH_PROTOCOL = "rlpe-api-key"
