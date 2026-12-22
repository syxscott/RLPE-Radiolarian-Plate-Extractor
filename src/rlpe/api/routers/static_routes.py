from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("rlpe.api")

try:
    from fastapi import (
        HTTPException,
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

_compat = _importlib.import_module("rlpe.api._compat")

from fastapi import APIRouter

router = APIRouter()


@router.get("/")
def root():
    if _compat.WEB_DIR is not None:
        index_path = _compat.WEB_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
    return {"status": "ok", "service": "rlpe-api", "docs": "/docs", "web": "/web"}


@router.get("/css/{file_path:path}")
def web_css(file_path: str):
    if _compat.WEB_DIR is None:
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
    css_root = (_compat.WEB_DIR / "css").resolve()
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


@router.get("/js/{file_path:path}")
def web_js(file_path: str):
    if _compat.WEB_DIR is None:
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
    js_root = (_compat.WEB_DIR / "js").resolve()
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


@router.get("/favicon.ico")
def favicon():
    if _compat.WEB_DIR is None:
        return Response(status_code=204)
    target = _compat.WEB_DIR / "favicon.ico"
    if not target.exists() or not target.is_file():
        return Response(status_code=204)
    return FileResponse(target)


@router.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


@router.options("/{path:path}", include_in_schema=False)
def options_preflight(path: str) -> Response:  # noqa: ARG001  (path consumed by route)
    return Response(
        status_code=204,
        headers={
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
            "Content-Security-Policy": _compat._CSP_POLICY,
        },
    )
