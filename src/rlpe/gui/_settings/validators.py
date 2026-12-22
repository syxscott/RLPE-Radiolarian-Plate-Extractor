"""Focused helpers for SettingsTab."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from ..constants import (
    OCR_LANGUAGE_OPTIONS,
)

_YOLO_ALLOWED_EXTS: tuple[str, ...] = (".pt", ".pth", ".onnx", ".weights")

_DEFAULT_YOLO_MODEL_PATH: str = ""

_YOLO_MODEL_PLACEHOLDER: str = "models/radiolarian_yolo_v1.pt"


def _validate_yolo_model_path(path: str) -> str | None:
    """Return the validated absolute YOLO model path, or None.

    Returns:
      * ``None`` if ``path`` is empty (YOLO is optional — an empty
        string means "don't use YOLO"; not an error).
      * ``None`` if the file doesn't exist on disk (so a future
        ``torch.load()`` can't deserialise an attacker-controlled
        pickle from /tmp).
      * ``None`` if the file extension is not in the supported set
        (so the user can't accidentally point YOLO at a config
        file or some random binary).
      * Otherwise the absolute, resolved path string.
    """
    text = (path or "").strip()
    if not text:
        # Empty == "don't use YOLO" — not a validation error.
        return None
    p = Path(text)
    if not p.is_file():
        # File genuinely doesn't exist. This catches both typos
        # and paths that the user intended to add later (a partial
        # download, etc.).
        return None
    if p.suffix.lower() not in _YOLO_ALLOWED_EXTS:
        return None
    return str(p.resolve())


def _validate_api_url(url: str, *, allow_empty: bool = False) -> str | None:
    """Return the cleaned-up URL string, or None if invalid.

    A URL is considered valid if ``urlparse`` recognises ``scheme``
    (e.g. ``http`` or ``https``) and a ``netloc`` (e.g. ``example.com``).
    Empty strings are allowed only when ``allow_empty=True`` (e.g. the
    PBDB endpoint, which has a sane default and is genuinely optional).

    Returns None on any failure so callers can ``if not _validate_api_url(...):``
    instead of catching exceptions.
    """
    text = (url or "").strip()
    if not text:
        return "" if allow_empty else None
    try:
        parsed = urlparse(text)
    except (ValueError, AttributeError):
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    if not parsed.netloc:
        return None
    return text


_ALLOWED_OCR_LANGS: frozenset[str] = frozenset(code for code, _en, _zh in OCR_LANGUAGE_OPTIONS)


def _validate_ocr_lang(text: str) -> str | None:
    """Return the cleaned OCR lang string, or None if invalid.

    The regex validator on the QLineEdit only enforces shape — this
    helper enforces *content* (each comma-separated token must be one
    of the known ISO codes).
    """
    text = (text or "").strip()
    if not text:
        # Empty is technically OK — the worker will fall back to en.
        return ""
    parts = [p.strip() for p in text.split(",")]
    for p in parts:
        if p not in _ALLOWED_OCR_LANGS:
            return None
    return ",".join(parts)
