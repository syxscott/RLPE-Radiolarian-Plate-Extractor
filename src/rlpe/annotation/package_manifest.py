"""Manifest data types and deterministic package content digests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

ARCHIVE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class FileEntry:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ImageLocation:
    filename: str
    specimen_id: str
    page_no: int
    region_id: str
    normalized_bbox: tuple[float, ...]
    pdf_bbox: tuple[float, ...]
    pixel_bbox: tuple[float, ...]


@dataclass(frozen=True)
class PackageManifest:
    format_version: int
    exported_at: str
    document_id: str
    filename: str
    title: str
    pdf_sha256: str
    page_count: int
    revision: int
    counts: dict[str, int]
    files: tuple[FileEntry, ...]
    content_sha256: str
    geometry_schema: dict[str, str]
    images: tuple[ImageLocation, ...]


def canonical_json(value: Any) -> str:
    """Serialize JSON with stable key ordering and no insignificant whitespace."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def content_digest(state_json: str, events_jsonl: str, pdf_sha256: str) -> str:
    """Hash canonical state text, event history text, and the PDF digest."""
    payload = f"{state_json}\n{events_jsonl}\n{pdf_sha256}".encode()
    return sha256_bytes(payload)
