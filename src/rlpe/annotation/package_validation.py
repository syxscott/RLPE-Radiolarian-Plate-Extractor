"""Safely extract and validate complete annotation ZIP packages."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .image_export import IMAGE_EXPORT_SCALE, resolve_region_clip
from .models import AnnotationDocumentState, AnnotationEvent, AnnotationState
from .naming import _page_no
from .package_manifest import ARCHIVE_FORMAT_VERSION, canonical_json, content_digest

MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
MAX_EXTRACTED_BYTES = 8 * 1024 * 1024 * 1024
MAX_MEMBERS = 20_000

_COPY_CHUNK = 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COUNT_FIELDS = ("specimen_cards", "evidence", "geo_contexts", "regions", "text_anchors")
_AGGREGATE_FIELDS = {
    "specimen_card": "specimen_cards",
    "evidence": "evidence",
    "geo_context": "geo_contexts",
    "region": "regions",
    "text_anchor": "text_anchors",
}
_TIMESTAMPED_AGGREGATES = {"specimen_card", "evidence", "geo_context"}
_OPERATIONS = {"create", "update", "delete"}
_MANIFEST_REQUIRED_KEYS = (
    "format_version",
    "exported_at",
    "document_id",
    "filename",
    "title",
    "pdf_sha256",
    "page_count",
    "revision",
    "counts",
    "files",
    "content_sha256",
    "geometry_schema",
    "images",
)
_IMAGE_REQUIRED_KEYS = (
    "filename",
    "specimen_id",
    "page_no",
    "region_id",
    "normalized_bbox",
    "pdf_bbox",
    "pixel_bbox",
)
_DERIVED_RELATIVE_PATHS = (
    "data/annotations.jsonl",
    "data/annotations-rlpe.jsonl",
    "data/specimens.csv",
    "data/evidence.csv",
    "data/geo_contexts.csv",
    "data/annotations.xlsx",
    "data/validation.json",
)
_GEOMETRY_SCHEMA = {
    "normalized_bbox": "top-left origin; normalized coordinates in [0, 1]",
    "pdf_bbox": "bottom-left origin; unrotated PDF user space in points",
    "pixel_bbox": "top-left origin; exported PNG pixels",
}
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{index}" for index in range(1, 10)),
        *(f"lpt{index}" for index in range(1, 10)),
    }
)
_WINDOWS_INVALID_COMPONENT_CHARS = frozenset('<>:"|?*')
_NORMALIZED_TOL = 1e-6
_PDF_TOL = 1e-4
_PIXEL_TOL = 1e-6
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_CHUNK_SIZE = 64 * 1024
_PNG_COLOR_TYPES = {
    0: {1, 2, 4, 8, 16},
    2: {8, 16},
    3: {1, 2, 4, 8},
    4: {8, 16},
    6: {8, 16},
}
_ZIP_READ_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    NotImplementedError,
    RuntimeError,
    OSError,
    EOFError,
    ValueError,
    zlib.error,
)


class PackageValidationError(Exception):
    """A package violated archive safety or cross-file consistency rules."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class ValidatedPackage:
    root: Path
    manifest: dict[str, Any]
    state: AnnotationState
    document: dict[str, Any]
    events: list[AnnotationEvent]
    pdf_path: Path
    content_sha256: str


@dataclass(frozen=True)
class _Extraction:
    extracted: dict[str, tuple[int, str]]
    extract_dir: Path
    created_root: bool


def validate_package(zip_path: Path, extract_dir: Path) -> ValidatedPackage:
    """Safely extract a complete ZIP package and validate every cross-file invariant."""
    zip_path = Path(zip_path)
    extract_dir = Path(extract_dir)
    zip_resolved = zip_path.resolve()
    extract_resolved = extract_dir.resolve()
    if zip_resolved == extract_resolved or extract_resolved in zip_resolved.parents:
        raise PackageValidationError(
            "invalid_extract_dir", "extract_dir must not contain the package archive"
        )
    extraction = _extract_archive(zip_path, extract_dir)
    try:
        return _validate_extracted(extraction.extracted, extract_resolved)
    except BaseException:
        _cleanup_extract_dir(extract_dir, remove_root=extraction.created_root)
        raise


def _extract_archive(zip_path: Path, extract_dir: Path) -> _Extraction:
    prepared = False
    created_root = False
    try:
        try:
            archive = zipfile.ZipFile(zip_path)
        except _ZIP_READ_ERRORS as exc:
            raise PackageValidationError("invalid_zip", f"cannot open archive: {exc}") from exc
        with archive:
            try:
                entries = _preflight_archive(archive, zip_path)
            except PackageValidationError:
                raise
            except _ZIP_READ_ERRORS as exc:
                raise PackageValidationError(
                    "invalid_zip", f"cannot inspect archive: {exc}"
                ) from exc
            created_root = _prepare_extract_dir(extract_dir)
            prepared = True
            try:
                written = _extract_entries(archive, entries, extract_dir)
                verified = _verify_extracted_tree(extract_dir.resolve(), written)
            except PackageValidationError:
                raise
            except _ZIP_READ_ERRORS as exc:
                raise PackageValidationError(
                    "invalid_zip", f"cannot extract archive: {exc}"
                ) from exc
            return _Extraction(
                extracted=verified,
                extract_dir=extract_dir,
                created_root=created_root,
            )
    except BaseException:
        if prepared:
            _cleanup_extract_dir(extract_dir, remove_root=created_root)
        raise


def _preflight_archive(
    archive: zipfile.ZipFile, zip_path: Path
) -> list[tuple[zipfile.ZipInfo, tuple[str, ...], bool]]:
    try:
        archive_size = zip_path.stat().st_size
    except OSError as exc:
        raise PackageValidationError("invalid_zip", f"cannot stat archive: {exc}") from exc
    if archive_size > MAX_ARCHIVE_BYTES:
        raise PackageValidationError(
            "archive_too_large",
            f"archive is {archive_size} bytes; limit is {MAX_ARCHIVE_BYTES}",
        )
    infos = archive.infolist()
    if len(infos) > MAX_MEMBERS:
        raise PackageValidationError(
            "too_many_members", f"archive has {len(infos)} members; limit is {MAX_MEMBERS}"
        )
    entries: list[tuple[zipfile.ZipInfo, tuple[str, ...], bool]] = []
    seen: set[str] = set()
    declared_total = 0
    for info in infos:
        if info.flag_bits & 0x1:
            raise PackageValidationError(
                "encrypted_member", f"archive member is encrypted: {info.filename!r}"
            )
        components, is_dir = _safe_member_components(info.filename)
        mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(mode)
        if file_type == stat.S_IFLNK:
            raise PackageValidationError(
                "symlink_member", f"archive member is a symbolic link: {info.filename!r}"
            )
        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise PackageValidationError(
                "unsupported_member_type",
                f"archive member has an unsupported file type: {info.filename!r}",
            )
        is_dir = is_dir or file_type == stat.S_IFDIR
        canonical = "/".join(components)
        key = _normalized_path_key(canonical)
        if key in seen:
            raise PackageValidationError(
                "duplicate_member", f"duplicate archive member path: {canonical!r}"
            )
        seen.add(key)
        if not is_dir:
            declared_total += info.file_size
            if declared_total > MAX_EXTRACTED_BYTES:
                raise PackageValidationError(
                    "extracted_too_large",
                    f"declared extracted size exceeds {MAX_EXTRACTED_BYTES} bytes",
                )
        entries.append((info, components, is_dir))
    return entries


def _is_windows_reserved_name(name: str) -> bool:
    stem = name.rstrip(" .").split(".", 1)[0].rstrip(" ").casefold()
    return stem in _WINDOWS_RESERVED_NAMES


def _component_problem(part: str) -> str | None:
    if part in {"", ".", ".."}:
        return "empty, '.' or '..' path component"
    if part.endswith((".", " ")):
        return "path component ending with '.' or space"
    if any(char in _WINDOWS_INVALID_COMPONENT_CHARS for char in part):
        return "Windows-invalid character in path component"
    if any(ord(char) < 0x20 for char in part):
        return "control character in path component"
    if _is_windows_reserved_name(part):
        return "Windows reserved device name"
    return None


def _normalized_path_key(path: str) -> str:
    return "/".join(part.rstrip(" .").casefold() for part in path.replace("\\", "/").split("/"))


def _safe_member_components(name: str) -> tuple[tuple[str, ...], bool]:
    if not name or "\x00" in name:
        raise PackageValidationError(
            "unsafe_member_path", "archive member has an empty or NUL path"
        )
    normalized = name.replace("\\", "/")
    if normalized.startswith("/"):
        raise PackageValidationError(
            "unsafe_member_path", f"archive member is an absolute path: {name!r}"
        )
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        raise PackageValidationError(
            "unsafe_member_path", f"archive member contains a drive letter: {name!r}"
        )
    is_dir = normalized.endswith("/")
    parts = normalized.split("/")
    if is_dir:
        parts = parts[:-1]
    if not parts:
        raise PackageValidationError(
            "unsafe_member_path", f"archive member has no path components: {name!r}"
        )
    for part in parts:
        problem = _component_problem(part)
        if problem is not None:
            raise PackageValidationError(
                "unsafe_member_path",
                f"archive member has an unsafe path component ({problem}): {name!r}",
            )
    return tuple(parts), is_dir


def _inspect_extract_dir(extract_dir: Path) -> bool:
    try:
        if extract_dir.is_symlink():
            raise PackageValidationError(
                "invalid_extract_dir", "extract_dir must not be a symbolic link"
            )
        if not extract_dir.exists():
            return True
        if not extract_dir.is_dir():
            raise PackageValidationError(
                "invalid_extract_dir", "extract_dir must be a directory or not exist"
            )
        with os.scandir(extract_dir) as entries:
            if next(entries, None) is not None:
                raise PackageValidationError("invalid_extract_dir", "extract_dir must be empty")
    except PackageValidationError:
        raise
    except OSError as exc:
        raise PackageValidationError(
            "invalid_extract_dir", f"cannot inspect extract_dir: {exc}"
        ) from exc
    return False


def _prepare_extract_dir(extract_dir: Path) -> bool:
    created = _inspect_extract_dir(extract_dir)
    if not created:
        return False
    try:
        extract_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise PackageValidationError(
            "invalid_extract_dir", f"cannot create extract_dir: {exc}"
        ) from exc
    return True


def _cleanup_extract_dir(extract_dir: Path, *, remove_root: bool) -> None:
    try:
        if remove_root:
            if extract_dir.is_symlink() or extract_dir.is_file():
                extract_dir.unlink(missing_ok=True)
            elif extract_dir.is_dir():
                shutil.rmtree(extract_dir, ignore_errors=True)
            return
        if extract_dir.is_dir() and not extract_dir.is_symlink():
            for child in list(extract_dir.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
    except OSError:
        pass


def _extract_entries(
    archive: zipfile.ZipFile,
    entries: list[tuple[zipfile.ZipInfo, tuple[str, ...], bool]],
    extract_dir: Path,
) -> set[str]:
    extract_root = extract_dir.resolve()
    file_entries = [(info, components) for info, components, is_dir in entries if not is_dir]
    file_paths = {_normalized_path_key("/".join(components)) for _, components in file_entries}
    ancestor_dirs: set[str] = set()
    for _, components in file_entries:
        for index in range(1, len(components)):
            ancestor_dirs.add(_normalized_path_key("/".join(components[:index])))
    conflicts = sorted(file_paths & ancestor_dirs)
    if conflicts:
        raise PackageValidationError(
            "unsafe_member_path",
            f"archive member conflicts with a directory path: {conflicts[0]!r}",
        )
    written: set[str] = set()
    total = 0
    for info, components in file_entries:
        relative = "/".join(components)
        target = extract_root.joinpath(*components)
        try:
            target.relative_to(extract_root)
        except ValueError as exc:
            raise PackageValidationError(
                "unsafe_member_path", f"archive member escapes extract_dir: {relative!r}"
            ) from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with archive.open(info) as source, target.open("wb") as destination:
                while chunk := source.read(_COPY_CHUNK):
                    total += len(chunk)
                    if total > MAX_EXTRACTED_BYTES:
                        raise PackageValidationError(
                            "extracted_too_large",
                            f"extracted content exceeds {MAX_EXTRACTED_BYTES} bytes",
                        )
                    destination.write(chunk)
        except PackageValidationError:
            raise
        except _ZIP_READ_ERRORS as exc:
            raise PackageValidationError(
                "invalid_zip", f"cannot read archive member {relative!r}: {exc}"
            ) from exc
        written.add(relative)
    return written


def _verify_extracted_tree(extract_root: Path, written: set[str]) -> dict[str, tuple[int, str]]:
    actual_files: dict[str, Path] = {}
    normalized_paths: dict[str, str] = {}
    try:
        for dirpath, dirnames, filenames in os.walk(extract_root, followlinks=False):
            current = Path(dirpath)
            for name in dirnames:
                candidate = current / name
                if candidate.is_symlink():
                    relative = candidate.relative_to(extract_root).as_posix()
                    raise PackageValidationError(
                        "unsafe_member_path",
                        f"extracted tree contains a symbolic link: {relative!r}",
                    )
            for name in filenames:
                candidate = current / name
                relative = candidate.relative_to(extract_root).as_posix()
                if candidate.is_symlink():
                    raise PackageValidationError(
                        "unsafe_member_path",
                        f"extracted tree contains a symbolic link: {relative!r}",
                    )
                actual_files[relative] = candidate
                if os.name == "nt":
                    final_path = os.path.normcase(os.path.realpath(candidate))
                    existing = normalized_paths.get(final_path)
                    if existing is not None:
                        raise PackageValidationError(
                            "duplicate_member",
                            "extracted files collide on a Windows path: "
                            f"{existing!r} and {relative!r}",
                        )
                    normalized_paths[final_path] = relative
    except PackageValidationError:
        raise
    except OSError as exc:
        raise PackageValidationError(
            "extraction_failed", f"cannot enumerate extract_dir: {exc}"
        ) from exc
    actual = set(actual_files)
    if actual != written:
        extra = sorted(actual - written)
        missing = sorted(written - actual)
        detail = "extracted file tree does not match the validated archive members"
        if extra:
            detail += f"; unexpected file on disk: {extra[0]!r}"
        elif missing:
            detail += f"; file missing on disk: {missing[0]!r}"
        raise PackageValidationError("unsafe_member_path", detail)
    verified: dict[str, tuple[int, str]] = {}
    for relative in sorted(actual_files):
        path = actual_files[relative]
        digest = hashlib.sha256()
        size = 0
        try:
            with path.open("rb") as handle:
                while chunk := handle.read(_COPY_CHUNK):
                    size += len(chunk)
                    digest.update(chunk)
        except OSError as exc:
            raise PackageValidationError(
                "extraction_failed", f"cannot read extracted file {relative!r}: {exc}"
            ) from exc
        verified[relative] = (size, digest.hexdigest())
    return verified


def _validate_extracted(
    extracted: dict[str, tuple[int, str]], extract_dir: Path
) -> ValidatedPackage:
    files = set(extracted)
    manifest_names = sorted(
        name for name in files if name.endswith("/manifest.json") and name.count("/") == 1
    )
    if len(manifest_names) != 1:
        raise PackageValidationError(
            "invalid_package_layout",
            f"archive must contain exactly one <root>/manifest.json, found {len(manifest_names)}",
        )
    manifest_path = manifest_names[0]
    root_name = manifest_path.rsplit("/", 1)[0]
    if not root_name:
        raise PackageValidationError("invalid_package_layout", "package root directory is empty")
    for name in sorted(files):
        if not name.startswith(f"{root_name}/"):
            raise PackageValidationError(
                "unexpected_member", f"archive file is outside the package root: {name!r}"
            )
    root_dir = extract_dir / root_name
    manifest = _load_manifest(root_dir / "manifest.json")
    _validate_manifest_structure(manifest, root_name)
    filename = manifest["filename"]
    if root_name != Path(filename).stem:
        raise PackageValidationError(
            "invalid_package_layout",
            f"package root {root_name!r} does not match source PDF stem {Path(filename).stem!r}",
        )

    manifest_rel = f"{root_name}/manifest.json"
    manifest_csv_rel = f"{root_name}/manifest.csv"
    core_rels = (
        f"{root_name}/data/state.json",
        f"{root_name}/data/events.jsonl",
        f"{root_name}/source/{filename}",
    )
    state_rel, events_rel, pdf_rel = core_rels
    derived_rels = tuple(f"{root_name}/{relative}" for relative in _DERIVED_RELATIVE_PATHS)
    image_rels = [f"{root_name}/images/{entry['filename']}" for entry in manifest["images"]]
    for required in (
        manifest_rel,
        manifest_csv_rel,
        *core_rels,
        *derived_rels,
        *image_rels,
    ):
        if required not in files:
            raise PackageValidationError(
                "missing_required_file", f"required file is missing from archive: {required!r}"
            )

    listed_paths = [entry["path"] for entry in manifest["files"]]
    for required in (*core_rels, *derived_rels):
        if required not in listed_paths:
            raise PackageValidationError(
                "invalid_manifest", f"manifest.files omits required file: {required!r}"
            )
    expected = set(listed_paths) | {manifest_rel, manifest_csv_rel}
    extras = sorted(files - expected)
    if extras:
        image_extras = [name for name in extras if name.startswith(f"{root_name}/images/")]
        if image_extras:
            raise PackageValidationError(
                "unregistered_image",
                f"image file is not listed in manifest.files: {image_extras[0]!r}",
            )
        raise PackageValidationError(
            "unexpected_member", f"archive file is not listed in the manifest: {extras[0]!r}"
        )
    missing = sorted(expected - files)
    if missing:
        raise PackageValidationError(
            "missing_required_file", f"required file is missing from archive: {missing[0]!r}"
        )
    registered_images = {entry["filename"] for entry in manifest["images"]}
    for path in listed_paths:
        prefix = f"{root_name}/images/"
        if path.startswith(prefix) and path[len(prefix) :] not in registered_images:
            raise PackageValidationError(
                "unregistered_image",
                f"image file is not registered in manifest.images: {path[len(prefix) :]!r}",
            )
    for entry in manifest["files"]:
        actual_size, actual_sha256 = extracted[entry["path"]]
        if actual_size != entry["size"]:
            raise PackageValidationError(
                "size_mismatch",
                f"size mismatch for {entry['path']!r}: expected {entry['size']}, got {actual_size}",
            )
        if actual_sha256 != entry["sha256"]:
            raise PackageValidationError("hash_mismatch", f"SHA-256 mismatch for {entry['path']!r}")
    _validate_manifest_csv(root_dir / "manifest.csv", manifest["files"])
    pdf_sha256 = extracted[pdf_rel][1]
    if pdf_sha256 != manifest["pdf_sha256"]:
        raise PackageValidationError(
            "hash_mismatch", "source PDF SHA-256 does not match manifest.pdf_sha256"
        )

    pdf_path = root_dir / "source" / filename
    with _open_pdf(pdf_path) as doc:
        if doc.needs_pass or doc.is_encrypted:
            raise PackageValidationError("invalid_pdf", "source PDF is encrypted")
        if not doc.is_pdf:
            raise PackageValidationError("invalid_pdf", "source file is not a PDF")
        if doc.page_count != manifest["page_count"]:
            raise PackageValidationError(
                "page_count_mismatch",
                f"PDF has {doc.page_count} pages; manifest declares {manifest['page_count']}",
            )

    state_text = _read_utf8(root_dir / "data" / "state.json", "invalid_state")
    state_document, state = _parse_state(state_text)
    if state_document.document_id != manifest["document_id"]:
        raise PackageValidationError(
            "state_mismatch", "state.json document_id does not match manifest.document_id"
        )
    if state_document.filename != filename:
        raise PackageValidationError(
            "state_mismatch", "state.json filename does not match manifest.filename"
        )
    if state_document.title != manifest["title"]:
        raise PackageValidationError(
            "state_mismatch", "state.json title does not match manifest.title"
        )
    if state.revision != manifest["revision"]:
        raise PackageValidationError(
            "state_mismatch",
            f"state.json revision {state.revision} does not match manifest revision {manifest['revision']}",
        )
    for field in _COUNT_FIELDS:
        actual_count = len(getattr(state, field))
        if manifest["counts"][field] != actual_count:
            raise PackageValidationError(
                "count_mismatch",
                f"manifest count for {field} is {manifest['counts'][field]}; state has {actual_count}",
            )

    events_text = _read_utf8(root_dir / "data" / "events.jsonl", "invalid_events")
    events = _parse_events(events_text)
    _validate_event_chain(events, state, manifest["document_id"])
    _validate_images(manifest, state, pdf_path, root_dir, root_name)

    expected_digest = content_digest(state_text, events_text, pdf_sha256)
    if manifest["content_sha256"] != expected_digest:
        raise PackageValidationError(
            "content_sha256_mismatch",
            "manifest.content_sha256 does not match state.json, events.jsonl and the source PDF",
        )

    document = {
        "id": manifest["document_id"],
        "filename": filename,
        "title": manifest["title"],
        "sha256": pdf_sha256,
        "page_count": manifest["page_count"],
    }
    return ValidatedPackage(
        root=root_dir.resolve(),
        manifest=manifest,
        state=state,
        document=document,
        events=events,
        pdf_path=pdf_path.resolve(),
        content_sha256=manifest["content_sha256"],
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    text = _read_utf8(path, "invalid_manifest")
    try:
        manifest = _loads_strict(text)
    except (ValueError, RecursionError) as exc:
        raise PackageValidationError(
            "invalid_manifest", f"manifest.json is not valid JSON: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise PackageValidationError("invalid_manifest", "manifest.json must be a JSON object")
    if canonical_json(manifest) != text:
        raise PackageValidationError("invalid_manifest", "manifest.json is not canonical JSON")
    return manifest


def _validate_manifest_structure(manifest: dict[str, Any], root_name: str) -> None:
    missing_keys = [key for key in _MANIFEST_REQUIRED_KEYS if key not in manifest]
    if missing_keys:
        raise PackageValidationError(
            "invalid_manifest", f"manifest.json is missing keys: {', '.join(missing_keys)}"
        )
    format_version = manifest["format_version"]
    if isinstance(format_version, bool) or not isinstance(format_version, int):
        raise PackageValidationError(
            "invalid_manifest", "manifest.format_version must be an integer"
        )
    if format_version != ARCHIVE_FORMAT_VERSION:
        raise PackageValidationError(
            "unsupported_format_version",
            f"unsupported format_version {format_version}; expected {ARCHIVE_FORMAT_VERSION}",
        )
    if not isinstance(manifest["exported_at"], str) or not manifest["exported_at"]:
        raise PackageValidationError(
            "invalid_manifest", "manifest.exported_at must be a non-empty string"
        )
    if not isinstance(manifest["document_id"], str) or not manifest["document_id"]:
        raise PackageValidationError(
            "invalid_manifest", "manifest.document_id must be a non-empty string"
        )
    filename = manifest["filename"]
    if not _is_safe_basename(filename):
        raise PackageValidationError(
            "invalid_manifest", "manifest.filename must be a safe file basename"
        )
    if not isinstance(manifest["title"], str):
        raise PackageValidationError("invalid_manifest", "manifest.title must be a string")
    if not _is_sha256_hex(manifest["pdf_sha256"]):
        raise PackageValidationError(
            "invalid_manifest", "manifest.pdf_sha256 must be a lowercase SHA-256 digest"
        )
    page_count = manifest["page_count"]
    if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 1:
        raise PackageValidationError(
            "invalid_manifest", "manifest.page_count must be a positive integer"
        )
    revision = manifest["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise PackageValidationError(
            "invalid_manifest", "manifest.revision must be a non-negative integer"
        )
    counts = manifest["counts"]
    if not isinstance(counts, dict) or set(counts) != set(_COUNT_FIELDS):
        raise PackageValidationError(
            "invalid_manifest",
            f"manifest.counts must contain exactly: {', '.join(_COUNT_FIELDS)}",
        )
    for field in _COUNT_FIELDS:
        value = counts[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise PackageValidationError(
                "invalid_manifest", f"manifest.counts.{field} must be a non-negative integer"
            )
    if not _is_sha256_hex(manifest["content_sha256"]):
        raise PackageValidationError(
            "invalid_manifest", "manifest.content_sha256 must be a lowercase SHA-256 digest"
        )
    if manifest["geometry_schema"] != _GEOMETRY_SCHEMA:
        raise PackageValidationError(
            "invalid_manifest",
            "manifest.geometry_schema must exactly match the archive geometry schema",
        )
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise PackageValidationError("invalid_manifest", "manifest.files must be a non-empty list")
    seen_paths: set[str] = set()
    for index, entry in enumerate(files):
        if not isinstance(entry, dict):
            raise PackageValidationError(
                "invalid_manifest", f"manifest.files[{index}] must be an object"
            )
        path = entry.get("path")
        if not isinstance(path, str) or not path or "\\" in path or path.startswith("/"):
            raise PackageValidationError(
                "invalid_manifest", f"manifest.files[{index}].path is not a safe relative path"
            )
        for part in path.split("/"):
            problem = _component_problem(part)
            if problem is not None:
                raise PackageValidationError(
                    "invalid_manifest",
                    f"manifest.files[{index}].path is not a safe relative path: {problem}",
                )
        if not path.startswith(f"{root_name}/"):
            raise PackageValidationError(
                "invalid_manifest",
                f"manifest.files[{index}].path is outside the package root",
            )
        key = _normalized_path_key(path)
        if key in seen_paths:
            raise PackageValidationError(
                "invalid_manifest", f"manifest.files contains a duplicate path: {path!r}"
            )
        seen_paths.add(key)
        size = entry.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise PackageValidationError(
                "invalid_manifest", f"manifest.files[{index}].size must be a non-negative integer"
            )
        if not _is_sha256_hex(entry.get("sha256")):
            raise PackageValidationError(
                "invalid_manifest",
                f"manifest.files[{index}].sha256 must be a lowercase SHA-256 digest",
            )
    images = manifest["images"]
    if not isinstance(images, list):
        raise PackageValidationError("invalid_manifest", "manifest.images must be a list")
    for index, entry in enumerate(images):
        if not isinstance(entry, dict):
            raise PackageValidationError(
                "invalid_manifest", f"manifest.images[{index}] must be an object"
            )
        missing_image_keys = [key for key in _IMAGE_REQUIRED_KEYS if key not in entry]
        if missing_image_keys:
            raise PackageValidationError(
                "invalid_manifest",
                f"manifest.images[{index}] is missing keys: {', '.join(missing_image_keys)}",
            )
        if not _is_safe_basename(entry["filename"]):
            raise PackageValidationError(
                "invalid_manifest",
                f"manifest.images[{index}].filename must be a safe file basename",
            )


def _validate_manifest_csv(path: Path, files: list[dict[str, Any]]) -> None:
    text = _read_utf8(path, "manifest_csv_mismatch")
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        raise PackageValidationError(
            "manifest_csv_mismatch", f"manifest.csv is not valid CSV: {exc}"
        ) from exc
    expected_rows = [["path", "size", "sha256"]] + [
        [entry["path"], str(entry["size"]), entry["sha256"]] for entry in files
    ]
    if rows != expected_rows:
        raise PackageValidationError(
            "manifest_csv_mismatch", "manifest.csv does not mirror manifest.json files"
        )


def _parse_state(state_text: str) -> tuple[AnnotationDocumentState, AnnotationState]:
    try:
        payload = _loads_strict(state_text)
    except (ValueError, RecursionError) as exc:
        raise PackageValidationError(
            "invalid_state", f"state.json is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise PackageValidationError("invalid_state", "state.json must be a JSON object")
    try:
        document = AnnotationDocumentState.model_validate(payload)
        normalized = canonical_json(document.model_dump(mode="json"))
    except Exception as exc:
        raise PackageValidationError(
            "invalid_state", f"state.json does not match the document state schema: {exc}"
        ) from exc
    if normalized != state_text:
        raise PackageValidationError(
            "invalid_state", "state.json is not canonical or contains unexpected fields"
        )
    state = AnnotationState.model_validate(document.model_dump(exclude={"title", "filename"}))
    return document, state


def _parse_events(events_text: str) -> list[AnnotationEvent]:
    if events_text == "":
        return []
    if not events_text.endswith("\n"):
        raise PackageValidationError("invalid_events", "events.jsonl must end with a newline")
    events: list[AnnotationEvent] = []
    for line_number, line in enumerate(events_text[:-1].split("\n"), start=1):
        if not line:
            raise PackageValidationError(
                "invalid_events", f"empty line at events.jsonl:{line_number}"
            )
        try:
            payload = _loads_strict(line)
        except (ValueError, RecursionError) as exc:
            raise PackageValidationError(
                "invalid_events", f"invalid JSON at events.jsonl:{line_number}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise PackageValidationError(
                "invalid_events", f"event at events.jsonl:{line_number} must be a JSON object"
            )
        try:
            event = AnnotationEvent.model_validate(payload)
            normalized = canonical_json(event.model_dump(mode="json"))
        except Exception as exc:
            raise PackageValidationError(
                "invalid_events", f"invalid event at events.jsonl:{line_number}: {exc}"
            ) from exc
        if normalized != line:
            raise PackageValidationError(
                "invalid_events", f"event at events.jsonl:{line_number} is not canonical"
            )
        events.append(event)
    return events


def _normalized_payload(event: AnnotationEvent) -> dict[str, Any]:
    """Mirror db.apply_event timestamp defaults before replaying stored state."""
    payload = deepcopy(event.payload)
    if event.aggregate_type in _TIMESTAMPED_AGGREGATES and event.operation != "delete":
        if event.operation == "create":
            payload.setdefault("created_at", event.timestamp)
            payload.setdefault("updated_at", event.timestamp)
        elif event.operation == "update":
            payload["updated_at"] = event.timestamp
    return payload


def _validate_event_chain(
    events: list[AnnotationEvent], state: AnnotationState, document_id: str
) -> None:
    seen_ids: set[str] = set()
    for event in events:
        if event.event_id in seen_ids:
            raise PackageValidationError(
                "duplicate_event_id", f"duplicate event_id: {event.event_id!r}"
            )
        seen_ids.add(event.event_id)
        if event.document_id != document_id:
            raise PackageValidationError(
                "state_mismatch",
                f"event {event.event_id!r} document_id {event.document_id!r} "
                f"does not match manifest document_id {document_id!r}",
            )
    aggregates: dict[str, dict[str, dict[str, Any]]] = {
        field: {} for field in _AGGREGATE_FIELDS.values()
    }
    expected_base = 0
    for event in events:
        if event.base_revision != expected_base:
            raise PackageValidationError(
                "stale_event_chain",
                f"event {event.event_id!r} base_revision {event.base_revision} "
                f"does not continue from {expected_base}",
            )
        field = _AGGREGATE_FIELDS.get(event.aggregate_type)
        if field is None:
            raise PackageValidationError(
                "stale_event_chain",
                f"event {event.event_id!r} has unsupported aggregate_type {event.aggregate_type!r}",
            )
        if event.operation not in _OPERATIONS:
            raise PackageValidationError(
                "stale_event_chain",
                f"event {event.event_id!r} has unsupported operation {event.operation!r}",
            )
        target = aggregates[field]
        exists = event.aggregate_id in target
        if event.operation == "create" and exists:
            raise PackageValidationError(
                "stale_event_chain",
                f"event {event.event_id!r} creates existing aggregate {event.aggregate_id!r}",
            )
        if event.operation in {"update", "delete"} and not exists:
            raise PackageValidationError(
                "stale_event_chain",
                f"event {event.event_id!r} {event.operation}s missing aggregate "
                f"{event.aggregate_id!r}",
            )
        payload = _normalized_payload(event)
        if event.operation == "create":
            target[event.aggregate_id] = payload
        elif event.operation == "update":
            updated = dict(target.get(event.aggregate_id, {}))
            updated.update(payload)
            target[event.aggregate_id] = updated
        else:
            target.pop(event.aggregate_id, None)
        expected_base += 1
    if expected_base != state.revision:
        raise PackageValidationError(
            "stale_event_chain",
            f"event count {expected_base} does not match state revision {state.revision}",
        )
    for field in _AGGREGATE_FIELDS.values():
        replayed = canonical_json(aggregates[field])
        stored = canonical_json(getattr(state, field))
        if replayed != stored:
            raise PackageValidationError(
                "state_mismatch", f"replayed {field} do not match state.json"
            )


def _validate_images(
    manifest: dict[str, Any],
    state: AnnotationState,
    pdf_path: Path,
    root_dir: Path,
    root_name: str,
) -> None:
    images = manifest["images"]
    seen: set[str] = set()
    for entry in images:
        key = _normalized_path_key(entry["filename"])
        if key in seen:
            raise PackageValidationError(
                "duplicate_image",
                f"duplicate image filename in manifest: {entry['filename']!r}",
            )
        seen.add(key)
    with _open_pdf(pdf_path) as doc:
        for entry in images:
            _validate_image_entry(entry, doc, state, root_dir, root_name)


def _validate_image_entry(
    entry: dict[str, Any],
    doc: Any,
    state: AnnotationState,
    root_dir: Path,
    root_name: str,
) -> None:
    filename = entry["filename"]
    image_path = root_dir / "images" / filename
    try:
        png_width, png_height = _png_dimensions(image_path)
    except (OSError, ValueError, MemoryError, zlib.error) as exc:
        raise PackageValidationError(
            "invalid_image", f"image {filename!r} is not a valid PNG: {exc}"
        ) from exc
    specimen_id = entry["specimen_id"]
    region_id = entry["region_id"]
    if not isinstance(specimen_id, str) or not specimen_id:
        raise PackageValidationError(
            "image_geometry_mismatch", f"image {filename!r} has an invalid specimen_id"
        )
    if not isinstance(region_id, str) or not region_id:
        raise PackageValidationError(
            "image_geometry_mismatch", f"image {filename!r} has an invalid region_id"
        )
    card = state.specimen_cards.get(specimen_id)
    if not isinstance(card, dict):
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} specimen_id {specimen_id!r} is not in state.specimen_cards",
        )
    region = state.regions.get(region_id)
    if not isinstance(region, dict):
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} region_id {region_id!r} is not in state.regions",
        )
    if str(card.get("region_id") or "") != region_id:
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} region_id {region_id!r} does not match specimen card region",
        )
    page_no = entry["page_no"]
    if isinstance(page_no, bool) or not isinstance(page_no, int):
        raise PackageValidationError(
            "image_geometry_mismatch", f"image {filename!r} page_no must be an integer"
        )
    if page_no < 1 or page_no > doc.page_count:
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} page_no {page_no} is outside the PDF page range",
        )
    expected_page_no = _page_no(state, card)
    if expected_page_no is None or expected_page_no != page_no:
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} page_no {page_no} does not match state page {expected_page_no!r}",
        )
    page = doc.load_page(page_no - 1)
    clip = resolve_region_clip(page, region)
    if clip is None:
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} region {region_id!r} has no usable clip geometry",
        )
    expected_width = math.ceil(clip.x1 * IMAGE_EXPORT_SCALE) - math.floor(
        clip.x0 * IMAGE_EXPORT_SCALE
    )
    expected_height = math.ceil(clip.y1 * IMAGE_EXPORT_SCALE) - math.floor(
        clip.y0 * IMAGE_EXPORT_SCALE
    )
    if abs(png_width - expected_width) > 1 or abs(png_height - expected_height) > 1:
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} PNG dimensions {png_width}x{png_height} do not match "
            f"clip dimensions {expected_width}x{expected_height}",
        )
    page_rect = page.rect
    if page_rect.width <= 0 or page_rect.height <= 0:
        raise PackageValidationError(
            "image_geometry_mismatch", f"image {filename!r} page has non-positive size"
        )
    expected_normalized = (
        (clip.x0 - page_rect.x0) / page_rect.width,
        (clip.y0 - page_rect.y0) / page_rect.height,
        (clip.x1 - page_rect.x0) / page_rect.width,
        (clip.y1 - page_rect.y0) / page_rect.height,
    )
    unrotated = clip * page.derotation_matrix
    page_height = page.mediabox.height
    expected_pdf = (
        unrotated.x0,
        page_height - unrotated.y1,
        unrotated.x1,
        page_height - unrotated.y0,
    )
    normalized = _bbox_values(entry["normalized_bbox"], "normalized_bbox", filename)
    if not (
        0.0 <= normalized[0] < normalized[2] <= 1.0 and 0.0 <= normalized[1] < normalized[3] <= 1.0
    ):
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} normalized_bbox is out of range or non-positive",
        )
    if not _bbox_close(normalized, expected_normalized, _NORMALIZED_TOL):
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} normalized_bbox does not match the PDF clip",
        )
    pdf_values = _bbox_values(entry["pdf_bbox"], "pdf_bbox", filename)
    if not (pdf_values[0] < pdf_values[2] and pdf_values[1] < pdf_values[3]):
        raise PackageValidationError(
            "image_geometry_mismatch", f"image {filename!r} pdf_bbox is non-positive"
        )
    if not _bbox_close(pdf_values, expected_pdf, _PDF_TOL):
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} pdf_bbox does not match unrotated PDF clip geometry",
        )
    pixel = _bbox_values(
        entry["pixel_bbox"],
        "pixel_bbox",
        filename,
        code="pixel_bbox_out_of_bounds",
    )
    if not (pixel[0] < pixel[2] and pixel[1] < pixel[3]):
        raise PackageValidationError(
            "pixel_bbox_out_of_bounds",
            f"image {filename!r} pixel_bbox is non-positive",
        )
    if pixel[0] < 0 or pixel[1] < 0 or pixel[2] > png_width or pixel[3] > png_height:
        raise PackageValidationError(
            "pixel_bbox_out_of_bounds",
            f"image {filename!r} pixel_bbox {list(pixel)} exceeds PNG size "
            f"{png_width}x{png_height}",
        )
    expected_pixel = (0.0, 0.0, float(png_width), float(png_height))
    if not _bbox_close(pixel, expected_pixel, _PIXEL_TOL):
        raise PackageValidationError(
            "image_geometry_mismatch",
            f"image {filename!r} pixel_bbox does not match PNG dimensions {png_width}x{png_height}",
        )


def _bbox_values(
    value: Any, field: str, filename: str, *, code: str = "image_geometry_mismatch"
) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise PackageValidationError(code, f"image {filename!r} {field} must be a 4-element list")
    converted: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise PackageValidationError(
                code, f"image {filename!r} {field} must contain only numbers"
            )
        try:
            number = float(item)
        except (OverflowError, ValueError) as exc:
            raise PackageValidationError(
                code, f"image {filename!r} {field} contains a non-finite number"
            ) from exc
        if not math.isfinite(number):
            raise PackageValidationError(
                code, f"image {filename!r} {field} contains a non-finite number"
            )
        converted.append(number)
    return (converted[0], converted[1], converted[2], converted[3])


def _bbox_close(actual: tuple[float, ...], expected: tuple[float, ...], tolerance: float) -> bool:
    return all(
        math.isclose(a, b, rel_tol=1e-9, abs_tol=tolerance)
        for a, b in zip(actual, expected, strict=True)
    )


def _read_exact(stream: Any, length: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < length:
        piece = stream.read(length - len(buffer))
        if not piece:
            break
        buffer.extend(piece)
    return bytes(buffer)


def _stream_chunk_payload(
    stream: Any, length: int, crc: int, *, keep: int = 0
) -> tuple[int, bytes]:
    kept = bytearray()
    remaining = length
    while remaining > 0:
        piece = stream.read(min(remaining, _PNG_CHUNK_SIZE))
        if not piece:
            raise ValueError("truncated PNG chunk")
        crc = zlib.crc32(piece, crc)
        if keep and len(kept) < keep:
            needed = keep - len(kept)
            kept.extend(piece[:needed])
        remaining -= len(piece)
    return crc, bytes(kept)


def _png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        signature = _read_exact(stream, len(_PNG_SIGNATURE))
        if signature != _PNG_SIGNATURE:
            raise ValueError("missing PNG signature")
        width = 0
        height = 0
        saw_ihdr = False
        saw_idat = False
        saw_iend = False
        chunk_index = 0
        while True:
            header = _read_exact(stream, 8)
            if header == b"":
                break
            if len(header) != 8:
                raise ValueError("truncated PNG chunk header")
            length = int.from_bytes(header[0:4], "big")
            chunk_type = header[4:8]
            chunk_index += 1
            if chunk_index == 1 and chunk_type != b"IHDR":
                raise ValueError("PNG must begin with IHDR")
            keep = 13 if chunk_type == b"IHDR" and not saw_ihdr else 0
            crc = zlib.crc32(chunk_type)
            crc, payload = _stream_chunk_payload(stream, length, crc, keep=keep)
            expected_crc_bytes = _read_exact(stream, 4)
            if len(expected_crc_bytes) != 4:
                raise ValueError("truncated PNG chunk CRC")
            expected_crc = int.from_bytes(expected_crc_bytes, "big")
            if crc & 0xFFFFFFFF != expected_crc:
                raise ValueError(f"PNG chunk CRC mismatch for {chunk_type!r}")
            if chunk_type == b"IHDR":
                if saw_ihdr or length != 13:
                    raise ValueError("invalid PNG IHDR chunk")
                if len(payload) != 13:
                    raise ValueError("truncated PNG IHDR payload")
                width = int.from_bytes(payload[0:4], "big")
                height = int.from_bytes(payload[4:8], "big")
                bit_depth = payload[8]
                color_type = payload[9]
                compression = payload[10]
                filter_method = payload[11]
                interlace = payload[12]
                if width <= 0 or height <= 0:
                    raise ValueError("PNG dimensions must be positive")
                if bit_depth not in _PNG_COLOR_TYPES.get(color_type, set()):
                    raise ValueError("unsupported PNG color type or bit depth")
                if compression != 0 or filter_method != 0 or interlace not in (0, 1):
                    raise ValueError("invalid PNG header flags")
                saw_ihdr = True
            elif not saw_ihdr:
                raise ValueError("PNG must begin with IHDR")
            elif chunk_type == b"IDAT":
                saw_idat = True
            elif chunk_type == b"IEND":
                if length != 0:
                    raise ValueError("invalid PNG IEND chunk")
                saw_iend = True
                if stream.read(1):
                    raise ValueError("trailing data after PNG IEND")
                break
        if not saw_ihdr:
            raise ValueError("missing PNG IHDR")
        if not saw_idat:
            raise ValueError("missing PNG IDAT")
        if not saw_iend:
            raise ValueError("missing PNG IEND")
        return width, height


@contextmanager
def _open_pdf(pdf_path: Path) -> Iterator[Any]:
    import pymupdf

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise PackageValidationError("invalid_pdf", f"cannot open source PDF: {exc}") from exc
    try:
        yield doc
    finally:
        doc.close()


def _read_utf8(path: Path, code: str) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PackageValidationError(code, f"cannot read {path.name}: {exc}") from exc
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PackageValidationError(code, f"{path.name} is not valid UTF-8: {exc}") from exc


def _reject_non_finite(constant: str) -> Any:
    raise ValueError(f"non-finite JSON number: {constant}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _loads_strict(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_non_finite,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _is_safe_basename(value: Any) -> bool:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        return False
    if "/" in value or "\\" in value:
        return False
    return _component_problem(value) is None
