"""Build self-contained annotation ZIP packages with authoritative state and events."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .export import export_csv_bundle, export_jsonl, export_xlsx
from .image_export import build_image_assets, resolve_region_clip
from .models import (
    AnnotationDocumentState,
    AnnotationEvent,
    AnnotationState,
)
from .package_manifest import (
    ARCHIVE_FORMAT_VERSION,
    FileEntry,
    ImageLocation,
    PackageManifest,
    canonical_json,
    content_digest,
    sha256_bytes,
)
from .package_validation import _is_safe_basename
from .rlpe_adapter import to_rlpe_records
from .validation import validate_state

_GEOMETRY_SCHEMA = {
    "normalized_bbox": "top-left origin; normalized coordinates in [0, 1]",
    "pdf_bbox": "bottom-left origin; unrotated PDF user space in points",
    "pixel_bbox": "top-left origin; exported PNG pixels",
}
_COUNT_FIELDS = ("specimen_cards", "evidence", "geo_contexts", "regions", "text_anchors")


def _image_asset_temp_root() -> Path | None:
    configured = (
        os.environ.get("RLPE_API_TEST_TMP", "").strip()
        or os.environ.get("RLPE_TMP_DIR", "").strip()
    )
    if configured:
        root = Path(configured).expanduser()
    elif os.name == "nt":
        root = Path(r"D:\rlpe_out")
    else:
        return None
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _jsonl_text(records: list[dict[str, Any]]) -> str:
    return "".join(canonical_json(record) + "\n" for record in records)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _finite_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    converted = tuple(_finite_float(item) for item in value)
    if any(item is None for item in converted):
        return None
    return converted


def _image_location(asset: Any, state: AnnotationState, page: Any) -> ImageLocation:
    region_id = asset.plan.region_id
    filename = asset.plan.filename
    page_no = asset.plan.page_no
    if region_id is None or filename is None or page_no is None:
        raise ValueError("exported image asset is missing location metadata")
    region = state.regions[region_id]
    clip = resolve_region_clip(page, region)
    if clip is None:
        raise ValueError(f"exported image region has no usable geometry: {region_id}")

    page_rect = page.rect
    normalized_bbox = _finite_bbox(
        (
            (clip.x0 - page_rect.x0) / page_rect.width,
            (clip.y0 - page_rect.y0) / page_rect.height,
            (clip.x1 - page_rect.x0) / page_rect.width,
            (clip.y1 - page_rect.y0) / page_rect.height,
        )
    )
    unrotated = clip * page.derotation_matrix
    page_height = page.mediabox.height
    pdf_bbox = _finite_bbox(
        (
            unrotated.x0,
            page_height - unrotated.y1,
            unrotated.x1,
            page_height - unrotated.y0,
        )
    )
    pixel_bbox = _finite_bbox(asset.pixel_bbox)
    if normalized_bbox is None or pdf_bbox is None or pixel_bbox is None:
        raise ValueError(f"exported image geometry is not finite: {region_id}")

    return ImageLocation(
        filename=filename,
        specimen_id=asset.plan.specimen_id,
        page_no=page_no,
        region_id=region_id,
        normalized_bbox=normalized_bbox,
        pdf_bbox=pdf_bbox,
        pixel_bbox=pixel_bbox,
    )


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _manifest_csv(files: tuple[FileEntry, ...]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["path", "size", "sha256"])
    for entry in files:
        writer.writerow([entry.path, entry.size, entry.sha256])
    return output.getvalue()


def build_full_zip(
    state: AnnotationState,
    pdf_path: Path,
    *,
    metadata: dict[str, Any],
    events: list[AnnotationEvent],
    author_year: str,
    source_paper: str,
) -> bytes:
    """Return a complete ZIP containing authoritative and derived annotation files."""
    import pymupdf

    filename = Path(str(metadata["filename"])).name
    if not filename or filename in {".", ".."}:
        raise ValueError("metadata filename must include a file name")
    if not _is_safe_basename(filename):
        raise ValueError("metadata filename must be a safe file basename")
    root = Path(filename).stem
    if not _is_safe_basename(root):
        raise ValueError("metadata filename produces an unsafe ZIP root")
    title = str(metadata.get("title") or "")
    page_count = int(metadata["page_count"])
    state_document = AnnotationDocumentState.model_validate(
        {
            **state.model_dump(mode="json"),
            "filename": filename,
            "title": title,
        }
    )
    state_json = canonical_json(state_document.model_dump(mode="json"))
    events_jsonl = _jsonl_text([event.model_dump(mode="json") for event in events])

    temp_root = _image_asset_temp_root()
    with TemporaryDirectory(prefix="rlpe-full-package-", dir=temp_root) as output_dir:
        assets, final_plans = build_image_assets(
            state,
            pdf_path,
            Path(output_dir),
            author_year=author_year,
            source_paper=source_paper,
        )
        pdf_bytes = pdf_path.read_bytes()
        pdf_sha256 = sha256_bytes(pdf_bytes)
        payloads = [
            ("data/state.json", state_json.encode("utf-8")),
            ("data/events.jsonl", events_jsonl.encode("utf-8")),
            (
                "data/annotations.jsonl",
                export_jsonl(
                    state,
                    source_paper=source_paper,
                    author_year=author_year,
                    pdf_path=pdf_path,
                ).encode("utf-8"),
            ),
            (
                "data/annotations-rlpe.jsonl",
                _jsonl_text(to_rlpe_records(state, source_paper=source_paper)).encode("utf-8"),
            ),
            (
                "data/annotations.xlsx",
                export_xlsx(
                    state,
                    source_paper=source_paper,
                    author_year=author_year,
                    pdf_path=pdf_path,
                ),
            ),
            (
                "data/validation.json",
                canonical_json(
                    {
                        "document_id": state.document_id,
                        "revision": state.revision,
                        "issues": [
                            issue.model_dump(mode="json") for issue in validate_state(state)
                        ],
                    }
                ).encode("utf-8"),
            ),
            (f"source/{filename}", pdf_bytes),
        ]
        for csv_filename, csv_text in export_csv_bundle(
            state,
            source_paper=source_paper,
            author_year=author_year,
            pdf_path=pdf_path,
        ).items():
            payloads.append((f"data/{csv_filename}", csv_text.encode("utf-8")))

        file_entries = [
            FileEntry(
                path=f"{root}/{relative_path}",
                size=len(payload),
                sha256=sha256_bytes(payload),
            )
            for relative_path, payload in payloads
        ]
        image_locations: list[ImageLocation] = []
        with pymupdf.open(str(pdf_path)) as doc:
            for asset in assets:
                if asset.plan.filename is None or asset.plan.page_no is None:
                    raise ValueError("exported image asset is missing filename or page number")
                page = doc.load_page(asset.plan.page_no - 1)
                image_locations.append(_image_location(asset, state, page))
                size, digest = _file_digest(asset.png_path)
                file_entries.append(
                    FileEntry(
                        path=f"{root}/images/{asset.plan.filename}",
                        size=size,
                        sha256=digest,
                    )
                )

        manifest = PackageManifest(
            format_version=ARCHIVE_FORMAT_VERSION,
            exported_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            document_id=state.document_id,
            filename=filename,
            title=title,
            pdf_sha256=pdf_sha256,
            page_count=page_count,
            revision=state.revision,
            counts={field: len(getattr(state, field)) for field in _COUNT_FIELDS},
            files=tuple(file_entries),
            content_sha256=content_digest(state_json, events_jsonl, pdf_sha256),
            geometry_schema=_GEOMETRY_SCHEMA,
            images=tuple(image_locations),
        )
        manifest_csv = _manifest_csv(manifest.files)
        manifest_json = canonical_json(asdict(manifest))

        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative_path, payload in payloads:
                archive.writestr(f"{root}/{relative_path}", payload)
            for asset in assets:
                if asset.plan.filename is None:
                    raise ValueError("exported image asset is missing filename")
                archive.write(asset.png_path, arcname=f"{root}/images/{asset.plan.filename}")
            archive.writestr(f"{root}/manifest.csv", manifest_csv.encode("utf-8"))
            archive.writestr(f"{root}/manifest.json", manifest_json.encode("utf-8"))
    return output.getvalue()
