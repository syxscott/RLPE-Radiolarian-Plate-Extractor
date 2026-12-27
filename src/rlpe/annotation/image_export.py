"""Crop specimen regions from the PDF and build the image export ZIP."""

from __future__ import annotations

import csv
import io
import math
import os
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .models import AnnotationState
from .naming import SpecimenImagePlan, plan_specimen_images

IMAGE_EXPORT_SCALE = 3.0


@dataclass(frozen=True)
class CroppedRegion:
    png: bytes
    width: int
    height: int
    pixel_bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class SpecimenImageAsset:
    plan: SpecimenImagePlan
    png_path: Path
    width: int
    height: int
    pixel_bbox: tuple[float, float, float, float]


_MANIFEST_COLUMNS = (
    "specimen_id",
    "page_no",
    "region_id",
    "filename",
    "genus",
    "species",
    "author_year",
    "plate_part",
    "sequence",
    "sequence_auto",
    "status",
    "warnings",
)


def _is_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _pdf_rect(region: dict[str, Any]) -> tuple[float, float, float, float] | None:
    pdf_bbox = region.get("pdf_bbox")
    if (
        isinstance(pdf_bbox, list)
        and len(pdf_bbox) == 4
        and all(_is_number(item) for item in pdf_bbox)
        and all(item >= 0 for item in pdf_bbox)
        and pdf_bbox[0] < pdf_bbox[2]
        and pdf_bbox[1] < pdf_bbox[3]
    ):
        x0, y0, x1, y1 = pdf_bbox
        return float(x0), float(y0), float(x1), float(y1)
    return None


def _normalized_rect(region: dict[str, Any], page: Any) -> tuple[float, float, float, float] | None:
    normalized = region.get("normalized_bbox")
    if not (
        isinstance(normalized, list)
        and len(normalized) == 4
        and all(_is_number(item) for item in normalized)
        and all(0 <= item <= 1 for item in normalized)
        and normalized[0] < normalized[2]
        and normalized[1] < normalized[3]
    ):
        return None
    x0, y0, x1, y1 = (float(item) for item in normalized)
    rect = page.rect
    return (
        rect.x0 + x0 * rect.width,
        rect.y0 + y0 * rect.height,
        rect.x0 + x1 * rect.width,
        rect.y0 + y1 * rect.height,
    )


def resolve_region_clip(page: Any, region: dict[str, Any]) -> Any:
    """Resolve a region to the page's current rotated viewport coordinates.

    pdf.js ``convertToPdfPoint`` stores ``pdf_bbox`` in unrotated PDF user
    space. ``normalized_bbox`` is instead relative to the rotated viewport.
    """
    import pymupdf

    clip = None
    pdf_coords = _pdf_rect(region)
    if pdf_coords is not None:
        x0, y0, x1, y1 = pdf_coords
        # PDF.js stores pdf_bbox in unrotated PDF user space, whose origin is
        # bottom-left. PyMuPDF clip rectangles use a top-left origin, so flip
        # the y axis before applying the page rotation matrix.
        page_height = page.mediabox.height
        clip = (
            pymupdf.Rect(
                x0,
                page_height - y1,
                x1,
                page_height - y0,
            )
            * page.rotation_matrix
        )
        clip = clip & page.rect
        if clip.is_empty or clip.is_infinite:
            clip = None
    if clip is None:
        normalized_coords = _normalized_rect(region, page)
        if normalized_coords is not None:
            clip = pymupdf.Rect(*normalized_coords) & page.rect
    if clip is None or clip.is_empty or clip.is_infinite:
        return None
    if clip.width * IMAGE_EXPORT_SCALE < 1 or clip.height * IMAGE_EXPORT_SCALE < 1:
        return None
    return clip


def crop_region_image(doc: Any, page_no: int, region: dict[str, Any]) -> CroppedRegion | None:
    import pymupdf

    if page_no < 1 or page_no > doc.page_count:
        return None
    page = doc.load_page(page_no - 1)
    clip = resolve_region_clip(page, region)
    if clip is None:
        return None
    matrix = pymupdf.Matrix(IMAGE_EXPORT_SCALE, IMAGE_EXPORT_SCALE)
    try:
        pixmap = page.get_pixmap(
            matrix=matrix,
            clip=clip,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        if pixmap.width < 1 or pixmap.height < 1:
            return None
        return CroppedRegion(
            png=pixmap.tobytes("png"),
            width=pixmap.width,
            height=pixmap.height,
            pixel_bbox=(0.0, 0.0, float(pixmap.width), float(pixmap.height)),
        )
    except Exception as exc:
        if "FzError" in type(exc).__name__ or "Invalid bandwriter" in str(exc):
            return None
        raise


def crop_region_png(doc: Any, page_no: int, region: dict[str, Any]) -> bytes | None:
    image = crop_region_image(doc, page_no, region)
    return image.png if image is not None else None


def manifest_csv(plans: list[SpecimenImagePlan]) -> str:
    from .export import _csv_value

    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_MANIFEST_COLUMNS)
    for plan in plans:
        values = [
            plan.specimen_id,
            plan.page_no if plan.page_no is not None else "",
            plan.region_id or "",
            plan.filename or "",
            plan.genus,
            plan.species,
            plan.author_year,
            plan.plate_part,
            plan.sequence or "",
            "true" if plan.sequence_auto else "false",
            plan.status,
            ";".join(plan.warnings),
        ]
        writer.writerow([_csv_value(value) for value in values])
    return output.getvalue()


def finalize_image_plans(
    plans: list[SpecimenImagePlan], doc: Any, state: AnnotationState
) -> list[SpecimenImagePlan]:
    """Apply the same page/geometry availability rules used by the ZIP."""
    final_plans: list[SpecimenImagePlan] = []
    for plan in plans:
        if (
            plan.status != "exported"
            or plan.filename is None
            or plan.page_no is None
            or plan.region_id is None
        ):
            final_plans.append(plan)
            continue
        clip = None
        if 1 <= plan.page_no <= doc.page_count:
            page = doc.load_page(plan.page_no - 1)
            region = state.regions.get(plan.region_id) or {}
            clip = resolve_region_clip(page, region)
        if clip is None:
            final_plans.append(
                replace(
                    plan,
                    filename=None,
                    status="skipped",
                    warnings=(*plan.warnings, "invalid_bbox"),
                )
            )
        else:
            final_plans.append(plan)
    return final_plans


def image_filenames_for_document(
    state: AnnotationState,
    pdf_path: Path,
    *,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> dict[str, str | None]:
    """Return filenames after PDF-backed geometry validation for table exports."""
    import pymupdf

    plans = plan_specimen_images(state, author_year=author_year, source_paper=source_paper)
    with pymupdf.open(str(pdf_path)) as doc:
        plans = finalize_image_plans(plans, doc, state)
    return {plan.specimen_id: plan.filename for plan in plans}


def build_image_assets(
    state: AnnotationState,
    pdf_path: Path,
    output_dir: Path,
    *,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> tuple[list[SpecimenImageAsset], list[SpecimenImagePlan]]:
    import pymupdf

    output_dir.mkdir(parents=True, exist_ok=True)
    plans = plan_specimen_images(state, author_year=author_year, source_paper=source_paper)
    assets: list[SpecimenImageAsset] = []
    with pymupdf.open(str(pdf_path)) as doc:
        final_plans = finalize_image_plans(plans, doc, state)
        for index, plan in enumerate(final_plans):
            if (
                plan.status != "exported"
                or plan.filename is None
                or plan.page_no is None
                or plan.region_id is None
            ):
                continue
            region = state.regions.get(plan.region_id) or {}
            image = crop_region_image(doc, plan.page_no, region)
            if image is None:
                final_plans[index] = replace(
                    plan,
                    filename=None,
                    status="skipped",
                    warnings=(*plan.warnings, "invalid_bbox"),
                )
                continue
            png_path = output_dir / plan.filename
            png_path.write_bytes(image.png)
            assets.append(
                SpecimenImageAsset(
                    plan=plan,
                    png_path=png_path,
                    width=image.width,
                    height=image.height,
                    pixel_bbox=image.pixel_bbox,
                )
            )
            del image
    return assets, final_plans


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


def build_image_zip(
    state: AnnotationState,
    pdf_path: Path,
    *,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> bytes:
    temp_root = _image_asset_temp_root()
    with TemporaryDirectory(prefix="rlpe-image-assets-", dir=temp_root) as output_dir:
        assets, final_plans = build_image_assets(
            state,
            pdf_path,
            Path(output_dir),
            author_year=author_year,
            source_paper=source_paper,
        )
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for asset in assets:
                archive.write(asset.png_path, arcname=asset.plan.filename)
            archive.writestr("manifest.csv", manifest_csv(final_plans).encode("utf-8"))
    return output.getvalue()
