"""Specimen image naming rules shared by tabular and image exports."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

from .models import AnnotationState

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_PLATE_RE = re.compile(r"^\s*(plate|pl|figure|fig)?\.?\s*0*(\d+)\s*([a-z])?", re.IGNORECASE)
_PAGE_ID_RE = re.compile(r"^p(\d+)$")
_MAX_DECIMAL_DIGITS = 18
_MAX_WINDOWS_FILENAME_UTF16_UNITS = 255
_FILENAME_HASH_LENGTH = 12
_TAXON_QUALIFIERS = {
    "cf",
    "aff",
    "sp",
    "spp",
    "sensu",
    "indet",
    "gr",
    "subsp",
    "var",
    "group",
    "f",
    "?",
}


@dataclass(frozen=True)
class SpecimenImagePlan:
    specimen_id: str
    page_no: int | None
    region_id: str | None
    filename: str | None
    genus: str
    species: str
    author_year: str
    plate_part: str
    sequence: str | None
    sequence_auto: bool
    status: str
    warnings: tuple[str, ...] = ()


def _is_taxon_qualifier(token: str) -> bool:
    return token.lower().rstrip(".") in _TAXON_QUALIFIERS


def card_taxon_parts(card: dict[str, Any]) -> tuple[str, str, str]:
    legacy_name = card.get("taxon_normalized") or card.get("taxon_verbatim") or ""
    tokens = legacy_name.split() if isinstance(legacy_name, str) else []
    family = card.get("family") or ""
    genus = card.get("genus") or (tokens[0] if tokens else "")
    legacy_species = next((token for token in tokens[1:] if not _is_taxon_qualifier(token)), "")
    species = card.get("species") or legacy_species
    return str(family), str(genus), str(species)


def card_taxon_name(card: dict[str, Any]) -> str:
    _, genus, species = card_taxon_parts(card)
    if genus and species and not species.startswith(f"{genus} "):
        return f"{genus} {species}"
    return species or genus or str(card.get("taxon_normalized") or card.get("taxon_verbatim") or "")


def card_figure_fields(card: dict[str, Any]) -> tuple[str, str]:
    figure_label = card.get("figure_label") or card.get("figure_id") or ""
    specimen_number = card.get("specimen_number") or card.get("panel_id") or ""
    return str(figure_label), str(specimen_number)


def sanitize_author_year(value: str | None) -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("", str(value or ""))
    return re.sub(r"\s+", "", cleaned).strip(".")


def _clean_component(value: Any) -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("", str(value or "").strip())
    return re.sub(r"\s+", "-", cleaned).strip(".")


def _parse_decimal_int(value: str) -> int | None:
    significant = value.lstrip("0")
    if not significant:
        return 0
    if len(significant) > _MAX_DECIMAL_DIGITS:
        return None
    return int(significant)


def _windows_filename(filename: str) -> str:
    if len(filename.encode("utf-16-le")) // 2 <= _MAX_WINDOWS_FILENAME_UTF16_UNITS:
        return filename
    stem, dot, extension = filename.rpartition(".")
    if not dot:
        stem, extension = filename, ""
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:_FILENAME_HASH_LENGTH]
    suffix = f"-{digest}" + (f".{extension}" if dot else "")
    available = _MAX_WINDOWS_FILENAME_UTF16_UNITS - len(suffix.encode("utf-16-le")) // 2
    truncated = stem.encode("utf-16-le")[: available * 2].decode("utf-16-le", errors="ignore")
    return f"{truncated}{suffix}"


def plate_segment(figure_label: Any) -> tuple[str, bool]:
    text = str(figure_label or "").strip()
    match = _PLATE_RE.match(text)
    if not match:
        return "plate", True
    prefix, digits, suffix = match.groups()
    kind = "fig" if prefix and prefix.lower().startswith("fig") else "plate"
    number = _parse_decimal_int(digits)
    if number is None:
        return "plate", True
    return f"{kind}{number}{(suffix or '').lower()}", False


def _format_sequence(raw: Any) -> str | None:
    text = _clean_component(raw)
    if not text:
        return None
    if text.isdecimal():
        return text.zfill(2) if len(text) <= _MAX_DECIMAL_DIGITS else None
    return text.lower()


def _is_bbox(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
        and all(item >= 0 for item in value)
        and value[0] < value[2]
        and value[1] < value[3]
    )


def has_usable_region_geometry(region: Any) -> bool:
    if not isinstance(region, dict):
        return False
    if _is_bbox(region.get("pdf_bbox")):
        return True
    normalized = region.get("normalized_bbox")
    return (
        isinstance(normalized, list)
        and len(normalized) == 4
        and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in normalized
        )
        and all(0 <= item <= 1 for item in normalized)
        and normalized[0] < normalized[2]
        and normalized[1] < normalized[3]
    )


def _page_no(state: AnnotationState, card: dict[str, Any]) -> int | None:
    region = state.regions.get(str(card.get("region_id") or ""), {})
    for page_id in (card.get("page_id"), region.get("page_id")):
        match = _PAGE_ID_RE.fullmatch(str(page_id or ""))
        if match:
            page_no = _parse_decimal_int(match.group(1))
            if page_no is not None:
                return page_no
    return None


def _numeric_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in bbox)
    ):
        try:
            numeric = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        except (OverflowError, TypeError, ValueError):
            return None
        return numeric if all(math.isfinite(item) for item in numeric) else None
    return None


def _order_key(state: AnnotationState, card: dict[str, Any]) -> tuple[Any, ...]:
    region_id = card.get("region_id")
    region = state.regions.get(region_id) if isinstance(region_id, str) else None
    page_no = _page_no(state, card)
    usable = isinstance(region, dict) and has_usable_region_geometry(region) and page_no is not None
    bbox_key = (
        _numeric_bbox(region.get("normalized_bbox")) if isinstance(region, dict) else None
    ) or (0.0, 0.0, 0.0, 0.0)
    return (page_no is None, not usable, page_no or 0, bbox_key, str(card.get("id") or ""))


def plan_specimen_images(
    state: AnnotationState,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> list[SpecimenImagePlan]:
    explicit = sanitize_author_year(author_year)
    if explicit:
        effective_author, author_fallback = explicit, False
    else:
        stem = sanitize_author_year(source_paper)
        effective_author, author_fallback = (stem, True) if stem else ("unknown", True)

    ordered = sorted(
        (
            (specimen_id, {**card, "id": card.get("id") or specimen_id})
            for specimen_id, card in state.specimen_cards.items()
        ),
        key=lambda item: _order_key(state, item[1]),
    )
    drafts: list[dict[str, Any]] = []
    for specimen_id, card in ordered:
        region_id = card.get("region_id")
        region = state.regions.get(region_id) if isinstance(region_id, str) else None
        page_no = _page_no(state, card)
        figure_label, specimen_number = card_figure_fields(card)
        plate_part, plate_missing = plate_segment(figure_label)
        warnings: list[str] = []
        if plate_missing:
            warnings.append("plate_missing")
        _, genus_raw, species_raw = card_taxon_parts(card)
        genus = _clean_component(genus_raw)
        if not genus:
            genus = "indet"
            warnings.append("missing_genus")
        species = _clean_component(species_raw)
        if not species:
            species = "sp"
            warnings.append("missing_species")
        sequence = _format_sequence(specimen_number)
        sequence_auto = sequence is None
        if sequence_auto:
            warnings.append("auto_sequence")
        if author_fallback:
            warnings.append("author_year_fallback")
        status = "exported"
        if not region:
            status = "skipped"
            warnings.append("missing_region")
        elif not has_usable_region_geometry(region) or page_no is None:
            status = "skipped"
            warnings.append("invalid_bbox")
        drafts.append(
            {
                "specimen_id": specimen_id,
                "page_no": page_no,
                "region_id": str(region_id) if region_id else None,
                "genus": genus,
                "species": species,
                "plate_part": plate_part,
                "sequence": sequence,
                "sequence_auto": sequence_auto,
                "status": status,
                "warnings": warnings,
                "manual_number": _parse_decimal_int(sequence) if sequence and sequence.isdecimal() else None,
            }
        )

    max_by_plate: dict[str, int] = {}
    for draft in drafts:
        if draft["status"] == "exported" and draft["manual_number"] is not None:
            current = max_by_plate.get(draft["plate_part"], 0)
            max_by_plate[draft["plate_part"]] = max(current, draft["manual_number"])
    for draft in drafts:
        if draft["status"] == "exported" and draft["sequence"] is None:
            next_number = max_by_plate.get(draft["plate_part"], 0) + 1
            max_by_plate[draft["plate_part"]] = next_number
            draft["sequence"] = str(next_number).zfill(2)

    used: set[str] = set()
    plans: list[SpecimenImagePlan] = []
    for draft in drafts:
        warnings = list(draft["warnings"])
        base = (
            f"{draft['genus']}_{draft['species']}_{effective_author}"
            f"_{draft['plate_part']}_{draft['sequence']}"
        )
        filename: str | None = None
        if draft["status"] == "exported":
            unbounded_candidate = f"{base}.png"
            candidate = _windows_filename(unbounded_candidate)
            initial_candidate = candidate
            suffix = 2
            while candidate.casefold() in used:
                unbounded_candidate = f"{base}-{suffix}.png"
                candidate = _windows_filename(unbounded_candidate)
                suffix += 1
            if candidate != initial_candidate:
                warnings.append("duplicate_suffix")
            if _windows_filename(unbounded_candidate) != unbounded_candidate:
                warnings.append("filename_truncated")
            used.add(candidate.casefold())
            filename = candidate
        plans.append(
            SpecimenImagePlan(
                specimen_id=draft["specimen_id"],
                page_no=draft["page_no"],
                region_id=draft["region_id"],
                filename=filename,
                genus=draft["genus"],
                species=draft["species"],
                author_year=effective_author,
                plate_part=draft["plate_part"],
                sequence=draft["sequence"],
                sequence_auto=draft["sequence_auto"],
                status=draft["status"],
                warnings=tuple(warnings),
            )
        )
    return plans


def image_filename_map(
    state: AnnotationState,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> dict[str, str | None]:
    return {
        plan.specimen_id: plan.filename
        for plan in plan_specimen_images(state, author_year=author_year, source_paper=source_paper)
    }
