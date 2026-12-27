"""Single source of truth for review tiers and confidence calibration.

2026-12-20 (C): the review tier was previously computed only inside
``RadiolarianPipeline._finalize_rows`` and never reached the published
PanelRecord / FigureRecord. Exporters each guessed at it. This module
holds the shared, dependency-light rules so pipeline rows, converters and
exporters agree:

``trusted``              — no review reasons (auto-accept candidate).
``association_pending``  — species is plausible but the panel association
                          still needs a human look (a panel image exists).
``species_review``       — a hard reason (low confidence, bad caption,
                          non-radiolarian taxon, ...) requires a taxonomist.
``excluded``             — no species at all; not publishable.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

REVIEW_TIERS: tuple[str, ...] = (
    "trusted",
    "association_pending",
    "species_review",
    "excluded",
)

# Reasons that force a species-level manual review regardless of the
# association evidence. Same set the pipeline used before this refactor.
HARD_REVIEW_REASONS: frozenset[str] = frozenset(
    {
        "low_confidence",
        "heuristic_low_conf_species",
        "missing_caption_text",
        "caption_parse_incomplete",
        "unresolved_unit_age",
        "non_paleontological_paper",
        "non_radiolarian_taxon",
    }
)

# Auto-accept gate documented in the readiness plan: species present in
# the caption + printed label agrees + calibrated confidence above this
# threshold may be promoted from association_pending to trusted.
AUTO_ACCEPT_MIN_CONFIDENCE: float = 0.85

# Severity order used when aggregating panel tiers up to a figure.
_TIER_SEVERITY: dict[str, int] = {
    "trusted": 0,
    "association_pending": 1,
    "species_review": 2,
    "excluded": 3,
}


def clamp_unit(value: Any, default: float = 0.0) -> float:
    """Coerce a value into [0, 1]; NaN/inf/non-numeric -> default."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return max(0.0, min(1.0, v))


def normalize_label(value: Any) -> str:
    """Normalize a printed/caption panel label for comparison."""
    if value is None:
        return ""
    s = str(value).strip().lower()
    s = re.sub(r"^[\s(\[]+|[\s)\].,;:]+$", "", s)
    s = re.sub(r"^(fig|plate|pl|panel)[\.\s:-]*", "", s)
    s = re.sub(r"^0+(\d+)$", r"\1", s)
    return s


def panel_label_evidence(meta: dict[str, Any] | None, panel_id: str | None = None) -> bool | None:
    """True/False/None — does printed-label evidence agree with panel_id?"""
    meta = meta or {}
    if bool(meta.get("image_verified")):
        return True
    method = str(meta.get("association_method") or "")
    if method in {
        "printed_number_ocr_readback",
        "printed_number_ocr_anchor",
        "readback_swap",
    }:
        return True
    printed = meta.get("printed_panel_id") or meta.get("image_panel_id")
    target = (
        meta.get("caption_panel_id")
        or meta.get("canonical_panel_id")
        or meta.get("panel_id")
        or panel_id
    )
    lp, lt = normalize_label(printed), normalize_label(target)
    if lp and lt:
        return lp == lt
    return None


_NON_TAXON_TOKENS = {"sp", "spp", "cf", "aff", "indet", "gen", "et", "nov", "ex", "gr"}


def species_in_caption(species: str | None, caption: str | None) -> bool | None:
    """True/False/None — does the caption support the species name?

    None when no caption text is available (absence of evidence, not a
    contradiction). Qualifiers (sp./cf./aff./indet./authors) are ignored;
    the genus and specific epithet tokens must appear in the caption.
    """
    if not caption or not str(caption).strip():
        return None
    if not species or not str(species).strip():
        return False
    cap_tokens = set(re.findall(r"[a-z]+", str(caption).lower()))
    all_tokens = re.findall(r"[a-z]+", str(species).lower())
    meaningful = [t for t in all_tokens if len(t) >= 2 and t not in _NON_TAXON_TOKENS]
    if not meaningful:
        return False
    # Open nomenclature ("Genus sp. cf. U. echinatus") often abbreviates the
    # genus in the caption, so only the final epithet is checked.
    if any(t in {"sp", "spp", "cf", "aff", "indet", "gen"} for t in all_tokens):
        check = meaningful[-1:]
    else:
        check = meaningful[:2]
    return all(t in cap_tokens for t in check)


def compute_confidence_profile(
    *,
    raw_confidence: Any,
    species: str | None,
    caption: str | None,
    panel_path: str | None,
    panel_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic evidence-weighted confidence calibration (v1).

    The legacy ``confidence`` field mixed species-identity confidence with
    panel-association confidence. This profile keeps the raw value and
    adds split sources plus a conservative calibrated score:

    ``calibrated = raw * (0.4 + 0.6 * mean(evidence factors))``

    Each evidence factor is 1.0 when the evidence positively supports the
    row, 0.2-0.3 when it contradicts, and 0.6-0.8 when unavailable. The
    transform never exceeds the raw confidence (it only shrinks
    over-confident unsupported rows) and is purely deterministic so
    repeated runs produce identical numbers.
    """
    meta = meta or {}
    raw = clamp_unit(raw_confidence)
    sp_in_cap = species_in_caption(species, caption)
    label_ev = panel_label_evidence(meta, panel_id)
    has_species = bool((species or "").strip())
    has_image = bool((panel_path or "").strip())
    image_verified = bool(meta.get("image_verified", False))
    assoc_method = str(meta.get("association_method") or "")

    factors: list[float] = [1.0 if has_species else 0.0]
    if caption and str(caption).strip():
        factors.append(1.0 if sp_in_cap else 0.3)
    else:
        factors.append(0.6)
    if label_ev is True:
        factors.append(1.0)
    elif label_ev is False:
        factors.append(0.2)
    else:
        factors.append(0.7)
    if image_verified:
        factors.append(1.0)
    elif has_image:
        factors.append(0.8)
    else:
        factors.append(0.3)
    support = sum(factors) / len(factors)
    calibrated = clamp_unit(raw * (0.4 + 0.6 * support))

    species_conf = raw if has_species else 0.0
    if label_ev is True:
        assoc_conf = 1.0
    elif label_ev is False:
        assoc_conf = 0.1
    elif has_image:
        assoc_conf = 0.6 if assoc_method else 0.5
    else:
        assoc_conf = 0.0
    if caption and str(caption).strip():
        caption_conf = 1.0 if sp_in_cap else 0.4
    else:
        caption_conf = 0.0

    components: dict[str, Any] = {
        "raw": round(raw, 4),
        "species_confidence": round(species_conf, 4),
        "panel_association_confidence": round(assoc_conf, 4),
        "caption_confidence": round(caption_conf, 4),
        "support_mean": round(support, 4),
        "species_in_caption": sp_in_cap,
        "panel_label_match": label_ev,
        "has_species": has_species,
        "has_panel_image": has_image,
        "image_verified": image_verified,
        "association_method": assoc_method,
        "formula": "raw*(0.4+0.6*mean(evidence_factors))",
        "version": "v1",
    }
    return {
        "confidence_raw": round(raw, 4),
        "confidence_calibrated": round(calibrated, 4),
        "species_confidence": round(species_conf, 4),
        "panel_association_confidence": round(assoc_conf, 4),
        "caption_confidence": round(caption_conf, 4),
        "confidence_components": components,
    }


def compute_review_tier(
    *,
    needs_review: bool,
    review_reasons: Iterable[str] | None = (),
    has_species: bool,
    has_image: bool,
    species_in_caption: bool | None = None,
    panel_label_matches: bool | None = None,
    confidence_calibrated: float | None = None,
) -> str:
    """Classify a row into one of REVIEW_TIERS.

    Preserves the historical pipeline contract (no needs_review -> trusted;
    no species -> excluded; hard reason -> species_review; image present ->
    association_pending; otherwise species_review) and adds the documented
    auto-accept promotion: when the species is corroborated by the caption
    AND the printed panel label AND calibrated confidence >= 0.85, an
    otherwise association_pending row may be trusted.
    """
    reasons = {str(r) for r in (review_reasons or ()) if r}
    if not needs_review:
        return "trusted"
    if not has_species:
        return "excluded"
    if reasons & HARD_REVIEW_REASONS or any(
        r.startswith("non_radiolarian_taxon:") for r in reasons
    ):
        return "species_review"
    if (
        species_in_caption is True
        and panel_label_matches is True
        and confidence_calibrated is not None
        and confidence_calibrated >= AUTO_ACCEPT_MIN_CONFIDENCE
    ):
        return "trusted"
    if has_image:
        return "association_pending"
    return "species_review"


def compute_review_tier_for_row(row: dict[str, Any]) -> str:
    """Convenience wrapper for a raw pipeline row (matches.jsonl shape)."""
    md = row.get("metadata") or {}
    needs_review = bool(md.get("needs_review", False))
    reasons = list(md.get("review_reasons") or [])
    has_species = bool((row.get("species") or "").strip())
    has_image = bool((row.get("panel_path") or "").strip())
    caption = (
        row.get("caption_text")
        or md.get("caption_text")
        or row.get("caption_snippet")
        or md.get("caption_snippet")
    )
    profile = md.get("confidence_components")
    if not isinstance(profile, dict):
        prof = compute_confidence_profile(
            raw_confidence=row.get("confidence", md.get("confidence", 0.0)),
            species=row.get("species"),
            caption=caption,
            panel_path=row.get("panel_path"),
            panel_id=row.get("panel_id") or md.get("panel_id"),
            meta=md,
        )
        calibrated = prof["confidence_calibrated"]
        sp_in_cap = prof["confidence_components"]["species_in_caption"]
        label_ev = prof["confidence_components"]["panel_label_match"]
    else:
        raw_cal = md.get("confidence_calibrated")
        calibrated = float(raw_cal) if raw_cal is not None else None
        sp_in_cap = profile.get("species_in_caption")
        label_ev = profile.get("panel_label_match")
    return compute_review_tier(
        needs_review=needs_review,
        review_reasons=reasons,
        has_species=has_species,
        has_image=has_image,
        species_in_caption=sp_in_cap,
        panel_label_matches=label_ev,
        confidence_calibrated=calibrated,
    )


def aggregate_review_tier(tiers: Iterable[str]) -> str:
    """Aggregate panel tiers into a figure-level tier.

    All trusted -> trusted; every panel excluded -> excluded; any panel
    needing species review (or excluded) -> species_review; otherwise
    association_pending. Empty input -> excluded.
    """
    values = [str(t) for t in tiers if t]
    if not values:
        return "excluded"
    if all(t == "trusted" for t in values):
        return "trusted"
    if all(t == "excluded" for t in values):
        return "excluded"
    if any(t in {"species_review", "excluded"} for t in values):
        return "species_review"
    return "association_pending"


def tier_severity(tier: str) -> int:
    return _TIER_SEVERITY.get(str(tier), 3)
