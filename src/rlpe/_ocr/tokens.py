"""OCR token model and token post-processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

# 2026-12-20 (live-test fix Task 10): marker prefix the one-shot worker
# prints before its JSON token list. The worker's native OCR engines
# (EasyOCR/PaddleOCR) sometimes write banners to stdout before we get
# control, so the parent scans for this sentinel instead of assuming
# stdout is pure JSON.
OCR_WORKER_RESULT_MARKER = "RLPE_OCR_JSON:"
OCR_WORKER_READY_MARKER = "RLPE_OCR_READY"


# Phase 61 Plan 4 (Bug 4.4): discriminated token type so downstream
# ``match_panels`` can tell panel-label tokens apart from species tokens
# (and from generic OCR noise). The default "other" preserves legacy
# behaviour — existing callers that ignore ``token_type`` keep working.
_OCRTokenType = Literal["label", "species", "other"]


@dataclass(slots=True)
class OCRToken:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]
    metadata: dict[str, Any] | None = None
    # Phase 61 Plan 4 (Bug 4.4): token type discriminator.
    #   "label"   - this token is a printed panel label ("1a", "Fig. 3").
    #               Stamped by ``recognize_panel_label()``.
    #   "species" - this token looks like a radiolarian taxon (binomial,
    #               "Genus cf. species", "Genus sp.", etc.). Stamped by
    #               ``extract_species_tokens()``.
    #   "other"   - generic OCR text; default for backward compatibility.
    token_type: _OCRTokenType = "other"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view used to ship tokens out of the worker process."""
        bbox = tuple(self.bbox or (0, 0, 0, 0))
        return {
            "text": self.text,
            "confidence": float(self.confidence),
            "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
            "metadata": dict(self.metadata) if self.metadata else None,
            "token_type": self.token_type,
        }


def extract_species_tokens(tokens: list[OCRToken]) -> list[OCRToken]:
    """Return a NEW list of tokens whose text looks like a radiolarian taxon.

    Each token whose text matches a recognised taxon shape (binomial,
    "Genus cf. species", "Genus sp.", etc.) is stamped with
    ``token_type="species"`` and returned. Tokens that fail the check
    are passed through with their existing ``token_type`` unchanged
    (defaulting to "other") so callers can still filter on
    ``token_type != "species"`` for non-species OCR text.

    The check uses the existing ``_taxon_parts`` decomposition so the
    notion of "species-like" stays consistent with the data-package
    view (Phase 60).
    """
    out: list[OCRToken] = []
    try:
        from ..converters import _taxon_parts
    except Exception:
        # If the converters module can't be imported we still pass
        # through tokens unchanged (downstream degrades to legacy
        # behaviour).
        return list(tokens)
    for tok in tokens:
        parts = _taxon_parts(tok.text) or {}
        genus = parts.get("genus")
        epithet = parts.get("specific_epithet")
        qualifier = parts.get("qualifier")
        # Recognise the same shapes _is_valid_species() accepts:
        #   * "Genus species"
        #   * "Genus cf. species"
        #   * "Genus sp." / "Genus spp."
        #   * "Genus indet"
        is_species = False
        if genus and epithet:
            is_species = True
        elif genus and qualifier:
            q = qualifier.strip().rstrip(".").lower()
            if q in {"sp", "spp", "indet", "gr", "group", "subsp", "var", "n", "nom", "cf", "aff"}:
                is_species = True
        if is_species:
            out.append(
                OCRToken(
                    text=tok.text,
                    confidence=tok.confidence,
                    bbox=tok.bbox,
                    metadata=tok.metadata,
                    token_type="species",
                )
            )
        else:
            out.append(tok)
    return out


def normalize_ocr_tokens(tokens: list[OCRToken]) -> list[OCRToken]:
    out: list[OCRToken] = []
    for tok in tokens:
        text = tok.text.strip()
        if not text:
            continue
        out.append(
            OCRToken(text=text, confidence=tok.confidence, bbox=tok.bbox, metadata=tok.metadata)
        )
    return out
