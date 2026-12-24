"""Figure record conversion."""

from __future__ import annotations

from typing import Any

from . import _compat


def figure_records_from_matches(matches: list[_compat.MatchResult]) -> list[dict[str, Any]]:
    """Build one FigureRecord per (paper, figure).

    2026-12-20 (C): review fields are aggregated across ALL matches of the
    figure (the earlier implementation took only the first match's
    metadata, so a figure whose first panel was clean was exported as
    trusted even when later panels needed review). The aggregated tier is
    computed with the shared rlpe.review rules.
    """
    grouped: dict[tuple[str, str], list[_compat.MatchResult]] = {}
    for m in matches:
        if not m.figure_id:
            continue
        grouped.setdefault((m.paper_id, m.figure_id), []).append(m)
    out: list[dict[str, Any]] = []
    for _key, group in grouped.items():
        m = group[0]
        meta = m.metadata or {}
        fig_no = _compat._blank_to_none(meta.get("figure_number"))
        reasons: list[str] = []
        tiers: list[str] = []
        any_needs_review = False
        for mm in group:
            mmeta = mm.metadata or {}
            any_needs_review = any_needs_review or bool(mmeta.get("needs_review", False))
            for reason in mmeta.get("review_reasons", []) or []:
                text = str(reason)
                if text and text not in reasons:
                    reasons.append(text)
            _cap = (
                getattr(mm, "caption_text", None)
                or mmeta.get("caption_text")
                or mm.caption_snippet
                or mmeta.get("caption_snippet")
            )
            _prof = _compat.compute_confidence_profile(
                raw_confidence=mm.confidence,
                species=mm.species,
                caption=_cap,
                panel_path=mm.panel_path,
                panel_id=mm.panel_id,
                meta=mmeta,
            )
            _comps = _prof["confidence_components"]
            _mtier = mmeta.get("review_tier")
            if isinstance(_mtier, str) and _mtier in _compat.REVIEW_TIERS:
                tiers.append(_mtier)
            else:
                _reasons_mm = list(mmeta.get("review_reasons", []) or [])
                tiers.append(
                    _compat.compute_review_tier(
                        needs_review=bool(mmeta.get("needs_review", False)) or bool(_reasons_mm),
                        review_reasons=_reasons_mm,
                        has_species=bool((mm.species or "").strip()),
                        has_image=bool((mm.panel_path or "").strip()),
                        species_in_caption=_comps.get("species_in_caption"),
                        panel_label_matches=_comps.get("panel_label_match"),
                        confidence_calibrated=_prof["confidence_calibrated"],
                    )
                )
        rec = _compat.FigureRecord(
            figure_id=m.figure_id,
            paper_id=m.paper_id,
            figure_number=str(fig_no) if fig_no is not None else None,
            figure_type=_compat._blank_to_none(meta.get("figure_type")),
            page_index=meta.get("page_index"),
            # 2026-12-20: export the full caption when available; the
            # 240-char caption_snippet truncated downstream evidence.
            caption=_compat._blank_to_none(m.caption_text or m.caption_snippet),
            caption_source=_compat._blank_to_none(meta.get("caption_source")),
            image_path=_compat._blank_to_none(
                meta.get("image_path") or meta.get("figure_image_path")
            ),
            bbox=list(meta.get("bbox")) if isinstance(meta.get("bbox"), list) else None,
            scale_bar=_compat._scale_bar_from_meta(meta),
            panel_ids=list(meta.get("panel_ids") or []),
            confidence=float(m.confidence),
            needs_review=any_needs_review or bool(reasons),
            review_reasons=reasons,
            review_tier=_compat.aggregate_review_tier(tiers),
        )
        out.append(rec.model_dump())
    return out
