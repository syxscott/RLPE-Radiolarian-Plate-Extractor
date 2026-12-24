"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .geology import Any


def _apply_multi_plate_enrichment(
    self,
    results: list[dict[str, Any]],
    paper_id: str,
    *,
    od_fulltext_sections: list[dict[str, Any]] | None = None,
    od_figures: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Round 7 multi-plate enrichment pass.

    For each OD figure that is either (a) MISSING from ``results``
    entirely (the loop crashed or skipped it before any row was
    emitted) or (b) present but under-populated (zero rows with
    both species and panel_id), fire a second-pass LLM vision call
    asking for the full panel list. The new panels are appended to
    ``results`` so downstream eval can score them.

    Trigger conditions (any one):
      * OD returned a figure whose ``figure_id`` does NOT appear in
        any result row (the loop crashed or skipped it).
      * Figure has zero rows.
      * Figure has rows but every row has ``panel_id=None`` AND
        ``species=None``.

    Cost: 1 LLM vision call per qualifying figure (~¥0.01-0.02).
    Gated on ``llm_multi_plate_enrich=True`` to avoid silent spend.
    """
    from .geology import Path, _compat

    if self.semantic_engine is None:
        return results
    from PIL import Image as _PILImage

    # Index existing results by figure_id (skip stubs).
    by_fig: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        fid = r.get("figure_id", "")
        if not fid or r.get("panel_id") in {
            "RANGE_CHART",
            "MAP_CONTEXT",
            "_ingestion_od_failed",
        }:
            continue
        by_fig.setdefault(fid, []).append(r)

    # Build per-figure page caption text from OD fulltext_sections so
    # LLM sees the surrounding caption context for the plate.
    page_text: dict[int, str] = {}
    for sec in od_fulltext_sections or []:
        page_idx = sec.get("page_index")
        text = sec.get("text", "")
        if page_idx is not None and text:
            page_text[int(page_idx)] = text
    # Fallback: concatenate all section text into one big string so the
    # model has something to reference even if page-indexed lookup
    # doesn't cover the plate's actual page.
    all_captions_blob = "\n\n".join(page_text.values()) if page_text else ""

    # Collect candidate figures to enrich:
    #   1. OD figures whose figure_id has NO results rows at all
    #      (the loop crashed or skipped the figure).
    #   2. OD figures whose results rows have zero species + panel_id.
    candidates: list[tuple[str, list[dict[str, Any]], str, str | None]] = []
    # Track candidate figure_ids so we don't double-process the same
    # one across paths 1 and 2.
    seen_candidate_fids: set[str] = set()
    if od_figures:
        for od_fig in od_figures:
            od_fid = getattr(od_fig, "figure_id", "") or ""
            if not od_fid:
                continue
            # Skip stubs / non-plate figures.
            src = (getattr(od_fig, "metadata", {}) or {}).get("extraction_source", "")
            # 2026-09-15: `src` was read but never checked (dead
            # variable) — geo/schematic stubs with non-empty captions
            # could reach the LLM enrich call. Gate on it now.
            if src in {"map", "range_chart", "geo_vision", "schematic_vision"}:
                continue
            _fig_md = getattr(od_fig, "metadata", {}) or {}
            if _fig_md.get("figure_type") in (
                "diagram",
                "schematic",
                "phylogenetic",
                "reconstruction",
            ):
                continue
            od_caption = getattr(od_fig, "caption_text", "") or ""
            if not od_caption:
                # No caption → can't meaningfully enrich
                continue
            if od_fid in seen_candidate_fids:
                continue
            if od_fid not in by_fig:
                # (1) OD returned this figure but the loop produced
                # no rows. This is the Bandini 2011 pl05/08/09 case.
                od_imgs = getattr(od_fig, "image_paths", None) or []
                primary_img = od_imgs[0] if od_imgs else None
                candidates.append((od_fid, [], od_caption, primary_img))
                seen_candidate_fids.add(od_fid)
            else:
                # (2) Figure has rows but they all lack species + panel_id
                fig_rows = by_fig[od_fid]
                n_with_species = sum(1 for r in fig_rows if r.get("species"))
                n_with_panel_id = sum(1 for r in fig_rows if r.get("panel_id"))
                if n_with_species == 0 and n_with_panel_id == 0:
                    candidates.append((od_fid, fig_rows, od_caption, None))
                    seen_candidate_fids.add(od_fid)

    appended = 0
    for fid, fig_rows, od_caption, primary_image_path in candidates:
        # Extract page index + plate label from figure_id
        # (od_plate_<pid>_p017_pl07 -> page 17, plate 7).
        page_idx = None
        plate_label: str | None = None
        m_page = re.search(r"_p(\d+)_", fid)
        if m_page:
            page_idx = int(m_page.group(1))
        m_pl = re.search(r"_pl(\d+[a-z]?)", fid)
        if m_pl:
            plate_label = f"Plate {m_pl.group(1).lstrip('0') or m_pl.group(1)}"

        # Skip map / range_chart / geo_vision stubs by extraction_source
        # (already filtered for stubs by panel_id, but range_chart /
        # map figures can still have non-empty captions and bypass the
        # earlier stub filter). Re-check here for safety.
        sample_src = ""
        if fig_rows:
            sample_src = (fig_rows[0].get("metadata") or {}).get("extraction_source", "")
        if sample_src in {"map", "range_chart", "geo_vision"}:
            continue
        # Also skip by figure_id keyword: 'od_fig_' (non-plate) figures
        # carry GeoMap/range-chart content even when caption is set.
        if "_fig_" in fid and "_pl" not in fid:
            continue

        # Find the plate image. Priority:
        #   1. ``primary_image_path`` from the OD FigureCaptionPair
        #      (this is what OD paired the caption with — the actual
        #      plate region).
        #   2. metadata.primary_image / figure_image_path from any
        #      existing row.
        #   3. The row's panel_path (a panel crop, not the full plate).
        image_path = primary_image_path
        if not image_path:
            for r in fig_rows:
                md = r.get("metadata") or {}
                cand = (
                    md.get("primary_image") or md.get("figure_image_path") or md.get("image_path")
                )
                if cand and Path(cand).is_file():
                    image_path = cand
                    break
                if r.get("panel_path") and Path(r["panel_path"]).is_file():
                    image_path = r["panel_path"]
                    break
        if not image_path or not Path(image_path).is_file():
            # Last-resort: look in the OD images_dir for any image
            # on the same page as the figure (covers the case where
            # the OD pair lost the image_path but the file still
            # exists in the workdir). Match by including page number
            # in the filename pattern so we don't pick up images from
            # unrelated pages.
            if page_idx is not None:
                img_dir = self.config.figures_dir() / paper_id
                if img_dir.is_dir():
                    page_str = f"{page_idx:03d}"  # zero-pad like 'p017'
                    for ext in (".png", ".jpg", ".jpeg"):
                        for cand in sorted(img_dir.glob(f"*p{page_str}*{ext}")):
                            image_path = str(cand)
                            break
                        if image_path:
                            break
        if not image_path or not Path(image_path).is_file():
            _compat.logger.debug(
                "multi_plate_enrich: no image for %s (page %s); skipping",
                fid,
                page_idx,
            )
            continue

        # Page-level caption context: OD-caption (always present for
        # candidates) + page_text from fulltext_sections if available.
        ctx_parts: list[str] = []
        if od_caption:
            ctx_parts.append(od_caption)
        if page_idx is not None:
            for off in (-1, 0, 1):
                t = page_text.get(page_idx + off)
                if t and t not in ctx_parts:
                    ctx_parts.append(t)
        if not ctx_parts:
            ctx_parts.append(all_captions_blob)
        page_caption = "\n\n".join(p for p in ctx_parts if p)

        try:
            with _PILImage.open(image_path) as im:
                plate_image = im.convert("RGB")
        except Exception as exc:
            _compat.logger.debug("multi_plate_enrich: cannot open %s: %s", image_path, exc)
            continue

        try:
            panels = self._llm_call_with_fallback(
                self.semantic_engine.enrich_plate_panels,
                image=plate_image,
                page_caption=page_caption[:3000],  # cap to avoid token bloat
                paper_id=paper_id,
                figure_id=fid,
                expected_plate_label=plate_label,
            )
        except Exception as exc:
            _compat.logger.warning(
                "multi_plate_enrich failed for %s/%s: %s",
                paper_id,
                fid,
                exc,
            )
            continue

        if not panels:
            continue

        # Append each panel as a new stub row with
        # ``panel_id_source="multi_plate_enrich"`` so audit can tell
        # these came from the second pass.
        for p in panels:
            lbl = p.get("label") or ""
            if not lbl:
                continue
            norm_lbl = _compat._normalize_panel_label(lbl) or lbl
            if not _compat.is_valid_panel_label(norm_lbl):
                continue
            sp = p.get("species")
            try:
                conf = float(p.get("confidence") or 0.7)
            except (TypeError, ValueError):
                conf = 0.7
            # Round-6 P1: NaN survives float() and bool(nan) is
            # True, so the ``or 0.7`` never fired — reject it here.
            if not math.isfinite(conf):
                conf = 0.7
            results.append(
                {
                    "paper_id": paper_id,
                    "figure_id": fid,
                    "panel_id": norm_lbl,
                    "species": sp if sp else None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": conf,
                    "label_text": lbl,
                    "caption_snippet": (od_caption or page_caption or "")[:240],
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": {
                        "extraction_method": "multi_plate_enrich",
                        "extraction_source": "multi_plate_enrich",
                        "panel_id_source": "llm_vision",
                        "expected_plate_label": plate_label,
                        "figure_number": ((plate_label or "").replace("Plate ", "") or None),
                    },
                }
            )
            # Round-6 P1: these vision-LLM rows previously bypassed
            # every caption-anchoring filter AND the epithet gate —
            # attest the epithet against the plate's caption text.
            if results[-1].get("species"):
                from ..semantic_engine import stamp_epithet_attestation

                stamp_epithet_attestation(
                    results[-1]["metadata"],
                    results[-1]["species"],
                    (od_caption or page_caption or ""),
                )
            # 2026-09-28 (F3): multi-plate enrich 路径的 species 直接来自
            # second-pass LLM,仅过 _is_valid_species 兜底;现在调
            # sanitize_species_for_writer 走中央 sanitize 走完整 6 类规则
            _compat.sanitize_species_for_writer(results[-1], source="vision")
            appended += 1

    if appended:
        _compat.logger.info(
            "multi_plate_enrich: paper=%s appended %d panels from second-pass LLM",
            paper_id,
            appended,
        )
    return results
