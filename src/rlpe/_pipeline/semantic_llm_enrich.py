from __future__ import annotations

from typing import Any

from ..types import CaptionRecord
from . import _compat


class SemanticLlmEnrichMixin:
    def _enrich_llm_first_results(
        self,
        rows: list[dict[str, Any]],
        *,
        caption: CaptionRecord,
        region_img: Any,
        section_links: dict[str, list[dict[str, Any]]],
        grobid_sections: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Attach scale_bar + geology_links to LLM-first result rows.

        The LLM-first path returns early from ``_process_region`` before the
        classical enrichment block runs. Without this helper, every
        LLM-extracted figure would have empty ``scale_bar`` and
        ``geology_links`` in its metadata, breaking the Web UI's geology/scale
        panels and the downstream knowledge-graph export.
        """
        caption_scale = _compat.extract_scale_from_caption(caption.caption or "")
        ocr_scale = _compat.extract_scale_from_ocr_text("")  # no OCR tokens available
        px_len = _compat.detect_scale_bar_length_px(region_img)
        merged_scale = _compat.merge_scale_info(caption_scale, ocr_scale, pixel_length=px_len)

        from ..geology_extraction import link_panels_to_geology as _link_panels

        panel_captions: dict[str, str] = {}
        panel_keys: list[str] = []
        _cap_map, _cap_enumerated = _compat._panel_level_captions(
            caption.caption or "", [str(row.get("panel_id") or "") for row in rows]
        )
        for i, row in enumerate(rows):
            base = row.get("panel_id") or f"idx_{i}"
            key = base
            j = 1
            while key in panel_captions:
                key = f"{base}#{j}"
                j += 1
            # 2026-12-14 (audit pipeline_b P1-4): see _panel_level_captions.
            panel_captions[key] = (
                _cap_map.get(str(row.get("panel_id") or "").strip(), "")
                if _cap_enumerated
                else (caption.caption or "")
            )
            panel_keys.append(key)
        panel_geo: dict[str, list[dict[str, Any]]] = {}
        if any(v for v in panel_captions.values()):
            panel_geo = _link_panels(
                panel_captions,
                fallback_sections=grobid_sections or [],
            )
        for i, row in enumerate(rows):
            md = dict(row.get("metadata") or {})
            sp = row.get("species") or ""
            # 2026-09-15 (caption-first geology): mirror of the classical
            # block above — caption links outrank species/setting links,
            # and inconsistent setting links are dropped. See the long
            # comment there for the failure this fixes.
            key = panel_keys[i] if i < len(panel_keys) else (row.get("panel_id") or f"idx_{i}")
            cap_links = (
                panel_geo.get(key, [])
                if not _compat._looks_like_placeholder_caption(panel_captions.get(key, ""))
                else []
            )
            sec_links = section_links.get(sp, [])
            cap_age = next(
                (gl.get("age") for gl in cap_links if isinstance(gl, dict) and gl.get("age")),
                None,
            )
            if cap_links:
                _dropped_conflicts: list[dict[str, Any]] = []
                geo_list = cap_links + _compat.filter_links_consistent_with_anchor(
                    sec_links, cap_age, dropped_out=_dropped_conflicts
                )
                if _dropped_conflicts:
                    md["age_conflicts_dropped"] = _dropped_conflicts[:3]
                md["geology_scope"] = (
                    "panel_caption" if _cap_enumerated or len(rows) == 1 else "figure_caption"
                )
            elif sec_links:
                geo_list = sec_links
                md["geology_scope"] = "section_context"
            else:
                geo_list = []
                md["geology_scope"] = "none"
            md["scale_bar"] = merged_scale.to_dict()
            md["geology_links"] = geo_list[:5]
            md.setdefault("llm_diagnostic", {})
            row["metadata"] = md
        return rows
