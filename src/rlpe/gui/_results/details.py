"""Details behavior for ResultsTab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .. import i18n
from ..utils import html_escape
from .helpers import (
    _CAPTION_SNIPPET_MAX,
    _DETAIL_BADGE_CSS,
    _DETAIL_HEADING_COLOR,
    _OCR_CLASSES,
    _OCR_KEYS,
    _SCOPE_CLASSES,
    _SCOPE_KEYS,
    _emit_link_source_badge,
    _emit_link_summary_badge,
    _fmt_float,
)


class _ResultsDetailsMixin:
    if TYPE_CHECKING:
        _detail_browser: Any

    def _render_detail(self, row: dict[str, Any]) -> None:
        """Render the right-side detail panel as HTML.

        Mirrors the Web UI's openImageModal() fields as closely as possible:
        paper_id / figure_id / panel_id / extraction_source badge /
        species / confidence / geology_scope badge / old_panel_id record /
        BBox / paper_metadata (journal/year/review_reasons) /
        caption_snippet / sample IDs / geology_links with full
        age · Ma range · lithology · formation · member · group ·
        biozone · locality · country · modern coords · paleo coords /
        evidence_text.
        """
        md = row.get("metadata") or {}
        pm = row.get("paper_metadata") or {}
        paleodb = md.get("paleodb") or {}
        tax = paleodb.get("taxonomy") or {}
        geo_links = md.get("geology_links") or []
        html = []
        html.append(
            f"<html><head><style>{_DETAIL_BADGE_CSS}</style>"
            "</head><body style='font-family:sans-serif;padding:0;margin:0'>"
        )

        # ── Heading ──────────────────────────────────────────────
        html.append(
            f"<h2 style='color:{_DETAIL_HEADING_COLOR};margin:8px 8px 2px'>"
            f"{html_escape(row.get('species') or '(no species)')}</h2>"
        )
        panel_id = row.get("panel_id") or ""
        old_panel_id = md.get("old_panel_id")
        if old_panel_id and old_panel_id != panel_id:
            html.append(
                f"<div style='color:#888;font-size:11px;margin:0 8px 6px'>"
                f"&#8594; was <code>{html_escape(str(old_panel_id))}</code></div>"
            )
        elif panel_id:
            html.append(
                f"<div style='color:#666;font-size:12px;margin:0 8px 6px'>"
                f"{html_escape(panel_id)}</div>"
            )

        # ── ID / metadata grid ─────────────────────────────────
        geo_scope = md.get("geology_scope") or "none"
        # Class-level dicts (defined once, not per-call).
        scope_key = _SCOPE_KEYS.get(geo_scope, "restab.detail.scope.none")
        scope_label = i18n._tr(scope_key)
        cls = _SCOPE_CLASSES.get(geo_scope, "badge-muted")
        ocr_src = md.get("extraction_source") or ""
        ocr_key = _OCR_KEYS.get(ocr_src)
        ocr_label = i18n._tr(ocr_key) if ocr_key else (ocr_src or "—")
        ocr_cls = _OCR_CLASSES.get(ocr_src, "badge-muted")
        conf = row.get("confidence")
        conf_str = f"{conf * 100:.0f}%" if isinstance(conf, (int, float)) else "—"

        # audit 2026-08-17 (GUI-A3): build the v1.1.0 confidence
        # interval display string from the Wilson 95% CI bounds the
        # pipeline stamps on every PanelRecord. We tolerate either
        # floats stored on the row dict or nested under ``metadata``;
        # the schema contract keeps them on the top level so the row
        # path is the canonical one.
        ci_low = row.get("confidence_interval_low")
        ci_high = row.get("confidence_interval_high")
        ci_str = None
        if isinstance(ci_low, (int, float)) and isinstance(ci_high, (int, float)):
            ci_str = f"[{ci_low * 100:.0f}%, {ci_high * 100:.0f}%]"

        # audit 2026-08-17 (GUI-A3): image_verified + review_priority
        # badges. The pipeline computes review_priority in
        # [0, 1, 2] (low/med/high); we colour-code the badge so
        # operators can scan the table for rows needing urgent
        # review. ``image_verified`` is a checkmark badge so the
        # operator's manual-review state survives a GUI restart.
        image_verified = bool(row.get("image_verified", False))
        if image_verified:
            verified_badge = (
                "<span class='badge-info' "
                "style='padding:1px 6px;border-radius:3px;font-size:11px;"
                "background:#d6f5d6;color:#1c7a1c'>"
                f"✓ {html_escape(i18n._tr('restab.detail.image_verified'))}"
                "</span>"
            )
        else:
            verified_badge = (
                "<span class='badge-muted' "
                "style='padding:1px 6px;border-radius:3px;font-size:11px'>"
                f"{html_escape(i18n._tr('restab.detail.image_unverified'))}"
                "</span>"
            )

        review_priority = row.get("review_priority", 0)
        try:
            review_priority = int(review_priority)
        except (TypeError, ValueError):
            review_priority = 0
        if review_priority < 0:
            review_priority = 0
        elif review_priority > 2:
            review_priority = 2
        priority_styles = {
            0: ("badge-muted", "#eee", "#888"),
            1: ("badge-warn", "#ffe0a0", "#c07800"),
            2: ("badge-error", "#ffd6d6", "#a01818"),
        }
        pcls, pbg, pfg = priority_styles[review_priority]
        priority_badge = (
            f"<span class='{pcls}' "
            f"style='padding:1px 6px;border-radius:3px;font-size:11px;"
            f"background:{pbg};color:{pfg}'>"
            f"{html_escape(i18n._tr('restab.detail.review_priority'))}: "
            f"{review_priority}</span>"
        )

        # audit 2026-10-22 (defect 12): ``metadata.needs_review`` is
        # the pipeline's "a human should look at this row" flag. The
        # Web UI renders it as the "待复核" badge (Web contract §4.2 /
        # §4.3) — the desktop detail pane now surfaces the SAME flag
        # so both front-ends agree on what "待复核" means. It is
        # independent of ``review_priority`` (a 0..2 urgency hint),
        # so both badges can appear on the same row.
        needs_review = bool(md.get("needs_review"))
        if needs_review:
            needs_review_badge = (
                "<span class='badge-warn' "
                "style='padding:1px 6px;border-radius:3px;font-size:11px;"
                "background:#ffe0a0;color:#c07800'>"
                f"&#9873; {html_escape(i18n._tr('restab.detail.needs_review', 'Needs review'))}"
                "</span>"
            )
        else:
            needs_review_badge = ""

        # audit 2026-08-17 (GUI-A3): render the scale bar metadata
        # the panel metadata carries. The ScaleBarRecord schema
        # field carries ``value`` (the number) + ``unit`` (e.g.
        # ``"μm"``) + optional ``pixel_length`` (px) so the
        # operator can sanity-check μm/px ratio.
        scale_bar = md.get("scale_bar") or {}
        scale_bar_str = None
        if isinstance(scale_bar, dict):
            sb_value = scale_bar.get("value")
            sb_unit = scale_bar.get("unit")
            sb_px = scale_bar.get("pixel_length")
            if sb_value is not None or sb_unit or sb_px:
                bits: list[str] = []
                if sb_value is not None:
                    unit_str = f" {html_escape(str(sb_unit))}" if sb_unit else ""
                    bits.append(f"{sb_value}{unit_str}")
                if sb_px is not None:
                    bits.append(f"({sb_px}px)")
                if bits:
                    scale_bar_str = f"{' '.join(bits)}"

        html.append(
            "<table style='font-size:12px;border-collapse:collapse;width:100%;margin-bottom:8px'>"
        )
        meta_pairs = [
            (
                i18n._tr("restab.detail.paper_id"),
                # audit 2026-10-22: the ids are coerced to str before
                # escaping — ``html_escape`` raises TypeError on a
                # non-string, and a numeric ``paper_id`` is legal.
                html_escape(str(row.get("paper_id") or "—")),
            ),
            (
                i18n._tr("restab.detail.figure_id"),
                html_escape(str(row.get("figure_id") or "—")),
            ),
            (
                i18n._tr("restab.detail.panel_label"),
                html_escape(str(panel_id or "—")),
            ),
            (
                i18n._tr("restab.detail.page"),
                md.get("page_index") if md.get("page_index") is not None else "—",
            ),
            (
                i18n._tr("restab.detail.source"),
                f"<span class='{ocr_cls}' style='padding:1px 5px;border-radius:3px;font-size:11px'>{html_escape(ocr_label)}</span>",
            ),
            (i18n._tr("restab.detail.confidence"), conf_str),
        ]
        # Confidence interval — append as a parenthetical next to
        # confidence if available, otherwise include it as its own
        # row. Either way, the operator sees the Wilson bounds.
        if ci_str is not None:
            meta_pairs.append(
                (
                    i18n._tr("restab.detail.ci"),
                    ci_str,
                )
            )
        meta_pairs.append(
            (
                i18n._tr("restab.detail.geo_scope"),
                f"<span class='{cls}' style='padding:1px 5px;border-radius:3px;font-size:11px'>{html_escape(scope_label)}</span>",
            ),
        )
        # audit 2026-08-17 (GUI-A3): surface image_verified + review
        # priority as their own meta rows.
        meta_pairs.append((i18n._tr("restab.detail.image_verified"), verified_badge))
        meta_pairs.append((i18n._tr("restab.detail.review_priority"), priority_badge))
        if needs_review_badge:
            meta_pairs.append(
                (
                    i18n._tr("restab.detail.needs_review", "Needs review"),
                    needs_review_badge,
                )
            )
        if scale_bar_str:
            meta_pairs.append((i18n._tr("restab.detail.scale_bar"), scale_bar_str))
        # Phase 56 audit: guard against non-numeric bbox elements (None, str)
        bbox = row.get("bbox")
        if (
            isinstance(bbox, list)
            and len(bbox) == 4
            and any(v > 0 for v in bbox if isinstance(v, (int, float)))
        ):
            html.append(
                f"<tr><td style='padding:2px 8px 2px 0;color:#888'>{i18n._tr('restab.detail.bbox')}</td>"
                f"<td style='padding:2px 0;font-family:monospace;font-size:11px'>"
                f"[{', '.join(str(v) for v in bbox)}]</td></tr>"
            )
        for k, v in meta_pairs:
            html.append(
                f"<tr><td style='padding:2px 8px 2px 0;color:#888;white-space:nowrap'>{k}</td>"
                f"<td style='padding:2px 0'>{v}</td></tr>"
            )
        html.append("</table>")

        # ── Paper metadata ──────────────────────────────────────
        title = pm.get("title") or ""
        authors = pm.get("authors") or []
        journal = pm.get("journal") or ""
        year = pm.get("year") or ""
        doi = pm.get("doi") or ""
        review_reasons = (pm.get("review_reasons") or [])[:3]
        if title:
            parts = [f"<b>{html_escape(title)}</b>"]
            if authors:
                parts.append(f"<span style='color:#666'>{html_escape(str(authors)[:120])}</span>")
            if journal:
                parts.append(f"<span style='color:#666'>{html_escape(journal)}</span>")
            if year:
                parts.append(f"<span style='color:#666'>({html_escape(str(year))})</span>")
            html.append(
                "<div style='padding:4px 8px;border-top:1px solid #eee'>"
                + " ".join(parts)
                + "</div>"
            )
            if doi:
                html.append(
                    f"<div style='padding:0 8px 4px;font-size:11px;color:#666'>DOI: <code>{html_escape(doi)}</code></div>"
                )
            if review_reasons:
                rw = "; ".join(str(r) for r in review_reasons)
                html.append(
                    f"<div style='padding:0 8px 4px'><span class='badge-warn' style='font-size:11px'>"
                    f"&#9888; {html_escape(rw[:80])}</span></div>"
                )

        # ── Caption snippet ───────────────────────────────────
        cap_snippet = row.get("caption_snippet") or ""
        if cap_snippet:
            display = cap_snippet[:_CAPTION_SNIPPET_MAX] + (
                "…" if len(cap_snippet) > _CAPTION_SNIPPET_MAX else ""
            )
            html.append(
                f"<div style='padding:6px 8px;border-top:1px solid #eee'>"
                f"<b style='font-size:12px'>{i18n._tr('restab.detail.caption', 'Caption')}</b>"
                f"<pre style='background:#f5f5f5;padding:6px;border-radius:4px;margin:4px 0 0;"
                f"white-space:pre-wrap;font-family:monospace;font-size:11px'>"
                f"{html_escape(display)}</pre></div>"
            )

        # ── Evidence text ─────────────────────────────────────
        ev_text = md.get("evidence_text") or ""
        if ev_text:
            html.append(
                f"<div style='padding:6px 8px;border-top:1px solid #eee'>"
                f"<b style='font-size:12px'>{html_escape(i18n._tr('restab.detail.evidence'))}</b>"
                f"<pre style='background:#fffbe5;padding:6px;border-radius:4px;margin:4px 0 0;"
                f"white-space:pre-wrap;font-family:monospace;font-size:11px;border:1px solid #ffeaa7'>"
                f"{html_escape(ev_text[:500])}"
                f"{'…' if len(ev_text) > 500 else ''}</pre></div>"
            )

        # ── PBDB taxonomy ─────────────────────────────────────
        if tax:
            html.append(
                f"<div style='padding:6px 8px;border-top:1px solid #eee'>"
                f"<b style='font-size:12px'>{html_escape(i18n._tr('restab.detail.pbdb_tax'))}</b>"
                f"<table style='font-size:12px;margin-top:4px'>"
            )
            # audit 2026-08-17 (GUI-A1): the previous version used
            # English literals ("Kingdom"/"Phylum"/...) directly,
            # which bypassed the existing zh_CN translations at
            # restab.detail.kingdom / .phylum / .class / .order /
            # restab.detail.family (restab.detail.family is the
            # legacy "family: {value}" template, so for the
            # taxonomy table we use the standalone family label).
            # The keys already existed; the table just didn't use
            # them. ``class_`` (the PBDB taxonomy dict key) maps to
            # the ``restab.detail.class`` i18n label. ``Genus`` and
            # ``Source`` have no defined i18n keys, so we add them
            # as fallbacks here and also in strings_en / strings_zh.
            tax_rows = [
                ("restab.detail.kingdom", tax.get("kingdom")),
                ("restab.detail.phylum", tax.get("phylum")),
                ("restab.detail.class", tax.get("class_")),
                ("restab.detail.order", tax.get("order")),
                ("restab.detail.family", tax.get("family")),
                ("restab.detail.genus", tax.get("genus")),
                ("restab.detail.source", tax.get("source")),
            ]
            for key, v in tax_rows:
                if not v:
                    continue
                label = i18n._tr(key)
                # ``restab.detail.family`` is the templated
                # "family: {value}" / "科：{value}" used inline next
                # to a species name. The taxonomy table cell layout
                # wants a bare label, so strip the template part.
                #
                # audit 2026-10-22 (defect 8): the zh_CN template uses
                # a FULL-WIDTH colon (U+FF1A) — "科：{value}" — so the
                # ASCII-only ``split(":")`` left the whole template in
                # the cell. Split on either colon flavour (and on the
                # full-width space) instead.
                if "{value}" in label:
                    head = label
                    for sep in (":", "：", "　"):
                        if sep in head:
                            head = head.split(sep, 1)[0]
                            break
                    label = head.strip() or label.split("{", 1)[0].strip()
                html.append(
                    f"<tr><td style='padding:1px 8px 1px 0;color:#888'>"
                    f"{html_escape(label)}</td>"
                    f"<td style='padding:1px 0'>{html_escape(str(v))}</td></tr>"
                )
            html.append("</table></div>")

        # ── Sample IDs ─────────────────────────────────────────
        sample_ids = list({str(g.get("sample_id")) for g in geo_links if g.get("sample_id")})
        if sample_ids:
            html.append(
                f"<div style='padding:4px 8px;border-top:1px solid #eee;font-size:12px'>"
                f"<b>{i18n._tr('restab.detail.sample_ids', 'Sample IDs')}:</b> "
                f"<code style='font-size:11px'>{html_escape(', '.join(sample_ids[:10]))}"
                f"{' …' if len(sample_ids) > 10 else ''}</code></div>"
            )

        # ── Geology links ────────────────────────────────────
        if geo_links:
            # audit 2026-08-17 (GUI-A6): honour the i18n key instead
            # of the hardcoded English literal. Previously the
            # zh_CN translation at restab.detail.geo_links was
            # silently bypassed.
            html.append(
                f"<div style='padding:6px 8px;border-top:1px solid #eee'>"
                f"<b style='font-size:12px'>"
                f"{i18n._tr('restab.detail.geo_links', '{count}').format(count=len(geo_links))}</b>"
            )
            for g in geo_links[:8]:
                bits = []
                # Phase 65 Plan A.6: link source badge per geology link.
                # The cross-figure linker tags each appended entry with
                # ``coord_source = cross_figure_linker:<source>`` so we
                # can render a coloured chip without parsing the rest
                # of the link.
                _emit_link_source_badge(html, g.get("coord_source") or "")
                # Age / chronostratigraphy
                age = g.get("age") or g.get("chronostratigraphy") or ""
                if age:
                    bits.append(f"<strong>{html_escape(age)}</strong>")
                # Ma range
                ma_top = g.get("ma_top")
                ma_base = g.get("ma_base")
                ma_fmt = _fmt_float(ma_top, "{:.2f}")
                base_fmt = _fmt_float(ma_base, "{:.2f}")
                if ma_fmt is not None and base_fmt is not None:
                    bits.append(f"<span style='color:#555'>{ma_fmt}–{base_fmt} Ma</span>")
                # Lithology / formation / member / group
                for k in ("lithology", "formation", "member", "group"):
                    v = g.get(k)
                    if v:
                        tag = (
                            f"<em>{html_escape(str(v))}</em>"
                            if k == "formation"
                            else html_escape(str(v))
                        )
                        bits.append(f"<span style='font-size:11px'>{tag}</span>")
                # Biozone
                bz = g.get("biozone")
                if bz:
                    bits.append(f"<span style='font-size:11px'>{html_escape(bz)}</span>")
                # Locality / country
                loc = g.get("locality") or ""
                ctry = g.get("country") or ""
                if loc:
                    bits.append(f"<span style='font-size:11px'>{html_escape(loc)}</span>")
                if ctry:
                    bits.append(
                        f"<span style='font-size:11px;color:#666'>{html_escape(ctry)}</span>"
                    )
                # Modern coords
                mlat = g.get("modern_latitude")
                mlon = g.get("modern_longitude")
                mlat_fmt = _fmt_float(mlat, "{:.3f}")
                mlon_fmt = _fmt_float(mlon, "{:.3f}")
                if mlat_fmt is not None and mlon_fmt is not None:
                    bits.append(
                        f"<span style='font-size:11px;color:#27ae60'>now "
                        f"{mlat_fmt}, {mlon_fmt}</span>"
                    )
                # Paleo coords
                plat = g.get("paleo_latitude")
                plon = g.get("paleo_longitude")
                plate_id = g.get("plate_id")
                recon_age = g.get("reconstruction_age_ma")
                plat_fmt = _fmt_float(plat, "{:.3f}")
                plon_fmt = _fmt_float(plon, "{:.3f}")
                if plat_fmt is not None and plon_fmt is not None:
                    paleo_bits = [f"<span style='color:#e67e22'>@ {plat_fmt}, {plon_fmt}</span>"]
                    if plate_id:
                        # audit 2026-10-24 (frontend audit F14): every
                        # other field in this block goes through
                        # html_escape — plate_id came from the geology
                        # extractor and a value containing '<' would
                        # break the QTextBrowser layout.
                        paleo_bits.append(
                            f"<span style='color:#e67e22'>plate={html_escape(str(plate_id))}</span>"
                        )
                    recon_fmt = _fmt_float(recon_age, "{:.1f}")
                    if recon_fmt is not None:
                        paleo_bits.append(f"<span style='color:#e67e22'>{recon_fmt} Ma</span>")
                    bits.append(" ".join(paleo_bits))
                # Confidence
                gc = g.get("geology_confidence") or g.get("confidence")
                gc_fmt = _fmt_float(gc, "{:.0f}")
                if gc_fmt is not None:
                    bits.append(f"<span style='color:#888;font-size:10px'>({gc_fmt}%)</span>")
                if bits:
                    html.append(
                        "<div style='font-size:11px;background:#f7f9fc;padding:4px 6px;"
                        "border-radius:3px;margin-top:4px'>" + " · ".join(bits) + "</div>"
                    )
            if len(geo_links) > 8:
                # audit 2026-08-17 (GUI-A6): use the i18n key for the
                # overflow badge ("… and N more" / "… 还有 N 条").
                html.append(
                    f"<div style='color:#888;font-size:11px;margin-top:4px'>"
                    f"{i18n._tr('restab.detail.geo_links_more', '{n}').format(n=len(geo_links) - 8)}</div>"
                )
            html.append("</div>")

        # ── Cross-figure linker provenance (Phase 65 Plan A.6) ────
        # If the linker ran, surface a single summary chip near the
        # geology links block so operators can spot "unlinked" rows at
        # a glance without scanning the whole link list.
        link_src = md.get("link_source")
        if link_src:
            _emit_link_summary_badge(html, link_src, md.get("link_confidence") or 0.0)

        # ── Visual-coordinate links (Phase 66 Plan C.6) ──────────
        # Phase C fires only when Phase A Strategy-1 didn't reach
        # confidence 1.0 AND the paper has both a plate and a strat
        # column / paleogeographic map. Surface the visual links in
        # a dedicated section so operators can audit Phase C's
        # precision refinements next to Phase A's text-only chips.
        visual_links = md.get("cross_figure_visual_links")
        if isinstance(visual_links, list) and visual_links:
            html.append(
                f"<div style='padding:6px 8px;border-top:1px solid #eee'>"
                f"<b style='font-size:12px'>"
                f"{i18n._tr('restab.detail.visual_links')}</b>"
            )
            html.append("<table style='font-size:12px;margin-top:4px;border-collapse:collapse'>")
            for vl in visual_links:
                if not isinstance(vl, dict):
                    continue
                target = vl.get("target_figure_id") or "—"
                layer = vl.get("target_layer")
                layer_str = str(layer) if layer is not None else "—"
                age = vl.get("target_age") or "—"
                formation = vl.get("target_formation") or "—"
                try:
                    conf_val = float(vl.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    conf_val = 0.0
                conf_val = max(0.0, min(1.0, conf_val))
                conf_pct = f"{conf_val * 100:.0f}%"
                row_html = (
                    "<tr>"
                    f"<td style='padding:1px 6px;color:#666'>"
                    f"{html_escape(i18n._tr('restab.detail.visual_target'))}</td>"
                    f"<td style='padding:1px 6px'>"
                    f"{html_escape(str(target))}</td>"
                    "</tr>"
                    "<tr>"
                    f"<td style='padding:1px 6px;color:#666'>"
                    f"{html_escape(i18n._tr('restab.detail.visual_layer'))}</td>"
                    f"<td style='padding:1px 6px'>{html_escape(layer_str)}</td>"
                    "</tr>"
                    "<tr>"
                    f"<td style='padding:1px 6px;color:#666'>"
                    f"{html_escape(i18n._tr('restab.detail.visual_age'))}</td>"
                    f"<td style='padding:1px 6px'>{html_escape(str(age))}</td>"
                    "</tr>"
                    "<tr>"
                    f"<td style='padding:1px 6px;color:#666'>"
                    f"{html_escape(i18n._tr('restab.detail.visual_formation'))}</td>"
                    f"<td style='padding:1px 6px'>{html_escape(str(formation))}</td>"
                    "</tr>"
                    "<tr>"
                    f"<td style='padding:1px 6px;color:#666'>"
                    f"{html_escape(i18n._tr('restab.detail.visual_confidence'))}</td>"
                    f"<td style='padding:1px 6px'>"
                    f"<span class='badge-info' style='padding:1px 5px;"
                    f"border-radius:3px;font-size:11px'>{conf_pct}</span></td>"
                    "</tr>"
                )
                html.append(row_html)
            html.append("</table></div>")
        elif isinstance(visual_links, list) and link_src not in (
            "sample_match",
            None,
        ):
            # Empty visual_links on a panel whose Phase A didn't nail
            # it via Strategy 1 — operators want a one-liner confirming
            # Phase C considered and rejected the visual link.
            html.append(
                f"<div style='padding:4px 8px;border-top:1px solid #eee;"
                f"font-size:11px;color:#888'>"
                f"{i18n._tr('restab.detail.visual_empty')}</div>"
            )

        # ── Schematic content (Phase 64 Plan B Task B.7) ─────────
        # When the figure was classified as schematic / diagram /
        # reconstruction / phylogenetic, the LLM ``extract_schematic``
        # result lives on ``metadata.figure_schematic_data``. Render
        # a compact summary so the operator can confirm the
        # extraction worked without opening the raw JSON.
        sch = md.get("figure_schematic_data")
        if isinstance(sch, dict):
            html.append(
                f"<div style='padding:6px 8px;border-top:1px solid #eee'>"
                f"<b style='font-size:12px'>{i18n._tr('restab.detail.schematic')}</b>"
            )
            sch_type = sch.get("figure_type") or ""
            text_elements = sch.get("text_elements") or []
            if not isinstance(text_elements, list):
                text_elements = []
            relationships = sch.get("relationships") or []
            if not isinstance(relationships, list):
                relationships = []
            facts = sch.get("extracted_facts") or {}
            if not isinstance(facts, dict):
                facts = {}
            try:
                sch_conf = float(sch.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                sch_conf = 0.0
            sch_conf = max(0.0, min(1.0, sch_conf))
            html.append("<table style='font-size:12px;margin-top:4px;border-collapse:collapse'>")
            sch_rows = [
                (
                    i18n._tr("restab.detail.schematic_type"),
                    f"<span class='badge-info' style='padding:1px 5px;border-radius:3px;font-size:11px'>{html_escape(sch_type or '—')}</span>",
                ),
                (
                    i18n._tr("restab.detail.schematic_text_count"),
                    str(len(text_elements)),
                ),
                (
                    i18n._tr("restab.detail.schematic_rel_count"),
                    str(len(relationships)),
                ),
                (
                    i18n._tr("restab.detail.schematic_confidence"),
                    f"{sch_conf * 100:.0f}%",
                ),
            ]
            # Sample of text elements (first 3) so the operator can
            # see what LLM read without opening the raw JSON.
            if text_elements:
                sample_parts: list[str] = []
                for el in text_elements[:3]:
                    if not isinstance(el, dict):
                        continue
                    txt = str(el.get("text", "") or "").strip()
                    typ = str(el.get("type", "") or "").strip()
                    if not txt:
                        continue
                    sample_parts.append(
                        f"<span style='background:#eef;color:#335;padding:1px 4px;"
                        f"border-radius:3px;font-size:11px;margin-right:3px'>"
                        f"{html_escape(txt)}"
                        f"<span style='color:#888;font-size:10px'> ({html_escape(typ)})</span>"
                        f"</span>"
                    )
                if sample_parts:
                    sch_rows.append(
                        (
                            i18n._tr("restab.detail.schematic"),
                            " ".join(sample_parts),
                        )
                    )
            # Extracted-facts key=value rows. We keep the same
            # compact format the operator sees on the geology panel.
            for fact_key, fact_label in (
                ("ages_mentioned", i18n._tr("restab.detail.schematic_ages")),
                ("geographic_names", i18n._tr("restab.detail.schematic_geo")),
                ("taxa_mentioned", i18n._tr("restab.detail.schematic_taxa")),
            ):
                vals = facts.get(fact_key) or []
                if isinstance(vals, list) and vals:
                    joined = ", ".join(str(v) for v in vals[:8])
                    if len(vals) > 8:
                        joined += f" (+{len(vals) - 8})"
                    sch_rows.append((fact_label, html_escape(joined)))
            for k, v in sch_rows:
                html.append(
                    f"<tr><td style='padding:2px 8px 2px 0;color:#888;white-space:nowrap'>{k}</td>"
                    f"<td style='padding:2px 0'>{v}</td></tr>"
                )
            html.append("</table>")
            html.append("</div>")

        html.append("</body></html>")
        self._detail_browser.setHtml("\n".join(html))
