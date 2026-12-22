from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..types import PaperMetadata
from . import _compat


class IngestionFallbackMixin:
    if TYPE_CHECKING:
        _emit_progress: Any
        _paper_knowledge_graphs: Any
        _process_region: Any
        config: Any
        gemma_runtime: Any
        taxon: Any

    def _fallback_process_without_captions(
        self,
        paper_id: str,
        pages: list[Any],
        paper_metadata: PaperMetadata | None = None,
    ) -> list[dict[str, Any]]:
        """Visual-only fallback when GROBID/TEI captions are missing."""
        results: list[dict[str, Any]] = []
        # Build geology links from OCR text across all pages.
        all_ocr_text = " ".join(page.text or "" for page in pages)
        species_seed = sorted({t.text for t in self.taxon.predict(all_ocr_text) if t.text})
        section_links: dict[str, list[dict[str, Any]]] = {}
        if species_seed:
            section_links = _compat.link_species_to_geology(
                species_names=species_seed,
                sections=[
                    {
                        "section_id": "fallback",
                        "title": "Full text",
                        "section_type": "other",
                        "text": all_ocr_text,
                    }
                ],
                llm_runtime=(
                    self.gemma_runtime
                    if bool(self.config.extra.get("use_geology_llm", False))
                    else None
                ),
            )
        knowledge_graph = _compat.build_knowledge_graph(section_links) if section_links else None
        if knowledge_graph and not (knowledge_graph.get("nodes") or knowledge_graph.get("edges")):
            knowledge_graph = None
        # Audit 2026-09-05 (tier3-C2): paper-level capture, mirrors the
        # OD / GROBID sites.
        if knowledge_graph:
            self._paper_knowledge_graphs[paper_id] = knowledge_graph

        # Two-pass: enumerate total regions across all pages so the progress
        # callback can map (current, total) onto a smooth 30-90% band.
        all_regions: list[tuple[Any, Any, int]] = []  # (page, region, region_idx_on_page)
        yolo_path = self.config.yolo_model_path if self.config.use_yolo_figures else None
        for page in pages:
            for ridx, region in enumerate(
                _compat.detect_figure_regions(
                    page,
                    yolo_model_path=yolo_path,
                    yolo_conf=self.config.yolo_conf_threshold,
                    yolo_iou=self.config.yolo_iou_threshold,
                    # audit 2026-08-02 N1: GROBID-fallback path was
                    # silently dropping the operator's yolo_device
                    # choice. The Opendataloader-primary path at
                    # pipeline.py:3855 already passed it; this brings
                    # the fallback path into parity.
                    yolo_device=self.config.yolo_device,
                ),
                start=1,
            ):
                all_regions.append((page, region, ridx))
        n_total = max(1, len(all_regions))
        done = 0

        for page, region, ridx in all_regions:
            region_img = (
                _compat.imread_unicode(region.crop_path)
                if region.crop_path
                else _compat.imread_unicode(page.image_path)
            )
            if region_img is None:
                done += 1
                continue

            self._emit_progress(
                done + 1,
                n_total,
                f"[{done + 1}/{n_total}] p{page.page_index:02d} region {ridx}",
            )
            done += 1

            figure_id = f"auto_fig_p{page.page_index:03d}_r{ridx:02d}"
            caption = _compat.CaptionRecord(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=f"Auto-generated figure for page {page.page_index}",
                entities=[],
                figure_number=str(page.page_index),
                page_index=page.page_index,
                panel_labels=[],
                source_xml=None,
            )

            figure_matches = self._process_region(
                paper_id=paper_id,
                figure_id=figure_id,
                caption=caption,
                region_img=region_img,
                region=region,
                figure_index=ridx,
                section_links=section_links,
                grobid_sections=[],
                knowledge_graph=knowledge_graph,
                best_page_index=page.page_index,
                paper_metadata=paper_metadata,
            )
            for m in figure_matches:
                meta = m.get("metadata", {})
                meta["fallback_mode"] = True
                meta["fallback_reason"] = "missing_tei_caption"
                m["metadata"] = meta
                results.append(m)

        return results

    def _cross_figure_reassign(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reassign panels from orphan figures to the nearest real plate figure.

        Thin instance wrapper around the module-level helper so the
        public method is preserved. The real implementation lives in
        ``rlpe.cross_figure._cross_figure_reassign_results`` so the
        eval harness and unit tests can call it without importing
        the full pipeline (and pulling in torch / gemma / paddleocr).
        """
        from ..cross_figure import _cross_figure_reassign_results

        return _cross_figure_reassign_results(results)
