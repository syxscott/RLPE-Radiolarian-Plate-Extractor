from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .services import PipelineServices

if TYPE_CHECKING:
    pass


class RuntimeServicesMixin:
    def _services(self) -> PipelineServices:
        """Return the live service container, creating it for bare test instances."""
        services = getattr(self, "__dict__", {}).get("services")
        config = getattr(self, "config", None)
        if services is None:
            services = PipelineServices(config=config)
            self.services = services
        else:
            services.config = config
        return services

    @property
    def grobid(self):
        return self._services().grobid_client

    @grobid.setter
    def grobid(self, value) -> None:
        self._services().grobid_client = value

    @property
    def ocr(self):
        return self._services().ocr_backend

    @ocr.setter
    def ocr(self, value) -> None:
        self._services().ocr_backend = value

    @property
    def taxon(self):
        return self._services().taxon_recognizer

    @taxon.setter
    def taxon(self, value) -> None:
        self._services().taxon_recognizer = value

    @property
    def segmenter(self):
        return self._services().panel_segmenter

    @segmenter.setter
    def segmenter(self, value) -> None:
        self._services().panel_segmenter = value

    @property
    def _od_extractor(self) -> Any:
        return self._services().od_extractor

    @_od_extractor.setter
    def _od_extractor(self, value) -> None:
        self._services().od_extractor = value

    @property
    def gemma_runtime(self) -> Any:
        return self._services().gemma_runtime

    @gemma_runtime.setter
    def gemma_runtime(self, value) -> None:
        self._services().gemma_runtime = value

    @property
    def semantic_engine(self) -> Any:
        return self._services().semantic_engine

    @semantic_engine.setter
    def semantic_engine(self, value) -> None:
        self._services().semantic_engine = value

    @property
    def od_extractor(self):
        """Lazy-init OpenDataLoader extractor."""
        if self._od_extractor is None:
            with self._od_lock:
                if self._od_extractor is None:
                    from ..opendataloader_extractor import OpenDataLoaderExtractor

                    self._od_extractor = OpenDataLoaderExtractor(
                        use_ocr=bool(self.config.extra.get("od_use_ocr", False)),
                        ocr_lang=str(self.config.extra.get("od_ocr_lang", "en")),
                        merge_gap_pt=float(self.config.extra.get("od_merge_gap_pt", 72.0)),
                        # Task 4.3 (2026-12-19): forward the full-page OCR
                        # render zoom (PipelineConfig.od_ocr_zoom, default 2.0).
                        ocr_zoom=float(self.config.od_ocr_zoom),
                        # Phase 28: forward the OD path page-distance
                        # limit. Default 5 on PipelineConfig; CLI
                        # overrides via ``--od-caption-window``.
                        caption_window=self.config.od_caption_window,
                        # 2026-09-12: the rescue's full-page OCR is the
                        # native-crash hotspot on multi-DLL Windows
                        # processes (torch/easyocr access violation);
                        # operators can disable it via this extra key.
                        rescue_ocr=bool(self.config.extra.get("od_orphan_rescue_ocr", True)),
                        # 2026-09-12: journal-style cross-page caption
                        # binding (multi-evidence gated, default on).
                        cross_page_captions=bool(
                            self.config.extra.get("od_cross_page_captions", True)
                        ),
                    )
        return self._od_extractor
