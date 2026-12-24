from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


class IngestionGuardsMixin:
    if TYPE_CHECKING:
        _od_grobid_depth: Any
        config: Any

    def _enter_od_grobid_guard(self, paper_id: str, path_name: str) -> bool:
        """Enter the OD↔GROBID fallback chain; False means the chain is
        already too deep and the caller must NOT recurse further.

        Audit 2026-09-06 (coverage-25 run): the rejection path used to
        KEEP the incremented depth — the caller returns its stub before
        reaching the ``finally`` that calls ``_exit_od_grobid_guard``,
        so every rejected paper permanently leaked +1 into the
        thread-local counter. In a 25-paper batch this snowballed:
        depths observed 3,4,5,…,22 across consecutive papers, each
        paper after the first few instantly rejected and emitted as a
        zero-row stub. Roll the increment back on rejection, and
        ``_process_one_pdf`` additionally resets the counter per paper
        (the bound is per-paper recursion depth by design)."""
        depth = getattr(self._od_grobid_depth, "depth", 0) + 1
        if depth >= 4:
            # Cap=4, not 3: the LEGITIMATE fallback chain is exactly
            # OD(1) → GROBID(2) → OD-retry(3) — when GROBID is down and
            # OD's first pass found nothing, the OD-retry at depth 3 is
            # the paper's last real chance. The old cap=3 rejected that
            # retry as a "cycle", so in any GROBID-down environment
            # every paper whose first OD pass came up empty was stamped
            # ``_ingestion_od_cycle`` without processing. The 4th enter
            # (GROBID again after the retry) is the actual infinite
            # cycle the guard exists to stop.
            _compat.logger.warning(
                "OD↔GROBID fallback cycle detected for %s (%s at depth=%d); "
                "abandoning recursive fallback.",
                paper_id,
                path_name,
                depth,
            )
            return False
        self._od_grobid_depth.depth = depth
        return True

    def _exit_od_grobid_guard(self) -> None:
        depth = getattr(self._od_grobid_depth, "depth", 0)
        self._od_grobid_depth.depth = max(depth - 1, 0)

    def _make_od_grobid_cycle_stub(
        self, paper_id: str, pdf_path: Path, source: str
    ) -> dict[str, Any]:
        """Ingestion-failure stub emitted when the GROBID↔OD fallback
        chain is cut by the depth guard — the failure must stay visible
        in run_output.warnings instead of producing 0 rows with 0
        diagnostics (mirrors the ``_ingestion_*`` stub shape)."""
        return {
            "paper_id": paper_id,
            "figure_id": f"_ingestion_{source}_cycle",
            "panel_id": None,
            "species": None,
            "panel_path": None,
            "bbox": None,
            "confidence": 0.0,
            "label_text": None,
            "caption_snippet": pdf_path.name,
            "ocr_text": None,
            "paper_metadata": None,
            "metadata": {
                "extraction_source": f"{source}_cycle",
                # 2026-09-14 (stub honesty): with GROBID disabled the
                # "cycle" is really "OD produced nothing twice" — name
                # the actual failure so operators stop chasing the
                # disabled GROBID server.
                "ingestion_error": (
                    "OD↔GROBID fallback cycle detected; recursive fallback abandoned"
                    if not self.config.extra.get("disable_grobid", False)
                    else "OD produced no usable results on repeated passes and GROBID is disabled "
                    "(disable_grobid=true); no fallback available"
                ),
                "ingestion_warning": True,
            },
        }

    def _record_od_zero_results_warning(
        self,
        paper_id: str,
        n_figs: int,
        skip_reasons: dict[str, int],
        llm_available: bool,
    ) -> None:
        """Structured warning for the OD-figure-loop-yielded-zero-results
        case (2026-09-14). Before this, a run where every figure was
        skipped produced exactly one opaque ``_ingestion_grobid_cycle``
        stub and nothing else — the operator could not distinguish
        "all figures had no readable images" from "the LLM was down"
        from "every figure was a non-plate type". The breakdown makes
        the next diagnostic step obvious."""
        try:
            from ..utils import _WARNINGS, _WARNINGS_LOCK

            breakdown = (
                ", ".join(f"{k}={v}" for k, v in sorted(skip_reasons.items()))
                or "no skips recorded (figures may have produced empty results)"
            )
            msg = (
                f"OD extracted {n_figs} figure(s) for {paper_id} but the "
                f"figure loop produced 0 results (skip breakdown: {breakdown}; "
                f"llm_available={llm_available}). GROBID fallback is disabled "
                f"(disable_grobid=true), so the paper ends with 0 rows."
            )
            with _WARNINGS_LOCK:
                _WARNINGS.append(
                    {
                        "label": "od_zero_results",
                        "paper_id": paper_id,
                        "message": msg,
                        "timestamp": time.time(),
                    }
                )
            _compat.logger.warning(msg)
        except Exception:
            _compat.logger.debug("od_zero_results warning emit failed", exc_info=True)
