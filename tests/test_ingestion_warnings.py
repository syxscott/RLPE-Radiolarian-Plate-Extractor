"""Tests for ingestion-failure warning injection (Round 6 fix).

The previous pipeline silently dropped failed PDFs:
  - OD failed (e.g. corrupt PDF, OD subprocess crash) → GROBID fallback
  - GROBID failed → 0 rows, 0 warnings
  - User has no diagnostic signal.

The fix: when OD or GROBID fails, inject a stub row carrying
``ingestion_warning=True`` in metadata. The downstream
``run_output_from_provenance`` consumes this via the existing
``warnings_from_matches`` path and emits a ``WarningRecord``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tests._source_helpers import method_body, pipeline_module_source

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

HAS_CV2 = True
try:
    import cv2  # noqa: F401
except Exception:
    HAS_CV2 = False

requires_cv2 = pytest.mark.skipif(not HAS_CV2, reason="pipeline import requires cv2")


class TestIngestionWarningSourceGuard:
    """Source guard — _process_one_pdf_od must inject an
    ingestion_failed warning row when OD fails."""

    def test_od_failure_injects_warning_stub(self):
        text = pipeline_module_source("ingestion_od")
        # Locate _process_one_pdf_od
        body = method_body(text, "def _process_one_pdf_od_inner(")
        # After OD fails, the function must append a stub with
        # extraction_source="od_failed" so run_output.warnings picks
        # it up.
        assert "od_failed" in body, "OD-failed fallback must inject a warning stub (Audit P1-5)"
        # Specifically the stub is appended (not just logged).
        assert "ingestion_warning" in body, (
            "Ingestion warning stub must carry ingestion_warning=True"
        )

    def test_grobid_failure_injects_warning_stub(self):
        text = pipeline_module_source("ingestion_grobid")
        # Phase 29: the GROBID code path was split into
        # ``_process_one_pdf_grobid`` (cycle guard) + an inner helper
        # ``_process_one_pdf_grobid_inner`` (the original body). The
        # ``grobid_failed`` warning stub lives in the inner helper, so
        # the source guard must look there.
        body = method_body(text, "def _process_one_pdf_grobid_inner(")
        # GROBID failure must ALSO inject a warning stub so users see
        # the failure (not just OD failures).
        assert "grobid_failed" in body, "GROBID-failed path must inject a warning stub (Audit P1-5)"
