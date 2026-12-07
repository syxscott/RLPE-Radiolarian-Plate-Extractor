"""Regression tests for audit 2026-07-31 batch 5 (Web/GUI correctness).

Covers:
  - review corrections are actually consumed by the pipeline
  - API sandbox env var (RLPE_API_TEST_TMP) isolates test runs
  - GUI source guards for the batch state machine fixes (PySide6 may
    be absent, so these are static checks of the wiring)
  - settings save validation happens before any writes
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_GUI = _SRC / "rlpe" / "gui"


class TestReviewCorrections:
    def test_corrections_applied(self, tmp_path):
        from unittest.mock import patch

        from rlpe.config import PipelineConfig

        with (
            patch("rlpe.pipeline.GrobidClient"),
            patch("rlpe.pipeline.OCRBackend"),
            patch("rlpe.pipeline.TaxonRecognizer"),
            patch("rlpe.pipeline.PanelSegmenter"),
        ):
            cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
            from rlpe.pipeline import RadiolarianPipeline

            pipe = RadiolarianPipeline(cfg)
            # write a corrections file next to the work dir
            corr_dir = tmp_path / "corrections"
            corr_dir.mkdir()
            (corr_dir / "corrections.jsonl").write_text(
                json.dumps(
                    {
                        "paper_id": "p1",
                        "figure_id": "f1",
                        "panel_path": None,
                        "corrected_species": "Unuma echinatus CORRECTED",
                        "corrected_label": "5",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rows = [
                {
                    "paper_id": "p1",
                    "figure_id": "f1",
                    "panel_id": "1",
                    "species": "Unuma echinatus",
                    "panel_path": "/x/panel_01.png",
                },
                {
                    "paper_id": "p2",
                    "figure_id": "f1",
                    "panel_id": "1",
                    "species": "Other species",
                    "panel_path": "/x/panel_01.png",
                },
            ]
            out = pipe._apply_review_corrections(rows)
            assert out[0]["species"] == "Unuma echinatus CORRECTED"
            assert out[0]["panel_id"] == "5"
            assert out[0]["metadata"]["review_corrected"] is True
            # non-matching paper untouched
            assert out[1]["species"] == "Other species"
            assert "review_corrected" not in out[1].get("metadata", {})

    def test_no_corrections_file_is_noop(self, tmp_path):
        from unittest.mock import patch

        from rlpe.config import PipelineConfig

        with (
            patch("rlpe.pipeline.GrobidClient"),
            patch("rlpe.pipeline.OCRBackend"),
            patch("rlpe.pipeline.TaxonRecognizer"),
            patch("rlpe.pipeline.PanelSegmenter"),
        ):
            cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
            from rlpe.pipeline import RadiolarianPipeline

            pipe = RadiolarianPipeline(cfg)
            rows = [{"paper_id": "p1", "figure_id": "f1", "species": "X"}]
            assert pipe._apply_review_corrections(rows) == rows


class TestApiSandbox:
    def test_work_dir_obeys_test_env(self, monkeypatch):
        # 2026-09-14: compare against the OS-resolved sandbox prefix —
        # "/tmp/..." is a valid tmp path on POSIX but resolves to
        # "<drive>:\tmp\..." on Windows, so a literal-prefix assert
        # only ever passed on Linux. Path() normalises both sides to
        # the platform rendering.
        original = os.environ.get("RLPE_API_TEST_TMP")
        sandbox = str(Path("/tmp") / "rlpe_api_test_sandbox_x")
        monkeypatch.setenv("RLPE_API_TEST_TMP", sandbox)
        import importlib

        import rlpe.api.app as app_mod

        importlib.reload(app_mod)
        assert str(app_mod.WORK_DIR).startswith(sandbox)
        assert str(app_mod.UPLOAD_DIR).startswith(sandbox)
        # audit 2026-10-22: restore the module to the state the rest of
        # the session expects. The old code did ``monkeypatch.delenv(...)``
        # and then reloaded — which points WORK_DIR / UPLOAD_DIR back at
        # the REAL project dirs, and the reload leaves the module in that
        # state for the REST of the session. That is the mechanism that
        # wiped the operator's service_work/ during the 2026-10-22 run.
        # Restore the original sandbox value instead; if there was none,
        # leave the sandbox in place rather than falling back to the real
        # directories.
        if original is not None:
            monkeypatch.setenv("RLPE_API_TEST_TMP", original)
            importlib.reload(app_mod)


class TestGuiSourceGuards:
    def test_batch_placeholder_promotion_wired(self):
        src = (_GUI / "main_window.py").read_text(encoding="utf-8")
        assert "_batch_placeholder_by_stem" in src
        assert "remove_job(ph)" in src

    def test_failed_advances_batch(self):
        src = (_GUI / "main_window.py").read_text(encoding="utf-8")
        # failure path must re-enter the queue when not stopping on error
        assert "not cancelled" in src
        assert "_start_next_batch_job()" in src

    def test_jobs_tab_remove_job_exists(self):
        src = (_GUI / "jobs_tab.py").read_text(encoding="utf-8")
        assert "def remove_job" in src

    def test_cancelled_not_a_failure_dialog(self):
        src = (_GUI / "run_tab.py").read_text(encoding="utf-8")
        assert "was_cancelled()" in src
        assert '"取消" in (error or "")' not in src

    def test_settings_validate_before_write(self):
        src = (_GUI / "settings_tab.py").read_text(encoding="utf-8")
        # The YOLO validation must sit before the first setValue.
        #
        # audit 2026-10-22: the old assertion probed for one exact
        # source spelling ("yolo_enable.isChecked() and not"), so any
        # harmless refactor of the validation block broke the test even
        # though the invariant still held. This version asserts the
        # ORDER of the validation constructs against the first write
        # and tolerates renames of the widget / flag.
        body = src[src.index("def _save") :]
        first_write = body.index("self._qsettings.setValue(")
        flag = re.search(r"(\w+)\s*=\s*self\.\w*yolo_enable\.isChecked\(\)", body)
        assert flag, "the YOLO enable flag must be read in _save()"
        guard = body.index(f"if {flag.group(1)}:")
        assert guard < first_write, "YOLO validation must run before any settings write"
        validator = body.index("_validate_yolo_model_path(")
        assert validator < first_write, "YOLO path validation must run before any settings write"

    def test_disk_scan_skips_bad_lines(self):
        src = (_GUI / "jobs_tab.py").read_text(encoding="utf-8")
        assert 'errors="replace"' in src
        assert "skipping bad line" in src
        assert "isinstance(row, dict)" in src
