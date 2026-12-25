"""Regression tests for the 2026-12-26 API/CLI review fixes.

Four defects, one test class each:

1. **API / facade patch contract** - the job runner must not assume the
   object returned by the _compat bridge is a real PipelineConfig. The
   bridge re-reads the facade attribute on every access, so callers
   (and the repo's own tests) patch rlpe.api.app.PipelineConfig with a
   stub. The stub has no _explicit_fields / num_workers / ... so the
   hardware-profile block killed the job with
   "'FakeConfig' object has no attribute '_explicit_fields'" and the
   job ended as status="failed".

2. **API / hardware option bounds** - JobOptions only checked the lower
   bound of the new thread knobs, so torch_threads=999 sailed through
   the API boundary and blew up inside the job ("torch_threads must be
   <= 64") after a job slot had been spent.

3. **CLI / explicit --num-workers** - out-of-range explicit values were
   silently clamped while the very same setting via RLPE_NUM_WORKERS
   raised an error. Both entry points must behave the same: an explicit
   out-of-range value is a usage error (exit 2).

4. **CLI / hardware validation exit code** - the hardware layer's
   ValueError escaped as "except Exception" -> exit 1 + full traceback,
   instead of the CLI's documented exit 2 for usage errors.

Run with:

    pytest tests/test_review_fixes_api_cli_2026_12_26.py -q
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")


# ---------------------------------------------------------------------------
# API fixtures (same shape as tests/test_audit_2026_08_02_web_yolo.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def app_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Import the API with isolated upload/work directories."""
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path))
    for module_name in list(sys.modules):
        if module_name == "rlpe.api.app" or module_name.startswith("rlpe.api."):
            sys.modules.pop(module_name, None)
    import rlpe.api.app as module  # noqa: E402

    return module


@pytest.fixture
def client(app_module):
    from fastapi.testclient import TestClient

    return TestClient(app_module.app)


def _upload(client, options: dict | None = None):
    """Upload a minimal PDF payload through the multipart API."""
    data = {}
    if options is not None:
        data["options"] = json.dumps(options)
    return client.post(
        "/jobs/upload",
        files={"file": ("review-fix-test.pdf", b"%PDF-1.4\n", "application/pdf")},
        data=data,
    )


def _job_status(client, job_id: str) -> dict:
    response = client.get(f"/jobs/{job_id}/status")
    assert response.status_code == 200, response.text
    return response.json()


class _FakePipeline:
    """Pipeline stub: returns no rows and owns a no-op SAM2 segmenter."""

    def __init__(self, config, progress_callback=None):
        self.config = config
        self.segmenter = types.SimpleNamespace(unload_sam2=lambda: None)

    def run(self):
        return []


# ---------------------------------------------------------------------------
# Defect 1 - the API must not break the _compat facade patch contract
# ---------------------------------------------------------------------------


class TestJobExecutionFacadeContract:
    """A patched PipelineConfig must still let the job finish."""

    def test_job_completes_with_patched_pipeline_config(self, app_module, client, monkeypatch):
        """Regression: the job died with "'FakeConfig' object has no
        attribute '_explicit_fields'" and the job entry ended as
        status="failed".

        The legacy sibling test
        (tests/test_audit_2026_08_02_web_yolo.py::
        test_pipeline_kwargs_forward_yolo) only asserted the captured
        kwargs and never looked at the job status, so the regression
        stayed invisible.
        """
        captured: dict = {}

        class FakeConfig:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.extra = kwargs["extra"]
                self.stream_rows = False

        monkeypatch.setattr(app_module, "PipelineConfig", FakeConfig)
        monkeypatch.setattr(app_module, "RadiolarianPipeline", _FakePipeline)

        response = _upload(
            client,
            {"use_yolo_figures": True, "yolo_model_path": "/tmp/fake.pt"},
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]

        payload = _job_status(client, job_id)

        # "done" is this API's terminal success status (see
        # api/job_execution.py: entry["status"] = "done").
        assert payload["status"] == "done", payload
        assert payload.get("detail") != "Pipeline execution failed", payload

    def test_hardware_profile_still_applied_for_capable_config(
        self, app_module, client, monkeypatch
    ):
        """The hardware resolver must still run for a config object that
        actually carries the attributes it needs (regression guard: the
        fix must not disable the feature for real configs)."""
        captured: dict = {}

        class HardwareCapableConfig:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                captured["_config_instance"] = self
                self.extra = kwargs["extra"]
                self.stream_rows = False
                self._explicit_fields = set()
                self.use_gpu = bool(kwargs.get("use_gpu", False))
                self.num_workers = int(kwargs.get("num_workers", 4) or 4)
                self.image_decode_cache_mb = 256
                self.yolo_device = "auto"
                self.sam2_device = "auto"

        monkeypatch.setattr(app_module, "PipelineConfig", HardwareCapableConfig)
        monkeypatch.setattr(app_module, "RadiolarianPipeline", _FakePipeline)

        response = _upload(
            client,
            {"hardware_profile": "off", "num_workers": 3},
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]

        payload = _job_status(client, job_id)
        assert payload["status"] == "done", payload

        cfg = captured["_config_instance"]
        assert cfg.extra["hardware_profile"] == "off", cfg.extra
        assert cfg.num_workers == 3, cfg.num_workers


# ---------------------------------------------------------------------------
# Defect 2 - API must reject out-of-range hardware options at the boundary
# ---------------------------------------------------------------------------


class TestJobOptionsHardwareBounds:
    @pytest.mark.parametrize(
        "options",
        [
            {"hardware_profile": "gpu", "torch_threads": 999},
            {"hardware_profile": "cpu", "cv2_threads": 999},
            {"torch_threads": 65},
            {"cv2_threads": 65},
            {"torch_threads": 0},
            {"cv2_threads": 0},
        ],
    )
    def test_out_of_range_thread_options_are_rejected(self, app_module, client, options):
        """Out-of-range thread counts must be refused by the API
        boundary instead of consuming a job slot and failing later."""
        response = _upload(client, options)

        assert response.status_code == 400, response.text
        assert "Invalid options" in response.json()["detail"], response.text

    @pytest.mark.parametrize("value", [1, 32, 64])
    def test_in_range_thread_options_are_accepted(self, app_module, client, value):
        response = _upload(client, {"torch_threads": value, "cv2_threads": value})

        assert response.status_code == 200, response.text

    def test_runtime_hardware_error_surfaces_in_job_detail(self, app_module, client):
        """A hardware value that can only be validated at run time (the
        image_decode_cache_mb ceiling) must show its reason in the job
        detail instead of the generic "Pipeline execution failed"."""
        response = _upload(client, {"image_decode_cache_mb": 99999})
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]

        payload = _job_status(client, job_id)

        assert payload["status"] == "failed", payload
        detail = payload.get("detail") or ""
        assert "decode_cache_mb must be <= 8192" in detail, detail


# ---------------------------------------------------------------------------
# Defect 3 - CLI must reject out-of-range explicit --num-workers
# ---------------------------------------------------------------------------


def _cli_argv(tmp_path: Path, *extra: str) -> list[str]:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    (pdf_dir / "stub.pdf").write_bytes(b"%PDF-1.4 stub")
    return [
        "rlpe",
        "--pdf-dir",
        str(pdf_dir),
        "--work-dir",
        str(tmp_path / "work"),
        "--config",
        str(tmp_path / "missing-config.json"),
        *extra,
    ]


class TestCliNumWorkersBounds:
    @pytest.mark.parametrize("value", ["0", "64", "-1"])
    def test_out_of_range_num_workers_is_usage_error(self, tmp_path, capsys, value):
        """--num-workers 64 used to be silently clamped to 32 while
        RLPE_NUM_WORKERS=64 raised an error. Both must now be a usage
        error (exit 2)."""
        from rlpe.cli import main

        argv = _cli_argv(tmp_path, "--num-workers", value, "--dry-run")
        with patch.object(sys, "argv", argv):
            rc = main()

        captured = capsys.readouterr()
        assert rc == 2, f"expected usage-error exit 2, got {rc}: {captured.err}"
        assert "USER ERROR:" in captured.err, captured.err
        assert "num_workers" in captured.err, captured.err
        # A usage error must not dump a Python traceback.
        assert 'File "' not in captured.err, captured.err

    def test_in_range_num_workers_is_accepted(self, tmp_path, capsys):
        from rlpe.cli import main

        argv = _cli_argv(tmp_path, "--num-workers", "4", "--dry-run")
        with patch.object(sys, "argv", argv):
            rc = main()

        assert rc == 0, capsys.readouterr().err

    def test_default_num_workers_path_is_unchanged(self, tmp_path, capsys):
        """Without the flag the automatic resolution must still work."""
        from rlpe.cli import main

        argv = _cli_argv(tmp_path, "--dry-run")
        with patch.object(sys, "argv", argv):
            rc = main()

        captured = capsys.readouterr()
        assert rc == 0, captured.err
        assert "--num-workers :" in captured.out, captured.out


# ---------------------------------------------------------------------------
# Defect 4 - CLI hardware validation errors must exit 2, not 1
# ---------------------------------------------------------------------------


class TestCliHardwareValidationExitCode:
    @pytest.mark.parametrize(
        ("flag", "value", "message"),
        [
            ("--torch-threads", "999", "torch_threads must be <= 64"),
            ("--cv2-threads", "999", "cv2_threads must be <= 64"),
            ("--gpu-workers", "0", "gpu_workers must be >= 1"),
            ("--workers-per-gpu", "0", "workers_per_gpu must be >= 1"),
            ("--image-decode-cache-mb", "99999", "decode_cache_mb must be <= 8192"),
        ],
    )
    def test_hardware_option_error_exits_2(self, tmp_path, capsys, flag, value, message):
        from rlpe.cli import main

        argv = _cli_argv(tmp_path, flag, value, "--dry-run")
        with patch.object(sys, "argv", argv):
            rc = main()

        captured = capsys.readouterr()
        assert rc == 2, f"expected usage-error exit 2, got {rc}: {captured.err}"
        assert "USER ERROR:" in captured.err, captured.err
        assert message in captured.err, captured.err
        assert 'File "' not in captured.err, captured.err

    def test_env_var_hardware_error_exits_2(self, tmp_path, capsys, monkeypatch):
        """The environment-variable entry point already rejected
        out-of-range values - it must exit 2 as well, not 1."""
        from rlpe.cli import main

        monkeypatch.setenv("RLPE_NUM_WORKERS", "64")
        argv = _cli_argv(tmp_path, "--dry-run")
        with patch.object(sys, "argv", argv):
            rc = main()

        captured = capsys.readouterr()
        assert rc == 2, f"expected usage-error exit 2, got {rc}: {captured.err}"
        assert "USER ERROR:" in captured.err, captured.err
        assert "num_workers must be <= 32" in captured.err, captured.err
        assert 'File "' not in captured.err, captured.err


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
