"""Task 2.1 of the 2026-12-19 backend-extraction plan: ``run_streaming()``.

``RadiolarianPipeline.run()`` used to be the only entry point and it
returned the whole batch as a ``list``. The plan moves that body into a
generator so a caller that only persists rows can consume them one at a
time, while ``run()`` keeps its historical ``list[dict]`` contract.

These tests pin the two guarantees that matter:

* ``run_streaming()`` yields every row of the run (in order) and still
  writes the aggregate ``matches.jsonl`` once the generator is exhausted.
* the resume merge still carries prior-run rows through the generator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# The pipeline import pulls the optional ``cv2`` chain; skip the module
# rather than fail the suite on a host without it.
pytest.importorskip("cv2")

from rlpe.config import PipelineConfig  # noqa: E402
from rlpe.pipeline import RadiolarianPipeline  # noqa: E402
from rlpe.utils import stable_id, write_jsonl  # noqa: E402


def _make_pdf(tmp_path: Path, name: str = "paper.pdf") -> Path:
    """Drop a placeholder PDF — the test pipeline never opens it."""
    p = tmp_path / name
    p.write_bytes(b"%PDF-1.4\n% minimal placeholder\n")
    return p


def _row(panel_id: str, **extra: object) -> dict:
    """A minimal ``matches.jsonl`` row carrying the given ``panel_id``."""
    row = {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": panel_id,
        "species": "Genus species",
        "panel_path": None,
        "bbox": None,
        "confidence": 0.9,
        "label_text": panel_id,
        "caption_snippet": f"Fig. 1. {panel_id}. Genus species",
        "ocr_text": panel_id,
        "metadata": {},
        "paper_metadata": None,
    }
    row.update(extra)
    return row


def _build_pipe_with_fake_match(monkeypatch, tmp_path: Path, matches_per_pdf):
    """A pipeline whose ``_process_one_pdf`` returns canned rows.

    ``matches_per_pdf`` holds one list of rows per PDF. Returns
    ``(pipe, pdf_paths)``. ``num_workers=1`` keeps the completion order
    deterministic so the streamed order equals the submission order.
    """
    cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work", num_workers=1)
    pipe = RadiolarianPipeline(cfg)

    pdf_paths = [_make_pdf(tmp_path, f"paper_{i + 1}.pdf") for i in range(len(matches_per_pdf))]
    monkeypatch.setattr(
        pipe,
        "_process_one_pdf",
        lambda pdf: matches_per_pdf[int(pdf.stem.split("_")[-1]) - 1],
    )
    return pipe, pdf_paths


def test_run_streaming_yields_rows_and_writes_aggregate(tmp_path, monkeypatch):
    pipe, _ = _build_pipe_with_fake_match(
        monkeypatch, tmp_path, matches_per_pdf=[[_row("1")], [_row("2")]]
    )
    rows = list(pipe.run_streaming())
    assert [r["panel_id"] for r in rows] == ["1", "2"]
    assert (pipe.config.manifests_dir() / "matches.jsonl").exists()


def test_run_is_list_wrapper_of_run_streaming(tmp_path, monkeypatch):
    """``run()`` returns the same rows the generator yields (no-resume case)."""
    pipe, _ = _build_pipe_with_fake_match(
        monkeypatch, tmp_path, matches_per_pdf=[[_row("1"), _row("2")]]
    )
    streamed = list(pipe.run_streaming())
    assert [r["panel_id"] for r in streamed] == ["1", "2"]
    assert pipe.run() == streamed


def test_run_streaming_carries_resume_rows(tmp_path, monkeypatch):
    """A prior-run row for a paper this run skips is still yielded."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    cfg = PipelineConfig(
        pdf_dir=pdf_dir,
        work_dir=tmp_path / "work",
        num_workers=1,
        extra={"resume": True},
    )
    pipe = RadiolarianPipeline(cfg)
    write_jsonl(cfg.manifests_dir() / "matches.jsonl", [_row("prior", paper_id=stable_id(pdf))])
    marker = cfg.work_dir / "_checkpoints" / f"{stable_id(pdf)}.done"
    marker.parent.mkdir(parents=True)
    marker.write_text("done", encoding="utf-8")

    rows = list(pipe.run_streaming())

    assert [r["panel_id"] for r in rows] == ["prior"]
    written = [
        json.loads(line)
        for line in (cfg.manifests_dir() / "matches.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert [r["panel_id"] for r in written] == ["prior"]


def test_run_excludes_stub_only_current_rows_on_resume(tmp_path, monkeypatch):
    """A resume run whose current paper produced only stubs keeps its prior
    real rows and returns NO stub rows (the pre-change ``run()`` contract).

    ``run_streaming()`` still yields the stub as it is produced; ``run()``
    returns the final merged aggregate, which drops it.
    """
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    cfg = PipelineConfig(
        pdf_dir=pdf_dir,
        work_dir=tmp_path / "work",
        num_workers=1,
        extra={"resume": True},
    )
    pipe = RadiolarianPipeline(cfg)
    pid = stable_id(pdf)
    write_jsonl(cfg.manifests_dir() / "matches.jsonl", [_row("real", paper_id=pid)])
    stub = {
        "paper_id": pid,
        "figure_id": "_ingestion_grobid_failed",
        "panel_id": None,
        "species": None,
        "metadata": {"ingestion_warning": True, "ingestion_error": "boom"},
    }
    monkeypatch.setattr(pipe, "_process_one_pdf", lambda p: [stub])

    streamed = list(pipe.run_streaming())
    # The stub is streamed as it is produced ...
    assert any(RadiolarianPipeline._is_stub_row(r) for r in streamed)

    # ... but run() returns the merged aggregate: the carried real row only.
    rows = pipe.run()
    assert [r["panel_id"] for r in rows] == ["real"]
    assert not any(RadiolarianPipeline._is_stub_row(r) for r in rows)


# ---------------------------------------------------------------------------
# Task 2.2: API opt-in (``PipelineConfig.stream_rows``)
# ---------------------------------------------------------------------------


def _run_job_source_contains(needle):
    """True when the source of ``_run_job`` contains *needle*.

    ``rlpe.api.app`` pulls FastAPI; skip (never fail) when the API extras
    are missing so the suite stays green on hosts without them.
    """
    import inspect

    app = pytest.importorskip("rlpe.api.app")
    return needle in inspect.getsource(app._run_job)


def test_api_uses_streaming_when_enabled():
    """``_run_job`` consumes the streaming generator when opted in."""
    assert _run_job_source_contains("run_streaming")


def test_api_run_job_persists_last_run_rows_as_final_result():
    """The final result is the merged aggregate on ``_last_run_rows``.

    ``run_streaming()`` yields raw rows (including stub-only current rows
    the resume merge drops), so ``_run_job`` must persist
    ``pipe._last_run_rows`` -- never the raw yields -- as the final result.
    """
    assert _run_job_source_contains("_pipeline._last_run_rows")


def test_pipeline_config_stream_rows_defaults_off():
    """``stream_rows`` defaults to False so the ``run()`` path is unchanged."""
    cfg = PipelineConfig(pdf_dir=Path("."), work_dir=Path(".") / "work")
    assert cfg.stream_rows is False


def test_api_job_options_forwards_stream_rows():
    """The API surface exposes ``stream_rows`` for callers to opt in."""
    from rlpe.api.app import JobOptions

    assert JobOptions().stream_rows is False
    assert JobOptions(stream_rows=True).stream_rows is True


def test_api_streaming_persists_rows_without_crashing(tmp_path, monkeypatch):
    """Regression: a fresh job entry carries ``"result": None``.

    ``_run_job`` must replace it with a list before appending streamed rows;
    previously ``setdefault("result", [])`` returned None and the first
    yielded row raised AttributeError.
    """
    app = pytest.importorskip("rlpe.api.app")

    job_id = "stream-job-1"
    work_dir = tmp_path / "work"
    app_root = tmp_path / "app"
    monkeypatch.setattr(app, "WORK_DIR", work_dir)
    monkeypatch.setattr(app, "APP_ROOT", app_root)
    app.RESULT_CACHE.pop(job_id, None)
    job_root = work_dir / job_id
    job_root.mkdir(parents=True, exist_ok=True)
    upload = tmp_path / "upload.pdf"
    upload.write_bytes(b"%PDF-1.4 stub")

    def _fake_store(src, dst, _jid):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(src).read_bytes())

    monkeypatch.setattr(app, "_store_uploaded_pdf", _fake_store)
    app.RESULT_CACHE[job_id] = {
        "status": "queued",
        "result": None,
        "error": None,
        "detail": None,
        "created_at": "2026-12-19T00:00:00",
        "filename": "paper.pdf",
        "progress": 0,
        "_root": str(job_root.resolve()),
    }
    row = {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": "1",
        "species": "Genus species",
        "panel_path": None,
        "bbox": None,
        "confidence": 0.9,
        "label_text": "1",
        "caption_snippet": "",
        "ocr_text": "",
        "metadata": {},
        "paper_metadata": None,
    }

    class _FakeSegmenter:
        def unload_sam2(self):
            return None

    class _FakePipeline:
        def __init__(self, cfg, progress_callback=None):
            self._last_run_rows = [row]
            self.segmenter = _FakeSegmenter()

        def run_streaming(self):
            yield row

        def run(self):
            raise AssertionError("run() must not be called when stream_rows=True")

    monkeypatch.setattr(app, "RadiolarianPipeline", _FakePipeline)
    app._run_job(job_id, upload, {"stream_rows": True, "use_gpu": False})
    entry = app.RESULT_CACHE[job_id]
    assert entry["status"] == "done", entry
    assert [r["panel_id"] for r in entry["result"]] == ["1"]
    app.RESULT_CACHE.pop(job_id, None)


def test_new_config_knobs_are_exposed_on_api_and_cli():
    import inspect

    app = pytest.importorskip("rlpe.api.app")
    from rlpe.cli import build_parser

    opts = app.JobOptions(
        llm_per_panel_batch_size=4,
        image_decode_cache_mb=0,
        od_ocr_zoom=1.5,
    )
    assert opts.llm_per_panel_batch_size == 4
    assert opts.image_decode_cache_mb == 0
    assert opts.od_ocr_zoom == 1.5
    src = inspect.getsource(app._run_job)
    for key in ("llm_per_panel_batch_size", "image_decode_cache_mb", "od_ocr_zoom"):
        assert key in src

    args = build_parser().parse_args(
        [
            "--llm-per-panel-batch-size",
            "4",
            "--image-decode-cache-mb",
            "0",
            "--od-ocr-zoom",
            "1.5",
        ]
    )
    assert args.llm_per_panel_batch_size == 4
    assert args.image_decode_cache_mb == 0
    assert args.od_ocr_zoom == 1.5
