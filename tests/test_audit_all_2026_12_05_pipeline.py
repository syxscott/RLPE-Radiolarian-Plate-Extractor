"""Regression tests for the 2026-12-05 batch/CLI audit fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest import mock

import pytest

from rlpe.cli import UserError, _validate_args, build_parser, main
from rlpe.config import PipelineConfig
from rlpe.config_io import save_config
from rlpe.pipeline import RadiolarianPipeline
from rlpe.utils import _exclusive_file_lock, stable_id, write_jsonl


def _bare_pipe(
    tmp_path: Path, *, resume: bool = False, isolation: str = "inprocess"
) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = PipelineConfig(
        pdf_dir=tmp_path / "pdfs",
        work_dir=tmp_path / "work",
        num_workers=1,
        extra={"resume": resume, "batch_isolation": isolation},
    )
    pipe._cancel_event = None
    pipe._emit_progress = lambda *args, **kwargs: None
    return pipe


def test_resume_all_checkpointed_preserves_prior_rows(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = _bare_pipe(tmp_path, resume=True)
    prior = [{"paper_id": stable_id(pdf), "figure_id": "f1", "species": "Genus species"}]
    manifest = pipe.config.manifests_dir() / "matches.jsonl"
    write_jsonl(manifest, prior)
    marker = pipe.config.work_dir / "_checkpoints" / f"{stable_id(pdf)}.done"
    marker.parent.mkdir(parents=True)
    marker.write_text("done", encoding="utf-8")

    merged = []

    def merge(path, rows):
        merged.append((path, rows))
        return prior

    monkeypatch.setattr(pipe, "_merge_resume_rows", merge)
    monkeypatch.setattr("rlpe.pipeline.write_jsonl", lambda path, rows: None)
    monkeypatch.setattr(RadiolarianPipeline, "_write_job_meta", lambda self, *a, **k: None)

    rows = pipe.run()
    assert merged, "all-checkpoint resume must still merge prior rows"
    assert rows == prior


def test_failed_ingestion_stub_does_not_get_done_marker(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(
        PipelineConfig(pdf_dir=pdf_dir, work_dir=tmp_path / "work", num_workers=1)
    )
    stub = [
        {
            "paper_id": stable_id(pdf),
            "figure_id": "_ingestion_grobid_failed",
            "panel_id": None,
            "species": None,
            "metadata": {"ingestion_warning": True, "ingestion_error": "boom"},
        }
    ]
    monkeypatch.setattr(pipe, "_process_one_pdf_grobid", lambda paper_id, path: stub)

    pipe._process_one_pdf(pdf)
    marker = pipe.config.work_dir / "_checkpoints" / f"{stable_id(pdf)}.done"
    assert not marker.exists(), "failed ingestion must remain retryable on --resume"


def test_explicit_corrupt_config_returns_usage_error(tmp_path, monkeypatch, capsys):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper.pdf").write_bytes(b"%PDF-1.4 stub")
    corrupt = tmp_path / "config.json"
    corrupt.write_text("{broken", encoding="utf-8")

    class FakePipeline:
        def __init__(self, config):
            self.config = config

        def run(self):
            return []

    monkeypatch.setattr("rlpe.cli.RadiolarianPipeline", FakePipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rlpe",
            "--config",
            str(corrupt),
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
        ],
    )
    assert main() == 2
    assert "could not be loaded" in capsys.readouterr().err


def test_cli_returns_one_when_every_paper_fails(tmp_path, monkeypatch, capsys):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper.pdf").write_bytes(b"%PDF-1.4 stub")
    cfg_path = tmp_path / "config.json"
    save_config(PipelineConfig(pdf_dir=pdf_dir, work_dir=tmp_path / "work"), cfg_path)

    class FakePipeline:
        _is_stub_row = staticmethod(RadiolarianPipeline._is_stub_row)

        def __init__(self, config):
            self.config = config

        def run(self):
            return [
                {
                    "paper_id": "p1",
                    "figure_id": "_ingestion_grobid_failed",
                    "species": None,
                    "metadata": {"ingestion_warning": True},
                }
            ]

    monkeypatch.setattr("rlpe.cli.RadiolarianPipeline", FakePipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rlpe",
            "--config",
            str(cfg_path),
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
        ],
    )
    assert main() == 1
    assert "failed" in capsys.readouterr().err.lower()


def test_worker_config_with_secrets_is_removed_after_run(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper.pdf").write_bytes(b"%PDF-1.4 stub")
    pipe = _bare_pipe(tmp_path, isolation="subprocess")
    pipe.config.extra["llm_api_key"] = "sk-test-secret"
    seen = []

    def fake_subprocess(pdf, config_path, **kwargs):
        seen.append((config_path, config_path.exists()))
        return []

    monkeypatch.setattr(pipe, "_process_one_pdf_in_subprocess", fake_subprocess)
    monkeypatch.setattr("rlpe.pipeline.write_jsonl", lambda path, rows: None)
    monkeypatch.setattr(RadiolarianPipeline, "_write_job_meta", lambda self, *a, **k: None)

    pipe.run()
    assert len(seen) == 1 and seen[0][1] is True
    config_path = seen[0][0]
    assert config_path.parent != pipe.config.work_dir / "manifests"
    assert not config_path.exists()


def test_config_top_level_fields_are_applied(tmp_path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper.pdf").write_bytes(b"%PDF-1.4 stub")
    cfg_path = tmp_path / "config.json"
    save_config(
        PipelineConfig(
            pdf_dir=pdf_dir,
            work_dir=tmp_path / "work",
            num_workers=16,
            grobid_url="http://grobid.example:8070",
            use_gpu=False,
            ocr_backend="easyocr",
        ),
        cfg_path,
    )
    args = build_parser().parse_args(
        [
            "--config",
            str(cfg_path),
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--dry-run",
        ]
    )
    from rlpe.cli import _prepare_run

    assert _prepare_run(args) == 0
    assert args.num_workers == 16
    assert args.grobid_url == "http://grobid.example:8070"
    assert args.use_gpu is False
    assert args.ocr_backend == "easyocr"


def test_config_paths_expand_user(tmp_path, monkeypatch):
    # Audit 2026-12-07 (CI matrix): only USERPROFILE was patched, which is
    # the Windows home variable — on Linux/macOS ``Path.expanduser`` reads
    # HOME, so the expansion used the real home directory and the test
    # failed on ubuntu-latest / macos-latest. Patch both.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "papers").mkdir()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"pdf_dir": "~/papers", "work_dir": "~/work"}), encoding="utf-8")
    from rlpe.config_io import load_config

    cfg = load_config(cfg_path)
    assert cfg.pdf_dir == tmp_path / "papers"
    assert cfg.work_dir == tmp_path / "work"


def test_missing_required_paths_are_usage_errors():
    args = build_parser().parse_args([])
    with pytest.raises(UserError):
        _validate_args(args)


def test_append_failure_does_not_write_done_marker(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = RadiolarianPipeline(PipelineConfig(pdf_dir=pdf_dir, work_dir=tmp_path / "work"))
    rows = [{"paper_id": stable_id(pdf), "figure_id": "f1", "species": "Genus species"}]
    monkeypatch.setattr(pipe, "_process_one_pdf_grobid", lambda paper_id, path: rows)
    monkeypatch.setattr(
        "rlpe.pipeline._append_jsonl",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    pipe._process_one_pdf(pdf)
    marker = pipe.config.work_dir / "_checkpoints" / f"{stable_id(pdf)}.done"
    assert not marker.exists()


def test_cancel_does_not_replace_manifest_while_workers_may_write(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper.pdf").write_bytes(b"%PDF-1.4 stub")
    pipe = _bare_pipe(tmp_path)
    pipe._cancel_event = threading.Event()
    writes = []

    def fake_process(pdf):
        pipe._cancel_event.set()
        return [{"paper_id": "p1", "figure_id": "f1", "species": "Genus species"}]

    monkeypatch.setattr(pipe, "_process_one_pdf", fake_process)
    monkeypatch.setattr("rlpe.pipeline.write_jsonl", lambda path, rows: writes.append((path, rows)))
    monkeypatch.setattr(RadiolarianPipeline, "_write_job_meta", lambda self, *a, **k: None)
    # 2026-12-20: the 2026-12-14 P1-1 contract writes the aggregate when
    # in-flight writers drain within the grace period; this test pins the
    # OTHER branch — writers still busy at the deadline -> no aggregate
    # write, the per-paper journal is the durable handoff.
    monkeypatch.setattr("rlpe.pipeline._drain_pool_writers", lambda *a, **k: False)

    rows = pipe.run()
    assert rows
    assert writes == [], "cancelled run must leave the journal for a later resume merge"


def test_load_prior_rows_skips_truncated_utf8(tmp_path):
    pipe = _bare_pipe(tmp_path)
    path = tmp_path / "matches.jsonl"
    good = (
        json.dumps({"paper_id": "good", "species": "放射虫"}, ensure_ascii=False).encode("utf-8")
        + b"\n"
    )
    path.write_bytes(good + b'{"paper_id":"bad","species":"\xe6\x97')
    assert pipe._load_prior_rows(path) == [{"paper_id": "good", "species": "放射虫"}]


def test_posix_sigsegv_worker_is_retried(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf = pdf_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stub")
    pipe = _bare_pipe(tmp_path)
    expected = [{"paper_id": "p1", "figure_id": "f1"}]
    calls = []

    class Done:
        def __init__(self, code):
            self.returncode = code
            self.stderr = ""
            self.stdout = ""

    def fake_run(cmd, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return Done(-11)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(expected), encoding="utf-8")
        return Done(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("rlpe.pipeline._run_worker_process", fake_run)
    assert pipe._process_one_pdf_in_subprocess(pdf, tmp_path / "cfg.json") == expected
    assert len(calls) == 2


def test_batch_spawn_stagger_rejects_nonfinite_values():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--batch-spawn-stagger-sec", "inf"])
    assert exc.value.code == 2


def test_worker_timeout_kills_process_group(tmp_path, monkeypatch):
    from rlpe.pipeline import _run_worker_process

    calls = []

    class Proc:
        pid = 4321

        def communicate(self, timeout):
            raise subprocess.TimeoutExpired(["worker"], timeout)

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Proc())
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "killpg", lambda pid, sig: calls.append((pid, sig)), raising=False)
    with pytest.raises(subprocess.TimeoutExpired):
        _run_worker_process(["worker"], timeout=1)
    assert calls == [(4321, 9)]


def test_posix_lock_retries_until_deadline(tmp_path, monkeypatch):
    lock_path = tmp_path / "matches.jsonl.lock"
    flock_calls = []

    class FakeFile:
        def fileno(self):
            return 99

        def seek(self, *args):
            return None

        def close(self):
            return None

    fake_fcntl = mock.Mock()

    def fake_flock(fd, op):
        flock_calls.append(op)
        if len(flock_calls) == 1:
            raise OSError("busy")

    fake_fcntl.flock = fake_flock
    fake_fcntl.LOCK_EX = 2
    fake_fcntl.LOCK_NB = 4
    fake_fcntl.LOCK_UN = 8
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: FakeFile())
    monkeypatch.setattr("rlpe.utils.time.sleep", lambda _seconds: None)
    times = iter([0.0, 0.0, 0.0, 1.0])
    monkeypatch.setattr("rlpe.utils.time.monotonic", lambda: next(times, 1.0))

    with _exclusive_file_lock(lock_path, timeout=1.0):
        pass
    assert len(flock_calls) >= 3
