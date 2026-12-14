"""Regression tests for the 2026-12-14 storage-footprint pass.

What is pinned here:

* ``_run_rescue_ocr_batch`` must remove both scratch files on EVERY exit
  path. The timeout branch used to ``return`` before the unlink loop, so
  every rescue-OCR timeout left ``.rescue_ocr_tasks.json`` +
  ``.rescue_ocr_results.json`` behind in ``<output_dir>/od_output``, a
  directory nothing ever prunes.
* ``gold_eval_anchored._preds_out_path`` must be side-effect free. It used
  to ``mkdir`` the temp directory just for being asked, so a run that
  raised before the dump (or a test asserting uniqueness) left an empty
  ``<tempdir>/gold_eval_v4_*`` behind forever (11 on the dev box).
* ``rlpe.file_store`` must keep one blob per distinct content, give each
  job a hard link, and never delete a blob another job still links to.
* The API must not turn the per-figure debug dump on for every upload.
  ``config.py`` documents that dump as ~9000 files / ~117 GB on a 5-paper
  200-page run; the API hardcoded ``save_intermediate=True`` and
  ``JobOptions`` had no field, so it could not be turned off.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _jobs():
    return [{"page_index": 1, "mode": "full"}]


# --- rescue-OCR scratch cleanup --------------------------------------------


def test_rescue_ocr_timeout_removes_scratch_files(tmp_path, monkeypatch):
    """A timed-out worker used to leak both scratch files into the output."""
    from rlpe.opendataloader_extractor import _run_rescue_ocr_batch

    def _timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="rlpe.opendataloader_extractor", timeout=1)

    monkeypatch.setattr(subprocess, "run", _timeout)
    out = _run_rescue_ocr_batch(tmp_path / "paper.pdf", _jobs(), "en", tmp_path)
    assert out == [None], "a timeout must degrade to all-None, not raise"
    assert not (tmp_path / ".rescue_ocr_tasks.json").exists()
    assert not (tmp_path / ".rescue_ocr_results.json").exists()


def test_rescue_ocr_start_failure_removes_scratch_files(tmp_path, monkeypatch):
    """A worker that cannot start must not leave the tasks file behind."""
    from rlpe.opendataloader_extractor import _run_rescue_ocr_batch

    def _cannot_start(*_a, **_kw):
        raise OSError("no such interpreter")

    monkeypatch.setattr(subprocess, "run", _cannot_start)
    out = _run_rescue_ocr_batch(tmp_path / "paper.pdf", _jobs(), "en", tmp_path)
    assert out == [None]
    assert not (tmp_path / ".rescue_ocr_tasks.json").exists()
    assert not (tmp_path / ".rescue_ocr_results.json").exists()


def test_rescue_ocr_success_removes_scratch_files(tmp_path, monkeypatch):
    """The happy path keeps its behaviour and still cleans up."""
    from rlpe.opendataloader_extractor import _run_rescue_ocr_batch

    def _ok(cmd, **_kw):
        Path(cmd[5]).write_text(json.dumps({"texts": ["recovered"]}), encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok)
    out = _run_rescue_ocr_batch(tmp_path / "paper.pdf", _jobs(), "en", tmp_path)
    assert out == ["recovered"]
    assert not (tmp_path / ".rescue_ocr_tasks.json").exists()
    assert not (tmp_path / ".rescue_ocr_results.json").exists()


# --- gold_eval temp-directory hygiene --------------------------------------


def test_preds_out_path_creates_no_directory(monkeypatch, tmp_path):
    """Asking for the path must not touch the filesystem."""
    mod = _load("gea_preds_side_effect_free", "scripts/gold_eval_anchored.py")
    monkeypatch.setattr(mod.tempfile, "gettempdir", lambda: str(tmp_path))
    first = mod._preds_out_path(None)
    second = mod._preds_out_path(None)
    assert first != second, "a fixed name would clobber concurrent runs"
    assert first.name == "preds.jsonl" and second.name == "preds.jsonl"
    assert list(tmp_path.iterdir()) == [], "the helper must not create the directory"


def test_purge_stale_preds_dirs_keeps_fresh_ones(monkeypatch, tmp_path):
    """Only old leftovers of our own prefix are swept."""
    mod = _load("gea_preds_sweep", "scripts/gold_eval_anchored.py")
    monkeypatch.setattr(mod.tempfile, "gettempdir", lambda: str(tmp_path))
    stale = tmp_path / "gold_eval_v4_stale"
    fresh = tmp_path / "gold_eval_v4_fresh"
    unrelated = tmp_path / "someone_else_data"
    for d in (stale, fresh, unrelated):
        d.mkdir()
    old = time.time() - 30 * 86400
    os.utime(stale, (old, old))
    os.utime(unrelated, (old, old))
    removed = mod._purge_stale_preds_dirs(max_age_sec=7 * 86400)
    assert removed == 1
    assert not stale.exists()
    assert fresh.exists(), "a directory from the current run must survive"
    assert unrelated.exists(), "the sweep must only touch our own prefix"


# --- content-addressed PDF store -------------------------------------------


def test_adopt_stores_one_blob_for_identical_content(tmp_path):
    from rlpe import file_store

    root = tmp_path / "blobs"
    payload = b"%PDF-1.7 identical paper"
    first = tmp_path / "a.pdf"
    second = tmp_path / "b.pdf"
    first.write_bytes(payload)
    second.write_bytes(payload)
    blob_a, digest_a = file_store.adopt(first, root)
    blob_b, digest_b = file_store.adopt(second, root)
    assert digest_a == digest_b
    assert blob_a == blob_b
    assert blob_a.read_bytes() == payload
    assert not first.exists() and not second.exists(), "upload copies must be consumed"
    assert len(list(root.rglob("*.pdf"))) == 1


def test_adopt_keeps_distinct_content_separate(tmp_path):
    from rlpe import file_store

    root = tmp_path / "blobs"
    one = tmp_path / "one.pdf"
    two = tmp_path / "two.pdf"
    one.write_bytes(b"%PDF one")
    two.write_bytes(b"%PDF two")
    blob_one, digest_one = file_store.adopt(one, root)
    blob_two, digest_two = file_store.adopt(two, root)
    assert digest_one != digest_two
    assert blob_one != blob_two
    assert len(list(root.rglob("*.pdf"))) == 2


def test_hard_link_survives_blob_removal(tmp_path):
    """The safety property dedup rests on: a job keeps its own bytes."""
    from rlpe import file_store

    payload = b"%PDF-1.7 job owns its bytes"
    blob = tmp_path / "blob.pdf"
    blob.write_bytes(payload)
    dest = tmp_path / "job" / "pdfs" / "paper.pdf"
    mode = file_store.link_or_copy(blob, dest)
    if mode != "link":
        pytest.skip("volume does not support hard links; dedup degrades to copy")
    blob.unlink()
    assert dest.read_bytes() == payload, "removing the blob must not touch the job copy"


def test_sweep_keeps_referenced_blob_and_removes_orphan(tmp_path):
    from rlpe import file_store

    root = tmp_path / "blobs"
    referenced = tmp_path / "referenced.pdf"
    orphan = tmp_path / "orphan.pdf"
    referenced.write_bytes(b"%PDF referenced")
    orphan.write_bytes(b"%PDF orphan")
    blob_ref, _ = file_store.adopt(referenced, root)
    file_store.adopt(orphan, root)
    job_dest = tmp_path / "job" / "referenced.pdf"
    if file_store.link_or_copy(blob_ref, job_dest) != "link":
        pytest.skip("volume does not support hard links; sweep cannot be exercised")

    removed, freed = file_store.sweep_unreferenced(root, min_age_sec=0)

    assert removed == 1, "only the orphan may go"
    assert freed > 0
    assert blob_ref.exists(), "a blob a job still links to must never be deleted"
    assert job_dest.read_bytes() == b"%PDF referenced"


# --- API debug-dump default ------------------------------------------------


def test_api_does_not_hardcode_save_intermediate_true():
    src = (REPO / "src/rlpe/api/app.py").read_text(encoding="utf-8")
    assert '"save_intermediate": True' not in src
    assert 'bool(options.get("save_intermediate", False))' in src


def test_job_options_carries_save_intermediate():
    """Without the field, pydantic drops the key and opt-in cannot work."""
    from rlpe.api.app import JobOptions

    assert JobOptions().model_dump(exclude_none=True).get("save_intermediate") is None
    dumped = JobOptions(save_intermediate=True).model_dump(exclude_none=True)
    assert dumped["save_intermediate"] is True


# --- the API upload wiring, end to end -------------------------------------
#
# ``_store_uploaded_pdf`` is the exact function ``_run_job`` calls, so these
# three cases pin the wiring itself rather than ``file_store`` in isolation:
# deduplication really happens, a volume without hard links still yields a
# usable PDF, and a copy that failed midway is rebuilt instead of kept.


def test_api_store_upload_dedups_two_identical_uploads(tmp_path, monkeypatch):
    import rlpe.api.app as api

    monkeypatch.setattr(api, "PDF_BLOB_DIR", tmp_path / "blobs")
    payload = b"%PDF-1.7 the same paper uploaded twice"
    jobs = []
    for i in range(2):
        upload = tmp_path / f"upload_{i}.pdf"
        upload.write_bytes(payload)
        dest = tmp_path / "service_work" / f"job{i}" / "pdfs" / "paper.pdf"
        dest.parent.mkdir(parents=True)
        api._store_uploaded_pdf(upload, dest, f"job{i}")
        assert not upload.exists(), "the upload copy must be consumed"
        jobs.append(dest)

    blobs = list((tmp_path / "blobs").rglob("*.pdf"))
    assert len(blobs) == 1, "identical content must be stored exactly once"
    assert jobs[0].read_bytes() == payload
    assert jobs[1].read_bytes() == payload
    if os.stat(jobs[0]).st_nlink < 2:
        pytest.skip("volume does not support hard links; dedup degrades to copy")
    assert os.stat(jobs[0]).st_ino == os.stat(jobs[1]).st_ino, (
        "both jobs must reference one physical file"
    )


def test_api_store_upload_degrades_when_hardlink_unavailable(tmp_path, monkeypatch):
    import rlpe.api.app as api

    monkeypatch.setattr(api, "PDF_BLOB_DIR", tmp_path / "blobs")

    def _no_link(*_a, **_kw):
        raise OSError("hard links not supported on this volume")

    monkeypatch.setattr(os, "link", _no_link)
    payload = b"%PDF-1.7 copy fallback"
    upload = tmp_path / "u.pdf"
    upload.write_bytes(payload)
    dest = tmp_path / "job" / "pdfs" / "paper.pdf"
    dest.parent.mkdir(parents=True)

    api._store_uploaded_pdf(upload, dest, "jobX")

    assert not upload.exists()
    assert dest.read_bytes() == payload, "the job must still get a usable PDF"
    assert len(list((tmp_path / "blobs").rglob("*.pdf"))) == 1


def test_api_store_upload_rebuilds_a_truncated_copy(tmp_path, monkeypatch):
    """A copy that dies midway leaves a short file; it must be rewritten."""
    import rlpe.api.app as api

    monkeypatch.setattr(api, "PDF_BLOB_DIR", tmp_path / "blobs")
    payload = b"%PDF-1.7 must not stay truncated"
    upload = tmp_path / "u.pdf"
    upload.write_bytes(payload)
    dest = tmp_path / "job" / "pdfs" / "paper.pdf"
    dest.parent.mkdir(parents=True)

    def _half_copy(_blob, dest_path):
        Path(dest_path).write_bytes(b"%PDF")
        raise OSError("copy failed midway")

    monkeypatch.setattr(api.file_store, "link_or_copy", _half_copy)
    api._store_uploaded_pdf(upload, dest, "jobY")

    assert dest.read_bytes() == payload, "the truncated leftover must be rebuilt"
