"""Regression tests for the 2026-12-14 audit, scripts group (P1-1/2/4).

What is pinned here:

* ``scripts/_gold_io.write_gold_jsonl`` must never clobber ``data/gold/*.jsonl``.
  Those files carry hand-corrected expert rows, so a re-run whose dictionary
  drifted writes ``<name>.new`` and exits non-zero, and only
  ``RLPE_GOLD_FORCE=1`` overwrites in place.
* The ``build_gold_*`` builders must be importable without writing anything
  (the ``sys`` import is what makes their module-level ``sys.path.insert``
  work; without it every builder died with NameError at import).
* ``personal_ledger._backup_workbook`` must copy the workbook before an
  in-place save, and must not fail when the workbook does not exist yet.
* ``apply_personal_verdicts.merge_gold`` must refuse a record older than the
  one already in the gold file, and must write atomically.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows():
    return [
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Aaa bbb"},
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "2", "species": "Ccc ddd"},
    ]


# --- scripts/_gold_io.py -----------------------------------------------------


def test_identical_content_is_a_no_op(tmp_path):
    gold_io = _load("gold_io_noop", "scripts/_gold_io.py")
    target = tmp_path / "x.jsonl"
    assert gold_io.write_gold_jsonl(target, _rows()) == 0
    first = target.read_bytes()
    # Re-running the same dictionary must be idempotent, not an overwrite
    # that would drop expert edits made after the first run.
    assert gold_io.write_gold_jsonl(target, _rows()) == 0
    assert target.read_bytes() == first
    assert not (tmp_path / "x.jsonl.new").exists()


def test_drifted_content_writes_new_file_and_refuses(tmp_path, capsys):
    gold_io = _load("gold_io_drift", "scripts/_gold_io.py")
    target = tmp_path / "x.jsonl"
    target.write_text('{"paper_id": "p1", "expert_edit": true}\n', encoding="utf-8")
    before = target.read_text(encoding="utf-8")
    code = gold_io.write_gold_jsonl(target, _rows())
    assert code == 2, "a drifted dictionary must not silently win"
    assert target.read_text(encoding="utf-8") == before, "the expert file is untouched"
    produced = (tmp_path / "x.jsonl.new").read_text(encoding="utf-8")
    assert produced.splitlines() == [json.dumps(r, ensure_ascii=False) for r in _rows()]
    assert "RLPE_GOLD_FORCE=1" in capsys.readouterr().err


def test_force_overwrites_in_place_atomically(tmp_path, monkeypatch):
    gold_io = _load("gold_io_force", "scripts/_gold_io.py")
    target = tmp_path / "x.jsonl"
    target.write_text("stale\n", encoding="utf-8")
    monkeypatch.setenv("RLPE_GOLD_FORCE", "1")
    assert gold_io.write_gold_jsonl(target, _rows()) == 0
    assert target.read_text(encoding="utf-8").count("\n") == 2
    assert not (tmp_path / "x.jsonl.part").exists(), "the temp file must not survive"


def test_builders_import_without_writing_gold():
    # A builder used to run its main() at import time, rewriting data/gold.
    marker = REPO / "data" / "gold" / "beccaro2006.jsonl"
    before = marker.stat().st_mtime_ns if marker.exists() else None
    mod = _load("build_gold_beccaro2006_under_test", "scripts/build_gold_beccaro2006.py")
    assert callable(mod.main)
    assert mod.sys is sys, "the module-level sys.path.insert needs sys imported"
    after = marker.stat().st_mtime_ns if marker.exists() else None
    assert after == before, "importing a builder must not touch data/gold"


# --- production/personal_ledger.py ------------------------------------------


def test_backup_workbook_copies_before_save(tmp_path):
    pl = _load("pl_backup_under_test", "production/personal_ledger.py")
    xlsx = tmp_path / "db.xlsx"
    xlsx.write_bytes(b"PK\x03\x04fake-workbook")
    pl._backup_workbook(xlsx)
    bak = tmp_path / "db.xlsx.bak"
    assert bak.exists() and bak.read_bytes() == xlsx.read_bytes()


def test_backup_workbook_tolerates_missing_file(tmp_path):
    pl = _load("pl_backup_missing_under_test", "production/personal_ledger.py")
    missing = tmp_path / "nope.xlsx"
    pl._backup_workbook(missing)  # must not raise, must not invent a backup
    assert not (tmp_path / "nope.xlsx.bak").exists()


# --- production/apply_personal_verdicts.py ----------------------------------


def test_merge_gold_refuses_an_older_record(tmp_path, capsys):
    mod = _load("apv_merge_under_test", "production/apply_personal_verdicts.py")
    out = tmp_path / "gold" / "personal_verdicts.gold.jsonl"
    newer = {"key": "k1", "updated_at": "2026-12-01T10:00:00", "value": "new"}
    assert mod.merge_gold(out, [newer]) == 1
    older = {"key": "k1", "updated_at": "2026-11-01T10:00:00", "value": "old"}
    assert mod.merge_gold(out, [older]) == 1
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["value"] for r in kept] == ["new"], "replaying an old batch must not revert"
    assert not (out.parent / "personal_verdicts.gold.jsonl.part").exists()
    assert "跳过 1 条" in capsys.readouterr().err


def test_merge_gold_accepts_a_newer_record(tmp_path):
    mod = _load("apv_merge_newer_under_test", "production/apply_personal_verdicts.py")
    out = tmp_path / "gold" / "personal_verdicts.gold.jsonl"
    mod.merge_gold(out, [{"key": "k1", "updated_at": "2026-11-01T10:00:00", "value": "old"}])
    mod.merge_gold(out, [{"key": "k1", "updated_at": "2026-12-01T10:00:00", "value": "new"}])
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["value"] for r in kept] == ["new"]


def test_merge_gold_keeps_records_without_timestamps(tmp_path):
    mod = _load("apv_merge_nots_under_test", "production/apply_personal_verdicts.py")
    out = tmp_path / "gold" / "personal_verdicts.gold.jsonl"
    mod.merge_gold(out, [{"key": "k1", "value": "old"}])
    mod.merge_gold(out, [{"key": "k1", "value": "new"}])
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["value"] for r in kept] == ["new"], "no timestamps means no ordering guard"
