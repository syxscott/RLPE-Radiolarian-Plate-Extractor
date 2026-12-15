"""Regression tests for the 2026-12-05 production release audit.

These tests intentionally use real temporary files and the real production
entry points.  They do not read or modify the operator's t.xlsx workbook.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import openpyxl
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _release_row(marker: str = "current") -> dict:
    return {
        "paper_id": "paper-1",
        "figure_id": "plate-1",
        "panel_id": marker,
        "species": "Genus species",
        "metadata": {"extraction_method": "llm_first"},
    }


def _release_args(src: Path, rel: Path, gold: Path, prep: Path) -> list[str]:
    return [
        str(src),
        "--policy",
        "strict",
        "--profile-b",
        "B",
        "--prep-dir",
        str(prep),
        "--out-dir",
        str(rel),
        "--gold-manual",
        str(gold),
        "--allow-engine-mix",
        "--resume-from",
        "consensus",
    ]


def _resume_runner(calls: list[list[str]]):
    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    return run


def test_duplicate_move_to_is_deduped_without_moving_next_row(tmp_path):
    mod = _load("audit_personal_ledger", "production/personal/personal_ledger.py")
    book_path = tmp_path / "review.xlsx"
    wb = openpyxl.Workbook()
    source = wb.active
    source.title = "Source"
    target = wb.create_sheet("Target")
    for ws in (source, target):
        for col, header in enumerate(mod.HDRS, start=1):
            ws.cell(row=1, column=col, value=header)

    key_a = mod.row_key("paper-1", "plate-1", "a")
    key_b = mod.row_key("paper-1", "plate-1", "b")
    source.cell(row=2, column=mod.COL_NOTE + 1, value=f"ID:paper-1; {key_a}")
    source.cell(row=3, column=mod.COL_NOTE + 1, value=f"ID:paper-1; {key_b}")
    wb.save(book_path)

    verdict = {"figure": "plate-1", "panel": "a", "move_to": "Target"}
    doc = tmp_path / "verdicts.json"
    doc.write_text(
        json.dumps({"paper": "paper-1", "verdicts": [verdict, dict(verdict)]}),
        encoding="utf-8",
    )

    result = mod.apply_docs(book_path, [doc], tmp_path / "ledger.csv")
    after = openpyxl.load_workbook(book_path)

    assert result["counts"]["moved"] == 1
    assert after["Source"].max_row == 2
    assert key_b in after["Source"].cell(row=2, column=mod.COL_NOTE + 1).value
    assert after["Target"].max_row == 2
    assert key_a in after["Target"].cell(row=2, column=mod.COL_NOTE + 1).value


def test_consensus_rejects_output_equal_to_source(tmp_path, monkeypatch):
    mod = _load("audit_run_consensus_same_path", "production/llm/run_consensus.py")
    src = tmp_path / "matches.jsonl"
    src.write_text(json.dumps({"paper_id": "p", "metadata": {}}) + "\n", encoding="utf-8")
    original = src.read_bytes()
    monkeypatch.setattr(mod, "_backend_from_profile", lambda _profile: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_consensus.py",
            str(src),
            "--profile-b",
            "B",
            "--select",
            "all",
            "--out",
            str(src),
        ],
    )

    assert mod.main() != 0
    assert src.read_bytes() == original


def test_consensus_atomic_output_survives_midstream_parse_failure(tmp_path, monkeypatch):
    mod = _load("audit_run_consensus_atomic", "production/llm/run_consensus.py")
    src = tmp_path / "matches.jsonl"
    src.write_text(
        json.dumps({"paper_id": "p", "metadata": {}}) + "\n{broken json\n",
        encoding="utf-8",
    )
    out = tmp_path / "consensus.jsonl"
    out.write_text("previous-good-output\n", encoding="utf-8")
    monkeypatch.setattr(mod, "_backend_from_profile", lambda _profile: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_consensus.py",
            str(src),
            "--profile-b",
            "B",
            "--select",
            "all",
            "--out",
            str(out),
        ],
    )

    with pytest.raises(json.JSONDecodeError):
        mod.main()
    assert out.read_text(encoding="utf-8") == "previous-good-output\n"


def _prepare_release_resume(tmp_path: Path, source_text: str, merged_text: str):
    mod = _load("audit_run_release_resume", "production/ops/run_release.py")
    src = tmp_path / "matches.jsonl"
    merged = tmp_path / "rel" / "00_merged.jsonl"
    src.write_text(source_text, encoding="utf-8")
    merged.parent.mkdir(parents=True, exist_ok=True)
    merged.write_text(merged_text, encoding="utf-8")
    gold = tmp_path / "gold"
    gold.mkdir()
    prep = tmp_path / "prep"
    prep.mkdir()
    return mod, src, merged, gold, prep


def _write_manifest(rel: Path, **fields) -> None:
    manifest = {"status": "running", "steps": []}
    manifest.update(fields)
    (rel / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def test_resume_rejects_source_hash_mismatch(tmp_path):
    source = json.dumps(_release_row("new")) + "\n"
    merged = json.dumps(_release_row("old")) + "\n"
    mod, src, merged_path, gold, prep = _prepare_release_resume(tmp_path, source, merged)
    _write_manifest(
        merged_path.parent,
        source_sha256="0" * 64,
        merged_sha256=_sha(merged_path),
    )
    calls: list[list[str]] = []

    rc = mod.main(_release_args(src, merged_path.parent, gold, prep), _resume_runner(calls))

    assert rc == 2
    assert calls == []


def test_resume_rejects_merged_hash_mismatch(tmp_path):
    source = json.dumps(_release_row()) + "\n"
    mod, src, merged_path, gold, prep = _prepare_release_resume(tmp_path, source, source)
    _write_manifest(
        merged_path.parent,
        source_sha256=_sha(src),
        merged_sha256="1" * 64,
    )
    calls: list[list[str]] = []

    rc = mod.main(_release_args(src, merged_path.parent, gold, prep), _resume_runner(calls))

    assert rc == 2
    assert calls == []


def test_resume_rejects_table_hash_mismatch(tmp_path):
    source = json.dumps(_release_row()) + "\n"
    mod, src, merged_path, gold, prep = _prepare_release_resume(tmp_path, source, source)
    table = tmp_path / "table.jsonl"
    _write_jsonl(table, [_release_row("table")])
    _write_manifest(
        merged_path.parent,
        source_sha256=_sha(src),
        table_occ_sha256="2" * 64,
        merged_sha256=_sha(merged_path),
    )
    calls: list[list[str]] = []
    args = _release_args(src, merged_path.parent, gold, prep)
    args[1:1] = ["--table-occ", str(table)]

    rc = mod.main(args, _resume_runner(calls))

    assert rc == 2
    assert calls == []


def test_resume_rechecks_bad_source_lines(tmp_path):
    source = json.dumps(_release_row()) + "\n{broken json\n"
    mod, src, merged_path, gold, prep = _prepare_release_resume(
        tmp_path, source, json.dumps(_release_row()) + "\n"
    )
    _write_manifest(
        merged_path.parent,
        source_sha256=_sha(src),
        merged_sha256=_sha(merged_path),
    )
    calls: list[list[str]] = []

    rc = mod.main(_release_args(src, merged_path.parent, gold, prep), _resume_runner(calls))

    assert rc == 2
    assert calls == []


def test_quality_tiers_never_mark_hard_rejected_species_trusted(tmp_path, monkeypatch):
    mod = _load("audit_apply_quality_tiers", "production/dataset/apply_quality_tiers.py")
    vocab = tmp_path / "vocab.json"
    vocab.write_text("{}", encoding="utf-8")
    src = tmp_path / "matches.jsonl"
    out = tmp_path / "tiered.jsonl"
    _write_jsonl(
        src,
        [
            {
                "paper_id": "p",
                "species": "https://bad.example/species",
                "metadata": {"extraction_method": "llm_first", "needs_review": False},
            }
        ],
    )
    monkeypatch.setattr(mod, "VOCAB_PATH", vocab)
    monkeypatch.setattr(mod, "SRC", src)
    monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(mod, "GENUS_LL", tmp_path / "missing-genus.json")
    monkeypatch.setattr(mod, "ROW_LL", tmp_path / "missing-row.json")
    monkeypatch.setattr(mod, "T2C_LL", tmp_path / "missing-t2c.json")

    mod.main()

    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["metadata"]["review_tier"] == "excluded"
    assert row["metadata"]["species_tier"] == "rejected"


def test_gbdb_export_empty_input_fails_without_creating_package(tmp_path):
    mod = _load("audit_gbdb_export_empty", "production/gbdb_prep/gbdb_export.py")
    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "mapping_final.json").write_text(json.dumps({"mapping": {}}), encoding="utf-8")
    src = tmp_path / "empty.jsonl"
    src.write_text("", encoding="utf-8")
    out = tmp_path / "package"

    rc = mod.main([str(src), str(out), "--prep-dir", str(prep)])

    assert rc != 0
    assert not out.exists()


def test_stage_export_counts_bad_line_in_conservation_and_fails(tmp_path, monkeypatch):
    mod = _load("audit_export_stage_format", "production/export/export_stage_format.py")
    src = tmp_path / "matches.jsonl"
    src.write_text("{broken json\n", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", src)
    monkeypatch.setattr(mod, "OUT", tmp_path / "book.xlsx")
    monkeypatch.setattr(mod, "BAND", "all")
    stats = Counter()
    stage_src = Counter()
    papers = {}

    rows = mod.collect_rows({}, {}, papers, stats, stage_src)

    assert stats["rows_total"] == 1
    assert stats["parse_error"] == 1
    assert mod.write_workbook(rows, papers, stats, stage_src, {}) is False


def test_verify_matches_bad_lines_return_nonzero(tmp_path, monkeypatch):
    mod = _load("audit_verify_matches", "production/dataset/verify_matches.py")
    src = tmp_path / "matches.jsonl"
    src.write_text(
        json.dumps({"paper_id": "p", "metadata": {}}) + "\n{broken json\n",
        encoding="utf-8",
    )
    out = tmp_path / "verified.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_matches.py", str(src), "--policy", "annotate", "--out", str(out)],
    )

    assert mod.main() != 0
    summary = json.loads(Path(str(out) + ".summary.json").read_text(encoding="utf-8"))
    assert summary["bad_lines"] == 1
