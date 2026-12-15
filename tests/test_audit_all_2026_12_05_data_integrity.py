"""Data-integrity regressions for release resume and JSONL loading."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from rlpe.io import load_jsonl
from rlpe.pipeline import RadiolarianPipeline

ROOT = Path(__file__).resolve().parents[1]


def _load_release():
    spec = importlib.util.spec_from_file_location(
        "audit_run_release_data_integrity", ROOT / "production" / "ops" / "run_release.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(marker: str = "panel-1") -> dict:
    return {
        "paper_id": "paper-1",
        "figure_id": "plate-1",
        "panel_id": marker,
        "species": "Genus species",
        "metadata": {"extraction_method": "llm_first", "emit_band": "auto_accept"},
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"".join(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n" for row in rows)
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_resume(tmp_path: Path):
    mod = _load_release()
    src = tmp_path / "matches.jsonl"
    table = tmp_path / "table.jsonl"
    rel = tmp_path / "release"
    merged = rel / "00_merged.jsonl"
    _write_jsonl(src, [_row("source")])
    _write_jsonl(table, [_row("table")])
    _write_jsonl(merged, [_row("merged")])
    gold = tmp_path / "gold"
    gold.mkdir()
    prep = tmp_path / "prep"
    prep.mkdir()
    old = {
        "status": "running",
        "steps": [],
        "source_sha256": _sha(src),
        "merged_sha256": _sha(merged),
        "table_occ": str(table),
        "table_occ_sha256": _sha(table),
    }
    (rel / "release_manifest.json").write_text(
        json.dumps(old, ensure_ascii=False), encoding="utf-8"
    )
    return mod, src, table, rel, merged, gold, prep, old


def _release_args(
    src: Path,
    table: Path,
    rel: Path,
    gold: Path,
    prep: Path,
    resume_from: str,
) -> list[str]:
    return [
        str(src),
        "--table-occ",
        str(table),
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
        resume_from,
    ]


def _success_runner(calls: list[list[str]]):
    def run(cmd, **kwargs):
        calls.append(cmd)
        if Path(cmd[1]).name == "gbdb_export.py":
            out_dir = Path(cmd[3])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "Occurrences.csv").write_text("occurrence\n", encoding="utf-8")
            (out_dir / "README.md").write_text("release\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    return run


def _failed_runner(calls: list[list[str]]):
    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1)

    return run


def _read_manifest(rel: Path) -> dict:
    return json.loads((rel / "release_manifest.json").read_text(encoding="utf-8"))


def test_resume_success_preserves_validated_hashes(tmp_path):
    mod, src, table, rel, merged, gold, prep, old = _prepare_resume(tmp_path)
    _write_jsonl(rel / "04_band" / "accepted.jsonl", [_row("accepted")])
    calls: list[list[str]] = []

    rc = mod.main(
        _release_args(src, table, rel, gold, prep, "gbdb-export"),
        _success_runner(calls),
    )

    assert rc == 0
    manifest = _read_manifest(rel)
    assert manifest["status"] == "released"
    assert manifest["merged_sha256"] == old["merged_sha256"]
    assert manifest["table_occ_sha256"] == old["table_occ_sha256"]


def test_resume_without_table_flag_preserves_previous_table_audit_link(tmp_path):
    mod, src, table, rel, merged, gold, prep, old = _prepare_resume(tmp_path)
    args = _release_args(src, table, rel, gold, prep, "consensus")
    flag_index = args.index("--table-occ")
    del args[flag_index : flag_index + 2]
    calls: list[list[str]] = []

    rc = mod.main(args, _failed_runner(calls))

    assert rc == 1
    manifest = _read_manifest(rel)
    assert manifest["table_occ"] == old["table_occ"]
    assert manifest["table_occ_sha256"] == old["table_occ_sha256"]


def test_resume_step_failure_preserves_validated_hashes(tmp_path):
    mod, src, table, rel, merged, gold, prep, old = _prepare_resume(tmp_path)
    calls: list[list[str]] = []

    rc = mod.main(
        _release_args(src, table, rel, gold, prep, "consensus"),
        _failed_runner(calls),
    )

    assert rc == 1
    assert calls
    manifest = _read_manifest(rel)
    assert manifest["status"] == "failed"
    assert manifest["merged_sha256"] == old["merged_sha256"]
    assert manifest["table_occ_sha256"] == old["table_occ_sha256"]


@pytest.mark.parametrize("changed", ["merged", "table"])
def test_resume_never_pairs_old_manifest_with_new_hash(tmp_path, changed):
    mod, src, table, rel, merged, gold, prep, old = _prepare_resume(tmp_path)
    changed_path = merged if changed == "merged" else table
    with changed_path.open("ab") as fh:
        fh.write(b" ")
    new_hash = _sha(changed_path)
    assert new_hash != old["merged_sha256" if changed == "merged" else "table_occ_sha256"]
    calls: list[list[str]] = []

    rc = mod.main(
        _release_args(src, table, rel, gold, prep, "consensus"),
        _failed_runner(calls),
    )

    assert rc == 2
    assert calls == []
    manifest = _read_manifest(rel)
    hash_key = "merged_sha256" if changed == "merged" else "table_occ_sha256"
    assert manifest.get(hash_key) != new_hash
    if changed == "table":
        assert manifest["merged_sha256"] == old["merged_sha256"]


def _pipeline_load(path: Path) -> list[dict]:
    pipe = object.__new__(RadiolarianPipeline)
    return pipe._load_prior_rows(path)


@pytest.mark.parametrize(
    ("loader", "logger_name"),
    [(load_jsonl, "rlpe.io"), (_pipeline_load, "rlpe.pipeline")],
)
def test_jsonl_loaders_skip_invalid_utf8_inside_string(tmp_path, caplog, loader, logger_name):
    path = tmp_path / "rows.jsonl"
    good_before = {"paper_id": "good-1", "species": "ok"}
    good_after = {"paper_id": "good-2", "species": "ok"}
    path.write_bytes(
        json.dumps(good_before).encode("utf-8")
        + b"\n"
        + b'{"paper_id":"bad","species":"\xff"}\n'
        + json.dumps(good_after).encode("utf-8")
        + b"\n"
    )

    with caplog.at_level(logging.WARNING, logger=logger_name):
        rows = loader(path)

    assert rows == [good_before, good_after]
    assert "line 2" in caplog.text
    assert "UTF-8" in caplog.text
    assert "byte" in caplog.text
    assert "\ufffd" not in json.dumps(rows, ensure_ascii=False)


@pytest.mark.parametrize(
    ("loader", "logger_name"),
    [(load_jsonl, "rlpe.io"), (_pipeline_load, "rlpe.pipeline")],
)
def test_jsonl_loaders_skip_truncated_utf8_tail(tmp_path, caplog, loader, logger_name):
    path = tmp_path / "rows.jsonl"
    good = {"paper_id": "good", "species": "放射虫"}
    path.write_bytes(
        json.dumps(good, ensure_ascii=False).encode("utf-8")
        + b"\n"
        + b'{"paper_id":"tail","species":"\xe6\x97'
    )

    with caplog.at_level(logging.WARNING, logger=logger_name):
        rows = loader(path)

    assert rows == [good]
    assert "line 2" in caplog.text
    assert "UTF-8" in caplog.text
    assert "byte" in caplog.text
