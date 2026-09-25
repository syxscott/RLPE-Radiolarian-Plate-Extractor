"""2026-09-26 production-export audit fixes (P0 layer).

- export_common.load_journal_rows: paper-block keep-last over the
  append-only matches.jsonl journal (crash retry / resume rounds append
  a paper's full row block a second time).
- export_common.bbox_xyxy: pipeline stores [x, y, w, h]; the CSV must
  expose corner coordinates (x2 = x + w).
- export_common.is_stub_row / needs_review_flag.
- RadiolarianPipeline._merge_resume_rows: journal-only papers carry
  their full last block (the old per-LINE keep-last collapsed them to
  one row).
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

PROD_DIR = Path(__file__).resolve().parents[1] / "production"


def _load_export_common():
    """Load production/export_common.py without touching sys.path.

    (A global sys.path.insert here changed import resolution for every
    test file collected after this one and crashed pytest's capture in
    some file combinations on Windows.)
    """
    spec = importlib.util.spec_from_file_location("export_common", PROD_DIR / "export_common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


export_common = _load_export_common()
bbox_xyxy = export_common.bbox_xyxy
is_stub_row = export_common.is_stub_row
load_journal_rows = export_common.load_journal_rows
needs_review_flag = export_common.needs_review_flag


def _row(
    pid,
    fig="od_plate_x_pl01",
    panel="1a",
    species="Archaeodictyomitra sp.",
    label="1a",
    bbox=None,
    panel_path="/tmp/p.png",
):
    return {
        "paper_id": pid,
        "figure_id": fig,
        "panel_id": panel,
        "species": species,
        "label_text": label,
        "bbox": bbox if bbox is not None else [10, 20, 30, 40],
        "panel_path": panel_path,
    }


def _write_journal(path, rows):
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _stub_row(pid, fig="_ingestion_zero_rows", source="zero_rows"):
    return {
        "paper_id": pid,
        "figure_id": fig,
        "panel_id": None,
        "species": None,
        "label_text": "",
        "bbox": None,
        "panel_path": "",
        "metadata": {
            "ingestion_warning": True,
            "ingestion_error": "boom",
            "extraction_source": source,
        },
        "paper_metadata": None,
    }


class TestLoadJournalRows:
    def test_replayed_paper_keeps_last_block(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        # paper A processed twice (interleaved with B); the second A
        # block is the authoritative one (different species, as a
        # re-extraction would produce).
        rows = [
            _row("A", species="Oldia stulosa"),
            _row("B"),
            _row("A", species="Novia stulosa"),
        ]
        _write_journal(src, rows)
        out, stubs, stats = load_journal_rows(src)
        sp = [r["species"] for r in out if r["paper_id"] == "A"]
        assert sp == ["Novia stulosa"]
        assert stats["replay_rows_dropped"] == 1  # the old A block
        assert stubs == []

    def test_back_to_back_double_append_deduped(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        # identical block appended twice with no interleaving paper —
        # one contiguous run, exact-key duplicates dropped
        blk = [_row("A", panel="1a"), _row("A", panel="2b")]
        _write_journal(src, blk + blk)
        out, stubs, stats = load_journal_rows(src)
        assert len(out) == 2
        assert stats["replay_rows_dropped"] == 2

    def test_stub_rerun_does_not_erase_real_block(self, tmp_path):
        # crash on the 2nd attempt appended a stub-only block; the
        # paper's real rows from attempt 1 must survive
        src = tmp_path / "matches.jsonl"
        rows = [_row("A", panel="1a"), _row("A", panel="2b"), _stub_row("A")]
        _write_journal(src, rows)
        out, stubs, _ = load_journal_rows(src)
        assert [r["panel_id"] for r in out] == ["1a", "2b"]
        assert stubs == []

    def test_stub_only_paper_routes_to_failure_list(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        _write_journal(src, [_row("A"), _stub_row("Z")])
        out, stubs, _ = load_journal_rows(src)
        assert [r["paper_id"] for r in out] == ["A"]
        assert [r["paper_id"] for r in stubs] == ["Z"]

    def test_stub_then_success_keeps_only_real(self, tmp_path):
        # failed once (stub), then succeeded — paper must appear exactly
        # once, in the data rows, not in the failure list
        src = tmp_path / "matches.jsonl"
        _write_journal(src, [_stub_row("A"), _row("A", panel="1a")])
        out, stubs, _ = load_journal_rows(src)
        assert [r["panel_id"] for r in out] == ["1a"]
        assert stubs == []

    def test_bad_lines_counted_not_fatal(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        src.write_text(
            json.dumps(_row("A")) + "\n{torn line\n" + json.dumps(_row("B")) + "\n",
            encoding="utf-8",
        )
        out, stubs, stats = load_journal_rows(src)
        assert len(out) == 2
        assert stats["bad_lines"] == 1

    def test_order_preserved_first_appearance(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        _write_journal(src, [_row("B"), _row("A"), _row("C")])
        out, _, _ = load_journal_rows(src)
        assert [r["paper_id"] for r in out] == ["B", "A", "C"]


class TestBboxXYXY:
    def test_xywh_to_corners(self):
        assert bbox_xyxy({"bbox": [10, 20, 30, 40]}) == (10, 20, 40, 60)

    def test_missing_or_short(self):
        assert bbox_xyxy({}) == ("", "", "", "")
        assert bbox_xyxy({"bbox": None}) == ("", "", "", "")
        assert bbox_xyxy({"bbox": [1, 2, 3]}) == ("", "", "", "")

    def test_non_numeric_passes_through(self):
        x1, y1, x2, y2 = bbox_xyxy({"bbox": ["a", 2, 3, 4]})
        assert x1 == "a" and x2 == ""


class TestRowPredicates:
    def test_is_stub_row(self):
        assert is_stub_row({"figure_id": "_ingestion_zero_rows"})
        assert is_stub_row({"figure_id": "od_plate_x", "metadata": {"ingestion_warning": True}})
        assert not is_stub_row({"figure_id": "od_plate_x"})
        assert not is_stub_row({"figure_id": "ingestion_zero_rows"})  # 无前导下划线

    def test_needs_review_flag_shapes(self):
        assert needs_review_flag({"metadata": {"needs_review": True}})
        assert needs_review_flag({"metadata": {"needs_review": ["low_confidence"]}})
        assert needs_review_flag({"metadata": {"needs_review": '["low_confidence"]'}})
        assert not needs_review_flag({"metadata": {"needs_review": False}})
        assert not needs_review_flag({})


class TestMergeResumeRows:
    def _call(self, tmp_path, prior_rows, journal_rows, current):
        # function-level import: a module-level rlpe.pipeline import here
        # perturbed the import order of files collected after this one
        from rlpe.pipeline import RadiolarianPipeline

        canonical = tmp_path / "canonical.jsonl"
        _write_journal(canonical, prior_rows)
        journal = tmp_path / "manifests" / "matches.jsonl"
        journal.parent.mkdir(parents=True, exist_ok=True)
        _write_journal(journal, journal_rows)
        fake = types.SimpleNamespace(
            config=types.SimpleNamespace(extra={"resume": True}, work_dir=str(tmp_path))
        )
        fake._load_prior_rows = types.MethodType(RadiolarianPipeline._load_prior_rows, fake)
        return RadiolarianPipeline._merge_resume_rows(fake, canonical, current)

    def test_journal_only_paper_keeps_full_last_block(self, tmp_path):
        # regression: the per-LINE keep-last carried exactly one row
        block = [_row("J", panel="1a"), _row("J", panel="2b"), _row("J", panel="3c")]
        out = self._call(tmp_path, [], block, [_row("CURRENT")])
        pids = [r["paper_id"] for r in out]
        assert pids.count("J") == 3, "journal-only paper must keep all rows of its last block"

    def test_journal_paper_already_in_canonical_not_duplicated(self, tmp_path):
        canon = [_row("P", panel="1a"), _row("P", panel="2b")]
        journal = [_row("P", panel="1a"), _row("P", panel="2b")]
        out = self._call(tmp_path, canon, journal, [])
        assert len([r for r in out if r["paper_id"] == "P"]) == 2

    def test_reprocessed_paper_current_wins(self, tmp_path):
        canon = [_row("P", species="Oldia stulosa")]
        journal = [_row("P", species="Oldia stulosa")]
        out = self._call(tmp_path, canon, journal, [_row("P", species="Novia stulosa")])
        sp = [r["species"] for r in out if r["paper_id"] == "P"]
        assert sp == ["Novia stulosa"]

    def test_noop_without_resume(self, tmp_path):
        from rlpe.pipeline import RadiolarianPipeline

        canonical = tmp_path / "canonical.jsonl"
        _write_journal(canonical, [_row("OLD")])
        fake = types.SimpleNamespace(
            config=types.SimpleNamespace(extra={"resume": False}, work_dir=str(tmp_path))
        )
        fake._load_prior_rows = types.MethodType(RadiolarianPipeline._load_prior_rows, fake)
        out = RadiolarianPipeline._merge_resume_rows(fake, canonical, [_row("NEW")])
        assert [r["paper_id"] for r in out] == ["NEW"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
