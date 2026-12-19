"""Audit 2026-12-19 P2: streaming JSON writes + work-dir dedup helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, _REPO / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_job(work: Path, job: str, rel: str, name: str, data: bytes) -> Path:
    target = work / job / rel / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


class TestWriteJsonStreaming:
    def test_round_trips_unicode_and_nested(self, tmp_path: Path):
        from rlpe.utils import write_json

        path = tmp_path / "out.json"
        payload = {"a": [1, 2, 3], "b": "中文", "c": {"d": None}}
        write_json(path, payload)
        assert json.loads(path.read_text(encoding="utf-8")) == payload

    def test_uses_default_encoder_for_sets(self, tmp_path: Path):
        from rlpe.utils import write_json

        path = tmp_path / "out.json"
        write_json(path, {"tags": {"b", "a"}})
        assert json.loads(path.read_text(encoding="utf-8")) == {"tags": ["a", "b"]}


class TestPdfDedup:
    def test_plan_marks_duplicates(self, tmp_path: Path):
        mod = _load_script("dedup_job_pdfs", "scripts/ops/dedup_job_pdfs.py")
        work = tmp_path / "service_work"
        _make_job(work, "job1", "pdfs", "a.pdf", b"%PDF-1.4 same")
        _make_job(work, "job2", "pdfs", "b.pdf", b"%PDF-1.4 same")
        _make_job(work, "job3", "pdfs", "c.pdf", b"%PDF-1.4 other")

        plan = mod.plan_dedup(work)
        assert len(plan) == 3
        dups = [e for e in plan if e["duplicate_of"] is not None]
        assert len(dups) == 1
        assert dups[0]["path"].name == "b.pdf"

    def test_apply_links_and_frees_duplicate_bytes(self, tmp_path: Path):
        mod = _load_script("dedup_job_pdfs", "scripts/ops/dedup_job_pdfs.py")
        work = tmp_path / "service_work"
        data = b"%PDF-1.4 same"
        first = _make_job(work, "job1", "pdfs", "a.pdf", data)
        second = _make_job(work, "job2", "pdfs", "b.pdf", data)

        stats = mod.apply_dedup(mod.plan_dedup(work), work / "_pdf_blobs")

        assert stats["linked"] == 2
        assert stats["freed_bytes"] == len(data)
        # Both job paths still exist and still read the same bytes.
        assert first.read_bytes() == data
        assert second.read_bytes() == data
        # And they now share one inode (hard link), not two copies.
        assert first.stat().st_ino == second.stat().st_ino

    def test_apply_is_idempotent(self, tmp_path: Path):
        mod = _load_script("dedup_job_pdfs", "scripts/ops/dedup_job_pdfs.py")
        work = tmp_path / "service_work"
        _make_job(work, "job1", "pdfs", "a.pdf", b"%PDF-1.4 same")
        _make_job(work, "job2", "pdfs", "b.pdf", b"%PDF-1.4 same")

        mod.apply_dedup(mod.plan_dedup(work), work / "_pdf_blobs")
        second = mod.apply_dedup(mod.plan_dedup(work), work / "_pdf_blobs")
        assert second["freed_bytes"] == 0

    def test_dry_run_reports_zero_after_apply(self, tmp_path: Path, capsys):
        mod = _load_script("dedup_job_pdfs", "scripts/ops/dedup_job_pdfs.py")
        work = tmp_path / "service_work"
        _make_job(work, "job1", "pdfs", "a.pdf", b"%PDF-1.4 same")
        _make_job(work, "job2", "pdfs", "b.pdf", b"%PDF-1.4 same")
        mod.apply_dedup(mod.plan_dedup(work), work / "_pdf_blobs")

        rc = mod.main(["--work-dir", str(work)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "reclaimable=0.0 MiB" in out


class TestRunOutputStreaming:
    @staticmethod
    def _row(panel_id: str, species: str) -> dict:
        return {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": panel_id,
            "species": species,
            "panel_path": "/tmp/p.png",
            "bbox": [10, 20, 110, 220],
            "confidence": 0.9,
            "label_text": panel_id,
            "caption_snippet": f"Fig. 1. {panel_id}. {species}",
            "ocr_text": panel_id,
            "metadata": {},
            "paper_metadata": {
                "title": "Sample paper",
                "authors": ["Doe, J."],
                "year": 2020,
                "journal": "J. Palaeo",
                "volume": "1",
                "issue": "1",
                "pages": "1-10",
                "doi": "10.0/abc",
                "abstract": "An abstract.",
                "keywords": ["Radiolaria"],
                "publisher": "X",
                "page_count": 10,
                "source": "grobid",
                "confidence": 0.95,
            },
        }

    def test_streaming_matches_dict_output(self, tmp_path: Path):
        from rlpe.converters import (
            match_result_from_dict,
            run_output_from_provenance,
            write_run_output_streaming,
        )

        rows = [self._row("1", "Actinomma leptodermum"), self._row("2", "Other species")]
        matches = [match_result_from_dict(r) for r in rows]
        provenance = {"schema_version": "1.4.0"}

        expected = run_output_from_provenance(provenance, matches)
        path = tmp_path / "run_output.json"
        inventory = write_run_output_streaming(path, provenance, matches)
        actual = json.loads(path.read_text(encoding="utf-8"))

        assert actual == expected
        assert inventory["panels"] == 2
        assert inventory["matches_rows"] == 2

    def test_streaming_empty_matches(self, tmp_path: Path):
        from rlpe.converters import write_run_output_streaming

        path = tmp_path / "run_output.json"
        inventory = write_run_output_streaming(path, {"schema_version": "1.4.0"}, [])
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["panels"] == []
        assert inventory["panels"] == 0


class TestImageDedup:
    def test_find_images_filters_by_suffix(self, tmp_path: Path):
        mod = _load_script("dedup_od_images", "scripts/ops/dedup_od_images.py")
        work = tmp_path / "service_work"
        _make_job(work, "job1", "output/od_output/x", "a.png", b"png")
        _make_job(work, "job1", "output/od_output/x", "notes.txt", b"text")
        _make_job(work, "job1", "output/panels/y", "b.jpg", b"jpg")

        found = mod.find_images(work, ("od_output", "panels"))
        assert {p.name for p in found} == {"a.png", "b.jpg"}

    def test_apply_links_duplicate_images(self, tmp_path: Path):
        mod = _load_script("dedup_od_images", "scripts/ops/dedup_od_images.py")
        work = tmp_path / "service_work"
        data = b"\x89PNG\r\n\x1a\n" + b"x" * 64
        first = _make_job(work, "job1", "output/od_output/x", "a.png", data)
        second = _make_job(work, "job2", "output/od_output/x", "a.png", data)

        stats = mod.apply_dedup(mod.plan_dedup(work, ("od_output",)))

        assert stats["linked"] == 1
        assert stats["freed_bytes"] == len(data)
        assert first.read_bytes() == data
        assert second.read_bytes() == data
        assert first.stat().st_ino == second.stat().st_ino

    def test_unique_images_are_untouched(self, tmp_path: Path):
        mod = _load_script("dedup_od_images", "scripts/ops/dedup_od_images.py")
        work = tmp_path / "service_work"
        _make_job(work, "job1", "output/od_output/x", "a.png", b"png-a")
        _make_job(work, "job2", "output/od_output/x", "a.png", b"png-b")

        stats = mod.apply_dedup(mod.plan_dedup(work, ("od_output",)))
        assert stats["linked"] == 0
        assert stats["freed_bytes"] == 0
