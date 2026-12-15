"""W3 (2026-11-01): canary gate, band-separation exporter, admin resolver.

The admin-resolver tests run against the REAL local GBDB index when it
exists (skip otherwise) — the gazetteer quality is the thing being
pinned, and a synthetic substitute would prove nothing.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# canary gate math
# ---------------------------------------------------------------------------


class TestCanaryMath:
    def test_wilson_lower_basic(self):
        mod = _load("run_canary", "scripts/eval/run_canary.py")
        # 99/100 -> lower bound ~0.9455
        assert abs(mod.wilson_lower(99, 100) - 0.9455) < 0.01
        # perfect small sample is capped well below 1
        assert mod.wilson_lower(10, 10) < 0.73
        # n=0 -> 0
        assert mod.wilson_lower(0, 0) == 0.0

    def test_gate_fail_closed_on_empty(self, tmp_path):
        mod = _load("run_canary", "scripts/eval/run_canary.py")
        gold = tmp_path / "gold"
        gold.mkdir()
        (gold / "p.jsonl").write_text(
            json.dumps(
                {
                    "paper_id": "canary1",
                    "figure_id": "Plate 1",
                    "panel_id": "1",
                    "species": "Genus species",
                    "source": "manual",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        batch = tmp_path / "batch.jsonl"
        batch.write_text("", encoding="utf-8")
        rc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "eval" / "run_canary.py"),
                str(batch),
                "--gold-manual",
                str(gold),
                "--min-rows",
                "1",
                "--log",
                str(tmp_path / "log.jsonl"),
            ],
            capture_output=True,
            text=True,
        )
        assert rc.returncode == 1  # empty batch = FAIL (fail-closed)
        entry = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8").strip())
        assert entry["passed"] is False


# ---------------------------------------------------------------------------
# band separation exporter
# ---------------------------------------------------------------------------


class TestBandExporter:
    def test_physical_separation(self, tmp_path):
        mod = _load("export_accepted_band", "production/export/export_accepted_band.py")
        rows = [
            {
                "paper_id": "p",
                "figure_id": "f1",
                "species": "Goodia sp.",
                "metadata": {
                    "emit_band": "auto_accept",
                    "verification": {
                        "emit_band": "auto_accept",
                        "reasons": ["confirmed:readback,authority"],
                        "verdicts": [
                            {
                                "channel": "readback",
                                "state": "confirmed",
                                "reason": "ok",
                                "evidence": {},
                            },
                            {
                                "channel": "authority",
                                "state": "confirmed",
                                "reason": "ok",
                                "evidence": {"name": "Goodia sp."},
                            },
                        ],
                    },
                },
            },
            {
                "paper_id": "p",
                "figure_id": "f2",
                "species": "Badia sp.",
                "metadata": {
                    "emit_band": "quarantine",
                    "verification": {
                        "emit_band": "quarantine",
                        "reasons": ["contradicted:geographic"],
                        "verdicts": [],
                    },
                },
            },
        ]
        src = tmp_path / "m.jsonl"
        src.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        rc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "production" / "export" / "export_accepted_band.py"),
                str(src),
                "--out-dir",
                str(tmp_path / "band"),
            ],
            capture_output=True,
            text=True,
        )
        assert rc.returncode == 0, rc.stderr
        acc = [
            json.loads(l)
            for l in (tmp_path / "band" / "accepted.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        qua = [
            json.loads(l)
            for l in (tmp_path / "band" / "quarantine.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(acc) == 1 and len(qua) == 1
        # evidence chain flattened into accepted rows
        ev = acc[0]["evidence_chain"]
        assert ev["verify_readback"] == "confirmed"
        assert ev["verify_authority_name"] == "Goodia sp."
        assert "confirmed:readback,authority" in ev["verify_reasons"]
        # quarantine keeps its reason for triage
        assert qua[0]["metadata"]["verification"]["reasons"] == ["contradicted:geographic"]


# ---------------------------------------------------------------------------
# admin resolver (real index when available)
# ---------------------------------------------------------------------------

GBDB_DB = Path.home() / ".cache" / "rlpe" / "gbdb" / "gbdb.sqlite3"


class TestAdminResolver:
    @pytest.fixture(scope="class")
    def conn(self):
        if not GBDB_DB.exists():
            pytest.skip("local GBDB index not built")
        c = sqlite3.connect(f"file:{GBDB_DB}?mode=ro", uri=True)
        yield c
        c.close()

    def test_guangxi_resolves(self, conn):
        mod = _load("admin_resolver", "production/gbdb_prep/admin_resolver.py")
        r = mod.resolve_admin(conn, 21.8, 108.6)
        assert r is not None
        assert r["country"] == "China"
        assert r["province"] == "Guangxi"
        assert r["distance_km"] <= 150
        assert r["precision"] in ("near", "coarse")
        assert r["source"] == "gbdb_gazetteer"

    def test_remote_point_refused(self, conn):
        mod = _load("admin_resolver", "production/gbdb_prep/admin_resolver.py")
        # mid-Pacific: nothing within 150 km -> None (honest refusal)
        assert mod.resolve_admin(conn, 0.0, -140.0) is None

    def test_out_of_bounds_refused(self, conn):
        mod = _load("admin_resolver", "production/gbdb_prep/admin_resolver.py")
        assert mod.resolve_admin(conn, 123.0, 45.0) is None

    def test_max_km_cap(self, conn):
        mod = _load("admin_resolver", "production/gbdb_prep/admin_resolver.py")
        # Guangxi coast at 1 km cap: nearest is ~26 km -> refused
        assert mod.resolve_admin(conn, 21.8, 108.6, max_km=1.0) is None

    def test_never_overwrites_existing_resolution(self, tmp_path, conn):
        mod = _load("admin_resolver", "production/gbdb_prep/admin_resolver.py")
        src = tmp_path / "m.jsonl"
        row = {
            "paper_id": "p",
            "metadata": {
                "geology_summary": {"modern_latitude": 21.8, "modern_longitude": 108.6},
                "admin_resolution": {"province": "PRESERVED"},
            },
        }
        src.write_text(json.dumps(row) + "\n", encoding="utf-8")
        rc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "production" / "gbdb_prep" / "admin_resolver.py"),
                str(src),
                "--db",
                str(GBDB_DB),
                "--out",
                str(tmp_path / "out.jsonl"),
            ],
            capture_output=True,
            text=True,
        )
        assert rc.returncode == 0, rc.stderr
        out = json.loads((tmp_path / "out.jsonl").read_text(encoding="utf-8"))
        assert out["metadata"]["admin_resolution"] == {"province": "PRESERVED"}


# ---------------------------------------------------------------------------
# batch verify entry point
# ---------------------------------------------------------------------------


class TestVerifyMatchesEntrypoint:
    def test_end_to_end_stamp_and_summary(self, tmp_path):
        rows = [
            {
                "paper_id": "p",
                "figure_id": "f",
                "panel_id": "1",
                "species": "Genus species",
                "metadata": {
                    "association_method": "printed_number_ocr_readback",
                    # 2026-11-24: readback + authority alone no longer
                    # auto-accept — the identity evidence is required.
                    "consensus": {"models": ["A", "B"], "species": ["Genus species"]},
                    "paleodb": {
                        "taxonomy": {
                            "name": "Genus species",
                            "rank": "species",
                            "source": "paleodb",
                        },
                        "looked_up": True,
                    },
                },
            },
        ]
        src = tmp_path / "m.jsonl"
        src.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
        rc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "production" / "dataset" / "verify_matches.py"),
                str(src),
                "--policy",
                "standard",
                "--out",
                str(tmp_path / "v.jsonl"),
            ],
            capture_output=True,
            text=True,
        )
        assert rc.returncode == 0, rc.stderr
        out = json.loads((tmp_path / "v.jsonl").read_text(encoding="utf-8"))
        assert out["metadata"]["emit_band"] == "auto_accept"
        summary = json.loads((tmp_path / "v.jsonl.summary.json").read_text(encoding="utf-8"))
        assert summary["policy"] == "standard"
        assert summary["emit_bands"].get("auto_accept") == 1


class TestJournalSidecarMerge:
    """Round-8 P1 (W1): the documented cat workflow (matches.jsonl +
    matches_table_occ.jsonl) must MERGE blocks per paper, not let the
    sidecar block delete the paper's panel rows."""

    @staticmethod
    def _write(tmp_path, rows, name="matches.jsonl"):
        import json as _json

        p = tmp_path / name
        p.write_text(
            "".join(_json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        return p

    def test_sidecar_concat_preserves_panel_rows(self, tmp_path):
        import sys as _sys

        _sys.path.insert(0, str(ROOT / "production" / "export"))
        try:
            from export_common import load_journal_rows
        finally:
            _sys.path.pop(0)
        main_rows = [
            {
                "paper_id": "A",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Panelia sp.",
                "label_text": "1",
                "bbox": [0, 0, 10, 10],
                "panel_path": "/x/p1.png",
            },
            {
                "paper_id": "A",
                "figure_id": "f1",
                "panel_id": "2",
                "species": "Panelia secunda",
                "label_text": "2",
                "bbox": [0, 0, 10, 10],
                "panel_path": "/x/p2.png",
            },
        ]
        sidecar_rows = [
            {
                "paper_id": "A",
                "figure_id": "_table_occ_0001",
                "panel_id": None,
                "species": "Tabulia sp.",
                "label_text": None,
                "bbox": None,
                "panel_path": None,
            },
        ]
        main = self._write(tmp_path, main_rows)
        side = self._write(tmp_path, sidecar_rows, name="sidecar.jsonl")
        combined = tmp_path / "all.jsonl"
        combined.write_text(
            main.read_text(encoding="utf-8") + side.read_text(encoding="utf-8"), encoding="utf-8"
        )
        out, stubs, stats = load_journal_rows(combined)
        species = sorted(r["species"] for r in out if r["paper_id"] == "A")
        assert species == ["Panelia secunda", "Panelia sp.", "Tabulia sp."]
        # no rows reported dropped
        assert stats["replay_rows_dropped"] == 0

    def test_replay_still_keeps_last_values(self, tmp_path):
        import sys as _sys

        _sys.path.insert(0, str(ROOT / "production" / "export"))
        try:
            from export_common import load_journal_rows
        finally:
            _sys.path.pop(0)
        rows = [
            {
                "paper_id": "A",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Oldia stulosa",
                "label_text": "1",
                "bbox": None,
                "panel_path": None,
            },
            {
                "paper_id": "B",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "B sp.",
                "label_text": "1",
                "bbox": None,
                "panel_path": None,
            },
            {
                "paper_id": "A",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Novia stulosa",
                "label_text": "1",
                "bbox": None,
                "panel_path": None,
            },
        ]
        src = self._write(tmp_path, rows)
        out, _s, stats = load_journal_rows(src)
        a = [r for r in out if r["paper_id"] == "A"]
        assert [r["species"] for r in a] == ["Novia stulosa"]  # same key: last wins
        assert stats["replay_rows_dropped"] == 1
