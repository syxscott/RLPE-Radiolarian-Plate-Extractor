"""2026-11-24 review fixes, part 1: the release chain.

The review found the verification layer correct in parts but off the
production path: ``emit_band`` was enforced by one splitter nobody
called, ``gbdb_export.py`` shipped on legacy tier rules, the canary was
never invoked, and the emission rule counted channels interchangeably
(a mis-associated panel auto-accepted on authority + temporal +
geographic; a second model naming a congener scored "unknown").

Pinned here:
  * consensus_eligible / run_consensus pure logic (incl. the range-chart
    cell comparison) and the chart image riding on table rows
  * gbdb_export.py refuses unverified rows by default
  * run_release.py: plan order, fail-closed preflight, stop-at-first-failure,
    and a REAL end-to-end run through verify -> canary -> split -> export
"""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rlpe.table_occurrence import rows_from_range_charts
from rlpe.verify import (
    AUTO_ACCEPT,
    QUARANTINE,
    TABLE_ROW,
    consensus_eligible,
    is_table_row,
    verify_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    # modules that define dataclasses need to be importable by name
    # while their body executes (dataclasses looks the class up in
    # sys.modules to resolve string annotations)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_resume_manifest(release_mod, rel: Path, src: Path) -> None:
    """Seed the audit trail required by the fail-closed resume contract."""
    (rel / "release_manifest.json").write_text(
        json.dumps(
            {
                "status": "running",
                "source_sha256": release_mod.sha256_file(src),
                "merged_sha256": release_mod.sha256_file(rel / "00_merged.jsonl"),
                "steps": [],
            }
        ),
        encoding="utf-8",
    )


def _verified_row(panel: str = "1", **md_extra) -> dict:
    """A panel row that is auto_accept under strict: readback + authority
    + a second model agreeing on the binomial."""
    md = {
        "association_method": "printed_number_ocr_readback",
        "consensus": {"models": ["A", "B"], "species": ["Genus species"]},
        "paleodb": {
            "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
            "looked_up": True,
        },
        "needs_review": False,
        "extraction_method": "llm_first",
        "geology_context_id": "ctx1",
        "geo_lat": 30.0,
        "geo_lon": 110.0,
        "geology_summary": {"chronostratigraphy": "Carnian"},
    }
    md.update(md_extra)
    return {
        "paper_id": "cafe001",
        "figure_id": "od_plate_cafe001_p013_pl01",
        "panel_id": panel,
        "species": "Genus species",
        "confidence": 0.9,
        "paper_metadata": {"title": "T", "authors": ["A"], "year": 2001},
        "metadata": md,
    }


# ---------------------------------------------------------------------------
# consensus eligibility + the second-reading runner's pure logic
# ---------------------------------------------------------------------------


class TestConsensusEligible:
    def test_unstamped_rows_are_never_eligible(self):
        assert consensus_eligible({"paper_id": "p", "metadata": {}}) is False

    def test_contradicted_rows_are_not_worth_a_call(self):
        row = _verified_row(
            geology_summary={
                "modern_latitude": -40.0,
                "modern_longitude": 138.0,
                "country": "Japan",
            }
        )
        stamped, _ = verify_rows([row], policy="standard")
        assert consensus_eligible(stamped[0]) is False

    def test_standard_needs_one_hard_channel(self):
        row = _verified_row()
        del row["metadata"]["consensus"]
        stamped, _ = verify_rows([row], policy="standard")
        assert consensus_eligible(stamped[0], policy="standard") is True
        assert consensus_eligible(stamped[0], policy="strict") is True

    def test_strict_needs_both_hard_channels(self):
        row = _verified_row(association_method="positional_fallback")
        del row["metadata"]["consensus"]
        stamped, _ = verify_rows([row], policy="standard")
        # standard: authority alone is a hard channel; strict also needs readback
        assert consensus_eligible(stamped[0], policy="standard") is True
        assert consensus_eligible(stamped[0], policy="strict") is False

    def test_table_rows_need_authority(self):
        base = {"occurrence_source": "range_chart", "table_occ": {"section": "S"}}
        row = {"paper_id": "p", "species": "Genus species", "metadata": dict(base)}
        stamped, _ = verify_rows([row], policy="standard")
        assert stamped[0]["metadata"]["verification"]["row_kind"] == TABLE_ROW
        assert consensus_eligible(stamped[0]) is False
        with_pbdb = {
            "paper_id": "p",
            "species": "Genus species",
            "metadata": {
                **base,
                "paleodb": {
                    "taxonomy": {"name": "Genus species", "rank": "species"},
                    "looked_up": True,
                },
            },
        }
        stamped, _ = verify_rows([with_pbdb], policy="standard")
        assert stamped[0]["metadata"]["verification"]["confirmed"] == ["authority"]
        assert consensus_eligible(stamped[0]) is True

    def test_bad_policy_raises(self):
        with pytest.raises(ValueError, match="unknown policy"):
            consensus_eligible({"metadata": {}}, policy="annotat")


class TestRunConsensusLogic:
    @staticmethod
    def mod():
        return _load("run_consensus_logic", "production/llm/run_consensus.py")

    def test_zone_label_match_tolerates_abbreviation_not_a_different_species(self):
        m = self.mod()
        assert m.zone_labels_match("Follicucullus scholasticus Zone", "F. scholasticus Zone")
        assert m.zone_labels_match("Albaillella cavitata Zone", "A. cavitata ZONE")
        assert m.zone_labels_match(
            "Follicucullus scholasticus Zone", "Follicucullus scholasticus Zone"
        )
        assert not m.zone_labels_match("Albaillella cavitata Zone", "A. charveti Zone")
        assert not m.zone_labels_match("Albaillella cavitata Zone", "Carnian")
        # a genus-only zone, or a dropped qualifier, is a different zone
        assert not m.zone_labels_match("Albaillella cavitata Zone", "Albaillella Zone")
        assert not m.zone_labels_match("Upper Carnian Subzone", "Carnian Subzone")
        assert not m.zone_labels_match("Carnian Subzone", "Upper Carnian Subzone")

    def test_judge_table_cell(self):
        m = self.mod()

        def row(zone="", top=None, base=None):
            return {
                "paper_id": "p",
                "species": "S",
                "metadata": {
                    "table_occ": {"biozone": zone, "range_top_ma": top, "range_base_ma": base}
                },
            }

        # zone named in the second reading
        assert (
            m.judge_table_cell(
                row("Follicucullus scholasticus Zone"),
                {"species_found": True, "zones": ["F. scholasticus Zone"]},
            )
            is True
        )
        # species not in the chart at all
        assert (
            m.judge_table_cell(row("F. scholasticus Zone"), {"species_found": False, "zones": []})
            is False
        )
        # zones differ in wording, but both sides carry Ma bounds that overlap
        assert (
            m.judge_table_cell(
                row("cavitata Zone", 250.0, 254.0),
                {
                    "species_found": True,
                    "zones": ["Zone 4"],
                    "range_top_ma": 249.0,
                    "range_base_ma": 253.0,
                },
            )
            is True
        )
        # ...and a readable Ma axis on which the two readings are
        # disjoint is a contradiction, not "unreadable"
        assert (
            m.judge_table_cell(
                row("cavitata Zone", 250.0, 254.0),
                {
                    "species_found": True,
                    "zones": ["Zone 9"],
                    "range_top_ma": 240.0,
                    "range_base_ma": 243.0,
                },
            )
            is False
        )
        # wording differs and nothing numeric to compare: unreadable, NOT a contradiction
        assert (
            m.judge_table_cell(row("cavitata Zone"), {"species_found": True, "zones": ["Zone 4"]})
            is None
        )

    def test_selectors(self):
        m = self.mod()
        row = _verified_row()
        stamped_row = {
            **row,
            "metadata": {
                **row["metadata"],
                "verification": {"confirmed": ["readback", "authority"], "contradicted": []},
            },
        }
        assert m._selected(stamped_row, "eligible", "auto_accept", "standard") is True
        assert m._selected(stamped_row, "all", "auto_accept", "standard") is True
        assert m._selected(stamped_row, "band", "auto_accept", "standard") is False  # no stamp
        assert m._selected(row, "eligible", "auto_accept", "standard") is False  # unverified

    def test_table_rows_carry_the_chart_image(self):
        rows, stats = rows_from_range_charts(
            "p",
            [
                {
                    "figure_id": "od_plate_p_p007_fig07",
                    "image_path": "/work/figures/fig07.png",
                    "caption": "FIGURE 7 Distribution ...",
                    "confidence": 0.8,
                    "species_ranges": [
                        {"species": "S a", "section": "X", "biozone": "Z", "confidence": 0.9}
                    ],
                }
            ],
        )
        assert stats["emitted"] == 1
        assert rows[0]["chart_path"] == "/work/figures/fig07.png"
        assert rows[0]["metadata"]["caption"].startswith("FIGURE 7")
        assert rows[0]["panel_path"] is None
        assert is_table_row(rows[0]["metadata"]) is True


# ---------------------------------------------------------------------------
# gbdb_export.py gate
# ---------------------------------------------------------------------------


class TestGbdbExportGate:
    @staticmethod
    def _mod(tmp_path):
        mod = _load("gbdb_export_gate", "production/gbdb_prep/gbdb_export.py")
        prep = tmp_path / "prep"
        prep.mkdir(parents=True, exist_ok=True)
        (prep / "mapping_final.json").write_text(
            json.dumps(
                {
                    "mapping": {
                        "Genus": {
                            "verdict": "resolved_radiolarian",
                            "accepted": "Genus",
                            "source": "manual",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        return mod, prep

    @staticmethod
    def _occ(out):
        with open(out / "Occurrences.csv", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    def test_unverified_rows_are_refused(self, tmp_path, capsys):
        mod, prep = self._mod(tmp_path)
        src, out = tmp_path / "src.jsonl", tmp_path / "out"
        _write_jsonl(src, [_verified_row("1")])  # no emit_band stamp at all
        rc = mod.main([str(src), str(out), "--prep-dir", str(prep)])
        assert rc == 2, "an empty package must not look like success"
        assert self._occ(out) == []
        assert "auto_accept" in (out / "README.md").read_text(encoding="utf-8")
        assert "门控拦截" in capsys.readouterr().err

    def test_quarantined_rows_are_refused(self, tmp_path):
        mod, prep = self._mod(tmp_path)
        src, out = tmp_path / "src.jsonl", tmp_path / "out"
        row = _verified_row("1")
        row["metadata"]["emit_band"] = "quarantine"
        _write_jsonl(src, [row])
        assert mod.main([str(src), str(out), "--prep-dir", str(prep)]) == 2

    def test_auto_accept_rows_are_exported(self, tmp_path):
        mod, prep = self._mod(tmp_path)
        src, out = tmp_path / "src.jsonl", tmp_path / "out"
        row = _verified_row("1")
        row["metadata"]["emit_band"] = AUTO_ACCEPT
        _write_jsonl(src, [row])
        assert mod.main([str(src), str(out), "--prep-dir", str(prep)]) == 0
        occ = self._occ(out)
        assert [o["原始物种名"] for o in occ] == ["Genus species"]
        assert "只含验证层" in (out / "README.md").read_text(encoding="utf-8")

    def test_auto_accept_but_tier0_is_still_refused(self, tmp_path):
        # both gates must pass: the independent verification AND the
        # legacy tier rules (a row the pipeline itself flagged for review
        # does not ship on the strength of the second model alone)
        mod, prep = self._mod(tmp_path)
        src, out = tmp_path / "src.jsonl", tmp_path / "out"
        row = _verified_row("1", emit_band=AUTO_ACCEPT, needs_review=True)
        _write_jsonl(src, [row])
        assert mod.main([str(src), str(out), "--prep-dir", str(prep)]) == 0
        assert self._occ(out) == []

    def test_allow_unverified_restores_legacy_behaviour_and_says_so(self, tmp_path):
        mod, prep = self._mod(tmp_path)
        src, out = tmp_path / "src.jsonl", tmp_path / "out"
        _write_jsonl(src, [_verified_row("1")])
        assert mod.main([str(src), str(out), "--prep-dir", str(prep), "--allow-unverified"]) == 0
        assert len(self._occ(out)) == 1
        readme = (out / "README.md").read_text(encoding="utf-8")
        assert "--allow-unverified" in readme
        assert "警告" in readme


# ---------------------------------------------------------------------------
# run_release.py
# ---------------------------------------------------------------------------


def _release_mod():
    return _load("run_release", "production/ops/run_release.py")


def _completed(cmd, rc, out="", err=""):
    return subprocess.CompletedProcess(cmd, rc, out, err)


class TestReleasePlan:
    def test_order_and_no_bypass(self, tmp_path):
        m = _release_mod()
        args = m.argparse.Namespace(
            policy="strict",
            min_confirmed=None,
            profile_b="B",
            gold_manual=tmp_path / "gold",
            min_precision=None,
            min_wilson_lower=None,
            min_rows=None,
            out_dir=tmp_path,
            prep_dir=tmp_path / "prep",
        )
        plan = m.build_plan(args, work=tmp_path / "work")
        assert [s.name for s in plan] == list(m.STEP_ORDER)
        flat = [" ".join(s.cmd) for s in plan]
        assert all("--allow-unverified" not in c for c in flat), "the export is never ungated"
        assert "--policy strict" in flat[0] and "--policy strict" in flat[2]
        assert "--select eligible" in flat[1]
        assert "accepted.jsonl" in flat[5] and "quarantine.jsonl" not in flat[5]
        # the export reads the split output, never the verified batch
        assert "04_band" in flat[5] and "03_verified" not in flat[5]

    def test_annotate_is_not_a_release_policy(self, tmp_path):
        m = _release_mod()
        with pytest.raises(SystemExit):
            m.main(
                [
                    str(tmp_path / "m.jsonl"),
                    "--policy",
                    "annotate",
                    "--profile-b",
                    "B",
                    "--prep-dir",
                    str(tmp_path),
                ]
            )


class TestReleasePreflight:
    def test_classical_fallback_batch_is_stopped(self, tmp_path):
        m = _release_mod()
        src = tmp_path / "m.jsonl"
        _write_jsonl(
            src, [_verified_row(str(i), extraction_method="grobid_heuristic") for i in range(3)]
        )
        (tmp_path / "gold").mkdir()
        calls = []

        def runner(cmd, **kw):
            calls.append(cmd)
            return _completed(cmd, 0)

        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--profile-b",
                "B",
                "--prep-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "rel"),
                "--gold-manual",
                str(tmp_path / "gold"),
            ],
            runner,
        )
        assert rc == 2 and calls == []
        manifest = json.loads(
            (tmp_path / "rel" / "release_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["status"] == "failed"
        assert manifest["preflight"]["engine_mix"]["classical_share"] == 1.0

    def test_corrupt_line_is_never_skipped(self, tmp_path):
        m = _release_mod()
        src = tmp_path / "m.jsonl"
        src.write_text(json.dumps(_verified_row("1")) + "\n{not json\n", encoding="utf-8")
        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--profile-b",
                "B",
                "--prep-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "rel"),
            ],
            lambda cmd, **kw: _completed(cmd, 0),
        )
        assert rc == 2

    def test_consensus_profile_is_mandatory(self, tmp_path):
        m = _release_mod()
        src = tmp_path / "m.jsonl"
        _write_jsonl(src, [_verified_row("1")])
        (tmp_path / "gold").mkdir()
        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--prep-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "rel"),
                "--gold-manual",
                str(tmp_path / "gold"),
            ],
            lambda cmd, **kw: _completed(cmd, 0),
        )
        assert rc == 2

    def test_engine_mix(self):
        m = _release_mod()
        rows = [
            {"metadata": {"extraction_method": "llm_first"}},
            {"metadata": {"extraction_method": "heuristic"}},
            {"metadata": {"extraction_source": "grobid"}},
            {"metadata": {}},
        ]
        mix = m.engine_mix(rows)
        assert mix["by_engine"] == {"llm_first": 1, "heuristic": 1, "grobid": 1, "unstamped": 1}
        assert mix["classical_share"] == 0.25


class TestReleaseExecution:
    def test_stops_at_the_first_failing_step(self, tmp_path):
        m = _release_mod()
        src = tmp_path / "m.jsonl"
        _write_jsonl(src, [_verified_row("1")])
        (tmp_path / "gold").mkdir()
        rel = tmp_path / "rel"
        calls = []

        def runner(cmd, stdout=None, **kw):
            calls.append(cmd)
            name = "verify" if any("verify_matches" in c for c in cmd) else "consensus"
            if name == "verify":
                _write_jsonl(rel / "01_verified.jsonl", [_verified_row("1")])
                return _completed(cmd, 0)
            # a real child writes into the streamed log handle, not into memory
            stdout.write("Traceback (most recent call last):\nsecond provider HTTPError 503\n")
            stdout.flush()
            return _completed(cmd, 1)

        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--profile-b",
                "B",
                "--prep-dir",
                str(tmp_path),
                "--out-dir",
                str(rel),
                "--gold-manual",
                str(tmp_path / "gold"),
            ],
            runner,
        )
        assert rc == 1
        assert len(calls) == 2, "nothing downstream of a failed step may run"
        manifest = json.loads((rel / "release_manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "failed"
        assert [s["name"] for s in manifest["steps"]] == ["verify", "consensus"]
        assert manifest["steps"][1]["returncode"] == 1
        assert "HTTPError 503" in manifest["message"]
        assert manifest["steps"][1]["log"] == "01_consensus.log"
        assert (rel / "logs" / "01_consensus.log").read_text(encoding="utf-8").strip()

    def test_zero_exit_without_output_is_a_failure(self, tmp_path):
        m = _release_mod()
        src = tmp_path / "m.jsonl"
        _write_jsonl(src, [_verified_row("1")])
        (tmp_path / "gold").mkdir()
        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--profile-b",
                "B",
                "--prep-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "rel"),
                "--gold-manual",
                str(tmp_path / "gold"),
            ],
            lambda cmd, **kw: _completed(cmd, 0),
        )
        assert rc == 1  # "verify" exited 0 but wrote nothing

    def test_table_rows_are_merged_and_deduplicated(self, tmp_path):
        m = _release_mod()
        src = tmp_path / "m.jsonl"
        _write_jsonl(src, [_verified_row("1")])
        table, stats = rows_from_range_charts(
            "p2",
            [
                {
                    "figure_id": "f",
                    "species_ranges": [
                        {"species": "S a", "section": "X", "biozone": "Z"},
                        {"species": "S a", "section": "X", "biozone": "Z"},  # duplicate
                    ],
                }
            ],
        )
        occ = tmp_path / "t.jsonl"
        _write_jsonl(occ, table)
        merged = tmp_path / "merged.jsonl"
        info = m._write_merged(m.argparse.Namespace(src=src, table_occ=occ), merged)
        assert info == {
            "panel_rows": 1,
            "table_rows": 2,
            "duplicates_dropped": 1,
            "bad_lines": 0,
            "merged_rows": 2,
        }


class TestReleaseEndToEnd:
    """REAL subprocess chain — verify-again -> canary -> split -> gated export.
    The consensus step itself needs a second provider and is emulated by
    writing its output (02_consensus.jsonl) the way run_consensus would."""

    def test_full_chain_from_the_consensus_output(self, tmp_path):
        m = _release_mod()
        n = 80
        rows = [_verified_row(str(i)) for i in range(1, n + 1)]
        # before the second reading: no sidecar -> not auto-accept
        unconsensused = [
            {**r, "metadata": {k: v for k, v in r["metadata"].items() if k != "consensus"}}
            for r in rows
        ]
        src = tmp_path / "matches.jsonl"
        _write_jsonl(src, unconsensused)
        rel = tmp_path / "rel"
        _write_jsonl(rel / "00_merged.jsonl", unconsensused)
        _write_jsonl(rel / "01_verified.jsonl", unconsensused)
        _write_jsonl(rel / "02_consensus.jsonl", rows)
        _write_resume_manifest(m, rel, src)
        gold = tmp_path / "gold"
        _write_jsonl(
            gold / "cafe001.jsonl",
            [
                {
                    "paper_id": "cafe001",
                    "figure_id": "Plate 1",
                    "panel_id": str(i),
                    "species": "Genus species",
                    "source": "manual",
                }
                for i in range(1, n + 1)
            ],
        )
        prep = tmp_path / "prep"
        prep.mkdir()
        (prep / "mapping_final.json").write_text(
            json.dumps(
                {
                    "mapping": {
                        "Genus": {
                            "verdict": "resolved_radiolarian",
                            "accepted": "Genus",
                            "source": "manual",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--prep-dir",
                str(prep),
                "--out-dir",
                str(rel),
                "--gold-manual",
                str(gold),
                "--resume-from",
                "verify-again",
            ]
        )
        assert rc == 0
        manifest = json.loads((rel / "release_manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "released"
        names = [s["name"] for s in manifest["steps"]]
        assert names == list(m.STEP_ORDER)
        assert manifest["steps"][0]["skipped"] is True and manifest["steps"][1]["skipped"] is True
        assert manifest["accepted"]["rows"] == n
        assert manifest["accepted"]["bands"] == {"auto_accept": n}
        accepted = _read_jsonl(rel / "04_band" / "accepted.jsonl")
        assert len(accepted) == n
        assert all(r["evidence_chain"]["verify_consensus"] == "confirmed" for r in accepted)
        with open(rel / "GBDB_上传包" / "Occurrences.csv", encoding="utf-8-sig", newline="") as fh:
            occ = list(csv.DictReader(fh))
        assert len(occ) == 1 and occ[0]["源行数"] == str(n)
        assert "只含验证层" in (rel / "GBDB_上传包" / "README.md").read_text(encoding="utf-8")
        log = json.loads(
            (rel / "canary_control_log.jsonl").read_text(encoding="utf-8").splitlines()[-1]
        )
        assert log["passed"] is True and log["n_scored_species"] == n

    def test_a_quarantined_canary_paper_stops_the_release(self, tmp_path):
        m = _release_mod()
        # 80 rows, 4 of them carrying the WRONG species with every channel
        # agreeing (both models misread the same panel — the residual
        # error the gate cannot see): the canary must fail (precision
        # 0.95 < 0.99) and no GBDB package may be written
        n = 80
        rows = [_verified_row(str(i)) for i in range(1, n + 1)]
        for r in rows[:4]:
            r["species"] = "Genus other"
            r["metadata"]["consensus"] = {"models": ["A", "B"], "species": ["Genus other"]}
            r["metadata"]["paleodb"]["taxonomy"]["name"] = "Genus other"
        src = tmp_path / "matches.jsonl"
        _write_jsonl(src, rows)
        rel = tmp_path / "rel"
        _write_jsonl(rel / "00_merged.jsonl", rows)
        _write_jsonl(rel / "01_verified.jsonl", rows)
        _write_jsonl(rel / "02_consensus.jsonl", rows)
        _write_resume_manifest(m, rel, src)
        gold = tmp_path / "gold"
        _write_jsonl(
            gold / "cafe001.jsonl",
            [
                {
                    "paper_id": "cafe001",
                    "figure_id": "Plate 1",
                    "panel_id": str(i),
                    "species": "Genus species",
                    "source": "manual",
                }
                for i in range(1, n + 1)
            ],
        )
        rc = m.main(
            [
                str(src),
                "--policy",
                "strict",
                "--prep-dir",
                str(tmp_path / "prep"),
                "--out-dir",
                str(rel),
                "--gold-manual",
                str(gold),
                "--resume-from",
                "verify-again",
            ]
        )
        assert rc == 1
        assert not (rel / "GBDB_上传包").exists(), "a failed canary must stop the export"
        manifest = json.loads((rel / "release_manifest.json").read_text(encoding="utf-8"))
        assert manifest["steps"][-1]["name"] == "canary"
        assert "CANARY GATE: FAIL" in manifest["message"]
