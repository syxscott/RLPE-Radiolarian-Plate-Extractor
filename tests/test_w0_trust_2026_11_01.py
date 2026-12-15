"""W0 trust quick-wins (2026-11-01).

Behavioral tests for the session's own W0 fixes:
- image_verified replay: corrections.jsonl rows written by the API
  carry the human ``image_verified`` decision; the pipeline replay
  must restore it (previously the bit survived only in the live API
  cache and evaporated on every re-run).
- calibration tooling presence (added as the W0 items land).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from rlpe.config import PipelineConfig


@pytest.fixture()
def pipeline(tmp_path: Path):
    from rlpe import pipeline as pipeline_mod

    with (
        patch.object(pipeline_mod, "GrobidClient"),
        patch.object(pipeline_mod, "OCRBackend"),
        patch.object(pipeline_mod, "TaxonRecognizer"),
        patch.object(pipeline_mod, "PanelSegmenter"),
    ):
        cfg = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
        yield pipeline_mod.RadiolarianPipeline(cfg)


def _write_corrections(tmp_path: Path, entries: list[dict]) -> None:
    corr_dir = tmp_path / "corrections"
    corr_dir.mkdir(exist_ok=True)
    (corr_dir / "corrections.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
        encoding="utf-8",
    )


class TestImageVerifiedReplay:
    def test_verified_true_restored(self, tmp_path, pipeline):
        _write_corrections(
            tmp_path,
            [
                {
                    "paper_id": "p1",
                    "figure_id": "f1",
                    "panel_path": None,
                    "corrected_species": None,
                    "corrected_label": None,
                    "image_verified": True,
                }
            ],
        )
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "X sp.",
                "panel_path": "/x/panel_01.png",
            },
        ]
        out = pipeline._apply_review_corrections([dict(r) for r in rows])
        assert out[0]["metadata"]["image_verified"] is True
        assert out[0]["metadata"]["review_corrected"] is True

    def test_verified_false_flips_back(self, tmp_path, pipeline):
        # A human can also UN-verify: False must overwrite, not skip.
        _write_corrections(
            tmp_path,
            [
                {
                    "paper_id": "p1",
                    "figure_id": "f1",
                    "panel_path": None,
                    "image_verified": False,
                }
            ],
        )
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "X sp.",
                "panel_path": "/x/panel_01.png",
            },
        ]
        out = pipeline._apply_review_corrections([dict(r) for r in rows])
        assert out[0]["metadata"]["image_verified"] is False

    def test_none_means_no_opinion(self, tmp_path, pipeline):
        # image_verified: null (API ReviewCorrection default) must NOT
        # touch the bit — only explicit True/False decisions replay.
        _write_corrections(
            tmp_path,
            [
                {
                    "paper_id": "p1",
                    "figure_id": "f1",
                    "panel_path": None,
                    "corrected_species": "Fixedia bona",
                    "image_verified": None,
                }
            ],
        )
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "X sp.",
                "panel_path": "/x/panel_01.png",
            },
        ]
        out = pipeline._apply_review_corrections([dict(r) for r in rows])
        assert out[0]["species"] == "Fixedia bona"
        assert "image_verified" not in out[0]["metadata"]

    def test_correction_without_key_leaves_bit_alone(self, tmp_path, pipeline):
        # Older correction rows (pre-W0-1 schema) have no
        # image_verified key at all — same as None.
        _write_corrections(
            tmp_path,
            [{"paper_id": "p1", "figure_id": "f1", "corrected_label": "7"}],
        )
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "X sp.",
                "panel_path": "/x/panel_01.png",
            },
        ]
        out = pipeline._apply_review_corrections([dict(r) for r in rows])
        assert out[0]["panel_id"] == "7"
        assert "image_verified" not in out[0]["metadata"]

    def test_no_corrections_file_is_noop(self, tmp_path, pipeline):
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "X sp.",
                "panel_path": "/x/panel_01.png",
            },
        ]
        out = pipeline._apply_review_corrections([dict(r) for r in rows])
        assert out[0]["species"] == "X sp."


# ---------------------------------------------------------------------------
# W0-2: manual-gold lane (plate-ordinal alignment)
# ---------------------------------------------------------------------------


class TestPlateOrdinalBridge:
    @pytest.mark.parametrize(
        "fig,expected",
        [
            ("Plate 1", 1),
            ("Plate 12", 12),
            ("Plate I", 1),
            ("Plate IX", 9),
            ("plate 2", 2),
            ("PL. 3", 3),
            ("图版 4", 4),
            ("", None),
            (None, None),
            ("od_fig_x_p001_01", None),  # OD id is not a human label
            ("bandini_plate_1", None),  # test-only slug form
            ("Tab 5", None),  # round-8 P3-3: Tabelle = table, not a plate
            ("pl01", None),  # compact id without separator
            ("Plate IVX", None),  # malformed roman
        ],
    )
    def test_human(self, fig, expected):
        from rlpe.evaluation.metrics import plate_ordinal_from_human_figure

        assert plate_ordinal_from_human_figure(fig) == expected

    @pytest.mark.parametrize(
        "fig,expected",
        [
            ("od_plate_h_p013_pl01", 1),
            ("od_plate_h_p013_pl12", 12),
            ("od_plate_bragin2025_p001_pl01", 1),
            ("od_plate_2e85364a3c605326_p006_pl03", 3),
            ("od_fig_h_p026_04", None),  # legacy id: no plate discriminator
            ("", None),
            (None, None),
        ],
    )
    def test_od(self, fig, expected):
        from rlpe.evaluation.metrics import plate_ordinal_from_od_figure

        assert plate_ordinal_from_od_figure(fig) == expected


class TestManualGoldLane:
    @staticmethod
    def _run(pred, gold):
        from rlpe.evaluation.metrics import evaluate

        return evaluate(pred, gold)

    def test_same_plate_matches(self):
        pred = [
            {
                "paper_id": "p1",
                "figure_id": "od_plate_p1_p013_pl02",
                "panel_id": "3",
                "species": "Genus species",
            },
        ]
        gold = _mk_gold([("p1", "Plate 2", "3", "Genus species")])
        report = self._run(pred, gold)
        assert report.aggregate["panel_match_rate"] == 1.0
        assert report.aggregate["species_precision"] == 1.0

    def test_cross_plate_does_not_match(self):
        # Manual panel ids restart per plate: gold "Plate 1" panel 3
        # must NOT be satisfied by a pred panel 3 on plate 2.
        pred = [
            {
                "paper_id": "p1",
                "figure_id": "od_plate_p1_p013_pl02",
                "panel_id": "3",
                "species": "Genus species",
            },
        ]
        gold = _mk_gold([("p1", "Plate 1", "3", "Genus species")])
        report = self._run(pred, gold)
        assert report.aggregate["panel_match_rate"] == 0.0

    def test_roman_plate_label(self):
        pred = [
            {
                "paper_id": "p1",
                "figure_id": "od_plate_p1_p009_pl03",
                "panel_id": "7",
                "species": "Aria bona",
            },
        ]
        gold = _mk_gold([("p1", "Plate III", "7", "Aria bona")])
        report = self._run(pred, gold)
        assert report.aggregate["panel_match_rate"] == 1.0

    def test_legacy_od_fig_rows_do_not_collide(self):
        # A legacy od_fig pred row has no plate ordinal: it must NOT
        # silently match manual gold from any plate.
        pred = [
            {
                "paper_id": "p1",
                "figure_id": "od_fig_p1_p026_04",
                "panel_id": "3",
                "species": "Genus species",
            },
        ]
        gold = _mk_gold([("p1", "Plate 2", "3", "Genus species")])
        report = self._run(pred, gold)
        assert report.aggregate["panel_match_rate"] == 0.0

    def test_load_gold_dir_source_override(self, tmp_path):
        from rlpe.evaluation.gold import load_gold_dir

        (tmp_path / "a.jsonl").write_text(
            json.dumps({"paper_id": "p1", "figure_id": "Plate 1", "panel_id": "1", "species": "X"})
            + "\n",
            encoding="utf-8",
        )
        (tmp_path / "b.jsonl").write_text(
            json.dumps(
                {
                    "paper_id": "p2",
                    "figure_id": "Plate 1",
                    "panel_id": "2",
                    "species": "Y",
                    "source": "manual",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        panels = load_gold_dir(tmp_path, default_source="manual")
        assert len(panels) == 2
        assert {p.source for p in panels} == {"manual"}

    def test_real_manual_gold_end_to_end(self):
        """The real data/gold_manual lane must produce non-zero matches
        against the frozen snapshot (the whole point of W0-2)."""
        from rlpe.evaluation.gold import load_gold_dir

        root = Path(__file__).resolve().parents[1]
        manual_dir = root / "data" / "gold_manual"
        snapshot = root / "data" / "baselines" / "combined_9_v17_FINAL.jsonl"
        if not manual_dir.is_dir() or not snapshot.exists():
            pytest.skip("manual gold / snapshot not present")
        rows = []
        with snapshot.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        report = self._run(rows, load_gold_dir(manual_dir, default_source="manual"))
        agg = report.aggregate
        assert agg.get("n_gold", 0) >= 700
        # The plate bridge must actually land matches — a regression to
        # the old 0% wiring is the failure this test pins.
        assert agg.get("panel_match_rate", 0) > 0.5


def _mk_gold(entries):
    from rlpe.evaluation.gold import GoldPanel

    return [
        GoldPanel(paper_id=pid, figure_id=fig, panel_id=panel, species=sp, source="manual")
        for pid, fig, panel, sp in entries
    ]


# ---------------------------------------------------------------------------
# W0-4: confidence calibration helpers
# ---------------------------------------------------------------------------


class TestCalibrationHelpers:
    def test_row_conf_sanitises(self):
        from scripts.eval.calibrate_confidence import _row_conf

        assert _row_conf({"confidence": 0.7}) == 0.7
        assert _row_conf({"confidence": "0.55"}) == 0.55
        assert _row_conf({"confidence": float("nan")}) == 0.0
        assert _row_conf({"confidence": -1.0}) == 0.0
        assert _row_conf({"confidence": 1.7}) == 1.0
        assert _row_conf({}) == 0.0

    def test_bin_index(self):
        from scripts.eval.calibrate_confidence import DEFAULT_BINS, _bin_index

        assert _bin_index(0.0, DEFAULT_BINS) == 0
        assert _bin_index(0.35, DEFAULT_BINS) == 1
        assert _bin_index(0.97, DEFAULT_BINS) == 8
        assert _bin_index(1.0, DEFAULT_BINS) == 8  # last bin inclusive

    def test_suggest_threshold_picks_highest_qualifying(self):
        from scripts.eval.calibrate_confidence import suggest_threshold

        cal = {
            "n_pred_rows": 100,
            "bins": [
                {"bin": "[0.60,0.70)", "n_pred": 30, "observed_precision": 0.995},
                {"bin": "[0.70,0.80)", "n_pred": 20, "observed_precision": 0.98},
                {"bin": "[0.90,0.95)", "n_pred": 10, "observed_precision": 1.0},
            ],
        }
        s = suggest_threshold(cal, 0.99)
        assert s["threshold"] == 0.9
        assert s["observed_precision"] == 1.0
        assert s["coverage_of_rows"] == 0.1

    def test_suggest_threshold_none_when_target_unreachable(self):
        from scripts.eval.calibrate_confidence import suggest_threshold

        cal = {
            "n_pred_rows": 10,
            "bins": [{"bin": "[0.90,0.95)", "n_pred": 5, "observed_precision": 0.9}],
        }
        assert suggest_threshold(cal, 0.99) is None


# ---------------------------------------------------------------------------
# W0-5: four-file dependency consistency (C1)
# ---------------------------------------------------------------------------


class TestDependencyConsistency:
    """pyproject / requirements.txt / environment.yml / README must
    agree on the OCR pins. Historically they drifted (README 2.6.2,
    environment.yml 2.6.0, requirements.txt missing paddlepaddle
    entirely), so a fresh install path got paddleocr with no backend."""

    @staticmethod
    def _read(name: str) -> str:
        return (Path(__file__).resolve().parents[1] / name).read_text(encoding="utf-8")

    @staticmethod
    def _req_range(req_text: str, package: str) -> str:
        for line in req_text.splitlines():
            s = line.strip()
            if s.startswith(package) and any(c in s for c in ">=<"):
                return s[len(package) :].strip()
        raise AssertionError(f"{package} not pinned in requirements.txt")

    def test_paddlepaddle_present_in_requirements(self):
        req = self._read("requirements.txt")
        rng = self._req_range(req, "paddlepaddle")
        assert "<2.7" in rng, f"paddlepaddle must be bounded <2.7, got {rng}"

    def test_pyproject_paddle_matches_requirements(self):
        pyproject = self._read("pyproject.toml")
        req = self._read("requirements.txt")
        assert "paddleocr>=2.7,<2.8" in pyproject
        assert self._req_range(req, "paddleocr") == ">=2.7.0,<2.8"

    def test_environment_paddle_within_requirements_range(self):
        env = self._read("environment.yml")
        assert "paddlepaddle==2.6.0" in env  # exact pin for its installer
        assert "paddleocr>=2.7,<2.8" in env
        req = self._read("requirements.txt")
        assert self._req_range(req, "paddlepaddle") == ">=2.6.0,<2.7"

    def test_readme_install_line_matches_requirements(self):
        readme = self._read("README.md")
        assert "paddleocr>=2.7,<2.8" in readme
        assert "paddlepaddle>=2.6,<2.7" in readme
        # the old contradictory pins must be gone
        assert "paddlepaddle==2.6.2" not in readme

    def test_pyproject_core_deps_have_upper_bounds(self):
        pyproject = self._read("pyproject.toml")
        block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
        for pkg in (
            "requests",
            "numpy",
            "opencv-python",
            "pymupdf",
            "pandas",
            "tqdm",
            "scikit-image",
        ):
            entry = next(l for l in block.splitlines() if pkg in l)
            assert "<" in entry, f"{pkg} must carry an upper bound: {entry.strip()}"
