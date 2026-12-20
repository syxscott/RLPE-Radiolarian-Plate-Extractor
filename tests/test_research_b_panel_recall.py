"""Research B: panel recall supplementation + caption expected-count parsing.

Covers:
  - `count_expected_panels_from_caption` parsing rules and edge cases;
  - `PanelSegmenter.segment_image(..., expected_count=N)` projection-gap
    supplementation on a synthetic 2x2 grid whose merged blob is returned
    as a single panel by the default OpenCV path;
  - `expected_count=None` legacy behaviour and `last_diagnostics` statuses;
  - `scripts/eval_panel_recall.py` fixture mode and run-dir metrics/exit codes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rlpe.segmentation import (  # noqa: E402
    PanelSegmenter,
    SegmentationConfig,
    count_expected_panels_from_caption,
)

SCRIPT = REPO_ROOT / "scripts" / "eval_panel_recall.py"
FIXTURE_EXPECTATIONS = (
    REPO_ROOT / "tests" / "fixtures" / "panel_recall" / "synthetic_expectations.json"
)


# ---------------------------------------------------------------------------
# caption parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("Fig. 5 (a-f). Radiolarians from sample X.", 6),
        ("Fig. 5. Radiolarians (a–f).", 6),
        ("Fig. 5 (a—f) Radiolaria.", 6),
        ("Fig. 5 (a,b,c) Radiolaria.", 3),
        ("Fig. 5. 1-6. Radiolaria.", 6),
        ("Fig. 5. A-C. Radiolaria.", 3),
        ("pl. 1, figs 1-6. Radiolaria.", 6),
        ("Explanation of Plate 4. figs 1–5. Radiolarians.", 5),
        ("Fig. 5. (A–C, E) Radiolaria.", 4),
        ("Fig. 5. (1-3, 5)", 4),
        ("Fig. 5. (a, a, b)", 2),
        ("Fig. 5. (a) Genus species; (b) Genus other; (c) Genus three.", 3),
        ("Fig. 5. 1, 2, 3: Genus species", 3),
        ("Figs 1, 2, 3. Radiolaria.", 3),
    ],
)
def test_count_expected_panels_parses_enumerations(caption: str, expected: int) -> None:
    assert count_expected_panels_from_caption(caption) == expected


@pytest.mark.parametrize(
    "caption",
    [
        "",
        "   ",
        "(Fig. 9A)",
        "Fig. 9A. Single species.",
        "Fig. 5. Radiolaria from the Permian.",
        "Fig. 2. Range chart of zones 1-6.",
        "Fig. 5. Genus A. Species one. Genus B. Species two.",
        "Fig. 5 (a) only one label",
    ],
)
def test_count_expected_panels_returns_none_when_not_an_enumeration(caption: str) -> None:
    assert count_expected_panels_from_caption(caption) is None


def test_count_expected_panels_none_and_non_string_inputs() -> None:
    assert count_expected_panels_from_caption(None) is None  # type: ignore[arg-type]


def test_count_expected_panels_dedupes_and_caps() -> None:
    assert count_expected_panels_from_caption("Fig. 5 (A-Z, a-z)") == 26
    assert count_expected_panels_from_caption("Fig. 5 (a-z)") == 26
    assert count_expected_panels_from_caption("Fig. 5 (1-50)") == 30


# ---------------------------------------------------------------------------
# segmentation expected_count supplementation
# ---------------------------------------------------------------------------


def _make_2x2_connected_grid(size: int = 520, radius: int = 32, line: int = 3) -> np.ndarray:
    """Synthetic 2x2 grid of dark circles connected by thin lines.

    The connectors make the Otsu CC a single merged blob while the circles are
    too small for the enhanced path's 80 px short-side filter, so the default
    OpenCV segmentation returns 1 panel for an image with 4 clear quadrants.
    All data is synthetic; no real paper image is used.
    """
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    c1, c2 = size // 4, size - size // 4
    centers = [(c1, c1), (c2, c1), (c1, c2), (c2, c2)]
    for cx, cy in centers:
        cv2.circle(img, (cx, cy), radius, (30, 30, 30), -1)
    for y in (c1, c2):
        cv2.line(img, (c1, y), (c2, y), (30, 30, 30), line)
    for x in (c1, c2):
        cv2.line(img, (x, c1), (x, c2), (30, 30, 30), line)
    return img


def _make_2x2_separate_blobs(size: int = 520, radius: int = 50) -> np.ndarray:
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    c1, c2 = size // 4, size - size // 4
    for cx, cy in ((c1, c1), (c2, c1), (c1, c2), (c2, c2)):
        cv2.circle(img, (cx, cy), radius, (30, 30, 30), -1)
    return img


def test_expected_count_supplements_merged_2x2_grid_to_four() -> None:
    img = _make_2x2_connected_grid()
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    baseline = seg.segment_image(img)
    assert len(baseline) < 4, (
        f"fixture should start under-segmented, got {len(baseline)}: {[p.bbox for p in baseline]}"
    )
    assert seg.last_diagnostics["status"] == "unknown"
    assert seg.last_diagnostics["expected_count"] is None

    panels = seg.segment_image(img, expected_count=4)
    assert len(panels) == 4, (
        f"expected 4 supplemented panels, got {len(panels)}: "
        f"{[(p.bbox, p.metadata) for p in panels]}"
    )
    diag = seg.last_diagnostics
    assert diag["expected_count"] == 4
    assert diag["recalled_count"] == 4
    assert diag["status"] == "ok"
    assert diag["split_added"] == 4 - len(baseline)
    assert diag["method"].endswith("+projection_gap_split")

    h, w = img.shape[:2]
    img_area = h * w
    c1, c2 = w // 4, w - w // 4
    centers = [(c1, c1), (c2, c1), (c1, c2), (c2, c2)]
    for panel in panels:
        x, y, bw, bh = panel.bbox
        assert 0 <= x <= w and 0 <= y <= h
        assert x + bw <= w and y + bh <= h
        assert bw >= 40 and bh >= 40
        assert bw * bh >= 2500
        assert bw * bh < img_area * 0.2
        assert 0.0 < panel.score <= 1.0
        assert panel.metadata.get("method") == "projection_gap_split"
        assert panel.metadata.get("split_axis") in {"vertical", "horizontal"}
    # Each quadrant's circle centre must belong to a distinct supplemented panel.
    matched_centers = set()
    for cx, cy in centers:
        owners = [
            i
            for i, p in enumerate(panels)
            if p.bbox[0] <= cx < p.bbox[0] + p.bbox[2] and p.bbox[1] <= cy < p.bbox[1] + p.bbox[3]
        ]
        assert len(owners) == 1, f"centre {(cx, cy)} covered by {owners}"
        matched_centers.add(owners[0])
    assert matched_centers == {0, 1, 2, 3}


def test_expected_count_none_is_identical_to_legacy_call() -> None:
    img = _make_2x2_connected_grid()
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    legacy = seg.segment_image(img)
    legacy_diag = dict(seg.last_diagnostics)
    explicit_none = seg.segment_image(img, expected_count=None)
    assert [p.bbox for p in explicit_none] == [p.bbox for p in legacy]
    assert [p.metadata for p in explicit_none] == [p.metadata for p in legacy]
    assert [p.score for p in explicit_none] == [p.score for p in legacy]
    assert seg.last_diagnostics == legacy_diag
    assert seg.last_diagnostics["status"] == "unknown"
    assert seg.last_diagnostics["expected_count"] is None


def test_expected_count_over_does_not_merge() -> None:
    img = _make_2x2_separate_blobs()
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    baseline = seg.segment_image(img)
    assert len(baseline) == 4
    panels = seg.segment_image(img, expected_count=2)
    assert len(panels) == len(baseline)
    assert [p.bbox for p in panels] == [p.bbox for p in baseline]
    diag = seg.last_diagnostics
    assert diag["expected_count"] == 2
    assert diag["recalled_count"] == 4
    assert diag["status"] == "over"
    assert diag["split_added"] == 0
    assert diag["method"] == "opencv"


def test_expected_count_under_when_no_more_split_possible() -> None:
    img = _make_2x2_connected_grid()
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    baseline = seg.segment_image(img)
    panels = seg.segment_image(img, expected_count=10)
    assert len(panels) == 4
    diag = seg.last_diagnostics
    assert diag["expected_count"] == 10
    assert diag["recalled_count"] == 4
    assert diag["status"] == "under"
    assert diag["split_added"] == 4 - len(baseline)


def test_expected_count_non_positive_behaves_as_unknown() -> None:
    img = _make_2x2_connected_grid()
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    baseline = seg.segment_image(img)
    panels = seg.segment_image(img, expected_count=0)
    assert [p.bbox for p in panels] == [p.bbox for p in baseline]
    assert seg.last_diagnostics["status"] == "unknown"
    assert seg.last_diagnostics["expected_count"] is None


def test_expected_count_seeds_full_image_when_classical_returns_empty(monkeypatch) -> None:
    img = _make_2x2_connected_grid()
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    monkeypatch.setattr(seg, "_segment_with_opencv", lambda image: [])
    panels = seg.segment_image(img, expected_count=4)
    assert len(panels) == 4
    assert all(p.metadata.get("method") == "projection_gap_split" for p in panels)
    assert seg.last_diagnostics["status"] == "ok"
    assert seg.last_diagnostics["split_added"] == 4


def test_segment_path_forwards_expected_count(tmp_path: Path) -> None:
    img = _make_2x2_connected_grid()
    img_path = tmp_path / "synthetic_grid.png"
    assert cv2.imwrite(str(img_path), img)
    seg = PanelSegmenter(SegmentationConfig(use_sam2=False))
    panels = seg.segment(img_path, expected_count=4)
    assert len(panels) == 4
    assert seg.last_diagnostics["status"] == "ok"
    assert seg.last_diagnostics["recalled_count"] == 4


# ---------------------------------------------------------------------------
# scripts/eval_panel_recall.py
# ---------------------------------------------------------------------------


def _run_script(args: list[str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def test_eval_script_fixture_mode_metrics_and_exit_codes(tmp_path: Path) -> None:
    out_pass = tmp_path / "summary_pass.json"
    proc = _run_script(
        [
            "--expectations",
            str(FIXTURE_EXPECTATIONS),
            "--min-recall",
            "0.8",
            "--json-out",
            str(out_pass),
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(out_pass.read_text(encoding="utf-8"))
    by_id = {row["figure_id"]: row for row in summary["figures"]}
    assert summary["figures_total"] == 3
    assert summary["figures_scored"] == 2
    assert summary["figures_unparsed"] == 1
    assert by_id["synthetic_fig_1"]["expected_count"] == 4
    assert by_id["synthetic_fig_1"]["recalled_count"] == 3
    assert by_id["synthetic_fig_1"]["recall"] == pytest.approx(0.75)
    assert by_id["synthetic_fig_1"]["status"] == "under"
    assert by_id["synthetic_fig_2"]["expected_count"] == 6
    assert by_id["synthetic_fig_2"]["recall"] == pytest.approx(1.0)
    assert by_id["synthetic_fig_2"]["status"] == "ok"
    assert by_id["synthetic_fig_3"]["expected_count"] is None
    assert by_id["synthetic_fig_3"]["recall"] is None
    assert by_id["synthetic_fig_3"]["status"] == "unknown"
    assert summary["mean_recall"] == pytest.approx(0.875)
    assert summary["passed"] is True
    assert "synthetic_fig_1" in summary["below_threshold"]
    assert "synthetic_fig_2" not in summary["below_threshold"]

    out_fail = tmp_path / "summary_fail.json"
    proc_fail = _run_script(
        [
            "--expectations",
            str(FIXTURE_EXPECTATIONS),
            "--min-recall",
            "0.95",
            "--json-out",
            str(out_fail),
        ],
        tmp_path,
    )
    assert proc_fail.returncode == 1, proc_fail.stderr + proc_fail.stdout
    summary_fail = json.loads(out_fail.read_text(encoding="utf-8"))
    assert summary_fail["passed"] is False
    assert "synthetic_fig_1" in summary_fail["below_threshold"]


def test_eval_script_expectations_parses_caption_when_count_missing(tmp_path: Path) -> None:
    expectations = tmp_path / "expectations.json"
    expectations.write_text(
        json.dumps(
            {
                "figures": [
                    {"figure_id": "f1", "caption": "Fig. 7 (a-d).", "panels": ["1", "2", "3", "4"]},
                    {"figure_id": "f2", "caption": "pl. 1, figs 1-6.", "panels": 3},
                    {"figure_id": "f3", "caption": "Fig. 8. plain caption", "panels": ["1"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "summary.json"
    proc = _run_script(
        [
            "--expectations",
            str(expectations),
            "--min-recall",
            "0.7",
            "--json-out",
            str(out_json),
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    by_id = {row["figure_id"]: row for row in summary["figures"]}
    assert by_id["f1"]["expected_count"] == 4
    assert by_id["f1"]["recall"] == pytest.approx(1.0)
    assert by_id["f2"]["expected_count"] == 6
    assert by_id["f2"]["recall"] == pytest.approx(0.5)
    assert by_id["f3"]["expected_count"] is None
    assert summary["mean_recall"] == pytest.approx(0.75)
    assert proc.returncode == 0


def test_eval_script_run_dir_matches_jsonl(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    rows = [
        {"paper_id": "p1", "figure_id": "figA", "caption_text": "Fig. 3 (a-f).", "panel_index": 0},
        {"paper_id": "p1", "figure_id": "figA", "caption_text": "Fig. 3 (a-f).", "panel_index": 1},
        {"paper_id": "p1", "figure_id": "figA", "caption_text": "Fig. 3 (a-f).", "panel_index": 2},
        {"paper_id": "p1", "figure_id": "figA", "caption_text": "Fig. 3 (a-f).", "panel_index": 3},
        {"paper_id": "p1", "figure_id": "figA", "caption_text": "Fig. 3 (a-f).", "panel_index": 3},
        {"paper_id": "p1", "figure_id": "figB", "caption_text": "Fig. 4 (a,b).", "panel_index": 0},
        {"paper_id": "p1", "figure_id": "figB", "caption_text": "Fig. 4 (a,b).", "panel_index": 1},
        {"paper_id": "p1", "figure_id": "_ingestion_stub", "caption_text": "Fig. 1 (a-d)."},
    ]
    (out_dir / "matches.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "run_summary.json"
    proc = _run_script(
        ["--run-dir", str(tmp_path), "--min-recall", "0.8", "--json-out", str(out_json)],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    by_id = {row["figure_id"]: row for row in summary["figures"]}
    assert set(by_id) == {"figA", "figB"}
    assert by_id["figA"]["expected_count"] == 6
    assert by_id["figA"]["recalled_count"] == 4
    assert by_id["figA"]["recall"] == pytest.approx(4 / 6)
    assert by_id["figB"]["recalled_count"] == 2
    assert by_id["figB"]["recall"] == pytest.approx(1.0)
    assert summary["mean_recall"] == pytest.approx((4 / 6 + 1.0) / 2)

    proc_fail = _run_script(
        ["--run-dir", str(tmp_path), "--min-recall", "0.9"],
        tmp_path,
    )
    assert proc_fail.returncode == 1


def test_eval_script_run_dir_run_output_json(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    run_output = {
        "schema_version": "1.4.0",
        "figures": [
            {"paper_id": "p1", "figure_id": "figX", "caption": "Fig. 5 (a-f)."},
            {"paper_id": "p1", "figure_id": "figY", "caption": "pl. 1, figs 1-6."},
            {"paper_id": "p1", "figure_id": "figZ", "caption": "Fig. 6 (a-d)."},
        ],
        "panels": [
            *[
                {
                    "paper_id": "p1",
                    "figure_id": "figX",
                    "panel_id": str(i),
                    "pipeline_panel_index": i,
                }
                for i in range(4)
            ],
            *[
                {
                    "paper_id": "p1",
                    "figure_id": "figY",
                    "panel_id": str(i),
                    "panel_path": f"p/{i}.png",
                }
                for i in range(6)
            ],
        ],
    }
    (manifests / "run_output.json").write_text(json.dumps(run_output), encoding="utf-8")
    out_json = tmp_path / "ro_summary.json"
    proc = _run_script(
        ["--run-dir", str(tmp_path), "--min-recall", "0.5", "--json-out", str(out_json)],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    by_id = {row["figure_id"]: row for row in summary["figures"]}
    assert by_id["figX"]["recalled_count"] == 4
    assert by_id["figX"]["expected_count"] == 6
    assert by_id["figY"]["recalled_count"] == 6
    assert by_id["figY"]["recall"] == pytest.approx(1.0)
    assert by_id["figZ"]["recalled_count"] == 0
    assert by_id["figZ"]["recall"] == pytest.approx(0.0)
    expected_mean = (min(4 / 6, 1.0) + 1.0 + 0.0) / 3
    assert summary["mean_recall"] == pytest.approx(expected_mean)
