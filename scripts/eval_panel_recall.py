#!/usr/bin/env python3
"""Panel-recall gate: compare segmented panels against caption-expected counts.

Two input modes
---------------
(a) ``--run-dir <dir>`` — read an RLPE run output directory. The script
    probes (in order) ``output/matches.jsonl``, ``output/manifests/matches.jsonl``,
    ``manifests/matches.jsonl``, ``matches.jsonl``; if no matches file exists
    it falls back to ``manifests/run_output.json`` (plus the equivalent
    ``output/...`` locations). Per figure, the caption is parsed with
    ``rlpe.segmentation.count_expected_panels_from_caption`` to obtain the
    expected count; the actual panel count is deduplicated by
    ``panel_index`` / ``pipeline_panel_index``, then ``panel_path``, then
    ``panel_id``. Recall per figure is ``min(recalled / expected, 1.0)``.

(b) ``--expectations <path.json>`` — fixture mode:
    ``{"figures": [{"figure_id": ..., "caption": ...,
                     "expected_count": N, "panels": [...]}, ...]}``
    ``expected_count`` is optional (falls back to caption parsing);
    ``panels`` may be a list (len is used) or an integer.

Output
------
Prints a per-figure table followed by a summary JSON object
(``mean_recall`` is the gate metric; ``micro_recall`` is reported too).
``--json-out`` additionally writes the summary JSON to a file.

Exit codes
----------
0 = pass (or no scorable figures), 1 = mean recall below ``--min-recall``
(default 0.8), 2 = input error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.segmentation import count_expected_panels_from_caption  # noqa: E402

_MATCHES_CANDIDATES = (
    "output/matches.jsonl",
    "output/manifests/matches.jsonl",
    "manifests/matches.jsonl",
    "matches.jsonl",
)
_RUN_OUTPUT_CANDIDATES = (
    "manifests/run_output.json",
    "output/manifests/run_output.json",
    "output/run_output.json",
    "run_output.json",
)


def _to_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_pseudo_figure(figure_id: str) -> bool:
    return not figure_id or figure_id.startswith("_")


def _is_range_chart_row(row: dict[str, Any]) -> bool:
    meta = row.get("metadata")
    if isinstance(meta, dict):
        if meta.get("figure_type") == "range_chart":
            return True
        if meta.get("extraction_source") == "range_chart":
            return True
        if meta.get("extraction_method") == "range_chart_vision":
            return True
    return row.get("figure_type") == "range_chart"


def _panel_identity(row: dict[str, Any]) -> tuple[str, Any] | None:
    panel_index = row.get("panel_index")
    if panel_index is None:
        panel_index = row.get("pipeline_panel_index")
    if panel_index is not None and str(panel_index).strip() != "":
        return ("panel_index", str(panel_index))
    panel_path = row.get("panel_path")
    if isinstance(panel_path, str) and panel_path.strip():
        return ("panel_path", panel_path.strip())
    panel_id = row.get("panel_id")
    if panel_id is not None and str(panel_id).strip() != "":
        return ("panel_id", str(panel_id))
    return None


def _caption_from_row(row: dict[str, Any]) -> str:
    for key in ("caption_text", "caption_snippet", "caption"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for key in ("caption_text", "caption", "caption_snippet"):
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _figures_from_matches_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        figure_id = str(row.get("figure_id") or "").strip()
        if _is_pseudo_figure(figure_id) or _is_range_chart_row(row):
            continue
        paper_id = str(row.get("paper_id") or "").strip()
        key = (paper_id, figure_id)
        entry = groups.setdefault(
            key,
            {
                "paper_id": paper_id,
                "figure_id": figure_id,
                "caption": "",
                "panel_keys": set(),
                "row_count": 0,
            },
        )
        if not entry["caption"]:
            caption = _caption_from_row(row)
            if caption:
                entry["caption"] = caption
        identity = _panel_identity(row)
        if identity is None:
            identity = ("row", entry["row_count"])
        entry["panel_keys"].add(identity)
        entry["row_count"] += 1
    return [
        {
            "paper_id": entry["paper_id"],
            "figure_id": entry["figure_id"],
            "caption": entry["caption"],
            "recalled_count": len(entry["panel_keys"]),
        }
        for entry in groups.values()
    ]


def _figures_from_run_output(data: dict[str, Any]) -> list[dict[str, Any]]:
    figures = data.get("figures")
    panels = data.get("panels")
    figure_list = figures if isinstance(figures, list) else []
    panel_list = panels if isinstance(panels, list) else []
    entries: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []

    def _ensure(paper_id: str, figure_id: str) -> dict[str, Any]:
        key = (paper_id, figure_id)
        entry = entries.get(key)
        if entry is None:
            entry = {
                "paper_id": paper_id,
                "figure_id": figure_id,
                "caption": "",
                "panel_keys": set(),
                "row_count": 0,
            }
            entries[key] = entry
            order.append(key)
        return entry

    for fig in figure_list:
        if not isinstance(fig, dict):
            continue
        figure_id = str(fig.get("figure_id") or "").strip()
        if _is_pseudo_figure(figure_id) or _is_range_chart_row(fig):
            continue
        paper_id = str(fig.get("paper_id") or "").strip()
        entry = _ensure(paper_id, figure_id)
        caption = fig.get("caption")
        if isinstance(caption, str) and caption.strip() and not entry["caption"]:
            entry["caption"] = caption.strip()

    for row in panel_list:
        if not isinstance(row, dict) or _is_range_chart_row(row):
            continue
        figure_id = str(row.get("figure_id") or "").strip()
        if _is_pseudo_figure(figure_id):
            continue
        paper_id = str(row.get("paper_id") or "").strip()
        entry = _ensure(paper_id, figure_id)
        if not entry["caption"]:
            caption = _caption_from_row(row)
            if caption:
                entry["caption"] = caption
        identity = _panel_identity(row)
        if identity is None:
            identity = ("row", entry["row_count"])
        entry["panel_keys"].add(identity)
        entry["row_count"] += 1

    return [
        {
            "paper_id": entries[key]["paper_id"],
            "figure_id": entries[key]["figure_id"],
            "caption": entries[key]["caption"],
            "recalled_count": len(entries[key]["panel_keys"]),
        }
        for key in order
    ]


def _first_existing(base: Path, relatives: tuple[str, ...]) -> Path | None:
    for rel in relatives:
        candidate = base / rel
        if candidate.is_file():
            return candidate
    return None


def load_figures_from_run_dir(run_dir: Path) -> list[dict[str, Any]]:
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"run-dir is not a directory: {run_dir}")
    matches_path = _first_existing(run_dir, _MATCHES_CANDIDATES)
    if matches_path is not None:
        return _figures_from_matches_rows(_load_jsonl(matches_path))
    run_output_path = _first_existing(run_dir, _RUN_OUTPUT_CANDIDATES)
    if run_output_path is not None:
        try:
            data = json.loads(run_output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {run_output_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{run_output_path} must contain a JSON object")
        return _figures_from_run_output(data)
    tried = ", ".join(_MATCHES_CANDIDATES + _RUN_OUTPUT_CANDIDATES)
    raise FileNotFoundError(f"no matches.jsonl or run_output.json under {run_dir} (tried: {tried})")


def load_figures_from_expectations(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"expectations file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("figures"), list):
        raise ValueError("expectations JSON must be an object with a 'figures' list")
    figures: list[dict[str, Any]] = []
    for idx, item in enumerate(data["figures"]):
        if not isinstance(item, dict):
            continue
        figure_id = str(item.get("figure_id") or f"figure_{idx}")
        caption = item.get("caption")
        caption = caption if isinstance(caption, str) else ""
        expected = _to_int(item.get("expected_count"))
        if expected is None:
            expected = count_expected_panels_from_caption(caption)
        panels = item.get("panels")
        if isinstance(panels, list):
            recalled = len(panels)
        elif isinstance(panels, int) and not isinstance(panels, bool):
            recalled = panels
        else:
            recalled = _to_int(item.get("recalled_count")) or 0
        figures.append(
            {
                "paper_id": str(item.get("paper_id") or ""),
                "figure_id": figure_id,
                "caption": caption,
                "expected_count": expected,
                "recalled_count": max(0, int(recalled)),
            }
        )
    return figures


def score_figures(figures: list[dict[str, Any]], min_recall: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for fig in figures:
        caption = fig.get("caption") if isinstance(fig.get("caption"), str) else ""
        expected = _to_int(fig.get("expected_count"))
        if expected is None:
            expected = count_expected_panels_from_caption(caption)
        if expected is not None and expected <= 0:
            expected = None
        recalled = _to_int(fig.get("recalled_count"))
        if recalled is None:
            recalled = 0
        recalled = max(0, recalled)
        if expected is None:
            recall: float | None = None
            status = "unknown"
        else:
            recall = round(min(recalled / expected, 1.0), 6)
            if recalled == expected:
                status = "ok"
            elif recalled < expected:
                status = "under"
            else:
                status = "over"
        rows.append(
            {
                "paper_id": str(fig.get("paper_id") or ""),
                "figure_id": str(fig.get("figure_id") or ""),
                "caption": caption,
                "expected_count": expected,
                "recalled_count": recalled,
                "recall": recall,
                "status": status,
            }
        )
    scored = [row for row in rows if row["recall"] is not None]
    mean_recall: float | None = None
    micro_recall: float | None = None
    passed: bool | None = None
    below: list[str] = []
    if scored:
        mean_recall = round(sum(row["recall"] for row in scored) / len(scored), 6)
        expected_total = sum(int(row["expected_count"]) for row in scored)
        capped_total = sum(
            min(int(row["recalled_count"]), int(row["expected_count"])) for row in scored
        )
        micro_recall = round(capped_total / expected_total, 6) if expected_total > 0 else None
        below = [row["figure_id"] for row in scored if row["recall"] < min_recall]
        passed = mean_recall >= min_recall
    return {
        "schema": "rlpe.panel_recall.v1",
        "min_recall": min_recall,
        "figures_total": len(rows),
        "figures_scored": len(scored),
        "figures_unparsed": len(rows) - len(scored),
        "mean_recall": mean_recall,
        "micro_recall": micro_recall,
        "passed": passed,
        "below_threshold": below,
        "figures": rows,
    }


def _format_table(summary: dict[str, Any]) -> str:
    header = f"{'figure_id':<32} {'expected':>8} {'recalled':>8} {'recall':>8}  status"
    lines = [header, "-" * len(header)]
    for row in summary["figures"]:
        expected = "-" if row["expected_count"] is None else str(row["expected_count"])
        recall = "-" if row["recall"] is None else f"{row['recall']:.3f}"
        lines.append(
            f"{row['figure_id'][:32]:<32} {expected:>8} {row['recalled_count']:>8} "
            f"{recall:>8}  {row['status']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate panel segmentation recall against caption-expected panel counts."
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="RLPE run output directory")
    parser.add_argument(
        "--expectations",
        type=Path,
        default=None,
        help="fixture JSON with expected panel counts",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.8,
        help="minimum mean per-figure recall (default: 0.8)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="optional summary JSON output")
    args = parser.parse_args(argv)
    if (args.run_dir is None) == (args.expectations is None):
        parser.error("provide exactly one of --run-dir or --expectations")
    try:
        if args.run_dir is not None:
            figures = load_figures_from_run_dir(args.run_dir)
            source = str(args.run_dir)
        else:
            figures = load_figures_from_expectations(args.expectations)
            source = str(args.expectations)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary = score_figures(figures, args.min_recall)
    summary["source"] = source
    print(_format_table(summary))
    print()
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    print(payload)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    if summary["passed"] is None:
        return 0
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
