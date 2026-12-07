"""Regression tests for prediction loading and CLI/config precedence."""

from __future__ import annotations

import json

import pytest

from rlpe.cli import _prepare_run, build_parser
from rlpe.config import PipelineConfig
from rlpe.config_io import save_config
from rlpe.evaluation import GoldPanel, evaluate, load_predictions_jsonl


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_loader_preserves_missing_figure_id_key(tmp_path):
    path = tmp_path / "pred.jsonl"
    _write_jsonl(
        path,
        [
            {"paper_id": "p1", "panel_id": "1", "species": "Genus species"},
            {
                "paper_id": "p1",
                "figure_id": None,
                "panel_id": "2",
                "species": "Other species",
            },
        ],
    )

    preds = load_predictions_jsonl(path)

    assert "figure_id" not in preds[0]
    assert preds[1]["figure_id"] is None


def test_loader_legacy_missing_figure_id_remains_wildcard(tmp_path):
    path = tmp_path / "pred.jsonl"
    _write_jsonl(
        path,
        [{"paper_id": "p1", "panel_id": "1", "species": "Genus species"}],
    )

    report = evaluate(
        load_predictions_jsonl(path),
        [GoldPanel("p1", "f1", "1", "Genus species")],
    )

    metrics = report.papers["p1"]
    assert metrics.panel_match == 1
    assert metrics.species_tp == 1
    assert metrics.species_fp == 0
    assert metrics.species_fn == 0


@pytest.mark.parametrize("figure_id", [None, ""])
def test_loader_explicit_empty_figure_id_remains_malformed(tmp_path, figure_id):
    path = tmp_path / "pred.jsonl"
    _write_jsonl(
        path,
        [
            {
                "paper_id": "p1",
                "figure_id": figure_id,
                "panel_id": "1",
                "species": "Genus species",
            }
        ],
    )

    report = evaluate(
        load_predictions_jsonl(path),
        [GoldPanel("p1", "f1", "1", "Genus species")],
    )

    metrics = report.papers["p1"]
    assert metrics.panel_match == 0
    assert metrics.species_tp == 0
    assert metrics.species_fp == 1
    assert metrics.species_fn == 1


def _config_args(tmp_path, extra_argv, config_values):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    work_dir = tmp_path / "work"
    config_path = tmp_path / "config.json"
    save_config(
        PipelineConfig(pdf_dir=pdf_dir, work_dir=work_dir, **config_values),
        config_path,
    )
    return build_parser().parse_args(
        [
            "--config",
            str(config_path),
            "--pdf-dir",
            str(pdf_dir),
            "--work-dir",
            str(work_dir),
            "--dry-run",
            *extra_argv,
        ]
    )


@pytest.mark.parametrize(
    ("flag", "value", "field", "config_value", "expected"),
    [
        ("--num-workers", "4", "num_workers", 16, 4),
        ("--min-panel-score", "0.8", "min_panel_score", 0.5, 0.8),
        (
            "--grobid-url",
            "http://localhost:8070",
            "grobid_url",
            "http://grobid.example:8070",
            "http://localhost:8070",
        ),
    ],
)
def test_explicit_cli_default_value_overrides_config(
    tmp_path, flag, value, field, config_value, expected
):
    args = _config_args(tmp_path, [flag, value], {field: config_value})

    assert _prepare_run(args) == 0
    assert getattr(args, field) == expected


def test_omitted_cli_value_uses_config(tmp_path):
    args = _config_args(tmp_path, [], {"num_workers": 16})

    assert _prepare_run(args) == 0
    assert args.num_workers == 16


def test_explicit_non_default_cli_value_overrides_config(tmp_path):
    args = _config_args(tmp_path, ["--num-workers", "8"], {"num_workers": 16})

    assert _prepare_run(args) == 0
    assert args.num_workers == 8


def test_append_option_records_explicit_values_without_mutating_default():
    parser = build_parser()

    args = parser.parse_args(["--llm-disable-stage", "1", "--llm-disable-stage", "2"])

    assert args.llm_disable_stage == [1, 2]
    assert "llm_disable_stage" in args._explicit_cli_args
    assert parser.get_default("llm_disable_stage") == []

    omitted = parser.parse_args([])
    assert omitted.llm_disable_stage == []
    assert "llm_disable_stage" not in omitted._explicit_cli_args
