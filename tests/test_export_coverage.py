"""Branch coverage for export sanitization, writers and asset copying."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from rlpe import export


def test_sanitize_handles_nested_json_values_and_special_types():
    value = {
        "nan": float("nan"),
        "inf": float("inf"),
        "numpy_float": np.float32(1.5),
        "numpy_int": np.int64(2),
        "array": np.array([1, 2]),
        "path": Path("a/b"),
        "set": {"b", "a"},
        "bytes": b"hello",
        "tuple": (1, 2),
    }
    out = export._sanitize(value)
    assert out["nan"] is None and out["inf"] is None
    assert out["numpy_float"] == 1.5
    assert out["numpy_int"] == 2
    assert out["array"] == [1, 2]
    assert out["path"] == str(Path("a/b"))
    assert out["set"] == ["a", "b"]
    assert out["bytes"] == "hello"
    assert out["tuple"] == [1, 2]


def test_sanitize_handles_to_dict_dict_and_repr_fallbacks():
    class Good:
        def to_dict(self):
            return {"ok": True}

    class Bad:
        def to_dict(self):
            raise RuntimeError("bad")

        def __init__(self):
            self.value = 3

    assert export._sanitize(Good()) == {"ok": True}
    assert export._sanitize(Bad()) == {"value": 3}
    assert export._sanitize(object()).startswith("<object object at")


def test_atomic_writers_replace_existing_files_and_cleanup_on_failure(tmp_path, monkeypatch):
    text_path = tmp_path / "nested" / "out.txt"
    export._atomic_write_text(text_path, "hello")
    assert text_path.read_text(encoding="utf-8") == "hello"
    binary_path = tmp_path / "out.bin"
    export._atomic_write_binary(binary_path, b"bytes")
    assert binary_path.read_bytes() == b"bytes"

    monkeypatch.setattr(export.os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("replace")))
    with pytest.raises(OSError, match="replace"):
        export._atomic_write_text(text_path, "new")
    assert text_path.read_text(encoding="utf-8") == "hello"
    assert not list(text_path.parent.glob("*.tmp"))


def test_flatten_for_csv_is_idempotent_and_preserves_collisions():
    row = {
        "paper_id": "p1",
        "chronostratigraphy_rank": 5,
        "metadata": {
            "chronostratigraphy_rank": 7,
            "paleodb": {"taxonomy": {"name": "Emiluvia"}},
            "review_tier": "high",
        },
    }
    first = export.flatten_for_csv(row)
    second = export.flatten_for_csv(first)
    assert first == second
    assert first["chronostratigraphy_rank"] == 5
    assert json.loads(first["_md__chronostratigraphy_rank"]) == 7
    assert json.loads(first["paleodb"])["taxonomy"]["name"] == "Emiluvia"
    assert first["review_tier"] == "high"
    assert export.flatten_for_csv({"metadata": None}) == {"metadata": None}


def test_export_writers_strip_sentinel_and_emit_expected_formats(tmp_path):
    rows = [
        {
            "paper_id": "p1",
            "species": "=danger",
            "metadata": {"paleodb": {"name": "Emiluvia"}},
        }
    ]
    jsonl = tmp_path / "out.jsonl"
    export.export_jsonl(rows, jsonl)
    payload = json.loads(jsonl.read_text(encoding="utf-8"))
    assert "__rlpe_flattened__" not in payload
    assert payload["species"] == "=danger"

    json_path = tmp_path / "out.json"
    export.export_json(rows, json_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["paper_id"] == "p1"

    csv_path = tmp_path / "out.csv"
    export.export_csv(rows, csv_path)
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\r\n" not in raw
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed[0]["species"] == "'=danger"
    assert "__rlpe_flattened__" not in parsed[0]

    empty = tmp_path / "empty.csv"
    export.export_csv([], empty)
    assert empty.read_bytes() == b"\xef\xbb\xbf"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        (True, True),
        (1.5, 1.5),
        (float("nan"), ""),
        (float("inf"), ""),
        (3, 3),
        ("=SUM(A1)", "'=SUM(A1)"),
        ("+1", "'+1"),
        ("-1", "'-1"),
        ("@x", "'@x"),
        ("\tvalue", "'\tvalue"),
        ("safe", "safe"),
    ],
)
def test_sanitise_csv_cell(value, expected):
    assert export.sanitise_csv_cell(value) == expected


def test_copy_assets_handles_missing_identical_and_conflicting_files(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src = src_dir / "panel.png"
    src.write_bytes(b"one")
    dst = tmp_path / "dst"

    rows = [{"panel_path": str(src)}, {"panel_path": str(tmp_path / "missing.png")}, {}]
    out = export.copy_assets(rows, dst)
    assert Path(out[0]["panel_path"]).read_bytes() == b"one"
    assert out[1]["panel_path"].endswith("missing.png")
    assert out[2] == {}

    again = export.copy_assets([{"panel_path": str(src)}], dst)
    assert Path(again[0]["panel_path"]).name == "panel.png"

    src.write_bytes(b"two")
    conflicted = export.copy_assets([{"panel_path": str(src)}], dst)
    assert Path(conflicted[0]["panel_path"]).name == "panel_2.png"
    reused = export.copy_assets([{"panel_path": str(src)}], dst)
    assert Path(reused[0]["panel_path"]).name == "panel_2.png"


def test_build_summary_rows_and_csv_include_geology_and_panel_count(tmp_path):
    rows = [
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "1",
            "species": "Emiluvia orea",
            "panel_path": "panel.png",
            "metadata": {
                "figure_type": "plate",
                "geology_summary": {"age": "Campanian", "formation": "Scaglia"},
                "additional_panel_paths": ["panel2.png", "panel3.png"],
            },
        },
        {"paper_id": "p2", "metadata": {}},
    ]
    summary = export.build_summary_rows(rows)
    assert summary[0]["age"] == "Campanian"
    assert summary[0]["panel_image_count"] == 3
    assert summary[1]["panel_image_count"] == 1

    path = tmp_path / "summary.csv"
    export.export_summary_csv(rows, path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed[0]["formation"] == "Scaglia"
    assert parsed[1]["paper_id"] == "p2"


def test_export_summary_xlsx_sanitizes_formula_cells(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "summary.xlsx"
    export.export_summary_xlsx([{"paper_id": "p1", "species": "=danger"}], path)
    from openpyxl import load_workbook

    sheet = load_workbook(path, read_only=True).active
    assert sheet["D2"].value == "'=danger"
