"""2026-10-21 production/ 目录 7 个已确认 bug 的回归测试。

覆盖:
  B1 dedup_panels.py        分组键缺 figure_id → 跨图版同号面板被合并(丢物种)
  B2 vision_rescue/quality_gate.py  setdefault 不升级 needs_review → 未复核数据进 clean 交付物
  B3 gbdb_prep/gbdb_export.py       未验证种 binom 为空 → 同属不同种折叠成一条
  B4 export_common.py               bbox_xyxy 的 swap 防御无效(宽度被当左边界)
  B5 clean_geology_offline.py       非字符串 locality 崩溃 + 输出截断
  B6 join_llm_verdicts.py           缺 key 崩溃 + 旧版本文件留盘
  B7 export_csv.py / build_final_dataset.py  NaN/Inf 透传进交付物

约定:production/ 脚本是独立离线脚本(硬编码生产机路径),测试按
tests/test_export_layer_2026_09_26.py 的既有做法用 importlib 按路径
加载,再把模块级路径常量重定向到 tmp 沙箱 —— 不依赖真实生产机路径。
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PROD_DIR = REPO / "production"
GOLD_BANDINI = REPO / "data" / "gold" / "bandini2011.jsonl"


def _load(mod_name: str, rel_path: str):
    """按路径加载 production/ 脚本(不污染 sys.path)。"""
    spec = importlib.util.spec_from_file_location(mod_name, PROD_DIR / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _production_import_env(*argv):
    """临时把 production/ 放进 sys.path 并改写 sys.argv。

    export_csv.py 顶层 ``from export_common import ...`` 需要 production/
    在 sys.path 上;它还在导入期读 sys.argv 决定输出目录(否则会在
    生产机路径下建目录)。退出时恢复原状并清掉临时注册的模块。
    """
    old_argv = list(sys.argv)
    old_path = list(sys.path)
    had_ec = "export_common" in sys.modules
    old_ec = sys.modules.get("export_common")
    sys.argv = list(argv)
    sys.path.insert(0, str(PROD_DIR / "export"))
    try:
        yield
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        if had_ec:
            sys.modules["export_common"] = old_ec
        else:
            sys.modules.pop("export_common", None)


def _load_export_csv(out_dir: Path):
    """加载 export_csv.py(导入期副作用全部指向沙箱目录)。"""
    with _production_import_env("export_csv.py", str(out_dir / "src.jsonl"), str(out_dir)):
        return _load("prod_export_csv", "export/export_csv.py")


def _write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _read_jsonl(path: Path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


# --------------------------------------------------------------------------
# B1 — dedup_panels.py:分组键必须是 (paper_id, figure_id, panel_id)
# --------------------------------------------------------------------------


class TestB1DedupGroupKey:
    """同一 paper 下不同 plate 复用同一 panel_id 是常规形态。

    只按 (paper_id, panel_id) 分组会把不同图版的同号面板当成同一块
    合并:实测 gold bandini2011(273 行)只剩 42 组,147 个不同物种被压成
    29 个 —— 丢 118 个物种。
    """

    @staticmethod
    def _run(tmp_path, src: Path):
        mod = _load("prod_dedup_panels_b1", "dataset/dedup_panels.py")
        out = tmp_path / "matches_deduped.jsonl"
        report = tmp_path / "dedup_report.json"
        mod.SRC, mod.OUT, mod.REPORT = src, out, report
        mod.main()
        return _read_jsonl(out), json.loads(report.read_text(encoding="utf-8"))

    def test_same_panel_id_in_different_figures_stays_separate(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        _write_jsonl(
            src,
            [
                {
                    "paper_id": "p1",
                    "figure_id": "figA",
                    "panel_id": "8",
                    "species": "Alpha undulata",
                },
                {
                    "paper_id": "p1",
                    "figure_id": "figB",
                    "panel_id": "8",
                    "species": "Beta undulata",
                },
            ],
        )
        rows, report = self._run(tmp_path, src)
        assert len(rows) == 2, "不同 figure_id 的同号 panel 不得被合并"
        assert {r["species"] for r in rows} == {"Alpha undulata", "Beta undulata"}
        assert report["n_unique_panels"] == 2

    def test_gold_bandini_keeps_every_species(self, tmp_path):
        """端到端用仓库自带 gold 数据复现 B1 的 118 个物种丢失。"""
        assert GOLD_BANDINI.exists(), "缺少 gold 数据,无法复现 B1"
        rows, report = self._run(tmp_path, GOLD_BANDINI)
        assert len(rows) == 273
        assert report["n_unique_panels"] == 273, "分组数必须等于行数(figure_id 唯一)"
        assert len({r["species"] for r in rows}) == 147, "147 个物种必须全部保留"
        # 同一个 panel_id 横跨多个 figure_id,不能再被当成一块面板
        p8 = [r for r in rows if r.get("panel_id") == "8"]
        assert len({r["figure_id"] for r in p8}) > 1

    def test_real_duplicates_within_one_panel_still_merged(self, tmp_path):
        """同一 (paper, figure, panel) 的多 attempt 仍然只保留一行。"""
        src = tmp_path / "matches.jsonl"
        _write_jsonl(
            src,
            [
                {
                    "paper_id": "p1",
                    "figure_id": "figA",
                    "panel_id": "8",
                    "species": "Alpha undulata",
                    "panel_path": "/tmp/a.png",
                    "bbox": [0, 0, 10, 10],
                    "confidence": 0.9,
                },
                {
                    "paper_id": "p1",
                    "figure_id": "figA",
                    "panel_id": "8",
                    "species": "Alpha undulata",
                    "panel_path": "/tmp/b.png",
                    "bbox": [0, 0, 5, 5],
                    "confidence": 0.2,
                },
            ],
        )
        rows, report = self._run(tmp_path, src)
        assert len(rows) == 1
        assert report["n_panels_with_merges"] == 1


# --------------------------------------------------------------------------
# B2 — vision_rescue/quality_gate.py:门禁判定必须赢过先写入的 False
# --------------------------------------------------------------------------


class TestB2QualityGateNeedsReview:
    """setdefault 只在键不存在时写入 —— 已被写成 False 的行不会被升级。"""

    @staticmethod
    def _run(mod, rows, tmp_path):
        src = tmp_path / "in.jsonl"
        _write_jsonl(src, rows)
        out = tmp_path / "out.jsonl"
        report = tmp_path / "report.json"
        mod.SRC, mod.OUT, mod.REPORT = src, out, report
        mod.main()
        return _read_jsonl(out)

    @staticmethod
    def _mod():
        mod = _load("prod_quality_gate_b2", "vision_rescue/quality_gate.py")
        mod.CANON_SET = {"pseudodictyomitra"}
        mod.NO_SET = {"fugus"}
        return mod

    def test_non_radiolarian_taxon_overrides_false(self, tmp_path):
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Fugus bogus",
                "caption_snippet": "x" * 60,
                "metadata": {"needs_review": False},
            }
        ]
        out = self._run(self._mod(), rows, tmp_path)
        assert out[0]["metadata"]["needs_review"] is True, "门禁命中必须覆盖 False"
        assert "non_radiolarian_taxon" in out[0]["metadata"]["review_reasons"]

    def test_suspect_non_radiolarian_overrides_false(self, tmp_path):
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Barus foo",
                "caption_snippet": "x" * 60,
                "metadata": {"needs_review": False},
            }
        ]
        out = self._run(self._mod(), rows, tmp_path)
        assert out[0]["metadata"]["needs_review"] is True
        assert "suspect_non_radiolarian" in out[0]["metadata"]["review_reasons"]

    def test_text_page_crop_overrides_false(self, tmp_path):
        PIL = pytest.importorskip("PIL.Image")
        img = tmp_path / "page.png"
        PIL.new("L", (100, 100), 255).save(img)
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Pseudodictyomitra sp",
                "panel_path": str(img),
                "caption_snippet": "x" * 60,
                "metadata": {"needs_review": False},
            }
        ]
        out = self._run(self._mod(), rows, tmp_path)
        assert out[0]["metadata"]["needs_review"] is True
        assert "text_page_crop" in out[0]["metadata"]["review_reasons"]

    def test_gate_silent_rows_keep_their_false(self, tmp_path):
        """反向对照:门禁未命中的行不得被误升级。"""
        rows = [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "1",
                "species": "Pseudodictyomitra sp",
                "caption_snippet": "x" * 60,
                "metadata": {"needs_review": False},
            }
        ]
        out = self._run(self._mod(), rows, tmp_path)
        assert out[0]["metadata"]["needs_review"] is False

    def test_mark_needs_review_keeps_existing_list_shape(self):
        mod = self._mod()
        md = {"needs_review": ["low_confidence"]}
        mod.mark_needs_review(md)
        assert md["needs_review"] == ["low_confidence"]
        md = {"needs_review": False}
        mod.mark_needs_review(md)
        assert md["needs_review"] is True
        md = {}
        mod.mark_needs_review(md)
        assert md["needs_review"] is True


# --------------------------------------------------------------------------
# B3 — gbdb_prep/gbdb_export.py:未验证种不得被折叠
# --------------------------------------------------------------------------


class TestB3GbdbOccurrences:
    """binom_norm 在种加词未验证时是空串,同属不同种会被折叠成一条。"""

    @staticmethod
    def _mod(tmp_path):
        mod = _load("prod_gbdb_export_b3", "gbdb_prep/gbdb_export.py")
        prep = tmp_path / "prep"
        prep.mkdir(parents=True, exist_ok=True)
        (prep / "mapping_final.json").write_text(
            json.dumps(
                {
                    "mapping": {
                        "Pseudodictyomitra": {
                            "verdict": "resolved_radiolarian",
                            "accepted": "Pseudodictyomitra",
                            "source": "manual",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        mod.PREP = prep
        # 2026-11-24: the export is gated on emit_band by default; this
        # test pins the legacy tier-only dedup behaviour.
        mod.ALLOW_UNVERIFIED = True
        return mod

    @staticmethod
    def _rows():
        out = []
        for i, sp in enumerate(
            [
                "Pseudodictyomitra undulata",
                "Pseudodictyomitra acuminata",
                "Pseudodictyomitra sp",
            ]
        ):
            out.append(
                {
                    "paper_id": "p1",
                    "figure_id": f"fig{i}",
                    "panel_id": str(i),
                    "species": sp,
                    "metadata": {
                        "needs_review": False,
                        "geology_context_id": "ctx1",
                        "geo_lat": 10.0,
                        "geo_lon": 20.0,
                        "geology_summary": {"chronostratigraphy": "Jurassic"},
                    },
                }
            )
        return out

    def test_unverified_species_are_not_collapsed(self, tmp_path, capsys):
        mod = self._mod(tmp_path)
        src = tmp_path / "src.jsonl"
        _write_jsonl(src, self._rows())
        out = tmp_path / "out"
        mod.SRC, mod.OUT = src, out
        mod.main()

        with open(out / "Occurrences.csv", encoding="utf-8-sig", newline="") as fh:
            occ = list(csv.DictReader(fh))
        assert len(occ) == 3, "同属不同种必须各占一行"
        assert {r["原始物种名"] for r in occ} == {
            "Pseudodictyomitra undulata",
            "Pseudodictyomitra acuminata",
            "Pseudodictyomitra sp",
        }
        assert all(int(r["源行数"]) == 1 for r in occ)

        printed = capsys.readouterr().out
        assert "落盘行 3" in printed, "报告里的落盘行数必须等于实际写入行数"
        assert "被折叠行 0" in printed, "折叠掉的行必须可见"

    def test_verified_species_still_deduplicates(self, tmp_path):
        """对照:种加词已验证的同种多行仍然合并成一条 occurrence。"""
        mod = self._mod(tmp_path)
        prep = mod.PREP
        (prep / "mapping_final.json").write_text(
            json.dumps(
                {
                    "mapping": {
                        "Pseudodictyomitra": {
                            "verdict": "resolved_radiolarian",
                            "accepted": "Pseudodictyomitra",
                            "source": "manual",
                        },
                        "Pseudodictyomitra undulata": {
                            "verdict": "species_verified",
                            "accepted": "Pseudodictyomitra undulata",
                            "source": "GBIF",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        rows = self._rows()[:2]
        rows.append({**rows[0], "figure_id": "fig9", "panel_id": "9"})
        src = tmp_path / "src.jsonl"
        _write_jsonl(src, rows)
        out = tmp_path / "out"
        mod.SRC, mod.OUT = src, out
        mod.main()
        with open(out / "Occurrences.csv", encoding="utf-8-sig", newline="") as fh:
            occ = list(csv.DictReader(fh))
        assert len(occ) == 2
        und = [r for r in occ if r["原始物种名"] == "Pseudodictyomitra undulata"]
        assert len(und) == 1 and int(und[0]["源行数"]) == 2


# --------------------------------------------------------------------------
# B4 — export_common.py:bbox_xyxy 的 corner 形式检测 + 转换
# --------------------------------------------------------------------------


class TestB4BboxCornerForm:
    """旧实现对 legacy [x, y, w, h] 行做 swap:宽度被放到左边界、x 放到右边界。"""

    @staticmethod
    def _mod():
        return _load("prod_export_common_b4", "export/export_common.py")

    def test_corner_form_passes_through(self):
        ec = self._mod()
        assert ec.bbox_xyxy({"bbox": [135, 82, 410, 145]}) == (135, 82, 410, 145)

    def test_legacy_xywh_is_converted_not_swapped(self):
        ec = self._mod()
        # 实测证据:x=587 / w=112 → 旧实现导出 x1=112(宽度)、x2=587(x)
        assert ec.bbox_xyxy({"bbox": [587, 100, 112, 200]}) == (587, 100, 699, 300)

    def test_conversion_is_idempotent(self):
        ec = self._mod()
        for raw in ([587, 100, 112, 200], [135, 82, 410, 145], [10, 20, 30, 40]):
            once = ec.bbox_xyxy({"bbox": list(raw)})
            assert ec.bbox_xyxy({"bbox": list(once)}) == once

    def test_export_csv_end_to_end_bbox_columns(self, tmp_path):
        """端到端跑真实的 production/export/export_csv.py。"""
        out_dir = tmp_path / "export"
        out_dir.mkdir()
        mod = _load_export_csv(out_dir)
        src = tmp_path / "matches.jsonl"
        _write_jsonl(
            src,
            [
                {
                    "paper_id": "p1",
                    "figure_id": "f1",
                    "panel_id": "1",
                    "species": "Genus species",
                    "bbox": [587, 100, 112, 200],
                },
                {
                    "paper_id": "p1",
                    "figure_id": "f2",
                    "panel_id": "1",
                    "species": "Genus species",
                    "bbox": [135, 82, 410, 145],
                },
            ],
        )
        mod.SRC = src
        mod.CSVP = out_dir / "main.csv"
        mod.CLEANP = out_dir / "clean.csv"
        mod.FAILP = out_dir / "failures.csv"
        mod.IMG = out_dir / "image"
        mod.main()

        with open(mod.CSVP, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        legacy = [r for r in rows if r["图版ID"] == "f1"][0]
        assert legacy["bbox_x1"] == "587"
        assert legacy["bbox_x2"] == "699"
        assert legacy["bbox_y1"] == "100"
        assert legacy["bbox_y2"] == "300"
        corner = [r for r in rows if r["图版ID"] == "f2"][0]
        assert (corner["bbox_x1"], corner["bbox_x2"]) == ("135", "410")
        assert (corner["bbox_y1"], corner["bbox_y2"]) == ("82", "145")


# --------------------------------------------------------------------------
# B5 — clean_geology_offline.py:非字符串字段 + 输出截断
# --------------------------------------------------------------------------


class TestB5CleanGeologyOffline:
    @staticmethod
    def _mod():
        return _load("prod_clean_geology_b5", "dataset/clean_geology_offline.py")

    def test_non_string_locality_country_age_do_not_crash(self):
        mod = self._mod()
        stats = Counter()
        md = {}
        gs = {"locality": 12345, "country": "Japan", "age": 2020}
        out = mod.clean_geo_summary(gs, md, stats)
        assert isinstance(out["locality"], str) and out["locality"] == "12345"
        assert out["country"] == "Japan"
        assert out["age"] == "2020"

    def test_none_locality_becomes_empty(self):
        mod = self._mod()
        stats = Counter()
        md = {}
        gs = {"locality": None, "country": None, "age": None}
        out = mod.clean_geo_summary(gs, md, stats)
        assert out["locality"] in (None, "")
        assert out["country"] in (None, "")
        assert out["age"] in (None, "")

    def test_main_writes_every_row(self, tmp_path):
        """输出不得被截断:main() 必须真的把全部行写出来。"""
        mod = self._mod()
        src = tmp_path / "in.jsonl"
        _write_jsonl(
            src,
            [
                {
                    "paper_id": "p1",
                    "figure_id": f"f{i}",
                    "panel_id": str(i),
                    "species": "Genus species",
                    "metadata": {"geology_summary": {"locality": 12345 + i}},
                }
                for i in range(3)
            ],
        )
        out = tmp_path / "out.jsonl"
        report = tmp_path / "report.json"
        mod.SRC, mod.OUT, mod.REPORT = src, out, report
        mod.main()
        rows = _read_jsonl(out)
        assert len(rows) == 3, "输出被截断:main() 必须写出全部行"
        assert json.loads(report.read_text(encoding="utf-8"))["n_rows"] == 3


# --------------------------------------------------------------------------
# B6 — join_llm_verdicts.py:缺 key 崩溃 + 旧版本文件留盘
# --------------------------------------------------------------------------


class TestB6JoinLlmVerdicts:
    @staticmethod
    def _mod():
        return _load("prod_join_llm_b6", "llm/join_llm_verdicts.py")

    def test_sidecar_row_without_key_is_skipped_not_fatal(self, tmp_path):
        mod = self._mod()
        src = tmp_path / "v2.jsonl"
        _write_jsonl(
            src,
            [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Genus species"}],
        )
        side = tmp_path / "side.jsonl"
        side.write_text(
            "\n".join(
                [
                    json.dumps({"key": "p1|f1|1|Genus species", "verdict": "supported"}),
                    json.dumps({"verdict": "supported"}),  # 缺 key —— 原来 KeyError
                    "{not json",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out = tmp_path / "v3.jsonl"
        mod.SRC, mod.SIDE, mod.OUT = src, side, out
        mod.main()

        rows = _read_jsonl(out)
        assert len(rows) == 1
        assert rows[0]["metadata"]["llm_evidence_verdict"] == "supported"
        assert not list(tmp_path.glob("*.tmp")), "临时文件必须清理"

    def test_failed_run_leaves_no_stale_v3(self, tmp_path):
        """跑崩时不能把上一轮的旧 v3 留在盘上冒充当次结果。"""
        mod = self._mod()
        side = tmp_path / "side.jsonl"
        side.write_text(json.dumps({"key": "k", "verdict": "supported"}) + "\n", encoding="utf-8")
        out = tmp_path / "v3.jsonl"
        out.write_text(json.dumps({"stale": True}) + "\n", encoding="utf-8")
        mod.SRC = tmp_path / "missing.jsonl"
        mod.SIDE = side
        mod.OUT = out
        with pytest.raises(FileNotFoundError):
            mod.main()
        assert not out.exists(), "旧 v3 必须被清掉(否则下游会消费陈旧结果)"

    def test_previous_v3_is_replaced_by_the_new_run(self, tmp_path):
        mod = self._mod()
        src = tmp_path / "v2.jsonl"
        _write_jsonl(
            src,
            [{"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Genus species"}],
        )
        side = tmp_path / "side.jsonl"
        side.write_text(
            json.dumps({"key": "p1|f1|1|Genus species", "verdict": "supported"}) + "\n",
            encoding="utf-8",
        )
        out = tmp_path / "v3.jsonl"
        out.write_text(json.dumps({"stale": True}) + "\n", encoding="utf-8")
        mod.SRC, mod.SIDE, mod.OUT = src, side, out
        mod.main()
        rows = _read_jsonl(out)
        assert len(rows) == 1 and "stale" not in rows[0]


# --------------------------------------------------------------------------
# B7 — NaN/Inf 不得透传进交付物
# --------------------------------------------------------------------------


class TestB7NanInfSanitised:
    def test_export_csv_cell_drops_nan_and_inf(self, tmp_path):
        out_dir = tmp_path / "export"
        out_dir.mkdir()
        mod = _load_export_csv(out_dir)
        assert mod.s(float("nan")) == ""
        assert mod.s(float("inf")) == ""
        assert mod.s(float("-inf")) == ""
        assert mod.s(3.5) == 3.5
        assert mod.s(0) == 0
        assert mod.s(None) == ""
        assert mod.s("text") == "text"
        assert mod.s({"a": float("nan")}) == '{"a": null}'

    def test_build_final_dataset_writes_no_bare_nan(self, tmp_path):
        mod = _load("prod_build_final_b7", "dataset/build_final_dataset.py")
        src = tmp_path / "matches.jsonl"
        src.write_text(
            json.dumps(
                {
                    "paper_id": "p1",
                    "figure_id": "f1",
                    "panel_id": "1",
                    "species": "Genus species",
                    "bbox": [0, 0, 10, 10],
                    "confidence": float("nan"),
                    "metadata": {"geo_lat": float("inf"), "needs_review": True},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        out = tmp_path / "final.jsonl"
        report = tmp_path / "report.json"
        mod.SRC, mod.OUT, mod.REPORT = src, out, report
        mod.main()

        text = out.read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text, "NaN/Inf 不得原样写进交付物"
        row = json.loads(text, parse_constant=lambda c: pytest.fail(f"非有限常量进入交付物: {c}"))
        assert row["confidence"] is None
        assert row["metadata"]["geo_lat"] is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
