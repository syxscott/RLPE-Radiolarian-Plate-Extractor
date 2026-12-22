#!/usr/bin/env python3
"""最终交付物管线:matches.jsonl → matches_final.jsonl(单一科研可用文件)。

2026-09-28 (Bug N1/N2 修复):此前 dedup / tristate / sanitize 三个脚本
各自独立跑、输入输出不串联,导致没有任何一个文件同时具备三层标签;
且 tristate 的强信号门在未 normalize 的 bbox 上判定,False 被低估
3,613 行(30%)。本脚本把四步串成一条流式管线:

  Step1 dedup        同 (paper_id, panel_id) 保留几何+置信最优行,
                     败者 panel_path 去重后并入 additional_panel_paths
  Step2 bbox 归一化  离线应用 F4 的 swap 逻辑(x2<x1 / y2<y1 交换),
                     与 pipeline.normalize_bbox 同语义(此处内联以保持
                     脚本零仓库依赖、可独立运行)
  Step3 tristate     强信号门在 normalize 后的 bbox 上判定:
                     extraction_method==heuristic ∧ panel_path ∧ bbox 合法
                     ∧ species 非空 ∧ caption>=40 → needs_review=False
                     + metadata.trusted_strong_signal=True(独立字段,
                     不入 review_reasons —— Bug2.3 契约)
  Step4 sanitize     复用 rlpe.taxon.sanitize_species_value 12 类封闭域
                     词表,drop→species=None+dropped_reason,
                     flag→needs_review=True+review_reason,keep→normalize

反过拟合契约:不引入任何新规则/词表/corpus 字符串;bbox 归一化与
tests/test_bbox_normalize_2026_09_28.py 的 25 夹具同语义;species 判定
与 tests/test_species_sanitizer_2026_09_26.py 的 16-positive 契约同源。

回滚:删 matches_final.jsonl + final_dataset_report.json。
"""

import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prod_root import PROD_ROOT  # noqa: E402

# 2026-12-14 (scripts P2-7): see production/prod_root.py.
ROOT = PROD_ROOT
SRC = ROOT / "work" / "manifests" / "matches.jsonl"
OUT = ROOT / "work" / "manifests" / "matches_final.jsonl"
REPORT = ROOT / "work" / "manifests" / "final_dataset_report.json"


def _panel_path(p):
    return p if isinstance(p, str) and p.strip() else None


def _bbox_area(b):
    if not b or not isinstance(b, list) or len(b) != 4:
        return 0
    try:
        x1, y1, x2, y2 = b
    except Exception:
        return 0
    return abs(x2 - x1) * abs(y2 - y1)


def _bbox_legal(b):
    if not b or not isinstance(b, list) or len(b) != 4:
        return False
    try:
        x1, y1, x2, y2 = b
        return (x2 - x1) > 0 and (y2 - y1) > 0
    except Exception:
        return False


def _dedup_sort_key(r):
    """降序:panel_path 非空 > bbox 合法 > 面积 > confidence。"""
    return (
        1 if r.get("panel_path") else 0,
        1 if _bbox_legal(r.get("bbox")) else 0,
        _bbox_area(r.get("bbox")),
        float(r.get("confidence") or 0.0),
    )


def normalize_bbox_inplace(bbox, panel_size=None):
    """统一 bbox 到角点格式 (x1,y1,x2,y2)。

    2026-09-29 (bbox format unification): 数据集混存两种格式——
      * 角点 [x1,y1,x2,y2](F4 normalize 过的路径)
      * 老格式 [x,y,w,h](segmentation recovery / PanelCandidate 直写)
    判别:角点不合法(x2<x1 或 y2<y1)时,若 panel_size 给出切图尺寸且
    (w,h)≈切图尺寸(±25% 容差)→ 判为 (x,y,w,h) 转角点;否则 swap。
    判据是文件系统证据(切图尺寸),零字符串规则。
    """
    if not bbox or not isinstance(bbox, list) or len(bbox) != 4:
        return bbox
    try:
        coords = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return bbox
    x1, y1, x2, y2 = coords
    if x1 > x2 or y1 > y2:
        # 角点不合法:先试 (x,y,w,h) 解释(需切图尺寸证据)
        if panel_size:
            W, H = panel_size
            w, h = x2, y2
            if (
                0 < w <= W + 5
                and 0 < h <= H + 5
                and abs(w - W) <= max(10, W * 0.25)
                and abs(h - H) <= max(10, H * 0.25)
            ):
                return [x1, y1, x1 + w, y1 + h]
        # 倒置角点:整体取 min/max 对角(分别 swap 会再产生倒置)
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    return [x1, y1, x2, y2]


def _json_safe(obj):
    """递归把 NaN/Inf 换成 None(JSON null);其余原样。

    2026-10-21 (B7 fix): json.dumps 默认把 NaN/Inf 写成裸 ``NaN`` /
    ``Infinity`` —— 那不是合法 JSON,下游(pandas / GBIF ingest / Excel)
    会当成脏值或直接解析失败。写出交付物前归一化成 null。
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing input: {SRC}")

    from rlpe.taxon import sanitize_species_value

    # ---------- Step1: 读取 + 分组 ----------
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    n_input = 0
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_input += 1
            try:
                r = json.loads(line)
            except ValueError:
                continue
            pid = r.get("paper_id")
            plid = r.get("panel_id")
            if pid is None or plid is None:
                continue
            groups[(pid, plid)].append(r)

    stats = {
        "n_input_rows": n_input,
        "n_unique_panels": len(groups),
        "n_panels_with_merges": 0,
        "n_additional_paths_preserved": 0,
        "n_bbox_normalized": 0,
        "needs_review_before": Counter(),
        "needs_review_after": Counter(),
        "n_false_final": 0,
        "n_true_final": 0,
        "sanitize_actions": Counter(),
        "drop_reasons": Counter(),
        "flag_reasons": Counter(),
        "n_species_present_before": 0,
        "n_species_present_after": 0,
    }

    # ---------- Step2-4: 逐组流式处理 ----------
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as out_fh:
        for key, rows in groups.items():
            # Step1 dedup
            rows.sort(key=_dedup_sort_key, reverse=True)
            winner = rows[0]
            losers = rows[1:]
            if losers:
                stats["n_panels_with_merges"] += 1
                winner_path = _panel_path(winner.get("panel_path"))
                seen = {winner_path} if winner_path else set()
                additional = []
                for r in losers:
                    pp = _panel_path(r.get("panel_path"))
                    if pp and pp not in seen:
                        additional.append(pp)
                        seen.add(pp)
                stats["n_additional_paths_preserved"] += len(additional)
                if additional:
                    md = winner.setdefault("metadata", {})
                    md.setdefault("additional_panel_paths", []).extend(additional)
                winner.setdefault("metadata", {})["dedup_merged_versions"] = len(losers)

            md = winner.setdefault("metadata", {})
            v = md.get("needs_review")
            stats["needs_review_before"][
                "True" if v is True else "False" if v is False else "missing"
            ] += 1

            # Step2 bbox 归一化(在 tristate 判定之前 —— Bug N2 修复点)
            bb = winner.get("bbox")
            if bb and isinstance(bb, list) and len(bb) == 4:
                panel_size = None
                pp = winner.get("panel_path")
                if pp and os.path.exists(pp):
                    try:
                        from PIL import Image

                        with Image.open(pp) as _im:
                            panel_size = _im.size
                    except Exception:
                        panel_size = None
                nb = normalize_bbox_inplace(bb, panel_size=panel_size)
                if nb != bb:
                    stats["n_bbox_normalized"] += 1
                winner["bbox"] = nb

            # Step3 tristate(强信号门在 normalize 后 bbox 上判定)
            sp = (winner.get("species") or "").strip()
            cap = winner.get("caption_snippet") or ""
            strong = (
                md.get("extraction_method") == "heuristic"
                and bool(winner.get("panel_path"))
                and _bbox_legal(winner.get("bbox"))
                and len(sp) > 0
                and len(cap) >= 40
            )
            if strong:
                md["needs_review"] = False
                md["trusted_strong_signal"] = True  # 独立字段,不入 review_reasons
            else:
                md["needs_review"] = True

            # Step4 sanitize(species 清洗)
            if sp:
                stats["n_species_present_before"] += 1
                cap_arg = winner.get("caption_text") or cap
                res = sanitize_species_value(str(winner["species"]), caption=cap_arg)
                stats["sanitize_actions"][res.action] += 1
                if res.action == "drop":
                    stats["drop_reasons"][res.reason or "unknown"] += 1
                    md["species_dropped_reason"] = res.reason
                    winner["species"] = None
                    # 物种已判垃圾,强信号可信标记随之撤销
                    md.pop("trusted_strong_signal", None)
                elif res.action == "flag":
                    stats["flag_reasons"][res.reason or "unknown"] += 1
                    # 管线注意:此处必须直接赋值而非 setdefault —— Step3
                    # 可能刚把 needs_review 写成 False(强信号门),而 flag
                    # 语义是"物种可疑,必须复核",必须覆盖 False。
                    md["needs_review"] = True
                    md.pop("trusted_strong_signal", None)
                    reasons = list(md.get("review_reasons") or [])
                    if res.reason not in reasons:
                        reasons.append(res.reason)
                    md["review_reasons"] = reasons
                    winner["species"] = res.species
                else:
                    winner["species"] = res.species

            if (winner.get("species") or "").strip():
                stats["n_species_present_after"] += 1

            v2 = md.get("needs_review")
            stats["needs_review_after"][
                "True" if v2 is True else "False" if v2 is False else "missing"
            ] += 1
            if v2 is False:
                stats["n_false_final"] += 1
            else:
                stats["n_true_final"] += 1

            out_fh.write(json.dumps(_json_safe(winner), ensure_ascii=False) + "\n")

    report = {
        "input_path": str(SRC),
        "output_path": str(OUT),
        **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()},
        "pipeline_order": ["dedup", "normalize_bbox", "tristate", "sanitize"],
        "notes": [
            "Bug N1 fix: single deliverable with dedup+tristate+sanitize all applied",
            "Bug N2 fix: strong-signal gate evaluated on normalized bbox",
        ],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
