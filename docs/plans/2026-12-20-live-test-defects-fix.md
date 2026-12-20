# RLPE 实机测试缺陷修复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修掉 2026-12-20 实机抽取（Ito 2021 等 5 篇）暴露的图注截断、图件错配、命名过度声称、taxon 误解析、元数据污染、样本号垃圾值、LLM `max_tokens` 截断误报以及 OCR 原生崩溃导致整篇失败的问题。

**Architecture:** 自底向上四层：① `opendataloader_extractor.py` 的图注/图像配对（先让 caption 完整且唯一对应 image）；② `pipeline.py` LLM-first 与 `semantic_engine.py`/`converters.py` 的命名保真（保留 `sp. cf.`，拒绝非双名描述）；③ `paper_metadata_cleanup.py` 与 `converters.py` 的元数据/样本号过滤；④ `llm_backends.py` 的 thinking 截断识别与 `ocr.py` 的子进程隔离。每层先补回归测试再改实现，最后重跑 Ito 2021 验收。

**Tech Stack:** Python 3.11 / PyMuPDF / OpenDataLoader 解析结果（已缓存的 od_output JSON）/ pytest / Anthropic 兼容 Messages API / EasyOCR。

**Spec:** `D:/rlpe_out/live_20261220/report_live_20261220.md`（以及 `work_ito3`、`work_ito6` 的 output/manifests 与 `work_ito3/output/od_output/b8aac33b484db394/*.json` 作为真实 fixture）。

## Global Constraints

- Python 一律用 `D:/Program Files/ananconda3/envs/RLPE/python.exe`（conda 环境叫 `RLPE`；本仓库脚本/测试不要改用别的解释器）。
- 跑 pytest 必设环境变量：`PYTHONPATH=D:/GIthub/RLPE-Radiolarian-Plate-Extractor/src`、`PYTHONUTF8=1`、`PYTHONIOENCODING=utf-8`、`QT_QPA_PLATFORM=offscreen`、`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`；**不并发**跑 pytest。
- Node 仓库根 `t.xlsx`、`.env` 绝不读取/修改/暂存；`git add` 必须显式列文件；不 push、不改写已推送历史、不创建 GitHub Release、不改版本号。
- `Remove-Item`/删除命令会被本地安全策略拦截：需要新工作目录时用新后缀（如 `work_ito7`），不要删除旧目录。
- 工作分支：`perf/backend-extraction-p3-2026-12-19`（HEAD 应为 `c552f8d` 或其后继）。
- 每步用 `tools.read`/`tools.edit` 改代码，改动前先读当前文件内容。
- 所有新测试文件放 `tests/`，文件名统一 `test_live_20261220_*.py`，与仓库既有 `test_audit_*` 风格一致。

---

## 文件结构

| 文件 | 职责 | 本计划改动 |
|---|---|---|
| `src/rlpe/opendataloader_extractor.py` | OD 元素树 → FigureCaptionPair | 图注续行拼接、图注前缀归一化、fig-kind 单图邻接认领、救援不复用图 |
| `src/rlpe/pipeline.py` | LLM-first → MatchResult/行 | 提示词加 `open_nomenclature_strength`；LLM-first 落该字段；图注限定词对齐 |
| `src/rlpe/semantic_engine.py` | 图注解析、命名辅助 | 新增 `caption_nomenclature_strength_for_label()` 复用 `CaptionPair` |
| `src/rlpe/converters.py` | taxon 拆分、样本模式 | `_taxon_parts` 拒绝非双名；移除裸 `(n)` 的 `L_` 样本模式 |
| `src/rlpe/paper_metadata_cleanup.py` | 元数据清洗 | 识别期刊页眉为 title、识别 taxon 片段为 journal |
| `src/rlpe/llm_backends.py` | Anthropic 兼容调用 | `stop_reason` 分类、adaptive-thinking 预检/预算、独立计数 |
| `src/rlpe/ocr.py` | OCR 后端 | 每图识别放进子进程 worker，崩溃只丢该图 |
| `src/rlpe/sample_id_extractor.py` | 样本号抽取（主路径） | 不变；由 converters 的 `L_` 模式移除后自然不再产出 `L_(1)` |

---

### Task 1: OD 图注续行拼接（caption + 后续 paragraph）

**Files:**
- Modify: `src/rlpe/opendataloader_extractor.py`（`_extract_figures` 1089 起始处、新增 `_stitch_caption_blocks`）
- Test: `tests/test_live_20261220_caption_stitch.py`

**Interfaces:**
- Consumes: `data["kids"]` 元素树；caption 元素字段 `type`（`caption`/`heading`/`paragraph`）、`content`、`page number`
- Produces: `_stitch_caption_blocks(kids: list[dict]) -> list[dict]`，返回新 kids（caption/heading 的 `content` 已拼接，被吸收的续行 paragraph 已从列表移除）

背景：真实 PDF 里 OD 把一条图注拆成 `caption` + 紧邻同页 `paragraph`。Ito 2021 实例：`Fig.4` 的 caption 以 `(1–6) Pseudostylosphaera? sp. (7)` 结尾，下一段是 `Triassocampe? sp. (8) Hozmadia? sp. (9–11) Conodont fragment.`；`Fig.6` 的 caption 以 `(2–20, 22, 23,` 结尾，下一段是 `25–28) Closed nassellarian. ...`。

- [ ] **Step 1: 写失败测试**

```python
from rlpe.opendataloader_extractor import _stitch_caption_blocks


def test_stitches_truncated_caption_with_following_paragraph():
    kids = [
        {"type": "caption", "page number": 4,
         "content": "Fig.Fig.44 Triassic radiolarian and conodont fragment from the chert of the Omama Complex. (1–6) Pseudostylosphaera? sp. (7)"},
        {"type": "paragraph", "page number": 4,
         "content": "Triassocampe? sp. (8) Hozmadia? sp. (9–11) Conodont fragment."},
        {"type": "paragraph", "page number": 4, "content": "Body prose that starts a new paragraph."},
    ]
    out = _stitch_caption_blocks(kids)
    cap = [k for k in out if k["type"] == "caption"][0]
    assert "Triassocampe? sp. (8) Hozmadia? sp." in cap["content"]
    # 续行段被吸收后不应留在 kids 里被再次当成正文
    assert not any(
        k.get("content", "").startswith("Triassocampe?") and k["type"] == "paragraph"
        for k in out
    )


def test_stitches_mid_enumeration_caption():
    kids = [
        {"type": "caption", "page number": 6,
         "content": "Fig.Fig.6 6 Middle Jurassic radiolarians from the Omama Complex. (1) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2–20, 22, 23,"},
        {"type": "paragraph", "page number": 6,
         "content": "25–28) Closed nassellarian. (21, 29) Eucyritidiellum sp. (24, 30–35) Nassellaria gen. et sp. indet."},
    ]
    out = _stitch_caption_blocks(kids)
    cap = [k for k in out if k["type"] == "caption"][0]
    assert "(24, 30–35) Nassellaria gen. et sp. indet." in cap["content"]


def test_does_not_stitch_complete_caption():
    kids = [
        {"type": "caption", "page number": 7,
         "content": "Fig. 7 Middle Jurassic radiolarians from the Omama Complex. (1–17) Closed nassellarian. (18–26) Nassellaria gen. et sp. indet."},
        {"type": "paragraph", "page number": 7, "content": "Next section body text."},
    ]
    out = _stitch_caption_blocks(kids)
    cap = [k for k in out if k["type"] == "caption"][0]
    assert "Next section" not in cap["content"]
    assert len(out) == 2
```

- [ ] **Step 2: 运行确认失败**

```powershell
$env:PYTHONPATH='D:/GIthub/RLPE-Radiolarian-Plate-Extractor/src'; $env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'; $env:QT_QPA_PLATFORM='offscreen'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& 'D:/Program Files/ananconda3/envs/RLPE/python.exe' -m pytest tests/test_live_20261220_caption_stitch.py -q
```
预期：`ImportError: cannot import name '_stitch_caption_blocks'`。

- [ ] **Step 3: 实现**

```python
_CAPTION_TRAILING_INCOMPLETE_RE = re.compile(r"(?:[,\-–]|\([^)]*|\bcf\.|\bsp\.)\s*$")
_NEW_CAPTION_START_RE = re.compile(
    r"^\s*(?:Fig(?:ure)?|Plate|Pl\.|图版|圖版|図版|図)\s*[.\dIVX]", re.IGNORECASE
)


def _caption_expects_continuation(text: str) -> bool:
    t = (text or "").rstrip()
    if not t:
        return False
    if t.count("(") > t.count(")"):
        return True
    return bool(_CAPTION_TRAILING_INCOMPLETE_RE.search(t))


def _stitch_caption_blocks(kids: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge OD caption blocks that were split across caption + paragraph."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(kids):
        node = kids[i]
        if not isinstance(node, dict):
            out.append(node)
            i += 1
            continue
        if node.get("type") in ("caption", "heading") and _caption_expects_continuation(
            node.get("content") or ""
        ):
            merged = dict(node)
            page = node.get("page number")
            j = i + 1
            while j < len(kids) and _caption_expects_continuation(merged.get("content") or ""):
                nxt = kids[j]
                if (
                    not isinstance(nxt, dict)
                    or nxt.get("type") != "paragraph"
                    or nxt.get("page number") != page
                ):
                    break
                nxt_text = (nxt.get("content") or "").strip()
                if not nxt_text or _NEW_CAPTION_START_RE.match(nxt_text):
                    break
                merged["content"] = (merged.get("content") or "").rstrip() + " " + nxt_text
                j += 1
            out.append(merged)
            i = j
            continue
        out.append(node)
        i += 1
    return out
```

接线（`_extract_figures` 开头，1105 行 `if not images:` 之前）：
```python
kids = _stitch_caption_blocks(kids)
data = {**data, "kids": kids}
```

- [ ] **Step 4: 跑测试确认通过**：同 Step 2 命令，预期 3 passed。
- [ ] **Step 5: Commit**
```powershell
git add src/rlpe/opendataloader_extractor.py tests/test_live_20261220_caption_stitch.py
git commit -m "fix(od): stitch OD captions split into caption + following paragraph"
```

---

### Task 2: OD 图注前缀归一化（`Fig.Fig.44` / `Fig. Fig.5 Middle5` / `Fig. 8Fig. 8`）

**Files:**
- Modify: `src/rlpe/opendataloader_extractor.py`（新增 `_normalize_od_caption_text`，在 `_stitch_caption_blocks` 输出前对 caption/heading 应用；`_rescue_unmatched_captions` 1301 读取 `cap["content"]` 时也先归一化）
- Test: `tests/test_live_20261220_caption_prefix.py`

**Interfaces:**
- Produces: `_normalize_od_caption_text(text: str) -> str`

实例（来自 `work_ito3/output/od_output/.../Ito...json`）：`Fig.Fig.44 ...`→`Fig. 4 ...`；`Fig. Fig.5 Middle5 ...`→`Fig. 5 Middle5 ...`；`Fig.Fig.6 6 ...`→`Fig. 6 ...`；`Fig. 8Fig. 8 ...`→`Fig. 8 ...`。归一化后 `_FIG_CAPTION_RE`（1877 行）才能匹配，Fig.4/5/6/8 才进入 `_find_plate_captions` 主路径。

- [ ] **Step 1: 写失败测试**
```python
import pytest
from rlpe.opendataloader_extractor import _normalize_od_caption_text

@pytest.mark.parametrize("raw,expected_prefix", [
    ("Fig.Fig.44 Triassic radiolarian and conodont fragment", "Fig. 4 "),
    ("Fig. Fig.5 Middle5 Jurassic radiolarians", "Fig. 5 "),
    ("Fig.Fig.6 6 Middle Jurassic radiolarians", "Fig. 6 "),
    ("Fig. 8Fig. 8 Middle Jurassic radiolarians", "Fig. 8 "),
    ("Fig. 10 Fig. 10 Middle Jurassic radiolarians", "Fig. 10 "),
    ("Fig. 3 Age of the sample", "Fig. 3 "),
])
def test_normalizes_duplicated_fig_prefixes(raw, expected_prefix):
    assert _normalize_od_caption_text(raw).startswith(expected_prefix)

def test_body_text_unchanged():
    assert _normalize_od_caption_text("The Fig. 2 shows ...") == "The Fig. 2 shows ..."
```

- [ ] **Step 2: 运行确认失败**（ImportError）。

- [ ] **Step 3: 实现**
```python
_FIG_DUP_PREFIX_RE = re.compile(
    r"^\s*(?:Fig(?:ure)?\s*\.?\s*)+(?P<num>\d{1,3})\b"
    r"(?:\s*(?:Fig(?:ure)?\s*\.?\s*)?(?P=num)\b)?\s*\.?\s*",
    re.IGNORECASE,
)


def _normalize_od_caption_text(text: str) -> str:
    if not text:
        return text
    m = _FIG_DUP_PREFIX_RE.match(text)
    if not m:
        return text
    rest = text[m.end():].lstrip()
    return f"Fig. {int(m.group('num'))} {rest}" if rest else f"Fig. {int(m.group('num'))}"
```

接线：`_stitch_caption_blocks` 对每个 `type in ("caption","heading")` 的节点 `content` 做 `_normalize_od_caption_text`；`_rescue_unmatched_captions` 里 `text = (cap.get("content") or "").strip()` 后追加一行 `text = _normalize_od_caption_text(text)`。

- [ ] **Step 4: 跑测试**：Step 2 命令，预期 7 passed。
- [ ] **Step 5: Commit** `git add ...; git commit -m "fix(od): normalize duplicated Fig.N prefix before caption matching"`

---

### Task 3: fig-kind 图注只认领邻接的单张图（阻止 Fig.3 吞掉 Fig.4 的 imageFile4）

**Files:**
- Modify: `src/rlpe/opendataloader_extractor.py`（`_build_figures_from_plate_captions` 3117–3150 的 fig-kind 分支）
- Test: `tests/test_live_20261220_fig_claim.py`

**Interfaces:**
- Produces: `_select_caption_adjacent_image(candidates: list[dict], cap: dict) -> list[dict]`（最多 1 张：优先取 bbox 位于 caption 上方且垂直最近者，否则取垂直距离最近者；无 bbox 时只取 `candidates[0]`）

根因：Ito p4 上 `Fig.3` caption 与 `imageFile4`（真实属于 `Fig.4`）同页，当前 `_unclaimed_in_range(page_lo, page_lo)` 返回**全部**未认领图像，Fig.3 把 `imageFile4` 一并吞掉（离线复现：`od_plate_..._p004_pl03 → ['imageFile3.png','imageFile4.png']`，`claimed` 含 63）。

- [ ] **Step 1: 写失败测试**（直接构造两张图 + 两条 fig caption，调用 `_build_figures_from_plate_captions`）
```python
from pathlib import Path
from rlpe.opendataloader_extractor import _build_figures_from_plate_captions

def test_each_fig_caption_claims_only_its_adjacent_image(tmp_path):
    # [left, bottom, right, top]；caption 在图像下方（top 更小）
    images = [
        {"type": "image", "id": 61, "page number": 4, "source": "imageFile3.png",
         "bounding box": [102, 505, 495, 754]},
        {"type": "image", "id": 63, "page number": 4, "source": "imageFile4.png",
         "bounding box": [53, 137, 536, 447]},
    ]
    caps = [
        {"kind": "fig", "plate_number": 3, "page_number": 4, "content": "Fig. 3 Age map",
         "element": {"bounding box": [53, 460, 536, 500]}},
        {"kind": "fig", "plate_number": 4, "page_number": 4, "content": "Fig. 4 Triassic radiolarians",
         "element": {"bounding box": [53, 60, 536, 130]}},
    ]
    pairs, _ = _build_figures_from_plate_captions(caps, images, tmp_path, "pid", caption_window=5)
    by_num = {p.metadata["plate_number"]: [Path(x).name for x in p.image_paths] for p in pairs}
    assert by_num[3] == ["imageFile3.png"]
    assert by_num[4] == ["imageFile4.png"]
    # 两张图不能被同一对占用，也不能互相重复
    all_imgs = [n for v in by_num.values() for n in v]
    assert len(all_imgs) == len(set(all_imgs))
```

- [ ] **Step 2: 运行确认失败**（当前 Fig.3 拿到两张图）。

- [ ] **Step 3: 实现**
```python
def _bbox_of(el: dict[str, Any] | None) -> tuple[float, float, float, float] | None:
    if not isinstance(el, dict):
        return None
    bb = el.get("bounding box")
    if not bb or len(bb) < 4:
        return None
    return float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])


def _select_caption_adjacent_image(candidates: list[dict[str, Any]], cap: dict[str, Any]) -> list[dict[str, Any]]:
    if not candidates:
        return []
    cap_bb = _bbox_of(cap.get("element"))
    if cap_bb is None or len(candidates) == 1:
        return [candidates[0]]
    cap_top = cap_bb[3]

    def score(img: dict[str, Any]) -> tuple[int, float]:
        bb = _bbox_of(img)
        if bb is None:
            return (2, float("inf"))
        # 图像整体位于 caption 上方（bottom >= caption top）优先
        if bb[1] >= cap_top - 2:
            return (0, abs(bb[1] - cap_top))
        # 否则按垂直间距
        return (1, abs(cap_top - bb[3]))

    return [min(candidates, key=score)]
```

在 3122 行 `candidates = _unclaimed_in_range(page_lo, page_lo)` 之后加：
```python
candidates = _select_caption_adjacent_image(candidates, cap)
```
；3143 行 widening 的 `candidates = [...]` 同样套一层 `_select_caption_adjacent_image(...)`。

- [ ] **Step 4: 跑测试**，预期 passed。
- [ ] **Step 5: Commit**

---

### Task 4: 救援路径禁止复用已认领图 + 图件级不变量

**Files:**
- Modify: `src/rlpe/opendataloader_extractor.py`（`_rescue_missing_images` 1372–1430、1442–1503）
- Test: `tests/test_live_20261220_rescue_no_reuse.py`

**Interfaces:**
- Produces: 去重不变量——`_extract_figures` 返回的任意两个 `FigureCaptionPair` 不得共享同一 `image_paths` basename；未能配图的 pair 保留 `image_paths == []` 且 `metadata["image_unpaired"] = True`

根因：现注释明确“允许救援复用 plate 图”（1375–1381），导致 Fig.4/Fig.5 都挂 `imageFile5.png`；`claimed_basenames` 只在函数头建一次，本次救援新认领的图不加入集合。

- [ ] **Step 1: 写失败测试**
```python
from pathlib import Path
from rlpe.opendataloader_extractor import _rescue_missing_images, FigureCaptionPair

def test_rescue_does_not_reuse_claimed_or_sibling_images(tmp_path):
    p1 = FigureCaptionPair(figure_id="cap1", page_number=5, image_paths=[],
                           caption_text="Fig. 5 Jurassic radiolarians ...", merged_bbox=None)
    p2 = FigureCaptionPair(figure_id="cap2", page_number=5, image_paths=[],
                           caption_text="Fig. 6 Jurassic radiolarians ...", merged_bbox=None)
    kids = [{"type": "image", "id": 70, "page number": 5, "source": "imageFile5.png",
             "bounding box": [0, 0, 500, 700]}]
    out = _rescue_missing_images([p1, p2], kids, tmp_path, "pid", caption_window=5)
    assigned = [Path(x).name for p in out for x in p.image_paths]
    assert assigned.count("imageFile5.png") <= 1
    unpaired = [p for p in out if not p.image_paths]
    assert unpaired and all(p.metadata.get("image_unpaired") for p in unpaired)
```

- [ ] **Step 2: 运行确认失败**（当前两张 caption 都拿 `imageFile5.png`）。

- [ ] **Step 3: 实现**
  - 1372–1381 的“允许复用”注释删掉；在 `for p in pairs:` 循环内，选出 `best_img` 后立刻 `claimed_basenames.add(Path(best_img.get("source") or "").name)`；选候选前 `if basename in claimed_basenames: continue`（1455 行循环加判断）。
  - `best_img is None` 时：`p.metadata = {**(p.metadata or {}), "image_unpaired": True}`，`logger.warning("_rescue_missing_images: %s 无可用图像", p.figure_id)`。
  - `_extract_figures` 返回前加一道兜底：若仍有重复 basename，保留首个 pair 的 image_paths，后面的清空并写 `metadata["image_pairing_conflict"] = True`。

- [ ] **Step 4: 跑测试**（passed），再跑既有回归 `tests/test_audit_*` 里带 `opendataloader`/`rescue` 名字的测试文件。
- [ ] **Step 5: Commit**

---

### Task 5: LLM-first 保留开放命名（`sp. cf.`）并写 `open_nomenclature_strength`

**Files:**
- Modify: `src/rlpe/pipeline.py`（`_LLM_FIRST_SYSTEM_PROMPT` 9646；`_llm_first_extract` 9862–9994）
- Modify: `src/rlpe/semantic_engine.py`（新增 `caption_nomenclature_strength_for_label`）
- Test: `tests/test_live_20261220_open_nomenclature.py`

**Interfaces:**
- Consumes: `semantic_engine._regex_parse_caption(caption_text) -> list[CaptionPair]`（字段 `labels: list[str]`, `species: str`, `modifier: str`）
- Produces: `caption_nomenclature_strength_for_label(caption_text: str, label: str) -> tuple[str | None, str]` → `(caption_species, strength)`；`strength ∈ {"none","cf.","aff.","ex gr.","?"}`

背景：ito3/ito6 物种行 `metadata` 里没有 `open_nomenclature_strength`；ito6 把 `Striatojaponocapsa sp. cf. S. plicarum` 写成 `Striatojaponocapsa plicarum` 还标 0.98；`Japonocapsa japonica` 同理丢 `sp. cf.`。

- [ ] **Step 1: 写失败测试**
```python
from rlpe.semantic_engine import caption_nomenclature_strength_for_label

CAP = ("Fig.Fig.6 6 Middle Jurassic radiolarians from the Omama Complex. "
       "(1) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2–20, 22, 23,")

def test_caption_strength_cf_detected_for_label():
    species, strength = caption_nomenclature_strength_for_label(CAP, "1")
    assert strength == "cf."
    assert "sp. cf." in species.lower() or species.lower().endswith("plicarum")

def test_no_qualifier_returns_none():
    _, strength = caption_nomenclature_strength_for_label(
        "Fig. 8 (1–5) Yaocapsa sp. cf. Y. mastoidea (Yao).", "1"
    )
    assert strength == "cf."
```

- [ ] **Step 2: 运行确认失败**（ImportError）。

- [ ] **Step 3: 实现 `semantic_engine.caption_nomenclature_strength_for_label`**
```python
_STRENGTH_MAP = {"cf.": "cf.", "sp. cf.": "cf.", "aff.": "aff.", "ex gr.": "ex gr.", "?": "?", "(?)": "?"}


def caption_nomenclature_strength_for_label(caption_text: str, label: str) -> tuple[str | None, str]:
    """Return (caption species string for this panel label, open-nomenclature strength)."""
    if not caption_text:
        return None, "none"
    target = str(label).strip()
    for pair in _regex_parse_caption(caption_text) or []:
        labels = [str(x).strip() for x in (pair.labels or [])]
        if target not in labels:
            continue
        mod = (pair.modifier or "").strip().lower()
        strength = _STRENGTH_MAP.get(mod, "none")
        # sp. cf. 常出现在 species 串里而 modifier 只记 "sp."
        low = (pair.species or "").lower()
        if strength == "none" and "sp. cf." in low:
            strength = "cf."
        return pair.species, strength
    return None, "none"
```

- [ ] **Step 4: 改 `_LLM_FIRST_SYSTEM_PROMPT`**：在字段说明里加 `"open_nomenclature_strength": "none" | "cf." | "aff." | "ex gr." | "?"`，并注明「caption 里该 label 的物种带 `sp. cf.`/`cf.`/`aff.`/`?`/`ex gr.` 时必须原样保留这些标记，confidence 上限 0.55（ex gr. 0.50）」。

- [ ] **Step 5: 改 `_llm_first_extract` 循环（9915 行 species 门禁之后）**
```python
_strength = str(p.get("open_nomenclature_strength") or "none").strip().lower()
if _strength not in {"none", "cf.", "aff.", "ex gr.", "?"}:
    _strength = "none"
if species:
    _cap_species, _cap_strength = caption_nomenclature_strength_for_label(
        caption_text, label
    )
    if _cap_strength != "none":
        _strength = _cap_strength
        # caption 带 cf./aff. 时禁止把有限定名提升为确定种
        if _cap_species and _cap_species.lower() != str(species).lower():
            species = _cap_species
        conf = min(conf, 0.50 if _strength == "ex gr." else 0.55)
```
并在 `MatchResult.metadata` 里加：`"open_nomenclature_strength": _strength`（`_strength != "none"` 时必写；建议始终写，便于对比）。

- [ ] **Step 6: 补 pipeline 级测试**：构造 `MatchResult` 写回逻辑的单测（或对 `_llm_first_extract` 用假 backend 返回 `panels=[{"label":"1","species":"Striatojaponocapsa plicarum","confidence":0.98}]`，断言输出行 species 含 `sp. cf.`、confidence ≤ 0.55、metadata 含 `open_nomenclature_strength == "cf."`），同一文件追加 `test_llm_first_preserves_cf_from_caption`。

- [ ] **Step 7: 跑两个测试**：`pytest tests/test_live_20261220_open_nomenclature.py -q`。
- [ ] **Step 8: Commit**

---

### Task 6: `_taxon_parts` 拒绝非双名描述（`Closed nassellarian` 不得变成 genus/species）

**Files:**
- Modify: `src/rlpe/converters.py`（`_taxon_parts` 519–870；`taxon_records_from_matches` 1629/1719–1725 的 rank 推导）
- Test: `tests/test_live_20261220_taxon_informal.py`

**Interfaces:**
- Produces: `_taxon_parts("Closed nassellarian") == {"genus": None, "specific_epithet": None, "qualifier": "Closed nassellarian", "authority": None, "generic_name": None}`；rank 为 `"informal"`

背景：实跑 taxa 里 `Closed nassellarian` → genus=`Closed`, specific_epithet=`nassellarian`, rank=`species`；`Nassellaria indet.` → genus=`Nassellaria`, rank=`genus_or_other`。

- [ ] **Step 1: 写失败测试**
```python
from rlpe.converters import _taxon_parts, taxon_records_from_matches

def test_closed_nassellarian_is_not_a_binomial():
    parts = _taxon_parts("Closed nassellarian")
    assert parts["genus"] is None
    assert parts["specific_epithet"] is None
    assert parts["qualifier"] == "Closed nassellarian"

def test_nassellaria_indet_keeps_genus_only():
    parts = _taxon_parts("Nassellaria indet.")
    assert parts["genus"] == "Nassellaria"
    assert parts["specific_epithet"] is None

def test_real_binomial_unchanged():
    parts = _taxon_parts("Japonocapsa japonica")
    assert parts["genus"] == "Japonocapsa"
    assert parts["specific_epithet"] == "japonica"
```

- [ ] **Step 2: 运行确认失败**。

- [ ] **Step 3: 实现**：在 `_taxon_parts` 入口（tokens 切分后）加非双名闸门
```python
_INFORMAL_EPITHET_STOP = {
    "nassellarian", "nassellaria", "spumellarian", "spumellaria", "radiolarian",
    "radiolaria", "indet", "indeterminate", "sp", "spp", "gen", "et", "cf", "aff",
    "form", "type", "morphotype", "group", "sensu", "lato",
}

# 只有 [A-Z][a-z]+ + 小写 epithet 且 epithet 不在 stoplist 才当双名；否则 genus=None
```
实现位置：现有 836 行 `if bare and bare[0].islower(): epithet = bare` 处改成
```python
if bare and bare[0].islower() and bare.lower() not in _INFORMAL_EPITHET_STOP:
    epithet = bare
    continue
if bare and bare.lower() in _INFORMAL_EPITHET_STOP:
    # 描述性词不是 epithet：终止扫描并把整串留给 qualifier
    break
```
并在 `_taxon_parts` 开头/结尾：当 `epithet is None` 且 `qualifier` 覆盖了整串或含 stopword 时，把 `genus` 置 None（`Closed nassellarian` 的 `Closed` 是普通英文词，不是拉丁属名；用 `genus` 首字母大写但 `qualifier == species.strip()` 判定）。rank 推导（1719–1725）：`epithet is None and genus is None` → `"informal"`。

- [ ] **Step 4: 跑测试**（3 passed），并跑既有 `tests/test_audit_2026_08_01_converters_taxon.py`、`tests/test_audit_2026_08_19_phase1a_data_semantics.py`、`tests/test_audit_2026_08_19_phase2a_open_nomen.py`、`tests/test_audit_2026_07_31_batch3.py` 确认不回归。
- [ ] **Step 5: Commit**

---

### Task 7: 元数据清洗拒绝期刊页眉 title 与 taxon 片段 journal

**Files:**
- Modify: `src/rlpe/paper_metadata_cleanup.py`（新增 `looks_like_running_header`、`cleanup_journal`；接入 `cleanup_paper_metadata` 429–450）
- Test: `tests/test_live_20261220_metadata.py`

**Interfaces:**
- Produces: `cleanup_title("地質調査研究報告　第72巻　第4号　2021年") -> (None, "title_looks_like_running_header")`；`cleanup_journal("Archaeodictyomitra sp. Fig") -> (None, "journal_looks_like_taxon_fragment")`

实例（ito3/ito6 `papers[0]`）：title=`地質調査研究報告　第72巻　第4号　2021年`，journal=`Archaeodictyomitra sp. Fig`。

- [ ] **Step 1: 写失败测试**
```python
from rlpe.paper_metadata_cleanup import cleanup_title, cleanup_journal

def test_running_header_title_is_flagged():
    title, reason = cleanup_title("地質調査研究報告　第72巻　第4号　2021年")
    assert title is None and reason == "title_looks_like_running_header"

def test_journal_taxon_fragment_is_flagged():
    journal, reason = cleanup_journal("Archaeodictyomitra sp. Fig")
    assert journal is None and reason == "journal_looks_like_taxon_fragment"

def test_real_title_and_journal_survive():
    assert cleanup_title("Occurrence report of Triassic and Jurassic radiolarians ...")[1] is None
    assert cleanup_journal("Bulletin of the Geological Survey of Japan")[1] is None
```

- [ ] **Step 2: 运行确认失败**。

- [ ] **Step 3: 实现**
```python
_RUNNING_HEADER_RE = re.compile(
    r"(第\s*\d+\s*[巻卷]|第\s*\d+\s*号|\bVol\.?\s*\d+|\bNo\.?\s*\d+|\b\d{4}\s*年)\s*$"
)
_TAXON_FRAGMENT_RE = re.compile(r"\b(?:sp\.|cf\.|aff\.|gen\.|n\.\s*sp\.|Fig\.?)\b")


def cleanup_journal(journal: str | None):
    if not journal:
        return journal, None
    if _TAXON_FRAGMENT_RE.search(journal):
        return None, "journal_looks_like_taxon_fragment"
    return journal, None
```
`cleanup_title` 内 `looks_like_garbage_title` 之后加 `if _RUNNING_HEADER_RE.search(t): return None, "title_looks_like_running_header"`；`cleanup_paper_metadata` 里加 journal 调用，reason 追加进 `review_reasons`。

- [ ] **Step 4: 跑测试**，并跑既有 `tests/test_*metadata*.py` 相关测试。
- [ ] **Step 5: Commit**

---

### Task 8: 移除裸 `(n)` 样本号模式（消灭 `L_(1)` / `L_(7)` / `L_(3)`）

**Files:**
- Modify: `src/rlpe/converters.py`（`_SAMPLE_PATTERNS` 2031 行 `(re.compile(r"\(\d{1,3}\)"), "L_")`）
- Modify: `tests/test_round21_sample_patterns.py`（删/改断言 `L_(1)` 的三个断言，改为断言裸 `(1)` 不再产出样本号）
- Test: `tests/test_live_20261220_sample_ids.py`

**Interfaces:**
- Produces: 图注里的 panel-label 枚举 `(1)` `(2)` 不再生成 `sample_id`；`samples` 只收 `Sample N` / `Loc.` / `ID-N` 等有显式关键字的标识

背景：ito3/ito6 `samples` = `['L_(1)', 'L_(7)', 'L_(3)']`，正是 converters 2014–2031 的裸括号兜底模式把 panel 编号当样本号；`tests/test_round21_sample_patterns.py:100` 还在断言它存在。

- [ ] **Step 1: 写失败测试**
```python
from rlpe.converters import _extract_sample_ids_from_matches

def test_bare_parenthesized_panel_numbers_are_not_samples():
    # 复用既有 helper 构造 MatchResult 的样式（见 test_round21_sample_patterns.py）
    rows = _rows_with_caption("(1) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2–20, 22, 23, 25–28) Closed nassellarian.")
    sids = _extract_sample_ids_from_matches(rows)
    assert not any(s.startswith("L_") for s in sids), sids

def test_explicit_sample_keyword_still_extracted():
    rows = _rows_with_caption("Sample 100A from the Omama Complex.")
    sids = _extract_sample_ids_from_matches(rows)
    assert any("100A" in s for s in sids)
```
（`_rows_with_caption` 按 `tests/test_round21_sample_patterns.py` 现有构造方式实现，若该文件已有 factory 直接 import 复用。）

- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**：删除 2031 行那条 pattern（连同其上面解释“operator must verify each match”的注释），保留 `Sample (12)` → `S_` 的 2023 行模式。更新 `tests/test_round21_sample_patterns.py` 中 `L_(1)` 断言为新行为。
- [ ] **Step 4: 跑 `pytest tests/test_live_20261220_sample_ids.py tests/test_round21_sample_patterns.py tests/test_round20_sample_pattern.py -q`**。
- [ ] **Step 5: Commit**

---

### Task 9: LLM 后端 `stop_reason` 分类 + adaptive-thinking 预检/预算

**Files:**
- Modify: `src/rlpe/llm_backends.py`（`_build_request_kwargs` 2146、`_call_api` 2326、`_make_result` 2717、`_build_llm_backend` 3425 附近默认值）
- Modify: `src/rlpe/cli.py`（`llm_max_output_tokens` / 新 flag `--llm-adaptive-thinking-max-tokens`）
- Test: `tests/test_live_20261220_llm_truncation.py`

**Interfaces:**
- Consumes: `response.stop_reason`、`response.content`（block.type ∈ {`text`,`thinking`}）、`usage.output_tokens`
- Produces: `_make_result(response)` 返回 dict 新增键 `stop_reason`；当 `stop_reason == "max_tokens"` 且无 text block 时 `error_type="ThinkingTruncated"`、`truncated_thinking=True`，并调用新计数 `self.thinking_truncated_calls += 1`（不再计入 `total_errors` / `failed_with_thinking`）；`_call_api` 遇到该结果且 `self.max_tokens_escalations < 1` 时用 `max_tokens = min(self.max_output_tokens * 4, self.adaptive_max_tokens)` 重试一次（默认 `adaptive_max_tokens=16384`）

背景：实测 `MiniMax-M3.1-Flash` 强制 adaptive thinking，`max_tokens=2048` 时真实面板图调用返回 2047 thinking tokens、无 text，`_make_result` 里 `_extract_text` 返回空串、`parse_json_from_text` 抛错 → 记成 `JSONParseError`（ito3 80/378、ito6 64/434），且现有代码全程没有任何地方读 `response.stop_reason`（全库 grep 无命中）。

- [ ] **Step 1: 写失败测试**
```python
from types import SimpleNamespace
from rlpe.llm_backends import AnthropicCompatBackend

def _resp(stop_reason, blocks, out_tokens):
    return SimpleNamespace(
        content=[SimpleNamespace(type=b[0], text=b[1], thinking=b[2]) for b in blocks],
        stop_reason=stop_reason, id="req_1", model="MiniMax-M3.1-Flash",
        usage=SimpleNamespace(input_tokens=10, output_tokens=out_tokens),
    )

def test_max_tokens_with_only_thinking_is_classified_not_parse_error():
    be = AnthropicCompatBackend(api_key="x", base_url="https://example.invalid", model="MiniMax-M3.1-Flash")
    resp = _resp("max_tokens", [("thinking", "", "..."), ], 2047)
    res = be._make_result(resp)
    assert res["error_type"] == "ThinkingTruncated"
    assert res.get("truncated_thinking") is True
    assert res["stop_reason"] == "max_tokens"
    assert be.failed_with_thinking == 0
    assert be.thinking_truncated_calls == 1
```

- [ ] **Step 2: 运行确认失败**（当前 `be.failed_with_thinking == 1` / `error_type == JSONParseError`）。

- [ ] **Step 3: 实现**
  - 在 dataclass 字段区（587 附近）加 `adaptive_max_tokens: int = 16384`、`thinking_truncated_calls: int = 0`、`adaptive_thinking_required: bool = False`。
  - `_build_llm_backend`（3425）：`adaptive_max_tokens=_coerce_int(extra.get("llm_adaptive_thinking_max_tokens"), default=16384, ...)`。
  - `_make_result`：函数顶部读 `stop_reason = getattr(response, "stop_reason", None)`；在 `text = self._extract_text(response)` 之后：
```python
if not text.strip() and stop_reason == "max_tokens":
    with self._lock:
        self.thinking_truncated_calls = getattr(self, "thinking_truncated_calls", 0) + 1
    return {
        "label": None, "species": None, "confidence": 0.0,
        "reasoning": "LLM output exhausted max_tokens inside thinking",
        "error": "ThinkingTruncated", "error_type": "ThinkingTruncated",
        "truncated_thinking": True, "stop_reason": stop_reason,
        "fallback_used": True, "raw_text": "", "thinking": self._extract_thinking(response),
    }
```
  否则把 `parsed["stop_reason"] = stop_reason` 写入返回 dict。
  - `_call_api`：捕获 `resp` 后调用 `res = self._make_result(resp)`；若 `res.get("truncated_thinking")` 且 `self.max_output_tokens < self.adaptive_max_tokens` 且还没升级过（本次调用局部 `escalated=False`）→ `kwargs = {**kwargs, "max_tokens": min(self.max_output_tokens * 4, self.adaptive_max_tokens)}`，`escalated=True`，`continue` 重试。⚠️ 必须在 `_make_result` 之外单独取一次 result，避免重复记账；`infer_panel` 目前 3040 行直接用 `resp` 调 `_make_result`，需改为 `_call_api` 返回 `(resp, prebuilt_result)` 或在 `_call_api` 内做 escalation 判断。
  - `infer_panel` 3040–3048 与 `infer_panels` 3088–3100 消费返回结果时兼容 `truncated_thinking`。
  - 400 错误路径：捕获异常文本含 `requires adaptive thinking` 时设 `self.adaptive_thinking_required = True` 并记一条 warning；CLI 在跑之前做一次 1 个 token 的纯文本 ping 预检（可选，加在 `cli.py` 的 `_run_pipeline` 里），若 `adaptive_thinking_required` 且 `args.llm_max_output_tokens < 16384` → 打印 `ERROR: 当前 model 强制 adaptive thinking，视觉调用需 --llm-max-output-tokens >= 16384（单次 ~116s），或换模型`。

- [ ] **Step 4: 跑测试** + `pytest tests/ -k "llm_backend or thought or parse_failure" -q`。
- [ ] **Step 5: Commit**

---

### Task 10: OCR 识别子进程隔离 + 每图失败降级（阻止 EasyOCR 崩溃带走整篇）

**Files:**
- Modify: `src/rlpe/ocr.py`（`OCRBackend.recognize` 301、`_ocr_array_locked` 343）
- Create: `src/rlpe/ocr_worker.py`（子进程入口：读 stdin 的 npz/路径 → 输出 JSON tokens）
- Test: `tests/test_live_20261220_ocr_isolation.py`

**Interfaces:**
- Consumes: `OCRBackend` 现有 `recognize(image) -> list[OCRToken]` 与 `OCRToken` 序列化方法
- Produces: `OCRBackend.isolated: bool`（默认 True，可 `extra["ocr_isolated"]=False` 关闭）；`OCRBackend.recognize` 在隔离模式下把数组写到 `tempfile.NamedTemporaryFile(suffix=".npy")`，用 `subprocess.run([sys.executable, "-m", "rlpe.ocr_worker", path], timeout=ocr_call_timeout_sec, capture_output=True)`；`returncode != 0` 或超时 → 记 warning + `self.crash_count += 1`，返回 `[]`（不再抛、不再炸整个 worker）

背景：EasyOCR `craft.py`→`torch._conv_forward` 随机 exit `3221225477`；已试 `OMP/MKL=1/4`、`clamp_torch_threads` 1/4、进程内/子进程隔离均会崩，Ito 靠第 2 个 worker attempt 才成功，Liang/Lawler/Zhang 4 次全崩。把“每张图的 OCR”隔离成独立进程后，单张图崩溃成本 = 1 张图。

- [ ] **Step 1: 写失败测试**（用 monkeypatch 把子进程命令换成 `python -c "import sys; sys.exit(3221225477 & 0xFF)"`）
```python
import numpy as np
from rlpe.ocr import OCRBackend

def test_ocr_worker_crash_returns_empty_and_counts(monkeypatch, tmp_path):
    be = OCRBackend(backend="easyocr", lang="en", isolated=True)
    calls = []
    def fake_run(cmd, **kw):
        calls.append(cmd)
        return __import__("subprocess").CompletedProcess(cmd, 13, b"", b"boom")
    monkeypatch.setattr("rlpe.ocr.subprocess.run", fake_run)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    assert be.recognize(img) == []
    assert be.crash_count == 1
    assert len(calls) == 1
```

- [ ] **Step 2: 运行确认失败**（当前 `recognize` 会尝试初始化本地 EasyOCR）。

- [ ] **Step 3: 实现**
  - `ocr_worker.py`：
```python
"""One-shot OCR worker: python -m rlpe.ocr_worker <image.npy>  -> JSON tokens on stdout."""
import json, sys
import numpy as np
from .ocr import OCRBackend, OCRToken

def main() -> int:
    path = sys.argv[1]
    be = OCRBackend(backend=sys.argv[2] if len(sys.argv) > 2 else "easyocr", lang=sys.argv[3] if len(sys.argv) > 3 else "en", isolated=False)
    img = np.load(path)
    toks = be.recognize(img)
    print(json.dumps([t.to_dict() if hasattr(t, "to_dict") else t.__dict__ for t in toks]))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```
  - `OCRBackend.__init__` 加 `self.isolated = bool(isolated)`、`self.crash_count = 0`、`self.ocr_call_timeout_sec = int(extra.get("ocr_call_timeout_sec", 120))`；`pipeline.py` 构造 `OCRBackend` 处把 `extra.get("ocr_isolated", True)` 传入。
  - `recognize()`（301）：隔离模式分支——写 `.npy` 临时文件（用 `os.unlink` 清理；若被安全策略拦就放 `tempfile.mkdtemp` 并留待清理），`subprocess.run([sys.executable, "-m", "rlpe.ocr_worker", path, self.backend, self.lang], timeout=..., capture_output=True)`；`returncode == 0` 时解析 stdout JSON 组装 `OCRToken`，否则 `self.crash_count += 1; logger.warning("OCR worker crashed rc=%s — dropping this image", rc); return []`。
  - 非隔离模式保持现有 `_ocr_array_locked` 路径（回归用）。

- [ ] **Step 4: 跑测试**；再跑既有 OCR 测试 `pytest tests/ -k ocr -q`（单线程，不并发）。
- [ ] **Step 5: Commit**

---

### Task 11: 每图 checkpoint，崩溃重试不再从 0 重跑

**Files:**
- Modify: `src/rlpe/pipeline.py`（`parallel_figures` 3630–3700 附近、checkpoint 写入 4179 附近）
- Test: `tests/test_live_20261220_figure_checkpoint.py`

**Interfaces:**
- Produces: 工作目录 `_checkpoints/<paper_id>.figures.jsonl`，每行 `{"figure_id": ..., "rows": [...]}`；重试时已存在 figure_id 直接回放 rows，跳过重算

背景：Ito 一次跑 31 分钟、175 个面板，崩溃重试要从头再跑全部 LLM 调用；已有 `_checkpoints/<paper_id>.done` 只是整篇完成后标记。

- [ ] **Step 1: 写失败测试**：用 2 个假 figure，首个处理成功写入 checkpoint 后让第 2 个抛异常；断言第二次运行的处理器只被调用 1 次（第 1 个 figure 从 checkpoint 回放）。
- [ ] **Step 2: 实现**：在 figure 结果落盘前 append 一行 JSON 到 `<workdir>/_checkpoints/<paper_id>.figures.jsonl`（加 `with open(...)` + fsync）；paper 开始时若有该文件先读成 `dict[figure_id, rows]`，executor 提交前短路。所有 LLM 结果复用 `llm_usage.json` 的累计口径，避免重复计费。
- [ ] **Step 3: 跑测试** + `tests/test_*checkpoint*` 既有回归。
- [ ] **Step 4: Commit**

---

### Task 12: 重跑 Ito 2021 验收 + 核对清单

**Files:**
- 不修改源码；只写验收记录 `docs/plans/2026-12-20-live-test-verify.md`（可选）

**步骤（全部在 `D:/rlpe_out/live_20261220/` 下新 work 目录）**
- [ ] **Step 1:** 用 ito3 同款命令重跑，work 目录用新后缀（如 `work_ito7`）：
```powershell
$env:PYTHONPATH='D:/GIthub/RLPE-Radiolarian-Plate-Extractor/src'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'; $env:PYTHONUNBUFFERED='1'; $env:QT_QPA_PLATFORM='offscreen'
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:RLPE_DATA_OUTBOUND_OPT_IN='1'
$out='D:/rlpe_out/live_20261220'
& 'D:/Program Files/ananconda3/envs/RLPE/python.exe' -m rlpe `
  --pdf-dir (Join-Path $out 'one_ito') --work-dir (Join-Path $out 'work_ito7') `
  --disable-grobid --use-opendataloader --ocr-backend easyocr --ocr-lang en `
  --llm-backend anthropic --llm-profile Minimax --llm-model MiniMax-M3.1-Flash `
  --llm-max-output-tokens 16384 --llm-enhanced-mode --llm-max-concurrent 4 `
  --data-outbound-policy api_full --i-understand-data-leaves-my-machine --num-workers 1 -v *> (Join-Path $out 'run_ito7.log')
```
（若 Task 9 已实现 adaptive-thinking 预检，`--llm-max-output-tokens 16384` 也可由预检自动提示。）
- [ ] **Step 2:** 逐项核对下列断言（跑 python 脚本读 `work_ito7/output/manifests/{matches.jsonl,run_output.json}`）：
  1. `Fig.4` figure 的 `image_path` basename 为 `imageFile4.png`，`Fig.5` 为 `imageFile5.png`，无两 figure 共用同一 basename。
  2. `Fig.4` caption 含 `Triassocampe? sp.`；`Fig.6` caption 含 `25–28) Closed nassellarian`。
  3. 物种行里凡 caption 原文为 `sp. cf. X` 的，输出 species 必须含 `cf.` 且 `metadata["open_nomenclature_strength"] == "cf."`、confidence ≤ 0.55。
  4. `taxa` 中不存在 `genus == "Closed"`；`Closed nassellarian` 记录 genus/epithet 均为 None。
  5. `papers[0].title` 不是 `地質調査研究報告…`；`journal` 不是 `Archaeodictyomitra sp. Fig`。
  6. `samples` 中没有 `L_(…)`。
  7. `llm_usage.json` 里 `errors` 显著下降（不再 80/378），并新增 `thinking_truncated_calls`。
  8. `work_ito7/output/panels` 数量不减少（≥ 175），且 `Fig.7`/`Fig.8`/`Fig.9` 都进入最终 figures（Fig.8 需有 25 面板）。
- [ ] **Step 3:** 记录 before/after 对比表到最终回复；若某断言失败，回到对应 Task 修。

---

## 自检（Self-Review）

**Spec 覆盖检查（对照 `report_live_20261220.md` 第 3.3 节 8 条问题）：**
1. 图件错配 → Task 3（单图邻接认领）+ Task 4（救援不复用 + 不变量）。
2. 命名过度声称 `sp. cf.` → Task 5。
3. `Closed nassellarian` taxon 归一化 → Task 6。
4. 图注截断 → Task 1（续行拼接）+ Task 2（前缀归一化）。
5. 元数据错乱 title/journal → Task 7。
6. 样本号 `L_(1)` → Task 8。
7. 两次运行不一致 → Task 11（checkpoint 复用）+ Task 9（thinking 截断导致的大量随机 fallback 是主因之一）；残余温度采样差异需在验收中观察。
8. review 几乎全 excluded（低置信度） → Task 5 的 confidence 上限 + Task 9 减少解析失败后面板行覆盖率提升，Task 12 第 7 条量化。

**阻塞项对应：** EasyOCR 崩溃 → Task 10（每图隔离）+ Task 11（断点续跑）；MiniMax-M3.1-Flash adaptive thinking → Task 9（识别/预算/预检）。

**Placeholder scan：** 全部 Task 给出测试代码与实现片段；Task 11 的 checkpoint 片段较简（只给接口与行为断言），实现时按现有 `_checkpoints` 写法落地。

**Type consistency：** `_stitch_caption_blocks` / `_normalize_od_caption_text` / `_select_caption_adjacent_image`（extractor）；`caption_nomenclature_strength_for_label`（semantic_engine）；`cleanup_journal`（metadata cleanup）；`thinking_truncated_calls` / `adaptive_max_tokens` / `truncated_thinking`（llm_backends）；`isolated` / `crash_count`（ocr.py）——命名在 Task 间一致。
