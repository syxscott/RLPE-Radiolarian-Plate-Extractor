# 删除共享地质、标本文本复制与分割图像导出实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 删除标注工作台的共享地质数据交互，新增同文档标本文本数据（含证据）的一次性复制，并在导出中按 `属名_种名_作者20xx_plate1_01.png` 裁剪导出标本图像。

**Architecture:** 后端新增 `naming`（命名与规划）、`citation`（作者年份提取）、`image_export`（PyMuPDF 裁剪与 ZIP）三个小模块，导出路由按 `format=images` 返回 ZIP，并在现有 JSONL/CSV/XLSX 增加 `image_filename`。前端删除 `GeoContextStore` 与共享 UI，地质字段改为直接写标本卡 `geo_context_snapshot`；复制逻辑放进可 Node 测试的 `specimen-copy.js`；导出面板增加作者年份输入与图像 ZIP 选项。

**Tech Stack:** Python 3.11、FastAPI、Pydantic、PyMuPDF、pytest、原生 ES modules、Node test、Playwright。

**Spec:** `docs/superpowers/specs/2026-12-25-annotation-copy-image-export-design.md`

## Global Constraints

- 全程中文；Python 用 conda `dev` 环境；pytest 前设 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。
- 每个后端任务完成实现后对改动文件执行 `conda run -n dev ruff format <files>`，再以 `ruff check` 与 `ruff format --check` 验证。
- 不提交 git、不 push、不切分支、不建 worktree、不创建 Release；每个任务末尾只做本地测试与 diff 检查，不执行 `git commit`。
- `main` 已有大量未提交改动，禁止 `git checkout -- .`、`git reset`、`git stash` 或编辑无关文件。
- 独立标注库是唯一真源；RLPE 只读适配，不写回 `matches.jsonl` / `corrections.jsonl`。
- `image_verified=true` 仅在用户明确勾选时输出；复制不复制 `image_verified`。
- 旧 `geo_context_id` 与旧证据 `geo_context_id` 只读兼容，不静默改写、不回填旧文档。
- 输入草稿仍先写 IndexedDB，800ms 防抖同步；新地质草稿字段统一 `geo_context_snapshot.<field>`。
- 命名规则固定为：`属名_种名_作者20xx_plateN_SEQ.png`；缺属种 `indet` / `sp`；重名 `-2`、`-3`；序号补零两位，空值同 plate 分组自动顺延。
- 作者年份提取不得使用 PDF 元数据 `author`；提取失败依次回退文件名 stem、`unknown`。
- 裁剪比例常量 `IMAGE_EXPORT_SCALE = 3.0`。
- 测试命令：后端 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n dev pytest ...`；Node `node --test tests/e2e/<file>.node.test.mjs`；Playwright 在 `tests/e2e` 下用 `RLPE_E2E_PORT=8766 npx --no-install playwright test --workers=1 --reporter=line`。

---

## 文件结构

后端：

- `src/rlpe/annotation/naming.py`（新）：分类/图版字段解析、文件名段清理、`SpecimenImagePlan` 与 `plan_specimen_images`，唯一命名真源。
- `src/rlpe/annotation/citation.py`（新）：`extract_citation` 与 `citation_for_document`。
- `src/rlpe/annotation/image_export.py`（新）：`crop_region_png`、`manifest_csv`、`build_image_zip`。
- `src/rlpe/annotation/export.py`（改）：委托命名给 `naming.py`，新增 `image_filename` 与 `author_year` 参数。
- `src/rlpe/api/routers/annotation_exports.py`（改）：`format=images`、`author_year` 查询参数、`GET /annotations/documents/{id}/citation`。

前端：

- `web/js/annotation/specimen-copy.js`（新）：复制计划与事件编排，Node 可测。
- `web/js/annotation/app.js`（改）：删除共享流程，接入复制弹窗、地质直写与旧卡确认、确认弹窗助手。
- `web/js/annotation/specimen-card.js`（改）：删除共享控件与文案。
- `web/js/annotation/evidence-popover.js`（改）：只保留“当前标本”附件。
- `web/js/annotation/geo-context.js`（删）。
- `web/js/annotation/export-panel.js`（改）：作者年份输入、图像 ZIP 选项、citation 预填。
- `web/annotation.html`（改）：删共享按钮、加复制按钮与版本参数。

测试：

- 新：`tests/test_annotation_naming.py`、`tests/test_annotation_citation.py`、`tests/test_annotation_image_export.py`、`tests/e2e/specimen-copy.node.test.mjs`。
- 改：`tests/test_annotation_export.py`、`tests/test_annotation_export_api.py`、`tests/e2e/annotation.spec.js`、`tests/e2e/annotation-input-draft.spec.js`、`tests/e2e/annotation-collaboration-offline-export.spec.js`。
- 删：`tests/e2e/geo-context.node.test.mjs`。

---

### Task 1: 标注图像命名规则模块

**Files:**
- Create: `src/rlpe/annotation/naming.py`
- Test: `tests/test_annotation_naming.py`

**Interfaces:**
- Consumes: `AnnotationState`（`src/rlpe/annotation/models.py`）。
- Produces:
  - `SpecimenImagePlan`（frozen dataclass）：字段 `specimen_id, page_no, region_id, filename, genus, species, author_year, plate_part, sequence, sequence_auto, status, warnings`
  - `card_taxon_parts(card) -> tuple[str, str, str]`
  - `card_taxon_name(card) -> str`
  - `card_figure_fields(card) -> tuple[str, str]`
  - `sanitize_author_year(value: str | None) -> str`
  - `plate_segment(figure_label) -> tuple[str, bool]`
  - `has_usable_region_geometry(region) -> bool`
  - `plan_specimen_images(state, author_year=None, source_paper=None) -> list[SpecimenImagePlan]`
  - `image_filename_map(state, author_year=None, source_paper=None) -> dict[str, str | None]`

- [ ] **Step 1: 写失败测试**

```python
import pytest

from rlpe.annotation.models import AnnotationState
from rlpe.annotation.naming import (
    card_taxon_parts,
    image_filename_map,
    plan_specimen_images,
    plate_segment,
    sanitize_author_year,
)


def make_state(cards, regions=None):
    return AnnotationState(
        document_id="doc1",
        revision=2,
        specimen_cards=cards,
        regions=regions or {},
    )


def region(page_id="p1", bbox=None):
    return {
        "page_id": page_id,
        "normalized_bbox": bbox or [0.1, 0.1, 0.2, 0.2],
        "pdf_bbox": [10, 10, 20, 20],
    }


@pytest.mark.parametrize(
    ("label", "expected_part", "expected_missing"),
    [
        ("Plate 1", "plate1", False),
        ("Figure 4", "fig4", False),
        ("12", "plate12", False),
        ("fig. 4B", "fig4b", False),
        ("fig. A", "plate", True),
        ("", "plate", True),
    ],
)
def test_plate_segment_preserves_kind_and_digits(label, expected_part, expected_missing):
    assert plate_segment(label) == (expected_part, expected_missing)


def test_full_filename_uses_taxon_author_plate_and_sequence():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "family": "F",
                "genus": "Pylostephanidium",
                "species": "longispinosum",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {"r1": region()},
    )

    plans = plan_specimen_images(state, author_year="Carter&Orchard2013")

    assert len(plans) == 1
    plan = plans[0]
    assert plan.filename == "Pylostephanidium_longispinosum_Carter&Orchard2013_plate1_01.png"
    assert plan.status == "exported"
    assert plan.warnings == ()
    assert plan.sequence_auto is False


def test_missing_taxon_and_plate_use_placeholders():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "",
                "species": "",
                "figure_label": "fig. A",
                "specimen_number": "2",
            }
        },
        {"r1": region()},
    )

    plan = plan_specimen_images(state, author_year="Carter&Orchard2013")[0]

    assert plan.filename == "indet_sp_Carter&Orchard2013_plate_02.png"
    assert {"missing_genus", "missing_species", "plate_missing"} <= set(plan.warnings)


def test_auto_sequence_continues_max_in_same_plate_group():
    base = {"page_id": "p1", "genus": "Genus", "species": "one", "figure_label": "Plate 1"}
    state = make_state(
        {
            "s1": {**base, "region_id": "r1", "specimen_number": "3"},
            "s2": {**base, "region_id": "r2", "specimen_number": ""},
            "s3": {**base, "region_id": "r3", "specimen_number": ""},
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
            "r3": region(bbox=[0.5, 0.1, 0.6, 0.2]),
        },
    )

    plans = plan_specimen_images(state, author_year="Author2020")

    assert [plan.sequence for plan in plans] == ["03", "04", "05"]
    assert [plan.sequence_auto for plan in plans] == [False, True, True]
    assert "auto_sequence" in plans[1].warnings


def test_duplicate_filenames_get_suffix():
    base = {
        "page_id": "p1",
        "genus": "Genus",
        "species": "one",
        "figure_label": "Plate 1",
        "specimen_number": "1",
    }
    state = make_state(
        {
            "s1": {**base, "region_id": "r1"},
            "s2": {**base, "region_id": "r2"},
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
        },
    )

    plans = plan_specimen_images(state, author_year="Author2020")

    assert [plan.filename for plan in plans] == [
        "Genus_one_Author2020_plate1_01.png",
        "Genus_one_Author2020_plate1_01-2.png",
    ]
    assert "duplicate_suffix" in plans[1].warnings


def test_missing_region_is_skipped():
    state = make_state({"s1": {"page_id": "p1", "region_id": "missing", "genus": "Genus"}})

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.status == "skipped"
    assert plan.filename is None
    assert "missing_region" in plan.warnings


def test_invalid_bbox_is_skipped():
    state = make_state(
        {"s1": {"page_id": "p1", "region_id": "r1", "genus": "Genus"}},
        {"r1": {"page_id": "p1", "normalized_bbox": [0.5, 0.5, 0.1, 0.1]}},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.status == "skipped"
    assert plan.filename is None
    assert "invalid_bbox" in plan.warnings


def test_author_falls_back_to_source_paper_then_unknown():
    card = {
        "page_id": "p1",
        "region_id": "r1",
        "genus": "Genus",
        "species": "one",
        "figure_label": "Plate 1",
        "specimen_number": "1",
    }
    state = make_state({"s1": card}, {"r1": region()})

    from_stem = plan_specimen_images(state, source_paper="Carter & Orchard 2013")[0]
    assert from_stem.author_year == "Carter&Orchard2013"
    assert from_stem.filename == "Genus_one_Carter&Orchard2013_plate1_01.png"
    assert "author_year_fallback" in from_stem.warnings

    unknown = plan_specimen_images(state)[0]
    assert unknown.author_year == "unknown"
    assert unknown.filename == "Genus_one_unknown_plate1_01.png"


def test_legacy_taxon_token_fallback_skips_qualifiers():
    _, genus, species = card_taxon_parts({"taxon_normalized": "Genus cf. species"})

    assert (genus, species) == ("Genus", "species")


def test_sanitize_author_year_removes_spaces_and_illegal_chars():
    assert sanitize_author_year(" Carter & Orchard 2013: ") == "Carter&Orchard2013"
    assert sanitize_author_year("") == ""


def test_image_filename_map_keys_by_specimen_id():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            },
            "s2": {
                "page_id": "p1",
                "region_id": "r2",
                "genus": "Genus",
                "species": "two",
                "figure_label": "Plate 1",
                "specimen_number": "2",
            },
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
        },
    )

    assert image_filename_map(state, author_year="Author2020") == {
        "s1": "Genus_one_Author2020_plate1_01.png",
        "s2": "Genus_two_Author2020_plate1_02.png",
    }
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_naming.py -q
```

Expected: FAIL（`ModuleNotFoundError: rlpe.annotation.naming`）。

- [ ] **Step 3: 实现 `naming.py`**

```python
"""Specimen image naming rules shared by tabular and image exports."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .models import AnnotationState

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_PLATE_RE = re.compile(r"^\s*(plate|pl|figure|fig)?\.?\s*0*(\d+)\s*([a-z])?", re.IGNORECASE)
_PAGE_ID_RE = re.compile(r"^p(\d+)$")
_TAXON_QUALIFIERS = {
    "cf",
    "aff",
    "sp",
    "spp",
    "sensu",
    "indet",
    "gr",
    "subsp",
    "var",
    "group",
    "f",
    "?",
}


@dataclass(frozen=True)
class SpecimenImagePlan:
    specimen_id: str
    page_no: int | None
    region_id: str | None
    filename: str | None
    genus: str
    species: str
    author_year: str
    plate_part: str
    sequence: str | None
    sequence_auto: bool
    status: str
    warnings: tuple[str, ...] = ()


def _is_taxon_qualifier(token: str) -> bool:
    return token.lower().rstrip(".") in _TAXON_QUALIFIERS


def card_taxon_parts(card: dict[str, Any]) -> tuple[str, str, str]:
    legacy_name = card.get("taxon_normalized") or card.get("taxon_verbatim") or ""
    tokens = legacy_name.split() if isinstance(legacy_name, str) else []
    family = card.get("family") or ""
    genus = card.get("genus") or (tokens[0] if tokens else "")
    legacy_species = next((token for token in tokens[1:] if not _is_taxon_qualifier(token)), "")
    species = card.get("species") or legacy_species
    return str(family), str(genus), str(species)


def card_taxon_name(card: dict[str, Any]) -> str:
    _, genus, species = card_taxon_parts(card)
    if genus and species and not species.startswith(f"{genus} "):
        return f"{genus} {species}"
    return species or genus or str(card.get("taxon_normalized") or card.get("taxon_verbatim") or "")


def card_figure_fields(card: dict[str, Any]) -> tuple[str, str]:
    figure_label = card.get("figure_label") or card.get("figure_id") or ""
    specimen_number = card.get("specimen_number") or card.get("panel_id") or ""
    return str(figure_label), str(specimen_number)


def sanitize_author_year(value: str | None) -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("", str(value or ""))
    return re.sub(r"\s+", "", cleaned).strip(".")


def _clean_component(value: Any) -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("", str(value or "").strip())
    return re.sub(r"\s+", "-", cleaned).strip(".")


def plate_segment(figure_label: Any) -> tuple[str, bool]:
    text = str(figure_label or "").strip()
    match = _PLATE_RE.match(text)
    if not match:
        return "plate", True
    prefix, digits, suffix = match.groups()
    kind = "fig" if prefix and prefix.lower().startswith("fig") else "plate"
    return f"{kind}{int(digits)}{(suffix or '').lower()}", False


def _format_sequence(raw: Any) -> str | None:
    text = _clean_component(raw)
    if not text:
        return None
    if text.isdigit():
        return text.zfill(2)
    return text.lower()


def _is_bbox(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
        and all(item >= 0 for item in value)
        and value[0] < value[2]
        and value[1] < value[3]
    )


def has_usable_region_geometry(region: Any) -> bool:
    if not isinstance(region, dict):
        return False
    if _is_bbox(region.get("pdf_bbox")):
        return True
    normalized = region.get("normalized_bbox")
    return (
        isinstance(normalized, list)
        and len(normalized) == 4
        and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in normalized
        )
        and all(0 <= item <= 1 for item in normalized)
        and normalized[0] < normalized[2]
        and normalized[1] < normalized[3]
    )


def _page_no(state: AnnotationState, card: dict[str, Any]) -> int | None:
    region = state.regions.get(str(card.get("region_id") or ""), {})
    for page_id in (card.get("page_id"), region.get("page_id")):
        match = _PAGE_ID_RE.fullmatch(str(page_id or ""))
        if match:
            return int(match.group(1))
    return None


def _order_key(state: AnnotationState, card: dict[str, Any]) -> tuple[Any, ...]:
    region = state.regions.get(str(card.get("region_id") or ""), {})
    bbox = region.get("normalized_bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        bbox_key = tuple(float(item) for item in bbox)
    else:
        bbox_key = (0.0, 0.0, 0.0, 0.0)
    page_no = _page_no(state, card)
    return (page_no is None, page_no or 0, bbox_key, str(card.get("id") or ""))


def plan_specimen_images(
    state: AnnotationState,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> list[SpecimenImagePlan]:
    explicit = sanitize_author_year(author_year)
    if explicit:
        effective_author, author_fallback = explicit, False
    else:
        stem = sanitize_author_year(source_paper)
        effective_author, author_fallback = (stem, True) if stem else ("unknown", True)

    ordered = sorted(
        ((specimen_id, {**card, "id": card.get("id") or specimen_id}) for specimen_id, card in state.specimen_cards.items()),
        key=lambda item: _order_key(state, item[1]),
    )
    drafts: list[dict[str, Any]] = []
    for specimen_id, card in ordered:
        region_id = card.get("region_id")
        region = state.regions.get(region_id) if isinstance(region_id, str) else None
        page_no = _page_no(state, card)
        figure_label, specimen_number = card_figure_fields(card)
        plate_part, plate_missing = plate_segment(figure_label)
        warnings: list[str] = []
        if plate_missing:
            warnings.append("plate_missing")
        _, genus_raw, species_raw = card_taxon_parts(card)
        genus = _clean_component(genus_raw)
        if not genus:
            genus = "indet"
            warnings.append("missing_genus")
        species = _clean_component(species_raw)
        if not species:
            species = "sp"
            warnings.append("missing_species")
        sequence = _format_sequence(specimen_number)
        sequence_auto = sequence is None
        if sequence_auto:
            warnings.append("auto_sequence")
        if author_fallback:
            warnings.append("author_year_fallback")
        status = "exported"
        if not region:
            status = "skipped"
            warnings.append("missing_region")
        elif not has_usable_region_geometry(region) or page_no is None:
            status = "skipped"
            warnings.append("invalid_bbox")
        drafts.append(
            {
                "specimen_id": specimen_id,
                "page_no": page_no,
                "region_id": str(region_id) if region_id else None,
                "genus": genus,
                "species": species,
                "plate_part": plate_part,
                "sequence": sequence,
                "sequence_auto": sequence_auto,
                "status": status,
                "warnings": warnings,
                "manual_number": int(sequence) if sequence and sequence.isdigit() else None,
            }
        )

    max_by_plate: dict[str, int] = {}
    for draft in drafts:
        if draft["manual_number"] is not None:
            current = max_by_plate.get(draft["plate_part"], 0)
            max_by_plate[draft["plate_part"]] = max(current, draft["manual_number"])
    for draft in drafts:
        if draft["sequence"] is None:
            next_number = max_by_plate.get(draft["plate_part"], 0) + 1
            max_by_plate[draft["plate_part"]] = next_number
            draft["sequence"] = str(next_number).zfill(2)

    used: set[str] = set()
    plans: list[SpecimenImagePlan] = []
    for draft in drafts:
        warnings = list(draft["warnings"])
        base = (
            f"{draft['genus']}_{draft['species']}_{effective_author}"
            f"_{draft['plate_part']}_{draft['sequence']}"
        )
        filename: str | None = None
        if draft["status"] == "exported":
            candidate = f"{base}.png"
            suffix = 2
            while candidate in used:
                candidate = f"{base}-{suffix}.png"
                suffix += 1
            if candidate != f"{base}.png":
                warnings.append("duplicate_suffix")
            used.add(candidate)
            filename = candidate
        plans.append(
            SpecimenImagePlan(
                specimen_id=draft["specimen_id"],
                page_no=draft["page_no"],
                region_id=draft["region_id"],
                filename=filename,
                genus=draft["genus"],
                species=draft["species"],
                author_year=effective_author,
                plate_part=draft["plate_part"],
                sequence=draft["sequence"],
                sequence_auto=draft["sequence_auto"],
                status=draft["status"],
                warnings=tuple(warnings),
            )
        )
    return plans


def image_filename_map(
    state: AnnotationState,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> dict[str, str | None]:
    return {
        plan.specimen_id: plan.filename
        for plan in plan_specimen_images(state, author_year=author_year, source_paper=source_paper)
    }
```

- [ ] **Step 4: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_naming.py -q
conda run -n dev ruff check src/rlpe/annotation/naming.py tests/test_annotation_naming.py
```

Expected: PASS；ruff 无错误。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- src/rlpe/annotation/naming.py tests/test_annotation_naming.py
```

---

### Task 2: PDF 作者年份提取

**Files:**
- Create: `src/rlpe/annotation/citation.py`
- Test: `tests/test_annotation_citation.py`

**Interfaces:**
- Consumes: `rlpe.annotation.naming.sanitize_author_year`。
- Produces:
  - `CitationInfo`（frozen dataclass）：`author_year: str | None, authors: list[str], year: str | None, source: str`
  - `extract_citation(pdf_path: Path) -> CitationInfo`
  - `citation_for_document(pdf_path: Path, filename: str) -> dict[str, object]`，返回键 `author_year, authors, year, source`，`source` ∈ `pdf_text` / `pdf_metadata` / `filename`。

- [ ] **Step 1: 写失败测试**

```python
from pathlib import Path

from rlpe.annotation.citation import citation_for_document, extract_citation


def write_pdf(path: Path, lines: list[str], metadata: dict | None = None) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    if metadata:
        doc.set_metadata(metadata)
    doc.save(str(path))
    doc.close()


def test_extract_authors_and_year_from_first_page(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(
        pdf,
        [
            "INTERCALIBRATION OF CONODONT AND RADIOLARIAN FAUNAS FROM THE CARNIAN",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
            "Tanner, L.H., eds., 2013, The Triassic System. Bulletin 61.",
        ],
        metadata={"author": "justin.spielmann"},
    )

    info = extract_citation(pdf)

    assert info.author_year == "Carter&Orchard2013"
    assert info.authors == ["Carter", "Orchard"]
    assert info.year == "2013"
    assert info.source == "pdf_text"


def test_metadata_author_is_never_used(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(
        pdf,
        ["SOME TITLE", "Tanner, L.H., eds., 2013, The Triassic System."],
        metadata={"author": "justin.spielmann", "title": "typesetter"},
    )

    assert extract_citation(pdf).author_year is None


def test_metadata_creation_date_is_year_fallback(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(
        pdf,
        [
            "INTERCALIBRATION OF CONODONT FAUNAS",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
        ],
        metadata={"creationDate": "D:20130426135332Z"},
    )

    info = extract_citation(pdf)

    assert info.author_year == "Carter&Orchard2013"
    assert info.source == "pdf_metadata"


def test_citation_falls_back_to_filename_stem(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, ["SOME TITLE WITHOUT AUTHORS"])

    citation = citation_for_document(pdf, "Carter & Orchard 2013 Carnian-Norian")

    assert citation["author_year"] == "Carter&Orchard2013Carnian-Norian"
    assert citation["source"] == "filename"


def test_citation_returns_none_when_everything_missing(tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, ["SOME TITLE WITHOUT AUTHORS"])

    citation = citation_for_document(pdf, "")

    assert citation["author_year"] is None
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_citation.py -q
```

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现 `citation.py`**

```python
"""Extract an author-year label from the first page of a PDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .naming import sanitize_author_year

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_AUTHOR_SPLIT_RE = re.compile(r"\s+(?:AND|&)\s+|;\s*")
_STOPWORDS_RE = re.compile(r"\b(?:OF|FROM|THE|IN|ON|FOR|WITH|TO|AT|BY|A|AN)\b")
_METADATA_DATE_RE = re.compile(r"^(?:D:)?(\d{4})")
_CITATION_VENUE_RE = re.compile(
    r"(?:Journal|Bulletin|Museum|Press|Memoir|Proceedings|Transactions|eds\.|Special Paper)",
    re.IGNORECASE,
)
_SUPERSCRIPT_RE = re.compile(r"[0-9*†‡]+$")


@dataclass(frozen=True)
class CitationInfo:
    author_year: str | None
    authors: list[str]
    year: str | None
    source: str


def _surname(segment: str) -> str | None:
    cleaned = _SUPERSCRIPT_RE.sub("", segment.strip())
    cleaned = re.sub(r"[^A-Za-z.'\- ]", " ", cleaned)
    words = [word for word in cleaned.split() if word]
    if len(words) < 2:
        return None
    last = words[-1].strip(".")
    if len(last) < 2 or not last[0].isalpha():
        return None
    return last[0].upper() + last[1:].lower()


def _extract_authors(lines: list[str]) -> list[str]:
    for line in lines[:20]:
        text = line.strip()
        if not text or len(text) > 160:
            continue
        if _STOPWORDS_RE.search(text):
            continue
        if text != text.upper():
            continue
        segments = [part for part in _AUTHOR_SPLIT_RE.split(text) if part.strip()]
        if len(segments) < 2:
            continue
        surnames = [_surname(segment) for segment in segments]
        if any(name is None for name in surnames):
            continue
        return [name for name in surnames if name]
    return []


def _extract_year(lines: list[str], metadata: dict[str, str]) -> tuple[str | None, str]:
    for line in lines:
        if "©" in line or "copyright" in line.lower():
            match = _YEAR_RE.search(line)
            if match:
                return match.group(1), "pdf_text"
    for line in lines:
        if _CITATION_VENUE_RE.search(line):
            match = _YEAR_RE.search(line)
            if match:
                return match.group(1), "pdf_text"
    years = [int(year) for line in lines for year in _YEAR_RE.findall(line)]
    if years:
        return str(max(years)), "pdf_text"
    raw_date = str(metadata.get("creationDate") or "") or str(metadata.get("modDate") or "")
    match = _METADATA_DATE_RE.match(raw_date)
    if match and 1800 <= int(match.group(1)) <= 2100:
        return match.group(1), "pdf_metadata"
    return None, "pdf_text"


def extract_citation(pdf_path: Path) -> CitationInfo:
    import pymupdf

    with pymupdf.open(str(pdf_path)) as doc:
        if doc.page_count < 1:
            return CitationInfo(None, [], None, "pdf_text")
        lines = [
            line.strip()
            for line in doc.load_page(0).get_text().splitlines()
            if line.strip()
        ]
        metadata = dict(doc.metadata or {})
    authors = _extract_authors(lines)
    year, year_source = _extract_year(lines, metadata)
    if authors and year:
        return CitationInfo(f"{'&'.join(authors)}{year}", authors, year, year_source)
    return CitationInfo(None, authors, year, year_source)


def citation_for_document(pdf_path: Path, filename: str) -> dict[str, object]:
    info = extract_citation(pdf_path)
    if info.author_year:
        return {
            "author_year": info.author_year,
            "authors": info.authors,
            "year": info.year,
            "source": info.source,
        }
    stem = sanitize_author_year(filename)
    return {
        "author_year": stem or None,
        "authors": info.authors,
        "year": info.year,
        "source": "filename" if stem else info.source,
    }
```

- [ ] **Step 4: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_citation.py -q
conda run -n dev ruff check src/rlpe/annotation/citation.py tests/test_annotation_citation.py
```

Expected: PASS。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- src/rlpe/annotation/citation.py tests/test_annotation_citation.py
```

---
### Task 3: 图像裁剪与 ZIP 打包

**Files:**
- Create: `src/rlpe/annotation/image_export.py`
- Test: `tests/test_annotation_image_export.py`

**Interfaces:**
- Consumes: `naming.plan_specimen_images`、`naming.SpecimenImagePlan`、`AnnotationState`。
- Produces:
  - `IMAGE_EXPORT_SCALE = 3.0`
  - `crop_region_png(doc, page_no, region) -> bytes | None`（`doc` 为 PyMuPDF Document）
  - `manifest_csv(plans: list[SpecimenImagePlan]) -> str`
  - `build_image_zip(state, pdf_path, *, author_year=None, source_paper=None) -> bytes`，ZIP 内为若干 PNG + `manifest.csv`。

- [ ] **Step 1: 写失败测试**

```python
import csv
import io
import struct
import zipfile
from pathlib import Path

from rlpe.annotation.image_export import build_image_zip
from rlpe.annotation.models import AnnotationState


def write_pdf(path: Path, *, rotation: int = 0) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.draw_rect(pymupdf.Rect(50, 50, 150, 150), color=(1, 0, 0), fill=(1, 0, 0))
    if rotation:
        page.set_rotation(rotation)
    doc.save(str(path))
    doc.close()


def make_state(region_id: str = "r1") -> AnnotationState:
    return AnnotationState(
        document_id="doc1",
        revision=1,
        specimen_cards={
            "s1": {
                "page_id": "p1",
                "region_id": region_id,
                "family": "F",
                "genus": "Pylostephanidium",
                "species": "longispinosum",
                "figure_label": "Plate 1",
                "specimen_number": "1",
                "image_verified": False,
            }
        },
        regions={
            "r1": {
                "page_id": "p1",
                "normalized_bbox": [0.125, 0.125, 0.375, 0.375],
                "pdf_bbox": [50, 50, 150, 150],
            }
        },
    )


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_image_zip_contains_cropped_png_and_manifest(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)

    data = build_image_zip(make_state(), pdf_path, author_year="Carter&Orchard2013")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        filename = "Pylostephanidium_longispinosum_Carter&Orchard2013_plate1_01.png"
        assert names == {filename, "manifest.csv"}
        assert png_size(archive.read(filename)) == (300, 300)
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))

    assert rows == [
        {
            "specimen_id": "s1",
            "page_no": "1",
            "region_id": "r1",
            "filename": filename,
            "genus": "Pylostephanidium",
            "species": "longispinosum",
            "author_year": "Carter&Orchard2013",
            "plate_part": "plate1",
            "sequence": "01",
            "sequence_auto": "false",
            "status": "exported",
            "warnings": "",
        }
    ]


def test_skipped_specimen_appears_in_manifest_only(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    write_pdf(pdf_path)

    data = build_image_zip(make_state(region_id="missing"), pdf_path, author_year="Author2020")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["manifest.csv"]
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))

    assert rows[0]["status"] == "skipped"
    assert rows[0]["filename"] == ""
    assert "missing_region" in rows[0]["warnings"]


def test_rotated_page_crop_still_produces_png(tmp_path: Path):
    pdf_path = tmp_path / "rotated.pdf"
    write_pdf(pdf_path, rotation=90)

    data = build_image_zip(make_state(), pdf_path, author_year="Author2020")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        filename = "Pylostephanidium_longispinosum_Author2020_plate1_01.png"
        png = archive.read(filename)
    width, height = png_size(png)
    assert width > 0 and height > 0
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_image_export.py -q
```

Expected: FAIL（`image_export` 不存在）。

- [ ] **Step 3: 实现 `image_export.py`**

```python
"""Crop specimen regions from the PDF and build the image export ZIP."""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from .models import AnnotationState
from .naming import SpecimenImagePlan, plan_specimen_images

IMAGE_EXPORT_SCALE = 3.0

_MANIFEST_COLUMNS = (
    "specimen_id",
    "page_no",
    "region_id",
    "filename",
    "genus",
    "species",
    "author_year",
    "plate_part",
    "sequence",
    "sequence_auto",
    "status",
    "warnings",
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pdf_rect(region: dict[str, Any]) -> tuple[float, float, float, float] | None:
    pdf_bbox = region.get("pdf_bbox")
    if (
        isinstance(pdf_bbox, list)
        and len(pdf_bbox) == 4
        and all(_is_number(item) for item in pdf_bbox)
        and all(item >= 0 for item in pdf_bbox)
        and pdf_bbox[0] < pdf_bbox[2]
        and pdf_bbox[1] < pdf_bbox[3]
    ):
        x0, y0, x1, y1 = pdf_bbox
        return float(x0), float(y0), float(x1), float(y1)
    return None


def _normalized_rect(
    region: dict[str, Any], page: Any
) -> tuple[float, float, float, float] | None:
    normalized = region.get("normalized_bbox")
    if not (
        isinstance(normalized, list)
        and len(normalized) == 4
        and all(_is_number(item) for item in normalized)
        and all(0 <= item <= 1 for item in normalized)
        and normalized[0] < normalized[2]
        and normalized[1] < normalized[3]
    ):
        return None
    x0, y0, x1, y1 = (float(item) for item in normalized)
    rect = page.rect
    return (
        rect.x0 + x0 * rect.width,
        rect.y0 + y0 * rect.height,
        rect.x0 + x1 * rect.width,
        rect.y0 + y1 * rect.height,
    )


def crop_region_png(doc: Any, page_no: int, region: dict[str, Any]) -> bytes | None:
    import pymupdf

    if page_no < 1 or page_no > doc.page_count:
        return None
    page = doc.load_page(page_no - 1)
    coords = _pdf_rect(region) or _normalized_rect(region, page)
    if coords is None:
        return None
    clip = pymupdf.Rect(*coords) & page.rect
    if clip.is_empty:
        return None
    matrix = pymupdf.Matrix(IMAGE_EXPORT_SCALE, IMAGE_EXPORT_SCALE)
    pixmap = page.get_pixmap(
        matrix=matrix,
        clip=clip,
        colorspace=pymupdf.csRGB,
        alpha=False,
    )
    return pixmap.tobytes("png")


def manifest_csv(plans: list[SpecimenImagePlan]) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_MANIFEST_COLUMNS)
    for plan in plans:
        writer.writerow(
            [
                plan.specimen_id,
                plan.page_no if plan.page_no is not None else "",
                plan.region_id or "",
                plan.filename or "",
                plan.genus,
                plan.species,
                plan.author_year,
                plan.plate_part,
                plan.sequence or "",
                "true" if plan.sequence_auto else "false",
                plan.status,
                ";".join(plan.warnings),
            ]
        )
    return output.getvalue()


def build_image_zip(
    state: AnnotationState,
    pdf_path: Path,
    *,
    author_year: str | None = None,
    source_paper: str | None = None,
) -> bytes:
    import pymupdf

    plans = plan_specimen_images(state, author_year=author_year, source_paper=source_paper)
    output = io.BytesIO()
    final_plans: list[SpecimenImagePlan] = []
    with (
        pymupdf.open(str(pdf_path)) as doc,
        zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive,
    ):
        for plan in plans:
            if (
                plan.status != "exported"
                or plan.filename is None
                or plan.page_no is None
                or plan.region_id is None
            ):
                final_plans.append(plan)
                continue
            region = state.regions.get(plan.region_id) or {}
            png = crop_region_png(doc, plan.page_no, region)
            if png is None:
                final_plans.append(
                    replace(
                        plan,
                        filename=None,
                        status="skipped",
                        warnings=(*plan.warnings, "invalid_bbox"),
                    )
                )
                continue
            archive.writestr(plan.filename, png)
            final_plans.append(plan)
        archive.writestr("manifest.csv", manifest_csv(final_plans).encode("utf-8"))
    return output.getvalue()
```

- [ ] **Step 4: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_image_export.py -q
conda run -n dev ruff check src/rlpe/annotation/image_export.py tests/test_annotation_image_export.py
```

Expected: PASS。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- src/rlpe/annotation/image_export.py tests/test_annotation_image_export.py
```

---

### Task 4: 现有导出接入 `image_filename` 与 `author_year`

**Files:**
- Modify: `src/rlpe/annotation/export.py`
- Test: `tests/test_annotation_export.py`

**Interfaces:**
- Consumes: `naming.card_taxon_parts`、`naming.card_taxon_name`、`naming.card_figure_fields`、`naming.image_filename_map`。
- Produces:
  - `export_jsonl(state, source_paper=None, author_year=None) -> str`
  - `export_csv_bundle(state, source_paper=None, author_year=None) -> dict[str, str]`
  - `export_xlsx(state, source_paper=None, author_year=None) -> bytes`
  - 每行 specimens 数据新增 `image_filename`（CSV 列位于 `source_paper` 之后；JSONL 键同名，跳过导出的标本为 `null`）。
  - 保留 `_taxon_parts` / `_taxon_name` / `_figure_fields` 名字供 `rlpe_adapter.py` 继续引用。

- [ ] **Step 1: 写失败测试（追加到 `tests/test_annotation_export.py` 末尾）**

```python
def test_exports_include_image_filename_with_author_year(state):
    rows = [
        json.loads(line)
        for line in export_jsonl(
            state, source_paper="paper", author_year="Carter&Orchard2013"
        ).splitlines()
    ]
    assert [row["image_filename"] for row in rows] == [
        "Genus_one_Carter&Orchard2013_fig4_01.png",
        "Genus_two_Carter&Orchard2013_fig4_02.png",
    ]

    bundle = export_csv_bundle(state, source_paper="paper", author_year="Carter&Orchard2013")
    csv_rows = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    assert [row["image_filename"] for row in csv_rows] == [
        row["image_filename"] for row in rows
    ]

    workbook = load_workbook(
        io.BytesIO(export_xlsx(state, source_paper="paper", author_year="Carter&Orchard2013")),
        read_only=True,
    )
    try:
        header = list(next(workbook["specimens"].iter_rows(min_row=1, max_row=1)))
        names = [cell.value for cell in header]
        assert "image_filename" in names
        column = names.index("image_filename") + 1
        assert workbook["specimens"].cell(row=2, column=column).value == rows[0]["image_filename"]
    finally:
        workbook.close()


def test_image_filename_is_null_when_region_is_missing(state):
    broken = deepcopy(state)
    broken.specimen_cards["s1"]["region_id"] = "missing"

    rows = [json.loads(line) for line in export_jsonl(broken, source_paper="paper").splitlines()]

    by_id = {row["specimen_id"]: row for row in rows}
    assert by_id["s1"]["image_filename"] is None
    assert by_id["s2"]["image_filename"] == "Genus_two_paper_fig4_02.png"
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_export.py -q
```

Expected: FAIL（`export_jsonl() got an unexpected keyword argument 'author_year'` 或缺少 `image_filename`）。

- [ ] **Step 3: 修改 `export.py`**

1. 顶部 import 增加：

```python
from .naming import (
    card_figure_fields,
    card_taxon_name,
    card_taxon_parts,
    image_filename_map,
)
```

2. 删除本文件内的 `_TAXON_QUALIFIERS`、`_is_taxon_qualifier`，把 `_taxon_parts`、`_taxon_name`、`_figure_fields` 改为委托：

```python
def _taxon_parts(card: dict[str, Any]) -> tuple[str, str, str]:
    return card_taxon_parts(card)


def _taxon_name(card: dict[str, Any]) -> str:
    return card_taxon_name(card)


def _figure_fields(card: dict[str, Any]) -> tuple[str, str]:
    return card_figure_fields(card)
```

3. `_SPECIMEN_COLUMNS` 在 `"source_paper"` 后插入 `"image_filename"`。

4. `_build_jsonl_rows` 改为：

```python
def _build_jsonl_rows(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
) -> list[dict[str, Any]]:
    filenames = image_filename_map(
        state, author_year=author_year, source_paper=source_paper
    )
    rows: list[dict[str, Any]] = []
    for specimen_id, card in sorted(state.specimen_cards.items()):
        region_id = card.get("region_id")
        region = deepcopy(state.regions.get(region_id, {}))
        if region:
            region["id"] = region_id
        else:
            region = None

        geo_context_id = card.get("geo_context_id")
        geo_context = deepcopy(state.geo_contexts.get(geo_context_id, {}))
        if not geo_context and isinstance(card.get("geo_context_snapshot"), dict):
            geo_context = deepcopy(card["geo_context_snapshot"])
        if geo_context:
            geo_context["id"] = geo_context_id or f"snapshot:{specimen_id}"
        else:
            geo_context = None

        evidence = [
            _evidence_row(state, evidence_id, payload, specimen_id)
            for evidence_id, payload in sorted(state.evidence.items())
            if payload.get("specimen_id") == specimen_id
        ]

        row = deepcopy(card)
        family, genus, species = _taxon_parts(card)
        figure_label, specimen_number = _figure_fields(card)
        row.update(
            {
                "document_id": state.document_id,
                "source_paper": source_paper or card.get("source_paper"),
                "image_filename": filenames.get(specimen_id),
                "family": family,
                "genus": genus,
                "species": species,
                "figure_label": figure_label,
                "specimen_number": specimen_number,
                "revision": state.revision,
                "specimen_id": specimen_id,
                "page_id": card.get("page_id") or (region or {}).get("page_id"),
                "region_id": region_id,
                "region": region,
                "geo_context_id": geo_context_id,
                "geo_context": geo_context,
                "image_verified": card.get("image_verified") is True,
                "evidence": evidence,
            }
        )
        rows.append(row)
    return rows
```

5. 给 `export_jsonl`、`_tabular_rows`、`export_csv_bundle`、`export_xlsx` 增加 `author_year: str | None = None` 参数并向下传递：

```python
def export_jsonl(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
) -> str:
    """Return one canonical specimen-card record per line."""
    return "".join(
        _json_text(row) + "\n"
        for row in _build_jsonl_rows(state, source_paper, author_year)
    )


def _tabular_rows(
    state: AnnotationState,
    source_paper: str | None = None,
    author_year: str | None = None,
) -> dict[str, tuple[tuple[str, ...], list[dict[str, Any]]]]:
    specimens = [
        {column: row.get(column) for column in _SPECIMEN_COLUMNS}
        for row in _build_jsonl_rows(state, source_paper, author_year)
    ]
    evidence = []
    for evidence_id, payload in sorted(state.evidence.items()):
        row = _evidence_row(state, evidence_id, payload)
        row["document_id"] = state.document_id
        if isinstance(row.get("value_json"), (dict, list)):
            row["value_json"] = _json_text(row["value_json"])
        evidence.append({column: row.get(column) for column in _EVIDENCE_COLUMNS})
    geo_contexts = []
    for geo_context_id, payload in sorted(state.geo_contexts.items()):
        row = deepcopy(payload)
        row["document_id"] = state.document_id
        row["geo_context_id"] = geo_context_id
        geo_contexts.append({column: row.get(column) for column in _GEO_CONTEXT_COLUMNS})
    for specimen_id, card in sorted(state.specimen_cards.items()):
        if card.get("geo_context_id"):
            continue
        snapshot = card.get("geo_context_snapshot")
        if not isinstance(snapshot, dict) or not snapshot:
            continue
        row = deepcopy(snapshot)
        row["document_id"] = state.document_id
        row["geo_context_id"] = f"snapshot:{specimen_id}"
        geo_contexts.append({column: row.get(column) for column in _GEO_CONTEXT_COLUMNS})
    return {
        "specimens": (_SPECIMEN_COLUMNS, specimens),
        "evidence": (_EVIDENCE_COLUMNS, evidence),
        "geo_contexts": (_GEO_CONTEXT_COLUMNS, geo_contexts),
    }
```

`export_csv_bundle` 与 `export_xlsx` 的签名改为 `(state, source_paper=None, author_year=None)`，内部调用 `_tabular_rows(state, source_paper, author_year)` + `_csv_text`。

- [ ] **Step 4: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_export.py -q
conda run -n dev ruff check src/rlpe/annotation/export.py tests/test_annotation_export.py
```

Expected: PASS（既有导出断言与新增断言全过；若既有测试断言了 specimens 精确列顺序，改为允许 `image_filename` 存在）。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- src/rlpe/annotation/export.py tests/test_annotation_export.py
```

---

### Task 5: 导出 API 增加 images 格式、author_year 与 citation 端点

**Files:**
- Modify: `src/rlpe/api/routers/annotation_exports.py`
- Test: `tests/test_annotation_export_api.py`

**Interfaces:**
- Consumes: `image_export.build_image_zip`、`citation.citation_for_document`、`documents.get_document_pdf_path`、`documents.DocumentNotFoundError`、`export_jsonl/export_csv_bundle/export_xlsx(..., author_year=...)`。
- Produces:
  - `GET /annotations/export?document_id=&format=jsonl|csv|xlsx|images&author_year=`
  - `format=images` 返回 `application/zip`、`annotations-images.zip`
  - `GET /annotations/documents/{document_id}/citation` → `{author_year, authors, year, source}`

- [ ] **Step 1: 写失败测试（追加到 `tests/test_annotation_export_api.py`，并更新两处既有断言）**

更新既有断言：

```python
# test_export_invalid_format_returns_400
assert response.json() == {"detail": "format must be one of: jsonl, csv, xlsx, images"}


# test_export_unknown_document_returns_404 的参数化
@pytest.mark.parametrize("export_format", ["jsonl", "csv", "xlsx", "images"])
```

追加新测试与 helper：

```python
def write_test_pdf(path: Path, lines: list[str]) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.draw_rect(pymupdf.Rect(50, 50, 150, 150), color=(1, 0, 0), fill=(1, 0, 0))
    y = 300
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    doc.save(str(path))
    doc.close()


def test_citation_endpoint_returns_extracted_author_year(
    client: TestClient, document_id: str
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(
        pdf_path,
        [
            "INTERCALIBRATION OF CONODONT AND RADIOLARIAN FAUNAS",
            "ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2",
            "Tanner, L.H., eds., 2013, The Triassic System. Bulletin 61.",
        ],
    )

    response = client.get(f"/annotations/documents/{document_id}/citation")

    assert response.status_code == 200, response.text
    assert response.json()["author_year"] == "Carter&Orchard2013"
    assert response.json()["source"] == "pdf_text"


def test_citation_endpoint_falls_back_to_filename(client: TestClient, document_id: str) -> None:
    response = client.get(f"/annotations/documents/{document_id}/citation")

    assert response.status_code == 200, response.text
    assert response.json()["author_year"] == "paper"
    assert response.json()["source"] == "filename"


def test_image_export_returns_zip_with_manifest(
    client: TestClient, document_id: str
) -> None:
    pdf_path = documents.get_documents_dir() / f"{document_id}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_test_pdf(pdf_path, [])

    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "images",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/zip")
    assert response.headers["content-disposition"] == 'attachment; filename="annotations-images.zip"'
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "Genus_one_Carter&Orchard2013_fig4_01.png" in names
        assert "manifest.csv" in names
        rows = list(csv.DictReader(io.StringIO(archive.read("manifest.csv").decode("utf-8"))))
    assert rows[0]["specimen_id"] == "s1"
    assert rows[0]["status"] == "exported"


def test_jsonl_export_accepts_author_year(client: TestClient, document_id: str) -> None:
    response = client.get(
        "/annotations/export",
        params={
            "document_id": document_id,
            "format": "jsonl",
            "author_year": "Carter&Orchard2013",
        },
    )

    assert response.status_code == 200, response.text
    row = json.loads(response.content.decode("utf-8").splitlines()[0])
    assert row["image_filename"] == "Genus_one_Carter&Orchard2013_fig4_01.png"
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_export_api.py -q
```

Expected: FAIL（images 返回 400，citation 返回 404，jsonl 不含 `image_filename`）。

- [ ] **Step 3: 修改 `annotation_exports.py`**

1. import 增加：

```python
from ...annotation.citation import citation_for_document
from ...annotation.documents import DocumentNotFoundError, get_document_pdf_path
from ...annotation.image_export import build_image_zip
from ...annotation.naming import sanitize_author_year
```

2. 常量与模型：

```python
_EXPORT_FORMATS = {"jsonl", "csv", "xlsx", "images"}
_ZIP_MEDIA_TYPE = "application/zip"


class CitationResponse(BaseModel):
    author_year: str | None
    authors: list[str]
    year: str | None
    source: str
```

3. `export_annotations` 增加 `author_year: str | None = None` 查询参数与 images 分支、并向下传递 `author_year`：

```python
@router.get("/annotations/export")
def export_annotations(
    document_id: str,
    format: str,
    author_year: str | None = None,
    _auth: None = Depends(require_api_key),
):
    if format not in _EXPORT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="format must be one of: jsonl, csv, xlsx, images",
        )

    state = _load_document_state(document_id)
    source_paper = _load_source_paper(document_id)
    normalized_author = (author_year or "").strip() or None
    if format == "jsonl":
        return _jsonl_download(
            export_jsonl(state, source_paper=source_paper, author_year=normalized_author),
            "annotations.jsonl",
        )
    if format == "csv":
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            bundle = export_csv_bundle(
                state, source_paper=source_paper, author_year=normalized_author
            )
            for filename, content in sorted(bundle.items()):
                archive.writestr(filename, content.encode("utf-8"))
        return _download_response(output.getvalue(), _ZIP_MEDIA_TYPE, "annotations-csv.zip")
    if format == "images":
        try:
            pdf_path = get_document_pdf_path(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail="document not found") from exc
        content = build_image_zip(
            state,
            pdf_path,
            author_year=normalized_author,
            source_paper=source_paper,
        )
        return _download_response(content, _ZIP_MEDIA_TYPE, "annotations-images.zip")
    return _download_response(
        export_xlsx(state, source_paper=source_paper, author_year=normalized_author),
        _XLSX_MEDIA_TYPE,
        "annotations.xlsx",
    )
```

4. 文件末尾新增 citation 路由：

```python
@router.get(
    "/annotations/documents/{document_id}/citation",
    response_model=CitationResponse,
)
def get_document_citation(
    document_id: str,
    _auth: None = Depends(require_api_key),
):
    filename = _load_source_paper(document_id)
    try:
        pdf_path = get_document_pdf_path(document_id)
    except DocumentNotFoundError:
        author_year = sanitize_author_year(filename) or None
        return CitationResponse(
            author_year=author_year,
            authors=[],
            year=None,
            source="filename" if author_year else "pdf_text",
        )
    return CitationResponse(**citation_for_document(pdf_path, filename))
```

- [ ] **Step 4: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_naming.py tests/test_annotation_citation.py tests/test_annotation_image_export.py tests/test_annotation_export.py tests/test_annotation_export_api.py -q
conda run -n dev ruff check src/rlpe/annotation src/rlpe/api/routers/annotation_exports.py
```

Expected: PASS。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- src/rlpe/api/routers/annotation_exports.py tests/test_annotation_export_api.py
```

---

### Task 6: 标本文本复制纯逻辑模块

**Files:**
- Create: `web/js/annotation/specimen-copy.js`
- Test: `tests/e2e/specimen-copy.node.test.mjs`

**Interfaces:**
- Consumes: `state`（`{document_id, revision, specimen_cards, evidence, geo_contexts, …}`）、`sendEvent(event) -> Promise<{ok, revision, error?}>`、`createId(prefix) -> string`。
- Produces:
  - `resolveGeoContextValues(state, card) -> object | null`（顺序：`geo_context_id` 指向的旧上下文 → `geo_context_snapshot` → `geo_context`）
  - `buildSpecimenCopyPlan(state, sourceId, targetId, {createId}?) -> {cardPatch, evidencePayloads, summary}`
  - `copySpecimenData({state, sourceId, targetId, sendEvent, createId, now?}) -> Promise<plan>`（依次发送 `specimen_card update`、每条 `evidence create`；失败时逆序 `evidence delete` 补偿并抛出带 `compensationFailures` 的错误）

- [ ] **Step 1: 写失败测试**

```js
import test from "node:test";
import assert from "node:assert/strict";
import {
    buildSpecimenCopyPlan,
    copySpecimenData,
    resolveGeoContextValues
} from "../../web/js/annotation/specimen-copy.js";

const TIMESTAMP = "2026-12-25T10:00:00.000Z";

function createState() {
    return {
        document_id: "doc-1",
        revision: 5,
        specimen_cards: {
            s1: {
                id: "s1",
                page_id: "p1",
                region_id: "r1",
                family: "Fam",
                genus: "Genus",
                species: "one",
                figure_label: "Plate 1",
                specimen_number: "1",
                image_verified: false,
                geo_context_id: "ctx-1",
                geo_context_snapshot: null
            },
            s2: {
                id: "s2",
                page_id: "p1",
                region_id: "r2",
                family: "",
                genus: "",
                species: "",
                figure_label: "Plate 1",
                specimen_number: "2",
                image_verified: false,
                geo_context_id: null,
                geo_context_snapshot: null
            }
        },
        evidence: {
            e1: {
                id: "e1",
                specimen_id: "s1",
                source_kind: "text",
                text_anchor_id: "ta1",
                data_type: "age_range",
                value_json: "Carnian",
                geo_context_id: "ctx-1"
            },
            e2: {
                id: "e2",
                specimen_id: "s2",
                source_kind: "region",
                region_id: "r2",
                data_type: "measurement",
                value_json: 1
            }
        },
        geo_contexts: {
            "ctx-1": {
                id: "ctx-1",
                sample: "S7",
                country: "加拿大",
                stage: "卡尼阶Carnian",
                notes: "n"
            }
        },
        regions: {},
        text_anchors: {}
    };
}

function nextIds() {
    let counter = 0;
    return () => `id-${++counter}`;
}

test("buildSpecimenCopyPlan 复制分类、地质与证据并排除目标自身字段", () => {
    const state = createState();

    const plan = buildSpecimenCopyPlan(state, "s1", "s2", { createId: nextIds() });

    assert.deepEqual(plan.cardPatch, {
        family: "Fam",
        genus: "Genus",
        species: "one",
        geo_context_id: null,
        geo_context_snapshot: {
            sample: "S7",
            country: "加拿大",
            stage: "卡尼阶Carnian",
            notes: "n",
            id: "id-1"
        }
    });
    assert.equal(Object.hasOwn(plan.cardPatch, "figure_label"), false);
    assert.equal(Object.hasOwn(plan.cardPatch, "specimen_number"), false);
    assert.equal(Object.hasOwn(plan.cardPatch, "image_verified"), false);
    assert.equal(Object.hasOwn(plan.cardPatch, "region_id"), false);
    assert.equal(plan.evidencePayloads.length, 1);
    assert.equal(plan.evidencePayloads[0].aggregateId, "id-2");
    assert.deepEqual(plan.evidencePayloads[0].payload, {
        specimen_id: "s2",
        source_kind: "text",
        text_anchor_id: "ta1",
        data_type: "age_range",
        value_json: "Carnian"
    });
    assert.equal(plan.summary.geoFieldCount, 4);
    assert.equal(plan.summary.evidenceCount, 1);
    assert.equal(plan.summary.targetHasContent, true);
});

test("buildSpecimenCopyPlan 拒绝源与目标相同或缺失", () => {
    const state = createState();

    assert.throws(() => buildSpecimenCopyPlan(state, "s1", "s1", {}), /不能把标本复制到它自己/);
    assert.throws(() => buildSpecimenCopyPlan(state, "missing", "s2", {}), /源标本不存在/);
    assert.throws(() => buildSpecimenCopyPlan(state, "s1", "missing", {}), /目标标本不存在/);
});

test("copySpecimenData 串行发送事件并更新本地状态", async () => {
    const state = createState();
    const events = [];
    const sendEvent = async (event) => {
        events.push(structuredClone(event));
        return { ok: true, revision: state.revision + 1, aggregate_id: event.aggregate_id };
    };

    const plan = await copySpecimenData({
        state,
        sourceId: "s1",
        targetId: "s2",
        sendEvent,
        createId: nextIds(),
        now: () => TIMESTAMP
    });

    assert.equal(events.length, 2);
    assert.deepEqual(
        events.map(({ aggregate_type, aggregate_id, operation, base_revision }) => ({
            aggregate_type,
            aggregate_id,
            operation,
            base_revision
        })),
        [
            {
                aggregate_type: "specimen_card",
                aggregate_id: "s2",
                operation: "update",
                base_revision: 5
            },
            {
                aggregate_type: "evidence",
                aggregate_id: "id-2",
                operation: "create",
                base_revision: 6
            }
        ]
    );
    assert.equal(state.revision, 7);
    assert.equal(state.specimen_cards.s2.family, "Fam");
    assert.equal(state.specimen_cards.s2.geo_context_id, null);
    assert.equal(state.specimen_cards.s2.geo_context_snapshot.sample, "S7");
    assert.equal(state.specimen_cards.s2.figure_label, "Plate 1");
    assert.equal(state.specimen_cards.s2.geo_context_id, null);
    assert.equal(state.evidence["id-2"].specimen_id, "s2");
    assert.equal(state.evidence.e2.specimen_id, "s2");
    assert.equal(state.specimen_cards.s1.family, "Fam");
    assert.equal(state.specimen_cards.s1.geo_context_id, "ctx-1");
    assert.equal(plan.summary.evidenceCount, 1);
});

test("copySpecimenData 中途失败时逆序删除已创建的证据", async () => {
    const state = createState();
    state.evidence.e3 = {
        id: "e3",
        specimen_id: "s1",
        source_kind: "region",
        region_id: "r1",
        data_type: "occurrence",
        value_json: "present"
    };
    const events = [];
    let evidenceCreates = 0;
    const sendEvent = async (event) => {
        events.push(structuredClone(event));
        if (event.aggregate_type === "evidence" && event.operation === "create") {
            evidenceCreates += 1;
            if (evidenceCreates === 2) {
                return { ok: false, revision: state.revision, error: "reject_second" };
            }
        }
        return { ok: true, revision: state.revision + 1, aggregate_id: event.aggregate_id };
    };

    await assert.rejects(
        copySpecimenData({
            state,
            sourceId: "s1",
            targetId: "s2",
            sendEvent,
            createId: nextIds(),
            now: () => TIMESTAMP
        }),
        /reject_second/
    );

    const deleteEvents = events.filter((event) => event.operation === "delete");
    assert.equal(deleteEvents.length, 1);
    assert.equal(deleteEvents[0].aggregate_type, "evidence");
    assert.equal(deleteEvents[0].aggregate_id, "id-2");
    assert.equal(Object.hasOwn(state.evidence, "id-2"), false);
    assert.equal(Object.hasOwn(state.evidence, "id-3"), false);
    assert.equal(state.specimen_cards.s2.family, "Fam");
});

test("resolveGeoContextValues 依次解析旧链接、快照与旧内联对象", () => {
    const state = createState();

    assert.equal(resolveGeoContextValues(state, state.specimen_cards.s1).sample, "S7");
    assert.deepEqual(
        resolveGeoContextValues(state, { geo_context_id: null, geo_context_snapshot: { sample: "S8" } }),
        { sample: "S8" }
    );
    assert.deepEqual(
        resolveGeoContextValues(state, { geo_context_id: null, geo_context: { sample: "S9" } }),
        { sample: "S9" }
    );
    assert.equal(resolveGeoContextValues(state, { geo_context_id: "missing" }), null);
});
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
node --test tests/e2e/specimen-copy.node.test.mjs
```

Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现 `specimen-copy.js`**

```js
const COLLECTIONS = {
    specimen_card: "specimen_cards",
    evidence: "evidence"
};
const TAXON_FIELDS = Object.freeze(["family", "genus", "species"]);
const GEO_FIELDS = Object.freeze([
    "formation",
    "member",
    "bed",
    "sample",
    "country",
    "region",
    "longitude",
    "latitude",
    "stage",
    "notes"
]);

function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function cloneValue(value) {
    if (value === null || typeof value !== "object") {
        return value;
    }
    if (typeof globalThis.structuredClone === "function") {
        return globalThis.structuredClone(value);
    }
    return JSON.parse(JSON.stringify(value));
}

export function resolveGeoContextValues(state, card) {
    if (!isRecord(card)) {
        return null;
    }
    const contexts = isRecord(state?.geo_contexts) ? state.geo_contexts : {};
    if (card.geo_context_id && isRecord(contexts[card.geo_context_id])) {
        return cloneValue(contexts[card.geo_context_id]);
    }
    if (isRecord(card.geo_context_snapshot)) {
        return cloneValue(card.geo_context_snapshot);
    }
    if (isRecord(card.geo_context)) {
        return cloneValue(card.geo_context);
    }
    return null;
}

export function buildSpecimenCopyPlan(state, sourceId, targetId, { createId } = {}) {
    if (!isRecord(state) || !isRecord(state.specimen_cards)) {
        throw new Error("当前标注状态缺少标本卡集合。");
    }
    if (typeof sourceId !== "string" || typeof targetId !== "string" || !sourceId || !targetId) {
        throw new Error("需要有效的源标本与目标标本。");
    }
    if (sourceId === targetId) {
        throw new Error("不能把标本复制到它自己。");
    }
    const source = state.specimen_cards[sourceId];
    const target = state.specimen_cards[targetId];
    if (!isRecord(source)) {
        throw new Error("源标本不存在。");
    }
    if (!isRecord(target)) {
        throw new Error("目标标本不存在。");
    }

    const geoSource = resolveGeoContextValues(state, source) || {};
    const snapshot = {};
    for (const field of GEO_FIELDS) {
        if (Object.hasOwn(geoSource, field)) {
            snapshot[field] = cloneValue(geoSource[field]);
        }
    }
    if (typeof createId === "function") {
        snapshot.id = createId("ctx");
    }

    const cardPatch = {
        family: source.family ?? "",
        genus: source.genus ?? "",
        species: source.species ?? "",
        geo_context_id: null,
        geo_context_snapshot: snapshot
    };

    const evidencePayloads = [];
    const evidenceEntries = isRecord(state.evidence) ? Object.entries(state.evidence) : [];
    evidenceEntries.sort(([left], [right]) => left.localeCompare(right));
    let targetEvidenceCount = 0;
    for (const [, evidence] of evidenceEntries) {
        if (!isRecord(evidence)) {
            continue;
        }
        if (evidence.specimen_id === targetId) {
            targetEvidenceCount += 1;
        }
        if (evidence.specimen_id !== sourceId) {
            continue;
        }
        const payload = cloneValue(evidence);
        delete payload.id;
        delete payload.geo_context_id;
        payload.specimen_id = targetId;
        evidencePayloads.push({
            aggregateId: typeof createId === "function" ? createId("ev") : "",
            payload
        });
    }

    const targetGeo = resolveGeoContextValues(state, target);
    const targetHasContent = TAXON_FIELDS.some(
        (field) => typeof target[field] === "string" && target[field].trim() !== ""
    ) || targetGeo !== null || targetEvidenceCount > 0;

    return {
        cardPatch,
        evidencePayloads,
        summary: {
            sourceId,
            targetId,
            taxonFields: TAXON_FIELDS.map((field) => ({ field, value: cardPatch[field] })),
            geoFieldCount: Object.keys(snapshot).filter((key) => key !== "id").length,
            evidenceCount: evidencePayloads.length,
            targetHasContent
        }
    };
}

export async function copySpecimenData({
    state,
    sourceId,
    targetId,
    sendEvent,
    createId,
    now = () => new Date().toISOString()
}) {
    if (typeof sendEvent !== "function") {
        throw new TypeError("copySpecimenData 需要 sendEvent 回调。");
    }
    const plan = buildSpecimenCopyPlan(state, sourceId, targetId, { createId });
    const createdEvidenceIds = [];

    const send = async (aggregateType, aggregateId, operation, payload) => {
        const event = {
            event_id: typeof createId === "function" ? createId("e") : `${Date.now()}`,
            document_id: state.document_id,
            aggregate_type: aggregateType,
            aggregate_id: aggregateId,
            operation,
            payload: cloneValue(payload),
            base_revision: state.revision,
            timestamp: now()
        };
        const result = await sendEvent(event);
        if (!isRecord(result) || typeof result.ok !== "boolean" || !Number.isInteger(result.revision)) {
            throw new Error("事件接口响应缺少 ok 或 revision。");
        }
        if (!result.ok) {
            const error = new Error(result.error || "event_rejected");
            error.revision = result.revision;
            throw error;
        }
        state.revision = result.revision;
        const collection = COLLECTIONS[aggregateType];
        if (operation === "create") {
            state[collection][aggregateId] = { id: aggregateId, ...cloneValue(payload) };
        } else if (operation === "delete") {
            delete state[collection][aggregateId];
        } else if (aggregateType === "specimen_card") {
            state.specimen_cards[aggregateId] = {
                ...state.specimen_cards[aggregateId],
                ...cloneValue(payload)
            };
        }
        return result;
    };

    try {
        await send("specimen_card", targetId, "update", plan.cardPatch);
        for (const item of plan.evidencePayloads) {
            await send("evidence", item.aggregateId, "create", item.payload);
            createdEvidenceIds.push(item.aggregateId);
        }
    } catch (error) {
        const compensationFailures = [];
        for (const evidenceId of [...createdEvidenceIds].reverse()) {
            try {
                await send("evidence", evidenceId, "delete", {});
            } catch (compensationError) {
                compensationFailures.push(`${evidenceId}: ${compensationError.message}`);
            }
        }
        error.compensationFailures = compensationFailures;
        throw error;
    }
    return plan;
}
```

- [ ] **Step 4: 运行测试确认通过**

```powershell
node --test tests/e2e/specimen-copy.node.test.mjs
```

Expected: PASS（5 项）。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- web/js/annotation/specimen-copy.js tests/e2e/specimen-copy.node.test.mjs
```

---

### Task 7: 复制入口、复制弹窗与确认弹窗助手

**Files:**
- Modify: `web/annotation.html`
- Modify: `web/js/annotation/app.js`
- Test: `tests/e2e/annotation-collaboration-offline-export.spec.js`

**Interfaces:**
- Consumes: `specimen-copy.js` 的 `buildSpecimenCopyPlan` / `copySpecimenData`（Task 6）；既有 `specimenLabel(id)`、`specimenTaxonParts(card)`、`sendPrebuiltAnnotationEvent(session, event)`、`runExclusive`、`renderAnnotationState`、`setGeoContextBusy`。
- Produces:
  - 按钮 `#copy-specimen-data`（位于标本检查器 panel-heading）
  - `confirmAction({title, message, confirmLabel, cancelLabel?}) -> Promise<boolean>`（供 Task 9 的旧链接确认复用）
  - 弹窗 `role="dialog"`、`aria-label="从其他标本复制"`；源 radio `name="copy-source-specimen"`；按钮「取消」「复制」。

- [ ] **Step 1: 改 `web/annotation.html`**

把标本检查器 `panel-heading` 改为：

```html
<div class="panel-heading">
    <div>
        <span class="eyebrow">SPECIMEN</span>
        <h2 id="inspector-heading">标本检查器</h2>
    </div>
    <button class="button" id="copy-specimen-data" type="button" disabled title="从同文档其他标本复制分类、地质与证据">从其他标本复制…</button>
</div>
```

- [ ] **Step 2: 改 `app.js` 并接事件**

1. 顶部 import 增加：

```js
import { buildSpecimenCopyPlan, copySpecimenData } from "./specimen-copy.js";
```

2. `const elements = {` 中增加：

```js
    copySpecimenButton: document.querySelector("#copy-specimen-data"),
```

3. 在 `relatedEvidence()` 之后、`renderSelectedSpecimen()` 之前插入以下三个函数：

```js
function confirmAction({ title, message, confirmLabel = "确认", cancelLabel = "取消" }) {
    return new Promise((resolve) => {
        const dialog = document.createElement("dialog");
        dialog.className = "confirm-dialog";
        dialog.setAttribute("role", "dialog");
        dialog.setAttribute("aria-modal", "true");
        dialog.setAttribute("aria-label", title);
        const heading = document.createElement("h2");
        heading.textContent = title;
        const body = document.createElement("p");
        body.textContent = message;
        const actions = document.createElement("div");
        actions.className = "dialog-actions";
        const cancel = document.createElement("button");
        cancel.type = "button";
        cancel.className = "button";
        cancel.textContent = cancelLabel;
        const confirm = document.createElement("button");
        confirm.type = "button";
        confirm.className = "button button-primary";
        confirm.textContent = confirmLabel;
        actions.append(cancel, confirm);
        dialog.append(heading, body, actions);
        let settled = false;
        const finish = (value) => {
            if (settled) return;
            settled = true;
            if (dialog.open && typeof dialog.close === "function") dialog.close();
            dialog.remove();
            resolve(value);
        };
        cancel.addEventListener("click", () => finish(false));
        confirm.addEventListener("click", () => finish(true));
        dialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            finish(false);
        });
        dialog.addEventListener("close", () => finish(false));
        document.body.append(dialog);
        if (typeof dialog.showModal === "function") {
            dialog.showModal();
        } else {
            dialog.setAttribute("open", "");
        }
        confirm.focus();
    });
}

function updateCopySpecimenButton() {
    const button = elements.copySpecimenButton;
    if (!button) return;
    const cards = annotationStateReady ? Object.keys(annotationState.specimen_cards) : [];
    const hasTarget = Boolean(selectedSpecimenId) && Object.hasOwn(annotationState.specimen_cards, selectedSpecimenId);
    button.disabled = !hasTarget || cards.length < 2;
    button.title = button.disabled
        ? "至少需要两张标本卡，并先选中目标标本"
        : "从同文档其他标本复制分类、地质与证据";
}

function openCopySpecimenDialog() {
    if (!currentDocument || !annotationStateReady) {
        showToast("请先打开文档并等待标注状态加载。", "error");
        return;
    }
    const targetId = selectedSpecimenId;
    const target = targetId ? annotationState.specimen_cards[targetId] : null;
    if (!target) {
        showToast("请先选择目标标本卡。", "error");
        return;
    }
    const sourceIds = Object.keys(annotationState.specimen_cards)
        .filter((id) => id !== targetId)
        .sort((left, right) => specimenLabel(left).localeCompare(specimenLabel(right)));
    if (sourceIds.length === 0) {
        showToast("当前文档没有其他标本卡可复制。", "error");
        return;
    }

    const dialog = document.createElement("dialog");
    dialog.className = "copy-specimen-dialog";
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-label", "从其他标本复制");
    const title = document.createElement("h2");
    title.textContent = "从其他标本复制";
    const hint = document.createElement("p");
    hint.textContent = `目标：${specimenLabel(targetId)}。复制科/属/种、全部地质字段和证据条目；不复制图版、序号与“已核对图像”。`;
    const list = document.createElement("fieldset");
    list.className = "copy-source-list";
    const legend = document.createElement("legend");
    legend.textContent = "选择源标本";
    list.append(legend);
    const preview = document.createElement("div");
    preview.className = "copy-preview";
    preview.setAttribute("aria-live", "polite");
    const warning = document.createElement("p");
    warning.className = "copy-warning";
    warning.hidden = true;
    const actions = document.createElement("div");
    actions.className = "dialog-actions";
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "button";
    cancel.textContent = "取消";
    const confirm = document.createElement("button");
    confirm.type = "button";
    confirm.className = "button button-primary";
    confirm.textContent = "复制";
    confirm.disabled = true;
    actions.append(cancel, confirm);
    dialog.append(title, hint, list, preview, warning, actions);
    document.body.append(dialog);

    const radios = [];
    for (const sourceId of sourceIds) {
        const card = annotationState.specimen_cards[sourceId];
        const label = document.createElement("label");
        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = "copy-source-specimen";
        radio.value = sourceId;
        const text = document.createElement("span");
        const taxon = specimenTaxonParts(card).filter((value) => typeof value === "string" && value.trim()).join(" ");
        text.textContent = taxon ? `${specimenLabel(sourceId)} · ${taxon}` : specimenLabel(sourceId);
        label.append(radio, text);
        list.append(label);
        radios.push(radio);
    }

    const updatePreview = () => {
        const selected = radios.find((radio) => radio.checked);
        confirm.disabled = !selected;
        if (!selected) {
            preview.replaceChildren();
            warning.hidden = true;
            return;
        }
        const plan = buildSpecimenCopyPlan(annotationState, selected.value, targetId);
        const lines = [
            `科/属/种：${plan.cardPatch.family || "（空）"} / ${plan.cardPatch.genus || "（空）"} / ${plan.cardPatch.species || "（空）"}`,
            `地质字段：${plan.summary.geoFieldCount} 项`,
            `证据条目：新增 ${plan.summary.evidenceCount} 条`
        ];
        preview.replaceChildren(...lines.map((line) => {
            const paragraph = document.createElement("p");
            paragraph.textContent = line;
            return paragraph;
        }));
        warning.hidden = !plan.summary.targetHasContent;
        warning.textContent = plan.summary.targetHasContent
            ? "目标已有内容：确认后将覆盖目标已填的分类与地质字段，证据追加到目标。"
            : "";
    };
    for (const radio of radios) {
        radio.addEventListener("change", updatePreview);
    }

    const close = () => {
        if (dialog.open && typeof dialog.close === "function") dialog.close();
        dialog.remove();
    };
    cancel.addEventListener("click", close);
    dialog.addEventListener("cancel", (event) => {
        event.preventDefault();
        close();
    });
    dialog.addEventListener("close", () => dialog.remove());
    confirm.addEventListener("click", async () => {
        const selected = radios.find((radio) => radio.checked);
        if (!selected || geoContextBusy) return;
        const session = captureDocumentSession();
        if (!session?.ready) {
            showToast("标注状态尚未加载，无法复制。", "error");
            return;
        }
        close();
        setGeoContextBusy(true);
        setSaveStatus("自动保存：正在复制标本数据…", "saving");
        try {
            await runExclusive(() => copySpecimenData({
                state: session.state,
                sourceId: selected.value,
                targetId,
                sendEvent: (event) => sendPrebuiltAnnotationEvent(session, event),
                createId
            }));
            renderAnnotationState();
            if (hasBlockingSyncDiagnostic(session.document.documentId)) {
                setSaveStatus("自动保存：复制已保留；同批同步仍需核对", "error");
            } else if (!canClaimAnnotationSaved(session.document.documentId)) {
                setSaveStatus("自动保存：复制已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已复制标本数据（revision ${session.state.revision}）`, "saved");
                showToast(`已从 ${specimenLabel(selected.value)} 复制到 ${specimenLabel(targetId)}。`, "success");
            }
        } catch (error) {
            console.error("Specimen copy failed", error);
            updateSessionRevisionFromError(session, error);
            renderAnnotationState();
            setSaveStatus("自动保存：复制失败", "error");
            showToast(`复制失败：${error.message}`, "error");
        } finally {
            setGeoContextBusy(false);
        }
    });
    if (typeof dialog.showModal === "function") {
        dialog.showModal();
    } else {
        dialog.setAttribute("open", "");
    }
    radios[0]?.focus();
}
```

4. `renderSelectedSpecimen()` 开头调用按钮状态更新：

```js
function renderSelectedSpecimen() {
    const card = selectedSpecimenId ? annotationState.specimen_cards[selectedSpecimenId] : null;
    updateCopySpecimenButton();
    if (!card) {
        specimenCard.render(null);
        return;
    }
    specimenCard.render({
        ...withInputDrafts(card),
        evidence: relatedEvidence()
    });
}
```

5. `bindEvents()` 中在 `elements.batchButton?...` 附近增加：

```js
    elements.copySpecimenButton?.addEventListener("click", openCopySpecimenDialog);
```

- [ ] **Step 3: 写 Playwright 用例（追加到 `tests/e2e/annotation-collaboration-offline-export.spec.js` 末尾）**

```js
test("copy specimen copies taxon, geo snapshot and evidence without touching source", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    await openSeededDocument(page, documentId);

    await specimenButton(page, 1).click();
    const copyButton = page.getByRole("button", { name: "从其他标本复制…", exact: true });
    await expect(copyButton).toBeEnabled();
    await copyButton.click();

    const dialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole("button", { name: "复制", exact: true })).toBeDisabled();
    await dialog.getByRole("radio").first().check();
    await expect(dialog).toContainText("证据条目：新增 1 条");
    await expect(dialog).toContainText("目标已有内容");
    await dialog.getByRole("button", { name: "复制", exact: true }).click();

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        const target = state.specimen_cards[specimenIds[1]];
        return [
            target.family,
            target.genus,
            target.species,
            target.geo_context_id,
            target.geo_context_snapshot?.sample,
            target.image_verified,
            target.figure_label
        ];
    }).toEqual(["Species one", "Species one", "species", null, "S7", false, "fig. B"]);

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return Object.values(state.evidence).filter((item) => item.specimen_id === specimenIds[1]);
    }).toHaveLength(1);

    const state = await readAnnotationState(request, documentId);
    const targetEvidence = Object.values(state.evidence).find((item) => item.specimen_id === specimenIds[1]);
    expect(targetEvidence.text_anchor_id ?? targetEvidence.region_id).toBe("r1");
    expect(state.specimen_cards[specimenIds[0]].geo_context_id).toBe(SHARED_CONTEXT_ID);
    expect(Object.values(state.evidence).filter((item) => item.specimen_id === specimenIds[0])).toHaveLength(1);
});
```

> 上方断言 `target.figure_label === "fig. B"` 取决于 `seedDocument` 给第二张卡的图版；以现有 `seedDocument` 产物为准（`fig. ${B}`）。复制不会更改它。

- [ ] **Step 4: 运行该用例确认通过**

```powershell
Set-Location -LiteralPath 'D:\GIthub\RLPE-Radiolarian-Plate-Extractor\tests\e2e'
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-collaboration-offline-export.spec.js -g "copy specimen copies" --workers=1 --reporter=line
```

Expected: PASS（1 项）。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- web/annotation.html web/js/annotation/app.js
```

---

### Task 8: 更新删除共享地质后的端到端用例（先红）

**Files:**
- Modify: `tests/e2e/annotation.spec.js`
- Modify: `tests/e2e/annotation-input-draft.spec.js`
- Modify: `tests/e2e/annotation-collaboration-offline-export.spec.js`

**Interfaces:**
- Consumes: 现有 Playwright helper（`createAnnotationCard`、`getAnnotationState`、`seedDocument`、`openDocument`、`openSeededDocument`、`readServerState`、`readCachedState`、`readInputDrafts`、`geoContextGroup`、`specimenButton`、`expectSpecimenSample`）。
- Produces: 删除共享 UI 与直写快照后的验收断言（Task 9 实现后应变绿）。

- [ ] **Step 1: 修改 `tests/e2e/annotation.spec.js` 的 `specimen inspector uses family genus species figure and stage fields`**

把该用例中：

```js
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        const card = Object.values(state.specimen_cards)[0];
        const context = card?.geo_context_id ? state.geo_contexts[card.geo_context_id] : card?.geo_context_snapshot;
        return [context?.country, context?.region, context?.longitude, context?.latitude, context?.stage];
    }).toEqual(["加拿大", "British Columbia", -131.5, 53.2, "卡尼阶Carnian"]);
    expect(Object.keys((await getAnnotationState(page, documentId)).geo_contexts)).toHaveLength(1);
```

替换为：

```js
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        const card = Object.values(state.specimen_cards)[0];
        const context = card?.geo_context_snapshot;
        return [context?.country, context?.region, context?.longitude, context?.latitude, context?.stage];
    }).toEqual(["加拿大", "British Columbia", -131.5, 53.2, "卡尼阶Carnian"]);
    const exportedState = await getAnnotationState(page, documentId);
    expect(Object.keys(exportedState.geo_contexts)).toHaveLength(0);
    expect(Object.values(exportedState.specimen_cards)[0].geo_context_id).toBeNull();
```

- [ ] **Step 2: 替换 `tests/e2e/annotation-input-draft.spec.js` 中的两个旧用例**

删除名为 `linked GeoContext input draft uses the shared aggregate mapping` 的用例整段，替换为：

```js
test("legacy linked GeoContext edit requires confirmation and writes a specimen snapshot", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);

    await page.getByLabel("样本号", { exact: true }).fill("S8");
    const firstDialog = page.getByRole("dialog", { name: "编辑旧共享地质数据", exact: true });
    await expect(firstDialog).toBeVisible();
    await firstDialog.getByRole("button", { name: "取消", exact: true }).click();
    await expect(page.getByLabel("样本号", { exact: true })).toHaveValue("S7");
    await expect.poll(async () => (await readServerState(request, documentId)).geo_contexts[SHARED_CONTEXT_ID]?.sample).toBe("S7");

    await page.getByLabel("样本号", { exact: true }).fill("S8");
    const secondDialog = page.getByRole("dialog", { name: "编辑旧共享地质数据", exact: true });
    await expect(secondDialog).toBeVisible();
    await secondDialog.getByRole("button", { name: "继续编辑", exact: true }).click();
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return [
            state.specimen_cards.s1?.geo_context_id,
            state.specimen_cards.s1?.geo_context_snapshot?.sample,
            state.geo_contexts[SHARED_CONTEXT_ID]?.sample
        ];
    }).toEqual([null, "S8", "S7"]);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    await expect(page.locator("#save-status")).toContainText("已保存");
    await expect(page.locator("#save-status")).not.toContainText(/保存失败|拒绝/);
    expect((await readCachedState(page, documentId))?.specimen_cards?.s1?.geo_context_snapshot?.sample).toBe("S8");
});
```

保留 `independent GeoContext input draft uses the specimen snapshot field` 用例不变。

删除名为 `new GeoContext creation links the specimen and confirms cache` 的用例整段，替换为：

```js
test("geo edits store a specimen snapshot without creating a GeoContext", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { linkContext: false, snapshot: false });
    await openDocument(page, documentId);

    await page.getByLabel("样本号", { exact: true }).fill("S10");
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return [state.specimen_cards.s1?.geo_context_id, state.specimen_cards.s1?.geo_context_snapshot?.sample];
    }).toEqual([null, "S10"]);
    const state = await readServerState(request, documentId);
    expect(Object.keys(state.geo_contexts)).toEqual([SHARED_CONTEXT_ID]);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    await expect(page.locator("#save-status")).toContainText("已保存");
    expect((await readCachedState(page, documentId))?.specimen_cards?.s1?.geo_context_snapshot?.sample).toBe("S10");
});
```

- [ ] **Step 3: 替换 `tests/e2e/annotation-collaboration-offline-export.spec.js` 中的共享用例**

删除名为 `linked GeoContext keeps a pending snapshot draft visible` 与 `permanently rejected GeoContext link compensates the created context` 的两个用例整段。

把名为 `multi-select binding shares GeoContext and detach keeps an isolated snapshot` 的用例整段替换为：

```js
test("legacy shared GeoContext stays readable while share controls are removed", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    await openSeededDocument(page, documentId);

    await expect(page.locator("#batch-button")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "解除共享", exact: true })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "复制为独立", exact: true })).toHaveCount(0);
    await expect(geoContextGroup(page).getByLabel("样本号", { exact: true })).toHaveValue("S7");
    await expect(page.locator("#geo-context-summary")).not.toContainText("共享地质数据");
    await expect(page.locator("#geo-context-summary")).not.toContainText(SHARED_CONTEXT_ID);
    await expectSpecimenSample(page, 1, "S7");
});
```

- [ ] **Step 4: 运行这些用例确认先红**

```powershell
Set-Location -LiteralPath 'D:\GIthub\RLPE-Radiolarian-Plate-Extractor\tests\e2e'
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-input-draft.spec.js -g "legacy linked GeoContext|geo edits store" --workers=1 --reporter=line
npx --no-install playwright test annotation-collaboration-offline-export.spec.js -g "legacy shared GeoContext stays readable" --workers=1 --reporter=line
```

Expected: FAIL（仍显示批量/解除共享按钮、无确认弹窗、仍创建 `geo_context`）。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- tests/e2e/annotation.spec.js tests/e2e/annotation-input-draft.spec.js tests/e2e/annotation-collaboration-offline-export.spec.js
```

---

### Task 9: 删除共享地质交互并改为直写标本快照

**Files:**
- Modify: `web/annotation.html`
- Modify: `web/js/annotation/specimen-card.js`
- Modify: `web/js/annotation/app.js`
- Modify: `web/js/annotation/evidence-popover.js`
- Delete: `web/js/annotation/geo-context.js`
- Delete: `tests/e2e/geo-context.node.test.mjs`
- Tests: Task 8 已更新的 Playwright 用例、其余 Node 测试

**Interfaces:**
- Consumes: Task 7 的 `confirmAction`；Task 6 的 `resolveGeoContextValues`；既有 `createInputDraft` / `syncInputDraft` / `draftMatchesState`。
- Produces:
  - 地质编辑事件只发 `specimen_card update`：`{ geo_context_id: null, geo_context_snapshot: {...} }`
  - 新草稿字段 `geo_context_snapshot.<field>`、`aggregate_type="specimen_card"`、`aggregate_id=<标本 ID>`
  - 旧链接卡编辑前弹「编辑旧共享地质数据」确认（按钮「继续编辑」/「取消」）
  - 所有共享地质 UI 与 `GeoContextStore` 删除

- [ ] **Step 1: 修改 `web/annotation.html`**

1. 删除工具栏按钮：

```html
<button class="tool-button" id="batch-button" type="button" aria-label="绑定共享地质数据" disabled title="先勾选标本卡，再批量绑定共享地质数据">批量</button>
```

2. 空状态说明改为：

```html
<p>使用“框选”工具在 PDF 页面上拖动，然后编辑分类信息、地质数据和证据。</p>
```

3. 地质面板摘要与按钮改为：

```html
<div class="geo-context-summary" id="geo-context-summary">尚未填写地质数据</div>
```

并删除整个 `<div class="geo-context-actions">…</div>` 与 `<div class="inline-error" id="geo-context-error" role="alert" hidden></div>`。

4. 文件末尾脚本版本更新：

```html
<script type="module" src="/web/js/annotation/app.js?v=20261225"></script>
```

- [ ] **Step 2: 修改 `web/js/annotation/specimen-card.js`**

1. 构造函数删除 `this.copyGeoButton`、`this.detachGeoButton`、`this.geoError` 三行。
2. `render()` 中删除对 `this.updateGeoButtons()` 的调用。
3. `bindEvents()` 中删除 `copyGeoButton` 与 `detachGeoButton` 的两个 `addEventListener` 块。
4. `renderGeoContext()` 替换为：

```js
    renderGeoContext() {
        const context = this.card?.geo_context || this.card?.geo_context_snapshot || null;
        if (this.geoContent) {
            if (!this.card) {
                this.geoContent.textContent = "选择标本卡后显示地质数据";
            } else {
                const details = context
                    ? [
                        context.formation,
                        context.member,
                        context.bed,
                        context.sample,
                        context.country,
                        context.region,
                        context.stage
                    ]
                        .filter((value) => typeof value === "string" && value.trim())
                        .join(" · ")
                    : "";
                this.geoContent.textContent = details || "尚未填写地质数据";
            }
        }
        for (const input of this.geoInputs) {
            const preserveDraft = Boolean(this.card) && this.dirtyGeoInputs.get(input) === this.card.id;
            if (!preserveDraft) {
                input.value = context ? formatValue(context[GEO_FIELDS[input.name]]) : "";
                this.dirtyGeoInputs.delete(input);
            }
        }
    }
```

5. 删除 `updateGeoButtons()`、`setGeoContextError()`、`clearGeoContextError()` 三个方法，把 `setGeoContextBusy` 替换为：

```js
    setGeoContextBusy(busy) {
        this.busy = Boolean(busy);
        if (this.geoFieldset) this.geoFieldset.setAttribute("aria-busy", String(this.busy));
    }
```

- [ ] **Step 3: 修改 `web/js/annotation/evidence-popover.js`**

1. `ATTACHMENTS` 改为：

```js
const ATTACHMENTS = [
    ["specimen", "当前标本"]
];
```

2. `buildSaveEvent()` 中删除 `geoContextId` 常量与 `shared_geo` 分支，附件段改为：

```js
        if (attachment === "specimen" && specimenId) {
            payload.specimen_id = specimenId;
        }
```

- [ ] **Step 4: 修改 `web/js/annotation/app.js`**

1. 删除 `import { GeoContextConflictError, GeoContextStore } from "./geo-context.js";`，并增加：

```js
import { resolveGeoContextValues } from "./specimen-copy.js";
```

（与 Task 7 的 `import { buildSpecimenCopyPlan, copySpecimenData }` 合并为同一行 import 或保留两行均可。）

2. 删除 `let geoContextStore;`；`const elements` 中删除 `batchButton` 行；删除所有 `elements.batchButton` 相关块（`renderDocumentTree` 内、`setGeoContextBusy` 内、`renderAnnotationState` 内）。

3. 删除整段函数：从 `async function handleCopyGeoContext(cardId) {` 到 `openBatchDialog` 结束（即 `function evidenceSummary(evidence) {` 之前的所有内容）。

4. `initialiseAnnotationStores()` 删除 `geoContextStore = new GeoContextStore({...});` 整块，只保留 `localStore` 与 `exportPanel`。

5. `bindEvents()` 改为：

```js
    specimenCard.bindEvents({
        onInputDraft: handleInputDraft,
        onUpdate: handleSpecimenInputChange,
        onGeoContextUpdate: handleGeoContextInputChange
    });
    elements.copySpecimenButton?.addEventListener("click", openCopySpecimenDialog);
```

6. `createInputDraft()` 的 `geo_context` 源改为一律写卡片快照草稿：

```js
    if (source === "geo_context") {
        const geoField = GEO_CONTEXT_FIELDS[field];
        if (!geoField) return null;
        draftField = `geo_context_snapshot.${geoField}`;
    }
```

7. `handleGeoContextUpdate()` 整个函数替换为（注意取消时返回 `queued: false`，让 `syncInputDraft` 清理已取消的草稿）：

```js
async function handleGeoContextUpdate(cardId, changes) {
    const session = captureDocumentSession();
    if (!session?.ready) return { ok: false, code: "not_ready" };
    if (geoContextBusy) return { ok: false, code: "busy" };
    const state = session.state;
    const liveCard = state.specimen_cards[cardId];
    if (!liveCard) return { ok: false, code: "missing_card" };
    const payload = mappedGeoContextChanges(changes);
    if (Object.keys(payload).length === 0) return { ok: false, code: "empty_changes" };

    if (liveCard.geo_context_id) {
        const confirmed = await confirmAction({
            title: "编辑旧共享地质数据",
            message: "该标本仍引用旧共享地质数据。继续编辑将复制为独立快照并断开旧链接，是否继续？",
            confirmLabel: "继续编辑",
            cancelLabel: "取消"
        });
        if (!confirmed) {
            return { ok: false, queued: false, code: "legacy_link_cancelled" };
        }
    }

    const existing = resolveGeoContextValues(state, liveCard) || {};
    const snapshot = { ...existing, ...payload };
    if (typeof snapshot.id !== "string" || !snapshot.id.trim()) {
        snapshot.id = createId("ctx");
    }

    let queued = false;
    let blockingDiagnostic = null;
    setGeoContextBusy(true);
    setSaveStatus("自动保存：正在保存地质数据…", "saving");
    try {
        await runExclusive(async () => {
            const latest = state.specimen_cards[cardId];
            if (!latest) {
                throw new Error("当前标本卡已失效，请刷新后重试。");
            }
            const result = await sendAnnotationEvent(session, {
                aggregateType: "specimen_card",
                aggregateId: cardId,
                operation: "update",
                payload: { geo_context_id: null, geo_context_snapshot: snapshot }
            });
            queued = queued || result?.queued === true;
            if (hasBlockingSyncDiagnostic(session.document.documentId, result?.diagnostic)) {
                blockingDiagnostic = result?.diagnostic || localStore.diagnostics();
            }
            state.specimen_cards[cardId] = {
                ...latest,
                geo_context_id: null,
                geo_context_snapshot: snapshot
            };
        });
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            if (blockingDiagnostic || hasBlockingSyncDiagnostic(session.document.documentId)) {
                setSaveStatus("自动保存：地质修改已保留；同批同步仍需核对", "error");
            } else if (queued || !canClaimAnnotationSaved(session.document.documentId)) {
                setSaveStatus("自动保存：修改已保存在本地待同步", "offline");
            } else {
                setSaveStatus(`自动保存：已保存（revision ${state.revision}）`, "saved");
            }
        }
        return { ok: true, queued, diagnostic: blockingDiagnostic || undefined };
    } catch (error) {
        console.error("GeoContext update failed", error);
        updateSessionRevisionFromError(session, error);
        if (isCurrentDocumentSession(session)) {
            renderAnnotationState();
            setSaveStatus("自动保存：地质数据保存失败", "error");
            showToast(`地质数据保存失败：${error.message}`, "error");
        }
        return { ok: false, queued: true, diagnostic: error?.diagnostic };
    } finally {
        setGeoContextBusy(false);
    }
}
```

8. `renderEvidencePanel()` 中两处共享行改为不含 `geo_context_id` 的行：

```js
        if (card.geo_context_id || card.geo_context_snapshot || card.geo_context) {
            rows.push({ label: "地质数据" });
        }
```

（relations 视图用 `rows.push({ label: "标本卡 → 地质数据" });`。）

9. `openEvidencePopover()` 中删除 `geo_context_id`：

```js
    const target = {
        specimen_id: card?.id || ""
    };
```

并删除 `saveContext` 中的 `geo_context_id: target.geo_context_id` 行。

10. `handleEvidenceSave()`：

- 删除 `} else if (context.attachment === "shared_geo") { ... }` 分支，只保留 `if (context.attachment === "specimen") { delete payload.geo_context_id; }`。
- 删除整段 `if (context.attachment === "new_shared_geo") { ... }`。

- [ ] **Step 5: 删除旧模块与测试**

```powershell
Remove-Item -LiteralPath 'web/js/annotation/geo-context.js','tests/e2e/geo-context.node.test.mjs'
```

- [ ] **Step 6: 运行 Node 与 Playwright 验证转绿**

```powershell
node --test tests/e2e/sync-store.node.test.mjs tests/e2e/local-state.node.test.mjs tests/e2e/validation.node.test.mjs tests/e2e/taxon.node.test.mjs tests/e2e/specimen-copy.node.test.mjs
```

Expected: 全部 PASS。

```powershell
Set-Location -LiteralPath 'D:\GIthub\RLPE-Radiolarian-Plate-Extractor\tests\e2e'
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation.spec.js annotation-input-draft.spec.js annotation-collaboration-offline-export.spec.js annotation-evidence.spec.js --workers=1 --reporter=line
```

Expected: 全部 PASS（Task 8 的用例转绿；旧用例删除后无残留 `共享` 断言）。

- [ ] **Step 7: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- web/annotation.html web/js/annotation/app.js web/js/annotation/specimen-card.js web/js/annotation/evidence-popover.js
```

---

### Task 10: 导出面板作者年份输入与图像 ZIP 选项

**Files:**
- Modify: `web/js/annotation/export-panel.js`
- Test: `tests/e2e/annotation-collaboration-offline-export.spec.js`

**Interfaces:**
- Consumes: `GET /annotations/documents/{id}/citation`、`GET /annotations/export?format=images&author_year=`（Task 5）。
- Produces:
  - 输入框 `#export-author-year`（打开面板时用 citation 预填，可手改）
  - 导出格式按钮「分割图像 ZIP」（`data-export-format="images"`，下载 `annotations-images.zip`）
  - 所有非 RLPE 导出请求在 `author_year` 非空时附带该参数

- [ ] **Step 1: 写失败测试（追加到 `tests/e2e/annotation-collaboration-offline-export.spec.js` 末尾）**

```js
test("export panel prefills author year and downloads image zip", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { linkContext: false });
    await openSeededDocument(page, documentId);
    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    await expect(dialog).toBeVisible();
    const authorInput = dialog.locator("#export-author-year");
    await expect.poll(async () => authorInput.inputValue()).not.toBe("");
    await authorInput.fill("Carter&Orchard2013");

    const images = await downloadFromPanel(page, /^分割图像 ZIP/);
    expect(images.download.suggestedFilename()).toBe("annotations-images.zip");
    const entries = readZipEntries(images.buffer);
    const names = Object.keys(entries);
    const pngNames = names.filter((name) => name.endsWith(".png"));
    expect(pngNames).toHaveLength(1);
    expect(pngNames[0]).toMatch(/^Species-one_species_Carter&Orchard2013_plate_a\.png$/);
    expect(names).toContain("manifest.csv");
    expect(entries["manifest.csv"].toString("utf8")).toContain("Carter&Orchard2013");
});
```

- [ ] **Step 2: 运行确认失败**

```powershell
Set-Location -LiteralPath 'D:\GIthub\RLPE-Radiolarian-Plate-Extractor\tests\e2e'
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-collaboration-offline-export.spec.js -g "export panel prefills author year" --workers=1 --reporter=line
```

Expected: FAIL（`#export-author-year` 与「分割图像 ZIP」不存在）。

- [ ] **Step 3: 修改 `export-panel.js`**

1. `EXPORT_OPTIONS` 增加一项：

```js
    {
        format: "images",
        label: "分割图像 ZIP",
        description: "按标本区域裁剪 PNG，文件名含属名/种名/作者年份/图版/序号",
        filename: "annotations-images.zip"
    }
```

2. 构造函数加 `this.authorInput = null;`。

3. `open()` 中创建作者年份字段并在 `dialog.append` 时插入到 `documentLine` 与 `status` 之间：

```js
        const authorLabel = document.createElement("label");
        applyStyle(authorLabel, {
            display: "grid",
            gap: "6px",
            margin: "12px 20px 0",
            fontSize: "13px",
            color: "var(--text, #172033)"
        });
        authorLabel.textContent = "作者20xx（用于图像文件名）";
        const authorInput = document.createElement("input");
        authorInput.type = "text";
        authorInput.id = "export-author-year";
        authorInput.name = "author_year";
        authorInput.placeholder = "如 Carter&Orchard2013";
        applyStyle(authorInput, {
            padding: "8px 10px",
            border: "1px solid var(--border, #dbe3ee)",
            borderRadius: "var(--radius-sm, 8px)",
            fontSize: "14px"
        });
        authorLabel.append(authorInput);
        this.authorInput = authorInput;

        dialog.append(header, documentLine, authorLabel, status, issuesSection, errorBox, actions);
```

（替换原来的 `dialog.append(header, documentLine, status, issuesSection, errorBox, actions);`）

在 `dialog.showModal()` 之后追加预填：

```js
        void this.prefillCitation(documentId, dialog, authorInput);
```

4. `close()` 中增加 `this.authorInput = null;`。

5. 新增两个方法：

```js
    async fetchCitation(documentId, controller) {
        const response = await this.apiFetch(
            `/annotations/documents/${encodeURIComponent(documentId)}/citation`,
            { method: "GET", headers: authHeaders(), signal: controller?.signal },
            "无法连接论文信息接口"
        );
        if (!response.ok) {
            return null;
        }
        return readJson(response);
    }

    async prefillCitation(documentId, dialog, input) {
        try {
            const citation = await this.fetchCitation(documentId, null);
            if (this.dialog !== dialog || this.documentId !== documentId) {
                return;
            }
            if (typeof citation?.author_year === "string" && citation.author_year.trim() && !input.value.trim()) {
                input.value = citation.author_year.trim();
            }
        } catch {
            // 预填失败不阻塞导出。
        }
    }
```

6. `fetchExport()` 中 URL 构造替换为：

```js
        const isRlpe = option.format === "rlpe";
        const authorYear = this.authorInput?.value?.trim() || "";
        const exportQuery = `/annotations/export?document_id=${encodeURIComponent(documentId)}&format=${encodeURIComponent(option.format)}`
            + (authorYear ? `&author_year=${encodeURIComponent(authorYear)}` : "");
        const url = isRlpe ? "/annotations/export/rlpe" : exportQuery;
```

- [ ] **Step 4: 运行确认通过**

```powershell
Set-Location -LiteralPath 'D:\GIthub\RLPE-Radiolarian-Plate-Extractor\tests\e2e'
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-collaboration-offline-export.spec.js --workers=1 --reporter=line
```

Expected: PASS（该文件全部用例）。

- [ ] **Step 5: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check -- web/js/annotation/export-panel.js tests/e2e/annotation-collaboration-offline-export.spec.js
```

---

### Task 11: 文档、全量回归与实时服务复验

**Files:**
- Modify: `docs/guides/ANNOTATION_WEB.md`
- Modify: `D:\rlpe_out\annotation-live-acceptance-2026-12-24.md`（追加复验记录）
- Create: `D:\rlpe_out\verify_live_image_export.py`（临时复验脚本，放 D 盘）

**Interfaces:**
- Consumes: 前 10 个任务的全部产物。

- [ ] **Step 1: 更新 `docs/guides/ANNOTATION_WEB.md`**

通读全文，做以下替换（找不到的旧段落就按语义定位）：

1. 删除“共享地质数据 / 批量绑定 / 解除共享 / 复制为独立值 / 新建共享数据”等操作说明，替换为：

```markdown
### 地质数据

- 每个标本卡直接保存自己的地质快照（`geo_context_snapshot`），字段为地层组、段、层、样本号、国家、地区、经度、纬度、年代（阶）、备注。
- 编辑即按标本卡保存；旧文档中仍引用 `geo_context_id` 的卡片可只读显示与导出，首次编辑时会弹确认并转为独立快照。

### 从其他标本复制

- 选中目标标本后点击检查器顶部「从其他标本复制…」，选择同文档源标本并确认。
- 复制科/属/种、全部地质字段与证据条目；不复制图版、序号、`region_id`、`page_id` 与“已核对图像”。
- 目标已有内容时确认后覆盖分类与地质字段，证据追加；复制出的证据新 ID，但共用源证据的 `region_id` / `text_anchor_id`。
```

2. 导出章节补充：

```markdown
### 导出图像 ZIP

- 导出面板可填写「作者20xx」，默认由 `GET /annotations/documents/{id}/citation` 从 PDF 首页作者行与年份提取，失败时回退文件名 stem。
- 图像导出调用 `GET /annotations/export?document_id={id}&format=images&author_year=...`，ZIP 含按标本区域裁剪的 PNG 与 `manifest.csv`。
- 文件名格式 `属名_种名_作者20xx_plate1_01.png`：`Plate 1→plate1`、`Figure 4→fig4`、无前缀数字→`plateN`；缺属种 `indet`/`sp`；序号补零两位、空值同图版自动顺延；重名追加 `-2`、`-3`。
- JSONL / CSV / Excel 的 specimens 行新增 `image_filename` 列。
```

3. API 表补充 `format=images`、`author_year` 与 `/citation` 端点；删除共享地质 API 说明中“前端如何批量绑定/解除共享”的段落。

- [ ] **Step 2: 全量质量检查与后端测试**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_db.py tests/test_annotation_documents_api.py tests/test_annotation_events_api.py tests/test_annotation_export.py tests/test_annotation_export_api.py tests/test_annotation_validation.py tests/test_annotation_naming.py tests/test_annotation_citation.py tests/test_annotation_image_export.py -q
conda run -n dev ruff check src/rlpe/annotation src/rlpe/api/routers/annotations.py src/rlpe/api/routers/annotation_exports.py tests/test_annotation_naming.py tests/test_annotation_citation.py tests/test_annotation_image_export.py
conda run -n dev ruff format --check src/rlpe/annotation src/rlpe/api/routers/annotations.py src/rlpe/api/routers/annotation_exports.py tests/test_annotation_naming.py tests/test_annotation_citation.py tests/test_annotation_image_export.py
git -c core.whitespace=cr-at-eol diff --check
```

Expected: pytest 全部 PASS（记录实际 passed 数）；ruff 与 diff 检查无错误。

- [ ] **Step 3: Node 与 Playwright 全量**

```powershell
node --test tests/e2e/sync-store.node.test.mjs tests/e2e/local-state.node.test.mjs tests/e2e/validation.node.test.mjs tests/e2e/taxon.node.test.mjs tests/e2e/specimen-copy.node.test.mjs
```

Expected: 全部 PASS（5 个文件）。

```powershell
Set-Location -LiteralPath 'D:\GIthub\RLPE-Radiolarian-Plate-Extractor\tests\e2e'
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test --workers=1 --reporter=line
```

Expected: 全部 PASS（记录实际用例数）。

- [ ] **Step 4: 重启 8765 实时服务**

```powershell
$conn = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
if ($conn) { Stop-Process -Id $conn.OwningProcess -Force }
```

然后在后台（`run_in_background: true`，`timeout_ms: 86400000`）启动：

```powershell
$env:RLPE_HOST='127.0.0.1'
$env:RLPE_PORT='8765'
$env:RLPE_API_KEY=''
$env:RLPE_API_TEST_TMP='D:\rlpe_out\annotation-live-work'
& 'D:\Program Files\ananconda3\envs\dev\python.exe' 'bin\run_web_server.py'
```

等待服务就绪（页面可打开）后再进行下一步。

- [ ] **Step 5: 用实时文档验证 citation、图像 ZIP 与 JSONL `image_filename`**

创建 `D:\rlpe_out\verify_live_image_export.py`：

```python
import io
import json
import urllib.parse
import urllib.request
import zipfile

import pymupdf

BASE = "http://127.0.0.1:8765"
DOCUMENT_ID = "18e6654e-cb61-475e-99d5-b8e2ef9bbce5"
AUTHOR = "Carter&Orchard2013"


def get_json(path: str):
    with urllib.request.urlopen(f"{BASE}{path}") as response:
        return json.loads(response.read().decode("utf-8"))


citation = get_json(f"/annotations/documents/{DOCUMENT_ID}/citation")
print("CITATION", json.dumps(citation, ensure_ascii=False))

query = urllib.parse.urlencode(
    {"document_id": DOCUMENT_ID, "format": "images", "author_year": AUTHOR}
)
with urllib.request.urlopen(f"{BASE}/annotations/export?{query}") as response:
    data = response.read()

with zipfile.ZipFile(io.BytesIO(data)) as archive:
    for name in archive.namelist():
        print("ENTRY", name)
        if name.endswith(".png"):
            pixmap = pymupdf.Pixmap(archive.read(name))
            print("PNG", pixmap.width, pixmap.height)
        elif name == "manifest.csv":
            print(archive.read(name).decode("utf-8"))

jsonl_query = urllib.parse.urlencode(
    {"document_id": DOCUMENT_ID, "format": "jsonl", "author_year": AUTHOR}
)
with urllib.request.urlopen(f"{BASE}/annotations/export?{jsonl_query}") as response:
    for line in response.read().decode("utf-8").splitlines():
        row = json.loads(line)
        print("JSONL", row["specimen_id"], row.get("image_filename"))
```

运行：

```powershell
& 'D:\Program Files\ananconda3\envs\dev\python.exe' 'D:\rlpe_out\verify_live_image_export.py'
```

Expected：citation 返回作者年份；ZIP 含 2 张 PNG 与 manifest.csv，文件名符合 `属名_种名_作者20xx_plateN_SEQ.png`；JSONL 两行均有 `image_filename`。把两张 PNG 解到 `D:\rlpe_out\live-image-export\` 并打开查看，确认是标本图像而不是空白或整页。

- [ ] **Step 6: 追加验收记录**

在 `D:\rlpe_out\annotation-live-acceptance-2026-12-24.md` 末尾追加一节「删除共享地质 / 标本复制 / 图像导出来复验（2026-12-25）」，写入：

- pytest / Node / Playwright 实际通过数。
- 8765 实时文档 citation 返回值、ZIP 条目名与 PNG 尺寸、JSONL 的 `image_filename`。
- 浏览器（8765 页面）确认：无批量按钮与解除共享按钮；旧共享卡显示 S7；选中标本卡出现「从其他标本复制…」；导出面板显示作者年份输入与「分割图像 ZIP」。

- [ ] **Step 7: 检查点（不提交 git）**

```powershell
git -c core.whitespace=cr-at-eol diff --check
```

确认只改动了本计划列出的文件；`git status --short` 中不应出现被回退或删除的无关文件。

---

## 完成标准

- 共享地质数据的批量绑定、解除共享、复制为独立与相关文案全部从界面移除；旧 `geo_context_id` 文档只读兼容，首次编辑经确认后转快照。
- 检查器「从其他标本复制…」可把分类、地质、证据复制到同文档另一张标本卡，目标原有内容需确认覆盖，证据共用 `region_id`/`text_anchor_id`，`image_verified` 保持 false。
- `format=images` 导出 ZIP 含裁剪 PNG 与 `manifest.csv`，文件名遵循 `属名_种名_作者20xx_plate1_01.png`；导出面板可改作者年份并预填自 `/citation`。
- JSONL / CSV / Excel 增加 `image_filename`；RLPE 适配器不回归。
- 后端 pytest、Node test、Playwright 全绿，8765 实时文档复验完成。
