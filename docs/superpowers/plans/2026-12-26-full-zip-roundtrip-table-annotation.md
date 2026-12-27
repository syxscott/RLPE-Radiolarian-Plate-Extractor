# 完整标注 ZIP 回导与 TABLE 1–4 补标注实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为现有 71 张放射虫图像标本卡补充 TABLE 1–4 与正文证据，并新增包含原 PDF、JSON、Excel、CSV、图像和事件历史的完整 ZIP 无损导出与回导。

**Architecture:** 后端继续使用 SQLite 事件溯源，抽出单事件事务内部函数以支持原子 batch；新增表格定义、package manifest、完整包导出、ZIP 校验和回导模块。前端新增右侧表格批标面板与 ZIP 导入模块，所有保存继续经 `app.js` 串行队列和真实 UI。

**Tech Stack:** Python 3.11、FastAPI、Pydantic、SQLite、PyMuPDF、Pillow、pytest、原生 ES modules、Node test、Playwright。

**Spec:** `docs/superpowers/specs/2026-12-26-full-zip-roundtrip-table-annotation-design.md`

## Global Constraints

- 全程中文；Python 必须使用 conda `dev` 环境。
- pytest 运行前设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。
- 不提交 git、不 push、不切分支、不建 worktree、不创建 Release；每个任务末尾只做本地测试与 diff 检查。
- `main` 已有未提交改动，禁止 `git checkout -- .`、`git reset`、`git stash` 或编辑无关文件。
- Task 0 备份完成前不得修改后端文件。
- 业务写入必须经右侧内置浏览器真实 UI；禁止用 `page.evaluate` 或 `fetch POST` 直接改业务数据。GET 读状态允许。
- 真实数据操作前使用 SQLite backup API，覆盖 `backups/backend-latest.tar.gz` 并验证归档。
- 临时文件、导出验证文件、表格页图像放 `D:\rlpe_out\`；不得写入 C 盘临时目录。
- 不新增第三方依赖；ZIP 在后端处理，前端不引入 JSZip/fflate。
- 只补现有 71 张卡，不新建无图像物种记录，不修改现有分类字段。
- TABLE 1–4 逐行视觉读取，禁止脚本自动裁决分类行或丰度值；脚本只可用于网格线检测和坐标计算。
- 空白单元格不创建证据；丰度保留 `R/C/A` 原符号。
- 服务 `reload=False`，后端代码修改后必须重启服务。
- 后端每个任务完成后对改动文件执行 `conda run -n dev ruff format <files>`，再运行 `ruff check` 与 `ruff format --check`。
- 测试命令：后端 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 conda run -n dev pytest ... -q --tb=short`；Node `node --test tests/e2e/<file>.node.test.mjs`；Playwright 在 `tests/e2e` 下用 `RLPE_E2E_PORT=8766 npx --no-install playwright test --workers=1 --reporter=line`。

---

## 文件结构

### 后端新增

- `src/rlpe/annotation/table_definitions.py`：表格定义数据类、单元格 bbox 计算、分类名规范化和卡片匹配。
- `src/rlpe/annotation/table_definitions_data.py`：TABLE 1–4 的版本化静态定义与 70 个唯一物种行。
- `src/rlpe/annotation/package_manifest.py`：manifest 数据类、canonical JSON、SHA-256 与统一内容摘要。
- `src/rlpe/annotation/package_export.py`：完整 ZIP 组装。
- `src/rlpe/annotation/package_validation.py`：ZIP 安全解压、哈希、状态、事件、PDF 和图像几何校验。
- `src/rlpe/annotation/package_import.py`：冲突判断、事务回导、PDF 安装和失败补偿。
- `src/rlpe/api/routers/annotation_tables.py`：TABLE 1–4 定义与匹配候选 API。

### 后端修改

- `src/rlpe/annotation/db.py`：抽取 `_apply_event_in_transaction`，新增 `apply_events_batch`、`load_events`。
- `src/rlpe/annotation/documents.py`：新增 `get_document_record`、公开 PDF 校验 helper。
- `src/rlpe/annotation/image_export.py`：新增 `CroppedRegion`、`SpecimenImageAsset`、`build_image_assets`。
- `src/rlpe/api/routers/annotation_exports.py`：新增 `format=full`。
- `src/rlpe/api/routers/annotations.py`：新增 batch event 与 ZIP 导入 API。
- `src/rlpe/api/app.py`：注册 `annotation_tables.router`。
- `docs/api/openapi-1.1.0.json`：重新生成 OpenAPI 快照。

### 前端新增

- `web/js/annotation/table-batch.js`：可 Node 测试的单元格/整行事件计划、确定性 ID 和去重。
- `web/js/annotation/table-annotation-panel.js`：右侧表格批标面板。
- `web/js/annotation/zip-import.js`：ZIP 文件选择、上传和导入报告展示。

### 前端修改

- `web/js/annotation/app.js`：抽取公共 `openDocument(documentId)`，接入 batch 队列、表格面板和 ZIP 导入。
- `web/js/annotation/export-panel.js`：新增完整 ZIP 选项。
- `web/annotation.html`：新增 ZIP 导入控件、表格批标开关和面板挂载点。
- `web/css/annotation.css`：顶栏、右侧面板与导入报告样式。

### 测试

- 新增：`tests/test_annotation_table_definitions.py`、`tests/test_annotation_table_definitions_data.py`、`tests/test_annotation_batch_events.py`、`tests/test_annotation_package_manifest.py`、`tests/test_annotation_package_export.py`、`tests/test_annotation_package_validation.py`、`tests/test_annotation_package_import.py`、`tests/test_annotation_tables_api.py`。
- 新增：`tests/e2e/table-batch.node.test.mjs`、`tests/e2e/annotation-table-batch.spec.js`、`tests/e2e/annotation-zip-roundtrip.spec.js`。
- 修改：`tests/test_annotation_db.py`、`tests/test_annotation_events_api.py`、`tests/test_annotation_export_api.py`、`tests/test_annotation_image_export.py`。
- 新增夹具：`tests/fixtures/annotation_71_card_taxa.json`。

---

### Task 0: 刷新并验证后端基线备份

**Files:**
- Modify: `backups/backend-latest.tar.gz`（本地备份，不入 git）
- Verify: `D:\rlpe_out\backend-backup-full-paper\data\annotations.db`

**Interfaces:**
- Consumes: 现有实时 SQLite 数据库 `D:\rlpe_out\annotation-live-work\service_work\_annotations\annotations.db`。
- Produces: 可恢复的最新基线备份与 SHA-256。

- [ ] **Step 1: 运行一致备份**

```powershell
& 'D:\Program Files\ananconda3\envs\dev\python.exe' 'D:\rlpe_out\backup_backend_figure4.py'
```

- [ ] **Step 2: 验证归档与快照**

确认 `backups/backend-latest.tar.gz` 存在且非空；解压快照执行 `PRAGMA integrity_check`，结果必须为 `ok`。

- [ ] **Step 3: 记录基线**

记录备份 SHA-256、快照 SHA-256、revision 7178、71 张卡、695 条证据、71 个区域、695 个文本锚点。

- [ ] **Step 4: 本地检查点**

不提交、不推送。备份失败时停止后续任务。

---

### Task 1: 表格定义与卡片匹配模块

**Files:**
- Create: `src/rlpe/annotation/table_definitions.py`
- Test: `tests/test_annotation_table_definitions.py`

**Interfaces:**
- Consumes: `AnnotationState`（`src/rlpe/annotation/models.py`）。
- Produces:
  - `TableColumn(key: str, label: str, bboxes: dict[int, tuple[float, float, float, float]])`（按 PDF 页码保存逐页列几何）
  - `TableRow(source_label: str, page_no: int, bbox: tuple[float, float, float, float], match_key: str | None = None)`
  - `TableDefinition(table_id: str, title: str, pages: tuple[int, ...], columns: tuple[TableColumn, ...], rows: tuple[TableRow, ...], legend: str)`
  - `cell_bbox(table: TableDefinition, row: TableRow, column: TableColumn) -> tuple[float, float, float, float]`
  - `normalize_taxon(value: str) -> str`
  - `match_table_rows(table: TableDefinition, state: AnnotationState) -> dict[str, list[str]]`

- [ ] **Step 1: 写失败测试**

```python
from rlpe.annotation.models import AnnotationState
from rlpe.annotation.table_definitions import (
    TableColumn,
    TableDefinition,
    TableRow,
    cell_bbox,
    match_table_rows,
)


def test_cell_bbox_intersects_row_and_column():
    column = TableColumn("1", "1", {4: (0.2, 0.0, 0.3, 1.0)})
    row = TableRow("Genus species", 4, (0.0, 0.4, 1.0, 0.5), match_key="genus species")
    table = TableDefinition("TABLE 1", "Table 1", (4,), (column,), (row,), "R rare")
    assert cell_bbox(table, row, column) == (0.2, 0.4, 0.3, 0.5)


def test_match_table_rows_returns_both_cards_for_duplicate_species():
    state = AnnotationState(
        document_id="doc1",
        revision=2,
        specimen_cards={
            "s1": {"genus": "Deflandrecyrtium", "species": "burnabyense"},
            "s2": {"genus": "Deflandrecyrtium", "species": "burnabyense"},
        },
    )
    row = TableRow(
        "Deflandrecyrtium burnabyense",
        4,
        (0.0, 0.4, 1.0, 0.5),
        match_key="deflandrecyrtium burnabyense",
    )
    table = TableDefinition("TABLE 1", "Table 1", (4,), (), (row,), "")
    assert match_table_rows(table, state) == {row.label: ["s1", "s2"]}
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_table_definitions.py -q --tb=short
```

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现最小模块**

`cell_bbox` 按 `row.page_no` 取对应页列 bbox，再与行 bbox 求交；`normalize_taxon` 统一大小写、空白和连字符；`match_table_rows` 只对显式 `match_key` 的属名+种名进行匹配，作者、限定信息和近名拼写不用于自动裁决，`match_key=None` 的行进入待复核。

- [ ] **Step 4: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_table_definitions.py -q --tb=short
```

- [ ] **Step 5: 格式与本地检查点**

```powershell
conda run -n dev ruff format src/rlpe/annotation/table_definitions.py tests/test_annotation_table_definitions.py
conda run -n dev ruff check src/rlpe/annotation/table_definitions.py tests/test_annotation_table_definitions.py
git diff --check
```

不提交。

---

### Task 2: 录入并视觉核验 TABLE 1–4 定义数据

**Files:**
- Create: `src/rlpe/annotation/table_definitions_data.py`
- Create: `tests/fixtures/annotation_71_card_taxa.json`
- Test: `tests/test_annotation_table_definitions_data.py`

**Interfaces:**
- Consumes: Task 1 的 `TableDefinition`、`TableColumn`、`TableRow`。
- Produces: `TABLE_DEFINITIONS: tuple[TableDefinition, ...]`，固定包含 TABLE 1–4。

- [ ] **Step 1: 生成只读卡片分类夹具**

用 `load_state` 读取当前文档，按 `genus + species` 输出 71 张卡到 `tests/fixtures/annotation_71_card_taxa.json`，每条同时记录人工核验后的 `table_source_label`。断言 71 条记录、70 个唯一分类名、70 个唯一 `table_source_label`；`Deflandrecyrtium burnabyense` 出现两次。

- [ ] **Step 2: 渲染表格页**

```powershell
& 'D:\Program Files\ananconda3\envs\dev\python.exe' -c "import pymupdf; from pathlib import Path; d=pymupdf.open(r'D:\rlpe_out\carter-orchard-2013.pdf'); out=Path(r'D:\rlpe_out\table-review'); out.mkdir(parents=True,exist_ok=True); [d[p-1].get_pixmap(matrix=pymupdf.Matrix(2.5,2.5),alpha=False).save(out/f'page-{p:02d}.png') for p in [4,5,6,7,8,9,10,11,18,19,20]]"
```

- [ ] **Step 3: 逐页视觉读取**

按以下页面核对：

- TABLE 1：PDF 4–6。
- TABLE 2：PDF 7–9。
- TABLE 3：PDF 10–11。
- TABLE 4：PDF 18–20。

只录入现有 71 张卡对应的 70 个唯一物种行。每行记录：表格原文 `source_label`、PDF 页码、归一化 y 范围、显式 `match_key`；拼写近名或限定信息冲突时 `match_key=None`。每列记录：唯一 `key`、原文 `label` 及每个 PDF 页码的归一化 x 范围，禁止跨页取平均；重复列名必须使用不同 `key`。网格线可由 OpenCV 辅助检测，但行标签、丰度符号和范围符号必须逐行视觉确认。

- [ ] **Step 4: 写失败测试**

```python
from rlpe.annotation.table_definitions_data import TABLE_DEFINITIONS


def test_table_definitions_cover_all_four_tables():
    assert tuple(table.table_id for table in TABLE_DEFINITIONS) == (
        "TABLE 1",
        "TABLE 2",
        "TABLE 3",
        "TABLE 4",
    )


def test_table_pages_match_pdf():
    assert TABLE_DEFINITIONS[0].pages == (4, 5, 6)
    assert TABLE_DEFINITIONS[1].pages == (7, 8, 9)
    assert TABLE_DEFINITIONS[2].pages == (10, 11)
    assert TABLE_DEFINITIONS[3].pages == (18, 19, 20)
```

- [ ] **Step 5: 实现数据模块**

在 `table_definitions_data.py` 中定义四个 `TableDefinition`。所有 bbox 必须满足 `0 <= x0 < x1 <= 1`、`0 <= y0 < y1 <= 1`。

- [ ] **Step 6: 运行覆盖测试**

测试还必须断言：70 个唯一 `source_label` 与夹具中的 70 个唯一 `table_source_label` 集合相等；每个 bbox 合法；同页相邻行 y 区间有序且不重叠；每页列按 x0 升序、相邻列不重叠且无异常断层、bbox 与 PDF 列序一致；重复列名 `key` 唯一；TABLE 4 列头为 `1, 2a, 2b, 2c, 3, 4, 5, 6, 7`；近名 `source_label` 保留原文、`match_key=None` 且不自动匹配。

- [ ] **Step 7: 格式与本地检查点**

```powershell
conda run -n dev ruff format src/rlpe/annotation/table_definitions_data.py tests/test_annotation_table_definitions_data.py
conda run -n dev ruff check src/rlpe/annotation/table_definitions_data.py tests/test_annotation_table_definitions_data.py
git diff --check
```

不提交。

---

### Task 3: 原子 batch event 事务

**Files:**
- Modify: `src/rlpe/annotation/db.py`
- Modify: `src/rlpe/api/routers/annotations.py`
- Test: `tests/test_annotation_batch_events.py`
- Modify: `tests/test_annotation_events_api.py`

**Interfaces:**
- Consumes: `AnnotationEvent`、`ApplyResult`、现有 `apply_event`。
- Produces:
  - `_apply_event_in_transaction(conn, event, expected_revision, *, allow_missing_document=True) -> ApplyResult`
  - `apply_events_batch(conn, events: list[AnnotationEvent], expected_revision: int, *, allow_missing_document=True) -> list[ApplyResult]`
  - `BatchEventError(RuntimeError)`：携带首个失败的 `ApplyResult`
  - `AnnotationBatchIn(events: list[AnnotationEventIn])`
  - `AnnotationBatchResult(ok: bool, revision: int, results: list[ApplyResult])`
  - `POST /annotations/events/batch`

- [ ] **Step 1: 写失败测试**

```python
from rlpe.annotation.db import apply_events_batch, load_state, open_db
from rlpe.annotation.models import AnnotationEvent


def event(event_id, aggregate_id, base_revision):
    return AnnotationEvent(
        event_id=event_id,
        document_id="doc1",
        aggregate_type="region",
        aggregate_id=aggregate_id,
        operation="create",
        payload={"page_id": "p4", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]},
        base_revision=base_revision,
        timestamp="2026-12-26T00:00:00Z",
    )


def test_batch_applies_two_events_atomically(tmp_path):
    conn = open_db(tmp_path / "annotations.db")
    results = apply_events_batch(
        conn,
        [event("e1", "r1", 0), event("e2", "r2", 1)],
        expected_revision=0,
    )
    assert [result.revision for result in results] == [1, 2]
    assert load_state(conn, "doc1").revision == 2


def test_batch_rolls_back_when_second_event_is_stale(tmp_path):
    conn = open_db(tmp_path / "annotations.db")
    try:
        apply_events_batch(
            conn,
            [event("e1", "r1", 0), event("e2", "r2", 5)],
            expected_revision=0,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected batch failure")
    assert conn.execute("SELECT COUNT(*) FROM annotation_events").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_batch_events.py -q --tb=short
```

Expected: FAIL，`apply_events_batch` 不存在。

- [ ] **Step 3: 抽取单事件事务内部函数**

把当前 `apply_event` 中 `BEGIN IMMEDIATE` 之后的校验、幂等、revision 更新和事件插入移入 `_apply_event_in_transaction`。`apply_event` 只负责 `with conn: BEGIN IMMEDIATE` 和调用内部函数。

- [ ] **Step 4: 实现 batch**

`apply_events_batch` 在一个 `BEGIN IMMEDIATE` 中顺序调用内部函数；任一结果 `ok=false` 时抛出 `BatchEventError` 触发整批回滚。API 层捕获并返回 HTTP 409/422，不留下部分事件。

- [ ] **Step 5: 增加 API 测试**

验证两个事件成功时 revision 增加 2；第二个事件 stale 时数据库事件数不变；不同 `document_id` 返回 422；非有限数字返回 422。

- [ ] **Step 6: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_batch_events.py tests/test_annotation_events_api.py tests/test_annotation_db.py -q --tb=short
```

- [ ] **Step 7: 格式与本地检查点**

对 `db.py`、`annotations.py` 和测试运行 ruff format/check，执行 `git diff --check`。不提交。

---

### Task 4: 图像裁剪资产与像素 bbox

**Files:**
- Modify: `src/rlpe/annotation/image_export.py`
- Test: `tests/test_annotation_image_export.py`

**Interfaces:**
- Consumes: 现有 `finalize_image_plans`、`crop_region_png`、`build_image_zip`。
- Produces:
  - `CroppedRegion(png: bytes, width: int, height: int, pixel_bbox: tuple[float, float, float, float])`
  - `SpecimenImageAsset(plan: SpecimenImagePlan, png_path: Path, width: int, height: int, pixel_bbox: tuple[float, float, float, float])`
  - `crop_region_image(doc, page_no, region) -> CroppedRegion | None`
  - `build_image_assets(state, pdf_path, output_dir: Path, *, author_year=None, source_paper=None) -> tuple[list[SpecimenImageAsset], list[SpecimenImagePlan]]`

- [ ] **Step 1: 写失败测试**

```python
import pymupdf

from rlpe.annotation.image_export import crop_region_image


def test_crop_region_image_returns_pixel_bbox():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    region = {"normalized_bbox": [0.1, 0.2, 0.3, 0.4]}
    image = crop_region_image(doc, 1, region)
    assert image is not None
    assert image.width > 0 and image.height > 0
    x0, y0, x1, y1 = image.pixel_bbox
    assert 0 <= x0 < x1 <= image.width
    assert 0 <= y0 < y1 <= image.height
```

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，`crop_region_image` 不存在。

- [ ] **Step 3: 实现裁剪资产**

在现有 PyMuPDF 裁剪逻辑中保留 pixmap 宽高，并把裁剪矩形转换为 `pixel_bbox`。`crop_region_png` 委托 `crop_region_image` 返回 `png`。

- [ ] **Step 4: 复用资产构建**

`build_image_assets` 把每张 PNG 写入 `output_dir`，返回仅含路径与元数据的资产和完整 `SpecimenImagePlan` 列表；`build_image_zip` 使用临时目录逐张读取 PNG 写入 ZIP，保持现有 ZIP 成员和 manifest 行为不变，避免同时驻留全部 PNG。临时目录优先使用 `RLPE_API_TEST_TMP`/`RLPE_TMP_DIR`；Windows 未配置时默认 `D:\rlpe_out`，不得使用系统 C 盘 Temp；非 Windows 未配置时使用系统临时目录。异常路径必须清理，D 盘默认断言测试仅在 Windows 执行。

- [ ] **Step 5: 运行图像回归**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_image_export.py -q --tb=short
```

- [ ] **Step 6: 格式与本地检查点**

对 `image_export.py` 和测试运行 ruff，执行 `git diff --check`。不提交。

---

### Task 5: package manifest 与统一内容摘要

**Files:**
- Create: `src/rlpe/annotation/package_manifest.py`
- Test: `tests/test_annotation_package_manifest.py`

**Interfaces:**
- Produces:
  - `ARCHIVE_FORMAT_VERSION = 1`
  - `FileEntry(path: str, size: int, sha256: str)`
  - `ImageLocation(filename: str, specimen_id: str, page_no: int, region_id: str, normalized_bbox: tuple[float, ...], pdf_bbox: tuple[float, ...], pixel_bbox: tuple[float, ...])`
  - `PackageManifest(format_version: int, exported_at: str, document_id: str, filename: str, title: str, pdf_sha256: str, page_count: int, revision: int, counts: dict[str, int], files: tuple[FileEntry, ...], content_sha256: str, geometry_schema: dict[str, str], images: tuple[ImageLocation, ...])`
  - `canonical_json(value: Any) -> str`
  - `sha256_bytes(data: bytes) -> str`
  - `content_digest(state_json: str, events_jsonl: str, pdf_sha256: str) -> str`

- [ ] **Step 1: 写失败测试**

```python
from rlpe.annotation.package_manifest import canonical_json, content_digest


def test_canonical_json_is_sorted_and_compact():
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'


def test_content_digest_is_deterministic():
    first = content_digest('{"revision":1}', "e1\n", "a" * 64)
    second = content_digest('{"revision":1}', "e1\n", "a" * 64)
    assert first == second
    assert len(first) == 64
```

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现 manifest 原语**

`canonical_json` 使用 `ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False`；`content_digest` 按设计文档公式计算 SHA-256。

- [ ] **Step 4: 运行测试确认通过**

- [ ] **Step 5: 格式与本地检查点**

运行 ruff format/check 和 `git diff --check`。不提交。

---

### Task 6: 完整 ZIP 导出核心

**Files:**
- Modify: `src/rlpe/annotation/db.py`
- Create: `src/rlpe/annotation/package_export.py`
- Test: `tests/test_annotation_package_export.py`

**Interfaces:**
- Consumes: Task 4 的 `build_image_assets`、Task 5 的 manifest 原语、现有 `export_jsonl/export_csv_bundle/export_xlsx/to_rlpe_records`。
- Produces:
  - `load_events(conn, document_id) -> list[AnnotationEvent]`
  - `build_full_zip(state: AnnotationState, pdf_path: Path, *, metadata: dict[str, Any], events: list[AnnotationEvent], author_year: str, source_paper: str) -> bytes`
  - 测试辅助：`make_valid_package(root: Path, *, revision: int = 1) -> Path`（生成 manifest 自洽的有效 ZIP）

- [ ] **Step 1: 写失败测试**

```python
import io
import json
import zipfile

import pymupdf

from rlpe.annotation.models import AnnotationEvent, AnnotationState
from rlpe.annotation.package_export import build_full_zip


def test_full_zip_contains_authoritative_and_derived_files(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    doc.new_page(width=612, height=792)
    doc.save(pdf_path)
    state = AnnotationState(
        document_id="doc1",
        revision=1,
        specimen_cards={
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "species",
                "figure_label": "FIGURE 4",
                "specimen_number": "1",
            }
        },
        regions={"r1": {"page_id": "p1", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]}},
    )
    event = AnnotationEvent(
        event_id="e1",
        document_id="doc1",
        aggregate_type="region",
        aggregate_id="r1",
        operation="create",
        payload=state.regions["r1"],
        base_revision=0,
        timestamp="2026-12-26T00:00:00Z",
    )
    data = build_full_zip(
        state,
        pdf_path,
        metadata={"document_id": "doc1", "filename": "paper.pdf", "title": "Paper", "page_count": 1},
        events=[event],
        author_year="Author2026",
        source_paper="Paper",
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        assert "Paper/manifest.json" in names
        assert "Paper/data/state.json" in names
        assert "Paper/data/events.jsonl" in names
        assert "Paper/data/annotations.jsonl" in names
        assert "Paper/data/annotations.xlsx" in names
        assert "Paper/source/paper.pdf" in names
        manifest = json.loads(archive.read("Paper/manifest.json"))
        assert manifest["revision"] == 1
        assert manifest["counts"]["specimen_cards"] == 1
        assert manifest["images"][0]["page_no"] == 1
        assert len(manifest["images"][0]["pixel_bbox"]) == 4
```

测试文件还必须真实定义下面的 helper，供 Task 9 复用：

```python
from pathlib import Path


def make_valid_package(root: Path, *, revision: int = 1) -> Path:
    assert revision in {1, 2}
    root.mkdir(parents=True, exist_ok=True)
    pdf_path = root / "paper.pdf"
    doc = pymupdf.open()
    doc.new_page(width=612, height=792)
    doc.save(pdf_path)
    state = AnnotationState(
        document_id="doc1",
        revision=revision,
        specimen_cards={
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "species",
                "figure_label": "FIGURE 4",
                "specimen_number": "1",
            }
        },
        regions={"r1": {"page_id": "p1", "normalized_bbox": [0.1, 0.1, 0.2, 0.2]}},
    )
    events = [
        AnnotationEvent(
            event_id="e1",
            document_id="doc1",
            aggregate_type="region",
            aggregate_id="r1",
            operation="create",
            payload=state.regions["r1"],
            base_revision=0,
            timestamp="2026-12-26T00:00:00Z",
        )
    ]
    if revision == 2:
        state.regions["r2"] = {"page_id": "p1", "normalized_bbox": [0.3, 0.3, 0.4, 0.4]}
        events.append(
            AnnotationEvent(
                event_id="e2",
                document_id="doc1",
                aggregate_type="region",
                aggregate_id="r2",
                operation="create",
                payload=state.regions["r2"],
                base_revision=1,
                timestamp="2026-12-26T00:00:01Z",
            )
        )
    data = build_full_zip(
        state,
        pdf_path,
        metadata={"document_id": "doc1", "filename": "paper.pdf", "title": "Paper", "page_count": 1},
        events=events,
        author_year="Author2026",
        source_paper="Paper",
    )
    zip_path = root / "package.zip"
    zip_path.write_bytes(data)
    return zip_path
```

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，`package_export` 不存在。

- [ ] **Step 3: 实现事件读取**

在 `db.py` 新增 `load_events`，按 `annotation_events.id` 升序返回 `AnnotationEvent`。

- [ ] **Step 4: 实现完整 ZIP**

ZIP 根目录和 `source/` 下的 PDF arcname 必须从已校验的 `metadata["filename"]` basename 派生，`pdf_path` 仅用于读取内容。派生 root 必须非空且不等于 `.`/`..`，不得包含路径分隔符；`...pdf`、`..pdf` 等不安全名称直接抛出 `ValueError`，不得生成路径穿越成员。按设计文档目录写入 `manifest.json`、`manifest.csv`、`state.json`、`events.jsonl`、现有 JSONL/RLPE JSONL/CSV/XLSX/validation、原 PDF 和 PNG。`state_json = canonical_json(state_document.model_dump())`，ZIP 中写入同一份字节；`content_digest` 必须对实际写出的 `state_json`、`events_jsonl` 和 PDF SHA-256 计算。图像先写入 `TemporaryDirectory`：优先 `RLPE_API_TEST_TMP`/`RLPE_TMP_DIR`，Windows 默认 `D:\rlpe_out`，非 Windows 使用系统临时目录；再逐张流入 ZIP。

- [ ] **Step 5: 实现图像元数据**

对每个 `SpecimenImageAsset` 从 `png_path` 逐张读取 PNG；`normalized_bbox`/`pdf_bbox` 必须从实际 `resolve_region_clip` 结果计算，不能复制原始 region 字段；数值转换需安全处理非有限数和巨大整数溢出。所有文件记录 SHA-256。测试从 ZIP 读回 `state.json` 与 `events.jsonl`，用同一公式直接复算 `content_sha256` 并断言等于 manifest；补 PDF bbox 越界回退和巨大整数不崩溃测试。

- [ ] **Step 6: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_package_export.py tests/test_annotation_export.py tests/test_annotation_image_export.py -q --tb=short
```

- [ ] **Step 7: 格式与本地检查点**

对改动文件运行 ruff，执行 `git diff --check`。不提交。

---

### Task 7: 完整 ZIP 导出 API 与 OpenAPI 快照

**Files:**
- Modify: `src/rlpe/api/routers/annotation_exports.py`
- Modify: `src/rlpe/annotation/documents.py`
- Modify: `tests/test_annotation_export_api.py`
- Modify: `docs/api/openapi-1.1.0.json`

**Interfaces:**
- Produces:
  - `get_document_record(document_id: str) -> dict[str, Any]`（返回全部文档列，不改变现有 `get_document_metadata` 契约）
  - `GET /annotations/export?document_id=...&format=full`

- [ ] **Step 1: 写失败 API 测试**

扩展现有导出测试：请求 `format=full` 时断言 HTTP 200、`Content-Type: application/zip`、`Content-Disposition` 文件名为原 PDF stem 加 `.zip`，ZIP 含 `manifest.json` 和 `source/*.pdf`。

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，当前 format enum 拒绝 `full`。

- [ ] **Step 3: 实现 API**

把 `full` 加入 `_EXPORT_FORMATS` 和 Query enum；加载 state、document record、events、PDF，调用 `build_full_zip`；捕获不安全文件名等 `ValueError` 并返回 HTTP 400。错误文案更新为 `format must be one of: jsonl, csv, xlsx, images, full`。

- [ ] **Step 4: 更新 OpenAPI 快照**

```powershell
conda run -n dev python scripts/ops/gen_openapi.py
```

- [ ] **Step 5: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_export_api.py tests/test_architecture_refactor.py -q --tb=short
```

- [ ] **Step 6: 格式与本地检查点**

对 Python 改动运行 ruff，执行 `git diff --check`。不提交。

---

### Task 8: ZIP 安全校验与包解析

**Files:**
- Create: `src/rlpe/annotation/package_validation.py`
- Test: `tests/test_annotation_package_validation.py`

**Interfaces:**
- Consumes: Task 5 manifest 原语、Task 6 `load_events` 的序列化格式。
- Produces:
  - `PackageValidationError(code: str, detail: str)`
  - `ValidatedPackage(root: Path, manifest: dict[str, Any], state: AnnotationState, document: dict[str, Any], events: list[AnnotationEvent], pdf_path: Path, content_sha256: str)`
  - `validate_package(zip_path: Path, extract_dir: Path) -> ValidatedPackage`

- [ ] **Step 1: 写失败测试**

```python
import io
import zipfile

import pytest

from rlpe.annotation.package_validation import PackageValidationError, validate_package


def test_rejects_path_traversal(tmp_path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("../escape.txt", "bad")
    with pytest.raises(PackageValidationError) as exc:
        validate_package(zip_path, tmp_path / "out")
    assert exc.value.code == "unsafe_member_path"


def test_rejects_hash_mismatch(tmp_path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("package/manifest.json", "{}")
        archive.writestr("package/data/state.json", "{}")
    with pytest.raises(PackageValidationError):
        validate_package(zip_path, tmp_path / "out")
```

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现安全解压**

拒绝绝对路径、盘符、`..`、符号链接、加密成员、重复成员；限制压缩包 2 GiB、解压后 8 GiB、20,000 个文件。

- [ ] **Step 4: 实现完整校验**

依次校验 manifest 版本、必需文件、ZIP 根目录与源 PDF basename、逐文件 SHA-256、PDF 可读性/页数、state 对象计数、事件链、图像存在性，以及四类 bbox 与实际 PDF 裁剪几何的一致性。

- [ ] **Step 5: 增加边界测试**

覆盖缺失文件、无效 PDF、stale event chain、pixel bbox 越界、manifest revision 与 state 不一致。

- [ ] **Step 6: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_package_validation.py -q --tb=short
```

- [ ] **Step 7: 格式与本地检查点**

运行 ruff 和 `git diff --check`。不提交。

---

### Task 9: ZIP 回导事务与 API

**Files:**
- Create: `src/rlpe/annotation/package_import.py`
- Modify: `src/rlpe/annotation/documents.py`
- Modify: `src/rlpe/api/routers/annotations.py`
- Test: `tests/test_annotation_package_import.py`

**Interfaces:**
- Consumes: Task 8 `ValidatedPackage`、Task 3 `_apply_event_in_transaction`、Task 5 `content_digest`。
- Produces:
  - `ImportReport(status: Literal["imported", "skipped", "rejected"], document_id: str, revision: int, counts: dict[str, int], detail: str | None = None)`
  - `validate_pdf_path(path: Path) -> int`（`documents.py` 公开 helper）
  - `import_package(package: ValidatedPackage, db_path: Path, documents_dir: Path) -> ImportReport`
  - `POST /annotations/import`

- [ ] **Step 1: 写失败测试**

```python
from rlpe.annotation.package_import import import_package


def test_import_new_package_then_skip_identical(tmp_path):
    from tests.test_annotation_package_export import make_valid_package
    from rlpe.annotation.package_validation import validate_package

    zip_path = make_valid_package(tmp_path / "package")
    package = validate_package(zip_path, tmp_path / "unpacked")
    first = import_package(package, tmp_path / "annotations.db", tmp_path / "documents")
    assert first.status == "imported"
    second = import_package(package, tmp_path / "annotations.db", tmp_path / "documents")
    assert second.status == "skipped"
```

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现冲突判断**

已存在 `document_id` 时，读取现有 state、events、PDF，重新计算 `content_sha256`；一致返回 `skipped`，不一致返回 `rejected` 且 API 映射为 HTTP 409。

- [ ] **Step 4: 实现事务回导**

新文档使用一个 `BEGIN IMMEDIATE`：插入 revision 0 文档行，顺序回放事件，验证最终 revision 和 state 完全一致。事件 ID 与其他文档冲突时整包拒绝。

- [ ] **Step 5: 实现 PDF 安装与补偿**

PDF 先写 `.<document_id>.part`，校验后 replace 到 `<document_id>.pdf`；数据库提交失败时删除已安装 PDF，临时文件始终清理。

- [ ] **Step 6: 实现 API**

`POST /annotations/import` 接收 multipart `file`，写入 D 盘临时目录，调用校验与回导，返回 `ImportReport`。

- [ ] **Step 7: 增加冲突与回滚测试**

新增有效冲突测试：同一 `document_id` 分别生成 revision 1 和 revision 2 的两个 manifest 自洽 ZIP；导入 revision 1 后回导 revision 2，断言 `rejected` 且数据库 revision、事件数和 PDF 哈希不变。再覆盖事件 ID 冲突、PDF 安装失败、数据库提交失败和损坏包；断言无部分文档、无部分事件、无残留 PDF。

- [ ] **Step 8: 运行测试确认通过**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_package_import.py tests/test_annotation_package_validation.py tests/test_annotation_documents_api.py -q --tb=short
```

- [ ] **Step 9: 格式与本地检查点**

运行 ruff 和 `git diff --check`。不提交。

---

### Task 10: 表格批标事件计划逻辑

**Files:**
- Create: `web/js/annotation/table-batch.js`
- Test: `tests/e2e/table-batch.node.test.mjs`

**Interfaces:**
- Produces:
  - `tableCellKey({ specimenId, table, row, column }) -> string`
  - `deterministicTableIds(key) -> Promise<{ regionId: string, evidenceId: string }>`
  - `buildCellEventPlan({ documentId, baseRevision, specimenId, table, row, matchKey, column, value, pageNo, bbox, legend }) -> Promise<{ events: Array<object>, key: string }>`
  - `buildRowEventPlan({ documentId, baseRevision, specimenId, table, row, matchKey, columns, pageNo, bboxes, legend }) -> Promise<{ events: Array<object>, keys: string[] }>`
  - `filterNewPlans(plans, existingEvidence) -> { fresh: Array<object>, skipped: string[], conflicts: string[] }`

- [ ] **Step 1: 写失败测试**

```javascript
import test from "node:test";
import assert from "node:assert/strict";
import { buildCellEventPlan, deterministicTableIds } from "../../web/js/annotation/table-batch.js";

test("cell plan creates region then evidence with deterministic ids", async () => {
  const plan = await buildCellEventPlan({
    documentId: "doc1",
    baseRevision: 7,
    specimenId: "s1",
    table: "TABLE 1",
    row: "Capnuchosphaera colemani",
    matchKey: "capnuchosphaera colemani",
    column: "1",
    value: "R",
    pageNo: 4,
    bbox: [0.2, 0.4, 0.3, 0.5],
    legend: "R, rare (1-2)"
  });
  assert.equal(plan.events.length, 2);
  assert.equal(plan.events[0].aggregate_type, "region");
  assert.equal(plan.events[1].aggregate_type, "evidence");
  assert.deepEqual(plan.events[1].payload.value_json, {
    table: "TABLE 1",
    row: "Capnuchosphaera colemani",
    match_key: "capnuchosphaera colemani",
    column: "1",
    value: "R",
    page_no: 4,
    legend: "R, rare (1-2)"
  });
  const ids = await deterministicTableIds(plan.key);
  assert.equal(ids.regionId, plan.events[0].aggregate_id);
});
```

- [ ] **Step 2: 运行测试确认失败**

```powershell
node --test tests/e2e/table-batch.node.test.mjs
```

Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现事件计划**

区域事件保存 `page_id/normalized_bbox/pdf_bbox/viewport_bbox/rotation`；证据事件固定 `source_kind="chart"`、`chart_type="table"`、`data_type="table_cell"`。ID 由自然键经 `crypto.subtle.digest("SHA-256", new TextEncoder().encode(key))` 计算后取前 16 位，前缀分别为 `r_tbl_` 和 `e_tbl_`；相关函数为 async。

- [ ] **Step 4: 实现整行与去重**

`buildRowEventPlan` 只接受非空列；`filterNewPlans` 对相同自然键跳过，值不同进入 conflicts。

- [ ] **Step 5: 运行测试确认通过**

- [ ] **Step 6: 本地检查点**

运行 Node 测试和 `git diff --check`。不提交。

---

### Task 11: 右侧表格批标面板 UI

**Files:**
- Create: `web/js/annotation/table-annotation-panel.js`
- Modify: `web/js/annotation/app.js`
- Modify: `web/annotation.html`
- Modify: `web/css/annotation.css`
- Test: `tests/e2e/annotation-table-batch.spec.js`

**Interfaces:**
- Consumes: Task 10 事件计划、`GET /annotations/documents/{document_id}/tables`、`POST /annotations/events/batch`。
- Produces: `#table-annotation-panel`、`#table-annotation-button`、`sendPrebuiltAnnotationBatch(events: Array<object>) -> Promise<void>`、`TableDefinitionsResponse(tables: list[dict], matches: dict[str, list[str]], pending: list[str])`。

- [ ] **Step 1: 写失败 E2E**

新增 Playwright 测试：导入 PDF、创建一张卡、打开表格面板、选择 TABLE 1/卡片/行/列/值、点击保存；通过 GET 状态断言新增 1 个 region 和 1 条 table evidence，卡片数不变。

- [ ] **Step 2: 运行测试确认失败**

```powershell
Set-Location tests/e2e
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-table-batch.spec.js --workers=1 --reporter=line
```

Expected: FAIL，面板不存在。

- [ ] **Step 3: 实现表格定义 API**

新增 `annotation_tables.py` 路由，返回四个表定义、`match_table_rows` 候选和 `pending` 近名/未匹配行；在 `app.py` 注册。

- [ ] **Step 4: 实现面板**

面板包含表选择、页码、卡片搜索、行/列/值、图例、预览和保存按钮。未选择卡片时保存禁用；绝不调用会自动建卡的 `handleEvidenceSave`。

- [ ] **Step 5: 接入 app.js**

实例化面板；保存时调用 `runExclusive` 和 `sendPrebuiltAnnotationEvent` 的 batch 版本；刷新时更新已保存计数；预览复用 `annotationCanvas.highlightEvidence({ region })`。

- [ ] **Step 6: 增加整行 E2E**

TABLE 4 选择一行后点击“应用整行 x”，断言每个非空列产生 1 个 region 和 1 条 evidence，空白列不产生事件。

- [ ] **Step 7: 运行测试确认通过**

同时运行相邻回归：

```powershell
node --test tests/e2e/figure-delete.node.test.mjs tests/e2e/specimen-copy.node.test.mjs tests/e2e/local-state.node.test.mjs tests/e2e/table-batch.node.test.mjs
Set-Location tests/e2e
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-table-batch.spec.js annotation-evidence.spec.js --workers=1 --reporter=line
```

- [ ] **Step 8: 本地检查点**

执行 `git diff --check`。不提交。

---

### Task 12: ZIP 导入与完整导出 UI

**Files:**
- Create: `web/js/annotation/zip-import.js`
- Modify: `web/js/annotation/app.js`
- Modify: `web/js/annotation/export-panel.js`
- Modify: `web/annotation.html`
- Modify: `web/css/annotation.css`
- Test: `tests/e2e/annotation-zip-roundtrip.spec.js`

**Interfaces:**
- Consumes: `POST /annotations/import`、`GET /annotations/export?format=full`。
- Produces: `#zip-input`、`#zip-import-button`、完整 ZIP 导出选项、`importAnnotatedZip(file: File, { onProgress }) -> Promise<ImportReport>`。

- [ ] **Step 1: 写失败 E2E**

测试通过真实 UI 上传完整 ZIP，断言显示 `imported` 并打开文档；再次上传同一 ZIP 断言 `skipped`；导出面板存在“完整标注 ZIP（含 PDF）”。

- [ ] **Step 2: 运行测试确认失败**

Expected: FAIL，ZIP 控件和 full 选项不存在。

- [ ] **Step 3: 抽取公共打开文档逻辑**

把 `importDocument` 中上传成功后 `viewer.load → currentDocument → saveSessionDocument → loadAnnotationState → renderPage` 抽为 `openDocument(documentId)`。

- [ ] **Step 4: 实现 ZIP 导入 UI**

`zip-import.js` 只负责 File、FormData、进度和报告；上传字段名为 `file`。失败时保留当前文档并显示错误。

- [ ] **Step 5: 实现完整导出选项**

在 `EXPORT_OPTIONS` 增加 `{ format: "full", label: "完整标注 ZIP（含 PDF）", ... }`；继续复用 `beforeExport`、validation 和 Blob 下载门禁。

- [ ] **Step 6: 运行测试确认通过**

```powershell
Set-Location tests/e2e
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-zip-roundtrip.spec.js annotation-collaboration-offline-export.spec.js --workers=1 --reporter=line
```

- [ ] **Step 7: 本地检查点**

执行 `git diff --check`。不提交。

---

### Task 13: 真实数据备份与 TABLE 1–4/正文补标注

**Files:**
- Modify: 实时 SQLite 数据库（仅经 UI）
- Verify: `D:\rlpe_out\full-paper-annotation-audit.json`

**Interfaces:**
- Consumes: Task 0 备份、Task 11 面板、现有文本证据 UI。
- Produces: 71 张卡的完整表格与正文证据。

- [ ] **Step 1: 再次备份并重启服务**

运行 Task 0 备份命令；确认归档有效。用仓库代码启动 `127.0.0.1:8765`，`RLPE_API_TEST_TMP=D:\rlpe_out\annotation-live-work`，`reload=False`。

- [ ] **Step 2: 逐行视觉读取 TABLE 1–4**

打开右侧内置浏览器真实 UI。对每个现有卡片：选择对应表、行、列和非空值；保存前核对 PDF 页面与高亮 bbox。禁止脚本自动裁决丰度或范围值。

- [ ] **Step 3: 标注正文**

使用现有文本工具，为产地、层位、首现和范围信息创建文本锚点与证据；只关联到对应现有卡片。

- [ ] **Step 4: 处理待复核项**

同名、近名、限定信息冲突或原文矛盾（例如 FIGURE 9 图注与正文 assemblage 表述不一致）进入待复核，不自动挂卡。

- [ ] **Step 5: 验证真实状态**

断言：卡片仍为 71；FIGURE 3/7 无数据；所有非空且唯一匹配单元格有证据；空白无证据；validation issues 为 0；`integrity_check=ok`。

- [ ] **Step 6: 保存审计报告**

将卡片 ID、表号、行、列、值、页码、bbox 和保存结果写入 `D:\rlpe_out\full-paper-annotation-audit.json`，便于逐项复核。

不提交、不推送。

---

### Task 14: 真实完整 ZIP 往返与最终回归

**Files:**
- Verify: `D:\rlpe_out\package-roundtrip-20261226\`
- Modify: `docs/api/openapi-1.1.0.json`（若路由有最后变化）

**Interfaces:**
- Consumes: Task 13 真实数据、Task 6–9 后端、Task 12 UI。
- Produces: 往返验证报告与最终测试结果。

- [ ] **Step 1: 通过 UI 导出完整 ZIP**

确认 ZIP 名为原 PDF stem；检查 `manifest.json`、`state.json`、`events.jsonl`、原 PDF、JSONL、CSV、Excel、PNG 均存在。

- [ ] **Step 2: 启动空库临时服务**

使用 `RLPE_API_TEST_TMP=D:\rlpe_out\package-roundtrip-20261226\empty` 和端口 8767 启动第二份服务。

- [ ] **Step 3: 通过 UI 回导**

在内置浏览器打开临时服务，上传完整 ZIP；断言 `imported`，文档 ID、revision、对象计数与源一致。

- [ ] **Step 4: 重复回导**

再次上传同一 ZIP；断言 `skipped`，数据库 revision、事件数和文件哈希不变。

- [ ] **Step 5: 有效冲突包回导**

保留临时服务 A 及其数据库不变。另建临时服务 B（或 A 的临时 DB/PDF 副本），通过 UI 新增一条无害标注，使 revision 变化，再从 B 通过 UI 导出一个 manifest 自洽但内容不同的完整 ZIP。把 B 的 ZIP 通过 UI 上传到 A；断言 API 返回 409、UI 显示冲突，且 A 的数据库 revision、事件数和 PDF 哈希均不变。

- [ ] **Step 6: 损坏包拒绝**

复制原 ZIP，修改一个权威文件但不更新 manifest；通过 UI 上传；断言整包拒绝且临时库无部分数据。

- [ ] **Step 7: 运行最终回归**

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
conda run -n dev pytest tests/test_annotation_db.py tests/test_annotation_events_api.py tests/test_annotation_documents_api.py tests/test_annotation_export.py tests/test_annotation_export_api.py tests/test_annotation_image_export.py tests/test_annotation_validation.py tests/test_annotation_table_definitions.py tests/test_annotation_table_definitions_data.py tests/test_annotation_batch_events.py tests/test_annotation_package_manifest.py tests/test_annotation_package_export.py tests/test_annotation_package_validation.py tests/test_annotation_package_import.py tests/test_annotation_tables_api.py -q --tb=short
node --test tests/e2e/figure-delete.node.test.mjs tests/e2e/specimen-copy.node.test.mjs tests/e2e/local-state.node.test.mjs tests/e2e/table-batch.node.test.mjs
Set-Location tests/e2e
$env:RLPE_E2E_PORT='8766'
npx --no-install playwright test annotation-table-batch.spec.js annotation-zip-roundtrip.spec.js annotation-evidence.spec.js annotation-collaboration-offline-export.spec.js --workers=1 --reporter=line
```

- [ ] **Step 8: 静态检查**

对所有改动 Python 文件运行 `ruff check` 和 `ruff format --check`；运行 `git diff --check`；确认没有提交、推送或 Release。

- [ ] **Step 9: 交付**

汇报：71 张卡最终计数、新增证据/区域/锚点数、ZIP 往返结果、测试结果、未解决待复核项。
