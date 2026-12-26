# RLPE 人工标注 Web 界面实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 RLPE 现有 FastAPI + 原生 Web 中增加一个纯单人、以标本卡为中心的人工标注工作台，支持 PDF 导入、图像/文本/图表拉框标注、共享地质数据批量同步、实时保存和结构化导出。

**Architecture:** 前端使用 PDF.js + Konva + 原生 ES modules，不引入 React 构建链；后端新增 `rlpe.annotation` 包和 `/annotations` 路由，SQLite 事件日志作为独立标注库，IndexedDB 作为浏览器草稿。RLPE 只通过导出适配器读取标注结果，不反向覆盖。

**Tech Stack:** Python 3.11、FastAPI、Pydantic、SQLite、PyMuPDF、pytest、httpx、PDF.js、Konva、IndexedDB、xlsxwriter、Playwright（仅端到端测试）。

## Global Constraints

- 第一版不含复核、A/B 双标、标注者切换、账号、多人协作、AI 预填或自动图表数字化。
- 不直接写回 RLPE 的 `matches.jsonl` 或 `corrections.jsonl`；只提供导出适配器。
- 图像和图表证据以矩形框为主；坐标存 normalized 0–1，同时保留 PDF points 和页面旋转信息。
- 共享地质数据默认使用链接；复制和解除共享必须显式操作。
- 每次 UI 修改立即写 IndexedDB，800ms 防抖后同步 SQLite。
- `image_verified=true` 仅在用户明确勾选时输出。
- 运行 Python 命令使用 `conda run -n dev`。
- 不提交 git，除非用户明确要求提交。
- 新增 Python 代码遵守 `pyproject.toml` 的 Ruff 规则和 100 行宽。

---

### Task 1: 标注存储核心与事件重放

**Files:**
- Create: `src/rlpe/annotation/__init__.py`
- Create: `src/rlpe/annotation/models.py`
- Create: `src/rlpe/annotation/db.py`
- Test: `tests/test_annotation_db.py`

**Interfaces:**
- Consumes: 无。
- Produces:
  - `AnnotationEvent(BaseModel)`：`event_id, document_id, aggregate_type, aggregate_id, operation, payload, base_revision, timestamp`
  - `open_db(path: Path) -> sqlite3.Connection`
  - `apply_event(conn, event: AnnotationEvent, expected_revision: int) -> ApplyResult`
  - `load_state(conn, document_id: str) -> AnnotationState`
  - `ApplyResult(BaseModel)`：`ok, revision, aggregate_id, error`
  - `Region(BaseModel)`：`id, page_id, geometry_type, geometry_json, normalized_bbox, pdf_bbox`
  - `ValidationIssue(BaseModel)`：`code, message, aggregate_id, field`
  - `AnnotationState(BaseModel)`：`document_id, revision, specimen_cards: dict[str, dict], evidence: dict[str, dict], geo_contexts: dict[str, dict], regions: dict[str, dict], text_anchors: dict[str, dict]`

- [ ] **Step 1: 写失败测试**

```python
from pathlib import Path
from rlpe.annotation.db import apply_event, load_state, open_db
from rlpe.annotation.models import AnnotationEvent


def test_apply_event_and_replay(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    event = AnnotationEvent(
        event_id="e1",
        document_id="doc1",
        aggregate_type="specimen_card",
        aggregate_id="s1",
        operation="create",
        payload={"page_id": "p1", "region_id": "r1", "rank": "species"},
        base_revision=0,
        timestamp="2026-12-24T10:00:00Z",
    )
    result = apply_event(conn, event, expected_revision=0)
    assert result.ok
    assert result.revision == 1
    state = load_state(conn, "doc1")
    assert state.specimen_cards["s1"]["rank"] == "species"


def test_stale_revision_is_rejected(tmp_path: Path):
    conn = open_db(tmp_path / "annotations.db")
    event = AnnotationEvent(
        event_id="e1", document_id="doc1", aggregate_type="specimen_card",
        aggregate_id="s1", operation="create", payload={"rank": "species"},
        base_revision=0, timestamp="2026-12-24T10:00:00Z",
    )
    assert apply_event(conn, event, 0).ok
    stale = event.model_copy(update={"event_id": "e2", "base_revision": 0})
    result = apply_event(conn, stale, 0)
    assert not result.ok
    assert result.error == "stale_revision"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
conda run -n dev pytest tests/test_annotation_db.py -v
```

Expected: FAIL，模块或函数不存在。

- [ ] **Step 3: 实现 SQLite schema 和事件重放**

```python
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS annotation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    document_id TEXT NOT NULL,
    aggregate_type TEXT NOT NULL,
    aggregate_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    base_revision INTEGER NOT NULL,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_document
    ON annotation_events(document_id, id);
"""
```

实现 `apply_event`：在事务中检查 document revision，追加事件，revision 加一；冲突时返回 `stale_revision`。`load_state` 按事件顺序重放 create/update/delete。

- [ ] **Step 4: 运行测试确认通过**

```bash
conda run -n dev pytest tests/test_annotation_db.py -v
```

Expected: PASS。

- [ ] **Step 5: 静态检查**

```bash
conda run -n dev ruff check src/rlpe/annotation tests/test_annotation_db.py
```

Expected: 无错误。

---

### Task 2: PDF 文档上传与页面文本/OCR 服务

**Files:**
- Create: `src/rlpe/annotation/documents.py`
- Create: `src/rlpe/api/routers/annotations.py`
- Modify: `src/rlpe/api/app.py`（注册 annotations.router）
- Test: `tests/test_annotation_documents_api.py`

**Interfaces:**
- Consumes: Task 1 的 `open_db`。
- Produces:
  - `POST /annotations/documents`：multipart PDF，仅存储，不创建 RLPE job。
  - `GET /annotations/documents/{document_id}/pages/{page_no}`：返回页面 PNG、尺寸、旋转、文本 span 和 OCR span。
  - `GET /annotations/documents/{document_id}/file`：流式返回原始 PDF，供 PDF.js 加载。
  - `PagePayload(BaseModel)`：`document_id, page_no, width, height, rotation, image_url, text_spans, ocr_spans`

- [ ] **Step 1: 写失败测试**

```python
def test_upload_pdf_does_not_create_job(client):
    pdf = Path("data/pdfs/feng2007.pdf")
    response = client.post("/annotations/documents", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    assert response.status_code == 200
    assert response.json()["document_id"]
    assert client.get("/jobs").json() == []


def test_invalid_pdf_returns_400(client, tmp_path):
    pdf = tmp_path / "invalid.pdf"
    pdf.write_bytes(b"%PDF-1.4\nminimal")
    response = client.post("/annotations/documents", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    assert response.status_code == 400
```

测试需使用仓库现有的有效 PDF fixture；无效 PDF 返回 400，不写入数据库。

- [ ] **Step 2: 运行测试确认失败**

```bash
conda run -n dev pytest tests/test_annotation_documents_api.py -v
```

- [ ] **Step 3: 实现上传与页面服务**

```python
@router.post("/annotations/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "only PDF is supported")
    document_id = await store_pdf_without_pipeline(file)
    return {"document_id": document_id}


@router.get("/annotations/documents/{document_id}/pages/{page_no}")
def get_page(document_id: str, page_no: int):
    return render_page_payload(document_id, page_no)


@router.get("/annotations/documents/{document_id}/file")
def get_document_file(document_id: str):
    return FileResponse(get_document_pdf_path(document_id), media_type="application/pdf")
```

`render_page_payload` 使用 PyMuPDF 输出 PNG data URL、page rect、rotation、词级 text span；扫描页调用现有 OCR backend 输出 OCR span，并标记 `text_layer_status="ocr"`。

- [ ] **Step 4: 运行测试确认通过**

```bash
conda run -n dev pytest tests/test_annotation_documents_api.py -v
```

- [ ] **Step 5: 验证上传不触发 pipeline**

```bash
conda run -n dev pytest tests/test_annotation_documents_api.py -v -k 'not invalid'
```

Expected: `/jobs` 保持为空，标注 PDF 只出现在标注库中。

---

### Task 3: 标注状态与事件 API

**Files:**
- Modify: `src/rlpe/api/routers/annotations.py`
- Test: `tests/test_annotation_events_api.py`

**Interfaces:**
- Consumes: Task 1 的 `apply_event`、`load_state`。
- Produces:
  - `GET /annotations/documents/{document_id}`：返回完整 AnnotationState。
  - `POST /annotations/events`：接受 AnnotationEvent，返回 ApplyResult。
  - `AnnotationEventIn(BaseModel)` 与 Task 1 模型一致。

- [ ] **Step 1: 写失败测试**

```python
def test_create_specimen_event(client, document_id):
    event = {
        "event_id": "e1", "document_id": document_id,
        "aggregate_type": "specimen_card", "aggregate_id": "s1",
        "operation": "create", "base_revision": 0,
        "payload": {"page_id": "p1", "region_id": "r1", "rank": "species"},
        "timestamp": "2026-12-24T10:00:00Z",
    }
    response = client.post("/annotations/events", json=event)
    assert response.json()["ok"]
    state = client.get(f"/annotations/documents/{document_id}").json()
    assert state["specimen_cards"]["s1"]["rank"] == "species"


def test_event_rejects_stale_revision(client, document_id):
    payload = {
        "event_id": "e1", "document_id": document_id,
        "aggregate_type": "specimen_card", "aggregate_id": "s1",
        "operation": "create", "base_revision": 0,
        "payload": {"rank": "species"}, "timestamp": "2026-12-24T10:00:00Z",
    }
    assert client.post("/annotations/events", json=payload).json()["ok"]
    payload["event_id"] = "e2"
    assert client.post("/annotations/events", json=payload).json()["error"] == "stale_revision"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
conda run -n dev pytest tests/test_annotation_events_api.py -v
```

- [ ] **Step 3: 实现 API**

```python
@router.post("/annotations/events")
def append_event(event: AnnotationEventIn):
    with open_db(get_db_path()) as conn:
        result = apply_event(conn, event, event.base_revision)
    return result


@router.get("/annotations/documents/{document_id}")
def get_document(document_id: str):
    with open_db(get_db_path()) as conn:
        return load_state(conn, document_id)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
conda run -n dev pytest tests/test_annotation_events_api.py -v
```

- [ ] **Step 5: 验证幂等 event_id**

重复发送同一 `event_id` 返回已有结果，不重复追加事件。

---

### Task 4: JSONL/CSV/Excel 导出与 RLPE 适配器

**Files:**
- Create: `src/rlpe/annotation/export.py`
- Create: `src/rlpe/annotation/rlpe_adapter.py`
- Test: `tests/test_annotation_export.py`

**Interfaces:**
- Consumes: Task 1 的 `AnnotationState`。
- Produces:
  - `export_jsonl(state: AnnotationState) -> str`
  - `export_csv_bundle(state: AnnotationState) -> dict[str, str]`
  - `export_xlsx(state: AnnotationState) -> bytes`
  - `to_rlpe_records(state: AnnotationState) -> list[dict]`

- [ ] **Step 1: 写失败测试**

```python
def test_jsonl_contains_evidence_and_context(state):
    text = export_jsonl(state)
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[0]["specimen_id"] == "s1"
    assert rows[0]["evidence"][0]["data_type"] == "age_range"
    assert rows[0]["geo_context"]["sample"] == "S7"


def test_rlpe_adapter_does_not_invent_image_verified(state):
    records = to_rlpe_records(state)
    assert records[0]["image_verified"] is False
    state.specimen_cards["s1"]["image_verified"] = True
    assert to_rlpe_records(state)[0]["image_verified"] is True
```

- [ ] **Step 2: 运行测试确认失败**

```bash
conda run -n dev pytest tests/test_annotation_export.py -v
```

- [ ] **Step 3: 实现导出**

JSONL 一行一张标本卡；CSV bundle 包含 `specimens.csv`、`evidence.csv`、`geo_contexts.csv`；Excel 使用 xlsxwriter 生成三个 sheet，并禁用自动公式转换以保留文本原值。RLPE 适配器映射 `paper_id/figure_id/panel_id/species/label/bbox/image_verified/source_page`，不写回任何文件；bbox 仅接受显式整数图像像素角点，否则为 null，原始 region 坐标保留在 metadata。

- [ ] **Step 4: 运行测试确认通过**

```bash
conda run -n dev pytest tests/test_annotation_export.py -v
```

- [ ] **Step 5: 人工抽查导出一行**

确认 Evidence 能回到 page、region 和 data_type，GeoContext 只出现一次且被正确引用。

---

### Task 5: 前端四栏骨架与 PDF 查看器

**Files:**
- Create: `web/annotation.html`
- Create: `web/css/annotation.css`
- Create: `web/js/annotation/pdf-viewer.js`
- Create: `web/js/annotation/app.js`
- Create: `web/vendor/pdfjs/pdf.min.mjs`
- Create: `web/vendor/pdfjs/pdf.worker.min.mjs`
- Create: `web/vendor/konva.min.js`
- Create: `web/vendor/README.md`

**Interfaces:**
- Consumes: Task 2 页面 API。
- Produces:
  - `PDFViewer.load(documentId: string): Promise<void>`
  - `PDFViewer.renderPage(pageNo: number): Promise<void>`
  - `PDFViewer.on(name: string, callback: Function): void`
  - `PDFViewer.setTool(tool: string): void`

- [ ] **Step 1: 创建四栏静态骨架**

`annotation.html` 包含：左栏文档树、中栏 PDF canvas、右栏标本检查器、底部证据面板、顶部工具栏、自动保存状态栏。所有资源走本地 `/web/vendor`，不使用 CDN。

- [ ] **Step 2: Vendor PDF.js 与 Konva**

下载官方发行包到 `web/vendor/`，在 `web/vendor/README.md` 记录来源 URL、版本和 SHA256。PDF worker 通过 `GlobalWorkerOptions.workerSrc` 指向本地文件。

- [ ] **Step 3: 实现 PDFViewer**

```javascript
export class PDFViewer {
  constructor(container, overlayContainer) {
    this.container = container;
    this.overlayContainer = overlayContainer;
    this.handlers = new Map();
  }
  on(name, callback) {
    this.handlers.set(name, [...(this.handlers.get(name) || []), callback]);
  }
  emit(name, payload) {
    for (const callback of this.handlers.get(name) || []) callback(payload);
  }
  async load(documentId) {
    this.documentId = documentId;
    this.pdf = await pdfjs.getDocument(`/annotations/documents/${documentId}/file`).promise;
  }
  async renderPage(pageNo) {
    const page = await this.pdf.getPage(pageNo);
    const viewport = page.getViewport({ scale: 1.5 });
    const canvas = document.createElement("canvas");
    canvas.width = viewport.width;
    canvas.height = viewport.height;
    await page.render({ canvasContext: canvas.getContext("2d"), viewport }).promise;
    this.container.replaceChildren(canvas);
    this.emit("page-rendered", { pageNo, viewport });
  }
}
```

- [ ] **Step 4: 浏览器冒烟测试**

启动 API，打开 `/web/annotation.html`，导入现有 `data/pdfs/feng2007.pdf`，确认页面渲染、缩放和文本层可见。

- [ ] **Step 5: 静态检查**

确认 `annotation.html` 不引用 CDN；所有 JS 模块可通过 `/web/js/annotation/` 访问。

---

### Task 6: 框选画布与标本卡

**Files:**
- Create: `web/js/annotation/annotation-canvas.js`
- Create: `web/js/annotation/specimen-card.js`
- Modify: `web/js/annotation/app.js`
- Test: `tests/e2e/annotation.spec.js`

**Interfaces:**
- Consumes: Task 3 事件 API、Task 5 PDFViewer。
- Produces:
  - `AnnotationCanvas.setTool(tool: string): void`
  - `AnnotationCanvas.onRegion(callback: Function): void`
  - `AnnotationCanvas.renderRegions(regions: Region[]): void`
  - `SpecimenCard.render(card: SpecimenCardData): void`
  - `SpecimenCard.bindEvents(handlers: Object): void`

- [ ] **Step 1: 实现坐标转换**

页面像素坐标转 normalized 0–1，并保存 PDF points：

```javascript
function toNormalized(point, viewport) {
  return {
    x: point.x / viewport.width,
    y: point.y / viewport.height,
  };
}

function toPdfBBox(rect, viewport) {
  return [
    rect.x, viewport.height - rect.y - rect.height,
    rect.x + rect.width, viewport.height - rect.y,
  ];
}
```

- [ ] **Step 2: 实现矩形框选**

Konva Stage 覆盖 PDF canvas；工具为 `rect` 时，pointerdown 记录起点，pointermove 更新矩形，pointerup emit `region`。

- [ ] **Step 3: 创建标本卡事件**

`region` 事件触发后生成 `specimen_card.create` 事件，payload 包含 `page_id, region_id, rank:"indet", image_verified:false`，调用 Task 3 API。

- [ ] **Step 4: 渲染标本树与检查器**

左栏显示标本卡列表；右栏显示分类字段、GeoContext 和证据列表；底部显示关联实体。

- [ ] **Step 5: 端到端测试**

```javascript
test("draw specimen box and create card", async ({ page }) => {
  await page.goto("/web/annotation.html");
  await page.uploadSamplePdf();
  await page.selectTool("rect");
  await page.dragOnPdf({ x: 100, y: 120, width: 80, height: 60 });
  await expect(page.getByText("标本卡 · fig. A")).toBeVisible();
  await page.reload();
  await expect(page.getByText("标本卡 · fig. A")).toBeVisible();
});
```

---

### Task 7: 文本选择与证据弹出卡

**Files:**
- Create: `web/js/annotation/evidence-popover.js`
- Modify: `web/js/annotation/pdf-viewer.js`
- Modify: `web/js/annotation/app.js`
- Test: `tests/e2e/annotation.spec.js`

**Interfaces:**
- Consumes: Task 5 文本层、Task 3 事件 API。
- Produces:
  - `EvidencePopover.open(options: {mode, geometry, text}): void`
  - `EvidencePopover.onSave(callback: Function): void`
  - `PDFViewer.onTextSelection(callback: Function): void`

- [ ] **Step 1: 捕获 PDF 文本选择**

PDF.js 文本层触发 `selectionchange` 时，记录 page_no、text、char_start、char_end 和选区 bbox。扫描页无文本层时，允许框选后手动输入文本。

- [ ] **Step 2: 实现证据弹出卡**

字段：数据类型、具体数值、单位/限定、挂到当前标本/共享地质数据/新建共享数据。保存时生成 `evidence.create` 事件。

- [ ] **Step 3: 实现文本证据回链**

底部证据面板每条证据显示页码和文本摘要；点击重新定位 PDF 页并高亮区域。

- [ ] **Step 4: 端到端测试**

```javascript
test("select text and attach age evidence", async ({ page }) => {
  await page.openSpecimen("S001");
  await page.selectTool("text");
  await page.selectPdfText("Jurassic");
  await page.getByLabel("数据类型").selectOption("age_range");
  await page.getByLabel("具体数值").fill("Jurassic");
  await page.getByRole("button", { name: "保存标注" }).click();
  await expect(page.getByText("正文：Jurassic")).toBeVisible();
});
```

---

### Task 8: 四类图表预设

**Files:**
- Create: `web/js/annotation/chart-tools.js`
- Modify: `web/js/annotation/evidence-popover.js`
- Modify: `web/js/annotation/annotation-canvas.js`
- Test: `tests/e2e/annotation.spec.js`

**Interfaces:**
- Consumes: Task 6 框选、Task 7 弹出卡。
- Produces:
  - `CHART_PRESETS`：`range_chart, map, scatter, table`
  - `renderChartFields(preset: string, container: HTMLElement): void`
  - `validateChartValue(preset: string, value: Object): string[]`

- [ ] **Step 1: 定义预设与值 schema**

```javascript
export const CHART_PRESETS = {
  range_chart: {
    label: "地层范围图",
    dataType: "age_range",
    fields: ["start", "end", "unit", "uncertainty"],
  },
  map: {
    label: "地图",
    dataType: "locality",
    fields: ["lon", "lat", "place", "crs"],
  },
  scatter: {
    label: "散点/曲线",
    dataType: "measurement",
    fields: ["x", "y", "value", "unit", "series"],
  },
  table: {
    label: "表格/热图",
    dataType: "table_cell",
    fields: ["row", "column", "value", "unit"],
  },
};
```

- [ ] **Step 2: 集成框选流程**

图表工具下框选后，弹出卡自动显示图表预设下拉；切换预设时重新渲染字段。

- [ ] **Step 3: 保存图表证据**

payload 包含 `source_kind:"chart", chart_type, data_type, value_json, region_id`。

- [ ] **Step 4: 端到端测试四类图表**

分别框选范围条、地图点、散点和表格格，填写对应字段，确认证据出现在标本卡和底部证据面板。

---

### Task 9: 共享地质数据与批量同步

**Files:**
- Create: `web/js/annotation/geo-context.js`
- Modify: `web/js/annotation/specimen-card.js`
- Modify: `web/js/annotation/app.js`
- Test: `tests/e2e/annotation.spec.js`

**Interfaces:**
- Consumes: Task 3 事件 API、Task 6 标本卡。
- Produces:
  - `GeoContextStore.bind(specimenIds: string[], contextId: string, mode: "link"|"copy"): Promise<void>`
  - `GeoContextStore.detach(specimenId: string): Promise<void>`
  - `GeoContextStore.copyIndependent(specimenId: string): Promise<void>`

- [ ] **Step 1: 实现多选与影响预览**

左栏标本树支持 checkbox 多选；选择“绑定共享地质数据”时显示所选标本当前 context 和影响数量。

- [ ] **Step 2: 实现链接/复制/解除**

`link` 更新所选标本的 `geo_context_id`；`copy` 创建独立 context；`detach` 清空 `geo_context_id` 并保留当前显示值快照。

- [ ] **Step 3: 实现冲突确认**

如果所选标本当前关联不同 context，先列出差异，用户确认后才继续。

- [ ] **Step 4: 端到端测试**

```javascript
test("shared geology updates all linked specimens", async ({ page }) => {
  await page.selectSpecimens(["S001", "S002", "S003"]);
  await page.bindGeoContext("CTX-001");
  await page.editGeoContext("CTX-001", { sample: "S8" });
  for (const id of ["S001", "S002", "S003"]) {
    await expect(page.getByTestId(`geo-${id}`)).toContainText("S8");
  }
  await page.detachSpecimen("S003");
  await page.editGeoContext("CTX-001", { sample: "S9" });
  await expect(page.getByTestId("geo-S003")).toContainText("S8");
});
```

---

### Task 10: IndexedDB 自动保存与同步恢复

**Files:**
- Create: `web/js/annotation/sync-store.js`
- Modify: `web/js/annotation/app.js`
- Test: `tests/e2e/annotation.spec.js`

**Interfaces:**
- Consumes: Task 3 事件 API。
- Produces:
  - `SyncStore.enqueue(event: AnnotationEvent): Promise<void>`
  - `SyncStore.flush(): Promise<void>`
  - `SyncStore.status(): "saving"|"saved"|"error"|"offline"`
  - `SyncStore.restore(documentId: string): Promise<AnnotationEvent[]>`

- [ ] **Step 1: 实现 IndexedDB 队列**

数据库 `rlpe-annotation-drafts`，object store `events`，keyPath `event_id`。每次 UI 修改立即 `put`。

- [ ] **Step 2: 实现 800ms 防抖同步**

```javascript
class SyncStore {
  enqueue(event) {
    return this.db.put("events", event).then(() => {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.flush(), 800);
    });
  }
  async flush() {
    this.setStatus("saving");
    for (const event of await this.db.getAll("events")) {
      const response = await fetch("/annotations/events", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(event),
      });
      if (!response.ok) throw new Error("sync failed");
      await this.db.delete("events", event.event_id);
    }
    this.setStatus("saved");
  }
}
```

- [ ] **Step 3: 实现失败重试与离线状态**

网络失败时保留队列，状态显示 `offline`；页面重新可见或 online 事件时重试。stale_revision 不删除本地事件，提示用户刷新或另存副本。

- [ ] **Step 4: 实现刷新恢复**

页面加载时读取 IndexedDB 队列，先显示本地草稿，再拉服务器状态合并。

- [ ] **Step 5: 端到端测试**

断网修改 → 刷新 → 本地草稿仍在；恢复网络 → 自动同步；正常修改 → 800ms 内显示“已保存”。

---

### Task 11: 实时校验与错误处理

**Files:**
- Create: `src/rlpe/annotation/validation.py`
- Create: `web/js/annotation/validation.js`
- Modify: `src/rlpe/annotation/export.py`
- Test: `tests/test_annotation_validation.py`

**Interfaces:**
- Consumes: Task 1 AnnotationState、Task 7/8 Evidence payload。
- Produces:
  - `validate_state(state: AnnotationState) -> list[ValidationIssue]`
  - `validate_evidence_payload(payload: dict) -> list[str]`
  - `validate_chart_value(preset: str, value: dict) -> list[str]`
  - Consumes: Task 8 前端 `validateChartValue(preset, value)` 的同一套字段规则。

- [ ] **Step 1: 写失败测试**

```python
def test_missing_qualifier_is_reported(state):
    state.specimen_cards["s1"]["taxon_verbatim"] = "Genus cf. species"
    state.specimen_cards["s1"]["qualifier"] = ""
    issues = validate_state(state)
    assert any(i.code == "missing_qualifier" for i in issues)


def test_chart_evidence_requires_value(state):
    state.evidence["e1"] = {
        "source_kind": "chart", "chart_type": "range_chart",
        "data_type": "age_range", "value_json": {},
    }
    issues = validate_state(state)
    assert any(i.code == "missing_chart_value" for i in issues)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
conda run -n dev pytest tests/test_annotation_validation.py -v
```

- [ ] **Step 3: 实现后端校验**

校验：必需 region、rank、qualifier、Evidence type/value、chart preset 字段、GeoContext 链接、坐标边界、重复 specimen。

- [ ] **Step 4: 实现前端即时提示**

右栏字段失焦时校验；底部状态栏显示错误数量；导出前调用后端全量校验并列出问题。

- [ ] **Step 5: 运行测试确认通过**

```bash
conda run -n dev pytest tests/test_annotation_validation.py -v
```

---

### Task 12: 浏览器端到端验收与用户文档

**Files:**
- Create: `tests/e2e/package.json`
- Create: `tests/e2e/annotation.spec.js`
- Create: `docs/guides/ANNOTATION_WEB.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: Task 2–11 的全部功能。
- Produces: 可重复运行的 Playwright 端到端测试和用户指南。

- [ ] **Step 1: 添加隔离的 Playwright 测试包**

`tests/e2e/package.json` 仅用于测试，不影响 Web 运行时：

```json
{
  "private": true,
  "scripts": { "test": "playwright test" },
  "devDependencies": { "@playwright/test": "^1.50.0" }
}
```

- [ ] **Step 2: 编写完整验收流程**

测试依次完成：上传 PDF、框选标本、文本证据、四类图表证据、共享地质数据、刷新恢复、JSONL/CSV/Excel 导出、RLPE 适配文件核对。

- [ ] **Step 3: 运行端到端测试**

```bash
cd tests/e2e
npm install
npx playwright install chromium
npm test
```

Expected: 全部 PASS。

- [ ] **Step 4: 编写用户指南**

`docs/guides/ANNOTATION_WEB.md` 包含：启动方式、PDF 导入、标本卡、文本/图表证据、共享数据、自动保存、导出、常见错误。

- [ ] **Step 5: 更新 README 入口**

在 README 的 Web/评估章节增加标注工作台链接和一句话说明。

- [ ] **Step 6: 最终回归**

```bash
conda run -n dev pytest tests/test_annotation_db.py tests/test_annotation_documents_api.py tests/test_annotation_events_api.py tests/test_annotation_export.py tests/test_annotation_validation.py -v
conda run -n dev ruff check src/rlpe/annotation src/rlpe/api/routers/annotations.py tests/test_annotation_*.py
```

Expected: 全部 PASS；不提交 git，等待用户明确指令。

---

## 交付检查清单

- [ ] PDF 上传不触发 RLPE pipeline。
- [ ] 四栏工作台可用，PDF 文本层和图像区域坐标一致。
- [ ] 标本卡、文本证据、四类图表证据均可保存和回链。
- [ ] 共享地质数据修改一次，所有关联标本同步；解除共享不影响其他标本。
- [ ] 刷新页面后数据仍在；离线修改恢复网络后可同步。
- [ ] JSONL/CSV/Excel 导出结构完整；RLPE 适配器不写回独立标注库。
- [ ] 不含复核、A/B、标注者切换、账号、协作或 AI 预填。
- [ ] 所有新增 Python 代码通过 Ruff 和 pytest。
