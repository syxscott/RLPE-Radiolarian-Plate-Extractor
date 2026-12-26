# RLPE 标注：删除共享地质、标本文本复制与分割图像导出设计

- 日期：2026-12-25
- 状态：方案 A 已获用户确认，待审阅设计文档
- 范围：标注 Web 工作台（`web/`）、标注后端（`src/rlpe/annotation`、`src/rlpe/api/routers/annotations.py`、`src/rlpe/api/routers/annotation_exports.py`）
- 约束：纯单人标注；不写回 RLPE 的 `matches.jsonl` / `corrections.jsonl`；不提交 git

## 1. 背景与目标

现状有三处与使用方式不符：

1. 标注库用共享 `geo_context` + `geo_context_id` 管理地质数据，多选绑定与解除共享带来额外操作负担。实际使用中，同一图版的标本 1、标本 2 常是同一个种的不同图像，地质数据本来就相同，需要的只是“把标本 1 的文本数据复制到标本 2”，不需要持续共享或同步。
2. 缺少“把一张标本卡的分类、地质、证据一次性复制到另一张标本卡”的能力。
3. 导出只有 JSONL / CSV / Excel / RLPE JSONL，没有分割好的标本图像，也没有按 `属名_种名_作者20xx_plate1_01.png` 的命名能力。

本次目标：

- 删除共享地质数据交互，新写入的地质数据只属于标本卡自己。
- 新增从同文档其他标本复制文本数据（含证据条目）的功能。
- 新增按标本区域从 PDF 裁剪 PNG 并重命名的导出功能。

## 2. 非目标

- 不改动 RLPE 主流水线的 panel 提取与裁剪（`src/rlpe/layout.py` 等）。
- 不删除后端 `geo_context` 聚合类型、API 事件与导出表，只保留只读兼容。
- 不做跨文档复制，不改写旧文档的已有数据。
- 复制后的证据是独立条目；不提供证据之间的持续同步。
- 不做图像手工修边、旋转校正或自动去除图版背景。
- 不做标注者账号、复核或多人协作。

## 3. 已确认决策

| 主题 | 决策 |
|---|---|
| 复制范围 | 科/属/种（`family` / `genus` / `species`）+ 全部地质字段 + 证据条目 |
| 复制入口 | 目标标本卡面板上「从其他标本复制」按钮，选择同文档源标本 |
| 目标已有内容 | 弹确认后覆盖分类与地质字段；证据追加合并 |
| 证据引用 | 证据新建条目（新 ID、新 `specimen_id`），但 `region_id` / `text_anchor_id` 共用同一证据源引用 |
| 共享地质删除范围 | 新写入只存标本卡自己的独立地质快照；旧文档的共享引用只读兼容、不静默改写 |
| 图像来源 | 后端按标本 `region` 的 `pdf_bbox` 从 PDF 裁剪 PNG |
| 作者20xx | PyMuPDF 从 PDF 提取，导出面板可手改；回退文件名 stem |
| plate 段 | 数字取自 `figure_label`，保留类型：`Plate 1→plate1`、`Figure 4→fig4`、纯数字→`plateN` |
| 序号 01 | 数字补零两位；未填按同图版内顺序顺延并在清单标注“自动” |
| 缺失/重名 | 缺属种写 `indet` / `sp`；重名追加 `-2`、`-3` |

## 4. 现状与复用点

- 共享地质前端：`web/js/annotation/geo-context.js`（`GeoContextStore`）、`app.js`（`handleGeoContextUpdate` / `handleCopyGeoContext` / `handleDetachGeoContext` / `openBatchDialog` / `geo_contexts`）、`specimen-card.js`（`renderGeoContext`、`#copy-geo-context`、`#detach-geo-context`）、`evidence-popover.js`（`shared_geo` / `new_shared_geo` 附件档）、`web/annotation.html`（`#batch-button`）。
- 地质字段：`formation` / `member` / `bed` / `sample` / `country` / `region` / `longitude` / `latitude` / `stage` / `notes`，校验在 `validation.js: validateGeoContextValues` 与后端 `validation.py`。
- 事件管线：`app.js: sendAnnotationEvent` 串行发送 `POST /annotations/events`，逐条推进 `state.revision`；`runExclusive` 保证串行；失败补偿模式见 `compensateEvidenceDependencies`。
- 标本卡：`region_id` / `page_id` / `image_verified` / `geo_context_id` / `geo_context_snapshot` / 分类与图版字段。
- 证据：通过 payload `specimen_id` 关联标本卡；字段含 `source_kind` / `data_type` / `chart_type` / `value_json` / `unit` / `source_note` / `region_id` / `text_anchor_id` / `geo_context_id`。
- 区域：`region.normalized_bbox`（0–1）与 `region.pdf_bbox`（PDF points，由 pdf.js `viewport.convertToPdfPoint` 生成，四角有序）。
- 导出：`src/rlpe/api/routers/annotation_exports.py` 提供 `GET /annotations/export?document_id=&format=jsonl|csv|xlsx` 与 `POST /annotations/export/rlpe`；`_load_source_paper` 用 PDF 文件名 stem。
- 页面渲染：`src/rlpe/annotation/documents.py` 已用 PyMuPDF 以 `_RENDER_SCALE = 1.5` 渲染整页。

## 5. 删除共享地质数据

### 5.1 移除的前端界面与交互

- `web/annotation.html`：删除 `#batch-button`、`#copy-geo-context`、`#detach-geo-context` 及共享说明文案。
- `app.js`：删除批量绑定对话框、`batchSpecimenIds`、`handleCopyGeoContext`、`handleDetachGeoContext` 及其事件绑定；不再创建 `geo_context` 聚合或把 `geo_context_id` 写入标本卡。
- `specimen-card.js`：删除共享/独立标签文案，只显示地质摘要；不再渲染复制/解除按钮。
- `evidence-popover.js`：移除“挂到共享地质数据 / 新建共享地质数据”附件选项，证据只能挂到当前标本卡。
- `geo-context.js`：只保留被旧数据读取需要的纯解析函数（若没有其他调用点则整文件删除及其 Node 测试）；不保留任何会产生共享写入的 store 方法调用。

### 5.2 新的地质数据写入

- 标本卡面板的地质输入 `change` 直接走 `specimen_card update`，payload 为 `{ geo_context_snapshot: { ...原快照, ...变更字段, id: <标本卡已有快照 id 或生成> } }`。
- 校验沿用 `validateGeoContextValues`（`stage` 16 阶、经纬度范围），不新增规则。
- 输入草稿统一使用 `geo_context_snapshot.<field>` 作为 `field`（`aggregate_type` 仍为 `specimen_card`），不再产生 `geo_context` 聚合草稿。
- 每条事件仍单独提交、逐条推进 revision；保存状态与失败回滚沿用现有 `specimen_card` 更新路径。

### 5.3 旧共享数据的只读兼容

- 读取顺序保持不变：`state.geo_contexts[card.geo_context_id]` → `card.geo_context_snapshot` → `card.geo_context`。
- 旧文档带 `geo_context_id` 的卡照常显示地质值、证据与导出，不显示“共享/独立”标签，不显示 `geo_context_id` 文本。
- **首次编辑旧链接卡**：弹出一次确认“该标本仍引用旧共享地质数据，继续编辑将复制为独立快照并断开旧链接”；确认后提交 `{ geo_context_id: null, geo_context_snapshot: {...} }`，取消则不改任何值。不静默改写。
- 复制源若为旧链接卡，取解析后的地质值写入目标快照，不把旧 `geo_context_id` 带到目标。
- 旧证据上的 `geo_context_id` 不删除，导出与校验继续兼容；新证据不再写该字段。
- 后端 `db.py` / `validation.py` / `export.py` / `rlpe_adapter.py` 对 `geo_context` 聚合与表结构不做破坏性修改。

## 6. 标本文本复制

### 6.1 入口与交互

- 标本检查器顶部新增按钮「从其他标本复制…」（`#copy-specimen-data`），仅当选中标本卡且当前文档存在其他标本卡时可用。
- 点击打开弹窗（`<dialog>`，与证据弹窗/导出面板同风格）：
  - 标题：从其他标本复制。
  - 源标本单选列表：每项显示 `specimenLabel(源)` + 属种（若有）；默认不预选。
  - 选中后预览：将复制的科/属/种与地质摘要、证据条目数量。
  - 目标已有分类/地质字段或已有证据时显示提示：“将覆盖目标已填的分类与地质字段，证据追加到目标”。
  - 按钮：取消 / 复制。
- 完成 toast：“已从 <源标签> 复制到 <目标标签>（分类与地质 + N 条证据）”。

### 6.2 字段矩阵

| 字段 | 处理 |
|---|---|
| `family` / `genus` / `species` | 复制源卡当前值（含空值覆盖） |
| 地质 10 字段（`formation` … `notes`） | 复制源解析后的地质值，写入目标 `geo_context_snapshot`；目标 `geo_context_id` 置空 |
| `figure_label` / `specimen_number` | 不复制，保留目标自己的图版与序号 |
| `image_verified` | 不复制，目标保持原值 |
| `region_id` / `page_id` | 不复制，图像位置属于目标自己 |
| `geo_context_id` | 目标置空（源为旧链接卡时也不复制该 ID） |
| 证据条目 | 源卡下全部证据（payload `specimen_id == 源 ID`）各新建一条：新 `evidence` ID，`specimen_id` = 目标，保留 `source_kind` / `data_type` / `chart_type` / `value_json` / `unit` / `source_note` / `region_id` / `text_anchor_id`；删除 `geo_context_id` |

不修改源卡、源证据或任何区域/文本锚点对象。

### 6.3 事件序列与失败处理

1. 在 `runExclusive` 内读取会话最新状态，校验源/目标存在、源≠目标。
2. 发送一次 `specimen_card update`（目标），payload 为分类字段 + `geo_context_snapshot` + `geo_context_id: null`。
3. 依次对每条源证据发送 `evidence create`，`base_revision` 使用当时 `state.revision`，沿用现有 `sendAnnotationEvent` 管线。
4. 中途失败：逆序发送 `evidence delete` 补偿已创建的证据（沿用 `compensateEvidenceDependencies` 实现思路）；卡片更新不自动回滚（与现有分类保存一致），toast 与保存状态明确说明失败项；补偿也失败时保留现有诊断报错格式。
5. 成功后刷新检查器、标本树与证据列表。

源为旧链接卡时，步骤 2 即完成“断开旧链接并写入快照”，无需额外确认（复制动作本身已是显式操作）。

### 6.4 模块划分

- 新增 `web/js/annotation/specimen-copy.js`，导出可在 Node 测试的纯函数与编排：
  - `buildSpecimenCopyPlan(state, sourceId, targetId)` → `{ cardPatch, evidencePayloads, summary, warnings }`；
  - `copySpecimenData({ state, sourceId, targetId, sendEvent, createId, now })` → 串行发送与补偿；不依赖 DOM。
- `app.js` 负责按钮、弹窗渲染、检查器刷新与 toast；源列表与目标标签复用 `specimenLabel`。

## 7. 分割图像导出

### 7.1 接口

- `GET /annotations/export?document_id={id}&format=images&author_year={可选}`
  - 返回 `application/zip`，文件名 `annotations-images.zip`。
  - `author_year` 省略或空白时，服务端自动提取；提取失败回退 PDF 文件名 stem。
- 既有 `GET /annotations/export` 增加可选 query 参数 `author_year`；`jsonl` / `csv` / `xlsx` 的 specimens 行新增 `image_filename` 列（规则与图像 ZIP 完全一致，跳过项为空）。
- 新增 `GET /annotations/documents/{document_id}/citation` → `{ author_year, authors, year, source }`；`source` ∈ `pdf_text` / `pdf_metadata` / `filename`，供导出面板预填。
- 导出面板（`export-panel.js`）增加：
  - 「作者20xx」文本输入框，打开时用 citation 接口预填；修改后本次所有导出请求都带 `author_year`。
  - 导选项「分割图像 ZIP」，说明“按标本区域裁剪 PNG，文件名含属名/种名/作者年份/图版/序号”。

### 7.2 裁剪规则

- 每张 `specimen_card` 对应一张 PNG：由 `region_id` 找 `regions[region_id]`，由 `page_id`（`pN`）得页码。
- 裁剪框优先用 `region.pdf_bbox`；缺失或无效时用 `normalized_bbox × page.rect` 换算。
- PyMuPDF：`page.get_pixmap(clip=pymupdf.Rect(bbox), matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)`；`IMAGE_EXPORT_SCALE = 3.0`（约 216 dpi），常量集中在 `image_export.py`。
- 旋转页：`pdf_bbox` 来自 pdf.js 已旋转的 viewport，实现时需用旋转 0/90/180/270 的样本页验证；若坐标系不一致，用 `page.rotation_matrix` 换算后再裁剪。
- `region` 缺失、`page` 越界或 bbox 无效：跳过该标本，写入 manifest `status=skipped` 与原因，不中断其余导出。

### 7.3 文件名规则

格式：`属名_种名_作者20xx_plate1_01.png`

| 段 | 来源 | 规则 | 缺失处理 |
|---|---|---|---|
| 属名 | `card.genus` | 去首尾空白；空格→`-`；删除 `<>:"/\|?*` 与控制字符 | `indet`（manifest 记 `missing_genus`） |
| 种名 | `card.species` | 同上 | `sp`（manifest 记 `missing_species`） |
| 作者20xx | 请求 `author_year` → 自动提取 → 文件名 stem | 去空白；保留 `&`；删除非法文件名字符 | 清理后的 stem 仍为空则 `unknown` |
| plate 段 | `card.figure_label` | 取数字（去前导零、尾随字母小写）：前缀 `Plate`/`Pl`→`plate`，`Figure`/`Fig`→`fig`，无前缀→`plate`；如 `Plate 12`→`plate12`、`Figure 4`→`fig4` | 无数字时该段为 `plate`（manifest 记 `plate_missing`） |
| 序号 | `card.specimen_number` | 纯数字补零到至少两位（`1`→`01`、`12`→`12`、`123`→`123`）；含字母保留清理后原文（`1A`→`1a`） | 空值：在同一 plate 段分组内按 `(page_no, region bbox)` 排序自动取已有最大数字+1（无则 `01`），记 `sequence_auto` |
| 重名 | 整个文件名 | 本 ZIP 内按上述顺序生成，重名依次追加 `-2`、`-3`（在扩展名前） | 记 `duplicate_suffix` |

大小写：属名、种名按输入原样（属名通常首字母大写、种名小写），plate 前缀与尾随字母小写。

示例：

- 属 `Pylostephanidium`、种 `longispinosum`、作者 `Carter&Orchard2013`、`Plate 1`、序号 `1` → `Pylostephanidium_longispinosum_Carter&Orchard2013_plate1_01.png`
- `Figure 4` → `..._fig4_01.png`；缺属名 → `indet_longispinosum_...`；同名第二张 → `..._01-2.png`

### 7.4 作者年份提取（`src/rlpe/annotation/citation.py`）

1. 用 PyMuPDF 打开 PDF，取第 1 页文本行。
2. 作者行识别：在标题附近（前约 15 行）寻找全大写姓名、含 `AND` 或逗号分隔、无句末标点的行；去除上标数字、`*`、单位脚注；取每个作者段的姓氏并首字母大写，多个作者用 `&` 连接。
3. 年份识别优先级：页脚/版权/引用行中的 `©? (19|20)\d{2}`（如 `..., 2013, The Triassic System...`）→ 首页页码栏附近年份 → PDF 元数据 `creationDate` 年份。
4. **不使用元数据 `author`**：实测当前样本 PDF 的 `author` 是排版员（`justin.spielmann`），而首页作者行为 `ELIZABETH S. CARTER1 AND MICHAEL J. ORCHARD2`。
5. 组合为 `{作者}&{年份}`（如 `Carter&Orchard2013`）；作者或年份任缺则返回 `None`，由调用方回退文件名 stem（清理后仍为空则 `unknown`）。
6. 返回值附带 `authors`、`year`、`source`，前端仅展示 `author_year`，可手改。

### 7.5 ZIP 与清单

```text
annotations-images.zip
├─ Pylostephanidium_longispinosum_Carter&Orchard2013_plate1_01.png
├─ ...
└─ manifest.csv
```

`manifest.csv` 列：`specimen_id, page_no, region_id, filename, genus, species, author_year, plate_part, sequence, sequence_auto, status, warnings`。

- `status`：`exported` / `skipped`。
- `warnings`：分号分隔，取值 `missing_genus` / `missing_species` / `missing_region` / `invalid_bbox` / `plate_missing` / `auto_sequence` / `duplicate_suffix` / `author_year_fallback`。
- 编码与现有 CSV 导出一致。

### 7.6 与现有导出的联动

- `export.py` 增加共用的命名函数与 `image_filenames(state, author_year)` 计算，JSONL / CSV / XLSX 的 specimens 行附 `image_filename`；跳过导出的标本该列为空。
- RLPE 适配导出的 `PanelRecord` 不新增必填字段；是否附带文件名只作为 `llm_diagnostic` 可选信息，不改变现有 schema。

## 8. 文件改动清单

前端：

- `web/annotation.html`：删共享按钮；新增复制按钮与弹窗容器。
- `web/js/annotation/app.js`：删共享流程；接地质直接写入、复制弹窗、旧卡首次编辑确认、导出面板接线。
- `web/js/annotation/specimen-card.js`：删共享控件与文案，保留只读摘要。
- `web/js/annotation/evidence-popover.js`：删共享附件选项。
- `web/js/annotation/geo-context.js`：降为只读解析辅助或删除。
- `web/js/annotation/specimen-copy.js`（新）：复制计划与编排。
- `web/js/annotation/export-panel.js`：作者20xx 输入框、图像 ZIP 选项、citation 预填。

后端：

- `src/rlpe/annotation/citation.py`（新）：作者年份提取。
- `src/rlpe/annotation/image_export.py`（新）：裁剪、命名、ZIP 与 manifest。
- `src/rlpe/annotation/export.py`：共用命名、`image_filename` 列。
- `src/rlpe/api/routers/annotation_exports.py`：`format=images`、`author_year` 参数、citation 接口。
- `src/rlpe/api/routers/annotations.py`：citation 路由（或并入 annotation_exports，按现有路由分组决定）。

测试：

- `tests/test_annotation_image_export.py`（新）、`tests/test_annotation_citation.py`（新）、`tests/test_annotation_export.py`、`tests/test_annotation_export_api.py`。
- `tests/e2e/specimen-copy.node.test.mjs`（新）、`tests/e2e/geo-context.node.test.mjs`（缩窄或删除）、`tests/e2e/annotation*.spec.js` 相关用例。
- 文档：`docs/guides/ANNOTATION_WEB.md` 更新。

## 9. 测试与验收

后端 pytest：

- 命名：常规样例、`Plate`/`Figure`/纯数字、缺属种占位、缺 plate 数字、序号补零/字母/自动顺延、重名 `-2`、非法字符清理、作者年份回退。
- 裁剪：真实 PDF 单页指定 bbox 输出 PNG 且尺寸/像素非空；缺 region / 无效 bbox 进入 skipped；旋转页样本。
- citation：当前样本 PDF 返回 `Carter&Orchard2013`；元数据 author 不被采用；缺年份回退为 `None`。
- API：`format=images` 返回 ZIP，含 PNG 与 manifest；带 `author_year` 时覆盖自动提取；`/citation` 返回结构。
- 回归：既有 JSONL/CSV/XLSX 新增 `image_filename` 后原字段不变。

Node：

- `buildSpecimenCopyPlan`：分类/地质/证据字段矩阵、目标旧 `geo_context_id` 置空、旧链接源取解析值、不复制图版序号与 image_verified、证据清 `geo_context_id` 并保留 region/text_anchor 引用、源为旧链接快照。
- 旧数据读取辅助（如保留）：`geo_context_id → snapshot → geo_context` 顺序。

Playwright：

- 旧共享文档（revision 9 样本）：不显示批量/解除共享按钮；地质值照常显示；首次编辑弹确认；取消不改、确认后断开并写入快照。
- 复制流程：建第二张卡 → 从其他标本复制 → 覆盖确认 → 目标字段与证据正确、源不变、`image_verified` 仍为 false。
- 导出面板：显示预填作者年份并可修改；点击「分割图像 ZIP」收到 ZIP 响应。
- 既有 55 项用例按删除范围调整后全绿。

实测复验：

- 8765 实时文档（26 页，2 张标本卡，1 条文本证据）实际导出图像 ZIP，打开 2 张 PNG 核对内容与 `Carter&Orchard2013` 命名；核对 JSONL/CSV/Excel 的 `image_filename`。

命令沿用：

- pytest 需 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，conda `dev` 环境。
- Node：`node --test tests/e2e/*.node.test.mjs`。
- Playwright：在 `tests/e2e` 下用 8766 端口、`--workers=1`。

## 10. 风险与边界

- **作者年份是启发式**：不同期刊排版差异大，提取可能错误；因此导出面板可改，且回退文件名 stem，不在提取失败时阻塞导出。
- **旋转页裁剪坐标**：pdf.js viewport 与 PyMuPDF clip 的坐标系在旋转页上可能不同，必须用真实旋转页样本验证。
- **自动序号确定性**：同 plate 分组按页面与 bbox 排序，不依赖对象键顺序，保证多次导出一致。
- **共享删除后的旧数据**：旧 `geo_context_id` 与旧证据 `geo_context_id` 仍出现在导出结果中，但新 UI 不再提供共享编辑；这是有意的只读兼容。
- **复制证据共用引用**：删除源证据不会删除区域/文本锚点，目标证据引用保持有效；若以后实现级联删除，需要改为引用计数。
- **图像分辨率**：`IMAGE_EXPORT_SCALE = 3.0` 对大幅图版可能生成较大 PNG，ZIP 体积会增大；如过大再调常量。
