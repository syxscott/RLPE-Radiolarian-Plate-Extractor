# RLPE 人工标注 Web 界面设计

- 日期：2026-12-24
- 状态：设计已讨论确认，待用户审阅
- 范围：第一版纯单人标注；不含复核、A/B 双标、标注者切换、账号、多人协作或 AI 预填

## 1. 背景与目标

现有 RLPE Web 是原生 HTML/CSS/JS 单页结果表，支持 PDF 上传、任务管理、panel 图片查看和表单式纠正，但没有 PDF 画布、框选、词级文本选择或标注自动保存。后端已有 PanelRecord、bbox、review tier、panel crop 和 corrections.jsonl 链路，可作为新标注界面的数据基础。

本界面要解决的不是“再做一个结果表”，而是让标注者以放射虫图像为中心，把图注、正文、地层范围图、地图、散点/曲线、表格中的证据挂到标本卡上，并支持多个标本共享同一套地质数据。

第一版的成功标准：用户和导师在同一台电脑上轮流使用，导入 PDF 后可以逐只框选标本、标注文本和图表数据、批量同步地质数据、实时保存，并导出可复核的结构化结果。

## 2. 非目标

第一版明确不做：

- A/B 双标、复核、仲裁、标注者切换。
- 账号、权限、多人同时编辑、远程协作。
- AI 预填、自动物种识别、自动图表数字化。
- 强制坐标轴校准；轴换算只作为后续可选辅助。
- 多边形/实例分割；第一版图像和图表证据以矩形框为主。
- 直接写回 RLPE 的 matches.jsonl 或 corrections.jsonl；只提供导出适配器。
- 对外发布 PDF 页面或 panel 裁剪图。

## 3. 已确认的产品决策

1. 技术路线：扩展现有原生 Web，不引入 React 构建链。
2. 布局：四栏工作台——文档树、PDF 画布、标本检查器、底部实体/关系/证据面板。
3. 标注粒度：逐只标本；panel 只作为分组。
4. 存储：独立标注库为准，RLPE 仅做导入/导出适配。
5. 图表范围：地层范围图、地图、散点/曲线、表格/热图都纳入第一版。
6. 统一交互：拉框或选中文本 → 选择数据类型 → 填写具体数值 → 挂到标本卡或共享地质数据。
7. 批量同步：默认共享链接；可复制为独立值或解除共享。
8. 保存：IndexedDB 立即写草稿，800ms 防抖后同步 SQLite。
9. 标注模式：纯单人，不记录标注者身份，只保留时间戳和变更历史。

## 4. 现有仓库复用点

- Web 技术栈：`web/index.html`、`web/css/style.css`、`web/js/app.js`，无前端构建清单。
- PDF 上传与文件服务：`src/rlpe/api/routers/jobs.py` 已有 PDF 上传和 job 文件读取，但现有上传会触发 pipeline；标注模块需要独立的“仅存储 PDF”上传接口。
- PanelRecord 字段：`src/rlpe/schema_models.py` 已有 taxon、sample、geology_context、bbox、label、caption、ocr、review 等字段。
- bbox 约定：canonical panel bbox 为 `[x1,y1,x2,y2]`；内部 OCR token 为 `(x,y,w,h)`；PDF figure bbox 为 PDF points。新模块必须统一坐标语义，不能混用。
- 文本层：后端有 PyMuPDF 页面渲染和 OCR token，但没有面向 Web 的持久化词级文本层接口；需要新增页面文本/OCR anchor 输出。
- 导出：现有 `corrections.jsonl` 和 PanelRecord 可作为适配目标，但不作为存储真源。

## 5. 界面布局

四栏工作台：

1. **左栏：文档与标本树**
   - PDF 文档、页面缩略图、当前页标本卡列表。
   - 支持多选标本卡和“全选本页”。
2. **中栏：PDF 画布**
   - PDF.js 渲染页面。
   - 工具：选择、平移、框选、文本选择、图表标注、批量同步。
   - 框选支持矩形；坐标统一存为 normalized 0–1，同时保存 PDF points 和页面旋转信息。
3. **右栏：标本卡检查器**
   - “我是谁”：taxon_verbatim、taxon_normalized、rank、qualifier、morphotype。
   - “我来自哪里”：共享地质数据卡片。
   - “证据在哪里”：图注、正文、图表证据列表。
   - 操作：绑定/新建共享数据、从文本添加证据、从图表添加证据、解除共享、复制独立值。
4. **底部：实体/关系/证据面板**
   - 显示当前标本卡关联的 Taxon、GeoContext、Evidence。
   - 显示共享组影响数量，例如“CTX-001 被 6 个标本共享”。
   - 显示自动保存状态和最近变更。

顶部工具栏：导入 PDF、选择、框选、文本、图表、批量、导出。

## 6. 核心交互

### 6.1 标本卡

1. 用户选择框选工具，在 PDF 页面上拖出矩形。
2. 系统创建标本卡，保存 page_id 和 region。
3. 用户在右栏填写分类信息和可选形态型。
4. 标本卡立即写入 IndexedDB，并进入 800ms 同步队列。

一个 panel 内有多只标本时，每只标本一个矩形和一张卡；panel 标签作为分组信息显示。

### 6.2 文本证据

1. 用户选择文本工具，在 PDF 文本层拖动选中文字。
2. 系统记录 page_id、文本内容、字符范围和 bbox。
3. 弹出“新建数据标注”卡：
   - 数据类型：taxon、age/stage、formation、bed、sample、locality、lithology、measurement、other。
   - 具体数值：文本原值 + 可选规范化值。
   - 单位/限定词。
   - 挂到：当前标本卡、共享地质数据、新建共享地质数据。
4. 保存后，底部证据面板显示可回到 PDF 页和文本区域的链接。

扫描 PDF 没有可信文本层时，允许用户直接框选文字区域并手动输入文本；OCR 只作为定位辅助，不自动判定语义。

### 6.3 图表证据

图表标注与标本标注共用“框选 → 类型 → 值”的流程。用户框住图中数据位置后，选择图表预设并填写值。

| 图表预设 | 框选对象 | 数据类型 | 值字段 |
|---|---|---|---|
| 地层范围图 | 范围条、点、带 | age_range / occurrence | start、end、unit、可选 uncertainty |
| 地图 | 采样点或区域 | locality / coordinates | lon、lat、place、CRS |
| 散点/曲线 | 点、线段、数据标记 | measurement | x、y、value、unit、series |
| 表格/热图 | 单元格或标记格 | table_cell | row、column、value、unit/symbol |

底层不强制保存四种图表引擎，只保存统一的 Evidence：source_kind、region、chart_type、data_type、value_json、unit、source_note。图表预设只负责生成合适的表单。

### 6.4 共享地质数据与批量同步

1. 用户多选标本卡。
2. 选择“绑定共享地质数据”。
3. 选择已有 GeoContext 或新建。
4. 选择模式：
   - **共享链接（默认）**：修改 GeoContext 后所有关联标本同步更新。
   - **复制当前值**：把当前值复制到所选标本，不建立共享链接。
5. 应用前显示影响数量。
6. 单个标本卡可以“解除共享”或“复制为独立值”。

如果所选标本当前关联不同 GeoContext，界面先列出差异，要求明确确认后才覆盖；不静默覆盖。

## 7. 数据模型

底层表结构保持简单，UI 仍以标本卡为中心。

### 7.1 documents

`id, filename, sha256, page_count, created_at, updated_at`

### 7.2 pages

`id, document_id, page_no, width_pt, height_pt, rotation, text_layer_status`

### 7.3 regions

`id, page_id, geometry_type, geometry_json, normalized_bbox, pdf_bbox`

第一版 geometry_type 主要为 rectangle。normalized_bbox 使用 0–1；pdf_bbox 保留 PDF points 和旋转后的可视坐标。

### 7.4 specimen_cards

`id, document_id, page_id, region_id, taxon_verbatim, taxon_normalized, rank, qualifier, morphotype, geo_context_id, image_verified, notes, created_at, updated_at`

`image_verified` 默认 false；只有标注者明确勾选“已核对图像”时才为 true。RLPE 适配器不得自动把人工标注等同于 image_verified。

### 7.5 text_anchors

`id, page_id, text, char_start, char_end, bbox_json, source_kind`

source_kind 为 pdf_text 或 ocr。

### 7.6 evidence

`id, specimen_id, source_kind, region_id, text_anchor_id, chart_type, data_type, value_json, unit, source_note, created_at, updated_at`

source_kind：region、text、chart。chart_type 可为 range_chart、map、scatter、table 或空。

value_json 按 data_type 校验，例如：

- age_range：`{start, end, unit, scheme}`
- locality：`{name, lon, lat, crs}`
- measurement：`{x, y, value, unit, series}`
- table_cell：`{row, column, value, unit}`

### 7.7 geo_contexts

`id, section, formation, member, bed, sample, age, stage, locality, notes, created_at, updated_at`

### 7.8 annotation_events

`id, aggregate_type, aggregate_id, operation, payload_json, timestamp`

事件日志用于重放当前状态、崩溃恢复和简单历史查看。第一版不记录标注者身份。

## 8. 技术架构

### 8.1 前端

- 新增 `web/annotation.html`。
- 新增 `web/css/annotation.css`。
- 新增 `web/js/annotation/` 模块：
  - `pdf-viewer.js`：PDF.js 页面渲染、文本层、缩放/平移。
  - `annotation-canvas.js`：Konva 框选、证据覆盖层、坐标变换。
  - `specimen-card.js`：标本卡检查器。
  - `chart-tools.js`：四类图表预设。
  - `sync-store.js`：IndexedDB 草稿、防抖同步、冲突处理。
  - `export-panel.js`：JSONL/CSV/Excel 导出。
- 不引入前端框架和构建链；PDF.js、Konva 使用本地 vendor 文件，运行时不开 CDN。

### 8.2 后端

- 新增 `src/rlpe/annotation/` 包。
- 新增 FastAPI 路由 `src/rlpe/api/routers/annotations.py`。
- SQLite 数据库：`data/annotations/annotations.db`。
- 接口：
  - `POST /annotations/documents`：仅上传 PDF，不触发 pipeline。
  - `GET /annotations/documents/{id}/pages/{page_no}`：页面渲染/文本层/OCR anchor。
  - `GET /annotations/documents/{id}/file`：流式返回原始 PDF，供 PDF.js 加载。
  - `GET /annotations/documents/{id}`：文档与当前标注状态。
  - `POST /annotations/events`：追加标注事件。
  - `GET /annotations/export`：导出 JSONL/CSV/Excel。
  - `POST /annotations/export/rlpe`：生成 RLPE 适配文件。
- 所有写操作使用事务和 revision，避免陈旧前端覆盖新状态。

### 8.3 保存与恢复

1. 每次 UI 修改立即写 IndexedDB。
2. 800ms 防抖后发送事件到服务器。
3. 服务器校验并追加 annotation_events。
4. 界面显示“保存中 / 已保存 / 保存失败 / 待同步”。
5. 页面刷新时，先读取 IndexedDB 草稿，再与服务器状态合并。
6. 服务器不可用时保留本地草稿，恢复后重试；不丢弃本地修改。
7. 单人场景不做复杂锁；revision 冲突时不静默覆盖，提示用户刷新或另存副本。

## 9. 校验与错误处理

实时校验：

- 标本卡必须有图像区域和分类阶元。
- 出现 cf.、aff.、sp.、spp.、sensu 等时，qualifier 不能为空。
- Evidence 必须有数据类型和值。
- 图表 Evidence 必须有 chart_type 和对应值字段。
- 文本 Evidence 必须能回到 PDF 页和文本/OCR 区域。
- GeoContext 链接必须存在；批量覆盖前显示影响数量。
- 坐标必须落在 0–1 和页面边界内。
- 同一区域重复创建标本卡时提示合并或保留。

错误处理：

- PDF 渲染失败：显示页面图片回退和重试按钮。
- 文本层不可信：标记为 OCR/低可信，允许框选后手动输入。
- 保存失败：保留 IndexedDB 草稿并显示重试。
- 导出失败：保持当前页面状态，不清空标注。
- 大 PDF：按需渲染页面并缓存，避免一次性加载全部页面。

## 10. 导出设计

### 10.1 canonical JSONL

一条记录对应一张标本卡，包含：

- 文档、页面、区域。
- 分类信息和限定词。
- GeoContext。
- 全部 Evidence。
- 时间戳和 revision。

### 10.2 CSV / Excel

- `specimens.csv`：一行一张标本卡。
- `evidence.csv`：一行一条证据。
- `geo_contexts.csv`：一行一个共享地质数据组。
- Excel 工作簿包含以上三个 sheet，方便人工检查。

### 10.3 RLPE 适配器

- 映射到 PanelRecord 和 corrections.jsonl 所需字段。
- 只读独立标注库，不反向覆盖。
- `image_verified=true` 仅在标本卡明确勾选时输出。
- `bbox` 只在存在显式、有效的整数图像像素角点坐标时输出；不得把 normalized 0–1 或 PDF points 直接冒充 PanelRecord bbox，无法转换时输出 null，并把原始 region 坐标保留在 metadata。
- 保留 source、page、region、evidence 等溯源信息。

## 11. 测试与验收

### 11.1 单元测试

- 坐标变换：PDF points、normalized bbox、旋转页。
- value_json 按 data_type 校验。
- GeoContext 共享/复制/解除。
- 事件重放和 revision 冲突。
- JSONL/CSV/Excel/RLPE 映射。

### 11.2 集成测试

- PDF 上传但不触发 pipeline。
- 页面渲染与文本/OCR anchor。
- 标注事件写入 SQLite。
- 刷新后恢复标注。
- 导出文件结构与字段完整性。

### 11.3 浏览器端到端测试

使用一份数字 PDF、一份扫描 PDF、一页旋转页，以及包含范围图、地图、散点、表格的测试 PDF，完成：

1. 导入 PDF。
2. 框选标本并创建标本卡。
3. 选中正文并添加文本证据。
4. 在四类图表中分别拉框、选类型、填值。
5. 多选标本卡绑定共享 GeoContext，修改一次确认全部同步。
6. 刷新页面确认数据未丢失。
7. 导出 JSONL/CSV/Excel。
8. 生成 RLPE 适配文件并核对字段。

### 11.4 验收标准

- 核心流程不需要命令行或手工编辑数据库。
- 所有标注在刷新后仍存在。
- 四类图表都能通过“拉框 → 类型 → 值”完成。
- 共享地质数据同步不影响未关联标本。
- 导出结果可回到 PDF 页和区域复核。
- RLPE 适配器不修改独立标注库。

## 12. 实施顺序

1. **核心纵向切片**：PDF 上传/渲染、标本框选、标本卡、文本证据、IndexedDB + SQLite 自动保存、JSONL 导出。
2. **图表预设**：范围图、地图、散点/曲线、表格/热图。
3. **共享地质数据**：多选绑定、批量同步、复制/解除。
4. **导出与加固**：CSV/Excel、RLPE 适配器、校验、错误处理、浏览器端到端测试。

四个阶段共享同一套 Evidence 数据模型，后续扩展不需要重做前面功能。
