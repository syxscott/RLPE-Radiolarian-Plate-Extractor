# 完整标注 ZIP 回导与 TABLE 1–4 补标注设计

- 日期：2026-12-26
- 状态：已分节确认，待用户复核
- 范围：现有 71 张放射虫图像标本卡；完整 ZIP 导出/回导；TABLE 1–4 与正文补标注

## 1. 目标

1. 只补充现有 71 张放射虫图像标本卡，不新建无图像物种记录。
2. 将 TABLE 1–4 中可对应到现有卡片的分布、地层范围和丰度数据补为可溯源证据。
3. 将正文中可对应到现有卡片的产地、层位、首现等信息补为可溯源证据。
4. 新增完整标注 ZIP 导出，包含原 PDF、JSON、Excel、CSV、图像、manifest 等全部文件。
5. 新增本系统完整 ZIP 回导；首版不支持任意第三方 JSONL、CSV 或 Excel 导入。
6. 保存每个样本图像的 PDF 页码、归一化 bbox、PDF 用户坐标 bbox 和 PNG 像素 bbox。

## 2. 非目标

- 不新增无图像物种卡片。
- 不恢复已删除的 FIGURE 3、FIGURE 7 牙形石数据。
- 不支持第三方标注格式导入。
- 不提供自动覆盖、自动合并或自动改 document_id 的回导模式。
- 不修改现有 71 张卡的分类字段。
- 不提交、不推送、不创建 Release；按用户约束保留既有未提交改动。

## 3. 当前基线

- 文档 ID：`f92e29fa-899e-40aa-b72d-b505b1800995`
- revision：7178
- 标本卡：71
- 证据：695
- 区域：71
- 文本锚点：695
- 校验问题：0
- SQLite `integrity_check`：`ok`
- 外键违规：0
- 图版分布：FIGURE 4＝19、5＝7、6＝8、8＝14、9＝9、10＝11、11＝3

## 4. 已批准的关键决策

- 采用统一事件溯源模型，不建立平行表格数据库。
- 表格只标注非空单元格；空白不创建证据，也不解释为缺失或不存在。
- TABLE 1–3 的丰度保留原符号 `R/C/A`，图例写入证据，不转换为具体个数。
- TABLE 4 的 `x` 作为该组合下的出现记录；整行非空组合共同构成范围。
- 每个非空且唯一匹配的表格单元格创建 1 个区域和 1 条证据。
- 表格行按分类名匹配卡片；同名、近名或无法唯一匹配的行进入待复核列表，不自动挂卡。
- 重复提交按“卡片 + 表号 + 行 + 列”幂等去重。
- 完整 ZIP 使用分类目录，`state.json` 为回导权威快照，`events.jsonl` 保留事件历史。
- 回导采用“一致则跳过，冲突则拒绝”，不覆盖现有文档。
- 表格批标 UI 采用右侧面板布局。
- 批量保存使用原子 batch event 接口，底层复用现有事件溯源规则。

## 5. 架构概览

系统继续由现有 FastAPI、SQLite 事件存储、PDF 文档服务和原生前端构成。新增功能分为四个边界清晰的模块：

1. **表格定义与匹配**：提供 TABLE 1–4 的页码、列头、图例和预期行标签；生成卡片匹配候选。
2. **表格批标**：通过真实 UI 创建单元格区域和证据，支持单格与整行批量保存。
3. **完整包导出**：生成自包含 ZIP、权威状态快照、事件历史、派生文件和 manifest。
4. **完整包回导**：校验、暂存、冲突判断、事务写入和失败补偿。

所有业务写入必须经右侧内置浏览器真实 UI 完成；禁止用 `page.evaluate` 或 `fetch POST` 直接修改业务数据。GET 读状态允许。

## 6. 数据模型

### 6.1 表格单元格证据

每个非空单元格创建：

- 1 个 `region`：表示该单元格在表格页上的位置。
- 1 个 `evidence`：

```json
{
  "specimen_id": "<现有卡片 ID>",
  "source_kind": "chart",
  "chart_type": "table",
  "data_type": "table_cell",
  "value_json": {
    "table": "TABLE 1",
    "row": "Capnuchosphaera colemani",
    "match_key": "capnuchosphaera colemani",
    "column": "1",
    "value": "R",
    "page_no": 4,
    "legend": "R, rare (1-2)"
  },
  "source_note": "TABLE 1, PDF page 4, row Capnuchosphaera colemani, column 1"
}
```

区域保留：

- `page_id`
- `normalized_bbox`
- `pdf_bbox`
- `viewport_bbox`
- `rotation`

### 6.2 正文证据

正文补充使用现有文本锚点机制：

- `source_kind="text"`
- `data_type` 使用 `occurrence`、`locality`、`age_range` 等现有类型
- `text_anchor_id` 指向具体文本范围
- `value_json` 保存原文或结构化值
- `source_note` 保存 PDF 页码和上下文

### 6.3 幂等键

表格证据自然键：

```text
specimen_id + table + row + column
```

同一自然键已存在且值一致时跳过；值不一致时进入冲突复核，不静默覆盖。

## 7. 表格标注语义

### 7.1 TABLE 1–3

- 列头为 assemblage、conodont sub/zone 或 locality/sample 编码。
- `R`：rare，1–2。
- `C`：common，3–6。
- `A`：abundant，>6。
- 原符号写入 `value`，图例写入 `legend`。
- 空白单元格不创建区域或证据。

### 7.2 TABLE 4

- 列头为 assemblage 1、2a、2b、2c、3、4、5、6、7。
- `x` 表示该物种在对应 assemblage 出现。
- `-`、`?` 等符号按原文保留，并在 `legend` 或 `source_note` 中说明。
- 空白单元格不创建区域或证据。
- 不额外生成未经原文支持的总结性范围证据。

### 7.3 行匹配

1. 表格定义为每个 PDF 页码保存逐页列 bbox；`cell_bbox` 必须按行所在页码取列几何，禁止跨页取平均。
2. 从表格定义取得原文 `source_label` 和显式 `match_key`。
3. `match_key` 只用于属名+种名候选匹配；作者、限定信息和拼写近名不参与自动裁决。
4. 生成唯一候选时显示“可匹配”，但仍由用户在 UI 确认。
5. 多候选、近名、`match_key=None` 或缺失限定信息时进入“待复核”。
6. 证据中的 `row` 始终保存表格原文 `source_label`；未确认的候选不得写入。

## 8. 完整 ZIP 导出格式

ZIP 文件名使用原 PDF stem，例如：

```text
Carter & Orchard 2013 Carnian-Norian.zip
```

内部结构：

```text
<PDF stem>/
  manifest.json
  manifest.csv
  source/<原 PDF 文件名>.pdf
  data/state.json
  data/events.jsonl
  data/annotations.jsonl
  data/annotations-rlpe.jsonl
  data/specimens.csv
  data/evidence.csv
  data/geo_contexts.csv
  data/annotations.xlsx
  data/validation.json
  images/<现有图像文件名>.png
```

### 8.1 权威文件

- `state.json`：文档元数据、revision、全部卡片、证据、区域、文本锚点和地质上下文。
- `events.jsonl`：完整事件历史，保持原始事件 ID、顺序、base_revision 和时间戳。
- `source/*.pdf`：原 PDF。

### 8.2 派生文件

- `annotations.jsonl`：现有卡片中心 JSONL。
- `annotations-rlpe.jsonl`：现有 RLPE 适配导出。
- `specimens.csv`、`evidence.csv`、`geo_contexts.csv`：现有 CSV bundle。
- `annotations.xlsx`：现有 Excel 工作簿。
- `validation.json`：导出时校验结果。
- `images/*.png`：按现有区域裁切的图像。

### 8.3 manifest.json

至少包含：

- `format_version`
- `exported_at`
- `document_id`
- `filename`
- `title`
- `pdf_sha256`
- `page_count`
- `revision`
- `counts`
- `files`：相对路径、字节数、SHA-256
- `content_sha256`
- `geometry_schema`
- `images`：图像文件名、specimen_id、page_no、四类 bbox、region_id

统一内容摘要仅覆盖权威内容：

```text
content_sha256 = SHA256(canonical(state.json) + "\n" + events.jsonl + "\n" + pdf_sha256)
```

CSV、Excel、PNG 和校验报告不参与内容摘要，但必须通过逐文件 SHA-256 校验。

### 8.4 图像位置元数据

每张图像保存：

- `page_no`：1-based PDF 页码。
- `normalized_bbox`：`[x0, y0, x1, y1]`，左上原点，范围 0–1。
- `pdf_bbox`：PDF 用户坐标，左下原点，单位 point。
- `pixel_bbox`：导出 PNG 像素坐标，左上原点，单位 pixel。
- `viewport_bbox` 和 `rotation` 保留在区域状态中。

## 9. ZIP 回导流程

1. 接收 UI 上传的 ZIP，写入 D 盘临时目录。
2. 检查路径穿越、符号链接、加密包、解压后总大小和文件数量。
3. 校验 manifest 格式版本与必需文件。
4. 校验所有文件 SHA-256。
5. 校验 PDF 可读性、页数与 manifest 一致。
6. 校验 `state.json` 结构、对象计数和跨文件一致性。
7. 校验图像存在性、文件名唯一性和四类坐标一致性。
8. 校验事件 ID 唯一性及事件链可重放性。
9. 查询 `document_id`：
   - 不存在：进入写入流程。
   - 已存在且 `content_sha256` 一致：返回 `skipped`，零写入。
   - 已存在且摘要不一致：返回 `409 conflict`，零写入。
10. 暂存 PDF，在单个数据库事务中写入文档、状态和事件历史。
11. 文件系统写入或数据库提交失败时执行补偿清理。
12. 返回 `imported / skipped / rejected`、对象计数和错误明细。

## 10. API 设计

- `GET /annotations/export?format=full`：返回完整 ZIP。
- `POST /annotations/import`：接收完整 ZIP，返回导入报告。
- `POST /annotations/events/batch`：原子应用一组事件。
- `GET /annotations/documents/{document_id}/tables`：返回 TABLE 1–4 定义和匹配候选。

现有导出格式和 PDF 导入接口保持不变。

## 11. 界面设计

### 11.1 顶栏

- 保留“导入 PDF”。
- 新增“导入标注 ZIP”。
- 导出面板新增“完整标注 ZIP（含 PDF）”。
- 保留现有 JSONL、CSV、Excel、图像 ZIP 和 RLPE JSONL。

### 11.2 右侧表格批标面板

- 选择 TABLE 1–4。
- 选择 PDF 页码。
- 搜索并选择卡片。
- 显示匹配状态：唯一候选、多候选、待复核。
- 选择行、列和值。
- 显示图例和来源说明。
- PDF 对应单元格高亮预览。
- 操作：“保存单元格”“应用整行 x”“加入待复核”。
- 显示待保存数量和已保存数量。

### 11.3 底部证据面板

- 显示表格证据的表号、行、列、值、页码和图例。
- 支持跳转回表格页。
- 正文证据继续显示文本锚点来源。

### 11.4 ZIP 导入反馈

- 显示上传进度。
- 显示 `imported / skipped / rejected`。
- 显示文档 ID、revision、对象计数和错误明细。
- 失败时不关闭当前文档，不产生部分数据。

## 12. 错误处理与安全

- ZIP 路径穿越、符号链接、zip bomb、超额文件数直接拒绝。
- 所有文件哈希不一致直接拒绝。
- 状态、事件、PDF、图像或 manifest 不一致直接拒绝。
- batch 任一事件失败则整批回滚。
- 回导冲突不覆盖、不合并、不改 ID。
- 不在日志中输出 API key、令牌或敏感凭据。
- 临时文件、导出验证文件和可视化原型放在 `D:\rlpe_out\`。

## 13. 测试策略

### 13.1 单元测试

- manifest 生成与校验。
- SHA-256 与统一内容摘要。
- ZIP 路径穿越和大小限制。
- 坐标转换与图像元数据。
- 表格语义、空白策略和幂等键。
- batch 原子性。
- 冲突拒绝与幂等跳过。

### 13.2 集成测试

在临时数据库执行：

1. 从测试文档导出完整 ZIP。
2. 导入空数据库。
3. 逐项比较状态、事件、revision 和文件哈希。
4. 再次导入同一 ZIP，断言 `skipped` 且零写入。
5. 修改任一权威文件，断言 `409 conflict` 且零写入。
6. 损坏任一文件哈希，断言整包拒绝且无部分数据。

### 13.3 浏览器 E2E

- 真实 UI 上传 ZIP。
- 真实 UI 使用右侧面板保存单元格。
- 真实 UI 应用整行。
- 真实 UI 导出完整 ZIP。
- 验证导入报告和冲突提示。

## 14. 验收标准

- 现有 71 张放射虫卡不增不减。
- FIGURE 3、FIGURE 7 牙形石数据保持删除。
- 非空且唯一匹配的表格单元格全部有证据。
- 空白单元格不生成证据。
- 丰度符号保持原文，不转换为具体个数。
- 正文补充均有文本锚点。
- 完整 ZIP 包含原 PDF、JSON、Excel、CSV、图像、manifest 和事件历史。
- 每张图像有 PDF 页码和四类位置元数据。
- 完整 ZIP 可在空库无损回导。
- 重复回导零写入。
- 冲突回导零写入。
- 损坏包整包拒绝，无部分数据。
- Python 测试、Node 测试和浏览器 E2E 全部通过。

## 15. 备份与回滚

- 修改真实后端数据前，使用 SQLite backup API 生成一致快照。
- 覆盖 `backups/backend-latest.tar.gz` 并验证归档。
- 不依赖裸复制 SQLite 文件。
- 若补标注结果不符合预期，从最新备份恢复。
- 不提交、不推送、不创建 Release。
