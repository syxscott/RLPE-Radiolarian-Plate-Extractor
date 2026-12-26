# RLPE 人工标注工作台使用指南

本指南对应 RLPE 人工标注工作台第一版。按钮在未导入文档、页面仍在渲染或尚未选择标本时会按前置条件禁用；请先完成对应步骤，不要直接修改 SQLite 数据库。

## 1. 第一版范围与数据边界

第一版是纯单人标注工具，支持：

- 导入 PDF 并在页面上逐只框选标本；
- 建立标本卡，记录科、属、种、图版和图版内序号；
- 从正文、图注和图表中添加可回链到 PDF 页面的证据；
- 每张标本卡保存独立地质快照，并可从同文档其他标本复制分类、地质与证据；
- 自动保存、刷新恢复和离线草稿同步；
- 导出 JSONL、CSV、Excel、图像 ZIP 和 RLPE 适配数据。

第一版明确**不包含**复核、A/B 双标、仲裁、标注者切换、账号与权限、多人同时编辑、远程协作、AI 预填、自动物种识别或自动图表数字化。图像和图表证据以矩形框为主。

标注库与 RLPE job 分离：

- 标注页导入 PDF 只写入独立标注库，不创建 RLPE job，也不触发处理流水线；
- 标注库不是 RLPE job 目录，RLPE 的 `matches.jsonl`、`corrections.jsonl` 不会被直接改写；
- RLPE 导出是只读适配器，只把标注结果映射为 RLPE 字段；
- 新界面已移除「已核对图像」勾选控件；历史 `image_verified` 值仍保留在导出中，新人工创建标本卡不代表已完成图像核验。

## 2. 启动服务

### 2.1 环境与命令

需要 Python 3.11 及以上版本，并安装 Web 服务依赖。在仓库根目录执行：

```powershell
conda run -n dev python bin/run_web_server.py
```

Linux/macOS 使用同一命令。发行 wheel/sdist 也包含 Web 资源与指南；安装 `service` extra 后，可在任意目录启动：

```powershell
conda run -n dev python -m uvicorn rlpe.api.app:app --host 127.0.0.1 --port 8000
```

安装后的资源位于 Python 前缀的 `share/rlpe/web`，指南位于 `share/rlpe/docs/guides`，无需克隆仓库。启动后打开：

- RLPE 主 Web：<http://localhost:8000/>
- 人工标注工作台：<http://localhost:8000/web/annotation.html>
- OpenAPI 结构：<http://localhost:8000/openapi.json>（当前 CSP 未加载 Swagger UI，`/docs` 不可用）

常用环境变量：

| 变量 | 默认值 | 说明 |
|---|---:|---|
| `RLPE_HOST` | `127.0.0.1` | 监听地址；非 loopback 地址必须同时设置 API Key |
| `RLPE_PORT` | `8000` | 监听端口 |
| `RLPE_MAX_UPLOAD_MB` | `100` | 单个 PDF 上传上限，单位 MB |
| `RLPE_API_KEY` | 空 | 服务端 API 访问密钥；见下一节 |

从仓库根目录运行时，标注 PDF 和事件库默认位于：

```text
service_work/_annotations/documents/
service_work/_annotations/annotations.db
```

不要把这些文件当作 RLPE job 产物，也不要用文本编辑器直接修改 `annotations.db`。

### 2.2 API Key 配置

服务端 `RLPE_API_KEY` 与 LLM 服务商 Key 是两回事：前者保护 RLPE Web API，后者用于云端模型抽取。纯人工标注不需要 LLM Key。

PowerShell 示例：

```powershell
$env:RLPE_API_KEY = '<replace-with-a-long-random-secret>'
conda run -n dev python bin/run_web_server.py
```

浏览器端配置步骤：

1. 打开 RLPE 主 Web <http://localhost:8000/>；
2. 进入「设置 → API 访问密钥」；
3. 填入与服务端 `RLPE_API_KEY` 完全相同的值并保存；
4. 在同一浏览器、同一站点地址下打开人工标注工作台。

主 Web 会把密钥保存到浏览器 `localStorage` 的 `rlpe.apiAccessKey`，标注页读取它并以 `X-API-Key` 请求头发送。不要把密钥放进 URL。若服务端未设置 `RLPE_API_KEY` 且仅监听本机回环地址，浏览器端留空即可。

## 3. 导入 PDF

1. 在标注页顶部点击「选择 PDF」，选中文件后点击「导入 PDF」；
2. 等待上传和首页渲染完成；
3. 在左栏文档树中选择页面，或使用页码、上一页/下一页控件；
4. 使用放大、缩小和「适合宽度」调整画布。

导入只存储 PDF，不会启动 RLPE 提取任务。仅支持有效、未加密的 PDF；默认单个文件不得超过 100 MB。文档树优先显示从 PDF 元数据或首页排版提取的论文标题，提取失败时回退原文件名；内部 UUID 不再作为可见文档名。

数字 PDF 会显示可选中的文本层。扫描 PDF 可能没有可信文本层，此时应使用框选工具圈出文字区域并手动录入内容；OCR 仅作为定位辅助，不自动判断语义，也不自动生成标注。

## 4. 标本卡

1. 选择「框选」工具，在 PDF 页面上拖出一个矩形；
2. 系统创建一张标本卡，自动切回「选择」工具，并在左栏「文档标本」列表中显示页码；跨页后列表仍保留，点击卡片可跳回对应页；
3. 新建成功后可直接拖动 PDF 选框上的 8 个缩放手柄；拖动角点或边中点并松开即可微调标本框，坐标会自动保存。需要继续框选下一只标本时，重新点击「框选」；
4. 在右栏「图版/地层数据」中填写或修订标本信息。检查器字段与文本证据类别一一对应：
   - 分类与图版：命名人 `author`、科 `family`、属 `genus`、种 `species`、图版 `figure_label`、图版内序号 `specimen_number`；
   - 地质与出现信息：出现层位 `occurrence`、地层组 `geo_formation`、段 `geo_member`、层 `geo_bed`、样本号 `geo_sample`、国家 `geo_country`、地区 `geo_region`、地点 `locality`、岩性 `lithology`、经度 `geo_longitude`、纬度 `geo_latitude`、年代（阶）`geo_stage`、备注 `geo_notes`；
   - 其他证据信息：比例尺 `scale_value` 与单位 `scale_unit`（纳米 `nm`、微米 `μm`、毫米 `mm`，默认微米）、测量值 `measurement`、表格单元格 `table_cell`、其他 `other`；
5. 在「我来自哪里」填写并保存该标本卡自己的地质快照；
6. 在「证据在哪里」查看图注、正文和图表证据。

一个 panel 只是分组；panel 内每一只标本应分别框选并建立一张卡。同一图版内的不同标本通过“图版序号”区分。左栏标签优先显示属种（例如 `Genus species`）；未填写属种时显示 `图版4 序号1`，图版和序号都未填写时显示 `未命名 未命名`。属种输入和证据回填都会立即刷新标签。旧版 `taxon`、`age_range`、`taxon_verbatim` / `taxon_normalized` / `rank` / `qualifier` / `morphotype` 数据仍保留读取与导出，但新界面不再展示或要求这些字段。重复框选会弹出确认框，可选择“合并到已有标本”“保留为新标本”或“取消”；合并不创建新区域/标本卡，保留会创建，取消不产生事件。

新界面已移除「已核对图像」勾选控件；历史 `image_verified` 值仍保留在导出中。

## 5. 文本与图表证据

### 5.1 文本证据

1. 选中目标标本卡；
2. 选择「文本」工具，在 PDF 文本层上拖动选中文字；若浏览器拖选不可用，单击目标文本片段也可打开证据卡；
3. 在弹出卡中选择数据类型并填写具体数值；数据类型与检查器字段一致，支持命名人、科、属、种、图版、图版序号、出现层位、组、段、层、样品、国家、地区、地点、岩性、经度、纬度、年代（阶）、备注、比例尺、测量值、表格单元格和其他；
4. 按需填写单位、限定词和来源备注；
5. 选择挂载目标：当前标本卡；
6. 保存后，在底部「证据」面板查看页码、区域和文本摘要，并可回链定位。

文本证据会记录 PDF 页、文本内容、字符范围和选区边界。保存任意一类文本证据时，都会立即把值回填到检查器的对应字段；字段已有值会被新证据覆盖，同时清理旧输入草稿并刷新界面。比例尺会同时回填数值与单位，空单位或非标准单位按微米处理；经度、纬度会转为数字。`locality` 保留原文，不自动拆分国家、地区或坐标；地质字段回填到地质快照，若旧卡仍引用共享地质数据，会先复制为当前标本的独立快照，避免改动其他标本。扫描页没有可信文本层时，改用矩形框选后手动输入，并把它视为低可信来源。

底部「实体、关系与证据」面板统一使用中文标签。证据条目可点击回链定位；右侧「删除」按钮需二次确认。删除证据后，若其区域或文本锚点已不被标本卡或其他证据引用，会自动一并清理；仍被共享的对象会保留。离线删除会进入本地事件队列，恢复网络后自动同步。

### 5.2 图表证据

图表证据使用与标本标注相同的「框选 → 类型 → 值」流程：

| 图表预设 | 框选对象 | 数据类型 | 主要字段 |
|---|---|---|---|
| 地层范围图 | 范围条、点或带 | `age_range` / `occurrence` | `start`、`end`、`unit`、`uncertainty` |
| 地图 | 采样点或区域 | `locality` / `coordinates` | `lon`、`lat`、`place`、`CRS` |
| 散点/曲线 | 点、线段或数据标记 | `measurement` | `x`、`y`、`value`、`unit`、`series` |
| 表格/热图 | 单元格或标记格 | `table_cell` | `row`、`column`、`value`、`unit/symbol` |

图表值由人工填写；第一版不进行自动数字化，也不强制坐标轴校准。

## 6. 地质数据与标本复制

### 地质数据

- 每个标本卡直接保存自己的地质快照（`geo_context_snapshot`），字段为地层组、段、层、样本号、国家、地区、经度、纬度、年代（阶）、备注。
- 编辑即按标本卡保存；旧文档中仍引用 `geo_context_id` 的卡片可只读显示与导出，首次手工编辑时会弹确认并转为独立快照，证据自动回填地质字段时会直接复制为独立快照以避免影响其他标本。

### 从其他标本复制

- 选中目标标本后点击检查器顶部「从其他标本复制…」，选择同文档源标本并确认。
- 复制命名人、科/属/种、比例尺、全部证据对应字段、全部地质字段与证据条目；不复制图版、序号、`region_id`、`page_id` 与图像核验状态。
- 目标已有内容时确认后覆盖分类与地质字段，证据追加；复制出的证据新 ID，但共用源证据的 `region_id` / `text_anchor_id`。

## 7. 自动保存与离线恢复

第一版采用两级保存：

1. 每次界面修改立即写入浏览器 IndexedDB 草稿；
2. 停止修改约 800 ms 后，将标注事件同步到服务器 SQLite；
3. 服务器校验 revision 并追加事件，界面显示保存状态。

常见状态包括「保存中」「已保存」「保存失败」「待同步」「离线」和「revision 冲突」。页面刷新时先读取本地草稿，再与服务器状态合并；网络恢复或页面重新可见时会重试同步。出现 revision 冲突时，状态栏会显示「丢弃冲突并重新加载」；点击后需二次确认，只会丢弃该文档的本地待同步事件，保留服务端状态和输入草稿。

注意事项：

- 离线修改会保留在当前浏览器的本地草稿中，恢复网络后自动重试；
- 本地草稿与浏览器、用户配置和站点来源绑定，清除站点数据可能丢失尚未同步的修改；
- 遇到 `stale_revision` 冲突时，不要强行覆盖；先刷新查看服务器状态并核对本地草稿，或使用状态栏的「丢弃冲突并重新加载」恢复服务端状态；
- 导出只包含已同步到服务器的状态，不能作为未同步草稿的备份；导出前确认状态为「已保存」。

## 8. 导出

导出前先处理实时校验问题，例如缺少图像区域、无效年代阶、经纬度越界或图表值缺失。导出失败不会清空当前标注。

| 格式 | 内容 |
|---|---|
| JSONL | 一行一张标本卡，包含文档、页面、区域、科属种、图版信息、全部证据对应字段、地质快照、全部 Evidence、`image_filename`、时间戳和 revision |
| CSV | `specimens.csv`、`evidence.csv`、`geo_contexts.csv` 三个表（ZIP 包）；specimens 行含全部证据对应字段与 `image_filename` |
| Excel | 包含 specimens、evidence、geo_contexts 三个 sheet；specimens 行含全部证据对应字段与 `image_filename` |
| 图像 ZIP | 按标本区域裁剪的 PNG 与 `manifest.csv` |
| RLPE 适配 | 输出可通过 `PanelRecord` 校验的记录，并在 `metadata.llm_diagnostic` 保留 source、page、region、evidence 等溯源信息 |

论文来源 `source_paper` 由导出时根据当前 PDF 文件名自动生成，例如 `feng2007.pdf` 对应 `feng2007`，不需要人工填写。JSONL、CSV、Excel 和 RLPE 导出都会使用该值。

### 导出图像 ZIP

- 导出面板可填写「作者20xx」，默认由 `GET /annotations/documents/{id}/citation` 从 PDF 首页作者行与年份提取，失败时回退文件名 stem。
- 图像导出调用 `GET /annotations/export?document_id={id}&format=images&author_year=...`，ZIP 含按标本区域裁剪的 PNG 与 `manifest.csv`。
- 文件名格式 `属名_种名_作者20xx_plate1_01.png`：`Plate 1→plate1`、`Figure 4→fig4`、无前缀数字→`plateN`；缺属种 `indet`/`sp`；序号补零两位、空值同图版自动顺延；重名追加 `-2`、`-3`。
- JSONL / CSV / Excel 的 specimens 行新增 `image_filename` 列。

### 导出相关 API

| 方法与路径 | 说明 |
|---|---|
| `GET /annotations/documents/{document_id}/citation` | 返回 `author_year`、`authors`、`year` 与 `source`，用于预填导出作者年份。 |
| `GET /annotations/export` | `document_id` 必填；`format` 为 `jsonl`、`csv`、`xlsx` 或 `images`；可选 `author_year`。`format=images` 返回图像 ZIP。 |
| `POST /annotations/export/rlpe` | 只读生成 RLPE 适配 JSONL。 |

RLPE 适配导出是只读操作，不写回独立标注库，也不覆盖 RLPE job 文件。其关键约束为：

- 历史 `image_verified=true` 值仍按原值输出；新界面不再提供「已核对图像」勾选控件；
- `bbox` 只接受显式、有效的整数图像像素角点坐标；
- normalized 0–1 坐标和 PDF points 不会被直接当作 PanelRecord 的 `bbox`；
- 无法提供有效像素 bbox 时输出 `null`，原始 region 坐标保留在 `metadata.llm_diagnostic.region` 中。

## 9. 常见错误

| 现象 | 原因 | 处理 |
|---|---|---|
| `403 Invalid API key` | 服务端设置了 `RLPE_API_KEY`，浏览器未提供或提供错误 | 在主 Web「设置 → API 访问密钥」填入相同密钥并保存 |
| 非 loopback 启动被拒绝 | 绑定 `0.0.0.0` 等地址时未设置 API Key | 设置 `RLPE_API_KEY`，或改回 `127.0.0.1` |
| `413` 或文件超过上限 | PDF 超过 `RLPE_MAX_UPLOAD_MB` | 压缩或拆分 PDF，或由管理员调整上传上限 |
| 提示 `only PDF is supported` / `invalid PDF` | 文件不是 PDF、损坏或加密 | 重新导出为有效、未加密的 PDF |
| PDF 页面渲染失败 | 文件页面异常、vendor 资源缺失或浏览器渲染问题 | 重试页面；检查 `web/vendor` 是否完整；换用数字 PDF 验证 |
| 文本无法选中 | 扫描页没有可信文本层，或浏览器拖选不可用 | 有文本层时单击文本片段；扫描页使用框选后手动录入，不依赖 OCR 自动判定 |
| 图表/导出按钮禁用 | 尚未导入文档、页面仍在渲染，或尚未选择标本 | 先完成导入与加载，并选择目标标本卡 |
| 一直显示「保存中」或「离线」 | 服务器不可达、网络断开或请求失败 | 保持页面打开，检查服务与网络；恢复后会自动重试 |
| `stale_revision` | 服务器已有更新，当前事件基于旧 revision | 刷新页面核对状态，或点击「丢弃冲突并重新加载」并确认；导出仅含已同步状态，不能备份未同步草稿；不静默覆盖 |
| IndexedDB 不可用 | 浏览器禁用存储或处于受限隐私模式 | 允许站点存储，或更换浏览器；同步完成前不要清除站点数据 |
| 导出校验提示 `invalid_stage` | 年代不是二叠纪—三叠纪 16 个阶之一 | 在年代下拉框选择正确的中英文阶标签 |
| 导出校验提示 `invalid_longitude` / `invalid_latitude` | 经纬度不是数字或超出范围 | 填写 -180～180 的经度和 -90～90 的纬度 |
| 导出校验提示缺少图表值 | 图表证据未填写对应值字段 | 按预设补齐 `start/end`、坐标、测量值或表格单元格值 |

## 10. 推荐操作顺序

1. 启动服务并配置 API Key（如启用）；
2. 导入 PDF，确认页面和文本层正常；
3. 逐只框选标本并填写分类信息；
4. 为标本添加文本和图表证据；
5. 为每张标本卡保存地质快照；需要时从同文档其他标本复制；
6. 处理校验问题，确认显示「已保存」；
7. 刷新页面检查数据仍在；
8. 导出 JSONL/CSV/Excel 或图像 ZIP；需要 RLPE 适配时再生成适配文件并核对 `image_verified` 与 `bbox`。
