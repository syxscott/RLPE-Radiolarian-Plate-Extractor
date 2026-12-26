# RLPE — Radiolarian Literature Plate Extractor

放射虫文献图版提取流水线：从已发表文献 PDF 中提取图版（plate）、切分
panel、识别拉丁学名，并建立 panel–label–species 对应关系；同时抽取地质
年代（ICS 数值年龄）、产地坐标、比例尺、分布表与形态学描述，导出为
JSON / CSV / Excel / Darwin Core Archive。

> **状态声明（诚实优先）**：本项目的工程框架与溯源体系达到科研辅助工具
> 水准，但**物种–panel 对应的准确率尚未经过人工核验基准的正式标定**
> （见[评估真相](#评估真相)一节）。当前定位是**需要专家审校的高效预标注
> 器**，所有产出数据请配合 GUI/浏览器的审校流程使用。

---

## 目录

- [真实能力一览](#真实能力一览)
- [快速开始](#快速开始)
- [提取哪些数据](#提取哪些数据)
- [架构总览](#架构总览)
- [常用 CLI 参数](#常用-cli-参数)
- [Web 界面与 API](#web-界面与-api)
- [评估真相](#评估真相)
- [发布链与验证闸门](#发布链与验证闸门)
- [已知限制](#已知限制)
- [数据标注指南](#数据标注指南)
- [开发与测试](#开发与测试)

---

## 真实能力一览

以下数字全部来自本仓库内可复现的测试（非宣传值）：

| 维度 | 实测结果 | 来源 |
|---|---|---|
| 物种精确度 | **98%**（51 个提取物种中 50 个可在原文核验） | 2026-09-06 25 篇随机覆盖测试 |
| 论文级产出率 | **36%**（9/25）；在"确有文本层图注的图版论文"子集中 **~56%**（9/16） | 同上 |
| panel 召回 | 文本层良好的论文 ~81%；全页扫描版图版 **0**（不支持） | 3 篇深度对照 + 25 篇测试 |
| 地质年代 | ICS 2023 数值区间映射（如 Early Jurassic → 174.7–201.4 Ma） | `stratigraphy.py` 内嵌年代表 |
| 比例尺 | 三源合并（caption/OCR/视觉线段）+ 2x–10x 分歧检测 | v18 产物 641/913 行有值 |
| 成本 | 取决于所选服务商（F17 起不再内置价格表，仅统计调用次数与 token） | — |
| 物种幻觉率 | ~2%（1/51） | 同上 |

**明确不支持/已知短板**（详见[已知限制](#已知限制)）：

- 全页扫描版图版（日刊老文献常见，如 Motoyama 1998）——OD 提取不到
  文本层图注，当前整篇为 0；
- 分子系统/综述类论文的图（进化树、地图）会被正确地不产出 panel；
- LLM Stage 2 偶发把真图版误判为 diagram（Munasri 案例待修）。

---

## 快速开始

### 安装

```bash
pip install -e .
# 可选依赖（按需）：
pip install 'anthropic>=0.40,<0.50' python-dotenv   # Anthropic 兼容云端 API
pip install 'paddleocr>=2.7,<2.8' 'paddlepaddle>=2.6,<2.7'    # OCR（或 easyocr；版本与 requirements.txt/environment.yml 一致）
pip install opendataloader-pdf                       # OD 前端（需 Java 11+）
```

### 方式一：Web 界面（推荐非技术用户）

```bash
python bin/run_web_server.py    # 访问 http://localhost:8000
```

拖拽上传 PDF → 配置参数 → 实时进度 → 结果审查 → Excel 导出。
LLM API 失败时会弹出四选一回退菜单（llm / rules / stop / retry）。

### 方式二：CLI

```bash
# 推荐：OpenDataLoader 前端 + Anthropic 兼容云端 API（多模态）
python -m rlpe \
  --pdf-dir data/pdfs --work-dir work/run \
  --use-opendataloader \
  --use-llm --llm-backend anthropic \
  --llm-base-url https://api.minimaxi.com/anthropic --llm-model MiniMax-M3 \
  --i-understand-data-leaves-my-machine --data-outbound-policy api_full \
  --llm-enhanced-mode --use-geo-vision \
  --export-jsonl work/run/matches.jsonl
```

关键行为说明：

- `--use-llm --llm-backend anthropic` + `.env` 中的
  `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL`
  （或在 Web/GUI 的「API 配置」页保存多套供应商预设并随时切换——
  MiniMax、DeepSeek、Kimi 等各存一套，写入 `~/.rlpe/llm_api.json`，
  Web / 桌面端 / 命令行三端共用；CLI 可用 `--llm-profile 名称`
  单次启用某套预设）
  即启用云端 LLM——任意 Anthropic 兼容服务商均可（MiniMax、DeepSeek、
  Kimi、OpenRouter 等）；无 key 时自动退化为正则抽取（质量大幅下降）。
- `--llm-enhanced-mode` 启用 LLM 五阶段引擎；`--use-geo-vision`
  /`--llm-stage-6` 会隐式启用引擎，无需再传。
- `--data-outbound-policy` 默认 `api_redacted`（缩略图+脱敏 caption）；
  `api_full` 需要环境变量 `RLPE_DATA_OUTBOUND_OPT_IN=1` 显式同意。
- 断点续跑：每篇论文写 `_checkpoints/<paper_id>.done`；零行论文会
  发出 `_ingestion_zero_rows` 警告 stub（进入 `run_output.warnings`），
  删除对应 checkpoint 即可强制重试。

### 方式三：桌面 GUI

```bash
python main.py        # 或 rlpe-gui
```

PySide6 界面：运行/队列/结果三视图，结果页支持图片预览 + bbox 叠加 +
"Mark verified" 人工核验回流（经同一 API 写入 corrections.jsonl）。

### 方式四：Docker

```bash
docker build -t rlpe:dev .
docker run --rm -p 8000:8000 rlpe:dev
```

---

## 提取哪些数据

一次运行的规范产出（`run_output.json`，schema v1.4.0，
`schemas/rlpe-v1.4.0.json`）：

| 数据类 | 内容 | 可靠性 |
|---|---|---|
| **Panels** | panel 裁剪 PNG + bbox + label + 物种 + Wilson 95% CI + `image_verified` 人工核验位 + 四元 panel-id 溯源（caption/printed/index/canonical） | 核心，精确度高、召回随论文格式波动 |
| **Taxa** | verbatim/规范名、属+种拆分、cf./aff. 限定词、命名权威、科/目/纲（PaleoDB，opt-in）、ICZN | 高 |
| **Geology contexts** | age + ICS 数值区间（ma_top/base/mid）、Formation/Member/Group、岩性、biozone、古环境/氧化还原/化学地层/沉积相 | 规则+词表，可用 |
| **Localities** | 地名、国家、现代经纬度（来源三标注：正则/国家质心/PaleoDB） | 中（国家质心是不确定度 25km 的回退） |
| **Paleo coordinates** | Euler 极旋转古纬度（内置近似表或外接 GPlates 文件） | 中低（模型粗近似，诚实标注 `embedded-approximate`） |
| **Scale bars** | 数值+单位+um_per_px，三源合并 + 分歧警告 | 高 |
| **Samples** | 样品号（caption 正则，含 `B_DP2` 类带下划线码） | 高 |
| **Range charts** | 逐物种延限（FAD/LAD、Ma 轴）+ biozone（需 API key） | 中（有真实论文验证） |
| **Morphology**（opt-in `--llm-stage-6`） | 壳形/尺寸/孔/刺/口围结构化描述 | 中（null ≠ false 契约） |
| **Knowledge graphs** | 物种–样品–地质–产地关系图 | 规则构建 |
| **Provenance** | pipeline 版本、git commit、config 快照、输入 SHA256、UTC 时间戳 | 每次 run 强制 |

导出通道：JSONL（行级 `matches.jsonl`）、JSON（`run_output.json`）、
CSV、Excel 5-sheet、Darwin Core Archive（GBIF/PBDB 可载入）。

---

## 架构总览

```
PDF ──┬─ OpenDataLoader（默认推荐，进程内，含文本层图注配对）
      │    └─ 空图注 OCR 兜底 + 孤儿图版页 OCR 抢救（乱码/扫描容错）
      └─ GROBID（需服务，TEI 路径）
            （两者互为回退，深度守卫防循环，cap=4）
  ↓
逐 figure 处理（_process_region，三引擎并行）：
  1. LLM-first（默认）：一次 LLM 视觉调用直出全部 panel + 物种
  2. LLM 五阶段：caption 结构化 → 图版分类 → 视觉 bbox → 逐panel匹配 → 自批判
  3. 经典 CV：SAM2（若可用）/ OpenCV 分割 → OCR → 规则匹配
  ↓
富化链：cross-figure 链接 → 分布表地质回链 → 地图桥接 → geo vision
        → Stage3 bbox crops → Stage4.5 逐panel物种 → 多图版富集
        → Stage6 形态学 → 跨图链接器（sample/locality/LLM 四策略）
  ↓
_finalize_rows：去重 → stub/非法行过滤 → canonical/sample 盖章
        → paleo 富化 → 人工修正回放
  ↓
matches.jsonl + run_output.json（schema v1.4.0）→ 导出器族
```

### 代码边界（2026-12-21）

- `pipeline.py`、`semantic_engine.py`、`api/app.py` 是兼容 facade；稳定导入路径和
  monkeypatch 入口保持不变，真实实现位于 `_pipeline/`、`_semantic_engine/` 与 `api/`。
- `_pipeline/` 按 ingestion、detection、semantic orchestration、finalize、runtime 等职责拆分；
  `semantic_*` 只编排 LLM/经典路径，caption 解析与模型调用归 `_semantic_engine/`。
- `_semantic_engine/` 持有 prompt、caption regex、stage、enrichment 与公共类型；
  `_llm_backends/` 按 provider 适配器拆分；OD 解析与格式转换分别位于 `_opendataloader/`、
  `_converters/`。
- 其余核心业务也按职责下沉：地质/分类/地层/关联位于 `_geology/`、`_taxon/`、
  `_stratigraphy/`、`_association/`；古地理/延限图/图像处理位于 `_paleo_reconstruction/`、
  `_range_chart/`、`_segmentation/`、`_ocr/`；CLI 与桌面 GUI 分别位于 `_cli/` 和
  `gui/_results/`、`gui/_jobs/`、`gui/_settings/`、`gui/_run/`、`gui/_main_window/`。
  对应的原模块仍保留为兼容 facade。
- API 的进程内状态由 `api/state.py::ApiRuntimeState` 显式持有，并暴露为
  `app.state.rlpe_runtime`。它仍是**单进程状态**，不是跨 worker 的共享作业存储。
- 实现模块通过各自的 `_compat` 桥接解析 facade 符号。facade 在**首次使用时绑定一次**
  （不是每次访问都重新 import），因此 `monkeypatch.setattr(<facade>, name, ...)` 依旧
  能作用到被搬走的实现；同时实现模块可被单独 import，不与 facade 形成导入期循环。
- mixin 之间共享的成员（`config`、`_emit_progress`、`_services` 等属性，以及由兄弟
  mixin 提供的同名方法）在各 mixin 自己的 `if TYPE_CHECKING:` 块里显式声明，类型检查
  因此仍然可见；运行时不创建任何类属性，组合顺序与 MRO 不变。CI 的 `mypy src/rlpe/`
  门在同等环境下 0 错误。

---

## 常用 CLI 参数

以下旗标经过真实性审计（2026-09-06，逐个追踪到行为）：

| 类别 | 旗标 | 说明 |
|---|---|---|
| 前端 | `--use-opendataloader` | OD 进程内前端（推荐）；不开则走 GROBID |
| LLM | `--use-llm --llm-backend anthropic\|llamacpp\|ollama\|transformers` | 后端选择；`--llm-*` 族配置云端（旧 `--MiniMax-*` 拼写仍作为隐藏别名可用） |
| LLM | `--llm-max-concurrent / --llm-max-retries / --llm-thinking-budget` | 并发/重试/思考预算 |
| LLM | `--llm-enhanced-mode`；`--use-llm-stage3`；`--llm-per-panel`；`--llm-multi-plate-enrich`；`--llm-stage-6`；`--llm-disable-stage N` | 五阶段与扩展阶段开关（前三者隐式启用引擎） |
| 地质 | `--use-geo-vision`（隐式启用引擎）；`--use-geology-llm`；`--use-paleodb --paleodb-offline` | 地质视觉/关系抽取/PaleoDB 分类补全 |
| OCR | `--ocr-backend paddleocr\|easyocr --ocr-lang` | 主 OCR；OD 路径另有 config-only 键 `od_use_ocr` |
| 可复现 | `--deterministic --deterministic-seed N` | temperature=0 + RNG 播种（2026-09-06 接线修复） |
| 性能 | `--num-workers`（1-32）`--render-dpi` | 并发与渲染精度 |
| 高并行 | `--batch-worker-memory-mb`（默认 2048）`--llm-global-max-concurrent`（默认 0=关）`--batch-spawn-stagger-sec`（默认 -1=auto） | 8-16 worker 护栏，见下节 |
| 导出 | `--export-csv / --export-json / --export-jsonl` | 三通道独立触发 |
| 数据合规 | `--data-outbound-policy api_redacted\|api_full\|local_only` + `--i-understand-data-leaves-my-machine` | 出站策略（默认 api_redacted） |
| 视觉 | `--use-yolo-figures [--yolo-model-path]`；`--od-panel-detector opencv\|yolo`；`--sam2-checkpoint` | YOLO 图版检测 / panel 检测器选择（yolo = E2 训练权重）/ SAM2 分割 |
| 流程 | `--no-llm-first`；`--resume`；`--no-cross-figure-linker` | 禁用 LLM-first / 断点续跑 / 禁用跨图链接器（2026-09-07 接线） |

<details>
<summary>已修复的虚假旗标（历史记录）</summary>

- `--deterministic`：实现存在但零调用——2026-09-06 接线修复；
- 裸 `--use-yolo-figures`：空路径覆盖默认值导致必炸 ValueError——已回退默认权重；
- `-q/--verbose`：只调了 `rlpe.cli` logger（无任何输出）——已改为包级 logger。

</details>

### 高并行批量提取（可选，面向高性能机）

`--batch-isolation subprocess`（默认）下每篇论文在独立 `python -m rlpe.worker`
进程中运行，`--num-workers N` 就是并行进程数，上限 32。2026-09-13 起为 8-16
worker 场景提供三道护栏（均可选，默认行为不变）：

| 护栏 | 默认 | 作用 |
|---|---|---|
| `--batch-worker-memory-mb` | 2048 | 启动时按 `min(num-workers, 0.8×总内存/估算)` 压低 worker 数（每 worker 实测 1.5-2.5 GB：torch+OCR+SAM2+LLM）；`0` 关闭 |
| `--llm-global-max-concurrent` | 0（关） | 把 LLM API 并发预算按 `全局/worker 数` 分摊到各 worker，避免 16×8=128 并发请求触发限流 |
| `--batch-spawn-stagger-sec` | -1（auto） | 初始 worker 错峰启动（auto：≥8 worker 时 15s，否则 0），避免 N 个 torch/OCR/SAM2 同时初始化 |

共享结果日志（`work/manifests/matches.jsonl`）已加跨进程文件锁，Windows 多进程
追加不再可能撕裂行；resume 合并对单个坏行容错（跳过并告警，不再整份丢弃）。

内存估算公式：`可开 worker 数 ≈ 0.8 × 总内存GB / 单worker估算GB`。
32 GB / 14 线程（如 Ultra 5 225H）→ 约 8-12 worker；64 GB 高性能机可直接
`--num-workers 16 --llm-global-max-concurrent 32`（`clamp_torch_threads: 1`）。

---

## Web 界面与 API

FastAPI 服务（`bin/run_web_server.py`）的实时端点清单见运行中的
`/openapi.json`；`docs/api/openapi-1.1.0.json` 是静态快照，可能不包含最新标注 API。
核心端点：

- `POST /jobs/upload` → `GET /jobs/{id}/status`（轮询）→ `GET /jobs/{id}/result`
- `GET /jobs/{id}/stream`（SSE）/ `WS /ws/jobs/{id}`（服务端健全，前端暂用轮询）
- `GET /jobs/{id}/export.xlsx`（5-sheet，panels/geology 过滤真实生效）
- `GET/POST /jobs/{id}/llm-fallback`（API 失败人工决策弹窗）
- `POST /review/correction`（人工核验回流：翻转 `image_verified` 位 +
  corrections.jsonl 持久化，GUI 与 Web 共用）
- `GET /system/llm-status`、`POST /system/test-llm`
- 人工标注工作台（`/web/annotation.html`）：独立于 RLPE job 的纯单人标注入口，
  使用与导出说明见 [ANNOTATION_WEB.md](docs/guides/ANNOTATION_WEB.md)。

发行 wheel/sdist 默认包含 `web/` 与 `docs/guides/*.md`。非源码安装时，资源位于
Python 前缀的 `share/rlpe/`；安装 `service` extra 后可用
`python -m uvicorn rlpe.api.app:app --host 127.0.0.1 --port 8000` 启动。

安全：可选 `X-API-Key`、CORS 默认仅 loopback、非 loopback 绑定强制
设 key、上传 100MB 上限、路径穿越防护。

---

## 评估真相

**本节是本项目最重要的诚实声明。**

1. **string-match F1 ≠ 真实准确率**。当前 gold 集（9 篇 612 panels）由
   caption parser 自产，衡量的是解析器自洽性。2026-09-02 重测证明：此前
   声称 F1=0.84 的 checkpoint，无 gold 辅助的端到端 image-verified F1 仅
   **0.075**（train 0.097 / test 0.0，见 `docs/baselines/v19_re-measured.md`）。
2. **人工核验 gold 通道（2026-11-01 接线）**：`data/gold_manual/` 存有
   9 篇论文 721 个真人 image-verified panel（此前躺在库里未接入任何
   评估代码）。`scripts/eval/evaluate.py --gold-manual data/gold_manual/`
   现在输出双栏报告：caption-gold F1（自洽性）与 manual-gold F1
   （人工一致性，经印刷图版序号对齐）。对冻结快照的实测：
   caption-gold F1_micro=0.887 / manual-gold F1_micro=0.798、
   panel_match=0.820——**两者 9 个百分点的差距就是自洽性通胀的实测值，
   发表引用请用 manual-gold 数字**。扩展人工标定集仍是产出可发表
   精度上界的前提（见下方路线）。
3. **本轮修复后的定位数字**来自 25 篇随机覆盖测试（seed=88）：
   论文级产出率 36%、物种精确度 98%、panel 召回为最大短板。
   **这些数字同样未经人工 image-verified 基准标定**（该测试的报告
   `work/coverage25/` 未入库，重构脚本见 W1 计划）。
4. 评估工具链：`scripts/eval/evaluate.py`（string F1 + `--gold-manual`
   人工 gold 双栏）、`scripts/eval/evaluate_image_verified.py`（EasyOCR
   图像验证）、`scripts/eval/run_research_eval.py`（5 折 + bootstrap CI）。
5. 每份评估报告强制嵌入 `gold_provenance` 免责声明。

---

## 发布链与验证闸门

**只有 `production/ops/run_release.py` 产出的 GBDB 上传包是"机器验证通过"的。**
其他一切导出——核查工作簿的默认全量表、`gbdb_export.py --allow-unverified`、
CSV / DwC-A——都是供人工复核的材料，不是已验证数据。

这条链为什么存在（2026-11-24 整体核查的结论）：验证层建好之后并没有接进
生产流程。`emit_band` 只有一个人没人调用的脚本在读，真正的上传包按旧的
tier 规则导出，金丝雀从未被调用过——而且它读错了字段，从来不可能 PASS。
放行规则本身是"任意两个通道确认"：一个错配的图板凭"坐标在该国境内 + 物种
地史区间与行时代重叠"就能自动放行，而没有任何一条通道独立核实过"这块图板
画的是不是这个种"。

链条（任何一步失败即停；零条放行不算发布；`annotate` 不是发布策略）：

```
matches.jsonl（+ matches_table_occ.jsonl）
  → verify      --policy standard|strict，必须显式
  → consensus   第二模型复读每一"合格"行
  → verify      此时行上已有共识旁证
  → canary      金丝雀论文必须 PASS 且无漂移
  → split       accepted.jsonl / quarantine.jsonl
  → gbdb_export 只读 accepted.jsonl（门控模式）
```

```bash
python production/ops/run_release.py work/manifests/matches.jsonl \
    --table-occ work/manifests/matches_table_occ.jsonl \
    --policy strict --profile-b "DeepSeek" \
    --prep-dir /path/to/gbdb_prep --out-dir work/release
# 第二模型中途崩了可从任一步续跑：--resume-from consensus
```

放行规则（`rlpe.verify.EMISSION_RULES`）按**通道证明了什么**计数，不按通道个数：

| 通道 | 证明的是什么 | 在规则里的作用 |
|---|---|---|
| `consensus` | 这块图板 / 这个表格单元格画的是种 X（第二模型独立复读） | **种名证据**——任何策略都必须有 |
| `readback` | 印在图板上的编号属于这块图板 | 硬通道；`strict` 必须有 |
| `authority` | 这个名称是 PBDB 里的真实分类单元 | 硬通道；`strict` 必须有 |
| `temporal` / `stratigraphic` / `geographic` | 行的时代、地层、坐标自洽 | 只能否决，**不计入放行** |

- `standard`：`consensus` 确认 + 至少一个硬通道确认。
- `strict`：`consensus` + `readback` + `authority` 全部确认（PBDB 不可达即零放行）。
- 第二模型给出**同属的另一个种**是矛盾，不是"部分同意"——图版上相邻图影常为
  同属，这正是最常见的错配形态。
- 表格型（range chart）行没有图板图像，`readback` 不适用：第二模型改读图表
  图像确认该单元格，`strict` 要求 `consensus` + `authority`。

仍然只能由人做的事：第一次在真实批次上启用之前先测触发率
（`production/dataset/verify_matches.py --policy annotate`，这是纪律而不是可选项）；
金丝雀对"两个模型读了同一个错种"是盲的，抽验仍然需要人看原图；人工标定集
仍然不够大。

核查工作簿（`production/export/export_stage_format.py`）里的颜色含义见其"说明"
sheet：绿色只给"本图板自己的文本里有这个取值"，浅绿底是"只在论文其他位置
找到"。逐格判定请按 `KEY:<paper_id>|<figure_id>|<panel_id>` 落账
（`production/personal/apply_personal_verdicts.py`），并在判定文件里如实声明
`reader.kind`——备注会照实写"AI阅读"或"人工"，不会替任何人写"本人"。

---

## 已知限制

| 问题 | 影响 | 状态 |
|---|---|---|
| 全页扫描图版 | 整页 OCR 抢救已实现（2026-09-07），图注可恢复；panel 仍依赖版面质量 | 已修复（F1） |
| LLM Stage 2 误判图版为 diagram | caption 证据 ≥2 信号时自动覆盖；弱图注仍拒绝 | 已修复（F4） |
| caption 配对缺口 | Xiao 类论文部分图版无图注 | 部分由 rescue 覆盖 |
| SAM2 本环境初始化失败 | 分割退化为 OpenCV（panel 召回降） | 环境问题；YOLO 替代已验证 24/24（`work/yolo_compare/`） |
| ~~`ocr_corrections` 纠错词典未接入生产~~ | **复核（2026-11-01）**：字符级归一器 `_normalize_ocr_chars` 已在生产两处生效（semantic_engine 物种清洗 + association 图注）；模式词典的头部模式（尾句点/`(?) sp.`/sp 脱落）已被 eval 侧 `_norm_species` 内联规则**吸收**——词典零调用是结果而非缺陷；按其自身纪律（频次≥3 才收录）不凭空扩充 | **已解决（分析确认）** |
| `--taxon-model` 四个选项无实际差异 | TaxoNERD 1.5.x 忽略 model 参数 | 库限制 |
| ~~死模块待清理~~ | **已清理（2026-10-14）**：`metrics.py`/`batch.py`/`matching.py`/`bootstrap.py` 经零引用验证（相对/绝对 import、动态导入、entry point、测试依赖四路排查）后删除。`io.py` 保留——`tests/test_audit_fixes.py` 直接调用其 `load_jsonl`（BL-34 原子写契约）。`preprocess.py`/`tei.py` 曾被误列入，实际分别被 pipeline/layout/ocr/segmentation 与 phase62 测试依赖，**勿删** | 已解决 |
| knowledge_graphs / range_charts 明细 | 已进 run_output（v1.3.0），Web 结果视图未展示 | 可经文件端点获取 |
| MCP/API 多 worker 部署 | `RESULT_CACHE` / `FALLBACK_PENDING` / semaphore 均为进程内状态 | 当前仅支持单 worker；多 worker 会在启动时告警，需先引入外部作业存储 |
| ~~物种列表表格回退~~ | Munasri 型：caption pairs 正确解析但 LLM-first 行 species=None 未回退到 pair 查找 | **已复核（2026-11-01）**：F12 修订门 `len(llm_results) < 2` 已覆盖 0-row（空 LLM 结果 + 非空 pair_lookup → 门触发且**新行循环迭代 pair_lookup 而非 llm_results**，行会创建）；行为由 `test_zero_row_llm_results_fire_and_create_rows` 钉住 |
| **无人工 image-verified gold 集** | 0.075 事件证明 string F1 ≠ 真实准确率；无法给出可发表的准确率声明 | **部分解除（2026-11-01）**：`data/gold_manual/`（9 篇 721 panel）已接入评估（--gold-manual 双栏）；正式精度上界仍需扩大标定集 |
| ~~eval-smoke CI 门红~~ | 实测 0.8871 ≥ 0.85 当前门槛，已连续多次绿（2026-10-28 复核） | **已解决**（2026-09-14 调阈后持续绿） |
| **JGSJ/BSJ 出版商集群** | ~10/40 篇失败；文本层编码或无图注配对 | F1/F2 部分缓解；panel 切分仍受限于扫描质量 |
| **LLM API 依赖** | 物种提取质量完全依赖云端 API；500 风暴时降级 | 5xx 韧性已加强；本地后端质量未对标 |
| 1 个 config 键无 CLI/GUI 生产者 | `grobid_no_probe`（2026-10-13 实测：`use_llm_first`/`resume`/`cross_figure_linker_enabled`/`fallback_llm_backend` 均已接入 CLI，旧记载已失实） | 仅 JSON config 可设 |
| SSE/WS 无前端客户端 | 服务端实现完整且有测试，前端暂用轮询 | 功能无损 |
| **自动放行尚未在真实批次上发生过** | 发布链与按主张计数的规则已就位（2026-11-24），但没有一个真实批次跑完过它，触发率与放行量未知；在第一个 enriched 批次上 `annotate` 测完之前，任何"已验证"的说法都不成立 | **待实测**（链条与规则由 136 个新测试钉住，含一次真实的 verify→canary→export 全链路） |
| 部分核心模块仍偏大 | GUI、地质/分类、CLI/图像处理等按 2026-12-21 清单继续拆分 | 进行中；以模块级回归和公开导入契约作为验收 |
| `matches_v1_final_gated.jsonl` 的生成步骤不在库内 | 旧上传包的输入来自生产机上的一步手工操作，含义无从查证 | 未解决；发布链直接吃 `matches.jsonl` |

审计轨迹：本仓库采用"审计 → 修复 → 源码守卫测试"闭环，历次审计
（2026-08-01/02、09-01、09-04、09-05、09-06）的修复以
`[audit 日期 标签]` 格式标注在 commit message 与代码注释中。

---

## 数据标注指南

标注是标定真实准确率的前提。推荐顺序与规范：

1. **优先标 panel bbox + label + species**（训练/评估的最小闭环）；
2. panel_id 规范：大写字母/数字**保持论文原样**，不要重排；
3. species 规范：完整学名，`sp.`/`cf.`/`aff.` **保留原样**，不确定不要
   补全；
4. 地质信息：age 用标准年代、formation 保留专名、坐标记清古/今；
5. 比例尺：caption 明示则直接记 `50 um`（μm/um 统一 um）。

工具推荐：Label Studio（bbox+文本+关系）、CVAT（图版框选）、
自定义 JSON（最终训练/评估数据，格式见 `SCHEMA.md`）。产出可通过
`POST /review/correction` 或 GUI "Mark verified" 直接回流为
`image_verified` 数据。

---

## 开发与测试

```bash
# 全量测试（2026-11-24 实测，Windows / conda env RLPE 3.11：4983 passed + 423 skipped
# + 1 xfailed，0 failed，15.5 分钟。tests/test_e2e_real_pdf_smoke.py 在本机有 PaddleX
# 原生偶发崩溃，单独跑：最终代码上 2/2 通过）
# 注意：需 Python ≥3.11 环境（conda env RLPE，3.11.16）；dev 环境 3.10 会 ImportError
PYTHONPATH=src python -m pytest tests/ -q

# 单项质量门（与 GitHub Actions 一致；2026-11-24 起 production/ 也在 lint 范围内）
python -m ruff check src/ tests/ scripts/ production/
python -m ruff format --check src/ tests/ scripts/   # 另加 production/ 下的发布链文件，清单见 ci.yml
PYTHONPATH=src python -m mypy src/rlpe/ --ignore-missing-imports --no-strict-optional

# eval 冒烟门（注意：当前对冻结快照为已知红，见 work/ 与 ci.yml 注释）
PYTHONPATH=src python scripts/eval/evaluate.py \
  --pred data/baselines/combined_9_v17_FINAL.jsonl --gold data/gold/ --output work/ci_eval.json
```

### 标注工作台 E2E

不启动浏览器的配置与前端单测：

```powershell
node --test tests/e2e/*.node.test.mjs
```

浏览器 E2E（需先安装 Playwright 托管 Chromium；配置不使用 branded Chrome）：

```powershell
Set-Location tests/e2e
npm ci
npx playwright install chromium
npm test
```

配置保留端口 `8766`、`workers=1`、`trace=off` 与 conda `dev` Python。每次运行通过
`fs.mkdtempSync(path.join(os.tmpdir(), "rlpe-e2e-"))` 创建独立工作目录，并由
`globalTeardown` 递归清理；不会复用仓库外的固定 `annotation-e2e-work` 目录。

约定：修复必须带回归测试；涉及 prompt/守卫的修复加**源码守卫测试**；
commit message 用 `fix(scope): 描述 [audit 日期 标签]` 格式。

## 文档索引

- 输出 schema 详解：[SCHEMA.md](docs/guides/SCHEMA.md)（机器可读：
  `schemas/rlpe-v1.4.0.json`）
- 评估方法史：[EVALUATION.md](docs/guides/EVALUATION.md)
- 可复现性协议：[REPRODUCIBILITY.md](docs/guides/REPRODUCIBILITY.md)
- Web 架构：[WEB_ARCHITECTURE.md](docs/guides/WEB_ARCHITECTURE.md)、
  使用手册：[WEB_GUIDE.md](docs/guides/WEB_GUIDE.md)
- CLI vs Web 对比：[COMPARISON_CLI_VS_WEB.md](docs/guides/COMPARISON_CLI_VS_WEB.md)
- 变更日志：[CHANGELOG.md](CHANGELOG.md)

## License

见 [LICENSE](LICENSE)。引用格式见 [CITATION.cff](CITATION.cff)。
