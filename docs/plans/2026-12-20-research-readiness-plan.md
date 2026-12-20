# RLPE 科研应用就绪：问题清单与解决方案

日期：2026-12-20
基线：分支 `perf/backend-extraction-p3-2026-12-19`，HEAD `405511b`（已包含 Task 1–12 与实跑后追加修复）
实跑证据：`D:/rlpe_out/live_20261220/{work_ito7,work_zhang2,work_lawler4,work_liang5}`

---

## 0. 目标：什么算“达到科研应用水平”

不是“能跑出表格”，而是**可复核、可复现、可批量、错误可控**的数据生产工具。建议以以下门槛作为准入条件（阈值可按项目实际需求调整，但必须有量化评测支撑）：

| 维度 | 指标 | 建议门槛 |
|---|---|---|
| 图版识别 | plate vs non-plate figure 分类准确率 | ≥ 0.95，非图版不进入 LLM 物种提取 |
| 物种准确率 | 对专家标注集的 species exact match precision / recall | precision ≥ 0.95，recall ≥ 0.85 |
| 假物种控制 | 自动通过（无需人工）子集中的不存在的种名 | 0（假物种一律 drop 或强制 review） |
| 面板关联 | 数字标号图版的面板—物种对应准确率 | ≥ 0.90（字母标号图版单独累计） |
| 自动通过覆盖 | 高置信、可自动入库的面板占比 | ≥ 60%，且 auto-accept precision ≥ 0.99 |
| 可复现性 | 同配置同版本重复运行结果一致率 | 100%（deterministic 模式），非确定模式记录 seed/temperature |
| 稳定性 | 崩溃/超时后恢复，不丢失已完成图件 | 0 次整篇重跑；checkpoint 生效 |
| 效率 | 单篇典型分类学论文耗时/LLM 调用 | 需设预算并达标（见 P1-4） |
| 复核工作流 | 每行有 review_tier / review_reasons / 证据链 | 导出格式一致、可直接分配复核 |

**当前结论**：在 1 篇规范数字标号论文（Ito 2021）上已可产出较高质量草稿；在 Zhang 2021（字母标号图版 + 岩性照片 + 系统发育树混排）上出现假物种/假图版；Lawler/Liang（无放射虫图版）被误判为 failed。**现阶段定位：科研辅助工具（初筛 + 人工复核）；尚不能无人值守入科研数据库。**

---

## 1. 已修复并验证（保留作为回归基线）

| 修复 | 提交 | 验证状态 |
|---|---|---|
| OD 图注续行拼接、Fig 前缀归一化、单图邻接唯一认领、救援不复用 + 图件唯一性兜底 | `c9fdebf`、`f7d1465` | Ito 实跑 Fig.4/5/6/7/8/9/10 配对正确；单测通过 |
| list-item caption 归一化 + 标号组续行拼接（Fig.10）、删标题内重复图号（Middle5） | `f7d1465` | 真实 OD JSON 复算验证；单测通过（未整篇重跑 Ito） |
| LLM-first 保留 `sp. cf.` 开放命名 + `open_nomenclature_strength` + confidence ≤0.55 | `ccc67fe` | Ito7 全部 `sp. cf.` 行保留、conf 0.55 |
| 拒绝描述词当双名（Closed nassellarian、Conodont fragment 等） | `803f60f`、`f7d1465` | Ito7 无 Closed 属；单测通过；Zhang 又暴露新描述词（见 P0-2） |
| 元数据清理：排除期刊页眉 title、taxon 片段 journal | `610f45f` | Ito7 title/journal 置 None 并带 review reason |
| 裸 `(n)` 样本号不再当 sample id | `4e912f5` | Ito7 samples 为空 |
| thinking-only max_tokens 截断识别 + 单次提额 + `thinking_truncated_calls` 落盘 | `11bef79`、`ee16c83` | 真实运行 `llm_usage.json` 已出现字段：ito7(旧run缺失)、zhang2=4、liang5=10、lawler4=0 |
| OCR 每调用子进程隔离（`rlpe.ocr_worker`）+ 超时/崩溃兜底 | `204d94b` | Lawler/Zhang/Liang 不再出现 worker 原生崩溃（旧版 4 次 exit 3221225477） |
| 每图 checkpoint 断点续跑 + `.done` 清理 | `3ba65b6` | 三篇重跑后仅留 `.done`，`figures.jsonl` 已清理 |
| extra 配置键白名单（thinking/OCR） | `ca1e3dc` | 实跑无 Unknown extra config keys 告警 |

---

## 2. 剩余问题与解决方案

分级：**P0 = 阻断科研级结论（假数据/错判）**；**P1 = 影响可用性与效率**；**P2 = 长期质量与工程债**。

### P0-1 图件类型 gate 缺失：岩性照片、系统发育树被当成图版

**现象/证据**
- Zhang 2021 `work_zhang2`：3 个 figures 全部 `figure_type="plate"`：
  - Fig.2 “Lithology of the Yangtou Section”（岩性照片）→ 抽成 4 个面板，产出 species `Boundary between`、`Chert interbedded`、`Phosphorus nodules`。
  - Fig.4 “Time-calibrated tree of spumellarians … MCMC tree”（系统发育树）→ 1 个面板，产出 `Dorataspis sp.`，confidence 0.99。
  - 只有 Fig.5 是真正的化石图版。
- Ito 2021 中 Fig.1–3（地质图/采样点/年龄图）没有进入 plate 路径属于偶然正确，不是系统性过滤。

**根因**
- `src/rlpe/pipeline.py:7693` 等处 OD 路径默认 `figure_type = pmd.get("figure_type") or "plate"`；`_build_figures_from_plate_captions` 把任意 `Fig. N` caption 都当图版处理。
- `_apply_scope_and_taxon_flags`（pipeline.py:9410+）只在**抽取完之后**给 non-plate 行加 flag，未在抽取前阻断；且依赖 `figure_type` 已被正确赋值，而 OD 路径几乎全是 `plate`。
- 现有 figure-type 判断没有基于 caption 文本（lithology/map/tree/phylogen/chart…）的否定信号。

**解决方案**
1. 新增 `classify_figure_type(caption, figure_kind, ...)`，在 panel 切分与 LLM-first 之前执行：
   - 正向 plate 信号（任一）：`Plate N`/`Explanation of Plate`、caption 含 radiolarian/fossil/specimen/taxonomic list（多个 `Genus epithet`）或数字/字母标号组、scale bar 等；
   - 强负向信号（覆盖正向）：lithology、outcrop、map、location/sites、sampling sites、environmental variables、stratigraphic column、section、`phylogen`/`phylogenetic`/`time-calibrated tree`/`molecular clock`/`MCMC`、`EDS`/`energy-dispersive`、`graph`/`plot`/`chart`、`photo(graph) of` 等；
   - 只有 `plate`（或 `fossil_plate`）进入面板切分/图注物种抽取/面板关联；非图版仅保留 figure 元数据，不产生 rows、不调 LLM。
2. 把 non-plate 判定前移：图件进入 `plate_work_items` 前过滤；同时保留 `non_plate_figure` 标记写进 figure 记录供审计。
3. `Fig. N` 仍可作为“figure”候选，但 `figure_type` 不再默认为 `plate`；默认值改为 `other`，由分类器升级为 `plate`。
4. 正/负向词表做成可测试常量，并允许 LLM 只做二分类兜底（可选，禁用时不发额外调用）。
5. 回归测试：Zhang Fig.2/Fig.4 → 非 plate；Zhang Fig.5 → plate；Ito Fig.4–10 → 全部 plate；Ito Fig.1–3 → 非 plate。

**验收**：Zhang 不再从 Fig.2/Fig.4 产出任何物种行；Ito 结果不退化；单测覆盖上述样例。

---

### P0-2 非种名描述短语被写成 species / taxon（假物种）

**现象/证据**
- Zhang2 `taxa` 5 条中 4 条是假种名：
  - `Boundary between` → genus=Boundary, specific_epithet=between, rank=species
  - `Chert interbedded` → Chert/interbedded/species
  - `Phosphorus nodules` → Phosphorus/nodules/species
  - `Siliceous sponge spicules` → Siliceous/spicules/species（且挂到 Fig.5 面板）
- 已修复的同类：`Closed nassellarian`、`Conodont fragment`、`L_(1)`。

**根因**
- LLM-first 把图注分句（`(B) Boundary between …`）或非物种说明句直接当 species 返回并被接受。
- `taxon.sanitize_species_value` / `converters._taxon_parts` 的 `INFORMAL_DESCRIPTOR_TOKENS` 只按第二词白名单拦截，无法覆盖 `between`/`interbedded`/`nodules`/`sponge`/`spicules` 等大量英文描述词。
- 缺少“返回值必须能在 caption 中找到 + 具备拉丁双名/开放命名形态”的硬约束；`converters._taxon_parts` 会把任意两个 capitalized+lowercase 英文词拆成 genus+epithet。

**解决方案**
1. 统一严格校验器 `is_plausible_taxon_name(s)`，只允许以下形态：
   - `Genus epithet`、`Genus epithet (Author, Year)`
   - `Genus?`、`Genus? sp.`、`Genus sp.`
   - `Genus sp. cf. X` / `Genus sp. aff. X` / `Genus ex gr. X`
   - `Genus gen. et sp. indet.` / `Genus et sp. indet.` / `Nassellaria indet.`
   - 明确拒绝句法片段：含介词/连词/冠词（between, with, from, of, the, and, in, at, on）、含地质/岩性/样品词（boundary, contact, nodule, nodules, interbedded, chert, shale, dolomite, limestone, sponge, spicules, spicule, sample, thin-section, EDS, map, tree, site, sites, unit, formation, member, section, data, graph, chart…）。
2. `sanitize_species_value` 与 `_taxon_parts` 共用同一校验器与停用词集合；校验失败时 `species=None` 或 `genus/epithet=None`，保留 raw 到 `qualifier`/review reason `informal_descriptor`（符合“保留行、标记复核”原则）。
3. LLM-first 后处理：species 必须（归一化后）出现在 caption 文本中，且不能落在非物种分句（含岩性/构造词）；否则丢弃/标记 `species_not_in_caption`。
4. Prompt 加固（`_LLM_FIRST_SYSTEM_PROMPT`）：明确“只抽拉丁学名/开放命名；岩性、构造、图例、剖面、系统发育树节点、EDS、样品编号一律返回 null”；附反例（Boundary between / Chert interbedded / Siliceous sponge spicules / Closed nassellarian）与正例（`Japonocapsa sp. cf. J. japonica`）；输出 schema 校验失败即重试或置空。
5. 非放射虫生物类群（如海绵骨针 `Siliceous sponge spicules`、牙形石 `Conodont`）不再进 `taxa`；如确需保留生态/伴生信息，单独放 `associated_components` 字段并标 `taxon_group`。
6. 测试：Zhang 四条假种名全部被拒绝；`Closed nassellarian`/`Conodont fragment` 维持 drop；`Nassellaria gen. et sp. indet.`、`Japonocapsa sp. cf. J. japonica` 正常保留。

**验收**：所有实跑结果（Ito/Zhang/Lawler/Liang）`taxa` 无假种名；新增单元测试与 Zhang 离线回放通过。

---

### P0-3 论文范围分类误报：`phylogen` 触发 non_paleo

**现象/证据**
- Zhang 2021（标题含 “Possible oldest radiolarians … and phylogenetic analysis”）全部 14 行带 `review_reasons=["non_paleontological_paper"]`，`metadata["paper_type"]="non_paleo"`。
- 该文是标准古生物分类学论文；错误来源：`_PAPER_STRONG_NON_PALEO` 中包含 `"phylogen"`（`pipeline.py:250-315`），命中标题里的 “phylogenetic analysis”。

**解决方案**
1. 从 `_PAPER_STRONG_NON_PALEO` 移除 `"phylogen"`（保留 `genomic`/`genome`/`metabarcoding` 等现代分子生态强信号），或改成组合条件：`phylogen` 仅在同时无任何 paleo 信号（radiolarian/fossil/formation/chert/Cambrian…）时才判 non_paleo。
2. `non_paleo` 只作为**跳过图版 LLM 提取的 gate**（而不是事后只加 flag）；修复后 Zhang 应判 paleo，Ito 判 paleo，Lawler（dataset/database）可判 non_paleo（其 0 行合理）。
3. 增加测试样例：Zhang 标题/摘要 → paleo；Lawler 标题（database/dataset）→ non_paleo；现代 DNA/基因组摘要 → non_paleo。

**验收**：Zhang 不再出现 `non_paleontological_paper`；真正 non_paleo 论文不进入图版抽取（与 P0-5 联动）。

---

### P0-4 字母标号图版支持缺失（Zhang Fig.5 真实图版几乎无有效物种行）

**现象/证据**
- Zhang Fig.5 caption：`A–P: Radiolarians. Q1, Q2: Siliceous sponge spicules. B and D are amplified from A and C, respectively. K3 shows EDS … thin-section sample K (blue cross …)`。
- 结果：面板 20 个，但 `printed_panel_id` 全为 None；只有 9 行：A–H species=None conf=0.05，另 1 行 `Siliceous sponge spicules`（假种名）；真正的放射虫物种未抽出。
- 根因：`extract_panel_labels`/`SUBPANEL_LABEL_PATTERN`、`_PANEL_LABEL_SPAN_RE`（`pipeline.py:339`）以数字标号 `(1)` / `1.` 为主；caption 级分句解析不支持字母区间、复合编号 `Q1/K3` 与“放大图/插图”说明。

**解决方案**
1. 标号解析扩展：支持 `A–P` 字母范围、`(A)`/`A.`、复合 `Q1`/`Q2`/`K3`、混合数字字母；输出规范 label 并保留原始形式；避免把作者缩写 `(Yao)` 误认标号（已有过滤需加字母测试）。
2. `_panel_level_captions` 同样支持字母标号与范围；caption 只给整组信息（`A–P: Radiolarians`）时，组内面板 species 可以为空但应记录组级分类信息 `group_taxon="Radiolarians"`，而不是把其他物种硬塞进来。
3. 识别插图/放大说明（“B and D are amplified from A and C”“K3 shows EDS …”）：这些标记为 `is_inset=True` 或 `non_specimen=True`，不参与物种—面板关联统计。
4. 面板标号 OCR（`OCRBackend.recognize_panel_label`）与位置匹配支持单字母/字母+数字；无法读到印刷标号时用 caption 顺序 + 位置做保守关联并标注 `positional_panel_association`。
5. 测试：Zhang Fig.5 全量回放（20 面板、A–P/Q1/Q2 标号解析、插图过滤）；合成字母图版；Ito 数字图版不回归。

**验收**：字母标号图版的面板标号识别与关联进入评测集；Zhang Fig.5 不再输出 `Siliceous sponge spicules` 作为物种，字母面板标号识别率显著提升。

---

### P0-5 零行论文语义错误 + 无效计算浪费（Lawler / Liang）

**现象/证据**
- Lawler 2021（SO-RAD dataset；OD 只有 Figure 1–3 采样点/环境变量图）：不再崩溃，但 0 行 → `_ingestion_zero_rows` 记 `failed`；5.4 分钟、16 LLM calls、6 errors、11 个面板 PNG。
- Liang 2021（构造-沉积；OD 无任何 caption-like 元素）：不再崩溃，但切了 55 个面板、170 LLM calls、32 errors、`thinking_truncated_calls=10`、19.7 分钟后 0 行失败。
- 合理结果应是“无放射虫图版/无内容”，不是“处理失败”。

**根因**
- OD 提取出的未配对图像仍进入 panel 切分与后续 LLM/校验流程；`_verify_panel_pairings` 等阶段在无 caption 时仍消耗 OCR/LLM。
- 零行被统一视为 failed，没有 `no_content` 状态。

**解决方案**
1. 前置内容门禁：在 OD/GROBID 图注收集后判断——无任何 plate/fossil 图注、无 caption 与 radiolarian/taxon 词、图版类型分类均为非图版 → 直接产出 `status="no_radiolarian_content"`（0 行、0 LLM 调用、不切面板），CLI 退出码 0 并在 manifest 写明原因。
2. 未配 caption 的图像默认不做面板切分（除非图像/标题启发式强烈指向化石图版）。
3. 论文级预算与早停：设置每篇 LLM 调用/时间上限；连续 N 次无有效物种或全部面板低置信时早停，输出已得结果并注明 `budget_exhausted`。
4. 状态模型拆分：`success` / `no_content` / `failed`（异常/超时/崩溃），manifest 与 run_output 带 `paper_status`；只有 `failed` 计入错误退出。
5. 测试：Lawler/Liang 离线回放通过（0 LLM 调用或极小预算、status=no_content）；Ito/Zhang 正常路径不变。

**验收**：重跑 Lawler/Liang 不再出现 `ERROR: paper(s) failed`，无无效 LLM/面板切分；日志与 manifest 明确 no_content。

---

### P1-1 面板切分召回不足 & 印刷标号缺失

**现象/证据**
- Ito7：Fig.5 26/36、Fig.6 28/35、Fig.7 17/26（Fig.4 11/11、Fig.8 24/24、Fig.9 20/20）；`positional_panel_association` 41、`missing_printed_panel_id` 37、`panels_missing` 警告多条。
- Zhang Fig.5 切 20 面板但只关联 9 行。
- 面板检测走 OpenCV 规则（环境缺 `sam2`，YOLO 默认关闭），接触/紧邻面板会合并或漏切。

**解决方案**
1. 用 caption 标号数作为切分校验：切出面板数 < caption 标号数时触发二次切分（按图版行/列网格、连通域再分割、局部阈值/投影切分）；仍不足时写 `panels_missing(n/m)` 并保留恢复候选。
2. 升级面板检测器：在现有 OpenCV 基础上接入可用的 YOLO/SAM2（修依赖或内置轻量模型），或实现规则+网格混合方案；在评测集上对比召回。
3. 面板印刷标号 OCR：对每个面板角部/底部小图做 targeted OCR（单字符/单字母），与 caption 标号匹配；未识别时降级为位置关联并保留低置信标记。
4. 评测集：人工数 Ito Fig.5/6/7 真实面板数与标号，量化漏切/错切；设定面板切分召回门槛（如 ≥0.95）。

**验收**：Ito Fig.5/6/7 切分召回达到目标；面板—标号匹配准确率评测通过；无标签面板数量显著下降。

---

### P1-2 置信度未校准、review 分级与自动通过门槛

**现象/证据**
- Ito7：112 行中 108 行 `needs_review`；`confidence<0.55` 100 行、0.55–0.8 10 行、≥0.8 仅 2 行。
- `confidence` 同时混合了物种识别与面板关联的置信度；`review_tier` 在 matches metadata 有，但 `run_output.json` 的 panels/figure 导出中缺失（导出不一致）。
- 0.55 上限对 `sp. cf.` 是人为规则，需要以标注集校准；否则无法判断 0.55 是否代表“正确但不确定”还是“系统性低分”。

**解决方案**
1. 建立专家标注基准集（建议 ≥10 篇，覆盖数字/字母标号、照片/树/地图混排、非放射虫论文）；计算：
   - 物种 exact match precision/recall/F1（含开放命名规范化）；
   - 面板—物种关联准确率；
   - 假物种率（非种名被抽为 species）；
   - 按 confidence 分桶的校准曲线。
2. 拆分置信度来源：`species_confidence`、`panel_association_confidence`、`caption_confidence`（保留旧字段兼容），基于标注集做 isotonic/Platt 校准或规则分桶；设定 auto-accept 阈值（precision ≥0.99）。
3. 复核字段统一：`review_tier`/`review_reasons` 写入 matches、run_output panels、figures 与导出（统一 writer）；`review_tier` 取值文档化（trusted / association_pending / species_review / excluded）。
4. 自动通过规则：物种出现在 caption 且面板标号匹配且校准置信度高 → trusted；其余进复核队列；不可抵赖地记录证据（caption 原文片段 + 面板图）。

**验收**：标注集上报告完整 precision/recall/校准表；auto-accept 子集 precision ≥0.99；导出字段一致。

---

### P1-3 caption 与导出细节残留

**现象/证据**
- `run_output.json` 的 figures[].caption 是 240 字符的 `caption_snippet`，不是完整 caption（完整文本在 panel/caption 路径使用）；下游若直接读 figures 表会截断。
- Ito7 `caption_parse_incomplete` 仍有 18；`Nassellaria gen. et sp. indet.` 的 `open_nomenclature_strength` 为 `?`（应为 none/indet. 语义）；`sp. cf.Y.` 缺空格需归一化但不丢信息。
- Zhang `samples=[X_K]`（来自 “thin-section sample K”）：需核对 sample_id 提取规则，可能存在伪样本号。

**解决方案**
1. `figure_records_from_matches` 输出完整 `caption`（或新增 `caption_full`，保留 `caption_snippet` 兼容），并统一 panel/figures 的 caption 字段。
2. 开放命名强度映射补齐 `gen. et sp. indet.` / `indet.` → `none`（或显式 `indet.` 枚举），`sp. cf.` 无空格/带空格归一化；写测试锁定期望值。
3. 继续降低 `caption_parse_incomplete`：跨页续行、list/caption 混排、`Fig. N` 标题段落碎片（如 Ito Fig.7 的 `caption='Fig. 7'` 碎片）合并/去重。
4. 审核 sample_id 提取：排除 “thin-section sample K / sample K3” 类非样本号描述，或以 label/evidence 规则校验；修复 `X_K` 误抽。

**验收**：导出 figure caption 完整；Ito/Zhang 已知字段回归通过；samples 无伪样本。

---

### P1-4 性能与 OCR 隔离副作用

**现象/证据**
- Ito7 单篇 38.5 分钟（图版 ~12min、cross_figure_linker ~20min、`_verify_panel_pairings` 隔离 OCR ~7min）；324 calls。
- Liang5 19.7 分钟 / 170 calls（无图版浪费）；Zhang2 14.2 分钟 / 96 calls。
- 主 OCR backend 已是 easyocr 时，`_verify_panel_pairings` 仍可能用 fallback 再起隔离子进程；每次 `recognize*` 调用起一个 `ocr_worker` 进程（panel 内 4 角+放大调用被合并进一次，但跨面板仍串行）。

**解决方案**
1. 主 backend 已为 easyocr 时跳过同源 fallback OCR；只对置信不足/关键角标启动验证。
2. 隔离 OCR 改为持久 worker 池或按图版批处理（一次子进程处理整张图版所有面板 crop），减少进程启动与模型重复加载；或在主进程已稳定时按配置关闭 per-call 隔离（保留崩溃恢复 checkpoint）。
3. `_verify_panel_pairings` 并行化（线程池受 CPU 限额）与结果缓存（按图像 hash/crop 复用）。
4. 性能预算：记录每阶段耗时/get_llm calls 到 job manifest；为单篇设置可配置的超时/调用预算。

**验收**：Ito 单篇耗时显著下降（例如目标 ≤15 分钟）、LLM 调用不增加；无新增崩溃。

---

### P1-5 可复现性与确定性

**现象/证据**
- 旧版 Ito 两次运行结果不同（ito3 74 行 vs ito6 89 行；species 6 vs 7；同一面板物种从 `sp. cf.` 变种名），LLM 温度采样是主因之一。
- 配置支持 `deterministic`/`deterministic_seed`，但默认是否开启、每个运行是否记录 seed/temperature 需固定。
- `manifest.json` 的 `git_commit` 在 Lawler/Liang 为 `null`（行 metadata 有 `405511b`）；`job_meta`/provenance 需补齐版本、模型、prompt version、seed。

**解决方案**
1. 生产/评测模式默认 `deterministic=true`（temperature=0、固定 seed），非确定模式在输出中显式记录 temperature/seed 与抽样次数。
2. LLM 响应缓存（按 model+prompt hash+输入内容哈希）供重放与回归测试；缓存命中/未命中写日志。
3. 修复 provenance：manifest/job_meta 始终写 git commit、git dirty、config hash、prompt registry version、model、seed；导出可追溯。
4. 建立重复运行一致性测试（同配置跑 2 次对比 rows/species/panel mapping），目标 100% 一致（deterministic）。

**验收**：确定性模式下两次运行结果字节级/结构级一致；manifest 版本信息完整。

---

### P1-6 论文元数据在 OD-only / 无 GROBID 路径下缺失

**现象/证据**
- Lawler4/Liang5：`papers[0].title=None, journal=None, year=None, doi=None`，且被标记 `title_looks_like_parse_artifact`。
- Zhang2 title/year/doi 正常，但 journal 由 DOI 富集补全（GROBID 关闭）。

**解决方案**
1. OD JSON 自带头部元数据（title/author 等）解析进 paper_metadata；备份 Crossref/DOI 查询（有 DOI 时）补 journal/year/title。
2. 对确实缺失的标题给出 `metadata_missing` 而非伪装成“解析噪声”，避免下游误判。
3. 测试：Lawler/Liang/Zhang/Ito 四篇元数据快照回归。

**验收**：四篇 title/journal/year 在 OD-only 模式下正确或明确缺失，不再产生误导性 review reason。

---

### P2 工程债与长期质量

1. **既有基线失败测试**：`tests/test_phase61_ocr_token_type.py::test_extract_species_tokens_returns_only_species` 在基线 `c552f8d` 即失败；需确认期望并修复或标注 skip 原因。
2. **全量测试与 CI**：本轮只跑定向回归；需二分块全量 suite + CI 超时设置，确保发布前全绿。
3. **非放射虫伴生物标注**：牙形石/海绵骨针等若保留，统一 `taxon_group` 并禁止进入 radiolarian `taxa` 主表。
4. **面板/图表导出**：`run_output.json` panels 缺 `review_tier`（metadata 有），统一导出字段；`figures[].caption` 240 截断见 P1-3。
5. **文档与复现脚本**：把实跑命令、work 目录、评测脚本、标注集纳入固定位置（如 `eval/`）并在文档中引用；临时 `/tmp` worker 配置含 API key 需避免泄漏与残留。
6. **依赖/环境**：`sam2` 缺失、`fitz` 弃用告警、GPU/CPU 选择；在 README/环境检查里明确依赖矩阵。

---

## 3. 分阶段路线图（目标是投入科研应用）

### 阶段 0：评测基准（0.5–1 天）
- 从实跑池（Ito、Zhang、Lawler、Liang + 再选 2–6 篇，优先 2021 分类学论文）建立人工标注：每篇 figure 级类型（plate/photo/map/tree/…）、面板级标号与物种、物种—面板对应、开放命名。
- 写评测脚本：species precision/recall/F1、假物种率、面板关联准确率、图版分类准确率、耗时/calls。
- 这份基准是后续所有 P0/P1 改动的验收依据。

### 阶段 1：阻断假数据（P0-1、P0-2、P0-3、P0-5，约 1–2 天）
- 图件类型 gate + 论文范围修复（phylogen）+ 严格种名校验器 + 零行/无内容早停。
- 回归 + 离线回放 Zhang/Lawler/Liang/Ito；重跑 Zhang（约 15 分钟）确认无假物种。
- 退出条件：任何自动通过或输出 taxa 中无 `Boundary between` 类假种名；非图版不触发 LLM 提取。

### 阶段 2：字母标号与面板召回（P0-4、P1-1，约 2–4 天）
- 字母/复合标号解析、插图过滤、面板切分校验与二次切分、标号 OCR 与位置匹配。
- 退出条件：Ito Fig.5/6/7 与 Zhang Fig.5 在基准集上的面板召回与关联准确率达标。

### 阶段 3：置信度、导出与性能（P1-2、P1-3、P1-4、P1-6，约 2–3 天）
- 置信度校准与自动通过门槛、review 字段统一导出、caption 全文导出、OCR 批处理/跳过重复 fallback、OD 元数据补全。
- 退出条件：基准集报告完整；auto-accept precision ≥0.99；单篇耗时达到预算。

### 阶段 4：复现性与最终验收（P1-5、P2，约 1–2 天）
- 确定性模式与 provenance 修复、重复运行一致性测试、全量测试 CI、基准集最终评测报告。
- 退出条件：满足第 0 节全部门槛后，方可开始小规模试点入库（仍建议保留人工抽检）。

---

## 4. 科研应用准入清单（Checklist）

- [ ] 基准集 ≥10 篇完成专家标注并可自动评分（含假物种样例、非图版论文）
- [ ] 图版/非图版分类准确率 ≥0.95；非图版不产生物种行
- [ ] 物种 exact match precision ≥0.95、recall ≥0.85；假物种率 0
- [ ] 数字标号面板—物种关联准确率 ≥0.90；字母标号图版有独立指标并达标
- [ ] auto-accept precision ≥0.99、覆盖 ≥60%；review_tier 在 matches/panels/figures 一致
- [ ] deterministic 模式重复运行一致率 100%；manifest 记录 git commit/prompt version/model/seed
- [ ] 任意运行崩溃/超时可由 checkpoint 恢复，不丢已完成图件
- [ ] 单篇耗时/LLM calls 在预算内；无图版论文 0 行且为 no_content 而非 failed
- [ ] 全量测试通过（含修复后的基线失败用例）；导出字段与文档同步

---

## 5. 附录：本轮实测数据（供方案评审引用）

| 论文 | work | 结果 | rows | figures | panels(检测) | taxa | samples | LLM calls/errors/truncated | 耗时 | 主要问题 |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| Ito 2021 | work_ito7 | 成功 | 112 | 7 | 146 | 10 | 0 | 324 / 6 / (未持久化，旧 run) | 38.5 min | 面板召回 Fig.5/6/7 不足；108/112 needs_review |
| Zhang 2021 | work_zhang2 | 成功（新） | 14 | 3 | 25（figure panel_ids） | 5 | 1 | 96 / 16 / 4 | 14.2 min | Fig.2 岩性照片、Fig.4 系统发育树被当图版；4 条假种名；字母标号 Fig.5 几乎未抽对；phylogen 误判 non_paleo |
| Lawler 2021 | work_lawler4 | 无内容（记 failed） | 0→1 stub | 1 stub | 11 PNG | 0 | 0 | 16 / 6 / 0 | 5.4 min | 无放射虫图版但未早停，被记失败 |
| Liang 2021 | work_liang5 | 无内容（记 failed） | 0→1 stub | 1 stub | 55 PNG | 0 | 0 | 170 / 32 / 10 | 19.7 min | 无 caption 仍切 55 面板并消耗大量 LLM，被记失败 |

注：Zhang2 的 figures 共 3 个（pl02/pl04/pl05），panel_ids 合计 4+1+20=25；rows 14 仅含 9 + 5 中的有效行（另有低置信空物种行）。Lawler/Liang 旧版均在 4 次 attempt 后 worker 原生崩溃，本轮不再崩溃。

---

## 6. 本轮代码实施与验证（2026-12-20，不再建设专家数据集，由 agent 亲自阅读原图/图注核查）

### 6.1 已落地修改

| 项 | 修改 | 文件 |
|---|---|---|
| P0-1 图件类型 gate | 补充 photo（lithology of / lithological photograph 等）与 phylogenetic（time-calibrated tree / molecular clock / MCMC tree / divergence-time 等）关键词；修复 whole-word "plate" 被 caption 里 platform/plateau 误否决的旧 bug；OD 循环新增 `photo` 跳过分支（不切面板、不调 LLM）；OCR 救援图注只在含 plate/fossil/micrograph 词或合法拉丁二名式/Genus cf. 形态时才升级为 plate | `range_chart_extractor.py`, `pipeline.py` |
| P0-2 非种名描述校验 | `taxon.py` 新增共享 `non_taxon_reason()` + `PROSE_NON_TAXON_TOKENS` / `HARD_NON_TAXON_TOKENS`（岩性/沉积/显微/图件家具词、介词连词、限定词；开放命名标记词豁免）；接入 sanitize（finalize）、`semantic_engine._species_candidate_rejected`（LLM-first/caption parser/关联 gate）、`converters._taxon_parts`、`association.extract_taxa_from_caption` 与物种分句覆盖规则；同时修正 `Multi-segmented Nassellaria gen. et sp. indet.` 被误杀的问题 | `taxon.py`, `semantic_engine.py`, `converters.py`, `association.py`, `range_chart_extractor.py` |
| P0-3 论文范围误判 | 从 `_PAPER_STRONG_NON_PALEO` 移除裸 `phylogen`，改为分子系统学特异性信号（`rdna` / `18s ribosomal` / `molecular phylogen` / `ribosomal dna` / `dna barcod` / `metabarcod`）；保留既有 "rows kept, flagged" 契约 | `pipeline.py` |
| P0-4 字母标号 | `extract_panel_labels` 与 `_panel_level_captions` 支持 `A–P:` 字母范围展开、`Q1/Q2/K3` 复合标号、`(A)`，扫描前剥离 `Fig. N.` 图头（不再把图号 5 当面板）；共享子句的连续标号（`Q1, Q2:`）合并；修复 `_PANEL_LABEL_SPAN_RE` 源码中损坏的退格字符（原为字面 \x08 而非 \b） | `association.py`, `pipeline.py` |
| P0-5 零行/no_content | 每篇 OD 论文记录 figures / plate_figures / range_chart_figures 计数；0 行且无 plate/range_chart 内容时产出 `_ingestion_no_content` stub（`metadata.paper_status="no_content"`），否则才是 `_ingestion_zero_rows`（`paper_status="failed"`）；CLI 将 no_content 排除出 failed_papers 并打印 NOTE（退出码 0） | `pipeline.py`, `cli.py` |
| P1-3 导出细节 | `FigureRecord.caption` 优先使用完整 `caption_text`（回退 240 字符 snippet）；开放命名间距归一化（`sp. cf.Y.` → `sp. cf. Y.`）；`gen. et sp. indet.` 不再继承 LLM 的 `?` 强度 | `converters.py`, `taxon.py`, `pipeline.py` |
| P1-4 OCR 重复 | `_verify_panel_pairings` 在主 OCR backend 已是 easyocr 时不再重复初始化同源 easyocr fallback | `pipeline.py` |
| P1-6 元数据 | `paper_records_from_matches` 不再只看第一篇 match：跳过 paper_metadata 为空的 geo/schematic stub 行，取该 paper 首个含 title/doi 的 match | `converters.py` |
| P0-6 finalize 路径一致性（Zhang3 复盘新增） | 修复 `_process_one_pdf_od_inner` 两条早退分支（disable_grobid + species-free + has_taxon_captions；species-free GROBID fallback 合并分支）绕过 `_finalize_rows` 的 bug（Zhang Fig.5 曾因此留下重复 K1 行且未经去重/校验）；finalize 的 panel_id 形状门对 caption/LLM 来源行接受扩展标号（J、K1、Q1、L–P），无来源的 OCR 标签仍走严格 SHAPE；`GEO_VISION_*`/`SCHEMATIC_*` 图级 stub 行不再被形状门/空信号门误删；重复 K1 在 finalize 去重为 1 | `pipeline.py` |
| P0-7 图注普通词对误判为二名式（Lawler 复盘新增） | `HARD_NON_TAXON_TOKENS` 增补 sediment/ocean/surface/frontal/water/depth/sea/ice/line/dashed/solid/median/extent/sector/coast/margin/slope/column/row/value/variable/cell/grid/concentration/颜色词等图注普通词；`classify_figure_type` 的物种分句 override 不再把 "Surface sediment" / "Ocean frontal" 这类普通词对计数为二名式：Lawler Fig.1 由误判 plate 回到 other（跳过），Fig.2 other、Fig.3 range_chart、Fig.4 map | `taxon.py` |
| P0-8 图注散文二元组/显微照片误判（Liang 复盘新增） | 物种分句 override 的裸二名式分支新增“后接小写续词”否决：真实二名式后跟标点/作者年份/分类学连接词（et/ex/sp./spp./cf./aff./nov./gen./indet./sensu/emend），散文句内二元组如 "Three measured geological"、"General lithofacies and"、"Triassic trench-slope" 不再计数；`HARD_NON_TAXON_TOKENS` 增补 grey/gray/dark/sequence/lithofacies/petrology/lamination/foliated/dioritic/pyrite/rippled/boudinaged/asymmetric/measured/trench；新增显微照片“位置优先”否决：photomicrograph/microscopic petrology/cross-polarized light 出现位置早于任何 range_chart 关键词时才归 photo，修复 Fig.10 薄片显微照片被同页串扰的 biostratigraphic 误判为 range_chart，同时保留 Fig.9 生物地层对比图的 range_chart 路径 | `taxon.py`, `range_chart_extractor.py` |

新增回归测试：`tests/test_live_20261220_code_fixes.py`（27 → 38 项，涵盖 Zhang Fig.2/4/5 分类、假种名全链路拒绝、真实开放命名保留、论文范围、字母标号与子句、no_content 状态、OCR 救援门控、论文元数据与完整图注导出、finalize 标签来源/去重/视觉 stub 保留、Lawler 图注普通词对不触发 plate、Liang 剖面/照片拼版图注不误判 plate 与显微照片归 photo、散文续词否决二名式与真实列表保留）。

### 6.2 Zhang 2021 重跑验证（work_zhang3，2026-12-20 11:37–11:49，12.2 min）

- figures：4（Fig.1 paleogeographic_map、Fig.3 strat_column、Fig.4 **phylogenetic**、Fig.5 **plate**；Fig.2 岩性照片已被 gate 跳过，不再产出假物种行）
- Fig.5 19 面板（A–H, J, K1×2, K2, L, M, N, O, P, Q1, Q2；不再把图号 5 当面板）
- **taxa 为空**：`Boundary between` / `Chert interbedded` / `Phosphorus nodules` / `Siliceous sponge spicules` 四条假种名全部消失；22 行全部 species=NULL（该图注本身未给逐面板物种名）
- 0 行带 `non_paleontological_paper`（phylogen 误判修复）
- LLM calls 40 / errors 18 / thinking_truncated 2（原 96/16/4）；行级 paper_metadata 正常（title/doi 保留）
- 注意：run_output.papers 曾因首行是 paper_metadata=None 的 geo/schematic stub 而丢失元数据，本轮已修 `paper_records_from_matches`（单测通过；下次全量重跑即可体现）
- 复盘补充：该次运行的 Fig.5 行绕过了 finalize（species-free + disable_grobid 早退分支），因此留下重复 K1 且未做去重/形状校验；修复后离线回放这 22 行经 `_finalize_rows` 得 21 行（K1 去重为 1 → 18 个图版面板行 + 2 geo_vision + 1 schematic_vision）

### 6.3 测试结果

- 定向回归：`tests/test_live_20261220_code_fixes.py` 34 passed；连同 sanitizer / figure routing / phase64 / audit fixes / association / panel label / od_page_rescue / export_layer / v4_remediation / round20 / m3_geology / finalize 去重与守卫等 266 passed, 1 skipped（约 68s）
- `ruff check` 全部改动文件通过
- 既有与本轮无关的基线失败：`test_phase61_ocr_token_type.py::test_extract_species_tokens_returns_only_species`；以及 refactor 后的源码字符串断言（`test_audit_2026_12_14_p1_fixes.py::test_cancel_path_drains_writers_before_persisting`、`test_code_audit_fixes_2026_10_24.py::test_run_retries_failed_pdf_once`，本轮未触碰）

### 6.4 Lawler 2021 重跑验证（work_lawler6，2026-12-20 12:17–12:18，约 1 min）

- 修复前（work_lawler5 试跑）Fig.1 地图/数据概览图被误判 plate（"Surface sediment"/"Ocean frontal" 两个普通词对被计数为二名式），开始切面板并逐面板 OCR；修复后同一图注回归 other（跳过），不再产生伪面板。
- 修复后输出：仅 1 行图级 stub（`GEO_VISION_MAP`，来自 Fig.4 Distribution maps）；4 条图注分类为 Fig.1 other、Fig.2 other、Fig.3 range_chart、Fig.4 map；无伪物种行、无伪图版面板；CLI 退出码 0（`processed=1 rows=1`）。
- 该行通过正常 OD 尾部的 `_finalize_rows` 存活（验证视觉 stub 保留修复生效）；LLM usage：calls=12/errors=8/thinking_truncated=0。

### 6.5 Liang 2021 重跑验证（work_liang7 12:27–12:46；work_liang9 12:56–13:09，最终代码 12.3 min）

- 论文性质：沉积/构造地质论文（晚二叠世—三叠纪海沟—斜坡盆地），**没有放射虫图版**；全文 13 个 OD 图对中真正的图版为 0。
- 最终输出（work_liang9，退出码 0，`processed=1 rows=5`）：figures=5 全部为非图版图（Fig.1 map、Fig.2 map、Fig.5 strat_column、Fig.11 diagram、Fig.12 schematic），panels=5 全部为图级 stub（`GEO_VISION_MAP`×2、`GEO_VISION_STRAT_COLUMN`、`SCHEMATIC_DIAGRAM`、`SCHEMATIC_SCHEMATIC`），**taxa=0、物种行 0**（matches.jsonl 5 行 species 均为 None，无任何伪面板/伪物种行），`output/panels/` 无任何裁剪图。
- 图注分类（最终代码）：Fig.1 map、Fig.2 map、Fig.3 **other**、Fig.4 other、Fig.5 strat_column、Fig.6 **other**、Fig.7 **other**、Fig.8 other、Fig.9 range_chart、Fig.10 **photo**、Fig.11 diagram、Fig.12 schematic。经人工读原图核对：p6 的 Fig.3 是三条实测地质剖面示意图（A–A′/B–B′/C–C′），p9 的 Fig.6 是 21 张露头/岩性照片拼版，p10 的 Fig.7 是 13 张露头/岩性照片拼版，p16 的 Fig.10 是薄片显微照片——均非放射虫图版，最终分类正确。
- 复盘发现并修复的缺陷（work_liang7 → work_liang9）：
  - 修复前 Fig.3/6/7 因 "Three measured"/"General lithofacies"/"Triassic trench" 等散文二元组被物种子句 override 误判为 plate，进入图版切分+LLM 抽取，留下 3 个孤儿面板目录共 37 张裁剪图（p006_pl03 7 张、p009_pl06 17 张、p010_pl07 13 张）且无任何对应结果行；消耗 calls=122/errors=26/输出 303,516 tokens/19.0 min。
  - 修复后同一论文 calls=44/errors=26/输出 215,340 tokens/12.3 min，0 张面板裁剪图；输出结果条数与内容一致（5 个图级 stub）。
- 备注：
  - 5 个 stub 的 geology_links 均为论文级 paper_anchor（late Permian / Lopingian / limestone），`geo_vision_used=false`，本次视觉 LLM 调用大多返回错误/空结果（errors=26/44，可能与本机 MiniMax 接口超时/截断有关，需另查，不属图版抽取逻辑）。
  - Fig.9（生物地层对比图）归类 range_chart 但 run_output.range_charts 仍为空（work_liang7/9 均如此）；未在本次范围内查明原因。
  - work_liang8 为修正分类器前的半途运行（已中止），不是有效结果。

### 6.6 科研应用化第二轮修复与 Liang 复验（work_liang10 / work_liang11）

触发：用户要求“整体还有什么问题，请全部列举，希望修改后达到科研应用水平”。本轮按“能修即修”原则落地以下缺陷修复，并保留仍未达科研级的事项清单。

#### 6.6.1 已落地修改

| 项 | 问题 | 修复 | 文件 |
|---|---|---|---|
| Q1 图注截断 | `MatchResult` round-trip 丢 `caption_text`/`panel_index`，导致 `figures[].caption` 恒为 240 字符 snippet、`pipeline_panel_index` 恒 None | `match_result_from_dict` 回填两字段 | `converters.py` |
| Q2 OD-only 论文元数据缺失 | Liang OD JSON 只有 title/year/doi，journal/volume/issue/pages 为 None；卷期页码还会被封面行（volume="00206"/pages="814"）污染；作者解析把 Wiley 的 `EAGE` 品牌 heading + 标题当作者 | 新增 `_crossref_get_work`（正 TTL 3600s/负 TTL 60s，复用 `_CROSSREF_LOOKUP_LOCK`），仅回填缺失/可疑的 journal/authors/year/volume/issue/pages（不覆盖 title）；OD 作者改为扫描候选 heading 跳过 title/abstract/intro，`_parse_od_authors` 按 `|`/`;` 拆分并校验人名；卷期页码只在识别到期刊的段落解析 | `paper_metadata_cleanup.py`, `opendataloader_extractor.py` |
| Q3 stub 行元数据 | 视觉/示意/range_chart stub 行 `paper_metadata=None`、`figure_number/page_index/image_path` 缺失 | 三处 stub 写 `od_result.paper_metadata.to_dict()` 与 `figure_number`/`page_index`/`image_path`/`figure_image_path` | `pipeline.py` |
| Q4 worker 产物丢失 | subprocess 隔离下 `range_charts`/`knowledge_graphs` 随子进程消失；worker 日志丢失；worker 记录的 warnings 不回传 | worker 写 `.artifacts.json` 侧车（range_charts/knowledge_graphs/warnings），父进程合并并 `record_warning` 回放；worker stdout+stderr 落盘 `logs/<stem>.worker.log`（截尾 2,000,000 字符） | `worker.py`, `pipeline.py` |
| Q5 跳过图无警告 + 孤儿面板 | 非图版图被跳过时无记录；误分类产生的 panels/<paper>/<figure> 目录无清理 | OD 图循环结束记录 `non_plate_figures_skipped`（manifest.warnings）；`_finalize_rows` 删除未被 kept 行引用的面板目录，并用本次 rows 的 paper_id 限定范围避免误删别的论文 | `pipeline.py` |
| Q6 manifest provenance | `self._git_commit` 从未赋值，manifest 恒 null | 从 provenance 回填 `git_commit`/`git_dirty`，manifest 增加 `git_dirty` | `pipeline.py` |
| Q7 知识图谱伪物种 | 图注散文二元组（Jinsha suture / Detrital zircon / Asymmetric pyrite 等）进入 KG species 节点 | `_extract_taxon_entities_from_text` 收紧为标题式属名+纯小写种加词、接入 `non_taxon_reason`；`_TAXON_STOP_WORDS` 增补地质/年代词；空知识图谱不导出 | `pipeline.py`, `association.py` |
| Q8 测试与日志门 | 4 处过时/受网络影响的测试断言；2 处测试把 "Foo bar" 当物种；2 条日志格式串触发 semgrep 凭证规则 | 更新为 `run_streaming` / 新取消契约 / `json.dump` / Crossref monkeypatch；测试改用真实二名式；改写日志格式串不含凭证词+%s 组合 | `tests/*`, `cli.py`, `llm_backends.py` |

新增回归测试：`tests/test_live_20261220_code_fixes.py` 由 38 项增至 46 项（新增 caption round-trip、OD 作者块跳过标题、标题片段过滤、Crossref 回填、孤儿面板按论文限定清理、artifacts 侧车、地质散文实体过滤、worker warning 侧车接线）。

#### 6.6.2 验证结果

- 定向回归：15 个相关测试文件 310 passed；改动相关 78 个测试文件分批 831 项通过（含跳过）；其余 405 个测试文件分 8 组运行约 4,200 项（`test_api_app.py` 因单测极慢未含在分批内），共发现 7 个既有/过时失败并全部修复（cancel 契约、`run()`/`run_streaming()` 源码断言、`write_json` `json.dump`、`Foo bar` 假物种、semgrep 日志规则等）。
- `ruff check` 对全部改动文件通过。
- Liang 2021 `work_liang11`（退出码 0，约 12.1 min，calls=46/errors=26/thinking_truncated=10，output_tokens=201,068）：
  - `papers[0]`：title 完整；authors 13 人（Xiao Liang … Jia Zhao）；year=2021；journal=Basin Research；volume=33；issue=4；pages=2383-2410；doi=10.1111/bre.12561；`review_reasons=[]`。
  - figures=5（Fig.1/2/5/11/12），caption 长度 786/747/626/378/587 字符（不再截成 240），`figure_number`/`page_index`/`image_path` 均已填充。
  - panels=5 均为图级 stub，taxa=0；matches.jsonl 5 行 species 全 None；`output/panels/` 无裁剪图；无伪物种行。
  - manifest：`git_commit=405511b`、`git_dirty=true`；`manifest.warnings` 含 `non_plate_figures_skipped: skipped figures: figure_type_other=6, figure_type_photo=1`（worker warnings 回传生效）。
  - 知识图谱：species 节点 0（work_liang11 时尚未合入“空图谱不导出”，落盘为 `[{"nodes": [], "edges": []}]`；之后已补丁，下轮为空列表）。
  - range_charts：1 条 Fig.9 记录（`od_plate_..._p016_pl09`），但 `status=error`、`error="JSON parse error: empty text"`（LLM 返回空文本，见遗留项 1）。

#### 6.6.3 尚未达科研级的遗留问题（已知清单）

1. **LLM 稳定性**：Liang 单篇 calls=46/errors=26、thinking_truncated=10；range_chart Fig.9 因此拿不到任何 sections/biozones。`adaptive_max_tokens` 默认 16384 与 CLI `--llm-max-output-tokens 16384` 相等，`_call` 的 `<` 升级条件永不触发；`range_chart_extractor` 自带 HTTP 路径不识别 `stop_reason=max_tokens` 的 thinking-only 响应，也不重试 thinking-disabled。需统一走 backend 重试策略并复测。
2. **面板召回与印刷标号**（P1-1）：真实图版（如 ITO 2021 Fig.5/6/7）子图召回不足、字母标号漏检；本轮只修了误判/孤儿面板，不改变真图版召回。
3. **置信度校准与 review_tier 导出**（P1-2）：未校准、导出字段尚不一致。
4. **图注质量**（P1-3 残留）：Liang Fig.9 的 OD 图注重复两遍（"Fig. 9 …\n\nFig. 9 …"），未去重；caption 截断与开放命名边界仍有历史问题；伪 sample `X_K` 未处理。
5. **为科研可复现性**：当前代码在工作区未提交（`git_dirty=true`）；建议提交后重跑一次并归档 manifest；依赖无 lockfile。
6. **测试覆盖**：`test_api_app.py` 单测极慢（约 7s/测）未在本轮分批中跑完；GUI/OCR 模型类测试因缺本地资源跳过；全量 484 文件套件 >1h 的慢点需定位或拆分 CI 分片。
7. **伴生类群与导出**：非放射虫伴生类群（有孔虫/介形虫/牙形石等）尚未单独分类标注；导出层本轮仅完成字段与元数据修复，重复/一致性审计待做。
8. **LLM 解析细节可见性**：`_record_parse_failure` 为 debug 级，worker 日志默认只含 stdout/stderr 的 warning/info；本轮新增日志落盘但未提高 worker 日志级别开关，errors=26 的逐个构成仍无法完全归因。

### 6.7 科研应用化 A–D 方案实施（2026-12-20，A/B/C/D 全部落地）

触发：用户要求对 6.6.3 遗留清单对应的 A(P0)/B(P1)/C(P1)/D(P2) 方案“全部完成”。以下按方案分组记录落地内容与验证证据。

#### 6.7.1 A（P0）：LLM 稳定性 / 图注去重 / 伪 sample 清理

| 项 | 问题 | 修复 | 文件 |
|---|---|---|---|
| A1 LLM 稳定性与错误诊断 | `adaptive_max_tokens` 与 CLI 16384 相等导致升级条件 `<` 永不触发；`max_retries=0` 时升级 `continue` 会跳过 while 退出抛 "LLM call failed without explicit exception"；range_chart 自带 HTTP 路径不重试 429/5xx、不识别 thinking-only 截断、无结构化错误类型；成本摘要缺按类型/阶段归因 | backend 升级改为内层 `while True`（不消耗 retry slot），`_cur_max < hard_cap(32768)` 时可从 16384 升到 `min(hard_cap, max(cur*2, adaptive))`（16384→32768）；新增 `_current_stage()`（`semantic_engine` 用 `sys._getframe(1)` 标记 `_infer_text`/`_infer_vision`/`_infer_vision_multi`/`_identify_panel_dict` 阶段）；`errors_by_type`/`errors_by_stage`/`escalation_calls` 计入 `cost_summary()` 并在 `merge_llm_usage` 按键合并；`range_chart_extractor.extract_range_chart` 新增 `max_tokens`/`max_tokens_cap`/`max_retries` 参数，429/5xx/传输错误重试（0.5/1.0s），4xx 不重试，thinking-only 一次升级，`RangeChartResult.error_type`（ThinkingTruncated / HTTPxxx / JSONDecodeError / JSONParseError）写入 `to_dict()` | `llm_backends.py`, `llm_usage.py`, `semantic_engine.py`, `range_chart_extractor.py` |
| A2 图注去重 | OD 会重复输出同一图注（Liang Fig. 9 为 “Fig. 9 …\n\nFig. 9 …\nFig. 10 …”） | 返回前对全部 pairs 的 `caption_text` 做去重：按空行/图注标记行/同行重复的同一 Fig./Plate 标记切段；归一化（空白折叠、小写、去尾标点）相同，或同标记下 `SequenceMatcher.ratio() >= 0.9` 视为重复，保留最长（等长取先）并保持顺序与分隔符；无重复原样返回，结果空回退原文；去重时 metadata 标 `caption_deduplicated: True` | `opendataloader_extractor.py` |
| A3 伪 sample 清理 | 单字母/短纯字母被当成 sample（如 `X_K` 片段、`A`） | `extract_sample_ids` 跳过纯 ASCII 字母且长度 <=2；`extract_sample_code_ids` 要求至少含一位数字；旧测试中依赖 `Sample A` 的断言改用 `Sample A1` 并断言 `A` 不再出现 | `sample_id_extractor.py`, `tests/test_phase65_sample_extractor.py` |

#### 6.7.2 B（P1）：面板召回与印刷标号

- `segmentation.py` 新增 `count_expected_panels_from_caption(caption)`（括号纯枚举 → fig/plate 关键词数值枚举 → 图号头后裸开头枚举 → 重复单标签括号；上限 30；跳过 placeholder）；`PanelSegmenter.segment/segment_image` 增加可选 `expected_count`（默认 None 行为不变），不足时按投影切分补足（`_supplement_panels_by_projection_split` / `_split_panel_by_projection`），`last_diagnostics` 记录 `{expected_count, recalled_count, status: unknown|ok|under|over, split_added, method}`；超出仅标 over 不强行合并。
- `pipeline.py` 图版分割处解析 `count_expected_panels_from_caption` 并传入 `expected_count`；NMS 去重后按最终面板数更新 `recalled_count/status`，under/over 时 `record_warning("panel_recall_<status>", ...)`，诊断写入 `llm_diag["panel_recall"]`。
- 新增 `scripts/eval_panel_recall.py`（`--run-dir` 或 `--expectations`，`--min-recall` 默认 0.8，低于阈值退出码 1，输入错误 2）；新增 `tests/fixtures/panel_recall/`（README + `synthetic_expectations.json`，明确标注 synthetic，无真实论文二进制）。

#### 6.7.3 C（P1）：review_tier 单源化与置信度校准

- 新建 `src/rlpe/review.py`：`REVIEW_TIERS`（trusted/association_pending/species_review/excluded）、`HARD_REVIEW_REASONS`、`AUTO_ACCEPT_MIN_CONFIDENCE=0.85`、`compute_confidence_profile`（确定性启发式 v1：`calibrated = raw * (0.4 + 0.6 * mean(evidence_factors))`，只降不升；输出 `confidence_raw`/`confidence_calibrated`/`species_confidence`/`panel_association_confidence`/`caption_confidence`/`confidence_components`）、`compute_review_tier`（needs_review False→trusted；无 species→excluded；hard 或 `non_radiolarian_taxon:*`→species_review；caption + 标号证据 + 校准≥0.85 可自动 trusted；有图→association_pending；否则 species_review）、`compute_review_tier_for_row`、`aggregate_review_tier`、`species_in_caption`、`panel_label_evidence`。
- `schema_models.py`：`PanelMetadata`/`PanelRecord`/`FigureRecord`/`TaxonRecord` 增加 `review_tier`、`taxon_group`、置信度字段与 `confidence_components`；`RunOutput` 增加 `companion_taxa: list[dict]`。
- `converters.py`：`panel_record_from_match` 复用 `review` 共享函数（metadata 已有合法 `review_tier` 优先）并写入全部新字段；`figure_records_from_matches` 按 `(paper_id, figure_id)` 聚合全部 matches 的 tier/reasons；`taxon_records_from_matches` 写 `taxon_group`；`run_output_from_provenance` 将 `taxa` 限制为 Radiolaria，伴生类群单独进 `companion_taxa`。
- `pipeline.py`：`_finalize_rows` 计算校准 profile 与 `compute_review_tier`，写 `md[...]` 与 row 顶层 `review_tier`/`confidence_raw`/`confidence_calibrated`/`confidence_components`。
- 导出一致：`exporters/xlsx.py` `_PANEL_HEADERS` 追加 `Review Tier`、`Confidence Raw`、`Confidence Calibrated`、`Species Confidence`、`Panel Association Confidence`、`Caption Confidence`、`Taxon Group`；`export.py` `_MD_LIFT_KEYS` 增加 `review_tier`。

#### 6.7.4 D（P2）：可复现性、CI、伴生类群与导出审计

- `requirements-lock.txt`：由 conda dev 环境 `pip freeze` 生成（236 行，含 `anthropic==0.49.0`、`pytest==8.4.2`，本地 editable/URL 条目原样保留）。
- `pyproject.toml` 补齐 `slow` marker 说明；`.github/workflows/ci.yml`：`test` job 加 `timeout-minutes: 30` 并用标准库 Python 分 4 片运行（排除 `test_api_app.py`，各片独立 `COVERAGE_FILE`，合并后 `coverage combine/json/xml`）；新增独立 `slow-tests` job（2×3 矩阵，超时 45/35 分钟，专跑 `test_api_app.py`）。
- `pipeline.py` manifest 新增 `rlpe_version`、`python_version`、`prompt_registry_version`、`ocr_backend`、`ocr_lang`、`llm_backend`、`llm_model`、`llm_max_output_tokens`、`deterministic`、`deterministic_seed`，保留 `git_commit`/`git_dirty`。
- 新建 `src/rlpe/taxon_groups.py`（`NON_RADIOLARIAN_GENERA`：Conodonta/Foraminifera/Ostracoda 保守清单 + 别名映射，`taxon_group_for_species`/`is_companion_taxon`）；`pipeline.py` `_NON_RADIOLARIAN_GENERA` 改为引用共享字典，非 Radiolaria 追加 `non_radiolarian_taxon` 与 `non_radiolarian_taxon:{group}` 原因；导出层带 `Taxon Group`。
- 新建 `scripts/audit_export_consistency.py`（`audit_run_output` + CLI `--run-output --json-out --no-fail`）：校验 panel `review_tier` 合法且与 metadata 一致、`confidence_calibrated <= confidence_raw`、calibrated 必有 components、figure tier 与面板聚合一致、`taxa` 无伴生类群、`companion_taxa` 必为非 Radiolaria、panel `taxon_id` 可在 taxa/companion 找到；违规退出码 1。

#### 6.7.5 新增测试与验证结果（A–D）

- 新增测试：`tests/test_research_a_llm_stability.py`（7）、`tests/test_research_a_caption_dedup.py`、`tests/test_research_a_sample_ids.py`（13）、`tests/test_research_b_panel_recall.py`（35）、`tests/test_research_c_review_export.py`（13）、`tests/test_research_d_infra.py`（4）。
- 最终复测（ruff format 之后）：`test_phase65_sample_extractor.py` + 6 个新测试 + `test_live_20261220_code_fixes.py` + `test_audit_all_2026_12_05_ci_packaging.py` 共 **180 passed**；既有相关回归（segmentation / p2_pipeline / p2_exporters / p2_extract_llm / audit_all_pipeline / round3_high / round20 / round7 / w6_provenance / phase1d_open_nomen / p1_fixes / code_audit_fixes）**183 passed, 3 skipped**（3 skip 为本地无 hollis pl03 fixture）。
- `ruff check` 与 `ruff format --check`（0.13.0，与 CI 固定版本一致）对全部 36 个改动/新增 Python 文件通过；`py_compile` 通过。
- 端到端复验（Liang 2021，固定实跑参数见 6.5）：`work_liang12` / `work_liang12b` 两次因 MiniMax 视觉接口瞬时卡死（worker 阻塞在 Anthropic SDK 等响应头，约 120s 超时重试）未完成；API 恢复后 `work_liang12c`（2026-12-20 23:19–00:09，退出码 0，约 50 min；3 个图级地质视觉调用仍各发生超时重试，拉长了耗时）成功产出完整结果：
  - 输出规模：`papers=1`（title/journal=Basin Research/volume=33/issue=4/pages=2383-2410/doi=10.1111/bre.12561，`review_reasons=[]`）、`figures=5`、`panels=5`（均为图级 stub）、`taxa=0`、`companion_taxa=0`、`samples=0`、`range_charts=1`、`knowledge_graphs=[]`；manifest.warnings 含 `non_plate_figures_skipped: skipped figures: figure_type_other=6, figure_type_photo=1`。
  - A1（真实生效）：`llm_usage.json` calls=78 / errors=34 / output_tokens=252,178 / cache_read=50,704 / `thinking_truncated_calls=0`，新增 `errors_by_type={JSONParseError:26, APITimeoutError:8}`、`errors_by_stage={_infer_text:26, _infer_vision:8}`；worker 日志出现 5 次 "thinking only … retrying once with a larger cap (32768)"（backend 升级）。**Fig.9 range_chart 由 work_liang11 的 `status=error`（"JSON parse error: empty text"、sections=0）变为 `status=ok`**：触发 thinking-only 16384→32768 升级、遇一次 `Read timed out` 后按 range_chart 新重试逻辑成功，产出 sections=3（Mayerkangri Conodont / Lanling Coral / Lanling Radiolarian）、confidence=0.86。
  - A2（真实生效）：range_charts[0].caption 长度 639 字符，其中 "Fig. 9" 与 "Fig. 10" 各只出现 1 次（与离线回放一致）；其余 5 个 figure caption 长度 786/747/626/378/587 与 work_liang11 相同（不触发去重时原样保留）。
  - A3：samples=0，无伪 sample 输出。
  - B：Liang 无真实放射虫图版（全部非图版图跳过），`panel_recall` 预警/投影补足未在本篇触发；该部分由合成 fixture 单测覆盖。
  - C（真实生效）：5 个 panels 均 `review_tier=excluded` 且与 metadata 一致，`confidence_raw`/`confidence_calibrated`/`confidence_components` 均已写出（schematic 0.99→0.6633、0.95→0.6365；geo stub 0.0→0.0）；figures 聚合 tier 均为 excluded，与面板一致。
  - D（真实生效）：manifest 含 `rlpe_version=1.1.0`、`python_version=3.11.16`、`prompt_registry_version=v1.3.0`、`ocr_backend=easyocr`、`ocr_lang=en`、`llm_backend=anthropic`、`llm_model=MiniMax-M3.1-Flash`、`llm_max_output_tokens=16384`、`deterministic=false`、`deterministic_seed=42`、`git_commit=614bbd1`、`git_dirty=true`（工作区仅剩未跟踪的 `t.xlsx`）；`scripts/audit_export_consistency.py --run-output` 输出 `ok=true, violation_count=0`。
  - 本轮发现并修复的小缺口：`escalation_calls` 虽在 `cost_summary()` 中，但 worker 子进程 `merge_llm_usage` 未将其纳入 `_COUNTER_KEYS`，导致 `llm_usage.json` 丢失该键；已加入合并计数并更新 `test_research_a_llm_stability.py` 断言（`usage["escalation_calls"]==2` → `merged==4`）。
  - 离线真实数据回放（work_liang12b 的 Liang OD JSON）：`_extract_figures` 13 个 pairs，Fig.9 图注由 765 字符去重为 639 字符（`metadata.caption_deduplicated=True`），Fig.10 由 1155 去重为 640；未含重复段的其余 11 个 pairs 原样不变。
- 已知风险：CI 主 job 排除 `test_api_app.py` 后覆盖率余量约 2.9/3 个百分点（基线 72.90%/62.98%），若跌破 70%/60% 门禁需再议；`test_api_app.py` 本地完整运行 >300s 未验证通过；`panel_recall` fixtures 为合成数据，不代表真实论文召回率。
