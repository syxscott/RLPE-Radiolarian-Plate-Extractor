# Ito 2021 实跑验收记录（2026-12-20 缺陷修复）

对应计划：`docs/plans/2026-12-20-live-test-defects-fix.md` Task 1–12。
工作目录：`D:/rlpe_out/live_20261220/work_ito7`（日志 `run_ito7.log`）；对比基线：`work_ito3` / `work_ito6`。

## 实跑命令

在计划 Step 1 的命令基础上仅追加 `--batch-worker-timeout-sec 10800`（默认自适应 5280s 对新配置偏紧，属超时保护而非功能变更）。

- 开始 02:28:28，完成 03:07:00（约 38.5 分钟）
- 结果：`processed=1 rows=112 output=.../work_ito7/output`
- 阶段耗时（py-spy 观察）：图版处理 2:28→2:40 → cross_figure_linker LLM ~2:40→3:00 → `_verify_panel_pairings` 隔离 OCR 3:00→3:07
- 完成后 `_checkpoints/b8aac33b484db394.done` 存在，`b8aac33b484db394.figures.jsonl` 已按 Task 11 设计删除

## before / after 对比

| 指标 | ito3 | ito6 | ito7（本轮） |
|---|---:|---:|---:|
| rows | 74 | 89 | **112** |
| species 行 | 6 | 7 | **13** |
| taxa | 4 | 5 | **10** |
| figures | 6 | 6 | **7** |
| panels（PNG） | 175 | 175 | **146**（见偏差说明） |
| mean panel confidence | 0.140 | 0.128 | **0.143** |
| LLM calls | 378 | 434 | **324** |
| LLM errors | 80 | 64 | **6** |
| caption_parse_incomplete | 48 | 82 | **18** |
| low_confidence | 68 | 82 | 99 |
| positional_panel_association | 6 | 8 | 41 |
| missing_printed_panel_id | 6 | 6 | 37 |
| warnings | 75 | 89 | 137 |

## 断言逐条核对（计划 Task 12 Step 2）

1. **✅ 图件唯一配对**：Fig.4 (`od_plate_b8aac33b484db394_p004_pl04`) → `imageFile4.png`；Fig.5 (`..._p005_pl05`) → `imageFile5.png`；7 个 figure 的 image basename 为 4,5,6,7,8,9,10，互不重复。
2. **✅ caption 完整（work_ito7 内 Fig.4/Fig.6 断言通过）**：Fig.4 caption 含 `(7) Triassocampe? sp.` 且完整到 `(9–11) Conodont fragment.`；Fig.6 caption 含 `(2–20, 22, 23, 25–28) Closed nassellarian.`（保留 en dash）。
3. **✅ 开放命名保留**：所有 caption 原文含 `sp. cf.` 的物种行均保留 `cf.`，`metadata["open_nomenclature_strength"] == "cf."`，confidence 均 ≤0.55（实际全部 0.55）：
   - `Japonocapsa sp. cf. J. japonica`
   - `Striatojaponocapsa sp. cf. S. conexa`
   - `Yaocapsa sp. cf. Y. mastoidea`
   - `Striatojaponocapsa sp. cf. S. plicarum`
   - `Yaocapsa sp. cf.Y. mastoidea`（Fig.8 p1，caption 原文即无空格）
4. **✅ 描述词不入双名**：taxa 无 `genus == "Closed"`；`Closed nassellarian` 不再被抽成 taxon（10 个 taxa 中不含它；该批行 species 为 None）。
5. **✅ 元数据修正**：`papers[0].title == None`（`review_reasons` 含 `title_looks_like_running_header`）；`journal == None`（`journal_looks_like_taxon_fragment`）。
6. **✅ 样本号修复**：`samples` 为空（旧版 3 条 `L_(1)/L_(7)/L_(3)` 消失）。
7. **⚠️/✅ LLM 用量**：`llm_usage.json` 为 `calls=324, errors=6, input_tokens=82002, output_tokens=534514, cache_read_input_tokens=192046`。errors 从 80/64 降至 6。`thinking_truncated_calls` 字段在本次运行产物中**缺失**：计数在运行期间只挂在 backend 对象上，持久化到 `cost_summary()` / `llm_usage._COUNTER_KEYS` 属于实跑后发现漏项、随后在 `ee16c83` 补齐；已核对写入链路 `pipeline.py:1868-1882` → `_collect_llm_usage()` → `collect_llm_usage()`（复制 `backend.cost_summary()` 全部键）与 `worker.py:72-78` → `merge_llm_usage()`（`_COUNTER_KEYS` 已含 `thinking_truncated_calls`），并有单测覆盖；未整篇重跑 Ito。
8. **⚠️ panels 数量**：本轮 146（非 ≥175）：pl04=11、pl05=26、pl06=28、pl07=17、pl08=24、pl09=20、pl10=20。
   - 差异原因：旧版 Fig.4 与 Fig.5 共用 `imageFile5.png`，Fig.4 被切成 36 个错误面板（对应 `p004_12`）、Fig.6 也用了非自身图（35，对应 `p006_02`）；修复后 Fig.4 用自己的 `imageFile4.png` 切出 11 个面板、Fig.6 用 `imageFile6.png` 切出 28 个，图件数从 6 变 7，净变化 -29。
   - `Fig.7`/`Fig.8`/`Fig.9` 均进入最终 figures（本轮共 7 个 figure 为 Fig.4–10；Fig.1–3 未进入 plate 路径）。
   - Fig.8 为 24 面板，与其 caption 标号 (1–5)+(6–23)+(24) = 24 一致；旧断言「Fig.8 需有 25 面板」来自旧版错误切分。
   - 逐图对账（检测面板数 / caption 标号数）：Fig.4 11/11、Fig.5 26/36、Fig.6 28/35、Fig.7 17/26、Fig.8 24/24、Fig.9 20/20；旧版 Fig.7 同样是 17 面板，说明 Fig.5/6/7 的面板切分召回低于 caption 标号数是既有检测器召回问题（非本轮配对变更引入），未在计划范围内修改。

## 实跑后追加修复（commit `f7d1465`）

实跑产物复核时发现三处与 Task 1/2/6 同类缺陷，已在用真实 OD JSON 离线复算 + 单测验证后修复（未再整篇重跑 Ito）：

- **Fig.5 caption `Middle5 Jurassic`** → `_normalize_od_caption_text` 删除标题段中与图号相同、紧贴单词末尾的重复数字，实跑 OD JSON 复算得 `Fig. 5 Middle Jurassic radiolarians from the Omama Complex. ...`（完整 36 个标号）。
- **Fig.10 caption 截断 + 前缀重复**：OD 把 caption 头放在单元素 `list` 的 list item 里，后续 `paragraph` 是标号续行。`_stitch_caption_blocks` 现对 list item 内容做前缀归一化，并在单元素 caption-list 后按「未完成或下一段以标号组 `(n, m)` 开头」合并续行；实跑 OD JSON 复算得 `Fig. 10 Middle Jurassic radiolarians from the Kurohone–Kiryu Complex. (1, 4) Striatojaponocapsa sp. cf. S. plicarum (Yao). (2, 3, 5) Closed nassellarian. (6) Eucyritidiellum sp. (7) Archaeodictyomitra sp. (8–18) Hsuum sp. (19) Parahsuum sp. (20) Paronaella? sp.`。
- **`Conodont fragment` 被当成双名**：`taxon.py` 新增 `INFORMAL_DESCRIPTOR_TOKENS`（nassellarian/spumellarian/radiolarian/indeterminate/fragment/test/shell/skeleton/spine/valve/piece/debris/cone 等）；`sanitize_species_value` 对第二词命中的值返回 `drop / informal_descriptor`（行保留、species → None），`converters._taxon_parts` 返回 genus/epithet 为 None、qualifier 保留原串。

回归：`tests/test_live_20261220_*.py` + `test_opendataloader_list_item_captions.py` + 受影响 taxon/converter 测试共 **81 passed, 1 skipped**（跳过项为缺外部 Bandini OD JSON 的既有用例）。新增用例见 `test_live_20261220_caption_stitch.py`、`test_live_20261220_taxon_informal.py`。

## 基线既有失败（与本轮无关）

`tests/test_phase61_ocr_token_type.py::test_extract_species_tokens_returns_only_species`：在 `c552f8d` 基线 worktree 复现同样失败，未在本轮计划范围内。
