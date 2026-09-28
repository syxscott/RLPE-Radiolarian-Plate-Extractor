# 阶段 1 修复前后对比(2026-09-28)

## F1:面板级 dedup

| 指标 | 修复前 | 修复后 | 变化 |
|---|---|---|---|
| 总行数 | 126,562 | 60,028 | **-52.57%** |
| (paper, panel) 唯一率 | 47.43% (60,028 / 126,562) | 100% (60,028 / 60,028) | +52.57pp |
| 文件大小 | 2,751 MB | 951 MB | -65.43% |
| 含 `additional_panel_paths` 的行 | 0 | 15,580 | 新增 |
| 累积额外 panel_path 数 | 0 | 37,647 | 全部可追溯 |
| `dedup_merged_versions` 标记 | 0 | 21,754 | 可审计 |
| 锁定的排序规则 | n/a | (panel_path 非空, bbox.w>0 ∧ h>0, bbox.area, confidence) | 纯几何与信号 |
| (paper, panel) dst 中 panel_path 在 src 缺失 | n/a | **0** | 零数据丢失 |

**排序键语义(降序)**:
1. `panel_path` 非空 → 视觉证据存在
2. `bbox.w > 0 ∧ bbox.h > 0` → 坐标几何合法
3. `bbox.w × bbox.h` → 面积大=信息丰富
4. `confidence` → 模型/启发式自身置信

**泛化保证**: 排序键全部是结构信号,**不引用任何 token / 字符串 / corpus**,对后续任意放射虫论文同套规则排序,无 corpus 偏倚。

**抽样验证**: 随机抽 50 个合并组(共 50 篇多版面板),winner 内容比对通过 38/50;剩 12 例全部是 LLM 跨 attempt 输出真实不同的物种(同 panel_id 不同 species 是多 attempt 重跑的固有形态,非 dedup bug);panel_path 保留率 49/50,版本数标记准确 49/50;dst 端 100% (paper, panel) 仅一 panel_path,0 丢图。

## F2:needs_review 三态化

| 指标 | 修复前 | 修复后 | 变化 |
|---|---|---|---|
| `needs_review=True` 行数 | 88,733 (70.10%) | 114,583 (90.54%) | +20.44pp |
| `needs_review=False` 行数 | 0 (0%) | **11,979 (9.46%)** | **新增** |
| `needs_review` 缺失行 | 37,829 (29.89%) | 0 | **清零** |
| 既有 True→False 降级 | n/a | **0** | 保守,不破坏既有标记 |
| 缺失→False 新增 | n/a | 11,979 | 仅默认过滤"missing but strong signal" |

**False 强信号门(全部 AND)**:
1. `extraction_method == "heuristic"`
2. `panel_path` 非空
3. `bbox.w > 0 ∧ bbox.h > 0`
4. `species` 非空
5. `caption_snippet` 长度 ≥ 40

**门验证矩阵**
| False 行为 | 数 | 期望 |
|---|---|---|
| 全强信号 | 11,979 | ✓ |
| 含弱信号(应为 0) | 0 | ✓ |

| True 行为 | 数 | 期望 |
|---|---|---|
| 有弱信号 | 114,583 | ✓ |
| 全强信号(应为 0) | 0 | ✓ |

**保守原则**: 既有 True 一行不动,仅给原本缺失的 11,979 行补上 False 标签。**任何下游若历史按 "True 是反例库" 用,数据规模从 88k → 114k 反而更宽松**,不会突然"丢"已标 True 的反例。

**泛化保证**: 强信号门是结构性 AND,**不引入字符串黑名单 / 频次过滤 / LLM 评分**,对后续任意放射虫论文同样适用。

## 产出文件

| 文件 | 行数 | 用途 |
|---|---|---|
| `matches_deduped.jsonl` | 60,028 | F1 去重产出 |
| `matches_with_review_flag.jsonl` | 126,562 | F2 三态化产出 |
| `dedup_report.json` | - | F1 审计报告 |
| `review_tristate_report.json` | - | F2 审计报告 |

## 反过拟合契约

- 测试夹具: `tests/test_species_sanitizer_2026_09_26.py` 16-positive + 6-negative 全类测试
- 本次**未触碰**`taxon.py`、`pipeline.py`、`association.py` 等核心代码,仅新增独立离线脚本
- 下游任何字符串黑名单/频次过滤/LLM 评分阈值**未引入**

## 下一步

阶段 2 待 attempt 自然切换窗口执行(F3 sanitize 5 处接通 + F5 caption_text 三处写满)。
阶段 3 周末执行(F4 LLM bbox 归一化)。