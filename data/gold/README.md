# Gold 标注溯源说明（2026-10-23，B5 评估方法论审查）

`data/gold/*.jsonl` 各文件的生成方式不同，**独立性差别很大**。以本目录
数据汇总出的指标只有在理解下表后才能正确解读：

| 文件 | 构建方式 | 独立性 |
|---|---|---|
| `pouille2014.jsonl` | 手工录入种名清单（`_POUILLE_GOLD_RAW`） | 手工金标（可信） |
| `baumgartner2008.jsonl` | 手工录入（`build_gold_baumgartner2008.py`） | 手工金标（可信） |
| `bragin2025.jsonl` | 手工录入（`build_gold_bragin2025.py`） | 手工金标（可信） |
| `hollis2006.jsonl` | 独立实现的行解析器（`_build_gold_hollis`，与生产解析器不同实现） | 半独立 |
| `bandini2011.jsonl` | 人工核验图注文本 → 解析器配对（`build_gold_bandini_pl070809.py`） | 文本经人工核验，配对为机器 |
| `danelian2006.jsonl` | 运行生产解析器 + 属名缩写/开放命名修正（`build_gold_danelian2006.py`） | **部分循环**：与生产管线共享同一解析器，F1 是解析器自洽上限，非独立精度 |
| `beccaro2006.jsonl` | 图注驱动构建器（`build_gold_beccaro2006.py`） | 图注派生 |
| `boughdiri2007.jsonl` | 图注驱动构建器（`build_gold_boughdiri2007.py`） | 图注派生 |
| `feng2007.jsonl` | 图注驱动构建器（`build_gold_feng2007.py`） | 图注派生 |

## 循环论证问题与已采取的措施

`build_gold_from_captions.py` 曾把 `_regex_parse_caption`（生产管线的
regex 回退解析器，`association.py` 直接调用）的输出直接写为本目录的
"金标"——同一段代码既当考生又当出题人，danelian2006 / bandini2011 的
指标因此天然虚高。

已采取措施（2026-10-23）：

1. `build_gold_from_captions.py` 的解析器回声输出改道
   `data/gold_scaffolds/<name>.parser_scaffold.jsonl`，供人工复核；
   不再写入本目录。
2. `scripts/eval/eval_all_gold.py` 在汇总报告中打印每个论文的金标来源标注。
3. 论文发表级的 panel 级指标请只用**手工金标**
   （pouille2014 / baumgartner2008 / bragin2025）或 2026-09-06 的
   51 物种人工核验测试重新标定。

注意：`danelian2006.jsonl` 与 `bandini2011.jsonl` 仍保留在本目录（多个
脚本与测试引用），但解读这两个文件的评估结果时必须记住其溯源等级。
若需要完全独立的重评，请以人工核验版本替换。
