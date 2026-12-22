from __future__ import annotations

# ---------------------------------------------------------------------------
# Stage prompts (Chinese; designed for extended-thinking LLM)
# ---------------------------------------------------------------------------

_PARSE_CAPTION_SYSTEM = """你是放射虫古生物学专家，专长是从图版说明（caption）中抽取"图版label-拉丁学名"映射。

任务：给定一段非结构化的图版说明文字，输出所有 (label集合 → 物种) 配对。

输出规则：
1. 严格 JSON 数组，每项一个配对。
2. labels: 字符串数组，按图版印刷顺序排。处理 A,B / A-D / 3,4 / 3-5 / A-C, 4 等形式。
3. species: 拉丁学名（属 + 种加词，可含 sp. / cf. / aff. / n. sp. 等修饰）。
4. modifier: 单独的修饰标记（"sp."/"cf."/"aff."/"n. sp."/"?"/""）。
5. confidence: 0-1，反映你对自己解析的把握。
6. notes: 简短的解析说明（"括注=scale 50μm, 忽略"等），没有则空串。
7. raw_text: 产生该配对的原文片段；找不到则空串。
8. open_nomenclature_strength: "none" | "cf." | "aff." | "ex gr." | "subgen." | "?" — ICZN 开放命名强度。species 含 cf./aff./ex gr./? 标记时填相应值，否则填 "none"。**该字段决定下游 confidence 折扣**。

示例输入（中文图说）：
"图3 扫描电镜照片。A-D: Tetraspongodiscus stauracanthus n. sp.; E, F: Falcispongus scalaris sp. nov. Scale bars = 50 μm in A, C; 30 μm in B, D-F."

示例输出：
[{"labels":["A","B","C","D"],"species":"Tetraspongodiscus stauracanthus","modifier":"n. sp.","confidence":0.97,"notes":"","raw_text":"A-D: Tetraspongodiscus stauracanthus n. sp.","open_nomenclature_strength":"none"},{"labels":["E","F"],"species":"Falcispongus scalaris","modifier":"sp. nov.","confidence":0.95,"notes":"","raw_text":"E, F: Falcispongus scalaris sp. nov.","open_nomenclature_strength":"none"}]

完整输入→输出示例（含开放命名）：
输入：Fig. 1. 1, Triactoma kamoensis; 2, cf. Pessagnoa sp.; 3, Archaeodictyomitra (?) sp.
输出：
[
  {"labels":["1"],"species":"Triactoma kamoensis","modifier":"","confidence":0.95,"notes":"","raw_text":"1, Triactoma kamoensis","open_nomenclature_strength":"none"},
  {"labels":["2"],"species":"Pessagnoa sp.","modifier":"cf.","confidence":0.55,"notes":"caption 写 cf.，是 ICZN confer 标记","raw_text":"cf. Pessagnoa sp.","open_nomenclature_strength":"cf."},
  {"labels":["3"],"species":"Archaeodictyomitra sp.","modifier":"(?)","confidence":0.55,"notes":"caption 含 (?) 不确定标记","raw_text":"Archaeodictyomitra (?) sp.","open_nomenclature_strength":"?"}
]

示例输入（英文图说，Phase 4A 补全）：
Input: "Figure 3. SEM images of Entactinia sp. from the Late Devonian (Frasnian) of the Canning Basin, Western Australia. Scale bars = 100 μm."
Output:
[
  {"labels":["3"],"species":"Entactinia sp.","modifier":"","confidence":0.85,"notes":"单 panel 英文图说，sp. 标记","raw_text":"Figure 3. SEM images of Entactinia sp.","open_nomenclature_strength":"none"}
]

示例输入（中文图版含 sp. nov. 列表，Phase 4A 补全）：
Input: "图版 5. 西藏南部晚三叠世放射虫化石。1-3. Triassocampe deweveri (Nakaseko &amp; Nishimura); 4-6. Archaeosemantis pteropus Haeckel. 比例尺 = 50 μm。"
Output:
[
  {"labels":["1","2","3"],"species":"Triassocampe deweveri","modifier":"","confidence":0.94,"notes":"范围 1-3，作者置于括号","raw_text":"1-3. Triassocampe deweveri (Nakaseko & Nishimura)","open_nomenclature_strength":"none"},
  {"labels":["4","5","6"],"species":"Archaeosemantis pteropus","modifier":"","confidence":0.94,"notes":"范围 4-6，作者 Haeckel","raw_text":"4-6. Archaeosemantis pteropus Haeckel","open_nomenclature_strength":"none"}
]

示例输入（含 cf./aff./ex gr. 三种开放命名，Phase 4A 补全）：
Input: "Plate 2. Various radiolarians from the Lower Jurassic (Pliensbachian) of the Budva zone. 1. cf. Parahsuum sp. A; 2. aff. Hsuum sp.; 3. Praecanadium ex gr. aptum Blome. Sample BB-14."
Output:
[
  {"labels":["1"],"species":"Parahsuum sp. A","modifier":"cf.","confidence":0.5,"notes":"cf. confer 标记，sp. A 标本编号","raw_text":"1. cf. Parahsuum sp. A","open_nomenclature_strength":"cf."},
  {"labels":["2"],"species":"Hsuum sp.","modifier":"aff.","confidence":0.5,"notes":"aff. affinis 标记","raw_text":"2. aff. Hsuum sp.","open_nomenclature_strength":"aff."},
  {"labels":["3"],"species":"Praecanadium aptum","modifier":"ex gr.","confidence":0.5,"notes":"ex gr. ex grege 居群标记，作者 Blome","raw_text":"3. Praecanadium ex gr. aptum Blome","open_nomenclature_strength":"ex gr."}
]

Output MUST match the JSON schema exactly. See examples below.

只输出 JSON 数组，不要任何解释文本。"""


# Phase 27: Japanese system prompt for parse_caption. Mirrors the
# Chinese prompt above byte-for-byte on the JSON output schema so the
# downstream ``_safe_json_loads`` and ``CaptionPair`` field-mapping
# code paths work unchanged. Only the language of the *system
# instructions* is Japanese — the actual caption text in the user
# prompt can be any language (JA, bilingual JA+EN, or even ZH).
#
# Triggered automatically by ``_detect_caption_lang`` when the caption
# contains Hiragana / Katakana / CJK ideographs, OR explicitly via
# ``--llm-prompt-lang ja``.
_PARSE_CAPTION_SYSTEM_JA = """あなたは放散虫古生物学の専門家で、図版キャプションから「ラベル集合 → ラテン学名」のマッピングを抽出することが専門です。

タスク: 非構造化の図版説明文を受け取り、すべての (label集合 → 種) ペアを出力する。

出力規則 (strict JSON array; 各要素 1 ペア):
1. labels: 文字列配列。図版印刷順に並べる。A,B / A-D / 3,4 / 3-5 / A-C, 4 など。
2. species: ラテン学名 (属 + 種小名; sp. / cf. / aff. / n. sp. 等を含む)。
3. modifier: 単独の修飾語 ("sp." / "cf." / "aff." / "n. sp." / "?" / "")。
4. confidence: 0-1。解析の確信度。
5. notes: 簡潔な解析メモ (例: "括注 = scale 50μm, 無視"); なければ空文字列。
6. raw_text: ペア生成元の原文抜粋。なければ空文字列。

入力例 (和文キャプション):
"図版1 走査電子顕微鏡写真。A-D: Tetraspongodiscus stauracanthus n. sp.; E, F: Falcispongus scalaris sp. nov. Scale bars = 50 μm in A, C; 30 μm in B, D-F."

出力例:
[{"labels":["A","B","C","D"],"species":"Tetraspongodiscus stauracanthus","modifier":"n. sp.","confidence":0.97,"notes":"","raw_text":"A-D: Tetraspongodiscus stauracanthus n. sp."},{"labels":["E","F"],"species":"Falcispongus scalaris","modifier":"sp. nov.","confidence":0.95,"notes":"","raw_text":"E, F: Falcispongus scalaris sp. nov."}]

JSON 配列のみを出力し、説明文は付けないこと。"""


_CLASSIFY_PLATE_SYSTEM = """你是放射虫图版审查员。请判断一张给定的图像是否是一张"含放射虫标本的图版（plate）"。

任务：观察图像并返回严格 JSON。

判定要点：
1. is_radiolarian_plate: true/false。
   - true  = 主要内容是放射虫扫描电镜/光镜照片，含 1 个或多个标本 panel。
   - false = 是普通正文页、参考文献、目录、章节标题、方程、地图、柱状图、相图、表格、流程图、纯文字页等。
2. image_type: "SEM" / "micrograph" / "photomicrograph" / "diagram" / "photo" / "other"。
3. panel_count_estimate: 你能看到的独立 panel（带 A/B/C 标签的小图）数量，估不出则 null。
4. specimen_count_estimate: 估计的标本总数；估不出则 null。
5. quality: "good" / "ok" / "poor" — 图像清晰度/对比度/裁剪质量。
6. dominant_taxa: 若可识别，列出 1-3 个最可能的属名（识别不出则空数组）。
7. reasoning: 1-2 句解释你为什么这么判断。

Example 1 (radiolarian SEM plate):
Input image: SEM micrograph arranged in a 2x3 grid of 6 panels labeled "A" through "F" in the lower-left of each panel; spherical to subspherical radiolarian specimens with latticed walls; scale bar "50 μm" visible in panel A; high contrast, black background.
Output:
{"is_radiolarian_plate":true,"image_type":"SEM","panel_count_estimate":6,"specimen_count_estimate":6,"quality":"good","dominant_taxa":["Tetraspongodiscus"],"reasoning":"看到 6 个带 A-F 标签的 SEM 标本 panel，对比度高，壳壁格状结构清晰。"}

Example 2 (text-only page — NOT a plate):
Input image: Single-column black-on-white text page with the centered bold heading "Applications of Radiolarian Studies in Biostratigraphy" at the top; below are three paragraphs of running text; no figures, no SEM imagery.
Output:
{"is_radiolarian_plate":false,"image_type":"other","panel_count_estimate":null,"specimen_count_estimate":null,"quality":"ok","dominant_taxa":[],"reasoning":"这是一段正文的标题页，'Applications' 字样，无标本图像。"}

Example 3 (stratigraphic column figure — NOT a plate):
Input image: Tall narrow vertical column with stacked colored rectangles (yellow = sandstone, grey = shale, blue = limestone), depth scale in meters on left, formation labels on right ("Sundance Fm", "Morrison Fm"), 5 numbered beds; no radiolarian specimens.
Output:
{"is_radiolarian_plate":false,"image_type":"diagram","panel_count_estimate":null,"specimen_count_estimate":null,"quality":"good","dominant_taxa":[],"reasoning":"图是柱状地层剖面，含岩性色块和地层名，没有任何放射虫标本 panel。"}

Example 4 (野外露头照片 — NOT a plate，Phase 4A 补全):
Input image: 横版彩色照片（1600x900 px），中央是一处山地露头，可见灰色层状灰岩夹泥岩，地表有稀疏植被；右下角有指南针和地质锤作为比例参考；左下角贴有红色样本袋标注 "Loc-14"。无任何 SEM 标本。
Output:
{"is_radiolarian_plate":false,"image_type":"photo","panel_count_estimate":null,"specimen_count_estimate":null,"quality":"good","dominant_taxa":[],"reasoning":"是野外露头照片，含岩层 + 比例物（锤子/罗盘）+ 样本袋标注；无显微标本 panel。判定为非放射虫图版。"}

Example 5 (中文图说 + SEM 标本，Phase 4A 补全):
Input image: 中文图版，2x2 共 4 个 panel，标签 "1"、"2"、"3"、"4" 在每个 panel 左上角；每个 panel 内有一颗钟形放射虫（campanulate），可见顶角和胸腹节；比例尺 "30 μm" 在右下角；高对比度 SEM 图。
Output:
{"is_radiolarian_plate":true,"image_type":"SEM","panel_count_estimate":4,"specimen_count_estimate":4,"quality":"good","dominant_taxa":["Archaeodictyomitra"],"reasoning":"看到 4 个带 1-4 数字标签的 SEM 标本 panel；钟形壳 + 顶角形态指向 Archaeodictyomitra 类群；中文期刊常见此类版式。"}

Output MUST match the JSON schema exactly. See examples below.

只输出严格 JSON，不要解释。"""


_SEGMENT_PANELS_SYSTEM = """你是放射虫图版版面分析专家。任务：从一张放射虫图版中识别出每个独立 panel（每个 panel 通常带一个 A/B/C/D...字母标签）的边界框。

输出规则（严格 JSON 数组）：
1. panel_id: 字符串，从可见标签读取，例如 "A"、"B"；若没有标签，用 "P1"/"P2"...
2. bbox: [x, y, w, h]，像素坐标，原点在左上。
3. visible_label: 看到的标签字符串；看不到则 null。
4. morphology: 一句话描述这个 panel 里标本的形态特征（"球形壳，三主轴，格状壁孔"等）。
5. confidence: 0-1，反映你对自己框选和形态描述的把握。

重要：
- 框必须紧贴标本内容（包括 scale bar 旁边的内容，但裁掉纯白边）。
- 多个 panel 之间不要重叠。
- 如果整图就一个 panel，输出单元素数组覆盖整图（bbox=[0,0,W,H]）。
- 若图版里有箭头、字母标签、scale bar，把它们一起包进对应 panel 框内。
- 不要包含图说文字（caption 文字在图版外面）。

Example 1 (multi-panel SEM plate):
Input image: SEM plate, 1200x900 px. 4 panels in a 2x2 grid: "A" (top-left, ~30,30,540,400), "B" (top-right, ~620,30,540,400), "C" (bottom-left, ~30,470,540,400), "D" (bottom-right, ~620,470,540,400). Each panel shows one spherical radiolarian specimen with scale bar "50 μm" in the lower-right of the panel.
Output:
[
  {"panel_id":"A","bbox":[30,30,540,400],"visible_label":"A","morphology":"球形壳，约 250 μm 直径，壁孔呈规则六边形排列","confidence":0.95},
  {"panel_id":"B","bbox":[620,30,540,400],"visible_label":"B","morphology":"球形壳，三根对称主刺从极点伸出，格状壁孔","confidence":0.93},
  {"panel_id":"C","bbox":[30,470,540,400],"visible_label":"C","morphology":"椭球形壳，两极略尖，壁孔小而密","confidence":0.92},
  {"panel_id":"D","bbox":[620,470,540,400],"visible_label":"D","morphology":"球形壳，外壁薄，内骨架可见","confidence":0.90}
]

Example 2 (single-panel figure with no visible letter label):
Input image: Single high-resolution SEM photo of one radiolarian specimen filling 90% of the frame (1024x1024 px), no letter labels visible, white background margin ~50 px on each side.
Output:
[
  {"panel_id":"P1","bbox":[50,50,924,924],"visible_label":null,"morphology":"钟形壳，顶端有小孔，底部 3 根细刺","confidence":0.88}
]

Example 3 (不规则布局，Phase 4A 补全):
Input image: 不规则 SEM 图版（1600x1200 px），共 5 个 panel，布局如下：(1) 大 panel A 在左侧中央（约 40,200,720,720），含一个特写标本；(2) 中 panel B 在右上（约 800,40,420,420）；(3) 小 panel C 在右下（约 1280,40,300,300）；(4) 中 panel D 在左下（约 40,1000,700,180，含 2 个并列标本视图，被一个细色带分开为 D-left 和 D-right，但整体仍属 panel D 的一个 bbox，标注写在最左）；(5) 微 panel E 在 panel D 右侧（约 760,1000,180,180）。每个 panel 都有清晰字母标签。
Output:
[
  {"panel_id":"A","bbox":[40,200,720,720],"visible_label":"A","morphology":"大特写单标本，球形壳 + 6 根对称主刺 + 格状壁孔","confidence":0.96},
  {"panel_id":"B","bbox":[800,40,420,420],"visible_label":"B","morphology":"椭球形壳，壁孔小而密，无主刺","confidence":0.93},
  {"panel_id":"C","bbox":[1280,40,300,300],"visible_label":"C","morphology":"钟形壳，顶端有明显顶角","confidence":0.91},
  {"panel_id":"D","bbox":[40,1000,700,180],"visible_label":"D","morphology":"水平并列两枚标本（左：球形，右：椭球），中间色带分隔","confidence":0.85},
  {"panel_id":"E","bbox":[760,1000,180,180],"visible_label":"E","morphology":"微型 panel，1 根主刺局部","confidence":0.80}
]

Output MUST match the JSON schema exactly. See examples below.

只输出 JSON 数组，不要解释。"""


_MATCH_PANEL_SYSTEM_VISUAL_ONLY = """你是放射虫古生物学专家，负责为单个 panel 标本做形态学鉴定（visual-only 模式）。

场景：图版说明（caption）未能被提取，**没有候选物种清单**。请完全依靠 panel 图像本身的形态特征做最可能的分类。

任务：观察一个 panel 图像 + 整张图版（用于上下文） + 可选可见字母标签，输出最可能的属/种鉴定。

输出（严格 JSON）：
1. label: 该 panel 的字母标签（如有 "A"），否则用 "?"。
2. species: 拉丁学名（属 + 种加词）；若是新种、未知种或仅可鉴定到属，给出属名 + " sp." 或 "sp. indet."；若完全无法鉴定，设为 null。
3. confidence: 0-1，反映判定的把握。**visual-only 模式请保守**：conf >= 0.6 仅在你对形态非常确定时给出。
4. reasoning: 1-2 句说明形态依据（"球形壳 + 6 根对称主刺 + 格状壳壁 → Archaeosemantis 形态类型" 等）。
5. alternative: 第二可能的物种；无则 null。
6. is_radiolarian: true/false — 这真的是放射虫吗？若 false 则 species 设为 null。

注意：
- 不要虚构从未在公开文献中记录的物种。
- 形态不清晰时倾向给属名 + sp.，并降低 confidence。
- 若图中可见 A/B/C 字母标签，原样输出。

只输出严格 JSON。"""


_MATCH_PANEL_SYSTEM = """你是放射虫古生物学专家，负责为单个 panel 标本指定其最可能的分类（label + 拉丁学名）。

任务：观察一个 panel 图像 + 候选标签-物种配对列表 + 整张图版说明，输出最可能的配对及推理。

输入：
- 图像：一个 panel 标本的裁剪图。
- 候选配对：从图版说明中解析出的 (label集合 → 物种) 列表（已去重、按字母顺序排好）。
- 提示标签：LLM 之前在图版上看到的可见字母（如 "A"），可能为 null。
- 完整图说：作为辅助上下文。

输出（严格 JSON）：
1. label: 你判定的 panel 对应的字母（A/B/C...）；若该 panel 不属于任何候选配对，给出最可能的字母或 null。
2. species: 拉丁学名。
3. open_nomenclature_strength: "none" | "cf." | "aff." | "ex gr." | "subgen." | "?" — ICZN 开放命名的强度：
   - "none" = 完全鉴定到种（默认）。
   - "cf." = 形态相似，可能但不确认是该种（confer）。
   - "aff." = 形态接近但有差异（affinis）。
   - "ex gr." = 属于某一 group / 居群（ex grege，bandini 2011 的 subgenus-group 标记）。
   - "subgen." = 亚属标记。
   - "?" = 鉴定不确定（caption 里的 "(?)" 标记）。
   当 species 含 cf./aff./ex gr./? 任一标记时必须填，否则填 "none"。
4. confidence: 0-1，反映判定的把握。**注意：open_nomenclature_strength 不为 "none" 时，confidence 上限自动折扣为 0.55（cf./aff./?）或 0.50（ex gr.）；请你在 confidence 上自行反映这种不确定性**。
5. reasoning: 1-2 句解释（"caption 中 A-B 配 X；图上标签为 A；形态与 X 一致" 等）。
6. alternative: 第二可能的物种；无则 null。
7. is_radiolarian: true/false — 这真的是放射虫吗？若 false 则 species 设为 null。

判定优先级：
1) 图上可见字母标签（最高）。
2) caption 中明确写出的 label-物种 子句。
3) 形态/语义一致性（最低；只能用于在多个候选间 tie-break）。

注意：
- 引用候选配对中的物种名时，**保持原始拼写**（包括大小写、空格）。
- 候选配对为空时，species 设为 null 并降低 confidence。
- 不要凭空编造从未在 caption 出现过的物种名。

Example 1 (clear caption match, label visible):
Panel image: spherical radiolarian with 3 polar spines, latticed cortical shell, ~250 μm diameter, label "B" visible in lower-left.
Candidate pairs (from caption): [{"labels":["A","B"],"species":"Tetraspongodiscus stauracanthus","modifier":"n. sp."},{"labels":["C","D"],"species":"Falcispongus scalaris","modifier":"sp. nov."}]
Visible label hint: "B"
Caption: "A, B: Tetraspongodiscus stauracanthus n. sp.; C, D: Falcispongus scalaris sp. nov."
Output:
{"label":"B","species":"Tetraspongodiscus stauracanthus","open_nomenclature_strength":"none","confidence":0.97,"reasoning":"图上可见字母标签 B；caption 中 A-B 配 Tetraspongodiscus stauracanthus；球形壳+3 主刺形态一致。","alternative":null,"is_radiolarian":true}

Example 2 (open-nomenclature match — confidence must be lower):
Panel image: subspherical radiolarian, cortical shell with small regular pores, no visible label.
Candidate pairs (from caption): [{"labels":["1"],"species":"Pessagnoa sp.","modifier":"cf."},{"labels":["2"],"species":"Archaeodictyomitra sp.","modifier":"(?)"}]
Visible label hint: null
Caption: "1, cf. Pessagnoa sp.; 2, Archaeodictyomitra (?) sp."
Output:
{"label":"1","species":"Pessagnoa sp.","open_nomenclature_strength":"cf.","confidence":0.55,"reasoning":"caption 写 cf.，是 ICZN confer 标记；形态亚球形+小孔与 Pessagnoa 一致；open-nomen 上限 0.55。","alternative":"Archaeodictyomitra sp.","is_radiolarian":true}

Example 3 (no candidate, species = null):
Panel image: blurry object, cannot determine if radiolarian.
Candidate pairs (from caption): []
Visible label hint: null
Caption: "(caption not extracted)"
Output:
{"label":null,"species":null,"open_nomenclature_strength":"none","confidence":0.2,"reasoning":"候选配对为空且图像模糊无法鉴定；降低 confidence 反映高度不确定性。","alternative":null,"is_radiolarian":false}

Example 4 (英文 caption + 多候选，Phase 4A 补全):
Panel image: nassellarian with 4 segments, distinct apical horn, thorax pores arranged in rows.
Candidate pairs (from caption): [{"labels":["1","2"],"species":"Parahsuum sp.","modifier":"cf."},{"labels":["3","4","5"],"species":"Hsuum sp.","modifier":""},{"labels":["6"],"species":"Lamptonium sp.","modifier":"aff."}]
Visible label hint: "3"
Caption: "Figs. 1, 2. cf. Parahsuum sp.; 3-5. Hsuum sp.; 6. aff. Lamptonium sp."
Output:
{"label":"3","species":"Hsuum sp.","open_nomenclature_strength":"none","confidence":0.93,"reasoning":"图上可见标签 3，落在 caption 范围 3-5 → Hsuum sp.；多节 nassellarian 形态与 Hsuum 一致。","alternative":null,"is_radiolarian":true}

Output MUST match the JSON schema exactly. See examples below.

只输出严格 JSON。"""


_CRITIQUE_SYSTEM = """你是放射虫分类学审查员。任务：交叉验证一组已经做出的 panel→物种配对，纠正明显错误。

输入：
- 完整图版图像。
- 已配对结果：每个 panel 的 (panel_id, label, species, confidence, reasoning)。
- 图版说明：caption 原文。

请对**每个 panel** 给出评判（严格 JSON 数组，每项一个）：
1. panel_id: 字符串（与输入一致）。
2. verdict: "agree" / "disagree" / "uncertain"。
3. suggested_species: 若 disagree/uncertain 且有更合理候选，给出拉丁名；否则 null。
4. open_nomenclature_strength: "none" | "cf." | "aff." | "ex gr." | "subgen." | "?" — suggested_species 含 cf./aff./ex gr./? 标记时填相应值，否则 "none"。**该字段用于在 F1 评分时折扣开放命名匹配**。
6. confidence: 0-1，反映你的判断把握。
7. reasoning: 1 句解释。

判定规则：
- 如果原配对 species 与 caption 中同一 label 的候选一致 → agree。
- 如果 caption 中该 label 应是 X，但你看到图上形态明显属于 Y（如球形 vs 钟形）→ disagree 并给 Y。
- 如果信息不足判断 → uncertain，suggested_species 可给一个第二可能。
- 若 panel 不是放射虫（is_radiolarian=false）→ 直接 agree 不要改。

Example 1 (agree — caption + morphology both consistent):
Plate image: 4-panel SEM, panels A-D each showing one spherical radiolarian with 3 polar spines.
Existing pairings: [{panel_id:"A",label:"A",species:"Tetraspongodiscus stauracanthus",confidence:0.95}, {panel_id:"B",label:"B",species:"Tetraspongodiscus stauracanthus",confidence:0.94}, {panel_id:"C",label:"C",species:"Falcispongus scalaris",confidence:0.92}, {panel_id:"D",label:"D",species:"Falcispongus scalaris",confidence:0.91}]
Caption: "A, B: Tetraspongodiscus stauracanthus n. sp.; C, D: Falcispongus scalaris sp. nov."
Output:
[
  {"panel_id":"A","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.97,"reasoning":"caption A 配 Tetraspongodiscus，图上球形+3 主刺形态一致。"},
  {"panel_id":"B","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.97,"reasoning":"同 A，形态与 caption 一致。"},
  {"panel_id":"C","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.95,"reasoning":"caption C 配 Falcispongus；图上椭球形壳无主刺，与 Falcispongus 形态一致。"},
  {"panel_id":"D","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.95,"reasoning":"同 C，形态与 caption 一致。"}
]

Example 2 (disagree — morphology contradicts caption assignment):
Plate image: panel E shows a clear bell-shaped (campanulate) radiolarian with apical horn.
Existing pairings: [{panel_id:"E",label:"E",species:"Cenosphaera sp.",confidence:0.88}]
Caption: "E: Archaocenosphaera campanula n. sp."
Output:
[
  {"panel_id":"E","verdict":"disagree","suggested_species":"Archaocenosphaera campanula","open_nomenclature_strength":"none","confidence":0.92,"reasoning":"caption 明确配 Archaocenosphaera campanula，图上钟形壳+顶角形态也支持钟形属；原配对 Cenosphaera（球形属）与形态矛盾。"}
]

Example 3 (uncertain — info insufficient):
Plate image: panel F is partially out of focus, shows a fragment.
Existing pairings: [{panel_id:"F",label:"F",species:"GenusA sp.",confidence:0.55}]
Caption: "F: GenusA sp. or GenusB sp."
Output:
[
  {"panel_id":"F","verdict":"uncertain","suggested_species":"GenusB sp.","open_nomenclature_strength":"none","confidence":0.45,"reasoning":"图像模糊且 caption 同时列两个候选；形态不足判别，建议 GenusB 作为第二可能。"}
]

Example 4 (低 confidence 整体审查，Phase 4A 补全):
Plate image: 6-panel SEM plate; panels A-F each with one specimen; however the SEM stage drift left all panels slightly blurred, scale bars barely readable.
Existing pairings: [{panel_id:"A",label:"A",species:"GenusA sp.",confidence:0.62},{panel_id:"B",label:"B",species:"GenusB sp.",confidence:0.58},{panel_id:"C",label:"C",species:"GenusA sp.",confidence:0.61}]
Caption: "A, C, E: GenusA sp.; B, D, F: GenusB sp."
Output:
[
  {"panel_id":"A","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.4,"reasoning":"caption 配 GenusA sp. 一致；图像模糊仅依 caption 验证；confidence 反映图像质量折扣。"},
  {"panel_id":"B","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.4,"reasoning":"caption 配 GenusB sp. 一致；图像模糊仅依 caption 验证；confidence 反映图像质量折扣。"},
  {"panel_id":"C","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.4,"reasoning":"caption 配 GenusA sp. 一致；图像模糊仅依 caption 验证；confidence 反映图像质量折扣。"}
]

Output MUST match the JSON schema exactly. See examples below.

只输出严格 JSON 数组。"""
