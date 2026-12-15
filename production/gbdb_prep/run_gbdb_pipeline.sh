#!/bin/bash
# GBDB 上传准备全链:等 Stage B 权威查询结束后自动接力 C/D + 四表导出。
#
# 2026-11-24:上传包只能来自发布链的已放行行。此前这里直接从未验证的
# matches_v1_final_gated.jsonl 导出 —— 验证层盖的 emit_band 在这条路上
# 不起任何作用,等于绕开闸门。现在 gbdb_export.py 默认只收 auto_accept 行,
# 本脚本把输入指向 production/ops/run_release.py 的 accepted.jsonl。
# 路径均可用环境变量覆盖:PREP / REPO / PY / ACCEPTED / EXPORT_ROOT
set -u
PREP=${PREP:-/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep}
REPO=${REPO:-/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor}
PY=${PY:-/home/user/anaconda3/envs/RLPE/bin/python}
EXPORT_ROOT=${EXPORT_ROOT:-/home/user/shenyaxuan/Radiolaria_Export_20260928}
ACCEPTED=${ACCEPTED:-$REPO/work/release/04_band/accepted.jsonl}
LOG=$PREP/pipeline.log

# 等权威查询进程退出
while pgrep -f "authority_lookup[.]py" > /dev/null; do sleep 30; done
echo "$(date '+%F %T') stage B done, building mapping" >> "$LOG"

cd "$REPO/production/gbdb_prep"
python3 map_build.py               >> "$LOG" 2>&1 || { echo "map_build FAILED" >> "$LOG"; exit 1; }
$PY llm_tiebreak.py                >> "$LOG" 2>&1 || echo "llm_tiebreak FAILED (继续,uncertain 兜底)" >> "$LOG"
python3 map_final.py               >> "$LOG" 2>&1 || { echo "map_final FAILED" >> "$LOG"; exit 1; }

if [ ! -f "$ACCEPTED" ]; then
    echo "gbdb_export SKIPPED: 没有已放行的行($ACCEPTED 不存在)。" >> "$LOG"
    echo "  上传包只能由 production/ops/run_release.py 产出;未验证数据不导出。" >> "$LOG"
    echo "gbdb_export SKIPPED: run production/ops/run_release.py first ($ACCEPTED missing)"
    exit 1
fi
echo "$(date '+%F %T') gbdb_export from RELEASE BAND: $ACCEPTED" >> "$LOG"
$PY gbdb_export.py "$ACCEPTED" --prep-dir "$PREP" >> "$LOG" 2>&1 || { echo "gbdb_export FAILED" >> "$LOG"; exit 1; }

echo "$(date '+%F %T') building XLSX workbook" >> "$LOG"
cd "$EXPORT_ROOT/GBDB_上传包"
$PY - >> "$LOG" 2>&1 << 'XEOF'
import csv
csv.field_size_limit(10**7)
import xlsxwriter
# 标准模式(sharedStrings)+显式类型:老版 WPS/预览不认 inline strings;
# "="开头 OCR 噪声串绝不能落成公式(用户 Windows Excel 修复弹窗教训)
wb = xlsxwriter.Workbook("GBDB上传包.xlsx", {"constant_memory": False,
                                            "strings_to_formulas": False,
                                            "strings_to_urls": False})
sheets = [
    ("References", "References.csv"),
    ("Sections", "Sections.csv"),
    ("Collections", "Collections.csv"),
    ("Occurrences", "Occurrences.csv"),
    ("种名归一映射", "种名归一映射.csv"),
]
for sname, fn in sheets:
    ws = wb.add_worksheet(sname[:31])
    ws.freeze_panes(1, 0)
    try:
        with open(fn, encoding="utf-8-sig", newline="") as f:
            rd = csv.reader(f)
            ws.write_row(0, 0, next(rd))
            r = 1
            for row in rd:
                for c, v in enumerate(row):
                    num_ok = False
                    if len(v) <= 15:  # 防超长数字串 float 精度损坏
                        try:
                            ws.write_number(r, c, float(v))
                            num_ok = True
                        except ValueError:
                            pass
                    if not num_ok:
                        ws.write_string(r, c, v)
                r += 1
        print(f"  {sname}: {r} rows", flush=True)
    except FileNotFoundError:
        print(f"  {sname}: {fn} 缺失,跳过", flush=True)
wb.close()
print("XLSX done", flush=True)
XEOF
echo "$(date '+%F %T') GBDB pipeline DONE" >> "$LOG"
