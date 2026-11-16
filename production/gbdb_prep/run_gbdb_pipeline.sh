#!/bin/bash
# GBDB 上传准备全链:等 Stage B 权威查询结束后自动接力 C/D + 四表导出。
set -u
PREP=/home/user/shenyaxuan/Radiolaria_Production/work/gbdb_prep
REPO=/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor
PY=/home/user/anaconda3/envs/RLPE/bin/python
LOG=$PREP/pipeline.log

# 等权威查询进程退出
while pgrep -f "authority_lookup[.]py" > /dev/null; do sleep 30; done
echo "$(date '+%F %T') stage B done, building mapping" >> "$LOG"

cd "$REPO/production/gbdb_prep"
python3 map_build.py               >> "$LOG" 2>&1 || { echo "map_build FAILED" >> "$LOG"; exit 1; }
$PY llm_tiebreak.py                >> "$LOG" 2>&1 || echo "llm_tiebreak FAILED (继续,uncertain 兜底)" >> "$LOG"
python3 map_final.py               >> "$LOG" 2>&1 || { echo "map_final FAILED" >> "$LOG"; exit 1; }
$PY gbdb_export.py                 >> "$LOG" 2>&1 || { echo "gbdb_export FAILED" >> "$LOG"; exit 1; }

echo "$(date '+%F %T') building XLSX workbook" >> "$LOG"
cd /home/user/shenyaxuan/Radiolaria_Export_20260928/GBDB_上传包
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
