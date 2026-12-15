"""Shared writer for data/gold/*.jsonl (audit scripts P1-4).

data/gold is the expert-reviewed evaluation gold set. The build_gold_*
scripts used to open the file with "w" and clobber whatever was there, so a
single accidental re-run replaced hand-corrected rows with the dictionary
baked into the script, and an interrupted run left a half file that made the
eval go quietly red or green.

Contract:
  * identical content        -> no-op (idempotent re-run)
  * different content        -> write "<name>.new" and exit non-zero, so a
                                human decides whether the expert edits or the
                                script's dictionary wins
  * RLPE_GOLD_FORCE=1        -> overwrite in place (atomic: .part + replace)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def write_gold_jsonl(path, rows) -> int:
    """Write rows to path; returns 0 on success, 2 when it refused."""
    path = Path(path)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == text:
            print(f"gold 未变化,跳过:{path}")
            return 0
        if os.environ.get("RLPE_GOLD_FORCE") != "1":
            alt = path.with_name(path.name + ".new")
            alt.write_text(text, encoding="utf-8")
            print(
                f"!! {path} 与脚本内置字典不同(通常因为已含人工核验)。"
                f"新内容写入 {alt};核对后用 RLPE_GOLD_FORCE=1 重跑覆盖。",
                file=sys.stderr,
            )
            return 2
    tmp = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    print(f"Wrote {len(rows)} rows to {path}")
    return 0
