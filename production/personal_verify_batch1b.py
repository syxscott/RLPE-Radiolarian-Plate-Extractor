#!/usr/bin/env python3
"""亲验批1b —— 已并入 personal_verify_batch1.py,本脚本不再做任何事。

2026-11-24:batch1b 原本是给批1打的两处补丁(物种值落格、4 行时代修正后搬到
Mississippian sheet)。这两件事现在都由批1脚本经共用落账器完成
(READ 动词、判定里的 move_to),再运行本脚本会重复搬行,所以这里直接退出。

要重做批1,请运行: python personal_verify_batch1.py [XLSX路径]
"""

import sys


def main() -> int:
    print(
        "personal_verify_batch1b.py 已停用:其功能已并入 personal_verify_batch1.py"
        "(物种落格 = READ 动词,搬 sheet = move_to)。未做任何改动。",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
