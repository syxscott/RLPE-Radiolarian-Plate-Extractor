#!/usr/bin/env python3
"""构建 pdfs 链接名 → paper_id(stable_id)全量映射。

输出: /home/user/shenyaxuan/Radiolaria_Production/work/paper_pdf_map.json
      {pdf_link_name: paper_id}
8 并发流式 SHA1,~全量 PDF 一次读盘。
"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PDFS = Path("/home/user/shenyaxuan/Radiolaria_Production/pdfs")
OUT = Path("/home/user/shenyaxuan/Radiolaria_Production/work/paper_pdf_map.json")


def stable_id(path: Path) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    h.update(f"{path.stat().st_size}:".encode("ascii"))
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def work(name):
    p = PDFS / name
    try:
        return name, stable_id(p)
    except OSError as e:
        return name, f"ERROR:{type(e).__name__}"


def main():
    names = sorted(os.listdir(PDFS))
    print(f"{len(names)} pdfs", flush=True)
    mapping = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (name, pid) in enumerate(pool.map(work, names), 1):
            mapping[name] = pid
            if i % 1000 == 0:
                print(f"{i}", flush=True)
    OUT.write_text(json.dumps(mapping, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
