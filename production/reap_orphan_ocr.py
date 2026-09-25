#!/usr/bin/env python3
"""每 15 分钟由 cron 调用:收割父进程已死的 rescue-ocr 孤儿。

孤儿 OCR 进程的结果随父进程死亡已不可用,却继续占用数 GB 内存——
多代积累后触发全局 OOM(16:05 事故连 ZCode 界面一起被杀)。
判定:rescue-ocr 进程的 ppid 不存活,或 ppid 不是 rlpe/python 进程 → 孤儿。
"""

import glob
import os
import signal


def cmdline(pid: int) -> str:
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return f.read().replace(b"\0", b" ").decode("utf-8", "replace")


live = {int(p.rsplit("/", 1)[1]) for p in glob.glob("/proc/[0-9]*")}
killed = 0
for p in glob.glob("/proc/[0-9]*"):
    try:
        pid = int(p.rsplit("/", 1)[1])
        cmd = cmdline(pid)
        if "rescue-ocr-worker" not in cmd:
            continue
        with open(p + "/stat", encoding="utf-8") as f:
            ppid = int(f.read().split(")")[1].split()[1])
        if ppid in live:
            pcmd = cmdline(ppid)
            if "rlpe" in pcmd or "python" in pcmd:
                continue  # 父进程还活着,是正经在用的抢救子进程
        os.kill(pid, signal.SIGKILL)
        killed += 1
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        continue
    except Exception as e:  # 别让单条异常中断收割
        print(f"skip pid={p}: {e}")
print(f"reaped {killed} orphan rescue-ocr")
