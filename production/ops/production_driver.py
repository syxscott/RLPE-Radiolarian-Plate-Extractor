#!/usr/bin/env python3
"""Radiolaria production batch driver.

- Spawns `rlpe.cli` over the flattened PDF link directory with --resume.
- Quota watchdog: watches the run log for MiniMax 429 / rate-limit
  storms; on detection kills the batch, sleeps until the next quota
  refresh point (00:00 / 05:00 / 10:00 / 15:00 / 20:00 local), then
  resumes.
- Writes status.json every 15 s for external reporting.
- Exits when every PDF has a .done checkpoint.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(os.environ.get("RLPE_PROD_ROOT") or "/home/user/shenyaxuan/Radiolaria_Production")
# REPO used to be hardcoded next to ROOT. Default to the checkout this file
# lives in instead, so the module can be imported (and tested) anywhere, and
# let the operator point it at another tree explicitly.
REPO = Path(os.environ.get("RLPE_REPO") or Path(__file__).resolve().parents[2])
PDF_DIR = ROOT / "pdfs"
WORK = ROOT / "work"
OUT = ROOT / "output"
LOG = ROOT / "production.log"
STATUS = ROOT / "status.json"
CHECKPOINTS = WORK / "_checkpoints"
NUM_WORKERS = "8"

QUOTA_PATTERNS = re.compile(
    r"(429|rate.?limit|RateLimitError|quota|too many requests)", re.IGNORECASE
)
REFRESH_HOURS = (0, 5, 10, 15, 20)
# 429 信号在滑动窗口内的触发阈值
STORM_THRESHOLD = 6
WINDOW_LINES = 400

# MiniMax 周额度耗尽 → 切换到火山方舟预设;周一 0 点周额度刷新后自动切回
#
# 2026-12-14 (audit scripts P1-6): this section used to keep its OWN
# read-modify-write of ~/.rlpe/llm_api.json while
# rlpe.llm_settings is the managed writer of that very file (it owns
# _SETTINGS_LOCK and the v1→v2 migration). Two uncoordinated writers meant
# last-writer-wins: a switch from here could drop a preset the GUI had just
# saved, or persist a pre-migration layout. Worse, it flipped the user's
# GLOBAL "current" preset as a side effect of a batch run and flipped it
# back next Monday at 00:05 - nobody asked for either.
#
# Now every write goes through rlpe.llm_settings.set_current_provider(), and
# switching only happens when the operator opted in, so an unattended batch
# never silently changes which model the user's GUI will use next.
SWITCH_MARKER = ROOT / ".provider_switch.json"
FALLBACK_KEYWORDS = ("火山", "方舟", "volc")
ALLOW_SWITCH_ENV = "RLPE_PROD_ALLOW_SWITCH"

sys.path.insert(0, str(REPO / "src"))

import rlpe.llm_settings as llm_settings  # noqa: E402


def switch_allowed() -> bool:
    """Whether this run may repoint the user's global current preset."""
    return os.environ.get(ALLOW_SWITCH_ENV) == "1"


def _find_fallback():
    """First stored preset that looks like the 火山/方舟 fallback."""
    for preset in llm_settings.list_providers():
        hay = (preset.name + " " + preset.base_url).lower()
        if any(k.lower() in hay for k in FALLBACK_KEYWORDS):
            return preset
    return None


def switch_to_fallback() -> str | None:
    """把 current 切到火山方舟预设并记录标记;未 opt-in 或已是该预设则返回 None。"""
    if not switch_allowed():
        return None
    fb = _find_fallback()
    if fb is None or not fb.id:
        return None
    cur = llm_settings.load_llm_settings()
    if cur.profile_id == fb.id:
        return None
    if not llm_settings.set_current_provider(fb.id):
        return None
    SWITCH_MARKER.write_text(
        json.dumps(
            {
                "switched_at": datetime.now().isoformat(),
                "primary_id": cur.profile_id,
                "fallback_id": fb.id,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return f"{fb.name} ({fb.model})"


def maybe_switch_back() -> str | None:
    """周一 0 点 MiniMax 周额度刷新后,自动切回原主供应商(同样需要 opt-in)。"""
    if not switch_allowed():
        return None
    try:
        marker = json.loads(SWITCH_MARKER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    now = datetime.now()
    if now.weekday() != 0 or (now.hour, now.minute) < (0, 5):
        return None
    pid = marker.get("primary_id")
    if not pid or not llm_settings.set_current_provider(pid):
        SWITCH_MARKER.unlink(missing_ok=True)
        return None
    preset = llm_settings.get_provider(pid)
    SWITCH_MARKER.unlink(missing_ok=True)
    return f"{preset.name} ({preset.model})" if preset is not None else pid


def total_pdfs() -> int:
    return len(list(PDF_DIR.glob("*.pdf")))


def done_count() -> int:
    return len(list(CHECKPOINTS.glob("*.done"))) if CHECKPOINTS.exists() else 0


def rows_count() -> int:
    mp = OUT / "manifests" / "matches.jsonl"
    if not mp.exists():
        return 0
    n = 0
    with mp.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def next_refresh(now: datetime) -> datetime:
    """Next MiniMax quota refresh point strictly after *now*."""
    for hour in REFRESH_HOURS:
        cand = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if cand > now:
            return cand
    # 明天 0 点
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def write_status(state: str, note: str, resume_until: datetime | None = None) -> None:
    total = total_pdfs()
    done = done_count()
    status = {
        "state": state,  # running | quota_wait | done | stalled
        "note": note,
        "total_pdfs": total,
        "papers_done": done,
        "papers_remaining": total - done,
        "rows": rows_count(),
        "quota_pauses": quota_pauses,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "resume_at": resume_until.isoformat(timespec="seconds") if resume_until else None,
        "recent_done_stamps": recent_done_stamps(),
    }
    STATUS.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")


def worker_crash_paper_ids() -> set[str]:
    """Journal 中 _ingestion_worker_crash stub 对应的 paper_id 集合。"""
    mp = WORK / "manifests" / "matches.jsonl"
    ids: set[str] = set()
    if not mp.exists():
        return ids
    with mp.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"_ingestion_worker_crash"' not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            pid = r.get("paper_id")
            if pid:
                ids.add(pid)
    return ids


def recent_done_stamps() -> list[float]:
    """最近完成的论文检查点 mtime(升序),用于估算速率。"""
    if not CHECKPOINTS.exists():
        return []
    stamps = sorted(p.stat().st_mtime for p in CHECKPOINTS.glob("*.done"))
    return stamps[-200:]


def log_tail_follow(proc_log_fh, window: list[str]):
    """增量读取 rlpe 日志到 window(限长),同时透传到 production.log。"""
    for line in proc_log_fh:
        window.append(line)
        if len(window) > WINDOW_LINES:
            window.pop(0)
        proc_log_fh.write(line)
        proc_log_fh.flush()


def storm_active(window: list[str]) -> bool:
    hits = sum(1 for l in window if QUOTA_PATTERNS.search(l))
    return hits >= STORM_THRESHOLD


def main() -> int:
    global quota_pauses
    quota_pauses = 0
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    total = total_pdfs()
    # buffering=1 行缓冲:否则 8KB 块缓冲会让 production.log 攒批滞后,
    # 看门狗虽然直读管道不受影响,但外部日志核对/事后取证会缺最后一段
    log_fh = LOG.open("a", encoding="utf-8", buffering=1)
    log_fh.write(
        f"\n===== production driver start {datetime.now().isoformat()} total={total} =====\n"
    )
    log_fh.write(
        "quota-storm provider switch: "
        + ("ENABLED" if switch_allowed() else f"disabled (set {ALLOW_SWITCH_ENV}=1)")
        + "\n"
    )
    log_fh.flush()

    no_progress_rounds = 0
    # -u + PYTHONUNBUFFERED: stdout 是管道时 Python 块缓冲会把稀疏日志压几小时,
    # 看门狗和 status 全跟着瞎;必须逐行实时输出
    cmd_base = [
        sys.executable,
        "-u",
        "-m",
        "rlpe.cli",
        "--pdf-dir",
        str(PDF_DIR),
        "--work-dir",
        str(WORK),
        "--output-dir",
        str(OUT),
        "--use-gemma4",
        "--use-opendataloader",
        "--llm-backend",
        "anthropic",
        "--num-workers",
        "12",
        "--batch-isolation",
        "subprocess",
        # 2026-09-25 补跑阶段:去掉显式 1800s,启用自适应超时
        # (3600s+120s/页,上限 14400s)——主扫描队列已只剩 1800s 内
        # 跑不完的巨著,靠 30 分钟 stub 循环永远无法收官;
        # "所有数据都要提取"要求给足巨著完成时间
        "--resume",
        "--use-geo-vision",
        "-v",
    ]

    cleanup_passes = 0
    while True:
        back = maybe_switch_back()
        if back:
            log_fh.write(f"\n周一额度刷新 → 切回主供应商 {back}\n")
            log_fh.flush()
            write_status("running", f"switched back to primary provider {back}")
        done = done_count()
        if done >= total:
            # 主扫描完成——回头补处理网络超时被跳过的论文
            crash_ids = worker_crash_paper_ids()
            if crash_ids and cleanup_passes < 2:
                cleanup_passes += 1
                log_fh.write(
                    f"CLEANUP pass {cleanup_passes}: re-enabling {len(crash_ids)} "
                    "timed-out papers\n"
                )
                for stem in crash_ids:
                    marker = CHECKPOINTS / f"{stem}.done"
                    if marker.exists():
                        marker.unlink()
                write_status(
                    "running",
                    f"cleanup pass {cleanup_passes}: reprocessing "
                    f"{len(crash_ids)} timed-out papers",
                )
                # 继续循环:resume 会重新处理被清掉 checkpoint 的论文
                time.sleep(10)
                continue
            write_status("done", f"all papers checkpointed (cleanup passes used: {cleanup_passes})")
            log_fh.write(f"ALL DONE {done}/{total}\n")
            break

        window: list[str] = []
        env_ok = True
        proc = subprocess.Popen(
            cmd_base,  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args -- argv list, no shell=True; the tainted values are operator config (RLPE_PROD_ROOT / RLPE_REPO), never untrusted input
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            cwd=str(REPO),
            env={
                **__import__("os").environ,
                "PYTHONPATH": str(REPO / "src"),
                "PYTHONUNBUFFERED": "1",
            },
        )
        log_fh.write(
            f"\n--- spawn pid={proc.pid} done={done}/{total} {datetime.now().isoformat()} ---\n"
        )
        log_fh.flush()

        # 读取子进程输出;看门狗检测配额风暴
        storm_handled = False
        assert proc.stdout is not None
        for line in proc.stdout:
            window.append(line)
            if len(window) > WINDOW_LINES:
                window.pop(0)
            log_fh.write(line)
            # 每 15 秒刷一次 status
            now = time.time()
            if not hasattr(main, "_last_status") or now - main._last_status > 15:
                main._last_status = now
                write_status("running", f"attempt in progress (worker pid {proc.pid})")
                # MiniMax 周额度耗尽 → 切火山方舟并立即重启,不熬完整个 attempt
                if storm_active(window):
                    fb = switch_to_fallback()
                    if fb:
                        log_fh.write(
                            f"\nQUOTA STORM mid-attempt → LLM 供应商切换: {fb};"
                            "kill attempt 立即重启\n"
                        )
                        log_fh.flush()
                        storm_handled = True
                        proc.kill()
                        break
        rc = proc.wait()
        log_fh.flush()

        if storm_handled:
            write_status("running", "MiniMax quota exhausted → switched to 火山方舟, respawning")
            time.sleep(5)
            continue

        done_now = done_count()
        if storm_active(window):
            fb = switch_to_fallback()
            if fb:
                log_fh.write(f"\nQUOTA STORM rc={rc} → LLM 供应商切换: {fb};立即重启\n")
                log_fh.flush()
                write_status("running", f"MiniMax quota exhausted → switched to {fb}")
                time.sleep(5)
                continue
            # 已在火山方舟,或未开启切换(RLPE_PROD_ALLOW_SWITCH != 1):
            # 不改用户的全局预设,睡到 MiniMax 刷新点兜底重试
            quota_pauses += 1
            now_dt = datetime.now()
            resume_at = next_refresh(now_dt)
            wait_s = (resume_at - now_dt).total_seconds()
            write_status(
                "quota_wait",
                f"MiniMax quota storm detected (rc={rc}); pausing until quota refresh",
                resume_at,
            )
            log_fh.write(
                f"QUOTA STORM rc={rc}; sleeping {wait_s / 60:.1f} min until {resume_at.isoformat()}\n"
            )
            log_fh.flush()
            time.sleep(max(60.0, wait_s))
            continue

        if done_now >= total:
            write_status("done", "all papers checkpointed")
            log_fh.write(f"ALL DONE {done_now}/{total}\n")
            break

        if done_now > done:
            no_progress_rounds = 0
        else:
            no_progress_rounds += 1
            log_fh.write(f"no-progress round {no_progress_rounds} (rc={rc}, done={done_now})\n")
            if no_progress_rounds >= 6:
                write_status("stalled", f"6 rounds without progress (last rc={rc})")
                log_fh.write("STALLED — driver giving up\n")
                return 2
            time.sleep(min(300, 60 * no_progress_rounds))

    log_fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
