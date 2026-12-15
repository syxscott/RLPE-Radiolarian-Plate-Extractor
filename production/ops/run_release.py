#!/usr/bin/env python3
"""Release orchestrator (2026-11-24) — the one path to a GBDB package.

Until this script the verification layer existed but nothing ran it:
``emit_band`` was read only by a splitter nobody called, the canary was
never invoked, and ``gbdb_export.py`` shipped on legacy tier rules. The
chain is now mandatory and ordered — every step runs the real script as
a subprocess, any non-zero exit stops the release, and a step that
"successfully" produces no output counts as a failure:

    0. merge         panel rows (+ optional range-chart rows, de-duplicated)
    1. verify        rlpe.verify, ``--policy standard|strict`` (explicit —
                     ``annotate`` is a measurement policy, not a release one)
    2. consensus     a second model re-reads every ELIGIBLE row
    3. verify        again — the consensus sidecars are on the rows now
    4. canary        gold papers must PASS and the control log must be
                     drift-free (scripts/eval/run_canary.py)
    5. split         accepted.jsonl / quarantine.jsonl
    6. gbdb export   from accepted.jsonl ONLY, in gated mode

Preflight (fail-closed): the input must parse cleanly (a corrupt line is
never skipped silently), ``annotate`` is refused, the manual gold dir must
exist, and the batch's engine mix is reported — a batch in which the LLM
was down for most papers degrades to the classical engine and is stopped
unless explicitly allowed.

A release manifest (``release_manifest.json``) records every step's
command, exit code, row counts and output sha256, plus the policy, the
input hash and the git commit.

Usage:
    python production/ops/run_release.py matches.jsonl \\
        [--table-occ matches_table_occ.jsonl] --policy strict \\
        --profile-b "DeepSeek" --prep-dir work/gbdb_prep --out-dir work/release
    # resume after e.g. a crashed second-model run:
    python production/ops/run_release.py matches.jsonl --policy strict \\
        --profile-b "DeepSeek" --out-dir work/release --resume-from consensus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlpe.engine_mix import engine_mix  # noqa: E402
from rlpe.table_occurrence import merge_occurrence_rows  # noqa: E402

PROD = ROOT / "production"
RELEASE_POLICIES = ("standard", "strict")
STEP_ORDER = ("verify", "consensus", "verify-again", "canary", "split", "gbdb-export")
# engine_label / engine_mix / the classical markers live in rlpe.engine_mix
DEFAULT_MAX_CLASSICAL_SHARE = 0.5


# ---------------------------------------------------------------------------
# row helpers
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    bad = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def band_counts(path: Path) -> dict:
    rows, bad = load_jsonl(path)
    bands: Counter = Counter()
    for r in rows:
        bands[str((r.get("metadata") or {}).get("emit_band") or "unstamped")] += 1
    return {
        "rows": len(rows),
        "bad_lines": bad,
        "with_species": sum(1 for r in rows if str(r.get("species") or "").strip()),
        "bands": dict(bands),
    }


def tail_of(path: Path, n: int = 12) -> str:
    """Last ``n`` lines of a step log (what a failed step said)."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


@dataclass
class Step:
    name: str
    cmd: list[str]
    outputs: list[Path] = field(default_factory=list)


def build_plan(args: argparse.Namespace, work: Path) -> list[Step]:
    """The ordered chain. Pure — the tests assert on it without running it."""
    py = sys.executable
    merged = work / "00_merged.jsonl"
    v1 = work / "01_verified.jsonl"
    cons = work / "02_consensus.jsonl"
    v2 = work / "03_verified.jsonl"
    band_dir = work / "04_band"
    gbdb_dir = Path(args.out_dir) / "GBDB_上传包"

    canary = [
        py,
        str(ROOT / "scripts" / "eval" / "run_canary.py"),
        str(v2),
        "--gold-manual",
        str(args.gold_manual),
        "--log",
        str(work / "canary_control_log.jsonl"),
    ]
    for flag, value in (
        ("--min-precision", args.min_precision),
        ("--min-wilson-lower", args.min_wilson_lower),
        ("--min-rows", args.min_rows),
    ):
        if value is not None:
            canary += [flag, str(value)]

    verify = [py, str(PROD / "dataset" / "verify_matches.py"), "--policy", args.policy]
    if args.min_confirmed is not None:
        verify += ["--min-confirmed", str(args.min_confirmed)]
    return [
        Step("verify", [*verify, str(merged), "--out", str(v1)], [v1]),
        Step(
            "consensus",
            [
                py,
                str(PROD / "llm" / "run_consensus.py"),
                str(v1),
                "--profile-b",
                args.profile_b,
                "--select",
                "eligible",
                "--policy",
                args.policy,
                "--out",
                str(cons),
            ],
            [cons],
        ),
        Step("verify-again", [*verify, str(cons), "--out", str(v2)], [v2]),
        Step("canary", canary),
        Step(
            "split",
            [
                py,
                str(PROD / "export" / "export_accepted_band.py"),
                str(v2),
                "--out-dir",
                str(band_dir),
            ],
            [band_dir / "accepted.jsonl", band_dir / "quarantine.jsonl"],
        ),
        # gated mode: NO --allow-unverified on this line, ever
        Step(
            "gbdb-export",
            [
                py,
                str(PROD / "gbdb_prep" / "gbdb_export.py"),
                str(band_dir / "accepted.jsonl"),
                str(gbdb_dir),
                "--prep-dir",
                str(args.prep_dir),
            ],
            [gbdb_dir / "Occurrences.csv", gbdb_dir / "README.md"],
        ),
    ]


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


def _write_merged(args: argparse.Namespace, merged: Path) -> dict:
    panel_rows, bad_panel = load_jsonl(Path(args.src))
    table_rows, bad_table = ([], 0)
    if args.table_occ:
        table_rows, bad_table = load_jsonl(Path(args.table_occ))
    merged_rows, n_dup = merge_occurrence_rows(panel_rows, table_rows)
    with merged.open("w", encoding="utf-8") as fh:
        for row in merged_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "panel_rows": len(panel_rows),
        "table_rows": len(table_rows),
        "duplicates_dropped": n_dup,
        "bad_lines": bad_panel + bad_table,
        "merged_rows": len(merged_rows),
    }


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="matches.jsonl (panel rows)")
    parser.add_argument("--table-occ", type=Path, help="matches_table_occ.jsonl (range-chart rows)")
    parser.add_argument("--policy", required=True, choices=RELEASE_POLICIES)
    parser.add_argument("--profile-b", required=False, help="second provider profile name")
    parser.add_argument("--min-confirmed", type=int, default=None)
    parser.add_argument("--prep-dir", type=Path, required=True, help="dir with mapping_final.json")
    parser.add_argument("--out-dir", type=Path, default=Path("work/release"))
    parser.add_argument("--gold-manual", type=Path, default=ROOT / "data" / "gold_manual")
    parser.add_argument("--min-precision", type=float, default=None)
    parser.add_argument("--min-wilson-lower", type=float, default=None)
    parser.add_argument("--min-rows", type=int, default=None)
    parser.add_argument(
        "--max-classical-share",
        type=float,
        default=DEFAULT_MAX_CLASSICAL_SHARE,
        help="stop the release when more than this share of rows came from the "
        "classical engine (default %(default)s)",
    )
    parser.add_argument(
        "--allow-engine-mix",
        action="store_true",
        help="report the engine mix but do not stop on it",
    )
    parser.add_argument(
        "--resume-from",
        choices=STEP_ORDER,
        default="verify",
        help="skip the steps before this one (their inputs must already exist)",
    )
    args = parser.parse_args(argv)

    def fail(code: int, message: str) -> int:
        print(f"RELEASE STOPPED: {message}", file=sys.stderr)
        return code

    work = Path(args.out_dir)
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    manifest_path = work / "release_manifest.json"
    manifest: dict = {
        "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "policy": args.policy,
        "git_commit": git_commit(),
        "source": str(Path(args.src)),
        "source_sha256": sha256_file(Path(args.src)),
        "table_occ": str(args.table_occ) if args.table_occ else None,
        "preflight": {},
        "steps": [],
        "status": "running",
    }

    def finish(status: str, code: int, message: str = "") -> int:
        manifest["status"] = status
        manifest["finished_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        if message:
            manifest["message"] = message
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if message:
            print(message, file=sys.stderr)
        return code

    # ---- preflight -------------------------------------------------------
    if not Path(args.src).is_file():
        return finish("failed", 2, f"input not found: {args.src}")
    merged = work / "00_merged.jsonl"
    if args.resume_from == "verify":
        merge_info = _write_merged(args, merged)
        manifest["preflight"]["merge"] = merge_info
        if merge_info["bad_lines"]:
            return finish(
                "failed",
                2,
                f"{merge_info['bad_lines']} unparsable line(s) in the input — "
                "fix the data, a release never skips a corrupt line",
            )
        manifest["merged_sha256"] = sha256_file(merged)
        if args.table_occ:
            manifest["table_occ_sha256"] = sha256_file(Path(args.table_occ))
    else:
        if not manifest_path.is_file():
            return finish("failed", 2, "resume requested but no previous release manifest exists")
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return finish("failed", 2, f"cannot read previous release manifest: {exc}")
        if previous.get("source_sha256") != manifest["source_sha256"]:
            return finish("failed", 2, "resume source hash does not match the previous release")
        if previous.get("merged_sha256") != sha256_file(merged):
            return finish(
                "failed", 2, "resume merged-input hash does not match the previous release"
            )
        # Preserve each hash immediately after its own successful check so
        # both successful and failed resumes keep the validated audit link.
        manifest["merged_sha256"] = previous["merged_sha256"]
        if args.table_occ:
            if previous.get("table_occ_sha256") != sha256_file(Path(args.table_occ)):
                return finish(
                    "failed", 2, "resume table-occurrence hash does not match the previous release"
                )
            manifest["table_occ_sha256"] = previous["table_occ_sha256"]
        elif previous.get("table_occ_sha256"):
            # A resumed step does not re-read table occurrences, but the
            # release manifest must retain the historical audit link.
            manifest["table_occ"] = previous.get("table_occ")
            manifest["table_occ_sha256"] = previous["table_occ_sha256"]
        _, source_bad = load_jsonl(Path(args.src))
        _, merged_bad = load_jsonl(merged)
        if source_bad or merged_bad:
            return finish(
                "failed",
                2,
                f"resume input contains {source_bad + merged_bad} unparsable line(s)",
            )
    rows, _ = load_jsonl(merged)
    if not rows:
        return finish("failed", 2, f"no rows in {merged}")
    mix = engine_mix(rows)
    manifest["preflight"]["engine_mix"] = mix
    if mix["classical_share"] > args.max_classical_share and not args.allow_engine_mix:
        return finish(
            "failed",
            2,
            f"{mix['classical_share']:.0%} of rows came from the classical engine "
            f"({mix['by_engine']}) — the LLM was down for most of this batch; "
            "rerun the extraction or pass --allow-engine-mix",
        )
    if not Path(args.gold_manual).is_dir():
        return finish("failed", 2, f"manual gold dir missing: {args.gold_manual}")
    plan = build_plan(args, work)
    if "consensus" in {s.name for s in plan} and args.resume_from in ("verify", "consensus"):
        if not args.profile_b:
            return finish(
                "failed",
                2,
                "--profile-b is required: consensus is the identity evidence every "
                "release policy demands",
            )

    # ---- run -------------------------------------------------------------
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    skip = STEP_ORDER.index(args.resume_from)
    for index, step in enumerate(plan):
        if index < skip:
            print(f"[release] {step.name}: skipped (--resume-from {args.resume_from})")
            manifest["steps"].append({"name": step.name, "skipped": True})
            continue
        print(f"[release] {step.name}: {' '.join(step.cmd)}", flush=True)
        log_path = logs / f"{index:02d}_{step.name}.log"
        try:
            # Stream the child's output straight into its log file. The
            # consensus step can run for hours; a log that only exists once
            # the step ends cannot be followed live (`tail -f`).
            with log_path.open("w", encoding="utf-8") as log_fh:
                proc = runner(step.cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        except OSError as exc:
            manifest["steps"].append({"name": step.name, "returncode": None, "error": str(exc)})
            return finish("failed", 1, f"step {step.name} could not start: {exc}")
        entry: dict = {
            "name": step.name,
            "command": step.cmd,
            "returncode": proc.returncode,
            "log": log_path.name,
            "outputs": {str(p.name): sha256_file(p) for p in step.outputs},
        }
        for out in step.outputs:
            if out.suffix == ".jsonl" and out.is_file():
                entry.setdefault("counts", {})[out.name] = band_counts(out)
        manifest["steps"].append(entry)
        if proc.returncode != 0:
            return finish(
                "failed",
                1,
                f"step {step.name} failed (rc={proc.returncode}):\n{tail_of(log_path)}",
            )
        missing = [str(p) for p in step.outputs if not p.is_file()]
        if missing:
            return finish(
                "failed", 1, f"step {step.name} exited 0 but produced no {', '.join(missing)}"
            )
    accepted = band_counts(work / "04_band" / "accepted.jsonl")
    manifest["accepted"] = accepted
    if not accepted["rows"]:
        # an "empty release" is not a release — say so instead of
        # packaging four empty CSVs under a green check mark
        return finish(
            "failed",
            1,
            "no row reached auto_accept: nothing was released "
            f"(bands in the verified batch: {band_counts(work / '03_verified.jsonl')['bands']})",
        )
    return finish("released", 0)


if __name__ == "__main__":
    raise SystemExit(main())
