#!/usr/bin/env python
"""Run the full pytest suite in bounded chunks.

Why chunking: the EasyOCR/torch native stack can hard-crash the Python
process (0xC0000005 access violation) on some Windows hosts. Running the
whole suite in one interpreter lets one native crash abort every test
file after it. Splitting into ``CHUNK`` files per subprocess bounds the
blast radius and makes the failing chunk obvious.

Exit code is 0 only when every chunk passes; otherwise the first failing
chunk's exit code is returned and its file list is printed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CHUNK = 40


def _repo_root() -> Path:
    # scripts/ops/run_full_pytest.py -> repo root
    return Path(__file__).resolve().parents[2]


def _test_files(test_files: list[str] | None = None) -> list[Path]:
    root = _repo_root()
    if test_files:
        return [root / f for f in test_files]
    return sorted((root / "tests").glob("test_*.py"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK,
        help=f"number of test files per pytest subprocess (default {CHUNK})",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the chunks without running pytest",
    )
    args = parser.parse_args(argv)
    chunk_size = max(1, int(args.chunk_size))
    root = _repo_root()
    files = _test_files()
    if not files:
        print("no tests found under tests/test_*.py", file=sys.stderr)
        return 1
    chunks = [files[i : i + chunk_size] for i in range(0, len(files), chunk_size)]
    print(f"{len(files)} test files in {len(chunks)} chunk(s) of <= {chunk_size}")
    if args.list:
        for idx, chunk in enumerate(chunks, start=1):
            print(f"chunk {idx}: {len(chunk)} files")
            for path in chunk:
                print(f"  {path.relative_to(root)}")
        return 0
    for idx, chunk in enumerate(chunks, start=1):
        rel = [str(path.relative_to(root)) for path in chunk]
        print(f"\n=== chunk {idx}/{len(chunks)}: {len(rel)} files ===", flush=True)
        rc = subprocess.call([sys.executable, "-m", "pytest", *rel, "-q"], cwd=str(root))
        if rc != 0:
            print(f"chunk {idx}/{len(chunks)} failed (exit {rc}):", flush=True)
            for name in rel:
                print(f"  {name}", flush=True)
            return rc
    print(f"\nall {len(chunks)} chunk(s) passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
