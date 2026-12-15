"""Regression tests for the 2026-12-07 CI matrix portability fixes.

The audit round added a Windows / macOS pytest matrix to CI. Two things
broke on the new runners:

1. ``scripts/eval/gold_eval_anchored.py`` wrote its predictions to the
   hardcoded POSIX path ``/tmp/gold_eval_v4_preds.jsonl`` **at import
   time**. On a Windows runner ``/tmp/x`` resolves to ``<drive>:\\tmp\\x``,
   which does not exist, so the module raised ``FileNotFoundError``
   during pytest *collection* and took the whole Windows job down before
   a single test ran.
2. Several GROBID tests wrote their fixture PDF to a hardcoded
   ``/tmp/...`` path. On Windows that directory does not exist either,
   so ``pdf.write_bytes(...)`` failed. They now use pytest's
   ``tmp_path`` fixture.

Both classes of bug are invisible on a developer machine that happens
to have a ``/tmp`` directory, which is exactly why they only showed up
when the matrix grew.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gold_eval_script_uses_portable_temp_path() -> None:
    """``scripts/eval/gold_eval_anchored.py`` must not hardcode ``/tmp``."""
    source = (REPO_ROOT / "scripts" / "eval" / "gold_eval_anchored.py").read_text(encoding="utf-8")
    assert "/tmp/gold_eval_v4_preds.jsonl" not in source
    assert "tempfile.gettempdir()" in source


def test_grobid_tests_do_not_write_to_hardcoded_tmp() -> None:
    """No test may write a fixture file to a hardcoded ``/tmp`` path.

    ``/tmp`` exists on a Linux/macOS developer box (and happened to
    exist on this Windows box as ``D:\\tmp``), so these tests passed
    locally while failing on the GitHub Windows runner, where the
    directory does not exist.
    """
    offenders: list[str] = []
    for name in (
        "test_audit_2026_08_01_grobid.py",
        "test_phase59_grobid_cancel.py",
        "test_round29_grobid_fallback.py",
    ):
        source = (REPO_ROOT / "tests" / name).read_text(encoding="utf-8")
        for lineno, line in enumerate(source.splitlines(), start=1):
            stripped = line.strip()
            if not stripped.startswith(("pdf = Path(", "pdf_path=Path(")):
                continue
            if '"//tmp/' not in stripped and "'/tmp/" not in stripped:
                continue
            offenders.append(f"{name}:{lineno} {stripped}")
    assert not offenders, "tests still write fixtures to a hardcoded /tmp path:\n" + "\n".join(
        offenders
    )
