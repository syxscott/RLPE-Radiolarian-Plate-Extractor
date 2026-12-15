"""Regression tests for the 2026-12-14 audit, P2 group ``scripts``.

Covers: one configured production root instead of nine hard-coded operator
paths (P2-7), the one-off scripts archived out of ``scripts/`` (P2-8), the
``--yes`` guard in front of ``shutil.rmtree`` (P2-10), repository-relative
defaults plus SPC de-duplication (P2-11), and the machine-specific scratch
paths / unbounded PDF text cache (P2-12).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROD = REPO / "production"
SCRIPTS = REPO / "scripts"

NINE_HARDCODED = (
    "dataset/apply_quality_tiers.py",
    "dataset/apply_review_tristate.py",
    "dataset/build_final_dataset.py",
    "dataset/clean_geology_offline.py",
    "llm/join_species_raw.py",
    "llm/join_llm_verdicts.py",
    "llm/llm_row_triage.py",
    "llm/llm_species_evidence_check.py",
    "dataset/build_paper_pdf_map.py",
)

ARCHIVED = (
    "refresh_all_predictions.py",
    "refresh_baum_predictions.py",
    "refresh_pouille_predictions.py",
    "resegment_with_k_close7.py",
    "rebuild_bragin_predictions.py",
)


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RLPE_")}
    env["PYTHONPATH"] = str(REPO / "src")
    return env


def _load(rel: str, mod_name: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    spec.loader.exec_module(mod)
    return mod


class TestConfiguredProductionRoot:
    """P2-7: one resolution point, no silent single-machine fallback."""

    def test_no_script_hard_codes_the_operator_path(self) -> None:
        for name in NINE_HARDCODED:
            src = (PROD / name).read_text(encoding="utf-8")
            assert "/home/user/shenyaxuan" not in src, (
                f"{name} still hard-codes a path that exists on one machine;"
                " import PROD_ROOT from production/prod_root.py instead"
            )

    def test_missing_root_fails_loudly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import prod_root"],
            cwd=str(PROD),
            env=_clean_env(),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, "an unconfigured root must not silently default"
        combined = proc.stdout + proc.stderr
        assert "RLPE_PROD_ROOT" in combined

    def test_configured_root_wins(self, tmp_path) -> None:
        env = _clean_env()
        env["RLPE_PROD_ROOT"] = str(tmp_path)
        proc = subprocess.run(
            [sys.executable, "-c", "import prod_root; print(prod_root.PROD_ROOT)"],
            cwd=str(PROD),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert Path(proc.stdout.strip()) == tmp_path

    def test_legacy_env_name_still_resolves(self, tmp_path) -> None:
        env = _clean_env()
        env["RLPE_PRODUCTION_ROOT"] = str(tmp_path)
        proc = subprocess.run(
            [sys.executable, "-c", "import prod_root; print(prod_root.PROD_ROOT)"],
            cwd=str(PROD),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert Path(proc.stdout.strip()) == tmp_path


class TestArchive:
    """P2-8: one-off scripts whose only input is a frozen v16-v18 artifact."""

    def test_archived_and_no_longer_reachable(self) -> None:
        for name in ARCHIVED:
            assert (SCRIPTS / "archive" / name).exists(), f"{name} missing from scripts/archive/"
            assert not (SCRIPTS / name).exists(), f"{name} must not stay in scripts/"

    def test_archive_has_a_readme(self) -> None:
        readme = SCRIPTS / "archive" / "README.md"
        assert readme.exists(), "the archive must say why these scripts are here"


class TestDestructiveDefault:
    """P2-10: deleting <work-root>/run needs an explicit --yes."""

    def test_source_guards_the_rmtree(self) -> None:
        src = (SCRIPTS / "pipeline" / "round10_live_pdf.py").read_text(encoding="utf-8")
        assert "if work_dir.exists() and not replace:" in src
        assert "raise FileExistsError(" in src
        assert "--yes" in src
        assert src.index("raise FileExistsError(") < src.index("shutil.rmtree(work_dir)"), (
            "the guard must run BEFORE the delete"
        )


class TestRepoRelativeDefaults:
    """P2-11: defaults anchored to the repository, not the CWD."""

    def test_run_canary_defaults(self) -> None:
        src = (SCRIPTS / "eval" / "run_canary.py").read_text(encoding="utf-8")
        assert 'Path("data/gold_manual")' not in src
        assert 'Path("work/canary_control_log.jsonl")' not in src
        assert 'parents[2] / "data" / "gold_manual"' in src
        assert 'parents[2] / "work" / "canary_control_log.jsonl"' in src

    def test_evaluate_cache_default(self) -> None:
        src = (SCRIPTS / "eval" / "evaluate.py").read_text(encoding="utf-8")
        assert 'Path("work/image_label_ocr_cache.json")' not in src
        assert 'ROOT / "work" / "image_label_ocr_cache.json"' in src

    def test_research_eval_defaults(self) -> None:
        src = (SCRIPTS / "eval" / "run_research_eval.py").read_text(encoding="utf-8")
        assert 'default="data/splits/research_v1.json"' not in src
        assert 'default="data/snapshot/eval.json"' not in src
        assert 'REPO / "data/splits/research_v1.json"' in src
        assert 'REPO / "data/snapshot/eval.json"' in src

    def test_control_log_is_not_appended_twice(self) -> None:
        mod = _load("scripts/eval/run_canary.py", "canary_p2")
        a = mod._batch_fingerprint(
            [{"paper_id": "P1", "figure_id": "F1", "panel_id": "1", "species": "Genus a"}]
        )
        b = mod._batch_fingerprint(
            [{"paper_id": "P1", "figure_id": "F1", "panel_id": "1", "species": "Genus a"}]
        )
        assert a == b
        c = mod._batch_fingerprint(
            [{"paper_id": "P1", "figure_id": "F1", "panel_id": "1", "species": "Genus b"}]
        )
        assert a != c
        src = (SCRIPTS / "eval" / "run_canary.py").read_text(encoding="utf-8")
        assert "already_logged" in src, "the append must be conditional on the fingerprint"


class TestMachineSpecificScratch:
    """P2-12: no machine-specific defaults, no unbounded scratch."""

    def test_corpus_root_default_removed(self) -> None:
        for name in ("corpus_composition.py", "build_calibration_workbook.py"):
            src = (SCRIPTS / "eval" / name).read_text(encoding="utf-8")
            assert "PDF_Radiolaria" not in src, f"{name} still defaults to one operator's drive"

    def test_genus_vocab_is_configurable(self) -> None:
        src = (PROD / "dataset" / "apply_quality_tiers.py").read_text(encoding="utf-8")
        assert 'Path("/tmp/genus_vocab.json")' not in src
        assert "RLPE_GENUS_VOCAB" in src

    def test_paddle_health_uses_a_unique_temp_file(self) -> None:
        src = (SCRIPTS / "ops" / "paddle_health.py").read_text(encoding="utf-8")
        assert "_rlpe_paddle_health_line.png" not in src
        assert "mkstemp(" in src

    def test_pdf_text_cache_is_pruned(self, tmp_path) -> None:
        mod = _load("production/export/verify_stage_format.py", "vsf_p2")
        for i in range(5):
            p = tmp_path / f"paper{i}.{mod._PDF_CACHE_VERSION}.txt"
            p.write_text("x", encoding="utf-8")
            os.utime(p, (1000 + i, 1000 + i))
        mod._prune_pdf_text_cache(tmp_path, keep=2)
        left = sorted(p.name for p in tmp_path.glob("*.txt"))
        assert left == [
            "paper3." + mod._PDF_CACHE_VERSION + ".txt",
            "paper4." + mod._PDF_CACHE_VERSION + ".txt",
        ]

    def test_prune_is_a_noop_below_the_limit(self, tmp_path) -> None:
        mod = _load("production/export/verify_stage_format.py", "vsf_p2b")
        p = tmp_path / f"only.{mod._PDF_CACHE_VERSION}.txt"
        p.write_text("x", encoding="utf-8")
        mod._prune_pdf_text_cache(tmp_path, keep=2)
        assert p.exists()
