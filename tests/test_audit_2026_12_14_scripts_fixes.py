"""Regression tests for the 2026-12-14 audit, scripts group (P1-1/2/3/4).

What is pinned here:

* ``scripts/_gold_io.write_gold_jsonl`` must never clobber ``data/gold/*.jsonl``.
  Those files carry hand-corrected expert rows, so a re-run whose dictionary
  drifted writes ``<name>.new`` and exits non-zero, and only
  ``RLPE_GOLD_FORCE=1`` overwrites in place.
* The ``build_gold_*`` builders must be importable without writing anything
  (the ``sys`` import is what makes their module-level ``sys.path.insert``
  work; without it every builder died with NameError at import).
* ``personal_ledger._backup_workbook`` must copy the workbook before an
  in-place save, and must not fail when the workbook does not exist yet.
* ``apply_personal_verdicts.merge_gold`` must refuse a record older than the
  one already in the gold file, and must write atomically.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows():
    return [
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "species": "Aaa bbb"},
        {"paper_id": "p1", "figure_id": "f1", "panel_id": "2", "species": "Ccc ddd"},
    ]


# --- scripts/gold/_gold_io.py -----------------------------------------------------


def test_identical_content_is_a_no_op(tmp_path):
    gold_io = _load("gold_io_noop", "scripts/gold/_gold_io.py")
    target = tmp_path / "x.jsonl"
    assert gold_io.write_gold_jsonl(target, _rows()) == 0
    first = target.read_bytes()
    # Re-running the same dictionary must be idempotent, not an overwrite
    # that would drop expert edits made after the first run.
    assert gold_io.write_gold_jsonl(target, _rows()) == 0
    assert target.read_bytes() == first
    assert not (tmp_path / "x.jsonl.new").exists()


def test_drifted_content_writes_new_file_and_refuses(tmp_path, capsys):
    gold_io = _load("gold_io_drift", "scripts/gold/_gold_io.py")
    target = tmp_path / "x.jsonl"
    target.write_text('{"paper_id": "p1", "expert_edit": true}\n', encoding="utf-8")
    before = target.read_text(encoding="utf-8")
    code = gold_io.write_gold_jsonl(target, _rows())
    assert code == 2, "a drifted dictionary must not silently win"
    assert target.read_text(encoding="utf-8") == before, "the expert file is untouched"
    produced = (tmp_path / "x.jsonl.new").read_text(encoding="utf-8")
    assert produced.splitlines() == [json.dumps(r, ensure_ascii=False) for r in _rows()]
    assert "RLPE_GOLD_FORCE=1" in capsys.readouterr().err


def test_force_overwrites_in_place_atomically(tmp_path, monkeypatch):
    gold_io = _load("gold_io_force", "scripts/gold/_gold_io.py")
    target = tmp_path / "x.jsonl"
    target.write_text("stale\n", encoding="utf-8")
    monkeypatch.setenv("RLPE_GOLD_FORCE", "1")
    assert gold_io.write_gold_jsonl(target, _rows()) == 0
    assert target.read_text(encoding="utf-8").count("\n") == 2
    assert not (tmp_path / "x.jsonl.part").exists(), "the temp file must not survive"


def test_builders_import_without_writing_gold():
    # A builder used to run its main() at import time, rewriting data/gold.
    marker = REPO / "data" / "gold" / "beccaro2006.jsonl"
    before = marker.stat().st_mtime_ns if marker.exists() else None
    mod = _load("build_gold_beccaro2006_under_test", "scripts/gold/build_gold_beccaro2006.py")
    assert callable(mod.main)
    assert mod.sys is sys, "the module-level sys.path.insert needs sys imported"
    after = marker.stat().st_mtime_ns if marker.exists() else None
    assert after == before, "importing a builder must not touch data/gold"


# --- production/personal/personal_ledger.py ------------------------------------------


def test_backup_workbook_copies_before_save(tmp_path):
    pl = _load("pl_backup_under_test", "production/personal/personal_ledger.py")
    xlsx = tmp_path / "db.xlsx"
    xlsx.write_bytes(b"PK\x03\x04fake-workbook")
    pl._backup_workbook(xlsx)
    bak = tmp_path / "db.xlsx.bak"
    assert bak.exists() and bak.read_bytes() == xlsx.read_bytes()


def test_backup_workbook_tolerates_missing_file(tmp_path):
    pl = _load("pl_backup_missing_under_test", "production/personal/personal_ledger.py")
    missing = tmp_path / "nope.xlsx"
    pl._backup_workbook(missing)  # must not raise, must not invent a backup
    assert not (tmp_path / "nope.xlsx.bak").exists()


# --- production/personal/apply_personal_verdicts.py ----------------------------------


def test_merge_gold_refuses_an_older_record(tmp_path, capsys):
    mod = _load("apv_merge_under_test", "production/personal/apply_personal_verdicts.py")
    out = tmp_path / "gold" / "personal_verdicts.gold.jsonl"
    newer = {"key": "k1", "updated_at": "2026-12-01T10:00:00", "value": "new"}
    assert mod.merge_gold(out, [newer]) == 1
    older = {"key": "k1", "updated_at": "2026-11-01T10:00:00", "value": "old"}
    assert mod.merge_gold(out, [older]) == 1
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["value"] for r in kept] == ["new"], "replaying an old batch must not revert"
    assert not (out.parent / "personal_verdicts.gold.jsonl.part").exists()
    assert "跳过 1 条" in capsys.readouterr().err


def test_merge_gold_accepts_a_newer_record(tmp_path):
    mod = _load("apv_merge_newer_under_test", "production/personal/apply_personal_verdicts.py")
    out = tmp_path / "gold" / "personal_verdicts.gold.jsonl"
    mod.merge_gold(out, [{"key": "k1", "updated_at": "2026-11-01T10:00:00", "value": "old"}])
    mod.merge_gold(out, [{"key": "k1", "updated_at": "2026-12-01T10:00:00", "value": "new"}])
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["value"] for r in kept] == ["new"]


def test_merge_gold_keeps_records_without_timestamps(tmp_path):
    mod = _load("apv_merge_nots_under_test", "production/personal/apply_personal_verdicts.py")
    out = tmp_path / "gold" / "personal_verdicts.gold.jsonl"
    mod.merge_gold(out, [{"key": "k1", "value": "old"}])
    mod.merge_gold(out, [{"key": "k1", "value": "new"}])
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["value"] for r in kept] == ["new"], "no timestamps means no ordering guard"


# --- scripts/eval/gold_eval_anchored.py -------------------------------------------
#
# The 2026-12-14 audit's scripts P1-3: importing this module used to run the
# whole 9-paper LLM loop (sleeping 60 s between papers), build the backend
# from os.environ["ANTHROPIC_API_KEY"] (KeyError without a key) and then
# os.environ.pop("ANTHROPIC_API_KEY") - deleting the PROCESS-level key for
# everything imported afterwards. The import checks run in a subprocess so
# the pytest process env is never the thing under test.


def _clean_env(**extra):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO / "src"),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    env.update(extra)
    return env


def _run_py(code: str, **env_extra):
    script = f"import sys; sys.path.insert(0, {str(REPO / 'scripts' / 'eval')!r})\n" + code
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_clean_env(**env_extra),
        timeout=300,
        check=False,
    )


def test_importing_gold_eval_does_not_run_the_eval():
    proc = _run_py("import gold_eval_anchored\nprint('IMPORTED')\n")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    # The old module body printed this banner, called the LLM nine times and
    # slept 60 s between papers just from being imported.
    assert "9-paper gold eval" not in out
    assert "preds saved to" not in out
    assert out.strip() == "IMPORTED"


def test_importing_gold_eval_needs_no_api_key():
    proc = _run_py("import gold_eval_anchored\nprint('OK')\n")
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_importing_gold_eval_does_not_pop_the_process_key():
    proc = _run_py(
        "import os\nimport gold_eval_anchored\nprint(os.environ.get('ANTHROPIC_API_KEY'))\n",
        ANTHROPIC_API_KEY="sentinel-key",
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "sentinel-key", "import must not clear the process key"


def test_main_refuses_without_llm_env(monkeypatch, capsys):
    mod = _load("gea_main_under_test", "scripts/eval/gold_eval_anchored.py")
    for key in mod.LLM_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(mod, "load_dotenv_shared", lambda: 0)

    def _never(*_a, **_kw):
        raise AssertionError("run_eval must not be reached without credentials")

    monkeypatch.setattr(mod, "run_eval", _never)
    assert mod.main(["--pdfs", "x", "--gold", "y"]) == 2
    assert "missing LLM environment" in capsys.readouterr().err


def test_preds_path_is_unique_per_run():
    mod = _load("gea_preds_under_test", "scripts/eval/gold_eval_anchored.py")
    first = mod._preds_out_path(None)
    second = mod._preds_out_path(None)
    assert first != second, "a fixed <tempdir> name clobbers concurrent runs"
    assert first.name == "preds.jsonl" and second.name == "preds.jsonl"


def test_select_caption_ignores_a_gold_rich_comparison_paragraph():
    mod = _load("gea_caption_under_test", "scripts/eval/gold_eval_anchored.py")
    real = "Plate 5. " + "Spumellarians from the Lower Cretaceous. " * 3
    decoy = (
        "Comparison with Bandini 2011 plate 5: Genus alpha, Genus beta, Genus gamma, "
        "Genus delta, Genus epsilon, Genus zeta, Genus eta, Genus theta. " * 2
    )
    picked = mod._select_caption(decoy + "\n\n" + real, "5", "PAGE TEXT")
    assert picked == real, "the anchored caption must win over a gold-heavy paragraph"


# --- scripts: .env parsing (P1-5) -------------------------------------------
#
# Three entry points parsed .env three different ways: test_llm_api.py had a
# private copy of the project-key set (missing MINIMAX_API_KEY),
# round10_live_pdf.py called python-dotenv with override=False (so a globally
# exported ANTHROPIC_BASE_URL won over the project value) and
# run_research_eval.py hand-scanned the file line by line.


@pytest.mark.parametrize(
    "name",
    ["smoke/test_llm_api.py", "pipeline/round10_live_pdf.py", "eval/run_research_eval.py"],
)
def test_script_loads_env_through_the_shared_loader(name):
    src = (REPO / "scripts" / name).read_text(encoding="utf-8")
    assert "load_env_file(" in src, f"{name} must load .env through rlpe.env_loader"
    assert "_project_keys" not in src, (
        f"{name} carries its own copy of the project key set again; that copy is "
        "what drifted (it was missing MINIMAX_API_KEY)"
    )
    assert "load_dotenv(" not in src, (
        f"{name} calls python-dotenv directly, which skips project-key precedence"
    )


def test_no_script_hand_scans_env_for_the_api_key():
    """A hand-rolled line scan is what the drift kept hiding in."""
    offenders = []
    for path in sorted((REPO / "scripts").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        if 'startswith("ANTHROPIC_API_KEY=")' in src:
            offenders.append(path.name)
    assert not offenders, "hand-rolled .env scans reappeared in: " + ", ".join(offenders)


# --- production_driver: provider switching (P1-6) ----------------------------
#
# The driver used to keep its own read-modify-write of ~/.rlpe/llm_api.json
# while rlpe.llm_settings is the managed writer of that same file, and it
# repointed the user global "current" preset on a 429 storm without asking.

_PRESET_STORE = {
    "version": 2,
    "current": "mm",
    "providers": [
        {
            "id": "mm",
            "name": "MiniMax",
            "base_url": "https://api.example/anthropic",
            "api_key": "k-primary",
            "model": "M-Primary",
            "updated_at": "2026-09-01T00:00:00+00:00",
        },
        {
            "id": "ark",
            "name": "火山方舟",
            "base_url": "https://ark.example/api",
            "api_key": "k-fallback",
            "model": "M-Fallback",
            "updated_at": "2026-09-01T00:00:00+00:00",
        },
    ],
}


def _driver_with_temp_store(tmp_path, monkeypatch):
    """Load production_driver against a throwaway llm_api.json, not the real one."""
    from rlpe import llm_settings

    store_path = tmp_path / "llm_api.json"
    store_path.write_text(json.dumps(_PRESET_STORE), encoding="utf-8")
    monkeypatch.setattr(llm_settings, "settings_path", lambda *a, **k: store_path)
    mod = _load("production_driver_under_test", "production/ops/production_driver.py")
    monkeypatch.setattr(mod, "SWITCH_MARKER", tmp_path / ".provider_switch.json")
    return mod, store_path


def _current_id(store_path):
    return json.loads(store_path.read_text(encoding="utf-8"))["current"]


def test_quota_storm_does_not_change_the_global_provider_without_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("RLPE_PROD_ALLOW_SWITCH", raising=False)
    mod, store_path = _driver_with_temp_store(tmp_path, monkeypatch)
    assert mod.switch_allowed() is False
    assert mod.switch_to_fallback() is None
    assert _current_id(store_path) == "mm", "an unattended batch must not repoint the user preset"
    assert not (tmp_path / ".provider_switch.json").exists()


def test_opted_in_switch_goes_through_llm_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("RLPE_PROD_ALLOW_SWITCH", "1")
    mod, store_path = _driver_with_temp_store(tmp_path, monkeypatch)
    label = mod.switch_to_fallback()
    assert label is not None and "M-Fallback" in label
    assert _current_id(store_path) == "ark"
    marker = json.loads((tmp_path / ".provider_switch.json").read_text(encoding="utf-8"))
    assert marker["primary_id"] == "mm"
    assert marker["fallback_id"] == "ark"
    # Already on the fallback: a second storm must be a no-op.
    assert mod.switch_to_fallback() is None


def test_switch_back_needs_the_same_opt_in(tmp_path, monkeypatch):
    mod, store_path = _driver_with_temp_store(tmp_path, monkeypatch)
    (tmp_path / ".provider_switch.json").write_text(
        json.dumps(
            {"switched_at": "2026-01-01T00:00:00", "primary_id": "mm", "fallback_id": "ark"}
        ),
        encoding="utf-8",
    )
    store_path.write_text(json.dumps({**_PRESET_STORE, "current": "ark"}), encoding="utf-8")
    monkeypatch.delenv("RLPE_PROD_ALLOW_SWITCH", raising=False)
    assert mod.maybe_switch_back() is None
    assert _current_id(store_path) == "ark", "no opt-in means no write, not even switch-back"


def test_switch_back_runs_on_monday_after_the_refresh_point(tmp_path, monkeypatch):
    from datetime import datetime as real_datetime

    mod, store_path = _driver_with_temp_store(tmp_path, monkeypatch)
    (tmp_path / ".provider_switch.json").write_text(
        json.dumps(
            {"switched_at": "2026-01-01T00:00:00", "primary_id": "mm", "fallback_id": "ark"}
        ),
        encoding="utf-8",
    )
    store_path.write_text(json.dumps({**_PRESET_STORE, "current": "ark"}), encoding="utf-8")
    monkeypatch.setenv("RLPE_PROD_ALLOW_SWITCH", "1")
    monday_0010 = real_datetime(2024, 1, 1, 0, 10)  # 2024-01-01 was a Monday
    assert monday_0010.weekday() == 0

    class _FrozenDatetime:
        @staticmethod
        def now():
            return monday_0010

    monkeypatch.setattr(mod, "datetime", _FrozenDatetime)
    label = mod.maybe_switch_back()
    assert label is not None and "M-Primary" in label
    assert _current_id(store_path) == "mm"
    assert not (tmp_path / ".provider_switch.json").exists()


def test_driver_no_longer_writes_the_provider_file_itself():
    src = (REPO / "production" / "ops" / "production_driver.py").read_text(encoding="utf-8")
    assert "_save_provider_store" not in src
    assert "PROVIDER_FILE" not in src, "the second writer of llm_api.json is back"
    assert "set_current_provider" in src
