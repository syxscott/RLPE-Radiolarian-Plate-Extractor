"""Infrastructure tests for research reproducibility (D-infra).

These tests read local repository files only — they never start external
commands or touch the network. They guard:

* the pinned dependency snapshot in ``requirements-lock.txt``;
* the ``slow`` pytest marker registration in ``pyproject.toml``;
* the CI workflow's sharded main suite and dedicated slow-test job.
"""

from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 development environment
    import tomli as tomllib

try:
    import yaml
except ModuleNotFoundError:  # PyYAML is a test extra, not a hard dependency
    yaml = None

ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = ROOT / "requirements-lock.txt"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_requirements_lock_exists_and_pins_key_packages() -> None:
    assert LOCK_FILE.is_file(), "requirements-lock.txt is missing"
    lines = [line.strip() for line in _read(LOCK_FILE).splitlines() if line.strip()]
    assert lines, "requirements-lock.txt must not be empty"
    # pip freeze emits "name==version" pins (plus URL / editable refs).
    assert any(re.match(r"^pytest==", line) for line in lines), "pytest pin missing"
    assert any(re.match(r"^anthropic==", line) for line in lines), "anthropic pin missing"
    assert any(re.match(r"^pytest-cov==", line) for line in lines), "pytest-cov pin missing"


def test_pyproject_registers_slow_marker_and_keeps_existing_markers() -> None:
    config = tomllib.loads(_read(ROOT / "pyproject.toml"))
    pytest_config = config["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in pytest_config["addopts"]
    markers = pytest_config["markers"]
    marker_names = [marker.split(":", 1)[0].split("(", 1)[0].strip() for marker in markers]
    assert "slow" in marker_names
    assert "integration" in marker_names, "existing markers must be preserved"
    assert any("slow:" in marker and "标记慢测试" in marker for marker in markers)


def test_ci_workflow_text_declares_sharding_and_slow_job() -> None:
    text = _read(CI_WORKFLOW)
    assert "SHARDS = 4" in text, "main pytest step must run sharded"
    assert "subprocess.Popen" in text, "shards must run in parallel"
    assert "coverage combine" in text, "shard coverage data must be merged"
    assert 'EXCLUDED = {"test_api_app.py"}' in text, "main suite must exclude the slow file"
    assert "slow-tests:" in text, "a dedicated slow job is required"
    assert "tests/test_api_app.py" in text
    assert "timeout-minutes: 45" in text
    assert "pip install pytest-split" not in text, "sharding must not add a new dependency"


def test_ci_workflow_is_valid_yaml_with_sharded_test_and_slow_jobs() -> None:
    text = _read(CI_WORKFLOW)
    if yaml is None:
        # PyYAML is optional outside the test extras; fall back to text checks.
        assert "jobs:" in text
        assert "slow-tests:" in text
        return

    workflow = yaml.safe_load(text)
    assert isinstance(workflow, dict)
    jobs = workflow["jobs"]
    assert {"test", "slow-tests"} <= set(jobs)

    main_job = jobs["test"]
    assert main_job["timeout-minutes"] == 45
    main_step = next(
        step for step in main_job["steps"] if step.get("name") == "Run pytest with coverage"
    )
    assert "timeout-minutes" in main_step
    main_run = main_step["run"]
    assert "SHARDS = 4" in main_run
    assert "test_api_app.py" in main_run
    assert "--ignore" in main_run or "EXCLUDED" in main_run

    slow_job = jobs["slow-tests"]
    assert slow_job["timeout-minutes"] == 45
    slow_step = next(step for step in slow_job["steps"] if "Run slow tests" in step.get("name", ""))
    assert "timeout-minutes" in slow_step
    assert "tests/test_api_app.py" in slow_step["run"]
    assert "python -m pytest" in slow_step["run"]
