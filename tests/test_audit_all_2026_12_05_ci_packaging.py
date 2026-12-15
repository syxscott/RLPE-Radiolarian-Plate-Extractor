"""Regression tests for the 2026-12-05 CI/packaging audit fixes.

These tests inspect local workflow and packaging manifests only. The coverage
gate command is exercised against synthetic coverage JSON so the two thresholds
are verified independently without running GitHub Actions.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 development environment
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def _read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def _yaml(relative_path: str) -> dict:
    return yaml.safe_load(_read(relative_path))


def _step(job: dict, name: str) -> dict:
    matches = [step for step in job["steps"] if step.get("name") == name]
    assert len(matches) == 1, f"expected exactly one step named {name!r}"
    return matches[0]


def _requirement_name(requirement: str) -> str:
    return re.split(r"[<>=!~ ;\[]", requirement.strip(), maxsplit=1)[0].lower()


def _pipeline_test_job() -> dict:
    return _yaml(".github/workflows/ci.yml")["jobs"]["test"]


def _coverage_gate_command() -> list[str]:
    step = _step(_pipeline_test_job(), "Enforce independent coverage gates")
    command = shlex.split(step["run"])
    assert command[:2] == ["python", "-c"], "coverage gate must run a Python command"
    return command


def _run_coverage_gate(tmp_path: Path, *, lines: int, branches: int) -> subprocess.CompletedProcess:
    (tmp_path / "coverage.json").write_text(
        json.dumps(
            {
                "totals": {
                    "num_statements": 100,
                    "covered_lines": lines,
                    "num_branches": 100,
                    "covered_branches": branches,
                }
            }
        ),
        encoding="utf-8",
    )
    command = _coverage_gate_command()
    command[0] = sys.executable
    return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)


def test_semgrep_scan_fails_on_findings() -> None:
    job = _yaml(".github/workflows/bot_review.yml")["jobs"]["semgrep"]
    scan = _step(job, "Scan (python + security-audit + secrets rulesets)")
    assert "--error" in shlex.split(scan["run"]), "Semgrep findings must fail the job"


def test_pytest_coverage_collects_branch_data_without_a_combined_threshold() -> None:
    run = _step(_pipeline_test_job(), "Run pytest with coverage")["run"]
    command = "\n".join(line for line in run.splitlines() if not line.lstrip().startswith("#"))
    assert "--cov-branch" in command
    assert "--cov-fail-under" not in command, "line and branch gates must be independent"
    assert "python -m coverage json -o coverage.json" in command


def _gate_thresholds() -> tuple[int, int]:
    """Read the line / branch thresholds out of the CI gate command.

    The thresholds are retuned whenever the measured coverage moves, so
    the test must not hardcode them: it derives them from the workflow
    and probes one point below each.
    """
    command = " ".join(_coverage_gate_command())
    line_match = re.search(r"line coverage \{l:\.2f\}% < (\d+)", command)
    branch_match = re.search(r"branch coverage \{b:\.2f\}% < (\d+)", command)
    assert line_match and branch_match, "coverage gate must declare both thresholds"
    return int(line_match.group(1)), int(branch_match.group(1))


@pytest.mark.parametrize("metric", ["lines", "branches"])
def test_coverage_gate_enforces_independent_line_and_branch_thresholds(
    tmp_path: Path,
    metric: str,
) -> None:
    """The gate must fail below either threshold and pass at both."""
    line_threshold, branch_threshold = _gate_thresholds()

    at_threshold = _run_coverage_gate(tmp_path, lines=line_threshold, branches=branch_threshold)
    assert at_threshold.returncode == 0, at_threshold.stdout + at_threshold.stderr

    if metric == "lines":
        below = _run_coverage_gate(tmp_path, lines=line_threshold - 1, branches=branch_threshold)
        assert "line coverage" in below.stderr
    else:
        below = _run_coverage_gate(tmp_path, lines=line_threshold, branches=branch_threshold - 1)
        assert "branch coverage" in below.stderr
    assert below.returncode == 1, below.stdout + below.stderr


def test_docker_build_runs_for_pr_but_pushes_only_on_push() -> None:
    job = _yaml(".github/workflows/ci.yml")["jobs"]["docker"]
    assert "if" not in job, "Docker build must also run for pull_request events"

    login = _step(job, "Log in to GHCR")
    assert login["if"] == "github.event_name == 'push'"

    build = _step(job, "Build and push")
    assert build["with"]["push"] == "${{ github.event_name == 'push' }}"


def test_ci_matrix_covers_linux_macos_and_windows() -> None:
    job = _pipeline_test_job()
    assert {"ubuntu-latest", "macos-latest", "windows-latest"} <= set(
        job["strategy"]["matrix"]["os"]
    )
    assert job["defaults"]["run"]["shell"] == "bash"


def test_windows_matrix_leg_runs_in_utf8_mode_with_a_timeout() -> None:
    """The Windows leg must run in UTF-8 mode and must be time-bounded.

    Audit 2026-12-07: on the Windows runner the default encoding is the
    ANSI code page (cp1252), so every test that read a source file with a
    non-ASCII character died with UnicodeDecodeError ('charmap' codec) —
    23 failures in the first Windows run of this matrix. UTF-8 mode
    (PEP 540) makes the default encoding UTF-8, which is what the repo
    already assumes locally.

    The job also carries a timeout so a hang cannot keep a runner busy
    for the 6 h default.
    """
    job = _pipeline_test_job()
    assert job["timeout-minutes"] == 45
    assert "continue-on-error" not in job, "every matrix leg must stay blocking"
    env = _step(job, "Run pytest with coverage")["env"]
    assert env.get("PYTHONUTF8") == "1", "Windows needs UTF-8 mode (PEP 540)"

    linux_deps = _step(job, "Install PySide6 system deps")
    assert linux_deps["if"] == "runner.os == 'Linux'"


def test_torch_cpu_index_is_limited_to_platforms_that_provide_it() -> None:
    job = _pipeline_test_job()
    cpu = _step(job, "Install torch (CPU index)")
    macos = _step(job, "Install torch (macOS)")
    assert cpu["if"] == "runner.os != 'macOS'"
    assert "--index-url https://download.pytorch.org/whl/cpu" in cpu["run"]
    assert macos["if"] == "runner.os == 'macOS'"
    assert "--index-url" not in macos["run"]


def test_ocr_extra_declares_paddle_backend() -> None:
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    names = {_requirement_name(req) for req in project["optional-dependencies"]["ocr"]}
    assert "paddlepaddle" in names


def test_desktop_extra_declares_anthropic_sdk() -> None:
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    names = {_requirement_name(req) for req in project["optional-dependencies"]["desktop"]}
    assert "anthropic" in names


def test_requirements_declare_pyside6_and_python_multipart() -> None:
    requirements = [
        line.strip()
        for line in _read("requirements.txt").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    names = {_requirement_name(req) for req in requirements}
    assert {"pyside6", "python-multipart"} <= names


def test_environment_declares_pyside6() -> None:
    environment = yaml.safe_load(_read("environment.yml"))
    pip_requirements = next(
        dependency["pip"]
        for dependency in environment["dependencies"]
        if isinstance(dependency, dict) and "pip" in dependency
    )
    names = {_requirement_name(req) for req in pip_requirements}
    assert "pyside6" in names


def test_docker_examples_use_real_entrypoints() -> None:
    dockerfile = _read("Dockerfile")
    assert "rlpe:dev api" not in dockerfile
    assert "rlpe:dev run " not in dockerfile
    assert "rlpe:dev eval " not in dockerfile
    assert "rlpe:dev rlpe --pdf-dir" in dockerfile
    assert "rlpe:dev python scripts/eval/evaluate.py" in dockerfile


def test_ci_concurrency_group_survives_a_push_event() -> None:
    """A new push must be able to cancel the run of the previous push.

    Audit 2026-12-14: the group ended in
    ``${{ github.event.pull_request.number || github.run_number }}``. A
    ``pull_request`` event carries that number, so successive pushes to one
    pull request shared a group and were cancelled. A ``push`` event does
    not, so the expression fell through to ``run_number`` — unique per run —
    and every push opened its own group: the four pushes on 2026-12-13 each
    produced a new CI run and a new bot-review run, and none was cancelled
    by a later push. ``github.ref`` already separates branches from pull
    requests (``refs/heads/<branch>`` / ``refs/pull/<n>/merge``), which is
    what ``bot_review.yml`` has always used.
    """
    concurrency = _yaml(".github/workflows/ci.yml")["concurrency"]
    assert concurrency["cancel-in-progress"] is True
    group = concurrency["group"]
    assert "run_number" not in group, "a run-scoped id makes every push its own group"
    assert "github.ref" in group


def test_dockerignore_excludes_the_entire_work_tree() -> None:
    patterns = {
        line.strip()
        for line in _read(".dockerignore").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "work/" in patterns
