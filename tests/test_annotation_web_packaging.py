from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import tomllib
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_installed_web_assets_resolve_from_install_prefix(tmp_path) -> None:
    """A wheel install must serve Web assets without a repository checkout."""
    prefix = tmp_path / "prefix"
    package_root = prefix / "lib" / "python3.11" / "site-packages" / "rlpe"
    api_root = package_root / "api"
    api_root.mkdir(parents=True)
    web_dir = prefix / "share" / "rlpe" / "web"
    web_dir.mkdir(parents=True)
    (web_dir / "index.html").write_text("<html>installed</html>", encoding="utf-8")

    script = textwrap.dedent(
        """
        import os
        import sys
        from pathlib import Path

        prefix = Path(sys.argv[1])
        package_root = prefix / "lib" / "python3.11" / "site-packages" / "rlpe"
        api_root = package_root / "api"
        web_dir = prefix / "share" / "rlpe" / "web"

        import rlpe.api.state as state

        state.APP_ROOT = api_root
        state.PROJECT_ROOT = package_root
        sys.prefix = str(prefix)
        os.environ["RLPE_API_TEST_TMP"] = str(prefix / "runtime")
        state._refresh_runtime_bindings()

        assert state.WEB_DIR == web_dir
        assert state.RUNTIME_STATE.web_dir == web_dir
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", script, str(prefix)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_distribution_data_files_preserve_every_web_and_guide_path() -> None:
    """Every shipped asset must keep its source-relative directory in the wheel."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    data_files = config["tool"]["setuptools"]["data-files"]
    covered: dict[str, list[str]] = {}
    for destination, patterns in data_files.items():
        for pattern in patterns:
            for match in glob(str(ROOT / pattern), recursive=True):
                path = Path(match)
                if path.is_file():
                    covered.setdefault(path.relative_to(ROOT).as_posix(), []).append(destination)

    web_files = [path for path in (ROOT / "web").rglob("*") if path.is_file()]
    guide_files = list((ROOT / "docs" / "guides").glob("*.md"))
    for path in [*web_files, *guide_files]:
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "web":
            expected = Path("share/rlpe/web") / Path(*relative.parts[1:]).parent
        else:
            expected = Path("share/rlpe/docs/guides")
        assert covered.get(relative.as_posix()) == [expected.as_posix()], relative.as_posix()
