"""The test harness must preserve the caller's files, even if startup fails."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest


@pytest.mark.parametrize(
    "args",
    [
        ["-c", "import gmxbuilder.web.server"],
        ["-m", "pytest", "-q", "--collect-only", "tests/test_server_inputs.py"],
    ],
    ids=["server-import", "collection"],
)
def test_import_and_collection_preserve_task_files(tmp_path, args):
    root = tmp_path / "caller-tasks"
    prior = root / "previous-task"
    prior.mkdir(parents=True)
    payload = prior / "retained.bin"
    payload.write_bytes(b"previous task")
    root.chmod(0o750)
    prior.chmod(0o750)
    env = {**os.environ, "GMXBUILDER_TASK_DIR": str(root)}
    env.pop("GMXBUILDER_MANAGED_ROOT", None)
    repo = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(repo / "src"), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert payload.read_bytes() == b"previous task"
    assert root.stat().st_mode & 0o777 == prior.stat().st_mode & 0o777 == 0o750


@pytest.mark.parametrize("required", [True, False])
def test_browser_startup_failure_restores_environment(tmp_path_factory, monkeypatch, required):
    import uvicorn

    from gmxbuilder.web.task_manager import task_manager

    monkeypatch.setenv("GMXBUILDER_REQUIRE_BROWSER", "1" if required else "0")
    monkeypatch.setattr(conftest, "_require_browser_stack", lambda: None)
    monkeypatch.setattr(uvicorn.Server, "run", lambda self: None)
    before = (os.environ["GMXBUILDER_TASK_DIR"], os.environ["GMXBUILDER_RATE_LIMIT_DB"])
    previous_root = task_manager.root
    expected = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(expected, match="application did not start"):
        next(conftest.live_server.__wrapped__(tmp_path_factory))
    assert (os.environ["GMXBUILDER_TASK_DIR"], os.environ["GMXBUILDER_RATE_LIMIT_DB"]) == before
    assert task_manager.root == previous_root


@pytest.mark.parametrize("damaged_entry", ["present", "removed-after-install"])
def test_shipped_v4_reader_failure_is_not_a_prerequisite_skip(tmp_path, monkeypatch, damaged_entry):
    import json

    from gmxbuilder.modules.membrane import equilibrated_library
    from tests import prerequisites

    library = equilibrated_library.EquilibratedLipidLibrary([tmp_path])
    monkeypatch.setattr(equilibrated_library, "get_equilibrated_lipid_library", lambda: library)
    if damaged_entry == "present":
        directory = library.entry_dir("POPC", "charmm36m", "charmm36m")
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text("{}")
    else:
        fields = ("schema_version", "asset_version", "archive_sha256")
        marker = {key: prerequisites._manifest[key] for key in fields}
        (tmp_path / ".gmxbuilder-prebuilt-assets.json").write_text(json.dumps(marker))
    with pytest.raises(pytest.fail.Exception, match="Installed V4 entry failed"):
        prerequisites.require_v4_entries(["POPC"], "charmm36m", "charmm36m")
    with pytest.raises(pytest.skip.Exception, match="not installed"):
        prerequisites.require_v4_entries(["UNSHIPPED"], "charmm36m", "charmm36m")


def test_mandatory_browser_fails_with_missing_selenium(monkeypatch):
    monkeypatch.setenv("GMXBUILDER_REQUIRE_BROWSER", "1")
    monkeypatch.setitem(sys.modules, "selenium", None)
    with pytest.raises(pytest.fail.Exception, match="selenium is unavailable"):
        conftest._require_browser_stack()
