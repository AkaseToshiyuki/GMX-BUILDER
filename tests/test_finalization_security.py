"""Finalization, force-field protocol, and security-boundary regressions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.io.gro import GROReader
from gmxbuilder.io.mdp import _nonbond_params
from gmxbuilder.modules.coarse_grained.export import CGExportModule
from gmxbuilder.modules.export.exporter import ExportModule
from gmxbuilder.modules.export.layout import STRUCTURE_DIR
from gmxbuilder.modules.martini3_bilayer import CGExportModule as BilayerCGExportModule
from gmxbuilder.modules.martini3_solvent import CGExportModule as SolventCGExportModule
from gmxbuilder.modules.membrane.equilibrated_library import EquilibratedLipidLibrary
from gmxbuilder.modules.pure_membrane.export import PureMembraneExportModule
from gmxbuilder.pipeline.step_executor import StepRunner, get_pipeline_steps
from gmxbuilder.web import server
from gmxbuilder.web.server import app
from gmxbuilder.web.task_manager import TaskManager
from tests.prerequisites import requires_forcefield


def _checkpoint_system() -> System:
    return System(
        structure=Structure(
            coordinates=np.array([[1.23456, 2.34567, 3.45678]], dtype=float),
            box_vectors=np.diag([5.0, 6.0, 7.0]),
            atom_names=["CA"],
            resnames=["ALA"],
            resids=[1],
            chain_ids=["A"],
            elements=["C"],
        ),
        metadata={
            "force_field": "amber99sb-ildn",
            "lipid_ff": "gaff2",
            "water_model": "tip3p",
            "seed": 8128,
        },
    )


@requires_forcefield("amber99sb-ildn")
def test_finalization_exports_exact_checkpoint_without_coordinate_rebuild(tmp_path):
    runner = StepRunner(tmp_path, pipeline_type="pure-membrane")
    source = _checkpoint_system()
    source.save_checkpoint(runner.step_dir("membrane"))

    result = runner.finalize_from_checkpoint(
        "membrane",
        export_config={"system_name": "exact", "write_mdp": False},
    )

    assert result["status"] == "ok"
    exported = GROReader().read(runner.step_dir("export") / STRUCTURE_DIR / "input.gro")
    assert exported.num_atoms == source.num_atoms
    assert np.allclose(exported.coordinates, source.coordinates, atol=5.1e-4, rtol=0)
    assert np.allclose(exported.box_vectors, source.structure.box_vectors, atol=5.1e-6)
    assert any("confirmed membrane checkpoint" in line for line in result["log"])
    assert result["package_contents"] == {
        "simulation_ready": False,
        "run_script": None,
        "mdp_files": [],
        "dry_export": True,
    }
    with zipfile.ZipFile(result["zip_path"]) as archive:
        assert "run_md.sh" not in archive.namelist()
        assert not any(name.startswith("mdp/") for name in archive.namelist())
    assert "verify" not in get_pipeline_steps("pure-membrane")


@requires_forcefield("amber99sb-ildn")
def test_dry_export_archive_excludes_stale_and_unrelated_files(tmp_path):
    output = tmp_path / "export"
    output.mkdir()
    (output / "unrelated-secret.txt").write_text("must not ship")
    stale_mdp = output / "mdp"
    stale_mdp.mkdir()
    (stale_mdp / "obsolete.mdp").write_text("stale")
    (output / "run_md.sh").write_text("stale")

    result = PureMembraneExportModule().run(
        _checkpoint_system(),
        {
            "output_dir": output,
            "system_name": "dry",
            "write_mdp": False,
        },
    )

    assert result.success is True
    with zipfile.ZipFile(output / "dry.zip") as archive:
        names = set(archive.namelist())
    assert "unrelated-secret.txt" not in names
    assert "run_md.sh" not in names
    assert not any(name.startswith("mdp/") for name in names)


@requires_forcefield("amber99sb-ildn")
def test_finalization_ignores_client_controlled_output_directory(tmp_path):
    runner = StepRunner(tmp_path / "task", pipeline_type="pure-membrane")
    source = _checkpoint_system()
    source.save_checkpoint(runner.step_dir("membrane"))
    outside = tmp_path / "attacker-selected"

    result = runner.finalize_from_checkpoint(
        "membrane",
        export_config={
            "system_name": "confined",
            "write_mdp": False,
            "output_dir": str(outside),
        },
    )

    assert result["status"] == "ok"
    assert not outside.exists()
    assert (runner.step_dir("export") / "confined.zip").is_file()


@pytest.mark.parametrize(
    "module",
    [ExportModule(), CGExportModule(), BilayerCGExportModule(), SolventCGExportModule()],
)
@pytest.mark.parametrize("unsafe_name", ["../escape", "nested/name", "x" * 65])
def test_all_exporters_reject_archive_names_outside_portable_boundary(
    module, unsafe_name, tmp_path
):
    with pytest.raises(ModuleConfigError, match="system_name"):
        module.validate_config({"output_dir": tmp_path, "system_name": unsafe_name})
    assert not (tmp_path.parent / "escape.zip").exists()


@requires_forcefield("amber99sb-ildn")
@pytest.mark.parametrize("resid", [1, 10000])
def test_wet_finalization_contract_includes_launcher_and_mdp_without_path_leaks(
    tmp_path,
    resid,
    monkeypatch,
):
    runner = StepRunner(tmp_path, pipeline_type="membrane-bilayer")
    # This fixture isolates export layout; real input gating is covered by
    # test_input_readiness with complete and broken coordinate structures.
    monkeypatch.setattr(runner, "input_validation_current", lambda: True)
    source = _checkpoint_system()
    source.structure.resids = [resid]
    source.save_checkpoint(runner.step_dir("ions"))

    result = runner.finalize_from_checkpoint(
        "ions",
        export_config={"system_name": "wet"},
    )

    assert result["status"] == "ok"
    contents = result["package_contents"]
    assert contents["simulation_ready"] is True
    assert contents["run_script"] == "run_md.sh"
    assert "mdp/mini.mdp" in contents["mdp_files"]
    assert any(name.startswith("mdp/production") for name in contents["mdp_files"])
    with zipfile.ZipFile(result["zip_path"]) as archive:
        names = archive.namelist()
        assert "run_md.sh" in names
        assert "mdp/mini.mdp" in names
        assert ("structure/input.pdb" in names) == (resid <= 9999)
        assert (archive.getinfo("run_md.sh").external_attr >> 16) & 0o111
    public_log = "\n".join(result["log"])
    assert str(tmp_path) not in public_log
    assert "/home/" not in public_log
    assert "/tmp/" not in public_log


@requires_forcefield("amber99sb-ildn")
def test_checkpoint_manifest_replays_production_mdp(tmp_path, monkeypatch):
    runner = StepRunner(tmp_path, pipeline_type="membrane-bilayer")
    monkeypatch.setattr(runner, "input_validation_current", lambda: True)
    _checkpoint_system().save_checkpoint(runner.step_dir("ions"))
    settings = {
        "schema_version": 2,
        "prod_iters": [{"nsteps": 10000, "dt": 0.002, "dt_unit": "ps", "nstxout_compressed": 1234}],
    }

    def export(parameters):
        result = runner.finalize_from_checkpoint("ions", simparams=parameters)
        assert result["status"] == "ok", result
        with zipfile.ZipFile(result["zip_path"]) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            mdps = {p: archive.read(p) for p in archive.namelist() if p.endswith(".mdp")}
        hashes = {
            e["path"]: e["sha256"] for e in manifest["provenance"]["files"] if e["path"] in mdps
        }
        assert hashes == {p: hashlib.sha256(data).hexdigest() for p, data in mdps.items()}
        return mdps, manifest["modules"]["simparams"]

    mdps, replay = export(settings)
    assert [p for p in mdps if "/production" in p] == ["mdp/production.mdp"]
    assert export(replay)[0] == mdps


def test_task_download_prefers_current_export_over_larger_legacy_zip(
    tmp_path,
    monkeypatch,
):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("example.pdb")
    task_id = task["task_id"]
    legacy = manager.get_output_dir(task_id) / "legacy.zip"
    legacy.write_bytes(b"legacy archive is deliberately larger")
    export_dir = manager.get_task_dir(task_id) / "steps" / "export"
    export_dir.mkdir(parents=True)
    current = export_dir / "current.zip"
    with zipfile.ZipFile(current, "w") as bundle:
        bundle.writestr("input.gro", "coordinates")
        bundle.writestr("topol.top", "topology")
    monkeypatch.setattr(server, "task_manager", manager)

    assert server._authoritative_task_zip(task_id) is None
    manager.update_state(task_id, {"build_status": {"status": "completed"}})
    assert server._authoritative_task_zip(task_id) == current


def test_legacy_download_route_survives_process_restart(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("complete.pdb")
    task_id = task["task_id"]
    export_dir = manager.get_task_dir(task_id) / "steps" / "export"
    export_dir.mkdir(parents=True)
    archive = export_dir / "current.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("input.gro", "coordinates")
        bundle.writestr("topol.top", "topology")
    manager.update_state(task_id, {"build_status": {"status": "completed"}})
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(server, "_tasks", {})

    response = asyncio.run(server.api_download(task_id))

    assert Path(response.path) == archive


@pytest.mark.parametrize("route", ["api_task_download", "api_download"])
@pytest.mark.parametrize("state_kind", ["expired", "missing", "malformed"])
def test_download_rejects_invalid_lifecycle_before_artifact_lookup(
    tmp_path, monkeypatch, route, state_kind
):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("complete.pdb")
    task_id = task["task_id"]
    state_path = manager.get_task_dir(task_id) / "state.json"
    if state_kind == "expired":
        state = json.loads(state_path.read_text())
        state["created_at"] = (datetime.now(timezone.utc) - timedelta(days=365)).isoformat()
        state_path.write_text(json.dumps(state))
    elif state_kind == "missing":
        state_path.unlink()
    else:
        state_path.write_text("not json")
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(server, "_tasks", {task_id: {"status": "completed"}})

    def forbidden(*args):
        pytest.fail("Invalid lifecycle reached output resolution")

    monkeypatch.setattr(server, "_authoritative_task_zip", forbidden)
    monkeypatch.setattr(manager, "get_output_dir", forbidden)
    assert asyncio.run(getattr(server, route)(task_id)).status_code == 404


def test_public_build_log_redacts_server_paths():
    assert (
        server._redact_server_paths(
            "Wrote /home/example/.local/share/gmxbuilder/tasks/abc/export/system.zip"
        )
        == "Wrote <server-path>"
    )


def test_path_redaction_uses_configured_task_root(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(server, "task_manager", SimpleNamespace(root=Path("/workspace/gmx/tasks")))

    assert (
        server._redact_server_paths("Failed at /workspace/gmx/tasks/abc/steps/ions/system.npz")
        == "Failed at <server-path>"
    )


def test_finalization_requires_the_confirmed_checkpoint(tmp_path, monkeypatch):
    runner = StepRunner(tmp_path, "membrane-bilayer")
    monkeypatch.setattr(runner, "input_validation_current", lambda: True)
    result = runner.finalize_from_checkpoint("ions")
    assert result["status"] == "error"
    assert "Ion" in result["error"] or "ions" in result["error"]


def test_nonbond_defaults_are_force_field_specific():
    amber = _nonbond_params({"force_field": "amber14sb"})
    charmm = _nonbond_params({"force_field": "charmm36m"})

    assert "vdw-modifier            = Potential-shift" in amber
    assert "rvdw                    = 1.0" in amber
    assert "DispCorr                = EnerPres" in amber
    assert "rvdw_switch" not in amber
    assert "vdw-modifier            = Force-switch" in charmm
    assert "rvdw_switch             = 1.0" in charmm
    assert "rvdw                    = 1.2" in charmm
    assert "DispCorr                = no" in charmm


def test_charmm_dispersion_correction_conflict_is_rejected():
    with pytest.raises(ValueError, match="DispCorr=no"):
        _nonbond_params({"force_field": "charmm36", "dispcorr": "EnerPres"})


def test_lipid_library_rejects_path_traversal(tmp_path):
    library = EquilibratedLipidLibrary([tmp_path])
    with pytest.raises(ValueError, match="Unsafe lipid name"):
        library.entry_dir("../../../../TMP/AUDIT-PROBE", "amber14sb", "gaff2")
    assert not (tmp_path.parent / "TMP" / "AUDIT-PROBE").exists()


def test_new_task_ids_have_full_entropy_and_private_files(tmp_path):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("private.pdb")
    task_dir = manager.get_task_dir(task["task_id"])

    assert len(task["task_id"]) == 32
    assert task_dir.stat().st_mode & 0o077 == 0
    assert (task_dir / "state.json").stat().st_mode & 0o077 == 0


def test_retired_lipid_build_route_rejects_unauthenticated_requests():
    with TestClient(app) as client:
        response = client.post(
            "/api/build-lipid-library",
            json={
                "lipid_name": "AUDIT",
                "is_custom": True,
                "force_field": "amber14sb",
                "lipid_ff": "gaff2",
            },
        )
    assert response.status_code == 403
    assert "administrator" in response.json()["error"].lower()


@requires_forcefield("amber99sb-ildn")
def test_failed_final_gro_verification_keeps_the_previous_published_package(tmp_path, monkeypatch):
    from gmxbuilder.modules.export.naming import published_export_directory

    runner = StepRunner(tmp_path, pipeline_type="pure-membrane")
    source = _checkpoint_system()
    source.save_checkpoint(runner.step_dir("membrane"))
    config = {"system_name": "example", "write_mdp": False}
    result = runner.finalize_from_checkpoint("membrane", export_config=config)
    first = Path(result["zip_path"])
    original = first.read_bytes()

    read = GROReader.read

    def inconsistent(self, path):
        structure = read(self, path)
        if path.name == "input.gro" and "candidate" in path.parts:
            structure.coordinates[0, 0] += 0.1
        return structure

    monkeypatch.setattr(GROReader, "read", inconsistent)
    with pytest.raises(RuntimeError, match="Export integrity check failed"):
        runner.finalize_from_checkpoint("membrane", export_config=config)
    assert published_export_directory(tmp_path) == first.parent
    assert first.read_bytes() == original
    assert not list((tmp_path / "steps").glob(".export-*"))


@requires_forcefield("amber99sb-ildn")
@pytest.mark.parametrize("pause_phase", ["topology", "publish"])
def test_revocation_during_first_build_rejects_late_candidate_and_allows_fresh_build(
    tmp_path, monkeypatch, pause_phase
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import gmxbuilder.pipeline.step_executor as executor
    from gmxbuilder.modules.export.naming import capture_export_revision, published_export_directory

    building = StepRunner(tmp_path, pipeline_type="pure-membrane")
    changing = StepRunner(tmp_path, pipeline_type="pure-membrane")
    config = {"system_name": "concurrent", "write_mdp": False}
    old = _checkpoint_system()
    old.save_checkpoint(building.step_dir("membrane"))
    ready = Event()
    resume = Event()
    publish = executor.publish_export_directory

    def paused(candidate, task_dir, *, expected_revision):
        ready.set()
        assert resume.wait(10)
        return publish(candidate, task_dir, expected_revision=expected_revision)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        if pause_phase == "publish":
            patch.setattr(executor, "publish_export_directory", paused)
        else:
            get_module = executor._get_module

            def pause_before_topology(step_name, pipeline_type):
                if step_name == "topology":
                    ready.set()
                    assert resume.wait(10)
                return get_module(step_name, pipeline_type)

            patch.setattr(executor, "_get_module", pause_before_topology)
        previous = pool.submit(building.finalize_from_checkpoint, "membrane", export_config=config)
        try:
            assert ready.wait(10)
            original_revision = capture_export_revision(tmp_path)
            changing.invalidate_downstream("membrane")
            after_revoke = capture_export_revision(tmp_path)
            assert original_revision != after_revoke
            changing.invalidate_downstream("membrane")
            assert after_revoke != capture_export_revision(tmp_path)
            updated = _checkpoint_system()
            updated.structure.coordinates[0, 0] += 0.2
            updated.save_checkpoint(changing.step_dir("membrane"))
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="checked system changed"):
            previous.result(timeout=10)
    assert published_export_directory(tmp_path) is None
    assert not changing.step_dir("topology").exists()
    current = changing.finalize_from_checkpoint("membrane", export_config=config)
    assert current["status"] == "ok"
    public = published_export_directory(tmp_path)
    assert public == Path(current["zip_path"]).parent
    coordinates = GROReader().read(public / STRUCTURE_DIR / "input.gro").coordinates
    np.testing.assert_allclose(coordinates, updated.coordinates, rtol=0, atol=5.1e-4)
