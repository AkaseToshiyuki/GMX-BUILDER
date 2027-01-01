"""Regression checks for CLI replay, portable project inventories and stage velocities."""

import hashlib
import json
import zipfile

import pytest
from click.testing import CliRunner

from gmxbuilder.app import main
from gmxbuilder.io.mdp import MDPWriter
from gmxbuilder.pipeline.config import PipelineConfig
from tests.prerequisites import requires_forcefield


def test_safe_config_round_trip(tmp_path):
    for config in (
        PipelineConfig(),
        PipelineConfig(
            output_dir=tmp_path / "模拟",
            modules={"input": {"pdb": "结构.pdb", "flags": [1, {"a": True}]}},
        ),
    ):
        path = tmp_path / "配置.yaml"
        config.to_yaml(path)
        assert "python/" not in path.read_text()
        assert PipelineConfig.from_yaml(path) == config


@pytest.mark.parametrize(
    "data, message",
    [
        ({"modules": {"exportt": {}}}, "Unknown module"),
        ({"modules": {"simparams": {}}}, "No executable"),
        ({"replayable": False}, "not replayable"),
        ({"gmxbuilder_manifest_version": 1, "modules": {"topology": {}}}, "Incomplete manifest"),
    ],
)
def test_reject_empty_or_nonreplayable_jobs(tmp_path, data, message):
    config = tmp_path / "manifest.json"
    config.write_text(json.dumps(data))
    out = tmp_path / "out"
    x = CliRunner().invoke(main, ["build", "-c", str(config), "-o", str(out)])
    assert x.exit_code != 0 and message in x.output
    assert not out.exists()


@pytest.mark.parametrize(
    "stages, message",
    [
        ([{"mdp_overrides": {"gen-vel": "no"}}], "first dynamics"),
        ([{"enabled": False}, {"mdp_overrides": {"gen_vel": "no"}}], "first dynamics"),
        (
            [{}, {"mdp_overrides": {"gen-vel": "yes", "gen-seed": "111", "gen-temp": "300"}}],
            "replace velocities",
        ),
    ],
)
def test_reject_missing_or_replaced_velocities_before_writing(tmp_path, stages, message):
    with pytest.raises(ValueError, match=message):
        MDPWriter().generate_all(tmp_path, {}, eq_stages=stages)
    assert not list(tmp_path.glob("*.mdp"))


@requires_forcefield("amber14sb")
def test_replay_solute_export_and_verify_external_input(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    pdb = tmp_path / "peptide.pdb"
    mol = Chem.AddHs(Chem.MolFromFASTA("AGA"))
    assert AllChem.EmbedMolecule(mol, randomSeed=872) == 0
    Chem.MolToPDBFile(Chem.RemoveHs(mol), str(pdb))
    cfg = PipelineConfig(
        pipeline_type="solvator",
        seed=34,
        system_name="peptide",
        modules={
            "input": {"pdb": str(pdb)},
            "forcefield": {"name": "amber14sb", "water_model": "tip3p"},
            "structure": {"skip_protonation": True},
            "solvation": {"box_padding": 1.7},
            "ions": {"concentration": 0.15, "neutralize": True},
            "topology": {},
            "export": {
                "write_mdp": True,
                "execution_hardware": {"cpu_threads": 2, "use_gpu": False},
            },
        },
    )
    source = tmp_path / "cli.yaml"
    cfg.to_yaml(source)

    def invoke(path, target):
        return CliRunner().invoke(main, ["build", "-c", str(path), "-o", str(target)])

    initial = tmp_path / "first"
    result = invoke(source, initial)
    assert result.exit_code == 0, result.output
    config = initial / "manifest.json"
    manifest = json.loads(config.read_text())
    assert manifest["pipeline_type"] == "solvator"
    assert manifest["modules"]["export"]["execution_hardware"]["cpu_threads"] == 2
    assert manifest["provenance"]["initial_velocity_seed"] > 0
    assert len(manifest["provenance"]["steps"]) == 6
    replay = tmp_path / "replayed"
    dest = initial / pdb.name
    dest.write_text("changed")
    assert "SHA-256 mismatch" in invoke(config, replay).output
    dest.write_bytes(pdb.read_bytes())
    result = invoke(config, replay)
    assert result.exit_code == 0, result.output
    with (
        zipfile.ZipFile(initial / "peptide.zip") as a,
        zipfile.ZipFile(replay / "peptide.zip") as b,
    ):
        assert set(a.namelist()) == set(b.namelist())
        payload = {v.filename: v.file_size for v in b.infolist() if v.filename != "manifest.json"}
        provenance = json.loads(b.read("manifest.json"))["provenance"]
        assert {v["path"]: v["bytes"] for v in provenance["files"]} == payload
        assert sum(payload.values()) == provenance["total_bytes"]
        for item in provenance["files"]:
            name = item["path"]
            if name.endswith(".mdp"):
                assert hashlib.sha256(b.read(name)).hexdigest() == item["sha256"]
            if name not in ("README.txt", "CITATIONS.json"):
                assert a.read(name) == b.read(name)


@requires_forcefield("amber14sb")
def test_dry_readme_and_warnings_in_final_inventory(tmp_path):
    from gmxbuilder.modules.forcefield.assign import ForceFieldAssigner
    from gmxbuilder.modules.pure_membrane.export import PureMembraneExportModule
    from tests.test_export_layout import _tiny_system

    system = ForceFieldAssigner().execute(_tiny_system(), {}).system
    system.metadata["galactose_ring_diagnostics"] = [{"ring": "G", "source": "fixture"}]
    system.metadata["membrane_composition_warnings"] = [{"message": "Inspect ring G"}]
    (tmp_path / "stale").touch()
    PureMembraneExportModule().execute(system, {"output_dir": str(tmp_path), "write_mdp": False})
    with zipfile.ZipFile(next(tmp_path.glob("*.zip"))) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert (
            manifest["galactose_ring_diagnostics"] == system.metadata["galactose_ring_diagnostics"]
        )
        readme = archive.read("README.txt")
        assert b"Inspect ring G" in readme
        listed = {f["path"]: f["bytes"] for f in manifest["provenance"]["files"]}
        assert "stale" not in listed and listed["README.txt"] == len(readme)
