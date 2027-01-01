import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.io.gro import GROWriter
from gmxbuilder.io.top import TopologyWriter
from gmxbuilder.modules.forcefield import cgenff_import
from gmxbuilder.modules.forcefield.cgenff_import import prepare_cgenff_molecule
from gmxbuilder.modules.forcefield.compatibility import compatibility_report
from gmxbuilder.modules.forcefield.selector import ForceFieldSelector
from gmxbuilder.web.server import app, task_manager
from tests.prerequisites import requires_forcefield
from tests.test_gromacs_smoke import _find_gmx
from tests.test_membrane_gromacs_smoke import _write_smoke_mdp

MOL2 = """@<TRIPOS>MOLECULE
LIG
 2 1 0 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
1 C1 0.0000 0.0000 0.0000 C.3 1 LIG 0.0
2 H1 1.0900 0.0000 0.0000 H   1 LIG 0.0
@<TRIPOS>BOND
1 1 2 1
"""

STREAM = """* CGenFF program version 3.0
* For use with CGenFF version 4.6
read rtf card append
36 1
MASS -1 CGX1 12.011
MASS -1 HGX1 1.008
RESI LIG 0.000000
GROUP
ATOM C1 CGX1 -0.100000 ! penalty = 12.0
ATOM H1 HGX1  0.100000
BOND C1 H1
END
read para card flex append
ATOMS
MASS -1 CGX1 12.011
MASS -1 HGX1 1.008
BONDS
CGX1 HGX1 340.0 1.090
ANGLES
DIHEDRALS
IMPROPERS
NONBONDED nbxmod 5 atom cdiel
CGX1 0.0 -0.1100 2.0000
HGX1 0.0 -0.0200 1.2000
END
"""


def _write_package(tmp_path):
    mol2 = tmp_path / "LIG.mol2"
    stream = tmp_path / "LIG.str"
    mol2.write_text(MOL2)
    stream.write_text(STREAM)
    return mol2, stream


def test_cgenff_rejects_molecules_above_the_small_molecule_atom_bound(tmp_path):
    atom_lines = [
        f"{index} C{index} {index:.4f} 0.0000 0.0000 C.3 1 LIG 0.0"
        for index in range(1, cgenff_import.MAX_CGENFF_MOLECULE_ATOMS + 2)
    ]
    mol2 = tmp_path / "oversized.mol2"
    mol2.write_text("@<TRIPOS>ATOM\n" + "\n".join(atom_lines) + "\n@<TRIPOS>BOND\n")
    stream = tmp_path / "LIG.str"
    stream.write_text(STREAM)

    with pytest.raises(ModuleConfigError, match="2048 atoms"):
        prepare_cgenff_molecule("LIG", mol2, stream, "charmm36m", tmp_path / "generated")


def test_cgenff_enforces_parameter_record_budget_before_conversion(tmp_path, monkeypatch):
    mol2, stream = _write_package(tmp_path)
    monkeypatch.setattr(cgenff_import, "_MAX_CGENFF_PARAMETER_RECORDS", 1)

    with pytest.raises(ModuleConfigError, match="parameter record count"):
        prepare_cgenff_molecule("LIG", mol2, stream, "charmm36m", tmp_path / "generated")


def _ligand_system():
    structure = Structure(
        coordinates=np.array([[0.5, 0.5, 0.5]]),
        box_vectors=np.diag([3.0, 3.0, 3.0]),
        atom_names=["C1"],
        resnames=["LIG"],
        resids=[1],
        chain_ids=["L"],
        elements=["C"],
        source_ids=["ligand:C1"],
        source_info={"atoms": {"ligand:C1": {"name": "C1"}}},
    )
    return System(
        structure,
        components=[
            Component(
                "UNKNOWN",
                ComponentKind.UNKNOWN,
                np.array([0]),
                {},
            )
        ],
    )


def test_charmm_ligands_offer_external_cgenff_import():
    report = compatibility_report(_ligand_system(), "charmm36m", [])
    option = next(item for item in report["ligand_options"] if item["value"] == "cgenff")
    assert option["enabled"] is True
    assert "MOL2" in option["reason"]


@requires_forcefield("charmm36m")
def test_cgenff_package_is_imported_and_hydrogens_are_added(tmp_path):
    mol2, stream = _write_package(tmp_path)
    template = prepare_cgenff_molecule(
        "LIG",
        mol2,
        stream,
        "charmm36m",
        tmp_path / "generated",
    )
    assert template.atom_names == ("C1", "H1")
    assert template.net_charge == 0
    assert template.cgenff_version == "4.6"
    assert template.maximum_penalty == 12.0

    result = (
        ForceFieldSelector()
        .run(
            _ligand_system(),
            {
                "name": "charmm36m",
                "lipid_names": [],
                "lipid_ff": "none",
                "ligand_ff": "cgenff",
                "water_model": "tip3p",
                "cgenff_parameters": {
                    "LIG": {"mol2_path": str(mol2), "str_path": str(stream)},
                },
            },
        )
        .system
    )
    assert result.structure.atom_names == ["C1", "H1"]
    from tests.test_atom_provenance import assert_surviving_heavy_sources

    assert_surviving_heavy_sources(_ligand_system().structure, result.structure)
    assert result.metadata["ligand_parameters"]["LIG"]["source"] == "cgenff"
    assert result.component_by_kind(ComponentKind.LIGAND)[0].metadata["molecule_charges"] == {
        "LIG": 0
    }


@requires_forcefield("charmm36m")
def test_cgenff_nbfix_uses_pair_rmin_not_atom_rmin_half(tmp_path):
    mol2, stream = _write_package(tmp_path)
    stream.write_text(
        STREAM.replace(
            "HGX1 0.0 -0.0200 1.2000\nEND\n",
            "HGX1 0.0 -0.0200 1.2000\nNBFIX\nCGX1 HGX1 -0.0500 3.5000\nEND\n",
        )
    )
    template = prepare_cgenff_molecule("LIG", mol2, stream, "charmm36m", tmp_path / "nbfix")
    record = next(
        line.split()
        for line in template.atomtypes_path.read_text().splitlines()
        if line.startswith("CGX1") and "HGX1" in line
    )
    expected_sigma_nm = 0.35 / (2.0 ** (1.0 / 6.0))
    assert math.isclose(float(record[3]), expected_sigma_nm, rel_tol=1e-9)
    assert math.isclose(float(record[4]), 0.05 * 4.184, rel_tol=1e-9)


@requires_forcefield("charmm36m")
@pytest.mark.slow
def test_imported_cgenff_topology_passes_grompp(tmp_path):
    mol2, stream = _write_package(tmp_path)
    system = (
        ForceFieldSelector()
        .run(
            _ligand_system(),
            {
                "name": "charmm36m",
                "lipid_names": [],
                "lipid_ff": "none",
                "ligand_ff": "cgenff",
                "water_model": "tip3p",
                "cgenff_parameters": {
                    "LIG": {"mol2_path": str(mol2), "str_path": str(stream)},
                },
            },
        )
        .system
    )
    ff_config = {
        "water_model": "tip3p",
        "ligand_parameters": system.metadata["ligand_parameters"],
    }
    GROWriter.write(system.structure, tmp_path / "input.gro")
    TopologyWriter("charmm36m", ff_config).write_top(system.structure, tmp_path / "topol.top")
    _write_smoke_mdp(tmp_path / "smoke.mdp")
    proc = subprocess.run(
        [
            _find_gmx(),
            "grompp",
            "-f",
            "smoke.mdp",
            "-c",
            "input.gro",
            "-p",
            "topol.top",
            "-o",
            "smoke.tpr",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_cgenff_frontend_requires_web_output_upload():
    root = Path(__file__).parents[1]
    source = (root / "src/gmxbuilder/web/static/app.js").read_text()
    assert "https://cgenff.com/" in source
    assert "MOL2 + STR required" in source
    assert "Choose submitted MOL2" in source
    assert "Choose returned STR" in source
    assert "No file selected" in source
    assert "'/api/cgenff-upload/' + uploadTask" in source
    assert "cgenff_parameters: isPureMembrane ? {} : collectCGenFFParameters()" in source


@requires_forcefield("charmm36m")
def test_cgenff_upload_validates_and_persists_package(tmp_path, monkeypatch):
    monkeypatch.setattr(task_manager, "root", tmp_path)
    task = task_manager.create_task(filename="ligand.pdb")
    task_id = task["task_id"]
    _ligand_system().save_checkpoint(tmp_path / task_id / "steps" / "input")

    with TestClient(app) as client:
        response = client.post(
            f"/api/cgenff-upload/{task_id}",
            data={"ligand_name": "LIG", "force_field": "charmm36m"},
            files={
                "mol2_file": ("LIG.mol2", MOL2, "chemical/x-mol2"),
                "str_file": ("LIG.str", STREAM, "text/plain"),
            },
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["cgenff_version"] == "4.6"
    assert "review" in payload["warning"]
    assert payload["ready"] is True
    assert "mol2_path" not in payload
    assert "str_path" not in payload
    saved = task_manager.get_state(task_id)["cgenff_uploads"]["LIG"]
    package_dir = task_manager.get_task_dir(task_id) / "cgenff" / "LIG"
    assert (package_dir / saved["mol2_file"]).is_file()
    assert (package_dir / saved["str_file"]).is_file()
    assert saved["force_field"] == "charmm36m"


@requires_forcefield("charmm36m")
def test_cgenff_replacement_preserves_committed_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(task_manager, "root", tmp_path)
    task_id = task_manager.create_task("ligand.pdb")["task_id"]
    directory = task_manager.get_task_dir(task_id)
    _ligand_system().save_checkpoint(directory / "steps/input")

    def upload(client, stream):
        return client.post(
            f"/api/cgenff-upload/{task_id}",
            data={"ligand_name": "LIG", "force_field": "charmm36m"},
            files={"mol2_file": ("LIG.mol2", MOL2), "str_file": ("LIG.str", stream)},
        )

    def saved():
        return task_manager.get_state(task_id)["cgenff_uploads"]["LIG"]

    with TestClient(app) as client:
        assert upload(client, STREAM).status_code == 200
        original = saved()
        root = directory / "cgenff/LIG"
        from gmxbuilder.web import server

        real_interactive = server._run_interactive

        async def no_validation_slot(function, *args, **kwargs):
            if function.__name__ == "store_cgenff_upload":
                raise server.WorkQueueFull("Validation queue is full")
            return await real_interactive(function, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(server, "_run_interactive", no_validation_slot)
            assert upload(client, STREAM).status_code == 503
        assert saved() == original
        assert upload(client, "").status_code == 400
        assert saved() == original
        assert (root / original["mol2_file"]).read_text() == MOL2
        assert (root / original["str_file"]).read_text() == STREAM
        replacement = STREAM.replace("penalty = 12.0", "penalty = 15.0")
        assert upload(client, replacement).status_code == 200
        new = saved()
        assert new["str_file"] != original["str_file"]
        assert (root / new["str_file"]).read_text() == replacement
        assert (root / original["str_file"]).read_text() == STREAM
        assert upload(client, replacement).status_code == 200
        assert saved() == new


def test_ligand_upload_state_commits_independent_names_concurrently(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    monkeypatch.setattr(task_manager, "root", tmp_path)
    task_id = task_manager.create_task("ligands.pdb")["task_id"]
    gate = Barrier(4)

    def commit(index):
        gate.wait(timeout=5)
        return task_manager.save_ligand_upload(
            task_id, "cgenff_uploads", f"L{index}", {"version": index}
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(commit, range(4)))
    assert task_manager.get_state(task_id)["cgenff_uploads"] == {
        f"L{i}": {"version": i} for i in range(4)
    }


@requires_forcefield("charmm36m")
def test_cgenff_aliases_preserve_parameters_and_reject_ambiguous_files(tmp_path):
    mol2, stream = _write_package(tmp_path)

    def prepare(directory):
        return prepare_cgenff_molecule("LIG", mol2, stream, "charmm36m", tmp_path / directory)

    reference = prepare("original")
    mol2.write_text(MOL2.replace("LIG", "EXT").replace("\nEXT\n", "\nAlternate title\n"))
    stream.write_text(STREAM.replace("RESI LIG", "RESI S-EXT"))
    converted = prepare("alias")
    assert (converted.name, converted.mol2_residue, converted.stream_residue) == (
        "LIG",
        "EXT",
        "S-EXT",
    )
    assert converted.itp_path.read_bytes() == reference.itp_path.read_bytes()
    assert converted.atomtypes_path.read_bytes() == reference.atomtypes_path.read_bytes()
    for bad, expected in [
        ("RESI LIG 0\n" + STREAM, "single RESI"),
        (STREAM.replace("GROUP", "RESI TWO 0\nGROUP"), "single RESI"),
        (STREAM.replace("CGX1 12.011", "CGX1 14.007"), "mass"),
        (STREAM.replace("BOND C1 H1", "DOUBLE C1 H1"), "bond graphs"),
    ]:
        stream.write_text(bad)
        with pytest.raises(ModuleConfigError, match=expected):
            prepare("invalid")
    stream.write_text(STREAM)
    mol2.write_text(MOL2.replace("H   1 LIG", "H   2 LIG"))
    with pytest.raises(ModuleConfigError, match="one MOL2 residue"):
        prepare("multi")


@pytest.mark.slow
def test_generate_separate_mol2_at_solution_ph(tmp_path, monkeypatch):
    from rdkit import Chem

    from gmxbuilder.modules.forcefield.ligand_identity import LigandIdentityError, _obabel
    from tests.test_charmm_complex import AMP_S, amp_system

    try:
        _obabel()
    except LigandIdentityError:
        pytest.skip("Open Babel unavailable")
    monkeypatch.setattr(task_manager, "root", tmp_path)
    task_id = task_manager.create_task(filename="sample.pdb")["task_id"]
    original = amp_system()
    saved = original.structure.coordinates.copy()
    shift = np.array([3.0, 1.0, 2.0])
    original.structure.translate(-shift)
    original.metadata["input_coordinate_transform"] = {"translation_nm": shift.tolist()}
    original.save_checkpoint(tmp_path / task_id / "steps/input")
    with TestClient(app) as client:
        for ph in [7.0, 7.4]:
            response = client.post(
                f"/api/ligand-chemistry/{task_id}",
                json={"backend": "cgenff_prepare", "ligand_name": "AMP", "ligand_pH": ph},
            )
            assert response.status_code == 200, response.text
            data = response.json()
            mol = Chem.MolFromMol2Block(data["mol2"], removeHs=False)
            assert Chem.GetFormalCharge(mol) == 1
            assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == AMP_S
            assert mol.GetNumAtoms() == 24
            np.testing.assert_allclose(
                mol.GetConformer().GetPositions()[:10], saved * 10, atol=1e-4
            )
        assert not task_manager.get_state(task_id).get("cgenff_uploads")
        assert (
            client.post(
                f"/api/ligand-chemistry/{task_id}",
                json={"backend": "cgenff_prepare", "ligand_name": "AMP", "ligand_pH": 14},
            ).status_code
            == 400
        )


def test_state_review_checks_sites_and_binds_files_and_ph(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from rdkit import Chem

    from gmxbuilder.modules.forcefield import cgenff_identity as identity
    from tests.test_ligand_identity import ethanol, ethanol_mol2

    mol2, stream = _write_package(tmp_path)
    mol2.write_bytes(ethanol_mol2())
    molecule = Chem.MolFromMol2Block(mol2.read_text(), removeHs=False)
    template = SimpleNamespace(
        name="LIG",
        mol2_title="test",
        mol2_residue="ETH",
        stream_residue="X",
        molecule=molecule,
        net_charge=0,
    )
    structure = ethanol().structure

    def review(ph):
        return identity.review_package(
            template, structure, [[0, 1, 2]], mol2, stream, "charmm36m", ph
        )

    monkeypatch.setattr(identity, "_at_ph", lambda m, p: Chem.RemoveHs(m))
    assert review(7)["status"] == "match"
    # A test double adds a proton to the named oxygen.
    monkeypatch.setattr(identity, "_at_ph", lambda m, p: Chem.MolFromSmiles("[OH2+]CC"))
    state = review(7.4)
    assert state["status"] == "mismatch"
    assert state["differences"][0] == {"atom": "O1", "uploaded_h": 1, "predicted_h": 2}
    assert state["confirmation"] != review(7)["confirmation"]
    stream.write_text(STREAM + "\n")
    assert review(7.4)["confirmation"] != state["confirmation"]
    structure.coordinates[0, 0] += 1
    with pytest.raises(ModuleConfigError, match="connectivity"):
        review(7.4)


@requires_forcefield("charmm36m")
def test_selector_requires_the_current_state_confirmation(tmp_path, monkeypatch):
    from gmxbuilder.modules.forcefield import cgenff_identity

    mol2, stream = _write_package(tmp_path)
    monkeypatch.setattr(
        cgenff_identity,
        "review_package",
        lambda *args: {"status": "mismatch", "confirmation": "expected"},
    )
    config = dict(
        name="charmm36m",
        lipid_names=[],
        lipid_ff="none",
        ligand_ff="cgenff",
        water_model="tip3p",
        ligand_pH=7.4,
        cgenff_parameters={"LIG": {"mol2_path": str(mol2), "str_path": str(stream)}},
    )
    for wrong in [{}, {"LIG": "stale"}, {"ALT": "expected"}]:
        with pytest.raises(ModuleConfigError, match="Confirm the uploaded state"):
            ForceFieldSelector().run(_ligand_system(), dict(config, cgenff_confirmations=wrong))
    result = ForceFieldSelector().run(
        _ligand_system(), dict(config, cgenff_confirmations={"LIG": "expected"})
    )
    review = result.system.metadata["ligand_parameters"]["LIG"]["state_review"]
    assert review == {"status": "mismatch", "confirmed": True}
