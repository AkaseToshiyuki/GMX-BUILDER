"""A fixed ligand ITP must match every coordinate instance, including old checkpoints."""

import numpy as np
import pytest

from gmxbuilder.core.exceptions import TopologyError
from gmxbuilder.core.structure import Structure
from gmxbuilder.io.top import TopologyWriter
from tests.prerequisites import requires_forcefield


def _ligand_structure(second_names=("C1", "C2", "H1", "H2")):
    return Structure(
        coordinates=np.array(
            [
                [0, 0, 0],
                [0.15, 0, 0],
                [-0.1, 0, 0],
                [0.25, 0, 0],
                [0, 1, 0],
                [0.15, 1, 0],
                [-0.1, 1, 0],
                [0.25, 1, 0],
            ]
        ),
        box_vectors=np.eye(3) * 4,
        atom_names=["C1", "C2", "H1", "H2", *second_names],
        resnames=["LIG"] * 8,
        resids=[1] * 8,
        chain_ids=["A"] * 4 + ["B"] * 4,
        elements=["C", "C", "H", "H"] * 2,
    )


def _itp(tmp_path):
    path = tmp_path / "external.itp"
    path.write_text(
        "; External molecule name intentionally differs from residue name\n"
        "[ moleculetype ]\nMOL_LIG 3\n[ atoms ]\n"
        "1 CT 1 LIG C1 1 0.0 12.0\n2 CT 1 LIG C2 2 0.0 12.0\n"
        "3 H  1 LIG H1 3 0.0 1.0\n4 H  1 LIG H2 4 0.0 1.0\n"
        "[ bonds ]\n1 3 1\n2 4 1\n"
    )
    return path


def test_all_external_ligand_instances_match_their_itp(tmp_path):
    TopologyWriter._validate_external_ligand_order(
        _ligand_structure(), "LIG", "MOL_LIG", _itp(tmp_path)
    )


@pytest.mark.parametrize(
    "second_names",
    [("C1", "H1", "C2", "H2"), ("C1", "C2", "H1", "H1"), ("C1", "C2", "H1", "HX")],
)
def test_second_ligand_instance_is_checked_even_with_same_residue_id(tmp_path, second_names):
    structure = _ligand_structure(second_names)
    original = structure.copy()
    with pytest.raises(TopologyError, match="External ligand LIG at B:1"):
        TopologyWriter._validate_external_ligand_order(structure, "LIG", "MOL_LIG", _itp(tmp_path))
    assert structure.atom_names == original.atom_names
    np.testing.assert_array_equal(structure.coordinates, original.coordinates)


@pytest.mark.parametrize("source", ["gaff2", "cgenff"])
@requires_forcefield("amber99sb-ildn")
def test_topology_export_refuses_a_stale_reordered_external_ligand(tmp_path, source):
    itp = _itp(tmp_path)
    atomtypes = tmp_path / "external_atomtypes.itp"
    atomtypes.write_text("[ atomtypes ]\n")
    writer = TopologyWriter(
        "amber99sb-ildn",
        ff_config={
            "ligand_parameters": {
                "LIG": {
                    "source": source,
                    "molecule_type": "MOL_LIG",
                    "itp_path": str(itp),
                    "atomtypes_path": str(atomtypes),
                }
            }
        },
    )
    with pytest.raises(TopologyError, match="Rebuild from the Force Field Check"):
        writer.write_top(_ligand_structure(("C1", "H1", "C2", "H2")), tmp_path / "topol.top")
    assert not (tmp_path / "topol.top").exists()


def test_ligand_restraints_select_heavy_atoms_of_named_molecule_only(tmp_path):
    itp = _itp(tmp_path)
    original = itp.read_text().replace("H1 3 0.0 1.0", "H1 3 0.0 4.0")
    following = "[ moleculetype ]\nOTHER 3\n[ atoms ]\n1 CT 1 OTHER C1 1 0 12\n"
    itp.write_text(original + following)
    structure = _ligand_structure()
    TopologyWriter._add_ligand_position_restraints(itp, "MOL_LIG", structure, "LIG")
    text = itp.read_text()
    assert text.startswith(original) and text.endswith(following)
    block = text.split("[ position_restraints ]\n")[1].split("#endif")[0]
    assert [line.split() for line in block.splitlines()] == [
        [number, "1", "POSRES_FC_BB", "POSRES_FC_BB", "POSRES_FC_BB"] for number in ("1", "2")
    ]
    TopologyWriter._add_ligand_position_restraints(itp, "MOL_LIG", structure, "LIG")
    assert itp.read_text() == text


@pytest.mark.parametrize("membrane_protein", [False, True])
@requires_forcefield("charmm36m")
def test_bound_ligand_export_scope(tmp_path, monkeypatch, membrane_protein):
    source = _itp(tmp_path)
    atomtypes = tmp_path / "types.itp"
    atomtypes.write_text("[ atomtypes ]\n")
    params = {
        "source": "gaff2",
        "molecule_type": "MOL_LIG",
        "itp_path": str(source),
        "atomtypes_path": str(atomtypes),
    }
    writer = TopologyWriter("charmm36m", {"ligand_parameters": {"LIG": params}})
    structure = _ligand_structure()
    if membrane_protein:
        structure = structure.append(
            Structure(
                coordinates=np.zeros((2, 3)),
                box_vectors=np.eye(3),
                atom_names=["CA", "P"],
                resnames=["ALA", "POPC"],
                resids=[1, 2],
            )
        )
        # Isolate the ligand export from unrelated protein and lipid parameterization.
        monkeypatch.setattr(writer, "_write_protein_itp_for_indices", lambda *a, **kw: None)
        monkeypatch.setattr(writer, "_write_lipid_itp", lambda *a, **kw: None)
    writer.write_top(structure, tmp_path / "topol.top")
    exported = (tmp_path / "LIG.itp").read_text()
    assert exported.startswith(source.read_text())
    assert ("[ position_restraints ]" in exported) == membrane_protein
