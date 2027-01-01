"""Deposited declarations must survive atom ordering, selections and preprocessing."""

import numpy as np
import pytest

from gmxbuilder.core.exceptions import ModuleConfigError, TopologyError
from gmxbuilder.core.structure import Structure
from gmxbuilder.io.input_document import read_input
from gmxbuilder.io.top import TopologyWriter
from gmxbuilder.modules.forcefield import ligand_identity as identity
from gmxbuilder.modules.ions.catalog import molecule_types_in_itp, validate_ion_identities


def alkene(pose, declaration):
    # F and Cl each outrank the implicit H. Same side is Z, opposite is E.
    structure = Structure(
        np.array(
            [
                [-1.35, 1.14, 0.33],
                [-0.67, 0, 0],
                [0.67, 0, 0],
                [1.52, *([1.43, 0.41] if pose == "Z" else [-1.43, -0.41])],
            ]
        )
        / 10,
        np.eye(3) * 3,
        atom_names=["F1", "C1", "C2", "CL1"],
        elements=["F", "C", "C", "Cl"],
        resnames=["LIG"] * 4,
        resids=[1] * 4,
    )
    # Both the atom-table order and the double bond are reversed.
    raw = f"""data_LIG
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
LIG CL1 Cl 0
LIG C2 C 0
LIG C1 C 0
LIG F1 F 0
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_stereo_config
LIG C1 F1 SING N
LIG C2 C1 DOUB {declaration}
LIG CL1 C2 SING N
#
"""
    return structure, raw


@pytest.mark.parametrize("pose", ["E", "Z"])
@pytest.mark.parametrize("declaration", ["E", "Z", "?", ".", "N"])
def test_declared_double_bond_tracks_mapped_atoms(pose, declaration):
    structure, raw = alkene(pose, declaration)
    mol, names = identity.molecule_from_cif(raw, "LIG")
    if declaration in {"E", "Z"} and declaration != pose:
        with pytest.raises(identity.LigandIdentityError, match="E/Z"):
            identity._mapped_state(mol, structure, [2, 0, 3, 1], names)
    else:
        matched, _ = identity._mapped_state(mol, structure, [2, 0, 3, 1], names)
        assert identity._canonical(matched) == ("F/C=C/Cl" if pose == "E" else "F/C=C\\Cl")


def test_conflicting_ccd_cannot_fall_back_to_perception(monkeypatch):
    structure, raw = alkene("E", "Z")
    monkeypatch.setattr(identity, "_ccd", lambda name: raw)
    with pytest.raises(identity.LigandIdentityError, match="E/Z"):
        identity.resolve_identity("LIG", structure, range(4))


def test_unassignable_double_bond_is_not_accepted():
    structure, raw = alkene("Z", "Z")
    # A terminal double bond with two identical hydrogens cannot have E/Z.
    raw = raw.replace("LIG F1 F 0\n", "").replace("LIG C1 F1 SING N\n", "")
    mol, names = identity.molecule_from_cif(raw, "LIG")
    with pytest.raises(identity.LigandIdentityError, match="E/Z"):
        identity._mapped_state(mol, structure, [1, 2, 3], names)


def ion_source(tmp_path, kind, element, charge):
    path = tmp_path / f"ions.{kind}"
    if kind == "pdb":
        path.write_text(
            "HETATM  101 NA    NA B 101       8.000   0.000   0.000  1.00 20.00          "
            f"{element:>2}{charge:2}\n"
            "HETATM  102 CL    CL B 102      18.000   0.000   0.000  1.00 20.00          CL1-\n"
            "END\n"
        )
    else:
        path.write_text(f"""data_ions
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_formal_charge
HETATM 101 {element} NA NA B 101 8 0 0 {charge or "?"}
HETATM 102 CL CL CL B 102 18 0 0 -1
#
""")
    return read_input(path)


@pytest.mark.parametrize("kind", ["pdb", "cif"])
@pytest.mark.parametrize("element,charge", [("NA", "1+"), ("NA", "+1"), ("NA", "")])
def test_consistent_or_unknown_charge(kind, element, charge, tmp_path):
    structure = ion_source(tmp_path, kind, element, charge)
    validate_ion_identities(structure, range(2))


@pytest.mark.parametrize("kind", ["pdb", "cif"])
@pytest.mark.parametrize("element,charge", [("NA", "2+"), ("NA", "0"), ("K", "1+"), ("NA", "??")])
def test_deposited_ion_conflict_is_checked_only_if_retained(kind, element, charge, tmp_path):
    structure = ion_source(tmp_path, kind, element, charge)
    with pytest.raises(ModuleConfigError, match="NA at B:101"):
        validate_ion_identities(structure, range(2))
    with pytest.raises(TopologyError, match="NA at B:101"):
        TopologyWriter("amber14sb").write_top(structure, tmp_path / "ions.top")
    selected = structure.take([1])
    validate_ion_identities(selected, [0])


def test_monoatomic_ion_cannot_be_multiple_atoms_or_have_wrong_itp_charge(tmp_path):
    structure = ion_source(tmp_path, "pdb", "NA", "1+")
    structure.resids[1] = structure.resids[0]
    with pytest.raises(ModuleConfigError, match="single-atom"):
        validate_ion_identities(structure, range(2))
    path = tmp_path / "ions.itp"
    path.write_text("[ moleculetype ]\nNA 1\n[ atoms ]\n1 Na+ 1 NA NA 1 2.0\n")
    with pytest.raises(ModuleConfigError, match="charge"):
        molecule_types_in_itp(path)
