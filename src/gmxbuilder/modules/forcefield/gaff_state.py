"""Validated, atom-indexed state shared by GAFF charge suggestions and fitting."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.modules.forcefield.ligand_geometry import topology_bonds, validate_hydrogens
from gmxbuilder.modules.forcefield.ligand_identity import (
    LigandIdentityError,
    _canonical,
    _convert,
    resolve_identity,
)


@dataclass(frozen=True)
class MolecularState:
    mol2: str
    mapped_smiles: str
    source: str
    net_charge: int
    formula: str
    coordinates: np.ndarray
    elements: tuple[str, ...]
    bonds: frozenset[tuple[int, int]]

    def check_topology(self, name, itp_path, atom_names):
        bonds = topology_bonds(itp_path)
        if len(atom_names) != len(self.elements) or bonds.keys() != self.bonds:
            raise ModuleConfigError(f"GAFF2 atom order or hydrogen attachment changed for {name}")
        validate_hydrogens(name, self.elements, self.coordinates, bonds)


@lru_cache(maxsize=256)
def _digest(path, stamp):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def toolchain(root):
    """Content fingerprints, invalidated by replacements as well as in-place edits."""
    from rdkit import rdBase

    hashes = {"rdkit": rdBase.rdkitVersion}
    for pattern in (
        "bin/obabel",
        "bin/acpype",
        "bin/antechamber",
        "bin/parmchk2",
        "bin/sqm",
        "bin/tleap",
        "lib/python*/site-packages/acpype/*.py",
        "lib/libopenbabel.so.*.*",
        "dat/leap/parm/gaff2.dat",
        "dat/leap/cmd/leaprc.gaff2",
        "dat/antechamber/*BCC*",
        "dat/antechamber/*GAFF*",
        "share/openbabel/*/phmodel.txt",
    ):
        for path in root.glob(pattern):
            stat = path.stat()
            hashes[str(path.relative_to(root))] = _digest(
                path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            )
    return hashes


def output_hashes(directory):
    return {
        file: hashlib.sha256((directory / file).read_bytes()).hexdigest()
        for file in ("lipid.gro", "lipid.itp", "atomtypes.itp")
    }


def _explicit_mol(record, coordinates):
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(record["mapped_smiles"])
    order = sorted(
        range(len(coordinates)), key=lambda i: molecule.GetAtomWithIdx(i).GetAtomMapNum()
    )
    molecule = Chem.RenumberAtoms(molecule, order)
    conf = Chem.Conformer(len(order))
    conf.Set3D(True)
    for i, atom in enumerate(molecule.GetAtoms()):
        atom.SetAtomMapNum(0)
        conf.SetAtomPosition(i, tuple(coordinates[i] * 10))
    molecule.AddConformer(conf)
    return Chem.MolToMolBlock(Chem.AddHs(molecule, addCoords=True))


def prepare_state(name, structure, indices, pH, *, smiles="", mol2_path=None):
    """Only auto mode applies the solution-pH model. Never edit the uploaded file."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from gmxbuilder.core.structure import Structure
    from gmxbuilder.io.pdb import PDBWriter
    from gmxbuilder.modules.forcefield import gaff_backend as ga
    from gmxbuilder.modules.forcefield.cgenff_identity import _check_pose

    indices = ga._bounded_atom_indices(name, indices)
    if not 1 <= pH <= 13:
        raise ValueError("Ligand protonation pH must be between 1.0 and 13.0")
    if not ga.gaff_available():
        raise RuntimeError(f"GAFF2 environment is unavailable at {ga.gaff_environment_path()}")
    names = tuple(structure.atom_names[i].strip() for i in indices)
    elements = tuple(structure.elements[i].strip().title() for i in indices)
    if len(set(names)) != len(names) or "H" in elements:
        raise LigandIdentityError("expected uniquely named heavy atoms")
    coords = structure.coordinates[indices]
    record = None
    with tempfile.TemporaryDirectory(prefix="gmxbuilder-state-") as tmp:
        work = Path(tmp)
        if smiles or mol2_path:
            record = resolve_identity(
                name, structure, indices, pH=pH, smiles=smiles, mol2_path=mol2_path, use_ccd=False
            )
            src = work / "explicit.mol"
            src.write_text(_explicit_mol(record, coords))
            args = ["-imol", str(src)]
        else:
            ligand = Structure(
                coordinates=coords.copy(),
                box_vectors=structure.box_vectors.copy(),
                atom_names=list(names),
                resnames=[ga._safe_name(name)] * len(indices),
                resids=[1] * len(indices),
                chain_ids=["L"] * len(indices),
                elements=list(elements),
            )
            src = work / "input.pdb"
            PDBWriter.write(ligand, src, title="GAFF2 input")
            args = ["-ipdb", str(src), "-p", f"{pH:.3f}"]
        path = work / "state.mol2"
        result = ga._run_external(
            [str(ga.gaff_environment_path() / "bin" / "obabel"), *args, "-omol2", "-O", str(path)],
            cwd=work,
            env=ga._gaff_tool_environment(),
            timeout=300,
        )
        if (
            result.returncode
            or not path.is_file()
            or any(token in result.stderr.lower() for token in ("warning", "error", "failed"))
        ):
            raise LigandIdentityError(
                f"Open Babel reported uncertain bond or protonation perception for {name}"
            )
        ga._restore_mol2_heavy_atom_names(path, names, elements)
        text = path.read_text()
        charge = ga._mol2_integer_charge(path, name)
        # The MOL2 reader alone does not fully describe aromatic carboxylates.
        # Check both the actual records passed to ACPYPE and their sanitized SDF.
        raw = Chem.MolFromMol2Block(
            text, sanitize=False, removeHs=False, cleanupSubstructures=False
        )
        molecule = _convert(text, "mol2", None)
        if (
            raw is None
            or raw.GetNumAtoms() != molecule.GetNumAtoms()
            or len(Chem.GetMolFrags(molecule)) != 1
            or Chem.GetFormalCharge(molecule) != charge
            or any(
                a.GetNumRadicalElectrons() or a.GetNumImplicitHs() or a.GetIsotope()
                for a in molecule.GetAtoms()
            )
        ):
            raise LigandIdentityError(
                f"inconsistent valence, hydrogen count or formal charge for {name}"
            )
        symbols = tuple(a.GetSymbol() for a in molecule.GetAtoms())
        n = len(names)
        xyz = molecule.GetConformer().GetPositions() / 10
        if (
            symbols[:n] != elements
            or any(e != "H" for e in symbols[n:])
            or tuple(a.GetSymbol() for a in raw.GetAtoms()) != symbols
            or not np.allclose(xyz[:n], coords, atol=0.0001, rtol=0)
        ):
            raise LigandIdentityError(
                "atom order or retained coordinates changed during conversion"
            )

        def edges(mol):
            return frozenset(
                tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
            )

        bonds = edges(molecule)
        if bonds != edges(raw):
            raise LigandIdentityError("MOL2 connectivity changed during validation")
        heavy = Chem.RemoveHs(molecule)
        _check_pose(Chem.Mol(heavy), structure, indices, names)
        for i, atom in enumerate(heavy.GetAtoms()):
            atom.SetAtomMapNum(i + 1)
        mapped = Chem.MolToSmiles(heavy)
        if record:
            if mapped != record["mapped_smiles"]:
                raise LigandIdentityError("explicit state changed during GAFF2 conversion")
        else:
            for value in (max(1.0, pH - 0.5), min(13.0, pH + 0.5)):
                if _canonical(_convert(src.read_text(), "pdb", value)) != _canonical(molecule):
                    raise LigandIdentityError("model state is ambiguous within pH ±0.5")
        # Pin full-precision retained coordinates, including after file rounding.
        xyz[:n] = coords
        validate_hydrogens(name, symbols, xyz, dict.fromkeys(bonds))
        return MolecularState(
            text,
            mapped,
            record["source"] if record else "coordinate_pH",
            charge,
            CalcMolFormula(molecule),
            xyz,
            symbols,
            bonds,
        )
