"""Validate explicit CGenFF chemistry independently of naming and solution pH."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.modules.forcefield.ligand_identity import LigandIdentityError, _at_ph


def mol2_identity(text, names, elements, bonds, doubles, charge):
    """Check one complete, connected named graph before accepting any residue alias."""
    from rdkit import Chem

    sections = {}
    section = None
    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("@<TRIPOS>"):
            section = line.upper()[9:]
            if section in sections and section in {"MOLECULE", "ATOM", "BOND", "SUBSTRUCTURE"}:
                raise ModuleConfigError("CGenFF requires exactly one MOL2 molecule and residue")
            sections[section] = []
        elif section and line and not line.startswith("#"):
            sections[section].append(line)
    header = sections.get("MOLECULE", [])
    atom_rows = [line.split() for line in sections.get("ATOM", [])]
    try:
        counts = header[1].split()
        if (int(counts[0]), int(counts[1])) != (len(names), len(bonds)):
            raise ModuleConfigError("CGenFF MOL2 and STR atom or bond counts differ")
        ids = {int(row[0]): row[1] for row in atom_rows}
        residues = {(row[6], row[7]) for row in atom_rows if len(row) >= 8}
        if len(ids) != len(names) or len(residues) > 1 or len(sections.get("SUBSTRUCTURE", [])) > 1:
            raise ModuleConfigError("CGenFF requires unique atom IDs and one MOL2 residue")
        expected = {frozenset(pair) for pair in bonds}
        edges = {}
        for line in sections.get("BOND", []):
            row = line.split()
            key = frozenset((ids[int(row[1])], ids[int(row[2])]))
            if key in edges or len(key) != 2:
                raise ModuleConfigError("Invalid or duplicate MOL2 bond")
            edges[key] = row[3].lower()
    except (KeyError, IndexError, ValueError) as exc:
        raise ModuleConfigError("Malformed MOL2 molecule, atom or bond record") from exc
    if edges.keys() != expected or any(edges[frozenset(b)] not in {"2", "ar"} for b in doubles):
        raise ModuleConfigError("CGenFF MOL2 and STR bond graphs differ")
    molecule = Chem.MolFromMol2Block(
        text, sanitize=True, removeHs=False, cleanupSubstructures=False
    )
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ModuleConfigError("Expected one connected and chemically valid MOL2 molecule")
    if [a.GetSymbol().upper() for a in molecule.GetAtoms()] != elements:
        raise ModuleConfigError("MOL2 atom elements are inconsistent")
    if Chem.GetFormalCharge(molecule) != charge:
        raise ModuleConfigError("MOL2 formal charge and STR RESI charge differ")
    if molecule.GetNumHeavyAtoms() == 0:
        raise ModuleConfigError("MOL2 has no heavy atoms")
    if molecule.GetNumHeavyAtoms() > 1 and any(
        a.GetNumRadicalElectrons() for a in molecule.GetAtoms()
    ):
        raise ModuleConfigError("MOL2 needs explicit hydrogens and a complete valence state")
    title = header[0][:128]
    residue = next(iter(residues))[1] if residues else None
    return molecule, title, residue


def _check_pose(heavy, structure, indices, names):
    """Compare named heavy atoms, connectivity and stereo, independently for every pose."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    observed = {structure.atom_names[i].strip(): i for i in indices}
    if len(observed) != len(indices) or set(observed) != set(names):
        raise ModuleConfigError("CGenFF heavy-atom names do not match the retained molecule")
    pose = Chem.RWMol()
    conf = Chem.Conformer(len(names))
    conf.Set3D(True)
    for idx, name in enumerate(names):
        i = observed[name]
        atom = heavy.GetAtomWithIdx(idx)
        if atom.GetSymbol().upper() != structure.elements[i].strip().upper():
            raise ModuleConfigError(f"Retained element does not match MOL2 for {name}")
        pose.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        conf.SetAtomPosition(idx, tuple(structure.coordinates[i] * 10))
    if len(names) == 1:
        return
    pose.AddConformer(conf)
    rdDetermineBonds.DetermineConnectivity(pose, covFactor=1.25, useVdw=True)

    def edges(mol):
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}

    if edges(pose) != edges(heavy):
        raise ModuleConfigError("MOL2 does not match retained heavy-atom connectivity")
    target = Chem.Mol(heavy)
    target.RemoveAllConformers()
    target.AddConformer(conf)
    Chem.RemoveStereochemistry(target)
    Chem.AssignStereochemistryFrom3D(target)
    for mol in (heavy, target):
        if any(
            s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)
        ):
            raise ModuleConfigError("MOL2 or retained stereochemistry is ambiguous")
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(atom.GetIdx() + 1)
    if Chem.MolToSmiles(heavy) != Chem.MolToSmiles(target):
        raise ModuleConfigError("MOL2 stereochemistry does not match the retained molecule")


def review_package(template, structure, instances, mol2_path, str_path, force_field, pH):
    """Evaluate an independent model copy. Never put predicted atoms into the template."""
    from rdkit import Chem

    if isinstance(pH, bool) or not isinstance(pH, (float, int)) or not 1 <= pH <= 13:
        raise ModuleConfigError("Solution pH must be between 1 and 13")
    if not instances:
        raise ModuleConfigError("No retained ligand matches this package")
    molecule = template.molecule
    heavy = Chem.RemoveHs(molecule)
    names = [a.GetProp("_TriposAtomName") for a in heavy.GetAtoms()]
    for indices in instances:
        _check_pose(Chem.Mol(heavy), structure, indices, names)
    review = dict(
        retained=template.name,
        mol2_title=template.mol2_title,
        mol2_residue=template.mol2_residue,
        str_residue=template.stream_residue,
        pH=float(pH),
        net_charge=template.net_charge,
        predicted_charge=None,
        differences=[],
        status="unavailable",
    )
    if 2 <= len(names) <= 128:
        try:
            model = _at_ph(Chem.Mol(molecule), float(pH))
        except (LigandIdentityError, ValueError, RuntimeError, OSError):
            pass
        else:
            changes = []
            for name, original, prediction in zip(
                names, heavy.GetAtoms(), model.GetAtoms(), strict=True
            ):
                h = original.GetTotalNumHs()
                expected = prediction.GetTotalNumHs()
                if h != expected:
                    changes.append(dict(atom=name, uploaded_h=h, predicted_h=expected))
            review.update(predicted_charge=Chem.GetFormalCharge(model), differences=changes)
            review["status"] = (
                "mismatch"
                if changes or review["predicted_charge"] != template.net_charge
                else "match"
            )
    if review["status"] == "mismatch":
        # Acknowledgement is valid only for this exact prediction and immutable package.
        digest = hashlib.sha256(json.dumps([force_field, review], sort_keys=True).encode())
        for path in (mol2_path, str_path):
            digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
        review["confirmation"] = digest.hexdigest()
    return review


def prepare_download(name, structure, instances, pH, source_path=None):
    """Create a separate explicit-H candidate from input coordinates, never from an STR."""
    import re

    import numpy as np
    from rdkit import Chem

    from gmxbuilder.modules.forcefield.ligand_identity import (
        _babel_output,
        _mapped_state,
        read_mol2,
        resolve_identity,
    )

    if not instances or not re.fullmatch(r"[A-Z0-9_]{1,8}", name):
        raise ModuleConfigError("Select one retained ligand")
    records = [
        resolve_identity(name, structure, indices, pH=pH, source_path=source_path, use_ccd=False)
        for indices in instances
    ]
    if len({r["smiles"] for r in records}) != 1:
        raise ModuleConfigError("Separate ligand instances with different chemical states")
    record = records[0]
    indices = [i for i in instances[0] if structure.elements[i].upper() != "H"]
    names = [structure.atom_names[i].strip() for i in indices]
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[A-Za-z0-9_']{1,4}", atom) for atom in names
    ):
        raise ModuleConfigError("Expected unique MOL2-compatible heavy atom names")
    mol = Chem.MolFromSmiles(record["mapped_smiles"])
    order = sorted(range(len(names)), key=lambda i: mol.GetAtomWithIdx(i).GetAtomMapNum())
    mol = Chem.RenumberAtoms(mol, order)
    conf = Chem.Conformer(len(names))
    conf.Set3D(True)
    for atom, index in zip(mol.GetAtoms(), indices, strict=True):
        atom.SetAtomMapNum(0)
        conf.SetAtomPosition(atom.GetIdx(), tuple(structure.coordinates[index] * 10))
    mol.AddConformer(conf)
    explicit = Chem.AddHs(mol, addCoords=True)
    lines = (
        _babel_output(Chem.MolToMolBlock(explicit), "mol", None, mol2=True).decode().splitlines()
    )
    lines[lines.index("@<TRIPOS>MOLECULE") + 1] = name
    start = lines.index("@<TRIPOS>ATOM") + 1
    hydrogens = (f"H{i}" for i in range(1, 1000) if f"H{i}" not in names)
    for pos, atom in enumerate(explicit.GetAtoms()):
        fields = lines[start + pos].split()
        if (
            len(fields) < 8
            or int(fields[0]) != pos + 1
            or fields[5].split(".")[0].upper() != atom.GetSymbol().upper()
            or not np.allclose(
                np.array(fields[2:5], float),
                explicit.GetConformer().GetAtomPosition(pos),
                atol=0.00011,
                rtol=0,
            )
        ):
            raise ModuleConfigError("MOL2 export changed atom identity, order or coordinates")
        fields[1] = names[pos] if pos < len(names) else next(hydrogens)
        fields[6:8] = ["1", name]
        lines[start + pos] = " ".join(fields)
    text = "\n".join(lines) + "\n"
    exported, labels = read_mol2(text.encode())
    _, mapped = _mapped_state(exported, structure, indices, labels)
    if (
        mapped != record["mapped_smiles"]
        or labels != names
        or Chem.GetFormalCharge(exported) != record["net_charge"]
        or exported.GetNumAtoms() != explicit.GetNumAtoms()
    ):
        raise ModuleConfigError("MOL2 round trip changed chemical identity or protonation")
    for pose in instances:
        _check_pose(Chem.RemoveHs(exported), structure, pose, names)
    return dict(
        mol2=text,
        filename=f"{name}_pH{pH:g}.mol2",
        smiles=record["smiles"],
        net_charge=record["net_charge"],
        source=record["source"],
        pH=pH,
    )
