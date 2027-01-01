"""Galactolipid packing geometry, independent of force-field atom names."""

from functools import lru_cache

import numpy as np

# wwPDB CCD LMG and DGD ideal ring coordinates (angstrom). Ring oxygen
# (called O6 in these components), then C1..C5. DGD retains its 1->6 linkage.
_ANCHORS = {
    "MGDG": (
        (-5.882, -0.689, 0.951),
        (-4.692, -1.113, 0.288),
        (-3.970, -2.158, 1.142),
        (-4.885, -3.375, 1.323),
        (-6.231, -2.896, 1.879),
        (-6.783, -1.794, 0.971),
    ),
    "DGDG": (
        (-4.113, -1.368, 0.791),
        (-2.910, -1.682, 0.092),
        (-2.071, -2.658, 0.919),
        (-2.867, -3.953, 1.121),
        (-4.233, -3.600, 1.719),
        (-4.909, -2.551, 0.833),
        (-8.021, -0.475, 2.482),
        (-8.201, -0.973, 1.158),
        (-8.939, 0.065, 0.310),
        (-8.096, 1.342, 0.238),
        (-7.759, 1.787, 1.666),
        (-7.110, 0.619, 2.412),
    ),
}


@lru_cache(maxsize=16)
def reference_indices(lipid, smiles):
    """Find beta-Gal first by connectivity, never by observed torsion signs."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    pattern = Chem.MolFromSmarts(
        "[O;R]1[CH;R]([O;!R])[CH;R]([O;!R])[CH;R]([O;!R])[CH;R]([O;!R])[CH;R]1[CH2;!R]O"
    )
    rings = mol.GetSubstructMatches(pattern)
    if 6 * len(rings) != len(_ANCHORS[lipid]):
        raise ValueError(f"Unexpected galactose connectivity for {lipid}")
    if len(rings) == 2:
        if rings[0][2] == rings[1][-1]:
            rings = rings[::-1]
        if rings[1][2] != rings[0][-1]:
            raise ValueError("DGDG requires an alpha-(1->6) linkage")
    return tuple(tuple(m[i] for i in (0, 1, 3, 5, 7, 9, 2, 4, 6, 8, 10)) for m in rings)


def anchor_map(lipid, smiles):
    from rdkit.Geometry import Point3D

    atoms = [i for ring in reference_indices(lipid, smiles) for i in ring[:6]]
    return {i: Point3D(*xyz) for i, xyz in zip(atoms, _ANCHORS[lipid], strict=True)}


def mapped_names(lipid, smiles, mapping):
    """Translate a stereo-verified heavy atom mapping into the CHARMM ring order."""
    names = [""] * (max(mapping) + 1)
    for tag, indices in zip("GA", reference_indices(lipid, smiles)):
        for atom, i in zip("O5 C1 C2 C3 C4 C5 O1 O2 O3 O4 C6".split(), indices, strict=True):
            names[mapping[i]] = "O6G" if atom == "O1" and tag == "A" else atom + tag
    return [n or f"_{j}" for j, n in enumerate(names)]


def gaff_chair(lipid, smiles, elements, bonds, coordinates):
    """Construct only a packing copy. Validate against the existing fitted ITP."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from gmxbuilder.geometry.molecular_identity import validate_stereochemistry
    from gmxbuilder.modules.membrane.galactose_rings import measure_rings, require_chairs
    from gmxbuilder.modules.membrane.local_conformations import validate_intrinsic_geometry

    mapping = validate_stereochemistry(smiles, elements, bonds, coordinates)["mapping"]
    labels = mapped_names(lipid, smiles, mapping)
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    order = list(mapping)
    neighbors = [set() for _ in elements]
    for a, b in bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for i in range(len(order), molecule.GetNumAtoms()):
        parent = order[molecule.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()]
        choices = sorted(j for j in neighbors[parent] if elements[j] == "H" and j not in order)
        if not choices:
            raise ValueError("Missing galactolipid hydrogen in GAFF2 topology")
        order.append(choices[0])
    if sorted(order) != list(range(len(elements))):
        raise ValueError("Incomplete GAFF2 galactolipid atom mapping")
    anchors = anchor_map(lipid, smiles)
    for seed in (42, 7811, 101, 202):
        if (
            AllChem.EmbedMolecule(
                molecule, randomSeed=seed, useRandomCoords=True, coordMap=anchors, maxAttempts=20
            )
            != 0
        ):
            continue
        props = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
        if props is None:
            raise ValueError("Missing MMFF terms for galactolipid packing")
        ff = AllChem.MMFFGetMoleculeForceField(molecule, props)
        for i in anchors:
            ff.AddFixedPoint(i)
        ff.Initialize()
        if ff.Minimize(maxIts=1000):
            continue
        candidate = np.empty_like(coordinates, dtype=float)
        candidate[order] = molecule.GetConformer().GetPositions() / 10
        try:
            validate_stereochemistry(smiles, elements, bonds, candidate)
            validate_intrinsic_geometry(candidate, elements, bonds)
            require_chairs(lipid, measure_rings(lipid, labels, candidate))
        except ValueError:
            continue
        return candidate, labels
    raise ValueError(f"No identity-valid GAFF2 {lipid} chair packing seed")
