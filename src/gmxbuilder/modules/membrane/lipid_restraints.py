"""Transient bilayer restraints in GROMACS convention, in degrees.

Targets come from the registered stereoisomer and the CHARMM-GUI membrane
protocol, never from a measured torsion in the starting frame. Atom indices
are resolved against the exact topology (also for Lipid21 and GAFF2).
"""

from functools import lru_cache
from pathlib import Path

from rdkit import Chem

from gmxbuilder.geometry.molecular_identity import reference_mappings, validate_stereochemistry
from gmxbuilder.modules.membrane.lipids import LipidRegistry


def _hand(mol, center, ordered):
    """Sign of the (first, second, center, third) improper for a CH group."""
    atom = mol.GetAtomWithIdx(center)
    neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
    tag = atom.GetChiralTag()
    if len(neighbors) != 3 or tag not in (
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    ):
        return 0
    i, j, k = (neighbors.index(n) for n in ordered)
    odd = ((i > j) + (i > k) + (j > k)) % 2
    return 1 if (tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW) != bool(odd) else -1


def _chair(ring, first_angle):
    cycle = (*ring, *ring[:3])
    return [(cycle[i : i + 4], first_angle * (-1) ** i, 2.5) for i in range(6)]


@lru_cache(maxsize=256)
def _reference_rules(smiles, category):
    mol = Chem.MolFromSmiles(smiles)
    rules = []
    # Require at least one fatty ester/ether on this glycerol; the free
    # glycerol head of PG and the bridging glycerol in CL are mobile.
    glycerol = Chem.MolFromSmarts("[C;H1;!R]([O])([CH2][O])[CH2][O]")
    for center, oxygen, left, lo, right, ro in mol.GetSubstructMatches(glycerol):
        if not any(
            a.GetAtomicNum() == 6 and a.GetIdx() not in (center, left, right) and not a.IsInRing()
            for o in (oxygen, lo, ro)
            for a in mol.GetAtomWithIdx(o).GetNeighbors()
        ):
            continue
        # Match the published POPC index convention: phosphate arm first.
        if any(a.GetAtomicNum() == 15 for a in mol.GetAtomWithIdx(ro).GetNeighbors()):
            left, right = right, left
        sign = _hand(mol, center, (left, right, oxygen))
        if sign:
            rules.append(((left, right, center, oxygen), 120.0 * sign, 2.5))
    sphingoid = Chem.MolFromSmarts("N-[C;H1;!R](-[CH2]-O)-[C;H1;!R](-O)-[#6]")
    for nitrogen, c2, c1, _, c3, o3, c4 in mol.GetSubstructMatches(sphingoid):
        for a, b, center, d in ((c2, o3, c3, c4), (c3, c1, c2, nitrogen)):
            sign = _hand(mol, center, (a, b, d))
            if sign:
                rules.append(((a, b, center, d), 120.0 * sign, 2.5))

    # Acyclic, explicitly specified double bonds only. In particular, a
    # fused-ring atom type does not identify a cis double bond.
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        stereo = bond.GetStereo()
        if stereo not in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            continue
        left, right = bond.GetStereoAtoms()
        rules.append(
            (
                (left, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), right),
                180.0 if stereo == Chem.BondStereo.STEREOE else 0.0,
                0.0,
            )
        )

    for cycle in mol.GetRingInfo().AtomRings():
        if len(cycle) != 6:
            continue
        if category in {"PI", "PIP"}:
            from gmxbuilder.geometry.inositol import ordered_myo_ring

            ring, _ = ordered_myo_ring(mol)
            if set(cycle) == set(ring):
                rules.extend(_chair(ring, 60.0))
        elif category in {"MGDG", "DGDG", "GM1"}:
            # 4C1 D-hexopyranoses; GM1's alpha-Neu5Ac has a different
            # anomeric center and opposite O6-C2-C3-C4 phase (CHARMM ANE5AC IC).
            ring_oxygens = [a for a in cycle if mol.GetAtomWithIdx(a).GetAtomicNum() == 8]
            if len(ring_oxygens) != 1:
                continue
            i = cycle.index(ring_oxygens[0])
            ring = cycle[i:] + cycle[:i]

            def anomeric(idx):
                return any(
                    n.GetAtomicNum() == 8 and n.GetIdx() not in cycle
                    for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                )

            if anomeric(ring[1]) == anomeric(ring[-1]):
                continue
            if anomeric(ring[-1]):
                ring = (ring[0], *reversed(ring[1:]))
            sialic = mol.GetAtomWithIdx(ring[1]).GetTotalNumHs() == 0
            rules.extend(_chair(ring, -60.0 if sialic else 60.0))
    return tuple(rules)


def lipid_restraints(name, names, elements, bonds, coordinates):
    lipid = LipidRegistry.get(name)
    if not lipid.smiles:
        return []
    # Sugar chair assignments below are verified for the named built-in D-sugar
    # identities. A custom sugar with an L configuration needs its own reference.
    category = lipid.category
    if category in {"PI", "PIP", "MGDG", "DGDG", "GM1"} and not any(
        entry.name == lipid.name and entry.smiles == lipid.smiles
        for entry in LipidRegistry._BUILTIN
    ):
        category = ""
    rules = _reference_rules(lipid.smiles, category)
    if not rules:
        return []
    mappings = reference_mappings(lipid.smiles, tuple(elements), tuple(bonds))

    if category in {"PI", "PIP"}:
        from gmxbuilder.geometry.inositol import NATIVE_RING, ordered_myo_ring

        if set(NATIVE_RING).issubset(names) and "O12" in names and "P" in names:
            ring, _ = ordered_myo_ring(Chem.MolFromSmiles(lipid.smiles))
            mappings = tuple(m for m in mappings if tuple(names[m[i]] for i in ring) == NATIVE_RING)
            if not mappings:
                raise ValueError("Inositol reference does not map to the native ring atom order")

    def project(mapping):
        return [(tuple(mapping[i] + 1 for i in q), target, width) for q, target, width in rules]

    def signature(rows):
        return frozenset((min(q, q[::-1]), angle, width) for q, angle, width in rows)

    rows = project(mappings[0])
    first = signature(rows)
    if any(signature(project(m)) != first for m in mappings[1:]):
        # Symmetric connectivity can exchange chemically distinct positions,
        # e.g. the two directions around an inositol ring. Use a stereo-valid
        # mapping, never the sign of a sampled chair or a measured E/Z angle.
        mapping = validate_stereochemistry(lipid.smiles, elements, bonds, coordinates)["mapping"]
        rows = project(mapping)
    # Proper E/Z torsions are invariant under full reversal. Keep their
    # printed direction reproducible across coordinate orders and backends.
    ordered = []
    for q, target, width in rows:
        a, d = names[q[0] - 1], names[q[3] - 1]
        if width == 0.0 and (len(a), a) > (len(d), d):
            q = q[::-1]
        ordered.append((q, target, width))
    return ordered


def append_restraints(path: Path, rows):
    if not rows:
        return
    with path.open("a") as handle:
        handle.write("\n#ifdef DIHRES\n[ dihedral_restraints ]\n")
        handle.write("; ai aj ak al type phi dphi kfac\n")
        for atoms, target, width in rows:
            indices = " ".join(f"{index:6d}" for index in atoms)
            handle.write(f"{indices}    1  {target:.1f}  {width:.1f}  DIHRES_FC\n")
        handle.write("#endif\n")
