"""Native D-myo-inositol atom order and coordinate checks for built-in PI lipids."""

from functools import lru_cache

import numpy as np

PI_LIPIDS = frozenset({"POPI", "SOPI", "PIPI", "PAPI", "SAPI", "POP2", "SOP2", "POP3", "SOP3"})
NATIVE_RING = tuple(f"C1{i}" for i in range(1, 7))
# CHARMM inositol stream: sign of prev,next,*center,exocyclic oxygen at C11..C16.
NATIVE_SIGNS = (-1, -1, -1, 1, -1, 1)


def ordered_myo_ring(mol):
    """Return C11..C16 and their oxygens in native order; never use a sampled chair."""
    from rdkit import Chem

    anchors = mol.GetSubstructMatches(Chem.MolFromSmarts("[C;R]-O-P-O-[C;!R]"))
    if len(anchors) != 1:
        raise ValueError("Inositol requires one phosphodiester anchor")
    anchor = anchors[0][0]
    for cycle in mol.GetRingInfo().AtomRings():
        if len(cycle) != 6 or anchor not in cycle:
            continue
        start = cycle.index(anchor)
        forward = cycle[start:] + cycle[:start]
        for ring in (forward, (anchor, *reversed(forward[1:]))):
            oxygens, signs = [], []
            for i, c in enumerate(ring):
                atom = mol.GetAtomWithIdx(c)
                neighbors = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() != 1]
                outside = set(neighbors) - set(ring)
                if len(outside) != 1:
                    break
                oxygen = outside.pop()
                if mol.GetAtomWithIdx(oxygen).GetAtomicNum() != 8:
                    break
                tag = atom.GetChiralTag()
                if tag not in (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
                    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                ):
                    break
                a, b, d = [neighbors.index(j) for j in (ring[i - 1], ring[(i + 1) % 6], oxygen)]
                odd = ((a > b) + (a > d) + (b > d)) % 2
                signs.append(1 if (tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW) != bool(odd) else -1)
                oxygens.append(oxygen)
            if tuple(signs) == NATIVE_SIGNS:
                return tuple(ring), tuple(oxygens)
    raise ValueError("Inositol stereochemistry cannot be assigned to the native D-myo headgroup")


@lru_cache(maxsize=128)
def coordinate_mappings(smiles, names, elements, bonds, native_names):
    from rdkit import Chem

    from gmxbuilder.geometry.molecular_identity import reference_mappings

    ring, oxygens = ordered_myo_ring(Chem.MolFromSmiles(smiles))
    result = set()
    for mapping in reference_mappings(smiles, elements, bonds):
        indices = tuple(mapping[i] for i in ring)
        if native_names and tuple(names[i] for i in indices) != NATIVE_RING:
            continue
        result.add((indices, tuple(mapping[i] for i in oxygens)))
    if not result:
        raise ValueError(
            "Inositol phosphate positions or protonation disagree with the native atom order"
        )
    return tuple(sorted(result))


def matches_headgroup(coords, mapping, *, chair):
    """Check signed local tetrahedra independently of puckering; optionally check chair phase."""
    ring, oxygens = mapping
    points = np.asarray(coords)[list(ring)]
    prev = np.roll(points, 1, axis=0) - points
    nxt = np.roll(points, -1, axis=0) - points
    oxygen = np.asarray(coords)[list(oxygens)] - points
    # Sign convention calibrated with native CHARMM IC prev,next,*center,O.
    volumes = np.einsum("ij,ij->i", np.cross(prev, nxt), oxygen)
    if not np.array_equal(np.sign(volumes), NATIVE_SIGNS):
        return False
    if not chair:
        return True
    # Distinguish the native chair hemisphere from its inversion using the
    # alternating signed ring torsions. Reject planar/undefined rings.
    normal = np.cross(nxt, np.roll(nxt, -1, axis=0))
    following = np.roll(normal, -1, axis=0)
    length = (
        np.linalg.norm(normal, axis=1)
        * np.linalg.norm(following, axis=1)
        * np.linalg.norm(nxt, axis=1)
    )
    if not (length > 0).all():
        return False
    sine = np.einsum("ij,ij->i", np.cross(normal, following), np.roll(nxt, -1, axis=0))
    if not np.all(sine * (1, -1, 1, -1, 1, -1) > 0):
        return False
    q, rms = ring_amplitudes(points)
    # Degeneracy guard, not a free-energy or population estimate. A regular
    # tetrahedral chair with 0.154 nm bonds gives ~0.063 nm and ~60 degrees.
    return q >= 0.02 and rms >= 30.0


def ring_amplitudes(points):
    """L2 height above least-squares plane (nm) and RMS endocyclic torsion (degrees)."""
    if not np.isfinite(points).all():
        return 0.0, 0.0
    q = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1]
    edges = np.roll(points, -1, axis=0) - points
    normals = np.cross(edges, np.roll(edges, -1, axis=0))
    lengths = np.linalg.norm(normals, axis=1)
    if not (lengths > 0).all():
        return float(q), 0.0
    unit = normals / lengths[:, None]
    cosine = np.einsum("ij,ij->i", unit, np.roll(unit, -1, axis=0))
    torsions = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return float(q), float(np.sqrt(np.mean(torsions**2)))


def check_coordinates(coords, mappings, *, chair):
    if not any(matches_headgroup(coords, m, chair=chair) for m in mappings):
        raise ValueError(
            "Inositol ring does not match native chirality or requested chair geometry"
        )


@lru_cache(maxsize=32768)
def _checked_file(path, stamp, names, mappings):
    with np.load(path, allow_pickle=False) as conf:
        if tuple(conf["atom_names"].tolist()) != names:
            raise ValueError("Inositol library coordinate atom order differs from its topology")
        check_coordinates(conf["coords"], mappings, chair=True)
    return True


def validate_library_conformers(name, family, names, files):
    from gmxbuilder.modules.membrane.lipid_graph import ordered_graph
    from gmxbuilder.modules.membrane.lipids import LipidRegistry

    native = family in {"charmm36-lipid", "charmm36m-lipid"}
    ff = family.split("-")[0] if native else "amber14sb"
    backend = ff if native else family.split("-")[-1]
    smiles = LipidRegistry.get(name).smiles
    elements, bonds = ordered_graph(name, ff, backend, smiles, names)
    mappings = coordinate_mappings(smiles, names, elements, bonds, native)
    for path in files:
        stat = path.stat()
        _checked_file(
            path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns), names, mappings
        )


def gaff_packing_seed(smiles, names, elements, bonds, coordinates, mapping):
    """Repair puckering only in a packing copy of a stereo-verified GAFF template.

    The atom order and charges are those of the fitted molecule. This function
    never processes sampled conformers or edits the parameter cache.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    from gmxbuilder.geometry.molecular_identity import validate_stereochemistry
    from gmxbuilder.modules.membrane.local_conformations import validate_intrinsic_geometry

    reference = Chem.MolFromSmiles(smiles)
    ring, oxygens = ordered_myo_ring(reference)
    indices = tuple(mapping[i] for i in ring), tuple(mapping[i] for i in oxygens)
    check_coordinates(coordinates, [indices], chair=False)
    if matches_headgroup(coordinates, indices, chair=True):
        return coordinates.copy()

    # Extend the stereo-verified heavy-atom permutation with hydrogens on
    # the same parents. Never infer the ring direction from sampled geometry.
    molecule = Chem.AddHs(reference)
    order = list(mapping)
    for h in range(len(order), molecule.GetNumAtoms()):
        parent = order[molecule.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()]
        choices = [
            j
            for j, e in enumerate(elements)
            if e == "H" and j not in order and ((parent, j) in bonds or (j, parent) in bonds)
        ]
        if not choices:
            raise ValueError("GAFF packing hydrogen graph differs from the template")
        order.append(choices[0])
    if sorted(order) != list(range(len(names))):
        raise ValueError("Incomplete GAFF packing atom mapping")

    # Fit the same initial ring used by the native topology path using only a
    # proper rotation. Leave atoms six or more bonds from the ring untouched.
    xyz = coordinates[order] * 10.0
    original = xyz[list(ring)]
    j = np.arange(6)
    ideal = np.stack(
        [1.45 * np.cos(j * np.pi / 3), 1.45 * np.sin(j * np.pi / 3), -0.25 * (-1.0) ** j], axis=1
    )
    u, _, vt = np.linalg.svd(ideal.T @ (original - original.mean(axis=0)))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    chair = ideal @ rotation + original.mean(axis=0)
    frozen = np.flatnonzero(Chem.GetDistanceMatrix(molecule)[list(ring)].min(axis=0) >= 6)
    locked = {int(i): Point3D(*xyz[i]) for i in frozen}
    fixed_ring = {i: Point3D(*p) for i, p in zip(ring, chair, strict=True)}
    for anchors in (fixed_ring | locked, fixed_ring):
        for seed in (42, 7811, 101, 202):
            if (
                AllChem.EmbedMolecule(
                    molecule,
                    randomSeed=seed,
                    useRandomCoords=True,
                    coordMap=anchors,
                    maxAttempts=12,
                )
                != 0
            ):
                continue
            for i, point in locked.items():
                molecule.GetConformer().SetAtomPosition(i, point)
            props = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
            if props is None:
                raise ValueError("Missing MMFF terms for inositol packing seed")
            ff = AllChem.MMFFGetMoleculeForceField(molecule, props)
            for i in fixed_ring | locked:
                ff.AddFixedPoint(i)
            ff.Initialize()
            if ff.Minimize(maxIts=1500) != 0:
                continue
            candidate = molecule.GetConformer().GetPositions()[np.argsort(order)] / 10.0
            unchanged = np.asarray(order)[frozen]
            candidate[unchanged] = coordinates[unchanged]
            try:
                validate_stereochemistry(smiles, elements, bonds, candidate)
                validate_intrinsic_geometry(candidate, elements, bonds)
                check_coordinates(candidate, [indices], chair=True)
            except ValueError:
                continue
            return candidate
    raise ValueError("No identity-valid native chair for GAFF packing")
