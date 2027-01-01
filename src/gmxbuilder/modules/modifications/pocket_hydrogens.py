"""Conservative pre-box protein–ligand contact repair, in nm.

Screen all interfacial atoms, but rotate only topology-defined terminal groups.
This is a geometric preflight, not an energy function or a protonation model.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from gmxbuilder.core.chemistry import is_hydrogen
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.modules.forcefield.ligand_geometry import topology_bonds
from gmxbuilder.modules.forcefield.rtp_parser import load_force_field_rtp

# Conservative short-contact screens, not van der Waals equilibrium distances.
# Leave room for short polar contacts. Unknown donors get the same protection.
_HEAVY = 0.22
_HH = 0.16
_H_OTHER = 0.20
_H_POLAR = 0.135
_DETAIL_LIMIT = 20


def _external_graph(path):
    """Only accept an explicit, single-molecule ITP in coordinate order."""
    names = []
    section = ""
    for raw in path.read_text().splitlines():
        term = raw.partition(";")[0].strip()
        if term.startswith("["):
            section = term.strip("[] ").lower()
        elif term and not term.startswith("#") and section == "atoms":
            fields = term.split()
            if len(fields) < 5 or fields[0] != str(len(names) + 1):
                return None
            names.append(fields[4])
    try:
        bonds = topology_bonds(path)
    except (ValueError, IndexError):
        # Leave malformed topology to the existing strict export checks.
        return None
    if not names or not bonds or any(not 0 <= i < j < len(names) for i, j in bonds):
        return None
    return names, [(names[i], names[j]) for i, j in bonds]


def _local_graph(system, ff_name, protein, ligand, pocket):
    """Do not infer connectivity from distances, including for missing templates."""
    st = system.structure
    params = system.metadata.get("ligand_parameters", {})
    rtp = load_force_field_rtp(ff_name)
    external = {}
    graph = defaultdict(set)
    incomplete = set()
    runs = defaultdict(list)
    for is_ligand, indices in ((False, protein), (True, ligand)):
        for i in indices:
            runs[(st.chain_ids[i], st.resids[i], st.resnames[i], is_ligand)].append(i)
    for (_, _, name, is_ligand), ids in runs.items():
        if not is_ligand and pocket.isdisjoint(ids):
            continue
        names = [st.atom_names[i].strip() for i in ids]
        lookup = dict(zip(names, ids))
        if len(lookup) != len(ids):
            incomplete.update(ids)
            continue
        if is_ligand and name in params:
            if name not in external:
                path = params[name].get("itp_path")
                external[name] = (
                    _external_graph(Path(path)) if path and Path(path).is_file() else None
                )
            template = external[name]
            if not template or template[0] != names:
                incomplete.update(ids)
                continue
            bonds = template[1]
        else:
            bonds = (rtp.get_residue(name) or {}).get("bonds", [])
        if not bonds:
            incomplete.update(ids)
            continue
        for a, b in bonds:
            if a in lookup and b in lookup:
                graph[lookup[a]].add(lookup[b])
                graph[lookup[b]].add(lookup[a])
            elif a in lookup or b in lookup:
                incomplete.add(lookup[a] if a in lookup else lookup[b])
    return graph, incomplete


def _candidates(xyz, p, anchor, hs, element, graph):
    """Sample alcohol rotamers, phenol flips and staggered tetrahedral groups."""
    axis = xyz[p] - xyz[anchor]
    if not 0.115 < np.linalg.norm(axis) < 0.18:
        return None
    axis /= np.linalg.norm(axis)
    vectors = xyz[hs] - xyz[p]
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any((lengths < 0.075) | (lengths > 0.125)):
        return None
    if element == "O":
        # Preserve conjugation in phenols. Never twist a planar group by 90 degrees.
        angles = [180] if len(graph[anchor]) == 3 else [-120, 120]
    else:
        # Use a known substituent on the sp3 anchor to define staggered orientations.
        ref = min(graph[anchor] - {p})
        vec = xyz[ref] - xyz[anchor]
        u = vec - (vec @ axis) * axis
        v = vectors[0] - (vectors[0] @ axis) * axis
        if min(np.linalg.norm(u), np.linalg.norm(v)) < 0.02:
            return None
        phi = np.degrees(np.arctan2(axis @ np.cross(u, v), u @ v))
        center = (120 - phi) % 120 - 60
        angles = [center, center - 15, center + 15]
    angles = np.array([0.0, *angles])
    rot = Rotation.from_rotvec(np.radians(angles)[:, None] * axis).as_matrix()
    return angles, xyz[p] + vectors @ rot.transpose(0, 2, 1)


def optimize_pocket_hydrogens(system, ff_name):
    """Optimize only clashing rotors, with every other atom as a fixed obstacle."""

    def indices(kind):
        return sorted({int(i) for c in system.components if c.kind == kind for i in c.atom_indices})

    ligand = indices(ComponentKind.LIGAND)
    if not ligand:
        return None
    protein = indices(ComponentKind.PROTEIN)
    if not protein:
        return None
    st = system.structure
    xyz = st.coordinates
    # Structure Check precedes orientation and box construction; no periodic images here.
    protein_tree = cKDTree(xyz[protein])
    # No work on distant ligands. A residue containing a contact is included in full.
    nearby = protein_tree.query_ball_point(xyz[ligand], _HEAVY)
    pocket = {protein[j] for group in nearby for j in group}
    if not pocket:
        return None
    neighbors = protein_tree.query_ball_point(xyz[sorted(pocket)], 0.60)
    pocket.update(protein[j] for group in neighbors for j in group)
    graph, incomplete = _local_graph(system, ff_name, protein, ligand, pocket)
    elements = np.array(
        [
            "H" if is_hydrogen(n, e) else (e.strip().upper() or n.strip()[:1].upper())
            for n, e in zip(st.atom_names, st.elements, strict=True)
        ]
    )
    hydrogen = elements == "H"
    polar = np.isin(elements, ("O", "N", "S"))
    carbon_h = np.zeros(len(xyz), dtype=bool)
    for i, adj in graph.items():
        if hydrogen[i] and len(adj) == 1:
            carbon_h[i] = elements[next(iter(adj))] == "C"

    def limits(i, j):
        both = hydrogen[i] & hydrogen[j]
        donor = (polar[j] & ~carbon_h[i]) | (polar[i] & ~carbon_h[j])
        return np.where(
            both,
            _HH,
            np.where(hydrogen[i] | hydrogen[j], np.where(donor, _H_POLAR, _H_OTHER), _HEAVY),
        )

    def contacts():
        distances = cKDTree(xyz[ligand]).sparse_distance_matrix(
            cKDTree(xyz[protein]), _HEAVY, output_type="ndarray"
        )
        i = np.asarray(ligand)[distances["i"]]
        j = np.asarray(protein)[distances["j"]]
        mask = distances["v"] < limits(i, j)
        return sorted(zip(distances["v"][mask], i[mask], j[mask]))

    def label(i):
        return f"{st.chain_ids[i]}:{st.resnames[i]}{st.resids[i]}:{st.atom_names[i]}"

    def summary(pairs):
        return {
            "count": len(pairs),
            "closest": [
                {"ligand": label(i), "protein": label(j), "nm": round(float(d), 6)}
                for d, i, j in pairs[:_DETAIL_LIMIT]
            ],
        }

    before = contacts()
    moved = []
    assessments = []
    if before:
        # Include all ligands, ions and other nearby components when ranking alternatives.
        # Parent positions are immutable. Extra radius covers movement of nearby hydrogens.
        tree = cKDTree(xyz.copy())
        handled = set()
        for _, i, j in before:
            if np.linalg.norm(xyz[i] - xyz[j]) >= limits(i, j):
                continue
            for h in (i, j):
                if not hydrogen[h] or h in incomplete or len(graph[h]) != 1:
                    continue
                p = next(iter(graph[h]))
                if p in handled or p in incomplete:
                    continue
                handled.add(p)
                hs = sorted(k for k in graph[p] if hydrogen[k])
                heavy = graph[p].difference(hs)
                if len(heavy) != 1 or (elements[p], len(hs)) not in {("O", 1), ("N", 3), ("C", 3)}:
                    continue
                anchor = next(iter(heavy))
                if any(graph[k] != {p} or k in incomplete for k in hs):
                    continue
                if elements[anchor] != "C" or anchor in incomplete:
                    continue
                if len(graph[anchor]) not in ((3, 4) if elements[p] == "O" else (4,)):
                    continue
                if len(graph[anchor]) == 3 and any(
                    elements[k] in {"O", "S"} for k in graph[anchor] - {p}
                ):
                    # A carboxylic acid proton may have a specific cis/trans assignment.
                    continue
                trial = _candidates(xyz, p, anchor, hs, elements[p], graph)
                if trial is None:
                    continue
                angles, positions = trial
                other = sorted(set(tree.query_ball_point(xyz[p], 0.60)) - {p, *graph[p]})
                if not other:
                    continue
                target = limits(np.array(hs)[:, None], np.array(other))
                dist = np.linalg.norm(positions[:, :, None] - xyz[other], axis=-1)
                overlap = np.maximum(target - dist, 0.0)
                # Equivalent hydrogens may exchange places. Never worsen the closest
                # approach to another site or introduce a new short contact.
                ranked = np.sort(overlap, axis=1)
                valid = np.all(ranked <= ranked[0] + 1e-10, axis=(1, 2))
                score = (overlap**2).sum(axis=(1, 2))
                best = int(np.argmin(np.where(valid, score, np.inf)))
                # Keep the original contact cutoffs and no-worsening test. For a
                # marginal overlap, avoid sacrificing a mapped, nearly linear
                # donor contact to a carbonyl-like O. This is a geometry
                # safeguard, not a hydrogen-bond energy model.
                if elements[p] in ("O", "N"):
                    initial = int(best)
                    for col, k in enumerate(other):
                        if (
                            elements[k] != "O"
                            or k in incomplete
                            or len(graph.get(k, ())) != 1
                            or elements[next(iter(graph[k]))] != "C"
                        ):
                            continue
                        if dist[0, :, col].min() > 0.25:
                            continue
                        dh = xyz[p] - positions
                        ah = xyz[k] - positions
                        cosine = (dh * ah).sum(axis=-1) / np.maximum(
                            np.linalg.norm(dh, axis=-1) * dist[:, :, col], 1e-12
                        )
                        degrees = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
                        close = (dist[:, :, col] >= 0.15) & (dist[:, :, col] <= 0.25)
                        keep = (close & (degrees >= 150)).any(axis=1)
                        if not keep[0]:
                            continue
                        guarded = bool(overlap[0].max() <= 0.005 and not keep[initial])
                        if overlap[0].max() <= 0.005:
                            valid &= keep

                        def geometry(row):
                            j = (
                                int(np.argmax(np.where(close[row], degrees[row], -1)))
                                if close[row].any()
                                else int(np.argmin(dist[row, :, col]))
                            )
                            return [float(dist[row, j, col]), float(degrees[row, j])]

                        assessments.append(
                            {
                                "parent": label(p),
                                "oxygen": label(k),
                                "before_nm_deg": geometry(0),
                                "proposed_nm_deg": geometry(initial),
                                "guarded": guarded,
                                "proposed_overlap_improvement_nm2": float(
                                    score[0] - score[initial]
                                ),
                            }
                        )
                    best = int(np.argmin(np.where(valid, score, np.inf)))
                if score[0] - score[best] > 1e-10:
                    xyz[hs] = positions[best]
                    moved.append({"parent": label(p), "degrees": round(float(angles[best]), 3)})
    after = contacts() if moved else before
    return {
        "model": "pre-box-short-contacts-v1",
        "before": summary(before),
        "after": summary(after),
        "rotations": moved,
        "donor_contacts": assessments,
        "unmapped_contact_atoms": len(
            {k for _, i, j in before for k in (i, j) if k in incomplete or not graph[k]}
        ),
    }
