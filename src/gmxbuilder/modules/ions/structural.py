"""Identify uploaded ions by deposition identity, independent of working chain IDs."""

from __future__ import annotations

import hashlib
import re


def ion_id(source_id):
    return hashlib.sha256(source_id.encode()).hexdigest()


def checked_ids(values):
    if (
        not isinstance(values, list)
        or any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("Expected distinct uploaded ion identifiers")
    return set(values)


def input_ions(structure):
    from gmxbuilder.modules.input.pdb_input import _ION_RESNAMES

    for i, name in enumerate(structure.resnames):
        if name in _ION_RESNAMES and structure.source_ids[i]:
            yield i, ion_id(structure.source_ids[i])


def annotate_ions(structure, molecules):
    """Show possible contacts, without inferring occupancy, bonds or valence."""
    ions = list(input_ions(structure))
    if not ions:
        return
    import numpy as np
    from scipy.spatial import cKDTree

    from gmxbuilder.modules.input.pdb_input import _ION_RESNAMES, _WATER_RESNAMES

    groups = {(m["resname"], m["chain"], m["resid"]): m for m in molecules}
    omitted = _ION_RESNAMES | _WATER_RESNAMES
    targets = [
        i
        for i, e in enumerate(structure.elements)
        if e.upper() in {"N", "O", "S"} and structure.resnames[i] not in omitted
    ]
    xyz = structure.coordinates
    tree = cKDTree(xyz[targets]) if targets else None
    records = structure.source_info.get("atoms", {})

    def label(i):
        record = records.get(structure.source_ids[i], {})
        chain = record.get("author_chain") or record.get("chain") or structure.chain_ids[i]
        residue = record.get("author_resid") or record.get("resid") or structure.resids[i]
        return f"{chain or '–'} {structure.resnames[i]} {residue}{record.get('icode') or ''}"

    for i, uid in ions:
        group = groups.get((structure.resnames[i], structure.chain_ids[i], structure.resids[i]))
        if group is None:
            continue
        contacts = []
        if tree is not None:
            distances, positions = tree.query(
                xyz[i], k=min(12, len(targets)), distance_upper_bound=0.40000001
            )
            for delta, pos in zip(np.atleast_1d(distances), np.atleast_1d(positions), strict=True):
                if pos < len(targets):
                    j = targets[pos]
                    contacts.append(
                        {
                            "atom": f"{label(j)} {structure.atom_names[j]}",
                            "distance_A": round(float(delta) * 10, 2),
                        }
                    )
        group.setdefault("ion_sites", []).append(
            {
                "id": uid,
                "label": label(i),
                "serial": records.get(structure.source_ids[i], {}).get("serial"),
                "contacts": contacts,
            }
        )
