"""Per-ring measurements for the native CHARMM galactolipids.

Compare ordered endocyclic torsions with wwPDB CCD GAL (beta) and GLA
(alpha) ideal coordinates. Sign agreement describes the torsions only.
It is neither a stereochemistry test nor an equilibrium population criterion.
"""

from __future__ import annotations

import numpy as np

# CHARMM DAGB attaches beta-Gal through O1G. The 16AT linkage of alpha-Gal
# uses the inner ring's O6G in place of O1A. See _make_charmm_galactolipid.
RINGS = {"MGDG": ("G",), "DGDG": ("G", "A")}
_ORDER = ("O5", "C1", "C2", "C3", "C4", "C5")
_CCD = {"G": "GAL", "A": "GLA"}
# For each C1..C5, sign of (previous - C) x (next - C) dotted with the
# exocyclic heavy-atom vector. This remains separate from the torsion signs.
_FACES = {"G": [1, -1, 1, 1, 1], "A": [-1, -1, 1, 1, 1]}
_SIGNS = np.array([1, -1, 1, -1, 1, -1])


def _puckering(points):
    """Cremer-Pople coordinates in O5,C1..C5 order, north pole = 4C1."""
    a = np.arange(6) * np.pi / 3
    p = points - points.mean(axis=0)
    n = np.cross(np.sin(a) @ p, np.cos(a) @ p)
    length = np.linalg.norm(n)
    if length < 1e-12:
        return {}
    z = p @ (n / length)
    q2 = np.hypot(z @ np.sin(2 * a), z @ np.cos(2 * a)) / np.sqrt(3)
    q3 = (z @ _SIGNS) / np.sqrt(6)
    amplitude = float(np.hypot(q2, q3))
    return {
        "Q_nm": round(amplitude, 8),
        "theta_deg": round(float(np.degrees(np.arctan2(q2, q3))), 4) if amplitude > 1e-6 else None,
    }


def require_chairs(lipid, rings):
    """Guard initialization only. This is not a population estimate."""
    if tuple(v.get("ring") for v in rings) != RINGS[lipid]:
        raise ValueError(f"Incomplete {lipid} ring evidence")
    for v in rings:
        if (
            v.get("torsion_signs") != "reference"
            or v.get("substituents_match") is not True
            or v.get("theta_deg") is None
            or v["theta_deg"] >= 45
        ):
            raise ValueError(f"{lipid} ring {v['ring']} is not a verified 4C1 initialization chair")


def measure_rings(lipid, names, coordinates):
    """Measure whole, unwrapped molecules in nm. Never repair or reject a ring."""
    if lipid not in RINGS:
        return []
    lookup = {str(atom).strip(): i for i, atom in enumerate(names)}
    xyz = np.asarray(coordinates, dtype=float)
    rings = []
    for tag in RINGS[lipid]:
        record = {"ring": tag, "ccd": _CCD[tag], "torsion_signs": "unresolved"}
        rings.append(record)
        atoms = [name + tag for name in _ORDER]
        substituents = [
            "O1G" if tag == "G" else "O6G",
            *[n + tag for n in ("O2", "O3", "O4", "C6")],
        ]
        if len(lookup) != len(names) or not set(atoms).issubset(lookup):
            continue
        p = xyz[[lookup[name] for name in atoms]]
        edges = np.roll(p, -1, axis=0) - p
        axis = np.roll(edges, -1, axis=0)
        normals = np.cross(edges, axis)
        if not np.isfinite(p).all() or not np.all(np.linalg.norm(normals, axis=1) > 0):
            continue
        record.update(_puckering(p))
        following = np.roll(normals, -1, axis=0)
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        sine = np.sum(np.cross(normals, following) * axis, axis=1)
        cosine = np.sum(normals * following, axis=1)
        angles = np.degrees(np.arctan2(sine, cosine))
        signs = np.sign(sine)
        if np.array_equal(signs, _SIGNS):
            record["torsion_signs"] = "reference"
        elif np.array_equal(signs, -_SIGNS):
            record["torsion_signs"] = "opposite"
        elif np.all(signs):
            record["torsion_signs"] = "mixed"
        record.update(
            torsions_deg=angles.round(4).tolist(),
            torsion_rms_deg=round(float(np.sqrt(np.mean(angles**2))), 4),
            height_l2_nm=round(float(np.linalg.svd(p - p.mean(axis=0), compute_uv=False)[-1]), 8),
        )
        if set(substituents).issubset(lookup):
            external = xyz[[lookup[name] for name in substituents]] - p[1:]
            faces = np.sign(np.sum(-normals[:5] * external, axis=1))
            record["substituent_signs"] = faces.astype(int).tolist()
            record["substituents_match"] = record["substituent_signs"] == _FACES[tag]
    return rings


def source_record(metadata, item):
    """Retain the physical replica, time and molecule behind a reused file."""
    result = {
        key: item[key]
        for key in ("file", "replica", "time_ps", "leaflet", "molecule_index")
        if key in item
    }
    result["parameter_family"] = metadata.get("parameter_family")
    replica = next(
        (r for r in metadata.get("replica_records", []) if r.get("replica") == item.get("replica")),
        metadata,
    )
    proof = replica.get("reused_from") or metadata.get("reused_from")
    if proof:
        result["reused_from"] = proof["source_metadata"]["parameter_family"]
        result["source_metadata_sha256"] = proof.get("source_metadata_sha256")
    return result


def final_diagnostics(system, start, upper, lower):
    """Remeasure the retained molecules after packing and before solvation."""
    reports, warnings = [], []
    system.metadata.pop("galactose_sources", None)
    system.metadata.pop("galactose_ring_diagnostics", None)
    if not any(leaf.metadata.get("galactose_sources") for leaf in (upper, lower)):
        return warnings
    s = system.structure
    for side, layer in (("upper", upper), ("lower", lower)):
        sources = layer.metadata.get("galactose_sources", [])
        for i, size in enumerate(layer.metadata["lipid_sizes"]):
            block = slice(start, start + size)
            start += size
            if not sources or sources[i] is None:
                continue
            lipid = s.resnames[block.start]
            rings = measure_rings(lipid, s.atom_names[block], s.coordinates[block])
            reports.append(
                {
                    "lipid": lipid,
                    "leaflet": side,
                    "leaflet_index": i + 1,
                    "resid": int(s.resids[block.start]),
                    **sources[i],
                    "rings": rings,
                }
            )
    from gmxbuilder.modules.membrane.galactose_sampling import (
        LEGACY,
        POLICY,
        legacy_replay,
        verify_replay,
    )

    verify_replay(reports)
    if not reports:
        return warnings
    if not legacy_replay():
        for report in reports:
            require_chairs(report["lipid"], report["rings"])
    system.metadata["galactose_ring_diagnostics"] = {
        "sampling_policy": LEGACY if legacy_replay() else POLICY,
        "ring_order": list(_ORDER),
        "reference_torsion_signs": _SIGNS.tolist(),
        "reference_substituent_signs": _FACES,
        "molecules": reports,
    }
    for lipid in RINGS:
        selected = [r for r in reports if r["lipid"] == lipid]
        flagged = [
            (r, ring)
            for r in selected
            for ring in r["rings"]
            if ring["torsion_signs"] != "reference" or not ring.get("substituents_match")
        ]
        if not flagged:
            continue
        example, ring = flagged[0]
        total = sum(len(r["rings"]) for r in selected)
        opposite = sum(r["torsion_signs"] == "opposite" for _, r in flagged)
        warnings.append(
            {
                "code": "galactose_ring_geometry",
                "severity": "warning",
                "blocking": False,
                "resolution": "atomistic",
                "affected_leaflets": sorted({r["leaflet"] for r, _ in flagged}),
                "message": (
                    f"{lipid} has {len(flagged)}/{total} galactose rings with differing or "
                    "unresolved CCD torsion or substituent signs. All six torsion signs "
                    f"are reversed in {opposite}. "
                    f"Review the {example['leaflet']} leaflet, lipid {example['leaflet_index']}, "
                    f"ring {ring['ring']} ({ring['ccd']}) and the detailed ring report. "
                    "Torsion reversal alone does not establish inverted stereochemistry."
                ),
                "evidence_refs": [f"https://www.rcsb.org/ligand/{_CCD[t]}" for t in RINGS[lipid]],
            }
        )
    return warnings


def validate_export(system, gro_path):
    """Check the actual rounded coordinates, including restored checkpoints."""
    from gmxbuilder.modules.membrane.galactose_sampling import POLICY, legacy_replay

    diagnostics = system.metadata.get("galactose_ring_diagnostics")
    if legacy_replay():
        return
    if not isinstance(diagnostics, dict) or not diagnostics.get("molecules"):
        if (system.metadata.get("lipid_ff") or system.metadata.get("force_field")) in {
            "charmm36",
            "charmm36m",
        }:
            from gmxbuilder.core.enums import ComponentKind

            for component in system.components:
                if component.kind == ComponentKind.MEMBRANE and any(
                    system.structure.resnames[i] in RINGS for i in component.atom_indices
                ):
                    raise ValueError("Missing galactolipid source evidence. Rebuild the membrane.")
        return
    if diagnostics.get("sampling_policy") != POLICY:
        raise ValueError("Legacy galactolipid checkpoint. Rebuild or replay the original manifest.")
    from gmxbuilder.geometry.molecular_identity import whole_molecule
    from gmxbuilder.io.gro import GROReader
    from gmxbuilder.modules.membrane.lipid_graph import ordered_graph
    from gmxbuilder.modules.membrane.lipids import LipidRegistry

    s = GROReader().read(gro_path)
    ff = system.metadata["force_field"]
    lff = system.metadata.get("lipid_ff") or ff
    # GRO wraps residue numbers. Use the actual membrane partition so a
    # protein or a second residue with the same number cannot alias a lipid.
    from gmxbuilder.core.enums import ComponentKind

    blocks = []
    for component in system.components:
        if component.kind != ComponentKind.MEMBRANE:
            continue
        offset = 0
        for size in component.metadata["lipid_sizes"]:
            block = component.atom_indices[offset : offset + size]
            offset += size
            if s.resnames[block[0]] in RINGS:
                blocks.append(block)
    if len(blocks) != len(diagnostics["molecules"]):
        raise ValueError("Galactolipid count changed before export")
    for record, block in zip(diagnostics["molecules"], blocks, strict=True):
        lipid = record["lipid"]
        if s.resnames[block[0]] != lipid:
            raise ValueError(f"Missing {lipid} during final coordinate validation")
        names = tuple(s.atom_names[i] for i in block)
        _, bonds = ordered_graph(lipid, ff, lff, LipidRegistry.get(lipid).smiles, names)
        xyz = whole_molecule(s.coordinates[block], bonds, s.box_vectors)
        rings = measure_rings(lipid, names, xyz)
        require_chairs(lipid, rings)
        record["exported_rings"] = rings
