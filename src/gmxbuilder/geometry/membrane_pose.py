"""Rigid membrane placement from explicit backbone spans, shared by AA and CG.

All distances are in nm. The experimental search is deterministic. A preview
receipt binds the displayed optimum to the original coordinates and selection.
Check recomputes the optimum and never accepts client-supplied coordinates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.hydrophobicity import WW_INTERFACE
from gmxbuilder.geometry.transforms import rotation_matrix_from_axis_angle
from gmxbuilder.io.residue_identity import source_residue

# The named topology convention assigns extracellular water to +Z.
TOPOLOGY_ROLES = {
    "extra_to_cyto": "down",
    "cyto_to_extra": "up",
    "extracellular": "upper",
    "cytosolic": "lower",
}
SPANS = {"span", "up", "down", "extra_to_cyto", "cyto_to_extra"}
ROLES = SPANS | set(TOPOLOGY_ROLES) | {"upper", "lower", "outside", "interface"}
GUIDE_KEYS = {"tm_segments", "optimization_id", "reference_id"}
MAX_SEGMENTS = 64


def reference_id(system, half: float, cg: bool) -> str:
    s = system.structure
    h = hashlib.sha256(b"membrane-pose-v1")
    h.update(np.asarray(s.coordinates, dtype="<f8").tobytes())
    h.update(
        json.dumps(
            [
                cg,
                half,
                list(s.chain_ids),
                list(map(int, s.resids)),
                list(s.resnames),
                list(s.atom_names),
                [
                    list(map(int, c.atom_indices))
                    for c in system.component_by_kind(ComponentKind.PROTEIN)
                ],
            ],
            separators=(",", ":"),
        ).encode()
    )
    return h.hexdigest()


def validate_guidance(config, *, preview=False):
    method = config.get("method")
    if method != "tm_guided":
        if {"tm_segments", "optimization_id"} & config.keys() or (
            "reference_id" in config and method != "manual"
        ):
            raise ModuleConfigError("TM guidance requires the TM-guided method")
        return
    if not preview and (not config.get("optimization_id") or not config.get("reference_id")):
        raise ModuleConfigError("Click Optimize before checking TM-guided orientation.")
    segments = config.get("tm_segments")
    if not isinstance(segments, list) or not 1 <= len(segments) <= MAX_SEGMENTS:
        raise ModuleConfigError(f"Specify between 1 and {MAX_SEGMENTS} residue ranges.")
    for row in segments:
        if (
            not isinstance(row, dict)
            or set(row) != {"chain", "start", "end", "role"}
            or not isinstance(row["chain"], str)
            or len(row["chain"]) > 64
            or not isinstance(row["role"], str)
            or row["role"] not in ROLES
            or any(type(row[key]) is not int for key in ("start", "end"))
        ):
            raise ModuleConfigError(
                "Use a processed chain, integer endpoints and a valid range role."
            )
    if not any(r["role"] in SPANS for r in segments):
        raise ModuleConfigError("Add at least one transmembrane span.")


def check_reference(system, config, half, cg):
    current = reference_id(system, half, cg)
    if "reference_id" in config and config["reference_id"] != current:
        raise ModuleConfigError("The structure or membrane thickness changed. Reload the preview.")
    return current


def landmarks(system, cg: bool):
    """Use only protein CA/BB sites, in polymer order, with processed identifiers."""
    s = system.structure
    selected = [c.atom_indices for c in system.component_by_kind(ComponentKind.PROTEIN)]
    if not selected:
        return []
    mapping = system.metadata.get("input_reconstruction") or s.source_info.get(
        "input_reconstruction", {}
    )
    records = mapping.get("residue_mapping") or s.source_info.get("residue_mapping", [])
    source = {(r["chain"], int(r["resid"])): r for r in records}
    rows = []
    for i in np.unique(np.concatenate(selected)).astype(int):
        if s.atom_names[i].strip().upper() != ("BB" if cg else "CA"):
            continue
        chain = str(s.chain_ids[i]) if len(s.chain_ids) else ""
        number = int(s.resids[i])
        name = str(s.resnames[i]).strip().upper()
        r = source.get((chain, number))
        label = ""
        if not cg and len(s.source_ids) > i and s.source_ids[i] and len(s.chain_ids):
            identity = source_residue(s, i)
            label = f"{identity['chain']}:{identity['resid']}{identity['insertion_code']}"
        elif r and r.get("resname", name) == name:
            code = r.get("insertion_code") or ""
            if code in (".", "?"):
                code = ""
            label = f"{r.get('author_chain', chain)}:{r.get('author_resid', number)}{code}"
        rows.append(dict(chain=chain, number=number, name=name, source=label, index=int(i)))
    return rows


@dataclass
class Selection:
    spans: list
    limits: list
    non_tm: np.ndarray


def depth_grid(z: np.ndarray, half: float, count: int) -> np.ndarray:
    """Centre the translation scan on the projected protein, not the file origin."""
    low, high = -float(z.max()), -float(z.min())
    middle = (low + high) / 2
    extent = (high - low) / 2
    # Keep the short-protein search margin for peripheral placement, but
    # require the protein and slab to overlap even for a very thin peptide.
    radius = min(max(extent, half * 1.5), extent + half)
    offsets = middle + np.linspace(-radius, radius, count)
    # A gap between separate chains can also contain an entirely empty slab.
    ordered = np.sort(z)
    first = np.searchsorted(ordered, -offsets - half, side="left")
    last = np.searchsorted(ordered, -offsets + half, side="right")
    valid = offsets[first < last]
    if len(valid):
        return valid
    # A coarse grid can miss every component of a very extended assembly.
    return -ordered[np.linspace(0, len(ordered) - 1, count, dtype=int)]


def backbone_runs(xyz, chains, *, cg):
    """Split ordered CA or BB rows at chain changes and geometric discontinuities."""
    if not len(xyz):
        return []
    gaps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    labels = np.asarray(chains)
    split = (labels[1:] != labels[:-1]) | (gaps > (0.65 if cg else 0.50)) | (gaps < 0.1)
    return np.split(np.arange(len(xyz)), np.flatnonzero(split) + 1)


def _select(rows, xyz, segments, cg):
    by_key = {}
    for i, r in enumerate(rows):
        key = (r["chain"], r["number"])
        if key in by_key:
            raise ModuleConfigError(
                f"Ambiguous backbone site {key[0]}:{key[1]}. Use unique processed numbering."
            )
        by_key[key] = i
    used = np.zeros(len(rows), dtype=bool)
    spans, limits = [], []
    non_tm = np.ones(len(rows), dtype=bool)
    for r in segments:
        chain = r["chain"]
        label = f"{chain}:{r['start']}–{r['end']}"
        first, last = (by_key.get((chain, r[k])) for k in ("start", "end"))
        if first is None or last is None or first > last:
            raise ModuleConfigError(
                f"Unknown or reversed range {label}. Use processed backbone numbers."
            )
        ids = np.arange(first, last + 1)
        if any(rows[i]["chain"] != chain for i in ids) or np.any(used[ids]):
            raise ModuleConfigError(f"Overlapping or cross-chain range {label}.")
        if len(backbone_runs(xyz[ids], [chain] * len(ids), cg=cg)) != 1:
            raise ModuleConfigError(
                f"Backbone discontinuity within {label}. Select a continuous segment."
            )
        used[ids] = True
        role = TOPOLOGY_ROLES.get(r["role"], r["role"])
        if role in SPANS:
            if len(ids) < 3:
                raise ModuleConfigError(
                    f"{label} needs at least three backbone sites to span a membrane."
                )
            spans.append((ids, role, label))
            non_tm[ids] = False
        elif role == "interface":
            non_tm[ids] = False
        else:
            limits.append((ids, role, label))
    return Selection(spans, limits, non_tm)


def _directions(chords):
    # Both signs matter for explicitly assigned leaflet topology.
    _, _, basis = np.linalg.svd(chords, full_matrices=False)
    i = np.arange(384)
    z = 1 - 2 * (i + 0.5) / len(i)
    radius = np.sqrt(1 - z * z)
    azimuth = i * (np.pi * (3 - np.sqrt(5)))
    sphere = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    return np.vstack([basis[0], -basis[0], chords, -chords, sphere])


def _search(xyz, energies, selection, half):
    """Bound feasible insertion depths per normal, then refine the best local pose."""
    spans = selection.spans
    chords = np.array([xyz[ids[-1]] - xyz[ids[0]] for ids, _, _ in spans])
    lengths = np.linalg.norm(chords, axis=1)
    for length, (_, _, label) in zip(lengths, spans, strict=True):
        if length < 2 * half - 1e-8:
            raise ModuleConfigError(
                f"{label} spans at most {length:.2f} nm. "
                f"Choose endpoints on opposite sides of the {2 * half:.2f} nm core."
            )
    normals = _directions(chords / lengths[:, None])
    best = None
    # Linear projection gives exact bounds for both span endpoints and hard
    # water-side selections. Never trade a required crossing for a better score.
    for angle in (None, 8.0, 2.0, 0.5):
        if angle is not None:
            if best is None:
                break
            n = best[1]
            u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            grid = np.linspace(-1, 1, 7) * np.tan(np.radians(angle))
            normals = np.array([n + a * u + b * v for a in grid for b in grid])
            normals /= np.linalg.norm(normals, axis=1)[:, None]
        for normal in normals:
            z = xyz @ normal
            lo, hi = -np.inf, np.inf
            mids = []
            for ids, role, _ in spans:
                a, b = z[ids[0]], z[ids[-1]]
                if (role == "up" and a > b) or (role == "down" and a < b):
                    lo = np.inf
                    break
                lo = max(lo, half - max(a, b))
                hi = min(hi, -half - min(a, b))
                if hi < lo - 1e-9:
                    break
                mids.append((a + b) / 2)
            if len(mids) != len(spans) or hi < lo - 1e-9:
                continue
            intervals = [(lo, max(hi, lo))]
            for ids, role, _ in selection.limits:
                below = -half - z[ids].max()
                above = half - z[ids].min()
                allowed = []
                for left, right in intervals:
                    if role != "upper" and left <= below:
                        allowed.append((left, min(right, below)))
                    if role != "lower" and right >= above:
                        allowed.append((max(left, above), right))
                intervals = allowed
                if not intervals:
                    break
            for left, right in intervals:
                # Include the balanced midplane even for a very narrow interval.
                offsets = np.append(
                    np.linspace(left, right, 11), np.clip(-np.mean(mids), left, right)
                )
                depth = np.abs(z[:, None] + offsets)
                core = 1 / (1 + np.exp(np.clip((depth - half) / 0.25, -40, 40)))
                transfer = energies @ core / len(z)
                burial = np.maximum(0, 1 - depth[selection.non_tm] / half)
                score = transfer + 4 * (burial**2).sum(axis=0) / max(1, len(burial))
                for mid, (ids, _, _) in zip(mids, spans, strict=True):
                    # Normalize each segment independently so a long tail or
                    # loop cannot outweigh the specified crossing geometry.
                    spill = np.maximum(0, depth[ids] - half) / half
                    score += (2 * ((mid + offsets) / half) ** 2 + np.mean(spill**2, axis=0)) / len(
                        spans
                    )
                j = int(np.argmin(score))
                if best is None or score[j] < best[0]:
                    best = (float(score[j]), normal.copy(), float(offsets[j]))
    if best is None:
        labels = ", ".join(label for _, _, label in spans + selection.limits)
        raise ModuleConfigError(
            f"No rigid pose found for {labels}. Check span endpoints, "
            "directions and required water sides. No coordinates changed."
        )
    return best


def apply_guidance(system, config, half, *, cg, preview=False):
    validate_guidance(config, preview=preview)
    reference = check_reference(system, config, half, cg)
    rows = landmarks(system, cg)
    if not rows:
        raise ModuleConfigError("TM guidance requires a protein backbone.")
    s = system.structure
    xyz = s.coordinates[[r["index"] for r in rows]]
    if not np.isfinite(xyz).all():
        raise ModuleConfigError("Non-finite protein coordinates.")
    selection = _select(rows, xyz, config["tm_segments"], cg)
    center = xyz.mean(axis=0)
    energy = np.array([WW_INTERFACE.get(r["name"], 0.0) for r in rows])
    score, normal, offset = _search(xyz - center, energy, selection, half)
    axis = np.cross(normal, [0.0, 0.0, 1.0])
    norm = np.linalg.norm(axis)
    rotation = rotation_matrix_from_axis_angle(
        axis / norm if norm > 1e-14 else np.array([1.0, 0.0, 0.0]), np.arctan2(norm, normal[2])
    )
    # One proper rotation and translation for every atom, including ligands.
    oriented = (s.coordinates - center) @ rotation.T
    oriented[:, 2] += offset
    depth = oriented[[r["index"] for r in rows], 2]
    if not np.allclose(depth, (xyz - center) @ normal + offset, atol=1e-8, rtol=0):
        raise ModuleConfigError("Invalid rigid transformation. Review the selected ranges.")
    receipt = hashlib.sha256(
        json.dumps(
            [reference, config["tm_segments"], np.round(normal, 8).tolist(), round(offset, 8)],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    if not preview and config.get("optimization_id") != receipt:
        raise ModuleConfigError("Pose or selection changed. Click Optimize again before Check.")
    # Count additional non-TM side chains reaching the core independently
    # of backbone burial. These are depth contacts, not packing clashes.
    exposed = {
        (r["chain"], r["number"]): i
        for i, r in enumerate(rows)
        if selection.non_tm[i] and abs(depth[i]) >= half
    }
    backbone = {"BB"} if cg else {"CA", "C", "N", "O", "OXT", "OT1", "OT2"}
    contacts = set()
    for component in system.component_by_kind(ComponentKind.PROTEIN):
        for i in component.atom_indices:
            if abs(oriented[i, 2]) >= half or s.atom_names[i].strip().upper() in backbone:
                continue
            if not cg and len(s.elements) and s.elements[i].upper() in ("H", "D"):
                continue
            key = (str(s.chain_ids[i]) if len(s.chain_ids) else "", int(s.resids[i]))
            if key in exposed:
                contacts.add(exposed[key])
    report = {
        "optimization_id": receipt,
        "reference_id": reference,
        "half_thickness_nm": half,
        "normal": normal.tolist(),
        "z_offset_nm": offset,
        "score": score,
        "spans": [],
        "span_sites": [int(i) for ids, _, _ in selection.spans for i in ids],
        "sidechain_contacts": sorted(contacts),
        "non_tm_sites": np.flatnonzero(selection.non_tm).tolist(),
        "buried": [int(i) for i in np.flatnonzero(selection.non_tm & (abs(depth) < half))],
    }
    for ids, role, label in selection.spans:
        a, b = depth[ids[0]], depth[ids[-1]]
        if (
            min(a, b) > -half + 1e-8
            or max(a, b) < half - 1e-8
            or (role == "up" and a > b)
            or (role == "down" and a < b)
        ):
            raise ModuleConfigError(f"Required topology failed at {label}.")
        report["spans"].append({"label": label, "start_nm": float(a), "end_nm": float(b)})
    s.coordinates = oriented
    system.metadata["tm_guidance"] = report
    return report


def protein_vertices(system):
    """Extreme protein coordinates for exact depth projections during local drags."""
    from scipy.spatial import ConvexHull, QhullError

    groups = [c.atom_indices for c in system.component_by_kind(ComponentKind.PROTEIN)]
    if not groups:
        return []
    xyz = system.structure.coordinates[np.concatenate(groups).astype(int)]
    # Every linear projection has its extrema on the convex hull. Degenerate
    # inputs (e.g. one straight CG chain) need no artificial perturbation.
    if len(xyz) > 4:
        try:
            xyz = xyz[ConvexHull(xyz).vertices]
        except QhullError:
            pass
    return xyz.tolist()


def adjust_pose(system, tilt: float, phi: float, z_offset: float, half: float):
    """Tilt about the full model centroid and validate the shift against the tilted protein."""
    structure = system.structure
    if tilt > 1e-12:
        azimuth = np.radians(phi)
        axis = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
        structure.rotate(rotation_matrix_from_axis_angle(axis, np.radians(tilt)))
    # Preserve the historical interval. Expand each end independently so even
    # a displaced protein can cross both interfaces. Never trust browser bounds.
    if abs(z_offset) > 10.0:
        groups = [c.atom_indices for c in system.component_by_kind(ComponentKind.PROTEIN)]
        z = structure.coordinates[np.concatenate(groups).astype(int), 2]
        low = min(-10.0, np.floor((-z.max() - half) * 100 + 1e-9) / 100)
        high = max(10.0, np.ceil((-z.min() + half) * 100 - 1e-9) / 100)
        if not low - 1e-9 <= z_offset <= high + 1e-9:
            raise ModuleConfigError(
                f"Z-offset must be between {low:.2f} and {high:.2f} nm for this pose"
            )
    structure.translate(np.array([0.0, 0.0, z_offset]))
