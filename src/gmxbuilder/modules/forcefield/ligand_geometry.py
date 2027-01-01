"""Pose-preserving ligand assembly. Coordinates and bond distances are in nm."""

from __future__ import annotations

import numpy as np

from gmxbuilder.core.exceptions import ModuleConfigError


def topology_bonds(path):
    section = ""
    bonds = {}
    for raw in path.read_text().splitlines():
        line = raw.partition(";")[0].strip()
        if line.startswith("["):
            section = line.strip("[] ").lower()
        elif line and section == "bonds" and not line.startswith("#"):
            fields = line.split()
            pair = tuple(sorted((int(fields[0]) - 1, int(fields[1]) - 1)))
            bonds[pair] = float(fields[3]) if len(fields) >= 5 else None
    return bonds


def validate_hydrogens(name, elements, xyz, bonds):
    """Catch broken X-H bonds and severe intramolecular overlaps before export."""
    if not np.isfinite(xyz).all():
        raise ModuleConfigError(f"Non-finite coordinates for ligand {name}")
    parents = {}
    for (i, j), length in bonds.items():
        if i < 0 or j >= len(elements) or i == j:
            raise ModuleConfigError(f"Invalid bond index for ligand {name}")
        if elements[i] == "H":
            i, j = j, i
        if elements[j] != "H":
            continue
        if j in parents or elements[i] == "H":
            raise ModuleConfigError(f"Ambiguous hydrogen parent for {name} atom {j + 1}")
        parents[j] = i
        distance = np.linalg.norm(xyz[i] - xyz[j])
        # Allow crystallographic and rounded coordinates, but never a detached H.
        if not 0.065 <= distance <= 0.18 or (
            length is not None and (not np.isfinite(length) or abs(distance - length) > 0.03)
        ):
            raise ModuleConfigError(
                f"Invalid X-H bond length for {name} atoms {i + 1}, {j + 1} ({distance:.4f} nm)"
            )
    for j, symbol in enumerate(elements):
        if symbol != "H":
            continue
        if j not in parents:
            raise ModuleConfigError(f"Missing hydrogen parent for {name} atom {j + 1}")
        distances = np.linalg.norm(xyz - xyz[j], axis=1)
        distances[[j, parents[j]]] = np.inf
        if np.min(distances) < 0.07:
            raise ModuleConfigError(f"Hydrogen overlap within {name} at atom {j + 1}")
    return parents


def _rotation(source, target):
    u, _, vt = np.linalg.svd(source.T @ target)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def _local_axes(center, adjacent, second):
    x = adjacent - center
    x /= np.linalg.norm(x)
    z = np.cross(x, second - adjacent)
    if np.linalg.norm(z) < 1e-7:
        return None
    z /= np.linalg.norm(z)
    return np.array([x, np.cross(z, x), z])


def external_pose(template, heavy_indices, target):
    """Transfer H vectors in the parent's local frame, preserving STR atom order."""
    source = template.coordinates
    bonds = topology_bonds(template.itp_path)
    parents = validate_hydrogens(template.name, template.elements, source, bonds)
    xyz = source.copy()
    xyz[heavy_indices] = target
    graph = {i: [] for i in heavy_indices}
    for i, j in bonds:
        if i in graph and j in graph:
            graph[i].append(j)
            graph[j].append(i)
    for p in sorted(set(parents.values())):
        neighbors = sorted(graph[p])
        rotation = np.eye(3)
        if neighbors:
            a, b = (coords[neighbors] - coords[p] for coords in (source, xyz))
            rotation = _rotation(
                a / np.linalg.norm(a, axis=1)[:, None], b / np.linalg.norm(b, axis=1)[:, None]
            )
        # For terminal groups, use a second-shell direction to retain torsion
        # around the single attachment bond without moving its axis.
        if len(neighbors) == 1:
            n = neighbors[0]
            for k in sorted(set(graph[n]) - {p}):
                first, second = (_local_axes(c[p], c[n], c[k]) for c in (source, xyz))
                if first is not None and second is not None:
                    rotation = first.T @ second
                    break
        for h, parent in parents.items():
            if parent == p:
                xyz[h] = xyz[p] + (source[h] - source[p]) @ rotation
    validate_hydrogens(template.name, template.elements, xyz, bonds)
    return xyz
