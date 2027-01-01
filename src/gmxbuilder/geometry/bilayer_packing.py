"""Periodic, geometry-preserving lipid packing around an immobile solute."""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.geometry.overlap import _DEFAULT_VDW_RADII
from gmxbuilder.geometry.periodic import wrap_periodic_coordinates

_SCREEN = 0.68
_TARGET = 0.84
_SKIN = 0.09
_GRO_GUARD = 0.002


@lru_cache(maxsize=512)
def _fragments(name, names, force_field, lipid_ff, smiles):
    """Cut only unambiguous, freely rotatable single bonds of the actual lipid."""
    from rdkit import Chem
    from rdkit.Chem import Lipinski

    from gmxbuilder.geometry.molecular_identity import reference_mappings
    from gmxbuilder.modules.membrane.lipid_graph import ordered_graph

    elements, bonds = ordered_graph(name, force_field, lipid_ff, smiles, names)
    ref = Chem.MolFromSmiles(smiles)
    rotors = ref.GetSubstructMatches(Lipinski.RotatableBondSmarts)
    # Exclude amides and other conjugated bonds as well as ring/double bonds.
    rotors = [(a, b) for a, b in rotors if not ref.GetBondBetweenAtoms(a, b).GetIsConjugated()]
    cuts = set.intersection(
        *[
            {tuple(sorted((mapping[a], mapping[b]))) for a, b in rotors}
            for mapping in reference_mappings(smiles, elements, bonds)
        ]
    )
    adjacency = [[] for _ in names]
    for a, b in bonds:
        if tuple(sorted((a, b))) not in cuts:
            adjacency[a].append(b)
            adjacency[b].append(a)
    groups = np.full(len(names), -1, dtype=int)
    ngroups = 0
    for first in range(len(names)):
        if groups[first] >= 0:
            continue
        stack = [first]
        groups[first] = ngroups
        while stack:
            for j in adjacency[stack.pop()]:
                if groups[j] < 0:
                    groups[j] = ngroups
                    stack.append(j)
        ngroups += 1
    links = [[] for _ in range(ngroups)]
    for a, b in sorted(cuts):
        links[groups[a]].append((groups[b], a, b))
        links[groups[b]].append((groups[a], b, a))
    if len(cuts) != ngroups - 1:
        raise ValueError("Lipid graph does not form a connected fragment tree")
    return groups, links


class _LipidKinematics:
    """Forward rigid fragment transforms and their analytical torque gradients."""

    def __init__(self, xyz, sizes, layouts, preserve_orientation=frozenset()):
        self.owner = np.repeat(np.arange(len(sizes)), sizes)
        self.offset = np.r_[0, np.cumsum(sizes)[:-1]]
        self.centre = np.add.reduceat(xyz, self.offset, axis=0) / sizes[:, None]
        self.local = xyz - self.centre[self.owner]
        self.group = np.empty(len(xyz), dtype=int)
        parents, owners, depths, axes, origins, limits = [], [], [], [], [], []
        for i, (start, size) in enumerate(zip(self.offset, sizes)):
            base = len(parents)
            for k, axis in enumerate(np.eye(3)[[2, 0, 1]]):
                parents.append(base + k - 1 if k else -1)
                depths.append(k)
                axes.append(axis)
                origins.append(np.zeros(3))
                owners.append(i)
                tilt_bounds = (0.0, 0.0) if i in preserve_orientation else (-0.55, 0.55)
                limits.append((None, None) if not k else tilt_bounds)
            section = slice(start, start + size)
            if layouts is None or i in preserve_orientation:
                self.group[section] = base + 2
                continue
            groups, links, anchor = layouts[i]
            pending = [(groups[anchor], -1, base + 2)]
            mapped = np.empty(len(links), dtype=int)
            while pending:
                g, previous, j = pending.pop()
                mapped[g] = j
                for child, a, b in links[g]:
                    if child == previous:
                        continue
                    v = self.local[start + b] - self.local[start + a]
                    length = np.linalg.norm(v)
                    if length < 1e-6:
                        raise ModuleConfigError("A lipid torsion has a zero-length covalent bond")
                    pending.append((child, g, len(parents)))
                    parents.append(j)
                    owners.append(i)
                    depths.append(depths[j] + 1)
                    axes.append(v / length)
                    origins.append(self.local[start + a])
                    limits.append((None, None))
            self.group[section] = mapped[groups]
        self.parent = np.array(parents)
        self.owner_group = np.array(owners)
        self.axis = np.array(axes)
        self.pivot = np.array(origins)
        self.levels = [np.flatnonzero(np.asarray(depths) == d) for d in range(max(depths) + 1)]
        self.bounds = [(None, None), (None, None), (-0.20, 0.20)] * len(sizes) + limits
        self.split = 3 * len(sizes)

    def forward(self, q):
        translation = q[: self.split].reshape(-1, 3)
        rotation = Rotation.from_rotvec(self.axis * q[self.split :, None]).as_matrix()
        vector = self.pivot - np.einsum("nij,nj->ni", rotation, self.pivot)
        axis = self.axis.copy()
        pivot = self.pivot.copy()
        for ids in self.levels[1:]:
            p = self.parent[ids]
            axis[ids] = np.einsum("nij,nj->ni", rotation[p], self.axis[ids])
            pivot[ids] = np.einsum("nij,nj->ni", rotation[p], self.pivot[ids]) + vector[p]
            vector[ids] = np.einsum("nij,nj->ni", rotation[p], vector[ids]) + vector[p]
            rotation[ids] = rotation[p] @ rotation[ids]
        local = np.einsum("nij,nj->ni", rotation[self.group], self.local) + vector[self.group]
        return local + (self.centre + translation)[self.owner], (axis, pivot, local)

    def gradient(self, state, atom_grad):
        axis, pivot, local = state
        torque = np.cross(local, atom_grad)
        force = np.column_stack(
            [
                np.bincount(self.group, weights=col, minlength=len(axis))
                for col in np.column_stack((atom_grad, torque)).T
            ]
        )
        for ids in reversed(self.levels[1:]):
            np.add.at(force, self.parent[ids], force[ids])
        angular = np.einsum("ij,ij->i", axis, force[:, 3:] - np.cross(pivot, force[:, :3]))
        return np.r_[force[self.levels[0], :3].ravel(), angular]


class _Contacts:
    def __init__(self, lipid_coords, fixed, elements, fixed_elements, owners, groups, box_xy):
        self.n = len(lipid_coords)
        self.fixed = fixed
        self.rest = lipid_coords
        self.xy = np.broadcast_to(box_xy, (2,)).astype(float)
        self.owners = np.r_[owners, np.full(len(fixed), len(owners))]
        self.groups = np.r_[groups, np.full(len(fixed), max(groups) + 1)]
        self.radii = np.array(
            [
                _DEFAULT_VDW_RADII.get(str(e).upper(), 0.17)
                for e in np.concatenate((elements, fixed_elements))
            ]
        )
        self.search_radius = 2 * max(self.radii) * _TARGET + _SKIN
        self.reference = None

    def distances(self, coords):
        xyz = np.vstack((coords, self.fixed))
        if self.reference is None or np.max(np.abs(coords - self.reference)) > _SKIN / (
            2 * np.sqrt(3)
        ):
            wrapped = xyz.copy()
            wrapped[:, :2] = wrap_periodic_coordinates(wrapped[:, :2], self.xy)
            wrapped[:, 2] -= wrapped[:, 2].min()
            period = np.r_[self.xy, np.ptp(wrapped[:, 2]) + 2]
            pairs = cKDTree(wrapped, boxsize=period).query_pairs(
                self.search_radius, output_type="ndarray"
            )
            a, b = pairs.T
            movable = self.groups[a] != self.groups[b]
            a, b = a[movable], b[movable]
            radii = self.radii[a] + self.radii[b]
            hard, target = _SCREEN * radii + _GRO_GUARD, _TARGET * radii
            intra = self.owners[a] == self.owners[b]
            # Preserve close bonded neighbours within the original conformer.
            rest = np.linalg.norm(self.rest[a[intra]] - self.rest[b[intra]], axis=1)
            hard[intra] = np.minimum(hard[intra], rest - 0.003)
            target[intra] = np.minimum(target[intra], rest - 0.0001)
            delta = np.take(xyz, a, axis=0) - np.take(xyz, b, axis=0)
            delta[:, :2] -= self.xy * np.rint(delta[:, :2] / self.xy)
            keep = np.einsum("ij,ij->i", delta, delta) < (target + _SKIN) ** 2
            self.a, self.b = a[keep], b[keep]
            self.target, self.hard = target[keep], hard[keep]
            self.external = ~intra[keep]
            self.reference = coords.copy()
            delta = delta[keep]
        else:
            delta = np.take(xyz, self.a, axis=0) - np.take(xyz, self.b, axis=0)
            delta[:, :2] -= self.xy * np.rint(delta[:, :2] / self.xy)
        return delta, np.linalg.norm(delta, axis=1)

    def counts(self, coords):
        _, distance = self.distances(coords)
        bad = distance < self.hard
        return int(np.sum(bad & self.external)), int(np.sum(bad & ~self.external))

    def energy(self, coords, hard_weight):
        delta, distance = self.distances(coords)
        gap = self.target - distance
        use = gap > 0
        gap = gap[use]
        # In a crowded interface a small number of hard clashes can survive
        # optimization of the many soft contacts. Prioritize that residual.
        hard_gap = np.maximum(
            np.minimum(self.target[use], self.hard[use] + 0.012) - distance[use], 0.0
        )
        energy = 0.5 * (np.dot(gap, gap) + hard_weight * np.dot(hard_gap, hard_gap))
        gap = gap + hard_weight * hard_gap
        delta, distance = delta[use], distance[use]
        # Give coincident atoms a deterministic direction to separate.
        delta[distance < 1e-12, 0] = 1e-12
        grad = -(gap / np.maximum(distance, 1e-12))[:, None] * delta
        a, b = self.a[use], self.b[use]
        n = self.n + len(self.fixed)
        gradients = np.column_stack(
            [
                (np.bincount(a, weights=g, minlength=n) - np.bincount(b, weights=g, minlength=n))[
                    : self.n
                ]
                for g in grad.T
            ]
        )
        return energy, gradients


def refine_bilayer(
    lipids,
    elements,
    sizes,
    fixed,
    fixed_elements,
    box_xy,
    rng,
    *,
    names=None,
    residues=None,
    anchors=None,
    force_field=None,
    lipid_ff=None,
    upper_count=None,
):
    """Resolve steric contacts while keeping each assigned leaflet oriented outward.

    When leaflet membership is supplied, the first `upper_count` lipids form
    the upper leaflet and the remaining lipids form the lower leaflet.
    """
    sizes = np.asarray(sizes, dtype=int)
    if np.any(sizes <= 0) or sum(sizes) != len(lipids):
        raise ModuleConfigError("Membrane lipid partition metadata is inconsistent")
    if not len(sizes):
        return lipids.copy(), {"initial_contacts": 0, "remaining_contacts": 0}
    if upper_count is not None and (not 0 <= upper_count <= len(sizes) or names is None):
        raise ModuleConfigError(
            "Membrane orientation checking requires leaflet membership and atom names"
        )
    offsets = np.r_[0, np.cumsum(sizes)]
    preserve_orientation = set()
    evaluations = 0
    while True:
        coords, quality = _refine_contacts(
            lipids,
            elements,
            sizes,
            fixed,
            fixed_elements,
            box_xy,
            rng,
            names,
            residues,
            anchors,
            force_field,
            lipid_ff,
            preserve_orientation,
        )
        evaluations += quality["objective_evaluations"]
        quality["objective_evaluations"] = evaluations
        if upper_count is None:
            return coords, quality
        invalid = _misoriented_lipids(coords, offsets, names, upper_count)
        if not invalid:
            quality["orientation_repacked_lipids"] = len(preserve_orientation)
            return coords, quality
        if persistent := invalid & preserve_orientation:
            index = min(persistent)
            leaflet = "upper" if index < upper_count else "lower"
            number = index + 1 if index < upper_count else index - upper_count + 1
            raise ModuleConfigError(
                f"Cannot resolve orientation of {leaflet}-leaflet lipid {number} "
                "even with its input conformation and tilt preserved"
            )
        # Restart from the original conformers. Only the newly folded or reversed
        # molecules lose tilt and torsions; they can still translate and spin in
        # the membrane plane. Each retry protects at least one additional lipid.
        preserve_orientation.update(invalid)


def _misoriented_lipids(coords, offsets, names, upper_count):
    from gmxbuilder.modules.membrane.lipid_orientation import (
        MIN_INWARD_COSINE,
        MIN_INWARD_PROJECTION_NM,
        LipidOrientationError,
        infer_lipid_orientation,
        outward_orientation,
    )

    invalid = set()
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        try:
            profile = infer_lipid_orientation(coords[start:stop], names[start:stop])
        except LipidOrientationError:
            invalid.add(i)
            continue
        projection, cosine = outward_orientation(profile, upper=i < upper_count)
        if projection < MIN_INWARD_PROJECTION_NM or cosine < MIN_INWARD_COSINE:
            invalid.add(i)
    return invalid


def _refine_contacts(
    lipids,
    elements,
    sizes,
    fixed,
    fixed_elements,
    box_xy,
    rng,
    names,
    residues,
    anchors,
    force_field,
    lipid_ff,
    preserve_orientation,
):
    initial = None
    coords = lipids.copy()
    evaluations = 0
    for mode in ("rigid", "torsional"):
        layouts = None
        if mode == "torsional":
            if names is None:
                break
            from gmxbuilder.modules.membrane.lipids import LipidRegistry

            offsets = np.r_[0, np.cumsum(sizes)[:-1]]
            rigid_templates = set()
            layouts = []
            for index, (start, size) in enumerate(zip(offsets, sizes)):
                name = str(residues[start])
                labels = tuple(names[start : start + size])
                try:
                    smiles = LipidRegistry.get(name).smiles
                    groups, links = _fragments(name, labels, force_field, lipid_ff, smiles)
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    # Imported templates can lack an unambiguous reference mapping.
                    # Repack them as rigid bodies; never guess torsions from proximity.
                    if name not in rigid_templates:
                        logging.getLogger(__name__).info(
                            "Packing %s as a rigid template: %s", name, exc
                        )
                    rigid_templates.add(name)
                    groups, links = np.zeros(size, dtype=int), [[]]
                anchor = int(anchors[index]) if anchors is not None else 0
                layouts.append((groups, links, anchor))
        kin = _LipidKinematics(coords, sizes, layouts, preserve_orientation)
        contacts = _Contacts(coords, fixed, elements, fixed_elements, kin.owner, kin.group, box_xy)
        q = np.zeros(len(kin.bounds))
        ext, internal = contacts.counts(coords)
        if initial is None:
            initial = ext
        hard_weight = 0.0

        def objective(q):
            xyz, state = kin.forward(q)
            energy, atom_grad = contacts.energy(xyz, hard_weight)
            return energy, kin.gradient(state, atom_grad)

        best_q, best_count = q.copy(), ext + internal
        for attempt in range(1 if layouts is None else 7):
            if not ext and not internal:
                break
            if attempt:
                hard_weight = (4, 16, 64)[min(attempt - 1, 2)]
            if attempt >= 3:
                # Escape threaded tails or an obstructed surface pocket. Restart
                # only the offending molecules, keeping the best surrounding packing.
                q = best_q.copy()
                trial, _ = kin.forward(q)
                _, separation = contacts.distances(trial)
                bad = separation < contacts.hard
                atoms = np.r_[contacts.a[bad], contacts.b[bad]]
                offenders = np.unique(kin.owner[atoms[atoms < len(coords)]])
                root = kin.levels[0][offenders]
                q[kin.split + root] += rng.uniform(-np.pi, np.pi, len(root))
                q[: kin.split].reshape(-1, 3)[offenders, :2] += rng.normal(0, 0.12, (len(root), 2))
            result = minimize(
                objective,
                q,
                jac=True,
                method="L-BFGS-B",
                bounds=kin.bounds,
                options={
                    "maxiter": 120 if layouts is None else 180,
                    "ftol": 1e-12,
                    "gtol": 2e-6,
                    "maxcor": 8,
                },
            )
            q = result.x
            evaluations += result.nfev
            coords, _ = kin.forward(q)
            ext, internal = contacts.counts(coords)
            if ext + internal < best_count:
                best_count, best_q = ext + internal, q.copy()
            logging.getLogger(__name__).info(
                "%s packing pass %d: %d external and %d internal contacts",
                mode,
                attempt + 1,
                ext,
                internal,
            )
        if not ext and not internal:
            return coords, {
                "initial_contacts": initial,
                "remaining_contacts": ext,
                "new_internal_contacts": internal,
                "method": mode,
                "objective_evaluations": evaluations,
            }
        # Keep the best achieved geometry when a restarted search ended in a
        # worse basin. It seeds the flexible pass or describes an infeasible box.
        if best_count < ext + internal:
            coords, _ = kin.forward(best_q)
            ext, internal = contacts.counts(coords)
    raise ModuleConfigError(
        f"Membrane packing retained {ext} external and {internal} internal "
        "steric contacts after conformer optimization. Review the area and composition."
    )
