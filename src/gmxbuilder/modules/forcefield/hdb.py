"""Hydrogen Database (.hdb) parser — adds missing hydrogens to protein structures.

Uses the bundled CHARMM36 merged.hdb to reconstruct hydrogen positions
after the PDB cleaning step removed them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class HDBHydrogenAdder:
    """Add missing hydrogen atoms using .hdb rules."""

    def __init__(self, hdb_path: str | Path | None = None):
        self._rules: dict[str, list[dict]] = {}  # residue → [rule]
        if hdb_path:
            self.parse(hdb_path)

    def parse(self, path: str | Path) -> None:
        """Parse a GROMACS .hdb file.

        Format (CHARMM36 / GROMACS convention)::

            ALA          3
            1   1   HN   N    -C   CA
            1   5   HA   CA   N    C    CB
            3   4   HB   CB   CA   N

        The **header line** names the residue and the number of rules
        that follow (informational — we ignore it).  **Data lines**
        carry *nH* hydrogens to add, a *method* code, *nH* hydrogen
        names (a single base name is expanded with 1-based suffixes),
        then the control atom and its bonded neighbours for geometry.
        """
        path = Path(path)
        if not path.exists():
            return

        current_res = None
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith(";") or line.startswith("#"):
                    continue

                parts = line.split()
                if len(parts) < 2:
                    continue

                # ---- header line:  RESNAME  [n_rules  ...] ----------
                if not parts[0].lstrip("+-").isdigit() and len(parts[0]) <= 8:
                    current_res = parts[0].upper()
                    if current_res not in self._rules:
                        self._rules[current_res] = []
                    continue

                # ---- data line:  nH  method  H_names...  ctrl  bonded... -
                if current_res is None:
                    continue
                try:
                    n_h_line = int(parts[0])
                except ValueError:
                    continue

                if len(parts) < 3:
                    continue

                try:
                    method = int(parts[1])
                except ValueError:
                    continue

                # Consume hydrogen names — they always start with 'H'
                # (or digit-H for CHARMM convention, e.g. '1H', '2H').
                # Non-H atom names like CB/CA/N signal the end of H names.
                h_names: list[str] = []
                i = 2
                while i < len(parts):
                    name = parts[i]
                    is_h = name.upper().startswith("H") or (
                        len(name) >= 2 and name[0].isdigit() and name[1] == "H"
                    )
                    if not is_h:
                        break
                    h_names.append(name)
                    i += 1

                # Auto-expand: "HB" with nH=3 → HB1, HB2, HB3
                if n_h_line > len(h_names) and len(h_names) == 1:
                    base = h_names[0]
                    h_names = [f"{base}{j}" for j in range(1, n_h_line + 1)]

                if i >= len(parts):
                    continue  # no control atom — malformed line

                control_atom = parts[i]
                i += 1
                bonded_atoms = parts[i:] if i < len(parts) else []

                self._rules[current_res].append(
                    {
                        "control": control_atom,
                        "n_h": n_h_line,
                        "method": method,
                        "h_names": h_names,
                        "bonded_atoms": bonded_atoms,
                    }
                )

        from gmxbuilder.modules.forcefield.rtp_parser import apply_opls_residue_names

        apply_opls_residue_names(path, self._rules)

    def add_hydrogens(
        self,
        atom_names: list[str],
        atom_coords: np.ndarray,
        resnames: list[str],
        resids: list[int],
        chain_ids: list[str],
    ) -> tuple[list[str], np.ndarray, list[str], list[int], list[str]]:
        """Add missing hydrogen atoms and return all updated arrays.

        Returns (new_names, new_coords, new_resnames, new_resids, new_chains).
        """
        # Build per-residue index map
        residue_atoms: dict[tuple[str, str, int], list[int]] = {}
        for i, (rn, rid, chain) in enumerate(zip(resnames, resids, chain_ids, strict=True)):
            key = (str(chain), rn, rid)
            if key not in residue_atoms:
                residue_atoms[key] = []
            residue_atoms[key].append(i)

        # Dictionary insertion order follows coordinate order.  HDB control
        # atoms prefixed with '-' or '+' refer to the previous or following
        # residue in the same chain (GROMACS HDB convention), not to an atom
        # whose literal name contains that prefix.
        chain_residues: dict[str, list[tuple[str, str, int]]] = {}
        for key in residue_atoms:
            chain_residues.setdefault(key[0], []).append(key)
        neighbours: dict[
            tuple[str, str, int],
            tuple[tuple[str, str, int] | None, tuple[str, str, int] | None],
        ] = {}
        for keys in chain_residues.values():
            for position, key in enumerate(keys):
                neighbours[key] = (
                    keys[position - 1] if position > 0 else None,
                    keys[position + 1] if position + 1 < len(keys) else None,
                )

        new_names = list(atom_names)
        new_resnames = list(resnames)
        new_resids = list(resids)
        new_chains = list(chain_ids)
        new_coords = (
            atom_coords.copy() if isinstance(atom_coords, np.ndarray) else np.array(atom_coords)
        )

        for key, indices in residue_atoms.items():
            _chain, rn, rid = key
            rules = self._rules.get(rn, [])
            if not rules:
                continue

            for rule in rules:
                control = rule["control"]
                # Find the control atom
                ctrl_idx = None
                for idx in indices:
                    if new_names[idx].strip() == control:
                        ctrl_idx = idx
                        break
                if ctrl_idx is None:
                    continue

                # Check if hydrogens already exist
                existing_h = set()
                for hname in rule["h_names"]:
                    for idx in indices:
                        if new_names[idx].strip() == hname:
                            existing_h.add(hname)

                # Add missing hydrogens
                ctrl_pos = new_coords[ctrl_idx]
                bonded_atom_names = rule["bonded_atoms"]
                bonded_positions = []
                for ba in bonded_atom_names:
                    target_indices = indices
                    target_name = ba
                    if ba.startswith(("-", "+")) and len(ba) > 1:
                        previous_key, following_key = neighbours[key]
                        target_key = previous_key if ba[0] == "-" else following_key
                        target_indices = residue_atoms.get(target_key, [])
                        target_name = ba[1:]
                    for idx in target_indices:
                        if new_names[idx].strip() == target_name:
                            bonded_positions.append(new_coords[idx])
                            break

                missing = [h for h in rule["h_names"] if h not in existing_h]
                if not missing:
                    continue

                # Compute hydrogen positions (bond length depends on control atom element)
                h_positions = _compute_h_positions(
                    ctrl_pos,
                    bonded_positions,
                    len(rule["h_names"]),
                    atom_name=new_names[ctrl_idx],
                    method=rule.get("method"),
                )

                for i, hname in enumerate(rule["h_names"]):
                    if hname in existing_h:
                        continue
                    if i < len(h_positions):
                        new_names.append(hname)
                        new_resnames.append(rn)
                        new_resids.append(rid)
                        new_chains.append(new_chains[ctrl_idx])
                        new_coords = np.vstack([new_coords, h_positions[i]])
                        # Later HDB rules for the same atom may reference an
                        # earlier hydrogen to define methyl geometry.
                        indices.append(len(new_names) - 1)

        return new_names, new_coords, new_resnames, new_resids, new_chains


# Approximate X-H bond lengths (nm) by element — CHARMM36 force field
_H_BOND_LENGTHS: dict[str, float] = {
    "C": 0.109,  # C-H
    "N": 0.101,  # N-H (amine/amide)
    "O": 0.096,  # O-H (hydroxyl)
    "S": 0.134,  # S-H (thiol)
}


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return vector / norm


def _perpendicular_reference(axis: np.ndarray, vector: np.ndarray) -> np.ndarray | None:
    """Return the component of *vector* normal to a unit *axis*."""
    return _unit(vector - axis * float(np.dot(vector, axis)))


def _rotate_about_axis(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation for the local HDB construction frame."""
    return (
        vector * np.cos(angle)
        + np.cross(axis, vector) * np.sin(angle)
        + axis * float(np.dot(axis, vector)) * (1.0 - np.cos(angle))
    )


def _compute_h_positions(
    ctrl_pos: np.ndarray,
    bonded_positions: list[np.ndarray],
    n_h: int,
    atom_name: str = "C",
    bond_length: float | None = None,
    method: int | None = None,
) -> list[np.ndarray]:
    """Estimate hydrogen positions based on geometry of bonded neighbours.

    Bond length is inferred from the control atom's element if not specified.
    """
    if method not in {None, 1, 2, 3, 4, 5, 6}:
        raise ValueError(f"Unsupported HDB geometry method {method}")
    if n_h not in {1, 2, 3}:
        raise ValueError(f"Unsupported hydrogen count {n_h}")
    if bond_length is None:
        elem = atom_name.strip()[0] if atom_name else "C"
        bond_length = _H_BOND_LENGTHS.get(elem, 0.109)

    positions: list[np.ndarray] = []
    vectors = [np.asarray(position, dtype=float) - ctrl_pos for position in bonded_positions]
    units = [unit for vector in vectors if (unit := _unit(vector)) is not None]
    tetrahedral = np.radians(109.47)

    if method == 1 and n_h == 1 and len(units) >= 2:
        # Planar H on the external bisector of j-i-k.
        direction = _unit(-(units[0] + units[1]))
        if direction is not None:
            positions = [ctrl_pos + direction * bond_length]

    elif method == 2 and n_h == 1 and len(units) >= 1:
        # One tetrahedral H; k fixes the trans dihedral around i-j.
        axis = units[0]
        reference = None
        if len(vectors) >= 2:
            reference = _perpendicular_reference(axis, vectors[1] - vectors[0])
        if reference is None:
            trial = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(axis, trial))) > 0.9:
                trial = np.array([0.0, 1.0, 0.0])
            reference = _perpendicular_reference(axis, trial)
        if reference is not None:
            direction = np.cos(tetrahedral) * axis - np.sin(tetrahedral) * reference
            positions = [ctrl_pos + direction * bond_length]

    elif method == 3 and n_h in (1, 2) and len(units) >= 1:
        # Two planar hydrogens at 120 degrees to i-j, one cis and one trans.
        axis = units[0]
        reference = None
        if len(vectors) >= 2:
            reference = _perpendicular_reference(axis, vectors[1] - vectors[0])
        if reference is not None:
            directions = [
                -0.5 * axis + np.sqrt(3.0) / 2.0 * reference,
                -0.5 * axis - np.sqrt(3.0) / 2.0 * reference,
            ]
            positions = [ctrl_pos + direction * bond_length for direction in directions]

    elif method == 4 and n_h in (1, 2, 3) and len(units) >= 1:
        # Methyl/amine construction around i-j; k sets the trans reference.
        axis = units[0]
        reference = None
        if len(vectors) >= 2:
            reference = _perpendicular_reference(axis, vectors[1] - vectors[0])
        if reference is None:
            trial = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(axis, trial))) > 0.9:
                trial = np.array([0.0, 1.0, 0.0])
            reference = _perpendicular_reference(axis, trial)
        if reference is not None:
            base = np.cos(tetrahedral) * axis - np.sin(tetrahedral) * reference
            directions = [
                _rotate_about_axis(base, axis, 2.0 * np.pi * index / 3.0) for index in range(n_h)
            ]
            positions = [ctrl_pos + direction * bond_length for direction in directions]

    elif method == 5 and n_h == 1 and len(units) >= 1:
        # One tetrahedral H opposite the three heavy-atom neighbours.
        direction = _unit(-np.sum(units[:3], axis=0))
        if direction is not None:
            positions = [ctrl_pos + direction * bond_length]

    elif method == 6 and n_h in (1, 2) and len(units) >= 2:
        # Symmetric tetrahedral CH2 pair around the external j-i-k bisector.
        bisector = _unit(-(units[0] + units[1]))
        normal = _unit(np.cross(units[0], units[1]))
        if bisector is not None and normal is not None:
            directions = [
                np.sqrt(1.0 / 3.0) * bisector + sign * np.sqrt(2.0 / 3.0) * normal
                for sign in (1.0, -1.0)
            ]
            positions = [ctrl_pos + direction * bond_length for direction in directions[:n_h]]

    elif method is None and n_h == 1 and units:
        direction = _unit(-np.sum(units, axis=0))
        if direction is not None:
            positions = [ctrl_pos + direction * bond_length]

    if len(positions) < n_h:
        # Degenerate or nearly collinear uploaded coordinates are common in
        # repaired/constructed side chains.  Hydrogen construction must remain
        # deterministic instead of returning a partial atom set.  Build a
        # stable local frame from the available neighbours and use idealized
        # directions as a fallback.
        if bonded_positions:
            vectors = [position - ctrl_pos for position in bonded_positions]
            unit_vectors = [
                vector / np.linalg.norm(vector)
                for vector in vectors
                if np.linalg.norm(vector) > 1e-8
            ]
            opposite = -np.sum(unit_vectors, axis=0) if unit_vectors else np.array([1.0, 0.0, 0.0])
        else:
            opposite = np.array([1.0, 0.0, 0.0])
        if np.linalg.norm(opposite) < 1e-8:
            opposite = np.array([1.0, 0.0, 0.0])
        main_dir = opposite / np.linalg.norm(opposite)
        trial = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(main_dir, trial))) > 0.9:
            trial = np.array([0.0, 1.0, 0.0])
        perp1 = trial - main_dir * np.dot(trial, main_dir)
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(main_dir, perp1)
        if n_h == 1:
            directions = [main_dir]
        elif n_h == 2:
            # HDB method 3 is planar (120 degrees), method 6/default is
            # tetrahedral. Never silently reuse the old 77-degree geometry.
            half_angle = np.pi / 3 if method == 3 else np.arccos(-1 / 3) / 2
            directions = [
                np.cos(half_angle) * main_dir + sign * np.sin(half_angle) * perp1
                for sign in (1, -1)
            ]
        else:
            directions = [
                main_dir * np.cos(np.radians(109.5))
                + np.sin(np.radians(109.5))
                * (perp1 * np.cos(np.radians(angle)) + perp2 * np.sin(np.radians(angle)))
                for angle in np.linspace(0.0, 360.0, n_h, endpoint=False)
            ]
        positions = [
            ctrl_pos + direction / np.linalg.norm(direction) * bond_length
            for direction in directions
        ]

    return positions[:n_h]
