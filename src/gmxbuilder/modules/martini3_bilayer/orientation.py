"""Independent membrane positioning for mapped Martini 3 proteins.

This module deliberately owns its scoring and coordinate handling.  It does
not call the atomistic Bilayer Builder orientation module, so changes to one
workflow cannot silently alter the other.
"""

from __future__ import annotations

import math

import numpy as np

from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.hydrophobicity import WW_INTERFACE
from gmxbuilder.geometry import membrane_pose
from gmxbuilder.geometry.align import compute_principal_axes
from gmxbuilder.geometry.transforms import (
    rotation_matrix_from_axis_angle,
    rotation_matrix_from_vectors,
)
from gmxbuilder.modules.coarse_grained.common import (
    task_root,
    task_step_dir,
    write_cg_viewer_pdb,
)
from gmxbuilder.pipeline.base import BaseModule, ModuleResult

# Shared experimental constants; the AA/CG pose algorithms remain separate.
_TRANSFER = {"CYX": -0.24, "LYN": 0.99, **WW_INTERFACE}
_HYDROPHOBIC = {"ALA", "CYS", "ILE", "LEU", "MET", "PHE", "TRP", "TYR", "VAL"}


def _finite(value: object, label: str, low: float, high: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModuleConfigError(f"{label} must be numeric") from exc
    if not math.isfinite(result) or not low <= result <= high:
        raise ModuleConfigError(f"{label} must be between {low:g} and {high:g}")
    return result


def _backbone_rows(structure) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int, str]]]:
    coordinates: list[np.ndarray] = []
    energies: list[float] = []
    keys: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int, str]] = set()
    for index, atom_name in enumerate(structure.atom_names):
        if str(atom_name).strip().upper() != "BB":
            continue
        key = (
            str(structure.chain_ids[index]),
            int(structure.resids[index]),
            str(structure.resnames[index]).strip().upper(),
        )
        if key in seen:
            continue
        seen.add(key)
        coordinates.append(np.asarray(structure.coordinates[index], dtype=float))
        energies.append(float(_TRANSFER.get(key[2], 0.0)))
        keys.append(key)
    if len(coordinates) < 3:
        raise ModuleConfigError(
            "Mapped membrane protein needs at least three Martini BB beads for orientation"
        )
    return np.asarray(coordinates), np.asarray(energies), keys


def _profile_score(
    coords: np.ndarray, energies: np.ndarray, z_shift: float, half_thickness: float
) -> float:
    distance = np.abs(coords[:, 2] + z_shift) - half_thickness
    weights = 1.0 / (1.0 + np.exp(np.clip(distance / 0.30, -100.0, 100.0)))
    score = float(np.sum(energies * weights))
    hydrophobic = energies < -0.5
    polar = energies > 0.3
    if np.any(hydrophobic):
        score += 0.5 * float(np.sum(np.abs(energies[hydrophobic]) * (1.0 - weights[hydrophobic])))
    if np.any(polar):
        score += 2.0 * float(np.sum(energies[polar] * weights[polar]))
    overpacked = max(0.0, float(np.mean(weights)) - 0.50)
    return score + 200.0 * overpacked * overpacked


def _candidate_normals(
    coords: np.ndarray, keys: list[tuple[str, int, str]]
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return PCA axes plus axes of hydrophobic sequence windows.

    Soluble domains can dominate whole-protein PCA.  Hydrophobic backbone
    windows provide candidate transmembrane axes for single-pass proteins and
    multi-helix bundles before transfer-energy ranking.
    """
    candidates = [np.asarray(axis, dtype=float) for axis in compute_principal_axes(coords)]
    tm_residues: set[int] = set()
    for run in membrane_pose.backbone_runs(coords, [key[0] for key in keys], cg=True):
        indices = run.tolist()
        for width in (11, 15, 19, 23):
            if len(indices) < width:
                continue
            for start in range(0, len(indices) - width + 1, 2):
                selection = indices[start : start + width]
                names = [keys[index][2] for index in selection]
                hydrophobic_fraction = sum(name in _HYDROPHOBIC for name in names) / width
                if hydrophobic_fraction < 0.48:
                    continue
                segment = coords[selection]
                centered = segment - segment.mean(axis=0)
                covariance = centered.T @ centered
                values, vectors = np.linalg.eigh(covariance)
                axial_fraction = float(values[-1] / max(values.sum(), 1e-12))
                if float(values[-1]) <= 1e-12 or axial_fraction < 0.55:
                    continue
                candidates.append(vectors[:, -1])
                if width >= 15 and hydrophobic_fraction >= 0.60:
                    tm_residues.update(selection)
    unique: list[np.ndarray] = []
    for candidate in candidates:
        norm = float(np.linalg.norm(candidate))
        if norm <= 1e-12:
            continue
        candidate = candidate / norm
        if candidate[int(np.argmax(np.abs(candidate)))] < 0:
            candidate = -candidate
        if any(abs(float(np.dot(candidate, old))) > 0.985 for old in unique):
            continue
        unique.append(candidate)
    return unique, np.asarray(sorted(tm_residues), dtype=np.int64)


def _grid_scores(z, energies, shifts, half, tm_indices):
    """Score the same ordered depth grid in bounded contiguous blocks."""
    hydro = energies < -0.5
    polar = energies > 0.3
    result = np.empty(len(shifts))
    block = max(1, 262144 // len(z))
    for start in range(0, len(shifts), block):
        offsets = shifts[start : start + block, None]
        distance = np.abs(z + offsets) - half
        weights = 1.0 / (1.0 + np.exp(np.clip(distance / 0.30, -100.0, 100.0)))
        score = (energies * weights).sum(axis=1)
        if hydro.any():
            score += 0.5 * (np.abs(energies[hydro]) * (1.0 - weights[:, hydro])).copy(
                order="C"
            ).sum(axis=1)
        if polar.any():
            score += 2.0 * (energies[polar] * weights[:, polar]).copy(order="C").sum(axis=1)
        over = np.maximum(0.0, weights.mean(axis=1) - 0.50)
        score += 200.0 * over * over
        if tm_indices.size:
            depths = z[tm_indices] + offsets
            center = np.median(depths, axis=1)
            fraction = np.mean(np.abs(depths) <= half + 0.35, axis=1)
            score += 25.0 * (center / half) ** 2
            score += 80.0 * (1.0 - fraction) ** 2
        result[start : start + block] = score
    return result


def _best_automatic_pose(
    structure, half_thickness: float, *, manual_base=False
) -> tuple[np.ndarray, np.ndarray, dict]:
    residue_coords, energies, keys = _backbone_rows(structure)
    center = structure.center_of_geometry()
    centered = residue_coords - center
    best: tuple[float, np.ndarray, float, float] | None = None
    z_axis = np.array([0.0, 0.0, 1.0])
    normals, tm_indices = _candidate_normals(residue_coords - residue_coords.mean(axis=0), keys)
    for normal in normals:
        base = rotation_matrix_from_vectors(normal, z_axis)
        aligned = centered @ base.T
        # Refine the candidate normal in both directions around two in-plane axes.
        for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
            for degrees in np.linspace(-30.0, 30.0, 13):
                if degrees == 0 and axis[1]:
                    continue  # Both axes have the same identity refinement.
                refinement = rotation_matrix_from_axis_angle(axis, math.radians(float(degrees)))
                rotated = aligned @ refinement.T
                shifts = membrane_pose.depth_grid(rotated[:, 2], half_thickness, 81)
                scores = _grid_scores(rotated[:, 2], energies, shifts, half_thickness, tm_indices)
                winner = int(np.argmin(scores))
                if best is None or scores[winner] < best[0]:
                    best = (
                        float(scores[winner]),
                        refinement @ base,
                        float(shifts[winner]),
                        float(degrees),
                    )
    if best is None:
        raise ModuleConfigError("Could not determine a finite Martini membrane orientation")
    score, rotation, z_shift, refinement_degrees = best
    transformed = centered @ rotation.T
    transformed[:, 2] += z_shift
    metrics = _depth_metrics(transformed, energies, keys, tm_indices, half_thickness, score)
    if not manual_base and tm_indices.size and metrics["tm_core_fraction"] < 0.65:
        raise ModuleConfigError(
            "Automatic orientation detected a transmembrane hydrophobic segment but "
            "could not place it reliably in the membrane core; use manual review"
        )
    metrics.update(method="ppm", z_offset_nm=z_shift, refinement_degrees=refinement_degrees)
    metrics["transfer_score"] = _profile_score(transformed, energies, 0.0, half_thickness)
    return rotation, np.array([0.0, 0.0, z_shift]), metrics


def _depth_metrics(transformed, energies, keys, tm_indices, half_thickness, score):
    core = np.abs(transformed[:, 2]) <= half_thickness
    hydrophobic = np.asarray([key[2] in _HYDROPHOBIC for key in keys], dtype=bool)
    polar = energies > 0.3
    tm_z = transformed[tm_indices, 2] if tm_indices.size else np.asarray([], dtype=float)
    tm_core_fraction = (
        float(np.mean(np.abs(tm_z) <= half_thickness + 0.35)) if tm_indices.size else None
    )
    return {
        "half_thickness_nm": half_thickness,
        "transfer_score": score,
        "core_residues": int(np.count_nonzero(core)),
        "hydrophobic_core_fraction": float(np.mean(hydrophobic[core])) if np.any(core) else 0.0,
        "polar_core_fraction": float(np.mean(polar[core])) if np.any(core) else 0.0,
        "tm_window_residues": int(tm_indices.size),
        "_tm_keys": [keys[i] for i in tm_indices],
        "tm_core_fraction": tm_core_fraction,
        "tm_z_range_nm": [float(np.min(tm_z)), float(np.max(tm_z))] if tm_indices.size else None,
    }


class CGOrientationModule(BaseModule):
    name = "cg_orientation"
    description = "Position a mapped Martini protein in a planar bilayer"

    _allowed = {
        "method",
        "half_thickness",
        "z_offset",
        "tilt",
        "phi",
        "_task_dir",
        "_step_dir",
        "seed",
    }

    optimizing = False

    def validate_config(self, config: dict) -> bool:
        membrane_pose.validate_guidance(config, preview=self.optimizing)
        self.validate_config_keys(config, self._allowed | membrane_pose.GUIDE_KEYS)
        method = str(config.get("method", "ppm")).lower()
        if method not in {"ppm", "manual", "tm_guided"}:
            raise ModuleConfigError("CG orientation method must be ppm, manual or tm_guided")
        _finite(config.get("half_thickness", 1.4), "Hydrophobic half-thickness", 0.8, 2.5)
        if method == "manual":
            _finite(config.get("z_offset", 0.0), "Protein Z offset adjustment", -math.inf, math.inf)
            _finite(config.get("tilt", 0.0), "Protein tilt adjustment", 0.0, 45.0)
            _finite(config.get("phi", 0.0), "Protein tilt direction", 0.0, 360.0)
        elif any(key in config for key in ("z_offset", "tilt", "phi")):
            raise ModuleConfigError(
                "Manual Z offset, tilt, and direction are not accepted by automatic CG orientation"
            )
        return True

    def run(self, system, config: dict) -> ModuleResult:
        if system.metadata.get("cg_environment") != "bilayer":
            raise ModuleConfigError("CG membrane orientation is available only for bilayer tasks")
        output = system.copy()
        if not output.metadata.get("cg_include_protein", True):
            if config.get("method") == "tm_guided":
                raise ModuleConfigError("TM guidance requires a mapped protein.")
            output.metadata["cg_orientation"] = {"status": "not_applicable"}
            return ModuleResult(
                True, output, ["Protein orientation skipped for protein-free bilayer"]
            )
        if not output.component_by_kind(ComponentKind.PROTEIN):
            raise ModuleConfigError("Mapped Martini protein component is missing")

        method = str(config.get("method", "ppm")).lower()
        half_thickness = float(config.get("half_thickness", 1.4))
        if method == "tm_guided":
            pose = membrane_pose.apply_guidance(
                output, config, half_thickness, cg=True, preview=self.optimizing
            )
            metrics = _pose_metrics(output.structure, half_thickness)
            metrics.update(method=method, z_offset_nm=pose["z_offset_nm"], normal=pose["normal"])
            logs = ["Experimental rigid TM-guided Martini orientation"]
        elif method == "ppm":
            metrics = apply_automatic_pose(output, half_thickness)
            logs = [
                "Automatic PPM-like Martini membrane positioning completed",
                f"Hydrophobic half-thickness: {half_thickness:.2f} nm",
                f"Protein Z offset: {metrics['z_offset_nm']:.2f} nm",
                f"Hydrophobic residues in core: {metrics['hydrophobic_core_fraction']:.0%}",
                (
                    f"Detected TM-window residues in core: {metrics['tm_core_fraction']:.0%}"
                    if metrics["tm_core_fraction"] is not None
                    else (
                        "No confident transmembrane window detected; "
                        "review peripheral-protein placement"
                    )
                ),
                (
                    "Review the membrane-plane preview; this local method is not "
                    "the external OPM/PPM server"
                ),
            ]
        else:
            if "reference_id" in config:
                membrane_pose.check_reference(output, config, half_thickness, True)
            base_metrics = apply_automatic_pose(output, half_thickness, manual_base=True)
            metrics = apply_manual_adjustment(output, config, base_metrics)
            logs = [
                "Applied manual Martini membrane positioning",
                f"Protein Z adjustment: {metrics['z_adjustment_nm']:.2f} nm",
                f"Protein tilt adjustment: {metrics['tilt_degrees']:.1f} degrees",
                "Manual pose requires visual review against both membrane interfaces",
            ]

        uncalibrated = sorted(
            {
                str(resname).strip().upper()
                for atom, resname in zip(
                    output.structure.atom_names, output.structure.resnames, strict=True
                )
                if str(atom).strip().upper() == "BB"
            }
            - WW_INTERFACE.keys()
        )
        if uncalibrated:
            warning = "Unvalidated orientation weights for residues: " + ", ".join(uncalibrated)
            metrics["warnings"] = [warning]
            logs.append(warning)
        if method != "manual":
            _add_topology(output, metrics, pose if method == "tm_guided" else None)
        logs.extend(metrics["topology"]["warnings"])
        output.metadata["cg_orientation"] = metrics
        output.metadata["cg_orientation_method"] = method
        if self.optimizing:
            return ModuleResult(True, output, logs)
        oriented_path = task_step_dir(config) / "oriented_protein.pdb"
        write_cg_viewer_pdb(output, oriented_path, task_dir=task_root(config))
        relative = oriented_path.resolve().relative_to(task_root(config))
        output.metadata["cg_protein_pdb"] = str(relative)
        return ModuleResult(True, output, logs)


def _add_topology(system, metrics, guide=None):
    from gmxbuilder.geometry.membrane_topology import assess_topology

    topology = assess_topology(
        system, metrics["half_thickness_nm"], set(metrics.pop("_tm_keys")), cg=True, guide=guide
    )
    metrics["topology"] = topology
    if topology["warnings"]:
        metrics.setdefault("warnings", []).extend(topology["warnings"])


def apply_automatic_pose(system, half_thickness: float, *, manual_base=False) -> dict:
    """Apply the deterministic PPM-like base pose to a CG system in place."""
    # Keep the established, all-bead pivot for existing and new projects.
    rotation, translation, metrics = _best_automatic_pose(
        system.structure, half_thickness, manual_base=manual_base
    )
    system.structure.translate(-system.structure.center_of_geometry())
    system.structure.rotate(rotation, center=np.zeros(3))
    system.structure.translate(translation)
    return dict(metrics)


def _pose_metrics(structure, half):
    coords, energies, keys = _backbone_rows(structure)
    _, tm = _candidate_normals(coords - coords.mean(axis=0), keys)
    return _depth_metrics(
        coords, energies, keys, tm, half, _profile_score(coords, energies, 0.0, half)
    )


def apply_manual_adjustment(system, config: dict, base_metrics: dict) -> dict:
    """Apply responsive manual controls relative to the deterministic base pose.

    The automatic pose is the stable reference shared by preview and Check.
    Manual controls then adjust insertion depth and tilt without exposing Euler
    rotations whose order is unclear to users.
    """
    z_offset = float(config.get("z_offset", 0.0))
    tilt = float(config.get("tilt", 0.0))
    phi = float(config.get("phi", 0.0))
    membrane_pose.adjust_pose(system, tilt, phi, z_offset, float(base_metrics["half_thickness_nm"]))
    metrics = dict(base_metrics)
    metrics.pop("topology", None)
    metrics.pop("warnings", None)
    metrics.update(_pose_metrics(system.structure, float(base_metrics["half_thickness_nm"])))
    metrics.update(
        {
            "method": "manual",
            "z_adjustment_nm": z_offset,
            "z_offset_nm": float(base_metrics.get("z_offset_nm", 0.0)) + z_offset,
            "tilt_degrees": tilt,
            "phi_degrees": phi,
        }
    )
    _add_topology(system, metrics)
    return metrics
