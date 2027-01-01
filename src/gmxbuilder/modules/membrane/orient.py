"""Protein orientation for membrane embedding — PPM 2.0-like algorithm.

Implements an automatic membrane positioning method inspired by the
OPM/PPM (Positioning of Proteins in Membranes) approach:
  1. Assign per-residue transfer free energy (ΔG) from the
     Wimley-White whole-residue hydrophobicity scale.
  2. Scan Z-offsets and tilt angles to find the orientation that
     minimizes the total transfer energy of the protein in the membrane.
  3. Return the optimal rotation matrix and Z-translation.
"""

from __future__ import annotations

import numpy as np

from gmxbuilder.core.hydrophobicity import WW_INTERFACE
from gmxbuilder.core.structure import Structure
from gmxbuilder.geometry.align import compute_principal_axes, orient_protein_to_membrane
from gmxbuilder.geometry.membrane_pose import depth_grid
from gmxbuilder.geometry.transforms import (
    rotation_matrix_from_axis_angle,
    rotation_matrix_from_vectors,
)

# Legacy estimates for residues without measured WW interface values. Keep
# these separate from the experimental table and disclose them in pose QA.
_WW_ESTIMATES: dict[str, float] = {
    "CYX": -0.24,
    "LYN": 0.99,
    # PTM / modified residues (estimated from parent + group hydrophobicity)
    "SEP": 0.63,
    "TPO": 0.64,
    "PTR": -0.44,  # phosphorylated → strongly hydrophilic
    "S1P": 0.63,
    "T1P": 0.64,
    "Y1P": -0.44,
    "ALY": 0.49,
    "SLY": 0.49,
    "BLY": 0.49,  # acylated LYS → less hydrophilic
    "CLY": 0.49,
    "CRY": 0.49,
    "PLY": 0.49,
    "GRY": 0.49,
    "KME": 0.99,
    "KM2": 0.99,
    "KM3": 0.99,  # legacy catalogue labels
    "MLZ": 0.99,
    "MLY": 0.99,
    "M3L": 0.99,  # methylated LYS retains +1
    "RME": 0.81,
    "RM2": 0.81,
    "2MR": 0.81,
    "DA2": 0.81,
    "CSO": 0.26,
    "CSD": 0.76,
    "CSX": 1.26,  # oxidized CYS → progressively hydrophilic
    "CSN": -0.24,
    "SNC": -0.24,
    "SMC": -0.24,
    "OCS": 1.26,  # anionic cysteinesulfonate is strongly water-facing
    "CIR": 0.81,  # citrulline → similar to ARG
    "TYS": -1.44,  # unvalidated legacy estimate; not an experimental WW value
    "SAC": 0.13,
    "OAS": 0.13,
    "TAC": 0.14,
    "GCS": 0.63,
    "GCT": 0.64,  # O-GlcNAc → hydrophilic
    "MSE": -0.22,  # selenomethionine → similar to MET
    "WOH": -1.35,  # oxidized TRP → slightly less hydrophobic
    "PCA": 0.01,  # pyroglutamate → similar to GLN
    "KCX": 1.49,  # anionic N-zeta-carboxylysine
    "NIY": -0.44,  # neutral nitro group reduces TYR membrane preference
}

_WW_TRANSFER = {**_WW_ESTIMATES, **WW_INTERFACE}

# Default membrane hydrophobic half-thickness for PPM scoring.
#
# This is the distance from the bilayer midplane to the boundary between
# the hydrophobic core and the headgroup region — the interface where
# residue side-chains transition from "in membrane" to "in water" in the
# Wimley-White transfer-free-energy model.
#
# Value derived from experimental OPM database hydrophobic thicknesses
# (Kučerka et al., BBA 1808:2761, 2011) averaged over 9 common
# phospholipids (DLPC–POPS): mean = 1.40 nm, POPC = 1.42 nm.
# Rounded to 1.4 nm as a representative value for a generic lipid
# bilayer.  Individual lipid-specific values (±0.1–0.2 nm) have only
# minor effects on the predicted Z-offset and axis selection.
_DEFAULT_MEMBRANE_HALF_THICKNESS = 1.4  # nm

# Transition width for the continuous sigmoid membrane profile.
# Controls how abruptly the environment changes from "membrane core" to
# "bulk water" across the interface.  PPM 2.0 uses a comparable smooth
# dielectric profile; 0.3 nm gives a ~1.2 nm transition zone (10%–90%),
# matching the headgroup-region thickness of common phospholipids.
_MEMBRANE_TRANSITION_WIDTH = 0.3  # nm


def _get_residue_coords_and_energies(structure: Structure):
    """Extract per-residue Cα (or centroid) coordinates and ΔG values."""
    n = structure.num_atoms
    if n == 0:
        return None, None

    chain_ids = getattr(structure, "chain_ids", None) or []

    res_groups: dict[tuple[str, int, str], list[int]] = {}
    for i in range(n):
        rname = structure.resnames[i] if i < len(structure.resnames) else "UNK"
        rid = structure.resids[i] if i < len(structure.resids) else i
        cid = chain_ids[i] if i < len(chain_ids) else ""
        key = (rname, rid, cid)
        if key not in res_groups:
            res_groups[key] = []
        res_groups[key].append(i)

    unknown = sorted({name for name, _, _ in res_groups if name not in _WW_TRANSFER})
    if unknown:
        import warnings

        warnings.warn(
            "No Wimley-White transfer energy for residues "
            + ", ".join(unknown)
            + "; their score contribution is omitted. Inspect orientation explicitly.",
            UserWarning,
            stacklevel=2,
        )
    coords_list = []
    energies = []
    for (rname, rid, _cid), indices in res_groups.items():
        # Use CA if available, else centroid
        ca_idx = None
        for idx in indices:
            aname = structure.atom_names[idx] if idx < len(structure.atom_names) else ""
            if aname.strip().upper() == "CA":
                ca_idx = idx
                break
        if ca_idx is not None:
            pos = structure.coordinates[ca_idx]
        else:
            pos = structure.coordinates[indices].mean(axis=0)
        coords_list.append(pos)
        energies.append(_WW_TRANSFER.get(rname, 0.0))

    return np.array(coords_list), np.array(energies)


def _membrane_transfer_score(
    coords: np.ndarray,
    energies: np.ndarray,
    z_offset: float,
    half_thickness: float,
    transition_width: float | None = None,
) -> float:
    """Total transfer score for a given Z-offset using a continuous membrane profile.

    Instead of a binary "inside / outside" boundary, each residue receives
    a membrane-proximity weight w(z) ∈ [0, 1] via a sigmoid centred at
    *half_thickness*.  This makes the energy landscape smooth and prevents
    the axis selection from flipping on borderline proteins when the
    membrane thickness changes by only 0.1 nm.

    Three penalties guard against non-physical orientations:

    1. Hydrophobic residues (ΔG < −0.5) left in water are penalised.
    2. Hydrophilic residues (ΔG > 0.3) penetrating the core are penalised
       (amplified for the low-dielectric environment).
    3. Over‑packing penalises configurations where >50 % of the total
       residue weight is inside the membrane.
    """
    if transition_width is None:
        transition_width = _MEMBRANE_TRANSITION_WIDTH

    z_rel = coords[:, 2] + z_offset

    # Continuous sigmoid weight: 1 = deep core, 0 = bulk water
    # Clip the exponent argument to avoid overflow at extreme |z|.
    d = np.abs(z_rel) - half_thickness
    d_scaled = np.clip(d / transition_width, -100.0, 100.0)
    weights = 1.0 / (1.0 + np.exp(d_scaled))

    # Core score: transfer energy weighted by membrane proximity
    score = float((energies * weights).sum())

    # Penalty 1 — strongly hydrophobic residues exposed to water
    hphob = energies < -0.5
    if hphob.any():
        water_weight = 1.0 - weights
        score += float((np.abs(energies[hphob]) * water_weight[hphob]).sum()) * 0.5

    # Penalty 2 — hydrophilic / charged residues forced into the
    # low-dielectric core (amplified ×2)
    hphil = energies > 0.3
    if hphil.any():
        score += float((energies[hphil] * weights[hphil]).sum()) * 2.0

    # Penalty 3 — over‑pack guard
    frac_inside = float(weights.sum()) / max(float(len(energies)), 1.0)
    overpack = max(0.0, frac_inside - 0.50)
    score += overpack * overpack * 200.0

    return score


def _confident_bundle(tm_analysis: dict) -> bool:
    return (
        tm_analysis["axis"] is not None
        and tm_analysis["confidence"] >= 0.72
        and tm_analysis["window_count"] >= 3
    )


def _axial_tm_segments(structure: Structure, aligned: np.ndarray) -> np.ndarray:
    """Merge overlapping, axial hydrophobic windows into independent spans.

    Called only for a confident helix bundle. Use the TMD detector's sequence
    threshold and the helix detector's geometry cutoffs. A hydrophobic patch
    running across the plane must not determine the membrane depth.
    """
    from gmxbuilder.geometry.membrane_pose import backbone_runs

    rows = _residue_records(structure)
    kd = np.array([_KD.get(r[0].strip().upper(), 0.0) for r in rows])
    spans = []
    width = _TMD_WINDOW
    for run in backbone_runs(aligned, [r[2] for r in rows], cg=False):
        if len(run) < width:
            continue
        profile = np.convolve(kd[run], np.ones(width) / width, mode="valid")
        direction = 0
        for start in np.flatnonzero(profile >= _TMD_KD_THRESHOLD):
            ids = run[start : start + width]
            xyz = aligned[ids]
            if np.any(np.linalg.norm(np.diff(xyz, axis=0), axis=1) < 0.25):
                continue
            variance = xyz.var(axis=0)
            dz = xyz[-1, 2] - xyz[0, 2]
            if variance[2] < 0.70 * variance.sum() or abs(dz) < 0.09 * (width - 1):
                continue
            if direction == np.sign(dz) and ids[0] <= spans[-1][1]:
                spans[-1][1] = ids[-1]
            else:
                spans.append([ids[0], ids[-1]])
            direction = np.sign(dz)
    return np.asarray(spans, dtype=int).reshape(-1, 2)


def _tm_depth_bounds(z: np.ndarray, spans: np.ndarray, half: float) -> np.ndarray:
    """Maximize overlap between each projected hydrophobic span and the core.

    For long spans the two endpoints straddle both interfaces. For a span
    shorter than the core, both ends fit inside it. No endpoint is stretched.
    """
    ends = np.sort(z[spans], axis=1)
    return np.sort(-ends + np.array([-half, half]), axis=1)


def _depth_support(bounds: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    # Count independent spans, not overlapping windows. Avoid a grid x spans array.
    starts = np.searchsorted(np.sort(bounds[:, 0]), offsets + 1e-9, side="right")
    stops = np.searchsorted(np.sort(bounds[:, 1]), offsets - 1e-9)
    return starts - stops


def _scan_ppm_z_and_tilt(
    coords: np.ndarray,
    energies: np.ndarray,
    half_thickness: float,
    max_tilt: float,
    n_scans: int,
    tilt_improvement_threshold: float,
    rotation_center: np.ndarray | None = None,
    tm_spans: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float, float]:
    """Run Z-offset + tilt scan on residue coords (already axis-aligned).

    Parameters
    ----------
    coords : (N, 3) ndarray — residue CA/centroid coords in aligned frame.
    energies : (N,) ndarray — per-residue ΔG values.
    half_thickness : float — membrane half-thickness (nm).
    max_tilt : float — max tilt angle (degrees).
    n_scans : int — grid points for scans.
    tilt_improvement_threshold : float — score improvement fraction for tilt.

    tm_spans : paired indices of hydrophobic segments along the bundle axis.
        Maximize the number accommodated before comparing transfer scores.

    Returns
    -------
    z_offset : float          nm (translation applied directly to coordinates)
    tilt_vec : (3,) ndarray
    tilt_angle : float        radians
    best_score : float
    """
    # ---- 1. Z-offset scan ----
    z_all = coords[:, 2]
    z_values = depth_grid(z_all, half_thickness, n_scans)
    required_spans = 0
    if tm_spans is not None and len(tm_spans):
        bounds = _tm_depth_bounds(z_all, tm_spans, half_thickness)
        # Include boundaries and centres so a narrow consensus cannot fall
        # between grid points, even for large asymmetric soluble domains.
        candidates = np.concatenate((z_values, bounds.ravel(), bounds.mean(axis=1)))
        z_values = np.unique(np.clip(candidates, -z_all.max(), -z_all.min()))
        support = _depth_support(bounds, z_values)
        required_spans = support.max()
        z_values = z_values[support == required_spans]
    best_z = 0.0
    best_score = float("inf")
    for z in z_values:
        s = _membrane_transfer_score(coords, energies, z, half_thickness)
        if s < best_score:
            best_score = s
            best_z = z

    # _membrane_transfer_score evaluates ``coords[:, 2] + z_offset``.
    # Therefore the minimising scan value is already the translation to apply;
    # negating it moves the protein to the opposite side of the membrane.
    z_offset = best_z

    # ---- 2. Tilt refinement ----
    best_tilt_deg = 0.0
    best_tilt_score = best_score
    tilt_vec = np.array([1.0, 0.0, 0.0], dtype=float)
    if rotation_center is None:
        rotation_center = coords.mean(axis=0)

    if max_tilt <= 0:
        return z_offset, tilt_vec, 0.0, best_score
    for axis in [np.array([1.0, 0.0, 0.0], dtype=float), np.array([0.0, 1.0, 0.0], dtype=float)]:
        for deg in np.linspace(0, max_tilt, n_scans // 2):
            angle = np.radians(deg)
            R = rotation_matrix_from_axis_angle(axis, angle)
            tilted = (coords - rotation_center) @ R.T + rotation_center
            if np.min(np.abs(tilted[:, 2] + best_z)) > half_thickness:
                continue
            if required_spans:
                bounds = _tm_depth_bounds(tilted[:, 2], tm_spans, half_thickness)
                if _depth_support(bounds, np.array([best_z]))[0] < required_spans:
                    continue
            s = _membrane_transfer_score(tilted, energies, best_z, half_thickness)
            required_improvement = max(
                abs(best_tilt_score) * (1.0 - tilt_improvement_threshold),
                1e-6,
            )
            if best_tilt_score - s > required_improvement:
                best_tilt_score = s
                best_tilt_deg = deg
                tilt_vec = axis.copy()

    return z_offset, tilt_vec, np.radians(best_tilt_deg), best_tilt_score


def _find_best_ppm_orientation(
    structure: Structure,
    half_thickness: float | None = None,
    max_tilt: float = 30.0,
    n_scans: int = 50,
    tilt_improvement_threshold: float = 0.95,
) -> tuple[np.ndarray, float, np.ndarray, float, float, float]:
    """Try all 3 principal axes, returning the best PPM orientation.

    For each principal axis of the protein, aligns it to Z and runs
    the PPM-like Z-offset and tilt scan.  Returns the
    axis (and its associated transforms) that minimises the membrane
    transfer energy.

    The isotropic slab transfer-energy model cannot determine rotation about
    membrane-normal Z: such a rotation leaves every residue's Z coordinate
    unchanged.  ``phi_z`` is therefore explicitly returned as zero instead of
    reporting a scientifically unsupported azimuthal optimization.

    Returns
    -------
    best_axis : (3,) ndarray
        Principal axis (in *original* coordinates) to align to Z.
    z_offset : float
        Z translation (nm) to apply AFTER aligning best_axis to Z.
    tilt_vec : (3,) ndarray
        Tilt axis (in the aligned frame).
    tilt_angle : float
        Tilt angle (radians).
    phi_z : float
        Azimuthal Z-rotation angle (radians).
    best_score : float
        Membrane transfer energy (lower = better).
    """
    if half_thickness is None:
        half_thickness = _DEFAULT_MEMBRANE_HALF_THICKNESS

    # Local PPM-like estimate using CA coordinates and Wimley-White energies.
    residue_coords, energies = _get_residue_coords_and_energies(structure)
    if residue_coords is None or len(residue_coords) < 3:
        com_z = structure.center_of_geometry()[2]
        return (
            np.array([0.0, 0.0, 1.0], dtype=float),
            -com_z,
            np.array([1.0, 0.0, 0.0], dtype=float),
            0.0,
            0.0,
            float("inf"),
        )

    # A confident hydrophobic alpha-helical bundle defines the membrane normal
    # more directly than whole-protein PCA, which is biased by soluble domains.
    tm_analysis = _analyze_tm_helix_bundle(structure)
    confident_bundle = _confident_bundle(tm_analysis)
    if confident_bundle:
        axes = np.asarray([tm_analysis["axis"]])
    else:
        axes = compute_principal_axes(structure.coordinates)
    target_z = np.array([0.0, 0.0, 1.0], dtype=float)
    rotation_center = structure.center_of_geometry()

    best_overall_score = float("inf")
    best_result = (axes[0].copy(), 0.0, np.array([1.0, 0.0, 0.0], dtype=float), 0.0, 0.0)

    for axis_idx in range(len(axes)):
        cand_axis = axes[axis_idx].copy()
        if cand_axis[2] < 0:
            cand_axis = -cand_axis

        # Align candidate axis to Z
        rot = rotation_matrix_from_vectors(cand_axis, target_z)
        rotated_res = (residue_coords - rotation_center) @ rot.T + rotation_center

        # Z-offset + tilt scan
        z_off, tilt_vec, tilt_angle, score = _scan_ppm_z_and_tilt(
            rotated_res,
            energies,
            half_thickness,
            max_tilt,
            n_scans,
            tilt_improvement_threshold,
            rotation_center=rotation_center,
            tm_spans=_axial_tm_segments(structure, rotated_res) if confident_bundle else None,
        )

        if score < best_overall_score:
            best_overall_score = score
            # Azimuth is not identifiable from an isotropic membrane slab.
            best_result = (cand_axis, z_off, tilt_vec, tilt_angle, 0.0)

    return (*best_result, best_overall_score)


def compute_ppm_orientation(
    structure: Structure,
    half_thickness: float | None = None,
    max_tilt: float = 30.0,
    n_scans: int = 50,
    tilt_improvement_threshold: float = 0.95,
) -> tuple[float, np.ndarray]:
    """Find optimal Z-offset and tilt angle for the protein in a membrane.

    Tries all 3 principal axes as candidates for the membrane normal
    and selects the orientation that minimises the Wimley-White
    transfer energy.  This is robust for GPCRs and other proteins
    where the longest PCA axis may not coincide with the membrane
    normal.

    Parameters
    ----------
    structure : Structure
        Protein coordinates (in any orientation).
    half_thickness : float or None
        Half the hydrophobic thickness of the membrane (nm).  If None,
        uses 1.5 nm (POPC).
    max_tilt : float
        Maximum tilt angle to scan (degrees).
    n_scans : int
        Number of grid points for Z and angle scans.
    tilt_improvement_threshold : float
        Fraction of current best score required to accept a new tilt
        (0.95 = 5% improvement). Lower values = more tilt-sensitive.

    Returns
    -------
    z_offset : float
        Optimal Z translation to apply (nm) — relative to the structure
        AFTER the best principal axis has been aligned to Z.
    tilt_vec : (3,) ndarray
        Unit vector for the optimal tilt axis (0 if no tilt needed).
    tilt_angle : float
        Optimal tilt angle (radians).
    """
    best_axis, z_offset, tilt_vec, tilt_angle, phi_z, _ = _find_best_ppm_orientation(
        structure,
        half_thickness=half_thickness,
        max_tilt=max_tilt,
        n_scans=n_scans,
        tilt_improvement_threshold=tilt_improvement_threshold,
    )
    return z_offset, tilt_vec, tilt_angle


def apply_auto_orientation(
    structure: Structure,
    method: str = "ppm",
    target_axis: np.ndarray = np.array([0, 0, 1]),
    half_thickness: float | None = None,
    *,
    protein_indices=None,
    notices=None,
) -> dict[str, float]:
    """Apply one canonical automatic orientation and return its parameters."""
    # Score and pivot on protein atoms only. Apply the same transform to every component.
    protein = structure if protein_indices is None else structure.take(protein_indices)
    coords = protein.coordinates
    pivot = protein.center_of_geometry() if len(coords) else np.zeros(3)
    if not len(coords):
        return {
            "z_offset": 0.0,
            "tilt_radians": 0.0,
            "tilt_phi_radians": 0.0,
            "azimuth_radians": 0.0,
            "score": float("nan"),
        }

    z_off = 0.0
    tilt_vec = np.array([1.0, 0.0, 0.0])
    tilt_angle = 0.0
    score = float("nan")

    if method == "ppm":
        best_axis, z_off, tilt_vec, tilt_angle, _phi_z, score = _find_best_ppm_orientation(
            protein, half_thickness=half_thickness
        )
        structure.rotate(rotation_matrix_from_vectors(best_axis, target_axis), center=pivot)
    elif method == "hmoment":
        z_off, direction, _ = compute_hydrophobic_moment_orientation(
            protein,
            half_thickness=half_thickness,
        )
        structure.rotate(rotation_matrix_from_vectors(direction, target_axis), center=pivot)
    elif method == "tmd":
        z_off, best_axis, _ = compute_tmd_orientation(
            protein,
            notices=notices,
            half_thickness=half_thickness,
        )
        structure.rotate(rotation_matrix_from_vectors(best_axis, target_axis), center=pivot)
    elif method == "pca" and len(coords) >= 3:
        structure.rotate(
            orient_protein_to_membrane(coords, method="pca", target_axis=target_axis), center=pivot
        )
        z_off = float(-pivot[2])
    elif method in ("com", "pca"):
        z_off = float(-pivot[2])
    else:
        raise ValueError(f"Unknown automatic orientation method: {method}")

    if z_off != 0.0:
        shift = np.array([0.0, 0.0, z_off])
        structure.translate(shift)
        pivot = pivot + shift
    if tilt_angle > 0.01:
        structure.rotate(rotation_matrix_from_axis_angle(tilt_vec, tilt_angle), center=pivot)

    tilt_phi = (
        float(np.mod(np.arctan2(-tilt_vec[0], tilt_vec[1]), 2 * np.pi))
        if tilt_angle > 0.01
        else 0.0
    )
    return {
        "z_offset": float(z_off),
        "tilt_radians": float(tilt_angle),
        "tilt_phi_radians": tilt_phi,
        "azimuth_radians": 0.0,
        "score": float(score),
    }


def orient_protein(
    structure: Structure,
    method: str = "ppm",
    target_axis: np.ndarray = np.array([0, 0, 1]),
    half_thickness: float | None = None,
    *,
    protein_indices=None,
) -> Structure:
    """Orient protein so its membrane-spanning region aligns with Z=0.

    The "ppm" and "tmd" methods use a confident helix consensus when
    available. Otherwise they evaluate all three principal axes.

    Parameters
    ----------
    structure : Structure
        Protein structure to orient. Modified in-place.
    method : str
        "ppm"     — PPM 2.0-like multi-axis scan (default).
        "hmoment" — Hydrophobic-moment vector (Eisenberg scale) → Z,
                    then Z-offset scan.
        "tmd"     — Kyte-Doolittle TM-helix detection with multi-axis
                    scan.
        "pca"     — PCA-based alignment (longest axis → Z, fallback).
        "com"     — simple geometric centering.
    target_axis : (3,) ndarray
        Desired direction for the membrane normal (default Z).

    Returns
    -------
    structure : Structure (same object, mutated)
    """
    apply_auto_orientation(
        structure,
        method=method,
        target_axis=target_axis,
        half_thickness=half_thickness,
        protein_indices=protein_indices,
    )
    return structure


def compute_embedding_depth(
    protein_coords: np.ndarray,
    bilayer_thickness: float,
    method: str = "ppm",
    half_thickness: float | None = None,
    *,
    protein: Structure | None = None,
) -> float:
    """Compute Z-translation needed to embed the protein in the membrane.

    Parameters
    ----------
    protein_coords : (N, 3) ndarray
    bilayer_thickness : float
        Bilayer hydrophobic thickness (nm).
    method : str
        "ppm" (default), "com", "hydrophobic".
    half_thickness : float or None
        Half the hydrophobic thickness.

    Returns
    -------
    z_offset : float
    """
    if method in ("ppm", "hydrophobic"):
        # This is a translation-only operation. Never use a shift computed
        # in a rotated frame without also applying that rotation.
        if protein is None:
            import warnings

            warnings.warn(
                "Residue identities are unavailable for hydrophobic embedding. "
                "Using the geometric centre.",
                UserWarning,
                stacklevel=2,
            )
            return float(-protein_coords[:, 2].mean())
        half = half_thickness if half_thickness is not None else bilayer_thickness * 0.4
        coords, energies = _get_residue_coords_and_energies(protein)
        return _scan_ppm_z_and_tilt(
            coords, energies, half, 0.0, 50, 0.95, tm_spans=_axial_tm_segments(protein, coords)
        )[0]
    if method == "com":
        return -protein_coords[:, 2].mean()
    raise ValueError(f"Unknown embedding method: {method}")


# =============================================================================
# Additional orientation algorithms
# =============================================================================

# Eisenberg consensus hydrophobicity scale (Eisenberg et al., JMB 179:125, 1984).
# Positive = hydrophobic.  Used for the hydrophobic-moment method.
_EISENBERG: dict[str, float] = {
    "ALA": 0.62,
    "ARG": -2.53,
    "ASN": -0.78,
    "ASP": -0.90,
    "CYS": 0.29,
    "GLN": -0.85,
    "GLU": -0.74,
    "GLY": 0.48,
    "HIS": -0.40,
    "ILE": 1.38,
    "LEU": 1.06,
    "LYS": -1.50,
    "MET": 0.64,
    "PHE": 1.19,
    "PRO": 0.12,
    "SER": -0.18,
    "THR": -0.05,
    "TRP": 0.81,
    "TYR": 0.26,
    "VAL": 1.08,
}

# Kyte-Doolittle hydropathy index (Kyte & Doolittle, JMB 157:105, 1982).
# Used for transmembrane-domain detection via sliding-window scan.
_KD: dict[str, float] = {
    "ALA": 1.8,
    "ARG": -4.5,
    "ASN": -3.5,
    "ASP": -3.5,
    "CYS": 2.5,
    "GLN": -3.5,
    "GLU": -3.5,
    "GLY": -0.4,
    "HIS": -3.2,
    "ILE": 4.5,
    "LEU": 3.8,
    "LYS": -3.9,
    "MET": 1.9,
    "PHE": 2.8,
    "PRO": -1.6,
    "SER": -0.8,
    "THR": -0.7,
    "TRP": -0.9,
    "TYR": -1.3,
    "VAL": 4.2,
}

# KD threshold: window average ≥ this → predicted TM helix
_TMD_KD_THRESHOLD = 1.6
# Sliding-window width (residues) for TM-helix detection
_TMD_WINDOW = 19


def _residue_records(
    structure: Structure,
) -> list[tuple[str, int, str, np.ndarray]]:
    """Return ordered ``(resname, resid, chain, CA/centroid)`` records."""
    chain_ids = getattr(structure, "chain_ids", None) or []
    groups: dict[tuple[str, int, str], list[int]] = {}
    for i in range(structure.num_atoms):
        rname = structure.resnames[i] if i < len(structure.resnames) else "UNK"
        rid = structure.resids[i] if i < len(structure.resids) else i
        cid = chain_ids[i] if i < len(chain_ids) else ""
        key = (rname, rid, cid)
        groups.setdefault(key, []).append(i)

    records: list[tuple[str, int, str, np.ndarray]] = []
    for (rname, rid, cid), indices in groups.items():
        ca_index = next(
            (index for index in indices if structure.atom_names[index].strip().upper() == "CA"),
            None,
        )
        coordinate = (
            structure.coordinates[ca_index]
            if ca_index is not None
            else structure.coordinates[indices].mean(axis=0)
        )
        records.append((rname, int(rid), cid, coordinate))
    return records


def _residue_sequence(structure: Structure) -> list[tuple[str, int, np.ndarray]]:
    """Return ordered list of (resname, resid, CA/centroid) by sequence."""
    return [
        (rname, resid, coordinate)
        for rname, resid, _chain, coordinate in _residue_records(structure)
    ]


def _analyze_tm_helix_bundle(
    structure: Structure,
    *,
    window_size: int = 13,
    hydropathy_threshold: float = 1.0,
    linearity_threshold: float = 0.70,
) -> dict:
    """Estimate a common membrane normal from hydrophobic helical windows.

    Whole-protein PCA is easily biased by extracellular and cytoplasmic
    domains.  This analysis instead selects continuous, hydrophobic and
    approximately linear C-alpha windows, then obtains their unoriented common
    axis from a weighted orientation tensor.  It works for alpha-helical
    single- and multi-pass proteins; beta barrels and proteins without a
    confident helical signal deliberately fall back to the generic PPM scan.
    """
    records = _residue_records(structure)
    if len(records) < window_size:
        return {
            "axis": None,
            "confidence": 0.0,
            "window_count": 0,
            "covered_residue_keys": set(),
            "window_axes": np.empty((0, 3), dtype=float),
        }

    axes: list[np.ndarray] = []
    weights: list[float] = []
    covered_keys: set[tuple[str, int, str]] = set()
    by_chain: dict[str, list[tuple[str, int, str, np.ndarray]]] = {}
    for record in records:
        by_chain.setdefault(record[2], []).append(record)

    for chain_records in by_chain.values():
        if len(chain_records) < window_size:
            continue
        coords = np.asarray([record[3] for record in chain_records])
        hydropathy = np.asarray(
            [_KD.get(record[0].strip().upper(), 0.0) for record in chain_records]
        )
        for start in range(len(chain_records) - window_size + 1):
            stop = start + window_size
            window_coords = coords[start:stop]
            steps = np.linalg.norm(np.diff(window_coords, axis=0), axis=1)
            # Reject chain breaks and non-protein centroid fallbacks.
            if np.any(steps < 0.25) or np.any(steps > 0.50):
                continue
            mean_hydropathy = float(hydropathy[start:stop].mean())
            if mean_hydropathy < hydropathy_threshold:
                continue
            centered = window_coords - window_coords.mean(axis=0)
            eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
            total_variance = float(eigenvalues.sum())
            if total_variance <= 1e-12:
                continue
            linearity = float(eigenvalues[-1] / total_variance)
            end_to_end = float(np.linalg.norm(window_coords[-1] - window_coords[0]))
            if linearity < linearity_threshold or end_to_end < 0.09 * (window_size - 1):
                continue
            axes.append(eigenvectors[:, -1])
            weights.append(linearity * mean_hydropathy)
            covered_keys.update(
                (record[2], record[1], record[0].strip().upper())
                for record in chain_records[start:stop]
            )

    if not axes:
        return {
            "axis": None,
            "confidence": 0.0,
            "window_count": 0,
            "covered_residue_keys": set(),
            "window_axes": np.empty((0, 3), dtype=float),
        }

    window_axes = np.asarray(axes)
    tensor = np.zeros((3, 3), dtype=float)
    for axis, weight in zip(window_axes, weights, strict=True):
        tensor += float(weight) * np.outer(axis, axis)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    axis = eigenvectors[:, -1]
    if axis[2] < 0:
        axis = -axis
    confidence = float(eigenvalues[-1] / max(eigenvalues.sum(), 1e-12))
    return {
        "axis": axis,
        "confidence": confidence,
        "window_count": len(window_axes),
        "covered_residue_keys": covered_keys,
        "window_axes": window_axes,
    }


# ---------------------------------------------------------------------------
# Hydrophobic Moment
# ---------------------------------------------------------------------------


def compute_hydrophobic_moment_orientation(
    structure: Structure,
    half_thickness: float | None = None,
) -> tuple[float, np.ndarray, float]:
    """Orient via the 3D hydrophobic-moment vector (Eisenberg scale).

    Computes the hydrophobic-moment vector μ = Σ Hᵢ · ŝᵢ  where ŝᵢ is
    the unit vector from the geometric centre to residue i.  The protein
    is rotated so that μ aligns with the membrane normal (Z).  A
    subsequent Z-offset scan refines the embedding depth.

    Returns (z_offset_nm, tilt_vec, tilt_angle_rad).
    """
    if half_thickness is None:
        half_thickness = _DEFAULT_MEMBRANE_HALF_THICKNESS

    coords_all = structure.coordinates
    if len(coords_all) < 3:
        return compute_com_orientation(structure, half_thickness)

    # Per-residue CA coords + Eisenberg hydrophobicity
    seq = _residue_sequence(structure)
    if len(seq) < 3:
        return compute_com_orientation(structure, half_thickness)

    center = np.mean([c for _, _, c in seq], axis=0)
    moment = np.zeros(3, dtype=float)
    for rname, _, coord in seq:
        h = _EISENBERG.get(rname, 0.0)
        d = coord - center
        norm = np.linalg.norm(d)
        if norm > 1e-8:
            moment += h * d / norm

    moment_norm = np.linalg.norm(moment)
    if moment_norm < 1e-8:
        # Fall back to COM
        return compute_com_orientation(structure, half_thickness)

    # Align hydrophobic moment to Z axis
    z_axis = np.array([0.0, 0.0, 1.0])
    moment_dir = moment / moment_norm
    R = rotation_matrix_from_vectors(moment_dir, z_axis)

    # Apply rotation to a copy for Z-scan
    rotation_center = structure.center_of_geometry()
    rotated = (coords_all - rotation_center) @ R.T + rotation_center
    tmp = Structure(
        coordinates=rotated,
        box_vectors=structure.box_vectors.copy(),
        atom_names=structure.atom_names.copy() if len(structure.atom_names) else None,
        resnames=structure.resnames.copy() if len(structure.resnames) else None,
        resids=structure.resids.copy() if len(structure.resids) else None,
        chain_ids=structure.chain_ids.copy() if len(structure.chain_ids) else None,
    )

    # Scan Z-offset using Wimley-White score — full protein Z-extent
    res_coords, energies = _get_residue_coords_and_energies(tmp)
    # Preserve the moment normal. Identify axial segments in the bundle's
    # frame, then optimize their projected depth in the chosen moment frame.
    analysis = _analyze_tm_helix_bundle(structure)
    spans = None
    if _confident_bundle(analysis):
        alignment = rotation_matrix_from_vectors(analysis["axis"], z_axis)
        aligned = (res_coords - rotation_center) @ R @ alignment.T
        spans = _axial_tm_segments(structure, aligned)
    z_offset, _, _, _ = _scan_ppm_z_and_tilt(
        res_coords, energies, half_thickness, 0.0, 50, 0.95, tm_spans=spans
    )
    return z_offset, moment_dir, 0.0


# ---------------------------------------------------------------------------
# TMD (Trans-Membrane Domain) detection
# ---------------------------------------------------------------------------


def _score_tmd_for_axis(
    structure: Structure,
    axis: np.ndarray,
    half_thickness: float,
    *,
    confident_bundle: bool = False,
) -> tuple[float, float]:
    """Score how well a candidate principal axis serves as the membrane normal.

    Rotates the structure so *axis* aligns to Z, runs the Kyte-Doolittle
    sliding window, and returns (z_offset, quality_score) where a **lower**
    quality_score favors a larger protein extent along Z.

    Returns
    -------
    z_offset : float       nm — membrane-midplane placement
    quality  : float       negative protein Z extent, or infinity if no window matched
    """
    target_z = np.array([0.0, 0.0, 1.0], dtype=float)
    rot = rotation_matrix_from_vectors(axis, target_z)

    rotation_center = structure.center_of_geometry()
    coords_all = (structure.coordinates - rotation_center) @ rot.T + rotation_center
    tmp = Structure(
        coordinates=coords_all,
        box_vectors=structure.box_vectors.copy(),
        atom_names=(structure.atom_names.copy() if len(structure.atom_names) else None),
        resnames=(structure.resnames.copy() if len(structure.resnames) else None),
        resids=(structure.resids.copy() if len(structure.resids) else None),
        chain_ids=(structure.chain_ids.copy() if len(structure.chain_ids) else None),
    )

    from gmxbuilder.geometry.membrane_pose import backbone_runs

    seq = _residue_records(tmp)
    positions = np.asarray([r[3] for r in seq])
    kd_values = np.array([_KD.get(r[0].strip().upper(), 0.0) for r in seq])
    window = np.ones(_TMD_WINDOW) / _TMD_WINDOW
    tm_residue_indices: set[int] = set()
    for run in backbone_runs(positions, [r[2] for r in seq], cg=False):
        if len(run) < _TMD_WINDOW:
            continue
        profile = np.convolve(kd_values[run], window, mode="valid")
        for start in np.flatnonzero(profile >= _TMD_KD_THRESHOLD):
            tm_residue_indices.update(run[start : start + _TMD_WINDOW])

    if not tm_residue_indices:
        return compute_com_orientation(tmp, half_thickness)[0], float("inf")

    # With an established normal, avoid pulling the mean away from the
    # bilayer with a remote hydrophobic segment running across the plane.
    if confident_bundle:
        spans = _axial_tm_segments(tmp, positions)
        if len(spans):
            tm_residue_indices = {i for left, right in spans for i in range(left, right + 1)}

    # Membrane midplane at TM-residue Z-centre
    tm_z = positions[sorted(tm_residue_indices), 2]
    z_offset = -tm_z.mean()
    if np.min(np.abs(tm_z + z_offset)) > half_thickness:
        # A mean between disjoint domains can land in water. Prefer the
        # centre of a supported interval over the nearest single residue.
        spans = _axial_tm_segments(tmp, positions)
        if len(spans):
            bounds = _tm_depth_bounds(positions[:, 2], spans, half_thickness)
            candidates = np.concatenate((bounds.mean(axis=1), bounds.ravel()))
            support = _depth_support(bounds, candidates)
            z_offset = candidates[np.argmax(support)]
        else:
            # No axial segment. Retain the densest real KD window.
            sorted_z = np.sort(tm_z)
            counts = np.searchsorted(sorted_z, sorted_z + half_thickness, side="right")
            counts -= np.searchsorted(sorted_z, sorted_z - half_thickness)
            candidates = sorted_z[counts == counts.max()]
            z_offset = -candidates[np.argmin(np.abs(candidates + z_offset))]

    # Quality: negative total Z-extent (lower = more vertical = correct).
    #  std(TM_Z) alone fails when the protein is horizontal — ALL
    #  residues (TM and non-TM) are squeezed into a thin Z slice,
    #  making TM_Z artificially tight.  Maximising Z-extent directly
    #  counteracts the "flat protein" pathology.
    extent_z = float(coords_all[:, 2].max() - coords_all[:, 2].min())
    quality = -extent_z

    return z_offset, quality


def compute_tmd_orientation(
    structure: Structure,
    half_thickness: float | None = None,
    *,
    notices: list[str] | None = None,
) -> tuple[float, np.ndarray, float]:
    """Detect trans-membrane helices with a Kyte-Doolittle sliding window.

    Use a confident helix consensus or try the three principal axes as
    candidate normals. For each axis the protein is rotated, a 19-residue KD
    sliding window finds hydrophobic segments within continuous chains.
    Select the greatest protein Z extent among axes with a matching window.
    If none match, center the protein without rotating it.

    Returns (z_offset_nm, tilt_vec, tilt_angle_rad).
    """
    if half_thickness is None:
        half_thickness = _DEFAULT_MEMBRANE_HALF_THICKNESS

    if structure.num_atoms < 3:
        return compute_com_orientation(structure, half_thickness)

    tm_analysis = _analyze_tm_helix_bundle(structure)
    confident_bundle = _confident_bundle(tm_analysis)
    if confident_bundle:
        axes = np.asarray([tm_analysis["axis"]])
    else:
        axes = compute_principal_axes(structure.coordinates)
    best_axis = axes[0].copy()
    best_z_off = 0.0
    best_quality = float("inf")

    for i in range(len(axes)):
        axis = axes[i].copy()
        if axis[2] < 0:
            axis = -axis
        z_off, quality = _score_tmd_for_axis(
            structure, axis, half_thickness, confident_bundle=confident_bundle
        )
        if quality < best_quality:
            best_quality = quality
            best_z_off = z_off
            best_axis = axis

    if not np.isfinite(best_quality):
        import warnings

        message = (
            "No continuous hydrophobic TMD window found. Centering the protein without rotation."
        )
        if notices is None:
            warnings.warn(message, UserWarning, stacklevel=2)
        else:
            notices.append(message)
        return compute_com_orientation(structure, half_thickness)[0], np.array([0.0, 0.0, 1.0]), 0.0
    return best_z_off, best_axis, 0.0


# ---------------------------------------------------------------------------
# Geometric centre (legacy method key: com)
# ---------------------------------------------------------------------------


def compute_com_orientation(
    structure: Structure,
    half_thickness: float | None = None,
) -> tuple[float, np.ndarray, float]:
    """Place the protein geometric centre at the membrane midplane (z=0).

    Returns (z_offset_nm, tilt_vec, tilt_angle_rad).
    """
    # Direction-based callers use this fallback too. Preserve input axes.
    com_z = structure.coordinates[:, 2].mean() if structure.num_atoms else 0.0
    return -com_z, np.array([0.0, 0.0, 1.0]), 0.0


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_ALGORITHMS = {
    "ppm": compute_ppm_orientation,
    "hmoment": compute_hydrophobic_moment_orientation,
    "tmd": compute_tmd_orientation,
    "com": compute_com_orientation,
}

_ALGORITHM_LABELS = {
    "ppm": "PPM-like — Wimley-White transfer free-energy/PCA scan",
    "hmoment": "Hydrophobic Moment — Eisenberg consensus scale",
    "tmd": "TMD Detection — Kyte-Doolittle sliding-window scan",
    "com": "Geometric centre",
}


def list_orientation_algorithms() -> list[dict]:
    """Return available orientation algorithms with metadata."""
    return [{"id": aid, "label": _ALGORITHM_LABELS.get(aid, aid)} for aid in _ALGORITHMS]


def compute_orientation(
    structure: Structure,
    algorithm: str = "ppm",
    half_thickness: float | None = None,
) -> tuple[float, np.ndarray, float]:
    """Run the named orientation algorithm.

    Parameters
    ----------
    structure : Structure
    algorithm : str
        One of "ppm", "hmoment", "tmd", "com".
    half_thickness : float or None

    Returns
    -------
    z_offset : float        nm
    tilt_vec  : (3,) ndarray
    tilt_angle : float      radians
    """
    func = _ALGORITHMS.get(algorithm)
    if func is None:
        raise ValueError(
            f"Unknown orientation algorithm {algorithm!r}. Available: {list(_ALGORITHMS)}"
        )
    return func(structure, half_thickness=half_thickness)
