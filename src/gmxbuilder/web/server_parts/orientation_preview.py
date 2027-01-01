"""Synchronous atomistic orientation previews used by web endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from gmxbuilder.core.system import System
from gmxbuilder.geometry.membrane_pose import landmarks, protein_vertices, reference_id
from gmxbuilder.io.pdb import PDBParser, PDBWriter
from gmxbuilder.modules.membrane.orient import compute_orientation, orient_protein
from gmxbuilder.modules.membrane.orient_module import OrientModule


def legacy_orientation_payload(
    pdb_path: str,
    algorithm: str,
    half_thickness: float | None,
) -> dict:
    """Compute the legacy orientation response off the event-loop thread."""
    parser = PDBParser()
    structure = parser.parse(pdb_path)
    z_offset, _, tilt_rad = compute_orientation(
        structure,
        algorithm=algorithm,
        half_thickness=half_thickness,
    )
    oriented = parser.parse(pdb_path)
    orient_protein(
        oriented,
        method=algorithm,
        half_thickness=half_thickness,
    )
    with tempfile.TemporaryDirectory(prefix="gmxbuilder-orient-legacy-") as temporary_dir:
        oriented_path = Path(temporary_dir) / "oriented.pdb"
        PDBWriter.write(oriented, oriented_path)
        oriented_pdb = oriented_path.read_text(encoding="utf-8")
    return {
        "algorithm": algorithm,
        "z_offset": round(z_offset, 2),
        "tilt_degrees": round(np.degrees(tilt_rad), 1),
        "oriented_pdb": oriented_pdb,
    }


def frame_data(system, reference, cg=False):
    """Send exact centers and backbone landmarks once, never infer them from rounded PDB."""
    rows = landmarks(system, cg)
    for row in rows:
        row["xyz"] = system.structure.coordinates[row["index"]].tolist()
    return {
        "center": system.structure.center_of_geometry().tolist()
        if system.num_atoms
        else [0.0, 0.0, 0.0],
        "reference_id": reference,
        "protein_vertices": protein_vertices(system),
        "residues": rows,
        "guide": system.metadata.get("tm_guidance"),
    }


def generate_orientation_preview(task_dir: Path, config: dict) -> dict:
    """Run the real atomistic orientation module without persisting output."""
    structure_checkpoint = task_dir / "steps" / "structure"
    if not (structure_checkpoint / "system.npz").exists():
        raise FileNotFoundError(
            "Structure checkpoint is missing; run Check Structure Processing first."
        )

    system = System.load_checkpoint(structure_checkpoint)
    preview_config = dict(config)
    preview_config.setdefault("seed", system.metadata.get("seed", 42))
    module = OrientModule()
    module.optimizing = True
    reference = reference_id(system, float(config.get("half_thickness") or 1.4), False)
    if config.get("method") == "tm_reference":
        module.validate_config({**preview_config, "method": "ppm"})
        oriented, log = system, []
    else:
        module.validate_config(preview_config)
        result = module.execute(system, preview_config)
        if not result.success:
            raise RuntimeError("Orientation module reported failure")
        oriented, log = result.system, result.log

    with tempfile.TemporaryDirectory(prefix="gmxbuilder-orient-preview-") as temporary_dir:
        preview_path = Path(temporary_dir) / "viewer.pdb"
        oriented.write_viewer_pdb(preview_path)
        oriented_pdb = preview_path.read_text(encoding="utf-8")

    return {
        "status": "ok",
        "method": oriented.metadata.get(
            "_orientation_method",
            preview_config.get("method", "ppm"),
        ),
        "orientation": oriented.metadata.get("_orient_params", {}),
        "orientation_quality": oriented.metadata.get("_orientation_quality", {}),
        "oriented_pdb": oriented_pdb,
        "log": log,
        "frame": frame_data(oriented, reference),
    }
