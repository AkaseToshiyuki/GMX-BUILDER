"""Stage diagnostics distinguish chemical damage from recoverable membrane gaps."""

from __future__ import annotations

import hashlib
import json
import time


def record_stage_geometry(work, record, protocol, stage, filename):
    from gmxbuilder.io.gro import GROReader
    from gmxbuilder.modules.membrane.leaflet_identity import initial_leaflets
    from gmxbuilder.modules.membrane.lipid_equilibration import _validated_stage_geometry
    from gmxbuilder.modules.membrane.v4_trajectory import TrajectorySampler

    evidence = {
        "stage": stage,
        "time_ns": time.time_ns(),
        "coordinates": filename,
        "protocol_sha256": protocol["sha256"],
        "is_library_admission": False,
    }
    try:
        evidence["coordinate_sha256"] = hashlib.sha256((work / filename).read_bytes()).hexdigest()
        structure, groups, aliases = _validated_stage_geometry(work, record, protocol, filename)
        labels = initial_leaflets(GROReader().read(work / "ionized.gro"), structure, groups)
        evidence["chemical_identity_passed"] = True
        sampler = TrajectorySampler(
            structure, labels, aliases, protocol, record["force_field"], record["lipid_ff"]
        )
        blocks = [structure.coordinates[group["indices"]] for group in sampler.groups]
        rings = {
            group["name"]: sampler.ring_evidence(group, xyz)
            for group, xyz in zip(sampler.groups, blocks, strict=True)
            if "inositol_mappings" in group
        }
        if rings:
            evidence["inositol"] = rings
            if any(leaf["stereo_failed"] for row in rings.values() for leaf in row.values()):
                evidence["chemical_identity_passed"] = False
                raise ValueError(f"Native inositol stereochemistry failed after {stage}")
        _, passed, geometry = sampler.metrics(
            structure.box_vectors,
            blocks,
            allow_unmeasurable=True,
        )
        evidence.update(
            chemical_identity_passed=True,
            geometry_passed=passed,
            geometry=geometry,
            disposition="stage_diagnostic",
        )
    except (OSError, ValueError, RuntimeError) as exc:
        evidence.setdefault("chemical_identity_passed", False)
        evidence.update(error=str(exc), disposition="invalid_state")
        _append(work, evidence)
        raise
    _append(work, evidence)
    # In particular, an open core after NVT is diagnostic, not an immediate
    # rejection: retained POP2 controls close during NPT. Final collection and
    # admission still use their full existing geometry/statistical gates.
    return evidence


def _append(work, evidence):
    with (work / "stage-geometry.jsonl").open("a") as stream:
        stream.write(json.dumps(evidence, allow_nan=False) + "\n")
