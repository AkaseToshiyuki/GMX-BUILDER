"""What was built, from what, and how -- recorded as the build happens.

A finished package says what the system *is*. It did not say how it came to
be: which pH the protonation used, which orientation method placed the
protein, how many lipids were asked for against how many were delivered, or
how long any of it took. Reproducing a system, or checking someone else's,
meant asking the person who built it.

Each step records the configuration it was given and the metrics it produced
into ``system.metadata['provenance']``, which rides along in the checkpoint
and reaches the exporter with the system it describes. The exporter turns it
into ``manifest.json``.

**The manifest is not a report about the build; it is the build.** Its
``modules`` block is the configuration the modules actually received, in the
schema ``PipelineConfig`` already reads, so replaying is::

    gmxbuilder build -c manifest.json

``PipelineConfig`` ignores keys it does not define, which is what lets the
provenance record travel in the same file as the configuration that produced
it -- one file to archive, one file to hand a reviewer, and no second copy to
drift out of step with the first.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: Where the record lives on the system it describes.
PROVENANCE_KEY = "provenance"

#: Bumped when the manifest's shape changes in a way a reader must notice.
MANIFEST_VERSION = 1

#: Injected by the step runner so a module can find its own working
#: directories. They name locations on the machine that ran the build and mean
#: nothing to anyone replaying it, so they never enter the record.
_INTERNAL_CONFIG_KEYS = frozenset(
    {
        "_task_dir",
        "_step_dir",
        "output_dir",
        "pdb",
        "task_id",
    }
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def portable_ligand_provenance(value):
    """Use replay input names and actual package member names in distributed records."""
    if isinstance(value, list):
        return [portable_ligand_provenance(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key == "cgenff_parameters" and isinstance(item, dict):
            result[key] = {
                ligand: {
                    field: _ligand_input_name(ligand, path)
                    if field in {"mol2_path", "str_path"}
                    else path
                    for field, path in package.items()
                }
                if isinstance(package, dict)
                else package
                for ligand, package in item.items()
            }
        elif key == "charmm_compat_mol2" and isinstance(item, dict):
            result[key] = {name: _ligand_input_name(name, path) for name, path in item.items()}
        elif key == "ligand_parameters" and isinstance(item, dict):
            result[key] = {}
            for name, entry in item.items():
                entry = dict(entry) if isinstance(entry, dict) else entry
                if isinstance(entry, dict):
                    for field, suffix in (
                        ("itp_path", ".itp"),
                        ("atomtypes_path", "_atomtypes.itp"),
                    ):
                        if field in entry:
                            entry[field] = f"topology/{Path(name).name}{suffix}"
                result[key][name] = entry
        else:
            result[key] = portable_ligand_provenance(item)
    return result


def _ligand_input_name(name, path):
    if isinstance(path, str):
        return f"./ligand-inputs/{Path(name).name}/{Path(path).name}"
    return path


EXTERNAL_LIGAND_NOTE = (
    "Ligand input MOL2/STR files are supplied separately by the user. "
    "For replay, place the originals at the ligand-inputs paths shown in manifest.json. "
    "Where recorded, verify their SHA-256 digests."
)


def describe_external_ligand_inputs(manifest: dict) -> None:
    """Declare replay inputs separately from shipped files, including known digests."""
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        return
    inputs = {}
    for step in provenance.get("steps", []):
        config = step.get("inputs") or {}
        paths = list((config.get("charmm_compat_mol2") or {}).values())
        for package in (config.get("cgenff_parameters") or {}).values():
            paths.extend(package.values())
        digests = step.get("ligand_input_sha256", {})
        for path in paths:
            if isinstance(path, str) and path.startswith("./ligand-inputs/"):
                inputs[path] = {"filename": Path(path).name, "bundled": False}
                if path in digests:
                    inputs[path]["sha256"] = digests[path]
    if inputs:
        provenance["external_ligand_inputs"] = inputs


def replayable_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return one step's configuration with host-specific keys removed.

    Anything private (a leading underscore) or naming a location on the build
    machine is dropped. What remains is the scientific request: the pH, the
    lipid composition, the ion concentration -- the values that decide what
    gets built rather than where it lands.
    """
    return portable_ligand_provenance(
        {
            key: value
            for key, value in config.items()
            if not str(key).startswith("_") and str(key) not in _INTERNAL_CONFIG_KEYS
        }
    )


def _record(system) -> dict[str, Any]:
    record = system.metadata.get(PROVENANCE_KEY)
    if not isinstance(record, dict):
        record = {"steps": []}
        system.metadata[PROVENANCE_KEY] = record
    if not isinstance(record.get("steps"), list):
        record["steps"] = []
    return record


def adopt_task_context(system, task_dir: Path | str | None) -> None:
    """Record when the task was created and what was uploaded into it.

    Read from the task's own ``state.json`` rather than passed down through
    every module signature. A command-line build has no such file and simply
    contributes nothing here, which is why this never raises: an absent task
    context makes the record smaller, not wrong.
    """
    if task_dir is None:
        return
    record = _record(system)
    if "task" in record:
        return
    state_file = Path(task_dir) / "state.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(state, dict):
        return
    context = {
        key: state[key]
        for key in ("created_at", "original_filename", "uploaded_structure_name", "task_type_id")
        if isinstance(state.get(key), str)
    }
    task_type = state.get("task_type")
    if isinstance(task_type, dict) and isinstance(task_type.get("id"), str):
        context.setdefault("task_type_id", task_type["id"])
    if context:
        record["task"] = context


def record_step(
    system,
    step_name: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    elapsed_s: float,
    *,
    cli_inputs: bool = False,
) -> None:
    """Record one completed step, replacing any earlier record of it.

    A user can re-run a step with different settings; the record must show the
    configuration that produced the checkpoint on disk, not the first one
    tried. Order follows first execution so the list still reads as the
    pipeline.
    """
    record = _record(system)
    # The only place the uploaded file's identity is knowable. `config["pdb"]`
    # is a path on the build machine and is stripped from the record a line
    # later, so if the digest is not taken here it cannot be taken at all.
    source = config.get("pdb")
    if source and "input_structure" not in record:
        path = Path(str(source))
        if path.is_file():
            identity: dict[str, Any] = {"filename": path.name, "bytes": path.stat().st_size}
            digest = sha256_of(path)
            if digest:
                identity["sha256"] = digest
            record["input_structure"] = identity

    entry = {
        "step": step_name,
        "completed_at": _now(),
        "elapsed_s": round(float(elapsed_s), 2),
        "config": replayable_config(config),
        "metrics": portable_ligand_provenance(metrics),
    }
    # Web inputs must be server-resolved task files. CLI users supply local paths.
    # A replay may supply their originals under the portable names in its config.
    if step_name == "forcefield" and (cli_inputs or config.get("_task_dir")):
        root = None if cli_inputs else Path(config["_task_dir"]).resolve()
        inputs = {}
        backend = str(config.get("ligand_ff", "")).lower()
        if backend == "cgenff":
            for name, package in config.get("cgenff_parameters", {}).items():
                for source in package.values():
                    inputs[_ligand_input_name(name, source)] = source
        elif backend in {"gaff2", "charmm_compat"}:
            for name, source in config.get("charmm_compat_mol2", {}).items():
                inputs[_ligand_input_name(name, source)] = source
        digests = {}
        for portable, source in inputs.items():
            path = Path(source).resolve()
            if (root is None or path.is_relative_to(root)) and path.is_file():
                digest = sha256_of(path)
                if digest:
                    digests[portable] = digest
        if digests:
            entry["ligand_input_sha256"] = digests
    for index, existing in enumerate(record["steps"]):
        if isinstance(existing, dict) and existing.get("step") == step_name:
            record["steps"][index] = entry
            return
    record["steps"].append(entry)


def file_inventory(root: Path, members: list[Path] | None = None) -> list[dict[str, Any]]:
    """List every file in the finished package with its size.

    Sizes are what a user checks a download against, and the archive itself is
    excluded: it contains the very listing being written, so its size cannot
    be known before it exists.
    """
    root = Path(root).resolve()
    entries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*") if members is None else members):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix == ".zip":
            continue
        item = {"path": path.resolve().relative_to(root).as_posix(), "bytes": path.stat().st_size}
        if path.suffix == ".mdp":
            # Per-replica stage files can differ even when their byte counts match.
            item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(item)
    return entries


def write_package_manifest(root: Path, manifest: dict, members: list[Path]) -> Path:
    """Record only the final payload, excluding this self-referential inventory."""
    files = file_inventory(root, members)
    manifest["provenance"].update(files=files, total_bytes=sum(item["bytes"] for item in files))
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return path.resolve()


def sha256_of(path: Path) -> str | None:
    """Return a file's SHA-256, or None when it cannot be read.

    The input structure is not shipped inside the package -- it is the user's
    own file and may carry terms this project cannot redistribute -- so the
    digest is what lets a replay prove it started from the same coordinates.
    """
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def build_manifest(
    system,
    *,
    system_name: str,
    seed: int,
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the replayable manifest for a finished system."""
    from gmxbuilder.__version__ import VERSION

    record = _record(system)
    steps = [
        portable_ligand_provenance(entry) for entry in record["steps"] if isinstance(entry, dict)
    ]
    modules = {
        str(entry["step"]): entry.get("config", {})
        for entry in steps
        if isinstance(entry.get("step"), str)
    }
    build_seconds = round(sum(float(entry.get("elapsed_s", 0.0)) for entry in steps), 2)

    provenance: dict[str, Any] = {
        "gmxbuilder_version": VERSION,
        "exported_at": _now(),
        "build_duration_s": build_seconds,
        "steps": [
            {
                "step": entry.get("step"),
                "completed_at": entry.get("completed_at"),
                "elapsed_s": entry.get("elapsed_s"),
                "inputs": entry.get("config", {}),
                "outputs": entry.get("metrics", {}),
                **(
                    {"ligand_input_sha256": entry["ligand_input_sha256"]}
                    if "ligand_input_sha256" in entry
                    else {}
                ),
            }
            for entry in steps
        ],
        "files": files,
        "total_bytes": sum(int(entry.get("bytes", 0)) for entry in files),
    }
    task = record.get("task")
    if isinstance(task, dict) and task:
        provenance["task"] = task
    input_structure = record.get("input_structure")
    if isinstance(input_structure, dict) and input_structure:
        provenance["input_structure"] = input_structure
        # The uploaded coordinates are not in the package, so `modules.input`
        # cannot name a file that exists. It names the file the user must
        # supply -- under its original name, beside the manifest -- and the
        # digest in `provenance.input_structure` is what proves they supplied
        # the right one. Without this the replay config would have no input at
        # all, which is the one thing it cannot do without.
        filename = input_structure.get("filename")
        if filename:
            modules.setdefault("input", {})["pdb"] = f"./{filename}"

    manifest = {
        "gmxbuilder_manifest_version": MANIFEST_VERSION,
        "system_name": system_name,
        "seed": int(seed),
        "output_dir": "./output",
        "modules": modules,
        "provenance": provenance,
    }
    if system.metadata.get("pocket_hydrogens"):
        provenance["pocket_hydrogens"] = system.metadata["pocket_hydrogens"]
    describe_external_ligand_inputs(manifest)
    return manifest


def resolve_manifest_inputs(path: Path, data: dict, modules: dict) -> None:
    """Bind a distributed manifest to its original files before any build starts."""
    if data.get("replayable") is False:
        raise ValueError("This package is not replayable with gmxbuilder build")
    if data.get("gmxbuilder_manifest_version") != MANIFEST_VERSION:
        raise ValueError("Unsupported GMXBUILDER manifest version")
    if not data.get("pipeline_type") or "export" not in modules or "topology" not in modules:
        raise ValueError("Incomplete manifest: pipeline_type, topology and export are required")
    provenance = data.get("provenance")
    if not isinstance(provenance, dict) or not provenance.get("gmxbuilder_version"):
        raise ValueError("Incomplete manifest: missing build provenance")
    root = path.resolve().parent

    def resolve(name, identity):
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("Expected a relative replay input name")
        candidate = (root / name).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"Replay input outside manifest directory: {name}")
        expected = identity.get("sha256")
        # Older CLI usage ran from the directory containing the original
        # structure. Accept that copy only if its digest proves its identity.
        if not candidate.exists() and expected:
            local = Path(name)
            if local.is_file() and sha256_of(local) == expected:
                return str(local.resolve())
        if not candidate.is_file():
            raise ValueError(f"Place the original input beside the manifest at {name}")
        if expected and sha256_of(candidate) != expected:
            raise ValueError(f"SHA-256 mismatch for replay input {name}")
        return str(candidate)

    if data["pipeline_type"] != "pure-membrane" or "input" in modules:
        identity = provenance.get("input_structure") or {}
        if not identity.get("sha256") or "input" not in modules:
            raise ValueError("Incomplete manifest: missing input structure or SHA-256")
        modules["input"]["pdb"] = resolve(modules["input"].get("pdb"), identity)
    if data["pipeline_type"] == "pure-membrane" and "membrane" not in modules:
        raise ValueError("Incomplete manifest: missing membrane configuration")
    ff = modules.get("forcefield", {})
    identities = provenance.get("external_ligand_inputs", {})
    ligand_paths = ff.get("charmm_compat_mol2", {})
    for ligand, name in ligand_paths.items():
        ligand_paths[ligand] = resolve(name, identities.get(name, {}))
    for package in ff.get("cgenff_parameters", {}).values():
        for key in ("str_path", "mol2_path"):
            if key in package:
                name = package[key]
                package[key] = resolve(name, identities.get(name, {}))


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_format_value(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, separators=(",", ":"), default=str)
    return str(value)


def readable_summary(system) -> str:
    """Render the record as the prose block that goes into README.txt.

    The same facts as ``manifest.json``, for a person rather than a program:
    what was asked for at each step, what came out, and how long it took.
    Per-file sizes are deliberately left to the manifest -- this file is
    written before the inventory can be taken, and a size list is something
    you check with a program anyway.
    """
    record = _record(system)
    steps = [
        portable_ligand_provenance(entry) for entry in record["steps"] if isinstance(entry, dict)
    ]
    lines: list[str] = []
    pocket = system.metadata.get("pocket_hydrogens")
    if pocket:
        lines.append(
            "  Protein–ligand short contacts before solvation: "
            f"{pocket['before']['count']} -> {pocket['after']['count']}. "
            f"Hydrogen groups rotated: {len(pocket['rotations'])}."
        )
        if pocket["after"]["count"]:
            lines.append(
                "  Review remaining contacts in manifest.json (provenance.pocket_hydrogens) "
                "and verify energy minimization before equilibration."
            )
    if not steps:
        lines.append("  (this system was not built through the step pipeline)")
        return "\n".join(lines)

    task = record.get("task")
    if isinstance(task, dict):
        if task.get("created_at"):
            lines.append(f"  Uploaded:    {task['created_at']}")
        if task.get("original_filename"):
            lines.append(f"  Input file:  {task['original_filename']}")
        if task.get("task_type_id"):
            lines.append(f"  Workflow:    {task['task_type_id']}")
    total = sum(float(entry.get("elapsed_s", 0.0)) for entry in steps)
    lines.append(f"  Build time:  {total:.1f} s across {len(steps)} steps")
    lines.append("")

    for entry in steps:
        lines.append(f"  {entry.get('step', '?')}  ({entry.get('elapsed_s', 0)} s)")
        config = entry.get("config") or {}
        if config:
            lines.append("      requested:")
            for key in sorted(config):
                lines.append(f"        {key} = {_format_value(config[key])}")
        metrics = entry.get("metrics") or {}
        produced = [
            (key, metrics[key]) for key in ("num_atoms", "box_dimensions_nm") if key in metrics
        ]
        components = metrics.get("components")
        if produced or components:
            lines.append("      produced:")
        for key, value in produced:
            lines.append(f"        {key} = {_format_value(value)}")
        if isinstance(components, list):
            for component in components:
                if not isinstance(component, dict):
                    continue
                count = component.get("n_molecules")
                suffix = f", {count} molecules" if count is not None else ""
                lines.append(
                    f"        {component.get('name')} "
                    f"({component.get('kind')}): {component.get('n_atoms')} atoms{suffix}"
                )
        lines.append("")
    if any(
        step.get("config", {}).get(key)
        for step in steps
        for key in ("cgenff_parameters", "charmm_compat_mol2")
    ):
        lines.append(EXTERNAL_LIGAND_NOTE)
    return "\n".join(lines).rstrip()
