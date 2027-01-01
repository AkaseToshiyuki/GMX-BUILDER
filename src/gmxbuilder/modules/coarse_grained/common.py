"""Private helpers used only inside the Martini 3 module."""

from __future__ import annotations

import math
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.system import System
from gmxbuilder.io.gro import GROReader
from gmxbuilder.modules.coarse_grained.assets import (
    lipid_viewer_topologies,
    load_manifest,
)

STANDARD_PROTEIN_RESIDUES = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "HID",
    "HIE",
    "HIP",
    "HSD",
    "HSE",
    "HSP",
    "ASH",
    "GLH",
    "LYN",
    "CYX",
}


def strict_bool(config: dict, name: str, default: bool) -> bool:
    """Return a JSON boolean without accepting truthy strings or numbers."""
    value = config.get(name, default)
    if not isinstance(value, bool):
        raise ModuleConfigError(f"{name} must be true or false")
    return value


def task_step_dir(config: dict) -> Path:
    value = config.get("_step_dir")
    if not value:
        raise ModuleConfigError("Internal task step directory is missing")
    path = Path(str(value)).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def task_root(config: dict) -> Path:
    value = config.get("_task_dir")
    if not value:
        raise ModuleConfigError("Internal task directory is missing")
    return Path(str(value)).resolve()


def run_checked(
    args: list[str],
    *,
    cwd: Path,
    timeout: float = 600.0,
    native_threads: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one pinned scientific tool without a shell or inherited oversubscription."""
    if not args or not Path(args[0]).is_file():
        raise ModuleConfigError(f"Required executable is unavailable: {args[0] if args else '?'}")
    env = os.environ.copy()
    try:
        configured_threads = int(env.get("GMXBUILDER_TASK_THREADS", "1"))
    except (TypeError, ValueError):
        configured_threads = 1
    if native_threads is not None:
        configured_threads = min(configured_threads, native_threads)
    threads = str(max(1, configured_threads))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = threads
    process = subprocess.Popen(
        args,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        stdout, _stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # Martinize2 can launch DSSP and other helpers. Terminating the private
        # process group prevents timed-out Web tasks from leaving workers behind.
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.communicate(timeout=5.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            process.communicate()
        raise ModuleConfigError(
            f"{Path(args[0]).name} exceeded the {timeout:g} second limit"
        ) from exc
    result = subprocess.CompletedProcess(args, process.returncode, stdout, None)
    if result.returncode != 0:
        output = result.stdout or ""
        tail = "\n".join(output.splitlines()[-25:])
        if args[1:2] == ["grompp"]:
            # The fatal-error footer may be far below the actual MDP diagnostic.
            diagnostics = re.findall(
                r"(?m)^(?:WARNING|ERROR) \d+[^\n]*\n(?:[ \t]+[^\n]+\n?)+", output
            )
            details = [block.strip() for block in diagnostics if block.strip() not in tail]
            if details:
                tail = "\n".join(details[:5]) + "\n" + tail
        raise ModuleConfigError(
            f"{Path(args[0]).name} failed with exit code {result.returncode}:\n{tail}"
        )
    return result


def martinize_executable() -> Path:
    candidate = Path(sys.executable).with_name("martinize2")
    if candidate.is_file():
        return candidate
    found = shutil.which("martinize2")
    if found:
        return Path(found)
    raise ModuleConfigError("Martinize2 is not installed in the GMXBUILDER environment")


def normalize_composition(value: object, *, label: str) -> list[dict]:
    """Validate a leaflet composition and normalize positive ratios."""
    if not isinstance(value, list) or not value:
        raise ModuleConfigError(f"{label} leaflet must contain at least one lipid")
    manifest = load_manifest()["lipids"]
    merged: dict[str, float] = defaultdict(float)
    for entry in value:
        if not isinstance(entry, dict):
            raise ModuleConfigError(f"{label} leaflet entries must be objects")
        name = str(entry.get("name", "")).strip().upper()
        if name not in manifest:
            raise ModuleConfigError(
                f"{name or 'Unnamed lipid'} is unavailable in the validated Martini 3 bundle"
            )
        try:
            ratio = float(entry.get("ratio", 0.0))
        except (TypeError, ValueError) as exc:
            raise ModuleConfigError(f"{label} {name} ratio must be numeric") from exc
        if not math.isfinite(ratio) or ratio <= 0:
            raise ModuleConfigError(f"{label} {name} ratio must be positive")
        merged[name] += ratio
    total = sum(merged[name] for name in sorted(merged))
    if not math.isfinite(total):
        raise ModuleConfigError(f"{label} leaflet ratio total must be finite")
    return [
        {"name": name, "ratio": ratio / total, **manifest[name]}
        for name, ratio in sorted(merged.items())
    ]


def weighted_apl(upper: list[dict], lower: list[dict]) -> float:
    values = upper + lower
    return float(sum(item["ratio"] * item["apl_nm2"] for item in values) / 2.0)


def coby_lipid_tokens(entries: list[dict]) -> list[str]:
    tokens: list[str] = []
    for entry in entries:
        ratio = max(1, int(round(float(entry["ratio"]) * 1000)))
        suffix = ":params:default" if entry["builder_params"] == "default" else ""
        tokens.append(f"lipid:{entry['name']}:{ratio}{suffix}")
    return tokens


def write_cg_viewer_pdb(system: System, path: Path, *, task_dir: Path) -> None:
    """Write CG coordinates with authoritative protein and lipid connections.

    Martini bead separations are commonly longer than atomistic covalent-bond
    guessing thresholds.  A coordinate-only PDB therefore appears as isolated
    beads in browser viewers even though the simulation topology is intact.
    Martinize2 and the bundled lipid ITP files already contain the correct
    connection graphs.  Retain those graphs after coordinate transformations
    instead of reconstructing bonds by distance.
    """
    system.write_viewer_pdb(path)
    if system.num_atoms > 99999:
        return

    root = Path(task_dir).resolve()
    relative_sources = [
        system.metadata.get("cg_connectivity_pdb"),
        # Checkpoints created before the dedicated metadata key still have the
        # authoritative task-private Martinize2 output at this stable path.
        "steps/cg_mapping/martinize/cg_protein.pdb",
        system.metadata.get("cg_protein_pdb"),
    ]
    source_lines: list[str] | None = None
    for value in relative_sources:
        if not value:
            continue
        raw_candidate = root / str(value)
        if raw_candidate.is_symlink():
            continue
        candidate = raw_candidate.resolve()
        if candidate != root and root in candidate.parents and candidate.is_file():
            candidate_lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
            if any(line.startswith("CONECT") for line in candidate_lines):
                source_lines = candidate_lines
                break
    connections: set[tuple[int, int]] = set()
    if source_lines is not None:
        atom_serials: list[int] = []
        source_connections: list[list[int]] = []
        for line in source_lines:
            record = line[:6].strip()
            if record in {"ATOM", "HETATM"}:
                try:
                    atom_serials.append(int(line[6:11]))
                except ValueError:
                    atom_serials = []
                    break
            elif record == "CONECT":
                try:
                    serials = [int(value) for value in line[6:].split()]
                except ValueError:
                    source_connections = []
                    break
                if len(serials) >= 2:
                    source_connections.append(serials)

        protein_atoms = len(atom_serials)
        protein_indices = sorted(
            {
                int(index)
                for component in system.components
                if component.kind == ComponentKind.PROTEIN
                for index in component.atom_indices
            }
        )
        if (
            source_connections
            and atom_serials == list(range(1, protein_atoms + 1))
            and protein_atoms <= system.num_atoms
            and protein_indices[:protein_atoms] == list(range(protein_atoms))
            and all(
                1 <= serial <= protein_atoms for serials in source_connections for serial in serials
            )
        ):
            for serials in source_connections:
                source = serials[0]
                for target in serials[1:]:
                    if source != target:
                        connections.add(tuple(sorted((source, target))))

    lipid_topologies = lipid_viewer_topologies()
    for component in system.components:
        if component.kind != ComponentKind.MEMBRANE:
            continue
        current_key: tuple[str, int, str] | None = None
        residue_indices: list[int] = []

        def add_lipid_residue() -> None:
            if not residue_indices:
                return
            first = residue_indices[0]
            name = str(system.structure.resnames[first]).strip().upper()
            topology = lipid_topologies.get(name)
            if topology is None:
                return
            observed = tuple(
                str(system.structure.atom_names[index]).strip().upper() for index in residue_indices
            )
            if observed != topology["atom_names"]:
                return
            for local_a, local_b in topology["edges"]:
                if local_a <= len(residue_indices) and local_b <= len(residue_indices):
                    serial_a = residue_indices[local_a - 1] + 1
                    serial_b = residue_indices[local_b - 1] + 1
                    connections.add(tuple(sorted((serial_a, serial_b))))

        for raw_index in sorted(int(index) for index in component.atom_indices):
            key = (
                str(system.structure.resnames[raw_index]).strip().upper(),
                int(system.structure.resids[raw_index]),
                str(system.structure.chain_ids[raw_index]),
            )
            if current_key is not None and key != current_key:
                add_lipid_residue()
                residue_indices = []
            current_key = key
            residue_indices.append(raw_index)
        add_lipid_residue()

    if not connections:
        return

    adjacency: dict[int, list[int]] = defaultdict(list)
    for source, target in sorted(connections):
        adjacency[source].append(target)
    connect_lines: list[str] = []
    for source, targets in sorted(adjacency.items()):
        for offset in range(0, len(targets), 4):
            connect_lines.append(
                f"CONECT{source:5d}"
                + "".join(f"{target:5d}" for target in targets[offset : offset + 4])
            )

    viewer_lines = path.read_text(encoding="utf-8").splitlines()
    end_index = next(
        (index for index, line in enumerate(viewer_lines) if line.strip() == "END"),
        len(viewer_lines),
    )
    viewer_lines[end_index:end_index] = connect_lines
    path.write_text("\n".join(viewer_lines) + "\n", encoding="utf-8")


def molecule_types_from_topology(text: str) -> list[str]:
    names: list[str] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip().replace(" ", "").lower() != "[moleculetype]":
            continue
        for candidate in lines[index + 1 :]:
            candidate = candidate.split(";", 1)[0].strip()
            if candidate:
                names.append(candidate.split()[0])
                break
    return names


def molecules_table(text: str) -> list[tuple[str, int]]:
    entries: list[tuple[str, int]] = []
    active = False
    for line in text.splitlines():
        stripped = line.split(";", 1)[0].strip()
        if stripped.startswith("["):
            active = stripped.replace(" ", "").lower() == "[molecules]"
            continue
        if not active or not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 2 or not fields[1].isascii() or not fields[1].isdigit():
            raise ModuleConfigError(f"Invalid Martini molecule count: {stripped}")
        entries.append((fields[0], int(fields[1])))
    return entries


def mapped_molecules(texts: dict[str, str], structure) -> list[str]:
    """Match the ordered Martinize master to definitions and coordinate blocks."""
    definitions: dict[str, list[tuple[str, str]]] = {}
    for filename, text in texts.items():
        if not filename.endswith(".itp"):
            continue
        section = name = ""
        for line in text.splitlines():
            row = line.partition(";")[0].strip()
            if not row or row.startswith("#"):
                continue
            if row.startswith("["):
                section = row.strip("[] ").strip().lower()
                continue
            fields = row.split()
            if section == "moleculetype":
                name = fields[0]
                if name in definitions:
                    raise ModuleConfigError(f"Duplicate mapped molecule definition {name}")
                definitions[name] = []
                section = ""
            elif section == "atoms":
                if not name or len(fields) < 5 or fields[0] != str(len(definitions[name]) + 1):
                    raise ModuleConfigError(f"Invalid mapped atom order in {filename}")
                definitions[name].append((fields[3], fields[4]))

    ordered = []
    offset = 0
    for name, count in molecules_table(texts.get("protein.top", "")):
        beads = definitions.get(name)
        if not beads or count <= 0 or offset + count * len(beads) > structure.num_atoms:
            raise ModuleConfigError(f"Invalid mapped molecule type or count for {name}")
        for _ in range(count):
            for residue, atom in beads:
                if (structure.resnames[offset].strip(), structure.atom_names[offset].strip()) != (
                    residue,
                    atom,
                ):
                    raise ModuleConfigError(
                        f"Mapped protein bead order differs from {name} at bead {offset + 1}"
                    )
                offset += 1
            ordered.append(name)
    if not ordered or offset != structure.num_atoms:
        raise ModuleConfigError("Mapped protein.top does not account for all protein beads")
    return ordered


def molecule_type_atoms(texts: Iterable[str]):
    """Parse the explicit atom tables emitted by Martinize, never infer absent charges."""
    tables = {}
    for text in texts:
        name = section = ""
        for raw in str(text).splitlines():
            line = raw.partition(";")[0].strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                if section == "moleculetype":
                    raise ModuleConfigError("Missing Martini molecule definition")
                section = line.strip("[] ").strip().lower()
                continue
            fields = line.split()
            if section == "moleculetype":
                name = fields[0]
                if len(fields) != 2 or not fields[1].isdigit() or name in tables:
                    raise ModuleConfigError(f"Invalid or duplicate Martini molecule {name}")
                tables[name] = []
                section = ""
            elif section == "atoms":
                if not name or len(fields) < 7 or fields[0] != str(len(tables[name]) + 1):
                    raise ModuleConfigError(f"Invalid Martini atom order or columns in {name}")
                try:
                    charge = float(fields[6])
                    if not np.isfinite(charge):
                        raise ValueError
                except ValueError as exc:
                    raise ModuleConfigError(
                        f"Invalid Martini atom charge in {name} at bead {fields[0]}"
                    ) from exc
                tables[name].append((fields[3], fields[4], charge))
        if section == "moleculetype":
            raise ModuleConfigError("Missing Martini molecule definition")
    if any(not rows for rows in tables.values()):
        raise ModuleConfigError("Empty Martini molecule atom table")
    return tables


def molecule_type_charges(texts: Iterable[str]) -> dict[str, float]:
    return {name: sum(q for _, _, q in rows) for name, rows in molecule_type_atoms(texts).items()}


def verify_martini_topology(system, text):
    """Check the full ordered GRO stream, including exports without MDPs."""
    tables = molecule_type_atoms((system.metadata.get("cg_topology_texts") or {}).values())
    beads = {name: [(r, a) for r, a, _ in rows] for name, rows in tables.items()}
    charges = {name: sum(q for _, _, q in rows) for name, rows in tables.items()}
    standard = {"W": 0.0, "NA": 1.0, "CL": -1.0}
    lipids = lipid_viewer_topologies()
    if set(tables).intersection(standard.keys() | lipids.keys()):
        raise ModuleConfigError("Conflicting Martini molecule definitions")
    structure = system.structure
    offset = 0
    net = 0.0
    for name, count in molecules_table(text):
        if name in standard:
            block = [(name, name)]
            charge = standard[name]
        elif name in lipids:
            block = [(name, a) for a in lipids[name]["atom_names"]]
            charge = float(load_manifest()["lipids"][name]["charge"])
        elif name in tables:
            block = beads[name]
            charge = charges[name]
        else:
            raise ModuleConfigError(f"Cannot verify final net charge for molecule type(s): {name}")
        if not block or count > (structure.num_atoms - offset) // len(block):
            raise ModuleConfigError(f"Martini topology/GRO count mismatch at {name}")
        net += charge * count
        for _ in range(count):
            for residue, atom in block:
                if (structure.resnames[offset].strip(), structure.atom_names[offset].strip()) != (
                    residue,
                    atom,
                ):
                    raise ModuleConfigError(
                        f"Martini topology/GRO order mismatch for {name} at bead {offset + 1}"
                    )
                offset += 1
    if not offset or offset != structure.num_atoms:
        raise ModuleConfigError("Martini topology does not account for all GRO beads")
    if not np.isfinite(net) or abs(net) > 1e-4:
        raise ModuleConfigError(f"Final Martini system is not neutral (net charge {net:+.4f} e)")
    return net


def topology_texts_from_dir(directory: Path) -> dict[str, str]:
    allowed = {".itp", ".top"}
    result: dict[str, str] = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in allowed:
            result[path.name] = path.read_text(encoding="utf-8", errors="strict")
    return result


def write_topology_texts(texts: dict[str, str], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, text in sorted(texts.items()):
        if Path(name).name != name or not re.fullmatch(r"[A-Za-z0-9_.+-]+", name):
            raise ModuleConfigError(f"Unsafe topology filename in checkpoint: {name!r}")
        path = directory / name
        path.write_text(str(text), encoding="utf-8")
        written.append(path)
    return written


def system_from_gro(path: Path, topology_text: str, *, metadata: dict) -> System:
    structure = GROReader().read(path)
    lipids = set(load_manifest()["lipids"])
    groups: dict[ComponentKind, list[int]] = defaultdict(list)
    for index, resname in enumerate(structure.resnames):
        name = str(resname).strip().upper()
        if name in lipids:
            groups[ComponentKind.MEMBRANE].append(index)
        elif name == "W":
            groups[ComponentKind.SOLVENT].append(index)
        elif name in {"NA", "CL"}:
            groups[ComponentKind.IONS].append(index)
        elif name in STANDARD_PROTEIN_RESIDUES:
            groups[ComponentKind.PROTEIN].append(index)
        else:
            groups[ComponentKind.UNKNOWN].append(index)

    # GRO has no chain column. Restore the original identities after COBY order verification.
    protein_rows = metadata.get("cg_protein_chains")
    if protein_rows is not None:
        if len(groups[ComponentKind.PROTEIN]) != len(protein_rows):
            raise ModuleConfigError("Mapped protein bead count changed during construction")
        for index, chain in zip(groups[ComponentKind.PROTEIN], protein_rows, strict=True):
            structure.chain_ids[index] = chain
    components: list[Component] = []
    labels = {
        ComponentKind.PROTEIN: "CG Protein",
        ComponentKind.MEMBRANE: "Martini 3 Membrane",
        ComponentKind.SOLVENT: "Martini Water",
        ComponentKind.IONS: "Martini Ions",
        ComponentKind.UNKNOWN: "Unclassified CG Beads",
    }
    molecule_counts: Counter[str] = Counter()
    for molecule_name, count in molecules_table(topology_text):
        molecule_counts[molecule_name] += count
    for kind, indices in groups.items():
        if not indices:
            continue
        component_metadata: dict = {}
        if kind == ComponentKind.SOLVENT:
            component_metadata = {
                "water_model": "W",
                "n_molecules": int(molecule_counts.get("W", len(indices))),
            }
        elif kind == ComponentKind.IONS:
            counts = {
                name: int(molecule_counts[name])
                for name in ("NA", "CL")
                if molecule_counts.get(name, 0)
            }
            component_metadata = {
                "n_molecules": int(sum(counts.values()) or len(indices)),
                "counts": counts,
            }
        elif kind == ComponentKind.MEMBRANE:
            counts = {
                name: int(molecule_counts[name])
                for name in sorted(lipids)
                if molecule_counts.get(name, 0)
            }
            component_metadata = {
                "n_molecules": int(sum(counts.values())),
                "counts": counts,
            }
        components.append(
            Component(
                name=labels[kind],
                kind=kind,
                atom_indices=np.asarray(indices, dtype=np.int64),
                metadata=component_metadata,
            )
        )
    metadata = dict(metadata)
    metadata["cg_molecule_counts"] = dict(molecule_counts)
    metadata["resolution"] = "coarse-grained"
    metadata["force_field"] = "martini3"
    return System(structure=structure, components=components, metadata=metadata)


def rotation_matrix(x_deg: float, y_deg: float, z_deg: float) -> np.ndarray:
    x, y, z = np.radians([x_deg, y_deg, z_deg])
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    # COBY MOLECULE.rotate_coords multiplies Rx, Ry and Rz in this order.
    return rx @ ry @ rz
