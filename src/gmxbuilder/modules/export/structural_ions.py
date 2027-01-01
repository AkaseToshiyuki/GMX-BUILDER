"""Stage-specific restraints for selected deposited ions only."""

from __future__ import annotations

import re

from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.modules.ions.catalog import KNOWN_IONS
from gmxbuilder.modules.ions.structural import checked_ids, ion_id

_MACRO = "GMXB_INPUT_ION_FC"


def selected_atoms(system, requested):
    """Resolve original atoms after all reordering. Never select bulk salt by name."""
    try:
        wanted = checked_ids(requested)
    except ValueError as exc:
        raise ModuleConfigError(str(exc)) from exc
    selected = {}
    for component in system.component_by_kind(ComponentKind.IONS):
        if component.name == "IONS_ADDED":
            continue
        for i in component.atom_indices:
            source = system.structure.source_ids[int(i)]
            if source and (uid := ion_id(source)) in wanted:
                selected[int(i)] = uid
    if len(selected) != len(wanted) or set(selected.values()) != wanted:
        raise ModuleConfigError("A selected ion is missing or ambiguous. Review retained ions.")
    return selected


def _definitions(top_path, content, names):
    """Reuse the exact atom record of the ion library included by TopologyWriter."""
    match = re.search(r'^#include "(forcefield/ions(?:_\w+)?\.itp)"', content, re.M)
    if not match:
        raise ModuleConfigError("No bundled ion topology found for structural ions")
    text = (top_path.parent / match[1]).read_text()
    blocks = re.split(r"(?im)^\s*\[\s*moleculetype\s*\].*$", text)[1:]
    definitions = {}
    for block in blocks:
        rows = [line.partition(";")[0].strip() for line in block.splitlines()]
        rows = [line for line in rows if line]
        if not rows or rows[0].split()[0] not in names:
            continue
        name = rows[0].split()[0]
        if (
            name in definitions
            or len(rows) != 3
            or len(rows[0].split()) != 2
            or rows[1].replace(" ", "").lower() != "[atoms]"
            or len(rows[2].split()) < 7
            or rows[2].split()[0] != "1"
        ):
            raise ModuleConfigError(f"Cannot safely isolate a single atom for ion {name}")
        definitions[name] = (
            f"[ moleculetype ]\nGBI_{name} {rows[0].split()[1]}\n[ atoms ]\n{rows[2]}\n"
            f"[ position_restraints ]\n1 1 {_MACRO} {_MACRO} {_MACRO}\n"
        )
    if set(definitions) != names:
        raise ModuleConfigError("A selected ion has no validated single-atom topology")
    return "\n".join(definitions.values())


def _restrained_topology(top_path, structure, selected):
    text = top_path.read_text()
    names = {structure.resnames[i] for i in selected}
    if not names <= KNOWN_IONS:
        raise ModuleConfigError("Unsupported ion selected for restraints")
    definitions = _definitions(top_path, text, names)
    pre, system = text.split("[ system ]", 1)
    title, molecules = system.split("[ molecules ]", 1)
    # Match each coordinate-order run, including runs of the same species after water.
    indices = [i for i, name in enumerate(structure.resnames) if name in names]
    cursor = 0
    lines = []
    for line in molecules.splitlines():
        fields = line.partition(";")[0].split()
        if not fields or fields[0] not in names:
            lines.append(line)
            continue
        name, count = fields[0], int(fields[1])
        run = indices[cursor : cursor + count]
        cursor += count
        if len(run) != count or any(structure.resnames[i] != name for i in run):
            raise ModuleConfigError("Ion molecule order differs from coordinates")
        if not any(i in selected for i in run):
            lines.append(line)
            continue
        lines.append(f"#ifdef {_MACRO}")
        for i in run:
            lines.append(f"{'GBI_' if i in selected else ''}{name} 1")
        lines.extend(["#else", line, "#endif"])
    if cursor != len(indices):
        raise ModuleConfigError("Ion molecule count differs from coordinates")
    return (
        f"{pre}#ifdef {_MACRO}\n{definitions}#endif\n\n[ system ]{title}[ molecules ]"
        + "\n".join(lines)
        + "\n"
    )


def apply_ion_restraints(system, requested, top_path, written):
    selected = selected_atoms(system, requested)
    eq = [path for path in written if path.stem.startswith("equili_")]
    if len(eq) < 2:
        raise ModuleConfigError(
            "Enable at least two equilibration stages for ion restraint release"
        )
    top = _restrained_topology(top_path, system.structure, selected)
    changes = {}
    schedule = {}
    for path in written:
        text = path.read_text()
        if _MACRO in text:
            raise ModuleConfigError("Reserved structural ion macro in simulation parameters")
        if path not in eq:
            continue
        index = eq.index(path)
        force = 0.0 if path == eq[-1] else 1000.0 * (0.5**index)
        schedule[path.stem] = force
        if force:
            option = f"-D{_MACRO}={force:g}"
            pattern = r"(?im)^[ \t]*define[ \t]*=[^;\n]*"
            if re.search(pattern, text):
                text = re.sub(pattern, lambda m: m[0].rstrip() + " " + option + " ", text, count=1)
            else:
                text = f"define = {option}\n" + text
            changes[path] = text
    top_path.write_text(top)
    for path, text in changes.items():
        path.write_text(text)
    return {
        "atoms": [
            {"id": uid, "atom_number": i + 1, "species": system.structure.resnames[i]}
            for i, uid in sorted(selected.items())
        ],
        "reference": "structure/input.gro",
        "force_kJ_mol_nm2": schedule,
    }
