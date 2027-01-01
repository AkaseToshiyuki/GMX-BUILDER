"""Ion properties and force-field compatibility helpers."""

from __future__ import annotations

import re
from pathlib import Path

from gmxbuilder.core.exceptions import ModuleConfigError

ION_PROPERTIES: dict[str, dict[str, float]] = {
    "NA": {"charge": 1.0, "mass": 22.99, "vdw": 0.116},
    "K": {"charge": 1.0, "mass": 39.10, "vdw": 0.152},
    "CS": {"charge": 1.0, "mass": 132.91, "vdw": 0.167},
    "LI": {"charge": 1.0, "mass": 6.94, "vdw": 0.090},
    "CA": {"charge": 2.0, "mass": 40.08, "vdw": 0.114},
    "ZN": {"charge": 2.0, "mass": 65.38, "vdw": 0.118},
    "MG": {"charge": 2.0, "mass": 24.31, "vdw": 0.086},
    "CL": {"charge": -1.0, "mass": 35.45, "vdw": 0.167},
    "BR": {"charge": -1.0, "mass": 79.90, "vdw": 0.183},
    "I": {"charge": -1.0, "mass": 126.90, "vdw": 0.198},
}

KNOWN_IONS = frozenset(ION_PROPERTIES)
KNOWN_CATIONS = frozenset(name for name, item in ION_PROPERTIES.items() if item["charge"] > 0)
KNOWN_ANIONS = frozenset(name for name, item in ION_PROPERTIES.items() if item["charge"] < 0)


def ion_charge(name: str) -> int:
    return int(ION_PROPERTIES[name.upper()]["charge"])


def force_field_ion_file(force_field: str, water_model: str) -> Path | None:
    """Return the bundled ion topology selected by :class:`TopologyWriter`."""
    base = Path(__file__).resolve().parents[2] / "data" / "forcefields"
    ff_name = force_field.strip().lower()
    directory = next(
        (item for item in (base / ff_name, base / f"{ff_name}.ff") if item.is_dir()),
        None,
    )
    if directory is None:
        return None
    per_water = directory / f"ions_{water_model.strip().lower()}.itp"
    generic = directory / "ions.itp"
    return per_water if per_water.is_file() else generic if generic.is_file() else None


def molecule_types_in_itp(path: Path) -> set[str]:
    """Check monatomic ion records in the actual default ITP macro state."""
    from gmxbuilder.modules.forcefield.protein_templates import _parameter_lines

    atoms: dict[str, list[list[str]]] = {}
    section = name = ""
    for line in _parameter_lines(path, set()):
        if line.startswith("["):
            section = line.strip("[] ").lower()
        elif section == "moleculetype":
            name = line.split()[0].upper()
            atoms.setdefault(name, [])
        elif section == "atoms" and name in KNOWN_IONS:
            atoms[name].append(line.split())

    for name in atoms.keys() & KNOWN_IONS:
        rows = atoms[name]
        # Some CHARMM ports spell the Ca and Cs atom/residue names Cal and Ces.
        aliases = {name, {"CA": "CAL", "CS": "CES"}.get(name, name)}
        if (
            len(rows) != 1
            or len(rows[0]) < 7
            or rows[0][3].upper() not in aliases
            or rows[0][4].upper() not in aliases
            or float(rows[0][6]) != ion_charge(name)
        ):
            raise ModuleConfigError(
                f"{path.name} does not define one {name} atom with charge {ion_charge(name):+d} e"
            )
    return set(atoms)


def validate_ion_identities(structure, indices) -> None:
    """Check retained monatomic sites against PDB/mmCIF deposition evidence."""
    from gmxbuilder.io.residue_identity import clean_identifier

    info = structure.source_info
    documents = info.get("documents", [info])
    residues = set()
    for index in indices:
        name = structure.resnames[index].strip().upper()
        if name not in KNOWN_IONS:
            continue  # Checked separately against the chosen force field.
        uid = structure.source_ids[index]
        record = next(
            (doc["atoms"][uid] for doc in documents if uid and uid in doc.get("atoms", {})),
            {},
        )
        chain = record.get(
            "author_chain", record.get("_atom_site.auth_asym_id", structure.chain_ids[index])
        )
        resid = record.get("resid", record.get("_atom_site.auth_seq_id", structure.resids[index]))
        insertion = clean_identifier(
            record.get("icode", record.get("_atom_site.pdbx_PDB_ins_code"))
        )
        source = record.get("source_line", record.get("_atom_site.id", index + 1))
        location = (
            f"Retained ion {name} at {chain or '?'}:{resid}{insertion} (source record {source})"
        )
        instruction = "Correct the source record or exclude this ion."
        if uid:
            key = (uid.partition(":")[0], structure.chain_ids[index], structure.resids[index])
            if key in residues:
                raise ModuleConfigError(f"{location} is not a single-atom residue. {instruction}")
            residues.add(key)

        deposited = record.get("element", record.get("_atom_site.type_symbol"))
        for value in (deposited, structure.elements[index]):
            element = clean_identifier(value).upper()
            if element and element != name:
                raise ModuleConfigError(
                    f"{location} has conflicting element {element}. {instruction}"
                )
        raw = clean_identifier(
            record.get("formal_charge", record.get("_atom_site.pdbx_formal_charge"))
        )
        if not raw:
            continue
        # PDB uses a trailing sign (2+), mmCIF normally uses a signed integer.
        charge = re.sub(r"^([0-9]+)([+-])$", r"\2\1", raw)
        if not re.fullmatch(r"[+-]?[0-9]+", charge) or int(charge) != ion_charge(name):
            raise ModuleConfigError(
                f"{location} has formal charge {raw!r}, expected {ion_charge(name):+d} e. "
                f"{instruction}"
            )


def supported_ions(force_field: str, water_model: str) -> set[str]:
    path = force_field_ion_file(force_field, water_model)
    return molecule_types_in_itp(path) & set(KNOWN_IONS) if path else set()
