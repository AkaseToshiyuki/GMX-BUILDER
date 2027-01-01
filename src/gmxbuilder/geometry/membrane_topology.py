"""Advisory geometric screens in the final membrane frame (nm)."""

from collections import defaultdict

import numpy as np

from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.geometry.membrane_pose import backbone_runs, landmarks

# Group centres for standard ionized states. Neutral variants (ASH, ASPP,
# GLH, GLUP, LYN, HID, HSE, etc.) deliberately have no entry.
CHARGED_SIDECHAIN_ATOMS = {
    "ARG": ("NH1", "NH2"),
    "LYS": ("NZ",),
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
    "HIP": ("ND1", "NE2"),
    "HSP": ("ND1", "NE2"),
    "HISH": ("ND1", "NE2"),
    "CYM": ("SG",),
}


def _charge_tips(system, rows, cg):
    """Return (residue, signed Z) sites and the count of incomplete groups."""
    s = system.structure
    if cg:
        from gmxbuilder.modules.coarse_grained.common import molecule_type_atoms

        types = system.metadata.get("cg_mapping", {}).get("molecule_types", [])
        if not types:
            return [], None
        tables = molecule_type_atoms(system.metadata.get("cg_topology_texts", {}).values())
        sites = [entry for name in types for entry in tables.get(name, ())]
        if len(sites) != s.num_atoms:
            return [], None
        tips = []
        for i, (name, atom, charge) in enumerate(sites):
            if name != s.resnames[i] or atom != s.atom_names[i]:
                return [], None
            if atom.startswith("SC") and abs(charge) >= 0.5:
                tips.append(
                    (
                        dict(chain=str(s.chain_ids[i]), number=int(s.resids[i]), name=name),
                        s.coordinates[i, 2],
                    )
                )
        return tips, 0

    atoms = defaultdict(dict)
    for comp in system.component_by_kind(ComponentKind.PROTEIN):
        for i in comp.atom_indices:
            name = s.resnames[i].strip().upper()
            if name in CHARGED_SIDECHAIN_ATOMS:
                chain = str(s.chain_ids[i]) if len(s.chain_ids) else ""
                atoms[chain, int(s.resids[i]), name][s.atom_names[i].strip().upper()] = i
    tips = []
    missing = 0
    for row in rows:
        name = row["name"]
        if name not in CHARGED_SIDECHAIN_ATOMS:
            continue
        group = atoms[row["chain"], row["number"], name]
        if not all(atom in group for atom in CHARGED_SIDECHAIN_ATOMS[name]):
            missing += 1
            continue
        ids = [group[atom] for atom in CHARGED_SIDECHAIN_ATOMS[name]]
        tips.append((row, s.coordinates[ids, 2].mean()))
    return tips, missing


def _traversals(xyz, rows, half, cg):
    """Pair successive opposite-face visits. Ignore same-side and partial incursions."""
    z = xyz[:, 2]
    for run in backbone_runs(xyz, [r["chain"] for r in rows], cg=cg):
        faces = run[np.abs(z[run]) >= half - 1e-8]
        for a, b in zip(faces[:-1], faces[1:], strict=True):
            if z[a] * z[b] < 0:
                yield a, b


def assess_topology(system, half, tm_keys, *, cg=False, guide=None):
    rows = landmarks(system, cg)
    xyz = system.coordinates[[r["index"] for r in rows]]
    supported = (
        set(guide["span_sites"])
        if guide
        else {i for i, r in enumerate(rows) if (r["chain"], r["number"], r["name"]) in tm_keys}
    )
    chains = {r["chain"]: [] for r in rows}
    extra = []
    for a, b in _traversals(xyz, rows, half, cg):
        chain = rows[a]["chain"]
        # A loop brushing a span endpoint does not inherit its assignment.
        interior = range(a + 1, b)
        assigned = len(interior) > 0 and 2 * sum(i in supported for i in interior) >= len(interior)
        start, end = rows[a + 1]["number"], rows[b - 1]["number"]
        direction = "up" if xyz[b, 2] > xyz[a, 2] else "down"
        crossing = dict(start=start, end=end, direction=direction, supported=assigned)
        chains[chain].append(crossing)
        if not assigned:
            extra.append(f"{chain or '–'}:{start}–{end}")
    warnings = []
    if extra:
        basis = "selected TM spans" if guide else "detected hydrophobic windows"
        warnings.append(
            f"{len(extra)} full crossing(s) outside {basis} · "
            + ", ".join(extra[:12])
            + ". Review the chain topology."
        )
    single = {}
    for chain, crossings in chains.items():
        directions = [c["direction"] for c in crossings if c["supported"]]
        if len(directions) == 1:
            single[chain] = directions[0]
    if len(set(single.values())) > 1:
        warnings.append(
            "Chains with one supported span point in opposite N-to-C directions. "
            "Check the expected topology of the complex."
        )
    tips, missing = _charge_tips(system, rows, cg)
    inside = [
        dict(
            chain=r["chain"],
            number=r["number"],
            name=r["name"],
            z_nm=round(float(z), 4),
            deep=bool(abs(z) < half / 2),
        )
        for r, z in tips
        if abs(z) < half
    ]
    inside.sort(key=lambda r: abs(r["z_nm"]))
    deep = sum(r["deep"] for r in inside)
    if deep:
        warnings.append(
            f"{deep} charged side-chain site(s) in the inner half of the core. "
            "Review hydration, local contacts and ionization."
        )
    return dict(
        chains=chains,
        extra_crossings=len(extra),
        basis="guided" if guide else "hydrophobic",
        charge_sites=len(tips),
        incomplete_charge_sites=missing,
        core_charge_sites=len(inside),
        deep_charge_sites=deep,
        charged=inside[:64],
        warnings=warnings,
    )
