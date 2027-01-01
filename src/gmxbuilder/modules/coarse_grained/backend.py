"""Task-private COBY orchestration for the independent Martini 3 workflow."""

from __future__ import annotations

import contextlib
import io
import math
import shutil
from pathlib import Path

import numpy as np

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.io.gro import GROReader
from gmxbuilder.io.pdb import PDBParser
from gmxbuilder.modules.coarse_grained.assets import materialize_assets
from gmxbuilder.modules.coarse_grained.common import (
    coby_lipid_tokens,
    mapped_molecules,
    molecules_table,
    normalize_composition,
    rotation_matrix,
    strict_bool,
    task_root,
    task_step_dir,
    weighted_apl,
    write_topology_texts,
)
from gmxbuilder.modules.solvation.layer_padding import LAYER_KEYS, layer_padding


def _finite_number(value: object, label: str, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ModuleConfigError(f"{label} must be numeric") from exc
    if not low <= number <= high:
        raise ModuleConfigError(f"{label} must be between {low:g} and {high:g}")
    return number


def normalize_environment(config: dict, metadata: dict, coordinates=None) -> dict:
    environment = str(metadata.get("cg_environment", config.get("environment", "bilayer"))).lower()
    include_protein = metadata.get("cg_include_protein", True) is True
    rotations = {
        axis: _finite_number(
            config.get(f"rotate_{axis}", 0.0), f"Rotation {axis.upper()}", -180.0, 180.0
        )
        for axis in "xyz"
    }
    z_offset = _finite_number(config.get("z_offset", 0.0), "Protein Z offset", -8.0, 8.0)
    seed_value = config.get("seed", metadata.get("seed", 42))
    if isinstance(seed_value, bool) or not isinstance(seed_value, (int, float)):
        raise ModuleConfigError("Random seed must be an integer")
    if not float(seed_value).is_integer():
        raise ModuleConfigError("Random seed must be an integer")
    seed = int(seed_value)
    if seed < 0 or seed > 2_147_483_647:
        raise ModuleConfigError("Random seed must be between 0 and 2147483647")
    normalized = {
        "environment": environment,
        "include_protein": include_protein,
        "rotate_x": rotations["x"],
        "rotate_y": rotations["y"],
        "rotate_z": rotations["z"],
        "z_offset": z_offset,
        "seed": seed,
    }
    protein_extent = np.zeros(3, dtype=float)
    if include_protein and coordinates is not None:
        protein_coordinates = np.asarray(coordinates, dtype=float)
        if (
            protein_coordinates.ndim != 2
            or protein_coordinates.shape[1] != 3
            or not np.isfinite(protein_coordinates).all()
        ):
            raise ModuleConfigError("Mapped protein coordinates are invalid")
        if len(protein_coordinates):
            protein_extent = np.ptp(
                protein_coordinates @ rotation_matrix(*rotations.values()).T, axis=0
            )
    normalized["protein_extent_nm"] = protein_extent.tolist()
    if environment == "bilayer":
        upper = normalize_composition(
            config.get("upper_leaflet", [{"name": "POPC", "ratio": 1}]), label="Upper"
        )
        asymmetric = strict_bool(config, "asymmetric", False)
        if asymmetric and "lower_leaflet" not in config:
            raise ModuleConfigError(
                "Asymmetric bilayer mode requires an explicit lower-leaflet composition"
            )
        lower = normalize_composition(
            config.get(
                "lower_leaflet", [{"name": item["name"], "ratio": item["ratio"]} for item in upper]
            ),
            label="Lower",
        )
        if not asymmetric and lower != upper:
            raise ModuleConfigError(
                "Lower-leaflet composition differs from the upper leaflet; "
                "enable asymmetric bilayer mode to use it"
            )
        raw_count = config.get("n_lipids_per_leaflet", 150)
        if isinstance(raw_count, bool):
            raise ModuleConfigError("Lipids per leaflet must be an integer")
        try:
            count = int(raw_count)
        except (TypeError, ValueError) as exc:
            raise ModuleConfigError("Lipids per leaflet must be an integer") from exc
        if count != raw_count or not 64 <= count <= 5000:
            raise ModuleConfigError("Lipids per leaflet must be an integer from 64 to 5000")
        area_per_lipid = weighted_apl(upper, lower)
        protein_xy_area = float(max(protein_extent[0], protein_extent[1]) ** 2)
        # The box is server-derived.  Keep the explicit leaflet packing area,
        # but always add the same three-nanometre total protein clearance that
        # the PBC safety gate requires.  Previously Z used only 1 nm and then
        # immediately failed its own 3 nm validator.
        required_xy = float(max(protein_extent[0], protein_extent[1])) + 3.0
        required_z = float(protein_extent[2]) + 2.0 * abs(z_offset) + 3.0
        box_xy = max(math.sqrt(count * area_per_lipid + protein_xy_area), required_xy, 5.0)
        # Orient has already positioned the beads relative to membrane Z=0.
        # Carry this frame through all COBY rebuilds, including wet and salted.
        if (
            include_protein
            and metadata.get("cg_orientation")
            and coordinates is not None
            and len(coordinates)
        ):
            points = np.asarray(coordinates)
            normalized["checked_frame_xy_nm"] = (
                (points[:, :2].max(axis=0) + points[:, :2].min(axis=0)) / 2
            ).tolist()
            required_z = max(required_z, 2 * float(np.abs(points[:, 2]).max()) + 3.0)
        dry_box_z = max(6.0, required_z)
        normalized.update(
            {
                "upper_leaflet": upper,
                "lower_leaflet": lower,
                "asymmetric": asymmetric,
                "n_lipids_per_leaflet": count,
                "weighted_apl_nm2": area_per_lipid,
                "box_xy": box_xy,
                "box_z": dry_box_z,
                "dry_box_z": dry_box_z,
            }
        )
    elif environment == "solution":
        padding = 1.5
        box_xy = max(float(max(protein_extent[0], protein_extent[1])) + 2.0 * padding, 5.0)
        box_z = max(float(protein_extent[2]) + 2.0 * abs(z_offset) + 2.0 * padding, 6.0)
        normalized.update(
            {
                "box_xy": box_xy,
                "box_z": box_z,
                "dry_box_z": box_z,
            }
        )
    else:
        raise ModuleConfigError("environment must be solution or bilayer")
    return normalized


def validate_protein_box(system, environment: dict, *, clearance_nm: float = 3.0) -> None:
    """Expand a server-derived PBC box before COBY can wrap the protein.

    COBY rotates centered coordinates in X/Y/Z order and then wraps them into
    the requested rectangular cell.  Three nanometres of total clearance also
    covers its internal bead-radius placement margin.  A wrapped protein can
    look fragmented and is not a safe starting structure, so the automatic
    dimensions are reconciled with the actual transformed coordinates before
    COBY.  Users never need to supply the physical box size.
    """
    if not environment.get("include_protein", True) or system.num_atoms == 0:
        return
    coordinates = np.asarray(system.structure.coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.isfinite(coordinates).all():
        raise ModuleConfigError("Mapped protein coordinates are invalid")
    placed = _placed_protein(coordinates, environment)
    _fit_box(placed, environment, clearance_nm)


def _placed_protein(coordinates, environment):
    """Use exactly the pivot, rotation and translation requested from COBY."""
    checked = environment.get("checked_frame_xy_nm")
    pivot = coordinates.mean(axis=0) if checked is None else np.array([*checked, 0.0])
    transform = rotation_matrix(*(float(environment[f"rotate_{axis}"]) for axis in "xyz"))
    placed = (coordinates - pivot) @ transform.T
    if checked is None:
        placed[:, 2] += float(environment["z_offset"])
    return placed


def _fit_box(placed, environment, clearance_nm):
    # The opposite faces have different clearances for asymmetric proteins.
    required = 2.0 * np.max(np.abs(placed), axis=0) + clearance_nm
    required_xy = float(max(required[:2]))
    required_z = float(required[2])
    adjustments = {}
    if float(environment["box_xy"]) + 1e-9 < required_xy:
        adjustments["box_xy"] = [float(environment["box_xy"]), required_xy]
        environment["box_xy"] = required_xy
    if float(environment["box_z"]) + 1e-9 < required_z:
        adjustments["box_z"] = [float(environment["box_z"]), required_z]
        environment["box_z"] = required_z
    if adjustments:
        environment["automatic_box_adjustments"] = adjustments


def normalize_solvation(config: dict, metadata: dict) -> dict:
    environment = str(metadata.get("cg_environment", "bilayer"))
    include = strict_bool(config, "include_solvent", True)
    if environment == "solution" and not include:
        raise ModuleConfigError("Solution-phase Martini systems require solvent")
    salt = _finite_number(config.get("salt_molarity", 0.15), "Salt concentration", 0.0, 1.0)
    layers = layer_padding(config, maximum=8)
    if layers and (environment != "bilayer" or not include):
        raise ModuleConfigError("Separate water layers require a solvated bilayer.")
    default_padding = 2.0 if environment == "bilayer" else 1.5
    padding = _finite_number(config.get("padding_nm", default_padding), "Solvent padding", 1.0, 8.0)
    return {
        "include_solvent": include,
        "salt_molarity": salt,
        **(dict(zip(LAYER_KEYS, layers, strict=True)) if layers else {"padding_nm": padding}),
        "water_model": "W",
    }


def _materialize_inputs(
    system, config: dict, work: Path
) -> tuple[list[str], str | None, Structure | None]:
    toppar = work / "toppar"
    materialize_assets(toppar)
    asset_names = list(
        __import__(
            "gmxbuilder.modules.coarse_grained.assets", fromlist=["load_manifest"]
        ).load_manifest()["files"]
    )
    core_name = "martini_v3.0.0.itp"
    bonded_name = "martini_v3.0.0_ffbonded_v2.itp"
    asset_names = [core_name, bonded_name] + sorted(
        name for name in asset_names if name not in {core_name, bonded_name}
    )
    bundle = toppar / "martini3_bundle.top"
    bundle.write_text("".join(f'#include "{name}"\n' for name in asset_names), encoding="utf-8")
    itp_input = [f"file:{bundle}"]

    protein_arg = None
    source = None
    if system.metadata.get("cg_include_protein", True):
        texts = dict(system.metadata.get("cg_topology_texts") or {})
        protein_texts = {
            name: text
            for name, text in texts.items()
            if name.endswith(".itp") and name != "martini_v3.0.0.itp"
        }
        if not protein_texts:
            raise ModuleConfigError("Mapped protein topology is missing")
        write_topology_texts(protein_texts, toppar)
        for name in sorted(protein_texts):
            itp_input.append(f"include:{toppar / name}")
        protein_source = (
            task_root(config) / str(system.metadata.get("cg_protein_pdb", ""))
        ).resolve()
        task_dir = task_root(config)
        if (
            task_dir not in protein_source.parents
            or not protein_source.is_file()
            or protein_source.is_symlink()
        ):
            raise ModuleConfigError("Task-owned mapped protein coordinates are missing")
        protein_path = work / "cg_protein.pdb"
        shutil.copy2(protein_source, protein_path)
        mapping = system.metadata.get("cg_mapping") or {}
        molecule_types = list(mapping.get("molecule_types") or [])
        source = PDBParser().parse(protein_path)
        if "protein.top" in texts:
            molecule_types = mapped_molecules(texts, source)
            mapping["molecule_types"] = molecule_types
        if not molecule_types:
            raise ModuleConfigError("Mapped protein molecule types are missing")
        env = system.metadata.get("cg_environment_config") or {}
        parts = [
            f"file:{protein_path}",
            "moleculetypes:" + ":".join(molecule_types),
            # Use a full regular-bead radius rather than COBY's half-radius
            # default when carving solvent around a mapped protein.
            "buffer:0.264",
        ]
        for axis in "xyz":
            value = float(env.get(f"rotate_{axis}", 0.0))
            if value:
                parts.append(f"r{axis}:{value:g}")
        if "checked_frame_xy_nm" in env:
            x, y = env["checked_frame_xy_nm"]
            parts.append(f"cen_method:point:{x:.8f}:{y:.8f}:0")
        center_z = float(env.get("bilayer_shift_nm", 0.0))
        if "checked_frame_xy_nm" not in env:
            center_z += float(env.get("z_offset", 0.0))
        if center_z:
            parts.append(f"center:0:0:{center_z:.9f}")
        protein_arg = " ".join(parts)
    return itp_input, protein_arg, source


def _integer_leaflet_composition(entries: list[dict], total: int) -> dict[str, int]:
    """Allocate an exact leaflet count with deterministic largest remainders."""
    # Match the browser at sub-bead precision. E.g. 75 * 0.34 and
    # 75 * 0.66 must tie at .5, independent of binary roundoff.
    exact = [
        (str(item["name"]), math.floor(float(item["ratio"]) * total * 1e10 + 0.5))
        for item in entries
    ]
    counts = {name: int(value // 10**10) for name, value in exact}
    remainder = total - sum(counts.values())
    ranked = sorted(exact, key=lambda item: (-(item[1] % 10**10), item[0]))
    for name, _value in ranked[:remainder]:
        counts[name] += 1
    return counts


def _membrane_command(environment: dict, corrections: dict | None = None) -> str:
    """Build one COBY bilayer command, including optional exact-count offsets."""
    corrections = corrections or {}
    parts = ["params:LTF", "leaflet:upper", *coby_lipid_tokens(environment["upper_leaflet"])]
    upper_params = {
        str(entry["name"]): str(entry["builder_params"]) for entry in environment["upper_leaflet"]
    }
    for name, value in sorted(dict(corrections.get("upper") or {}).items()):
        if int(value):
            if name not in upper_params:
                raise ModuleConfigError(
                    f"Exact-count correction references unknown upper-leaflet lipid {name}"
                )
            parts.append(
                f"lipid_extra:name:{name}:params:{upper_params[name]}:"
                f"extra_type:absolute:extra_val:{int(value)}"
            )
    parts.extend(["leaflet:lower", *coby_lipid_tokens(environment["lower_leaflet"])])
    lower_params = {
        str(entry["name"]): str(entry["builder_params"]) for entry in environment["lower_leaflet"]
    }
    for name, value in sorted(dict(corrections.get("lower") or {}).items()):
        if int(value):
            if name not in lower_params:
                raise ModuleConfigError(
                    f"Exact-count correction references unknown lower-leaflet lipid {name}"
                )
            parts.append(
                f"lipid_extra:name:{name}:params:{lower_params[name]}:"
                f"extra_type:absolute:extra_val:{int(value)}"
            )
    parts.extend(["leaflet:membrane", "protein_buffer:0.264", "kick:0.02"])
    if "bilayer_shift_nm" in environment:
        parts.append(f"cz:{environment['bilayer_shift_nm']:.9f}")
    return " ".join(parts)


def _built_leaflet_counts(builder) -> dict[str, dict[str, int]]:
    """Read final per-leaflet counts from the pinned COBY builder state."""
    membranes = getattr(builder, "MEMBRANES", None)
    if not isinstance(membranes, dict) or len(membranes) != 1:
        raise ModuleConfigError("COBY did not expose one completed bilayer")
    membrane = next(iter(membranes.values()))
    leaflets = membrane.get("leaflets") if isinstance(membrane, dict) else None
    if not isinstance(leaflets, dict):
        raise ModuleConfigError("COBY did not expose completed leaflet counts")
    result: dict[str, dict[str, int]] = {}
    for public_name, coby_name in (("upper", "upper_leaf"), ("lower", "lower_leaf")):
        leaflet = leaflets.get(coby_name)
        counts = leaflet.get("leaf_lipid_count_dict") if isinstance(leaflet, dict) else None
        if not isinstance(counts, dict):
            raise ModuleConfigError(f"COBY did not expose the {public_name}-leaflet count")
        result[public_name] = {str(name): int(value) for name, value in counts.items()}
    return result


def _leaflet_count_corrections(environment: dict, actual: dict) -> dict[str, dict[str, int]]:
    total = int(environment["n_lipids_per_leaflet"])
    desired = {
        "upper": _integer_leaflet_composition(environment["upper_leaflet"], total),
        "lower": _integer_leaflet_composition(environment["lower_leaflet"], total),
    }
    corrections: dict[str, dict[str, int]] = {"upper": {}, "lower": {}}
    for leaflet in ("upper", "lower"):
        if set(actual[leaflet]) - set(desired[leaflet]):
            unexpected = ", ".join(sorted(set(actual[leaflet]) - set(desired[leaflet])))
            raise ModuleConfigError(
                f"COBY generated unexpected {leaflet}-leaflet lipid type(s): {unexpected}"
            )
        corrections[leaflet] = {
            name: desired[leaflet][name] - int(actual[leaflet].get(name, 0))
            for name in desired[leaflet]
        }
    return corrections


def _has_corrections(corrections: dict[str, dict[str, int]]) -> bool:
    return any(value for leaflet in corrections.values() for value in leaflet.values())


def build_with_coby(
    system, config: dict, *, solvate: bool, final_salt: bool
) -> tuple[Path, Path, str]:
    """Build one deterministic stage and return GRO, topology and COBY log."""
    try:
        from COBY import COBY
    except ImportError as exc:
        raise ModuleConfigError("Pinned COBY 1.0.14 is not installed") from exc

    work = task_step_dir(config) / "coby"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    itp_input, protein_arg, source = _materialize_inputs(system, config, work)
    env = dict(system.metadata.get("cg_environment_config") or {})
    solv = dict(system.metadata.get("cg_solvation_config") or {})
    kwargs: dict = {
        "randseed": int(env.get("seed", 42)),
        "box": [
            float(env.get("box_xy", 12.0)),
            float(env.get("box_xy", 12.0)),
            float(env.get("box_z", 14.0)),
        ],
        "box_type": "rectangular",
        "itp_input": itp_input,
        "out_sys": str(work / "system"),
        "out_top": str(work / "topol.top"),
        "out_log": str(work / "coby.log"),
        "system_name": "GMXBUILDER Martini 3 system",
        "verbose": 0,
    }
    if protein_arg:
        # Every stage rebuilds from the task PDB. Never size the wet box
        # from a centered span or from the previously solvated system.
        expected = _placed_protein(source.coordinates, env)
        clearance = 3.0
        if solvate and env["environment"] == "solution":
            clearance = 2.0 * float(solv["padding_nm"])
        if "bilayer_shift_nm" in env:
            expected[:, 2] += env["bilayer_shift_nm"]
            half_box = env["box_z"] / 2
            for side, gap in (
                ("lower", half_box + expected[:, 2].min()),
                ("upper", half_box - expected[:, 2].max()),
            ):
                if gap < clearance / 2 - 1e-9:
                    raise ModuleConfigError(
                        f"Increase {side} water layer by at least "
                        f"{np.ceil((clearance / 2 - gap) * 10) / 10:.1f} nm "
                        "to preserve the 1.5 nm protein clearance."
                    )
        _fit_box(expected, env, clearance)
        kwargs["box"] = [env["box_xy"], env["box_xy"], env["box_z"]]
        system.metadata["cg_environment_config"] = env
        system.metadata["cg_protein_chains"] = list(source.chain_ids)
        kwargs["protein"] = protein_arg
    existing_corrections = dict(env.get("lipid_count_corrections") or {})
    if env.get("environment") == "bilayer":
        kwargs["membrane"] = _membrane_command(env, existing_corrections)
    if solvate and solv.get("include_solvent", True):
        # Bilayer salt is placed after the complete lipid envelope is drained,
        # so concentration is based on the actual remaining solvent volume.
        salt = (
            float(solv.get("salt_molarity", 0.15))
            if final_salt and env.get("environment") != "bilayer"
            else 0.0
        )
        kwargs["solvation"] = f"solv:W pos:NA neg:CL salt_molarity:{salt:g}"

    output_capture = io.StringIO()

    def _run_coby():
        try:
            with (
                contextlib.redirect_stdout(output_capture),
                contextlib.redirect_stderr(output_capture),
            ):
                return COBY(**kwargs)
        except (AssertionError, KeyError, OSError, TypeError, ValueError) as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            raise ModuleConfigError(f"COBY system construction failed: {detail}") from exc

    builder = _run_coby()
    if env.get("environment") == "bilayer":
        actual = _built_leaflet_counts(builder)
        residual = _leaflet_count_corrections(env, actual)
        if _has_corrections(residual):
            combined = {
                leaflet: {
                    name: int(dict(existing_corrections.get(leaflet) or {}).get(name, 0)) + delta
                    for name, delta in residual[leaflet].items()
                }
                for leaflet in ("upper", "lower")
            }
            for name in ("system.gro", "topol.top", "coby.log"):
                (work / name).unlink(missing_ok=True)
            kwargs["membrane"] = _membrane_command(env, combined)
            builder = _run_coby()
            actual = _built_leaflet_counts(builder)
            final_residual = _leaflet_count_corrections(env, actual)
            if _has_corrections(final_residual):
                details = "; ".join(
                    f"{leaflet}={sum(actual[leaflet].values())}" for leaflet in ("upper", "lower")
                )
                raise ModuleConfigError(
                    "COBY could not satisfy the requested exact leaflet counts after "
                    f"deterministic correction ({details})"
                )
            env["lipid_count_corrections"] = combined
            system.metadata["cg_environment_config"] = env
    gro = work / "system.gro"
    top = work / "topol.top"
    if not gro.is_file() or not top.is_file():
        raise ModuleConfigError("COBY completed without coordinate and topology outputs")
    built_structure = GROReader().read(gro)
    if protein_arg:
        # Protein is the leading block in COBY output. Check every bead,
        # including whole-box translations hidden by a minimum-image test.
        n = source.num_atoms
        observed = built_structure.coordinates[:n] - built_structure.dimensions() / 2
        types = system.metadata["cg_mapping"]["molecule_types"]
        topology_order = molecules_table(top.read_text())
        type_names = set(types)
        ordered = [
            name for name, count in topology_order if name in type_names for _ in range(count)
        ]
        if (
            ordered != types
            or built_structure.atom_names[:n] != source.atom_names
            or built_structure.resnames[:n] != source.resnames
            or not np.allclose(observed, expected, atol=0.001, rtol=0)
        ):
            raise ModuleConfigError(
                "COBY changed mapped protein order or wrapped a bead across the periodic box"
            )
    try:
        fractional = built_structure.coordinates @ np.linalg.inv(built_structure.box_vectors)
    except np.linalg.LinAlgError as exc:
        raise ModuleConfigError("COBY produced a singular periodic box") from exc
    outside = np.any((fractional < -1e-5) | (fractional >= 1.0 + 1e-5), axis=1)
    if np.any(outside):
        raise ModuleConfigError(
            f"COBY produced {int(np.count_nonzero(outside))} bead(s) outside the "
            "primary periodic cell. Increase the box dimensions or reduce the "
            "protein offset; wrapped output was rejected."
        )
    # COBY must receive absolute inputs because the Web process cannot safely
    # change its process-wide cwd.  Convert emitted includes back to package-
    # relative paths before persisting; exports must be portable and must not
    # disclose server filesystem paths.
    topology_text = top.read_text(encoding="utf-8")
    topology_text = topology_text.replace(str(work) + "/", "")
    top.write_text(topology_text, encoding="utf-8")
    if solvate and solv.get("include_solvent", True) and env.get("environment") == "bilayer":
        from gmxbuilder.modules.coarse_grained.water_exclusion import exclude_membrane_water

        exclude_membrane_water(
            gro,
            top,
            system.metadata,
            salt_molarity=float(solv.get("salt_molarity", 0.15)) if final_salt else 0.0,
            seed=int(env.get("seed", 42)),
        )
    log = (
        (work / "coby.log").read_text(encoding="utf-8", errors="replace")
        if (work / "coby.log").is_file()
        else output_capture.getvalue()
    )
    return gro, top, log
