"""CLI entry point for GMXBUILDER."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import click

from gmxbuilder import __version__


class _CLIGroup(click.Group):
    """Keep numerical modules unloaded until serve has set native budgets."""

    def list_commands(self, ctx):
        return sorted(set(super().list_commands(ctx)) | {"charmm-compat"})

    def get_command(self, ctx, cmd_name):
        if cmd_name == "charmm-compat":
            from gmxbuilder.modules.forcefield.charmm_compat_cli import charmm_compat_cli

            return charmm_compat_cli
        return super().get_command(ctx, cmd_name)


def _prepare_cli_build_config(cfg, output: str | None = None):
    """Bind top-level CLI options to the modules that consume them."""
    output_dir = Path(output) if output else cfg.output_dir

    modules = {name: dict(values) for name, values in cfg.modules.items()}
    for name in {
        "input",
        "forcefield",
        "structure",
        "orient",
        "membrane",
        "solvation",
        "ions",
    }:
        if name in modules:
            modules[name].setdefault("seed", cfg.seed)

    if "export" in modules:
        modules["export"]["output_dir"] = str(output_dir)
        modules["export"].setdefault("system_name", cfg.system_name)

    return cfg.model_copy(update={"modules": modules, "output_dir": output_dir})


@click.group(cls=_CLIGroup)
@click.version_option(version=__version__, prog_name="gmxbuilder")
def main():
    """GMXBUILDER — Build GROMACS molecular dynamics simulation systems.

    A tool for constructing phospholipid bilayers,
    embedding membrane proteins, solvating systems, and generating
    production-ready simulation packages.
    """
    pass


@main.command()
@click.option(
    "--config",
    "-c",
    required=True,
    type=click.Path(exists=True),
    help="Path to YAML configuration file",
)
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(),
    help="Override output directory",
)
def build(config: str, output: str | None):
    """Build a simulation system from a YAML configuration file.

    Example:

        gmxbuilder build -c build.yaml -o ./my_system
    """
    from gmxbuilder.pipeline.config import PipelineConfig
    from gmxbuilder.pipeline.pipeline import Pipeline

    click.echo(f"GMXBUILDER v{__version__}")
    click.echo(f"Loading config: {config}")

    # Load configuration
    import yaml

    try:
        cfg = PipelineConfig.from_yaml(config, replay=True)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(str(exc)) from exc

    cfg = _prepare_cli_build_config(cfg, output)
    _require_empty_output(cfg.output_dir)

    click.echo(f"Output directory: {cfg.output_dir}")
    click.echo(f"System name: {cfg.system_name}")

    # Build pipeline
    factories = {
        "membrane-bilayer": Pipeline.create_default,
        "pure-membrane": Pipeline.create_pure_membrane,
        "solvator": Pipeline.create_solvator,
    }
    if cfg.pipeline_type not in factories:
        raise click.ClickException(f"Unknown pipeline: {cfg.pipeline_type}")
    pipeline = factories[cfg.pipeline_type]()
    known = {name for name, _ in pipeline.list_modules()}
    unknown = set(cfg.modules) - known - {"simparams"}
    if unknown:
        raise click.ClickException("Unknown module(s): " + ", ".join(sorted(unknown)))
    if not known.intersection(cfg.modules):
        raise click.ClickException("No executable build steps configured")

    # Run
    import numpy as np

    from gmxbuilder.core.structure import Structure
    from gmxbuilder.core.system import System

    # Start with an empty system; forward simparams to metadata
    metadata = {"seed": cfg.seed, "system_name": cfg.system_name}
    if "simparams" in cfg.modules:
        metadata["simparams"] = cfg.modules["simparams"]
    initial = System(
        structure=Structure(
            coordinates=np.empty((0, 3)),
            box_vectors=np.eye(3) * 10.0,
        ),
        metadata=metadata,
    )

    try:
        from gmxbuilder.modules.membrane.galactose_sampling import legacy_replay, replay_scope

        with replay_scope(cfg._galactose_replay):
            if legacy_replay():
                click.echo(
                    "Warning: original galactolipid draws can include non-chair conformers.",
                    err=True,
                )
            result = pipeline.run(initial, cfg)
        if "export" in cfg.modules:
            from zipfile import is_zipfile

            from gmxbuilder.modules.export.naming import read_authoritative_archive

            archive = read_authoritative_archive(cfg.output_dir)
            if archive is None or not is_zipfile(archive):
                raise ValueError("Requested export did not produce a ZIP archive")
        click.echo(f"\nBuild complete — {result.system.num_atoms} atoms total")
        click.echo(f"Components: {[c.name for c in result.system.components]}")
        for entry in result.log:
            click.echo(f"  {entry}")
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


def _require_empty_output(directory: str | Path) -> None:
    """Refuse to destroy unrelated files before starting any construction."""
    path = Path(directory).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise click.ClickException(f"Output directory is not empty: {path}")


def _parse_cg_lipids(values: tuple[str, ...], label: str) -> list[dict]:
    """Parse repeatable CLI NAME:RATIO values without accepting silent defaults."""
    parsed: list[dict] = []
    for raw in values:
        name, separator, ratio_text = raw.partition(":")
        name = name.strip().upper()
        if not separator or not name:
            raise click.BadParameter(f"{label} entries must use NAME:RATIO")
        try:
            ratio = float(ratio_text)
        except ValueError as exc:
            raise click.BadParameter(f"{label} ratio must be numeric: {raw}") from exc
        if ratio <= 0:
            raise click.BadParameter(f"{label} ratio must be positive: {raw}")
        parsed.append({"name": name, "ratio": ratio})
    if not parsed:
        raise click.BadParameter(f"At least one {label} lipid is required")
    return parsed


def _martini_common_options(command):
    options = [
        click.option(
            "--protein-model",
            type=click.Choice(["folded", "tm_helix", "disordered"]),
            default="folded",
            show_default=True,
        ),
        click.option(
            "--secondary-structure",
            default="auto",
            show_default=True,
            help="auto or a manual DSSP string",
        ),
        click.option("--elastic/--no-elastic", default=True, show_default=True),
        click.option("--padding", default=2.0, type=click.FloatRange(1.0, 8.0), show_default=True),
        click.option("--salt", default=0.15, type=click.FloatRange(0.0, 1.0), show_default=True),
        click.option(
            "--production-ns", default=1000.0, type=click.FloatRange(1, 100000), show_default=True
        ),
        click.option("--threads", default=8, type=click.IntRange(1, 1024), show_default=True),
        click.option("--mpi-ranks", default=1, type=click.IntRange(1, 1024), show_default=True),
        click.option(
            "--gpu-ids",
            default="0",
            show_default=True,
            help="Comma-separated logical GPU IDs; empty disables GPU",
        ),
        click.option(
            "--seed", default=42, type=click.IntRange(0, 2_147_483_647), show_default=True
        ),
        click.option("--system-name", default="martini3_system", show_default=True),
        click.option("--output", "output_dir", required=True, type=click.Path(file_okay=False)),
        click.option(
            "--yes",
            "accept",
            is_flag=True,
            help="Accept the checked exact system non-interactively",
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def _martini_bilayer_orientation_options(command):
    """Expose the same insertion-depth/tilt model as the Bilayer Web UI."""
    options = [
        click.option(
            "--orientation",
            "orientation_method",
            type=click.Choice(["ppm", "manual"]),
            default="ppm",
            show_default=True,
            help="Automatic PPM-like placement or manual adjustment of that base pose",
        ),
        click.option("--z-offset", default=0.0, type=click.FloatRange(-10, 10), show_default=True),
        click.option("--tilt", default=0.0, type=click.FloatRange(0, 45), show_default=True),
        click.option(
            "--tilt-direction",
            "tilt_direction",
            default=0.0,
            type=click.FloatRange(0, 360),
            show_default=True,
            help="In-plane direction of the manual tilt in degrees",
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def _martini_solvent_pose_options(command):
    """Keep independent Cartesian placement controls for solution systems."""
    options = [
        click.option(
            "--rotate-x", default=0.0, type=click.FloatRange(-180, 180), show_default=True
        ),
        click.option(
            "--rotate-y", default=0.0, type=click.FloatRange(-180, 180), show_default=True
        ),
        click.option(
            "--rotate-z", default=0.0, type=click.FloatRange(-180, 180), show_default=True
        ),
        click.option("--z-offset", default=0.0, type=click.FloatRange(-8, 8), show_default=True),
    ]
    for option in reversed(options):
        command = option(command)
    return command


@main.command("martini3-bilayer")
@click.option(
    "--pdb", type=click.Path(exists=True, dir_okay=False), help="Optional standard-protein PDB"
)
@click.option(
    "--upper",
    "upper_lipids",
    multiple=True,
    default=("POPC:1",),
    show_default=True,
    help="Upper leaflet NAME:RATIO; repeat for mixtures",
)
@click.option(
    "--lower", "lower_lipids", multiple=True, help="Lower leaflet NAME:RATIO; defaults to upper"
)
@click.option("--lipids-per-leaflet", default=150, type=click.IntRange(64, 5000), show_default=True)
@click.option("--dry", is_flag=True, help="Bilayer geometry/topology only; no simulation MDPs")
@_martini_bilayer_orientation_options
@_martini_common_options
def martini3_bilayer(
    pdb: str | None,
    upper_lipids: tuple[str, ...],
    lower_lipids: tuple[str, ...],
    lipids_per_leaflet: int,
    dry: bool,
    orientation_method: str,
    z_offset: float,
    tilt: float,
    tilt_direction: float,
    **options,
):
    """Build a Martini 3 bilayer or protein/bilayer system."""
    upper = _parse_cg_lipids(upper_lipids, "upper")
    lower = _parse_cg_lipids(lower_lipids or upper_lipids, "lower")
    _run_martini3(
        mode="bilayer",
        pdb=pdb,
        upper=upper,
        lower=lower,
        lipids_per_leaflet=lipids_per_leaflet,
        dry=dry,
        orientation_method=orientation_method,
        z_offset=z_offset,
        tilt=tilt,
        tilt_direction=tilt_direction,
        rotate_x=0.0,
        rotate_y=0.0,
        rotate_z=0.0,
        **options,
    )


@main.command("martini3-solvent")
@click.option(
    "--pdb",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Standard-protein PDB",
)
@_martini_solvent_pose_options
@_martini_common_options
def martini3_solvent(
    pdb: str,
    rotate_x: float,
    rotate_y: float,
    rotate_z: float,
    z_offset: float,
    **options,
):
    """Build a solvated Martini 3 protein system."""
    _run_martini3(
        mode="solution",
        pdb=pdb,
        upper=[],
        lower=[],
        dry=False,
        lipids_per_leaflet=None,
        orientation_method="ppm",
        tilt=0.0,
        tilt_direction=0.0,
        rotate_x=rotate_x,
        rotate_y=rotate_y,
        rotate_z=rotate_z,
        z_offset=z_offset,
        **options,
    )


def _run_martini3(
    *,
    mode: str,
    pdb: str | None,
    upper: list[dict],
    lower: list[dict],
    lipids_per_leaflet: int | None,
    dry: bool,
    protein_model: str,
    secondary_structure: str,
    elastic: bool,
    rotate_x: float,
    rotate_y: float,
    rotate_z: float,
    z_offset: float,
    orientation_method: str,
    tilt: float,
    tilt_direction: float,
    padding: float,
    salt: float,
    production_ns: float,
    threads: int,
    mpi_ranks: int,
    gpu_ids: str,
    seed: int,
    system_name: str,
    output_dir: str,
    accept: bool,
) -> None:
    from gmxbuilder.pipeline.step_executor import StepRunner

    include_protein = pdb is not None
    if threads % mpi_ranks:
        raise click.BadParameter("--threads must be exactly divisible by --mpi-ranks")
    gpu_ids = gpu_ids.strip()
    use_gpu = bool(gpu_ids)
    output = Path(output_dir).expanduser().resolve()
    _require_empty_output(output)

    secondary_mode = "auto" if secondary_structure.strip().lower() == "auto" else "manual"
    mapping_config = {
        "protein_model": protein_model,
        "secondary_structure": secondary_mode,
        "secondary_structure_string": ""
        if secondary_mode == "auto"
        else secondary_structure.strip().upper(),
        "elastic": elastic,
    }
    environment_config = {"seed": seed}
    orientation_config = None
    if mode == "bilayer":
        orientation_config = {"method": orientation_method, "half_thickness": 1.4}
        if orientation_method == "manual":
            orientation_config.update(
                {
                    "z_offset": z_offset,
                    "tilt": tilt,
                    "phi": tilt_direction,
                }
            )
        environment_config.update(
            {
                "upper_leaflet": upper,
                "lower_leaflet": lower,
                "asymmetric": upper != lower,
                "n_lipids_per_leaflet": lipids_per_leaflet,
            }
        )
    else:
        environment_config.update(
            {
                "rotate_x": rotate_x,
                "rotate_y": rotate_y,
                "rotate_z": rotate_z,
                "z_offset": z_offset,
            }
        )

    def checked_step(runner: StepRunner, name: str, config: dict) -> None:
        click.echo(f"[{name}] running")
        result = runner.run_step(name, config, pdb_path=pdb if name == "input" else None)
        if result.get("status") != "ok":
            raise click.ClickException(result.get("error", f"{name} failed"))
        for line in result.get("log", []):
            click.echo(f"  {line}")

    with tempfile.TemporaryDirectory(prefix="gmxbuilder-martini3-") as temporary:
        pipeline_type = "martini3-bilayer" if mode == "bilayer" else "martini3-solvent"
        runner = StepRunner(Path(temporary) / "task", pipeline_type=pipeline_type)
        checked_step(
            runner, "input", {"include_protein": include_protein, "environment": mode, "seed": seed}
        )
        checked_step(runner, "cg_model", {"model": "martini3", "water_model": "W"})
        checked_step(runner, "cg_mapping", mapping_config)
        if orientation_config is not None:
            checked_step(runner, "cg_orientation", orientation_config)
        checked_step(runner, "cg_environment", environment_config)
        checked_step(runner, "cg_solvation", {"include_solvent": not dry, "padding_nm": padding})
        checked_step(runner, "cg_system", {"salt_molarity": salt, "confirm_system": False})

        final = runner.load_system("cg_system")
        if final is None:
            raise click.ClickException("Final CG checkpoint was not created")
        quality = final.metadata.get("cg_scientific_check") or {}
        click.echo(json.dumps(quality, indent=2, sort_keys=True))
        if not accept and not click.confirm("Accept this exact checked system for export?"):
            raise click.Abort()
        final.metadata["system_confirmed"] = True
        final.save_checkpoint(runner.step_dir("cg_system"))

        simparams = {
            "temperature": 310.0,
            "pressure": 1.0,
            "production_ns": production_ns,
            "output_interval_ps": 100.0,
            "equilibration_1": True,
            "equilibration_2": True,
        }
        execution_hardware = {
            "mode": "thread-mpi",
            "cpu_threads": threads,
            "mpi_ranks": mpi_ranks,
            "use_gpu": use_gpu,
            "gpu_count": len(gpu_ids.split(",")) if use_gpu else 0,
            "gpu_ids": gpu_ids if use_gpu else "",
        }
        result = runner.finalize_from_checkpoint(
            "cg_system",
            topology_config={},
            export_config={
                "write_mdp": not dry,
                "system_name": system_name,
                "execution_hardware": execution_hardware,
            },
            simparams=simparams,
        )
        if result.get("status") != "ok":
            raise click.ClickException(result.get("error", "Martini 3 export failed"))
        source = runner.step_dir("export")
        output.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, output, dirs_exist_ok=True)
    click.echo(f"Martini 3 package written to {output}")


@main.command()
@click.option(
    "--pdb",
    "-p",
    required=True,
    type=click.Path(exists=True),
    help="Path to PDB file",
)
def info(pdb: str):
    """Print information about a PDB file."""
    from gmxbuilder.io.pdb import PDBParser

    parser = PDBParser()
    structure = parser.parse(pdb)

    click.echo(f"File: {pdb}")
    click.echo(f"Atoms: {structure.num_atoms}")
    click.echo(f"Box: {structure.dimensions()}")

    # Residue summary
    from collections import Counter

    res_counts = Counter(structure.resnames)
    click.echo(f"Residues: {len(res_counts)} unique types")
    for res, count in res_counts.most_common(10):
        click.echo(f"  {res}: {count}")


@main.command()
@click.option(
    "--force-field",
    "force_field_filter",
    help="Show only lipids this force field can build.",
)
@click.option("--unavailable", is_flag=True, help="Show only lipids no force field can build.")
def list_lipids(force_field_filter: str | None, unavailable: bool):
    """List available lipid types and the force fields that can build them.

    Registry membership is not the same as buildability: a lipid may be
    described here and still be refused at force-field selection, usually
    because its pre-equilibrated conformers failed a production gate. The
    force-field column states that up front rather than leaving it to be
    discovered several steps into a workflow.
    """
    label = None
    if force_field_filter:
        wanted = force_field_filter.strip().lower()
        aliases = {
            "charmm36": "C36",
            "c36": "C36",
            "charmm36m": "C36m",
            "c36m": "C36m",
            "lipid21": "Lipid21",
            "amber": "Lipid21",
            "gaff2": "GAFF2",
            "gaff": "GAFF2",
        }
        label = aliases.get(wanted)
        if label is None:
            raise click.ClickException(
                f"Unknown force field {force_field_filter!r}. "
                "Use charmm36, charmm36m, lipid21, or gaff2."
            )

    from gmxbuilder.modules.membrane.equilibrated_library import (
        EquilibratedLipidLibrary,
        configured_library_root,
    )
    from gmxbuilder.modules.membrane.lipids import LipidRegistry
    from gmxbuilder.modules.membrane.v4_availability import refresh_availability_list

    library = EquilibratedLipidLibrary(roots=[configured_library_root()])
    library.require_v4 = True
    ready = {
        (entry["lipid_name"], entry["lipid_ff"])
        for entry in refresh_availability_list(library=library, write=False)["entries"]
        if entry["ready"]
    }

    def support(name: str) -> tuple[list[str], str]:
        available = [
            label
            for source, label in (
                ("charmm36", "C36"),
                ("charmm36m", "C36m"),
                ("lipid21", "Lipid21"),
                ("gaff2", "GAFF2"),
            )
            if (name, source) in ready
        ]
        return available, ", ".join(available) if available else "none"

    click.echo("Available lipids:")
    missing = []
    for name in LipidRegistry.list():
        try:
            lt = LipidRegistry.get(name)
        except KeyError:
            click.echo(f"  {name:<6s}  [WARNING: registry inconsistency — skipping]", err=True)
            continue
        available, rendered = support(name)
        if not available:
            missing.append(lt.name)
        if unavailable and available:
            continue
        if label is not None and label not in available:
            continue
        click.echo(
            f"  {lt.name:<6s}  "
            f"{lt.common_name:<58s}  "
            f"APL={lt.area_per_lipid:.3f} nm²  "
            f"charge={lt.charge:+d}  "
            f"[{rendered}]"
        )

    if missing and not force_field_filter:
        click.echo(
            f"\n{len(missing)} lipid(s) are described but cannot be built by any bundled "
            f"force field: {', '.join(missing)}",
            err=True,
        )
        click.echo(
            "Run `gmxbuilder list-lipids --unavailable` for the list, or select a different lipid.",
            err=True,
        )


@main.command()
def list_water():
    """List available water models."""
    from gmxbuilder.modules.solvation.water_models import WaterRegistry

    click.echo("Available water models:")
    for name in WaterRegistry.list():
        wm = WaterRegistry.get(name)
        click.echo(
            f"  {wm.name:<8s}  {wm.full_name:<8s}  atoms={wm.n_atoms}  density={wm.default_density}"
        )


@main.command()
def list_ff():
    """List available force fields."""
    from gmxbuilder.modules.forcefield.registry import ForceFieldRegistry

    click.echo("Available force fields:")
    for name in ForceFieldRegistry.list():
        ff = ForceFieldRegistry.get(name)
        click.echo(f"  {ff.name:<12s}  version={ff.version}  water={ff.water_model}")


@main.command()
def list_modules():
    """List all available pipeline modules."""
    from gmxbuilder.modules import discover_modules

    modules = discover_modules()
    click.echo("Available pipeline modules:")
    for name, cls in modules.items():
        click.echo(f"  {name:<20s}  {cls.description}")


@main.group("prebuilt-assets")
def prebuilt_assets():
    """Inspect or install release-bundled lipid assets."""


@prebuilt_assets.command("status")
def prebuilt_assets_status():
    """Report whether validated lipid assets are installed."""
    from gmxbuilder.runtime.prebuilt_assets import prebuilt_asset_status

    status = prebuilt_asset_status()
    click.echo(f"Status: {status['status']}")
    click.echo(f"Asset version: {status['asset_version']}")
    click.echo(f"Archive: {status['archive']} ({status['archive_bytes']} bytes)")
    click.echo(
        "Contents: "
        f"{status['contents']['strict_library_entries']} strict libraries, "
        f"{status['contents']['gaff2_cache_entries']} GAFF2 caches"
    )
    contents = status["contents"]
    if "compatible_force_field_jobs" in contents:
        click.echo(
            "Release coverage: "
            f"{contents['validated_force_field_jobs']}/"
            f"{contents['compatible_force_field_jobs']} validated; "
            f"{contents['unavailable_force_field_jobs']} unavailable"
        )


@prebuilt_assets.command("install")
def prebuilt_assets_install():
    """Verify and install bundled assets into writable user caches."""
    from gmxbuilder.runtime.prebuilt_assets import install_prebuilt_assets

    try:
        result = install_prebuilt_assets()
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"{result['status']}: asset v{result['asset_version']}; "
        f"{result['installed_files']} files installed"
    )
    click.echo(f"Lipid library: {result['lipid_root']}")
    click.echo(f"GAFF2 cache: {result['gaff_root']}")


@main.group("lipid-library")
def lipid_library():
    """Inspect or build the force-field-specific Step 5 conformer library."""


@lipid_library.command("status")
@click.option("--force-field", multiple=True, help="Limit coverage to a force field")
@click.option(
    "--json-output",
    "json_output",
    is_flag=True,
    help="Emit a machine-readable coverage summary instead of the entry table",
)
def lipid_library_status(force_field: tuple[str, ...], json_output: bool):
    """Print offline coverage; this command never generates coordinates."""
    import json

    from gmxbuilder.modules.membrane.equilibrated_library import EquilibratedLipidLibrary

    library = EquilibratedLipidLibrary()
    jobs = library.coverage(list(force_field) or None)
    ready = sum(bool(job["ready"]) for job in jobs)
    unavailable = sum(bool(job.get("unavailable")) for job in jobs)
    pending = len(jobs) - ready - unavailable
    if json_output:
        click.echo(
            json.dumps(
                {
                    "schema_version": 1,
                    "force_fields": list(force_field),
                    "total": len(jobs),
                    "ready": ready,
                    "unavailable": unavailable,
                    "pending": pending,
                    "complete": pending == 0,
                },
                sort_keys=True,
            )
        )
        return
    click.echo(
        f"Validated entries: {ready}/{len(jobs)} compatible force-field jobs; "
        f"unavailable: {unavailable}; pending: {pending}"
    )
    for job in jobs:
        mark = "READY" if job["ready"] else "UNAVAILABLE" if job.get("unavailable") else "MISSING"
        click.echo(
            f"{mark:<11s} {job['parameter_family']:<18s} "
            f"{job['lipid_name']:<8s} ({job['force_field']})"
        )


@lipid_library.command("build")
@click.option("--force-field", default="charmm36m", show_default=True)
@click.option("--lipid", "lipids", multiple=True, help="Build only these lipid names")
@click.option("--lipid-ff", default=None, help="Build only this exact lipid backend")
@click.option("--npt-ps", default=1000.0, type=float, show_default=True)
@click.option(
    "--test-mode", is_flag=True, help="Short GROMACS smoke run; output is not runtime eligible"
)
@click.option("--force", is_flag=True, help="Replace an existing validated entry")
def lipid_library_build(
    force_field: str,
    lipids: tuple[str, ...],
    lipid_ff: str | None,
    npt_ps: float,
    test_mode: bool,
    force: bool,
):
    """Retired V3 writer; production publication requires the V4 replica workflow."""
    raise click.ClickException(
        "The V3 single-replica writer is retired. "
        "Use scripts/build_v4_library.py for V4 sampling, acceptance and publication."
    )


@lipid_library.command("queue")
@click.option(
    "--force-field",
    "force_fields",
    multiple=True,
    default=("amber14sb", "charmm36m", "charmm36"),
    show_default=True,
    help="Parameter releases to continue in order",
)
@click.option("--npt-ps", default=1000.0, type=float, show_default=True)
@click.option("--log-dir", default="output/lipid-library", show_default=True)
def lipid_library_queue(force_fields: tuple[str, ...], npt_ps: float, log_dir: str):
    """Retired V3 queue; V4 is administered by its isolated replica scheduler."""
    raise click.ClickException(
        "The V3 queue is retired. Use scripts/build_v4_library.py for the V4 queue."
    )


@main.command()
@click.option("--host", "-h", default="127.0.0.1", show_default=True, help="Host to bind to")
@click.option("--port", "-p", default=7788, show_default=True, type=int, help="Port to listen on")
@click.option(
    "--allow-unsafe-deployment",
    is_flag=True,
    envvar="GMXBUILDER_ALLOW_UNSAFE_DEPLOYMENT",
    help=(
        "Explicitly allow an unauthenticated non-loopback listener. Required for "
        "every non-loopback address, including the 0.0.0.0 and :: wildcards."
    ),
)
@click.option(
    "--max-builds",
    "-j",
    default=None,
    type=click.IntRange(min=1),
    help="Maximum concurrent compute tasks (default: up to 4 within the CPU budget)",
)
@click.option(
    "--cpu-cores",
    type=click.IntRange(min=1),
    default=None,
    help="CPU threads exposed to GMXBUILDER (default: half of available threads)",
)
@click.option(
    "--task-threads",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Maximum CPU threads per task; must divide --cpu-cores exactly "
        "(default: largest exact share for the requested concurrency)"
    ),
)
@click.option(
    "--gpu-count",
    type=click.IntRange(min=0),
    default=None,
    help="Number of GPUs exposed to GMXBUILDER (default: GPU 0 only; 0 disables GPU)",
)
@click.option("--reload", is_flag=True, help="Enable auto-reload for development")
def serve(
    host: str,
    port: int,
    allow_unsafe_deployment: bool,
    reload: bool,
    max_builds: int | None,
    cpu_cores: int | None,
    task_threads: int | None,
    gpu_count: int | None,
):
    """Start the GMXBUILDER web interface.

    Open http://HOST:PORT in your browser to use the interactive
    step-by-step system builder.

    Builds beyond --max-builds are placed in a FIFO queue and start
    automatically when a slot frees up.  This limit also controls
    the worker thread-pool size.
    """
    import os

    from gmxbuilder.runtime.hardware import configure_runtime_resources
    from gmxbuilder.web.security import bind_is_loopback, validate_server_bind

    try:
        security = validate_server_bind(
            host,
            allow_unsafe_deployment=allow_unsafe_deployment,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if reload and security.mode == "public":
        raise click.ClickException(
            "--reload is a development feature and is not permitted in public mode"
        )

    configured_max_builds = os.environ.get("GMXBUILDER_MAX_BUILDS", "").strip()
    if max_builds is not None:
        requested_slots = max_builds
        slots_are_explicit = True
    elif configured_max_builds:
        try:
            requested_slots = int(configured_max_builds)
        except ValueError as exc:
            raise click.ClickException("GMXBUILDER_MAX_BUILDS must be a positive integer") from exc
        if requested_slots <= 0:
            raise click.ClickException("GMXBUILDER_MAX_BUILDS must be a positive integer")
        slots_are_explicit = True
    else:
        requested_slots = 4
        slots_are_explicit = False

    try:
        hardware = configure_runtime_resources(
            cpu_cores=cpu_cores,
            gpu_count=gpu_count,
            task_threads=task_threads,
            target_task_slots=requested_slots,
            apply_affinity=True,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if slots_are_explicit and requested_slots > hardware.configured_task_slots:
        raise click.ClickException(
            f"Requested {requested_slots} concurrent tasks, but "
            f"{hardware.configured_cpu_cores} allocated CPU threads with "
            f"{hardware.configured_task_threads} threads per task provide only "
            f"{hardware.configured_task_slots} task slots"
        )
    effective_slots = min(requested_slots, hardware.configured_task_slots)
    os.environ["GMXBUILDER_MAX_BUILDS"] = str(effective_slots)

    import uvicorn

    from gmxbuilder.web.server import app as web_app

    click.echo(f"\n  GMXBUILDER Web Server v{__version__}")
    click.echo(f"  Listening on http://{host}:{port}")
    click.echo(
        f"  Deployment security: {security.mode}; "
        f"authentication={'enabled' if security.authentication_enabled else 'disabled'}"
    )
    if not bind_is_loopback(host):
        if security.mode == "public":
            click.echo(
                "  Warning: public listeners should remain firewalled behind the configured "
                "TLS reverse proxy.",
                err=True,
            )
        else:
            click.echo(
                "  WARNING: unsafe non-loopback deployment is enabled without end-user "
                "authentication. Never expose this listener to the Internet.",
                err=True,
            )
    click.echo(f"  Concurrent task slots: {effective_slots}  (env GMXBUILDER_MAX_BUILDS)")
    click.echo(
        f"  CPU budget: {hardware.configured_cpu_cores}/"
        f"{hardware.detected_cpu_threads} available threads"
    )
    click.echo(
        f"  Per-task CPU limit: {hardware.configured_task_threads} threads "
        f"({hardware.configured_task_slots} exact CPU shares)"
    )
    if hardware.gmx_installed:
        click.echo(f"  GROMACS: {hardware.gmx_version or 'unknown version'} ({hardware.gmx_path})")
    else:
        click.echo("  GROMACS: not found (GROMACS-dependent features disabled)")
    if hardware.configured_gpu_count:
        click.echo(
            f"  GPUs exposed: {hardware.configured_gpu_count} "
            f"({', '.join(hardware.configured_gpu_devices)})"
        )
    else:
        click.echo("  GPUs exposed: 0 (CPU execution)")
    for warning in hardware.warnings:
        click.echo(f"  Warning: {warning}", err=True)
    click.echo("  Press Ctrl+C to stop.\n")

    uvicorn.run(
        web_app,
        host=host,
        port=port,
        reload=reload,
        log_level="info",
        access_log=False,
        # Bound HTTP drain before lifespan cleanup and the service manager's
        # stop deadline. Build executors are still joined during shutdown.
        timeout_graceful_shutdown=12,
    )


if __name__ == "__main__":
    main()
