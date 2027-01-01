"""Prepare independent velocities from one confirmed GROMACS system."""

import hashlib
import json
import math
import re
import shlex
from importlib.resources import files as resource_files

from gmxbuilder import __version__
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.io.mdp import _apply_mdp_overrides, _rendered_assignments
from gmxbuilder.runtime.hardware import normalize_simulation_hardware


def stochastic_mdp(content, velocity_seed, stage):
    """Resolve the integrator/thermostat RNG separately from the initial velocities."""
    pattern = r"(?im)^\s*ld[-_]seed\s*=\s*([^;\n]+).*?$"
    match = re.search(pattern, content)
    base = match[1].strip() if match else "-1"
    key = f"GMXBUILDER.stochastic.v1/{velocity_seed}/{stage}/{base}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 2147483647 + 1
    return re.sub(pattern, "", content).rstrip() + f"\nld-seed = {seed}\n"


def replica_count(config: dict) -> int:
    """An absent count selects a standard export; an explicit count opts in."""
    mode = config.get("replica_equilibration", "independent")
    if mode not in ("independent", "shared"):
        raise ModuleConfigError("Replica equilibration must be independent or shared")
    if mode == "shared" and "replica_count" not in config:
        raise ModuleConfigError("Shared equilibration requires independent replicas")
    if "replica_count" not in config:
        return 1
    count = config["replica_count"]
    if type(count) is not int or not 2 <= count <= 100:
        raise ModuleConfigError("Independent replica count must be an integer from 2 to 100")
    if config.get("write_mdp") is False:
        raise ModuleConfigError("Independent replicas require a solvated simulation package")
    return count


def _production_velocity_mdp(content):
    """Initialize a new trajectory at the first production stage's temperature."""
    params = _rendered_assignments(content)
    try:
        temperatures = {float(value) for value in params.get("ref-t", "").split()}
    except ValueError as exc:
        raise ModuleConfigError(
            "Invalid production reference temperature for shared equilibration"
        ) from exc
    if len(temperatures) != 1 or not all(math.isfinite(t) and t > 0 for t in temperatures):
        raise ModuleConfigError(
            "Shared equilibration requires one positive production reference temperature "
            "for initial velocity generation across all coupling groups."
        )
    return _apply_mdp_overrides(
        content,
        {
            "continuation": "no",
            "gen-vel": "yes",
            "gen-temp": temperatures.pop(),
            "gen-seed": 1,
        },
    )


def prepare_replicas(root, stages, count, hardware, *, atomistic, equilibration="independent"):
    """Generate per-replica branch inputs and embed the shared execution plan."""
    hardware = normalize_simulation_hardware(hardware, replicas=True)
    if len(stages) < 2 or stages[0].stem != "mini":
        raise ModuleConfigError("Independent replicas require minimization and a dynamics stage")
    first = stages[1]
    content = first.read_text()
    params = _rendered_assignments(content)
    if params.get("gen-vel", "").lower() != "yes" or any(
        _rendered_assignments(path.read_text()).get("gen-vel", "no").lower() == "yes"
        for path in stages[2:]
    ):
        raise ModuleConfigError(
            "Independent replicas must generate velocities only in their first dynamics stage"
        )
    base = int(float(params["gen-seed"]))
    branch = 1
    if equilibration == "shared":
        branch = next((i for i, path in enumerate(stages) if path.stem.startswith("production")), 0)
        if branch < 2:
            raise ModuleConfigError(
                "Shared equilibration requires an equilibration stage before production"
            )
        first = stages[branch]
        content = _production_velocity_mdp(first.read_text())
    # GROMACS refuses velocity generation with Parrinello-Rahman under its
    # default warning policy. In this case prepare velocities separately,
    # without integrating or changing the production barostat.
    separate_velocities = (
        equilibration == "shared"
        and _rendered_assignments(content).get("pcoupl", "").lower() == "parrinello-rahman"
    )
    files = []
    seeds = []
    for number in range(1, count + 1):
        seed = base
        attempt = 0
        while seed in seeds or (equilibration == "shared" and seed == base):
            key = f"GMXBUILDER.replica.v1/{base}/{number}/{attempt}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 2147483647 + 1
            attempt += 1
        seeds.append(seed)
        target = root / "mdp" / "replicas" / f"replica-{number:03}" / first.name
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered, replacements = re.subn(
            r"(?im)^(\s*gen[-_]seed\s*=\s*)[^;\n]+", lambda m: m[1] + str(seed), content
        )
        if replacements != 1:
            raise ModuleConfigError("Expected exactly one initial velocity seed in the first MDP")
        if separate_velocities:
            velocity_mdp = target.with_name("initial-velocities.mdp")
            velocity_mdp.write_text(_apply_mdp_overrides(rendered, {"pcoupl": "no"}))
            files.append(velocity_mdp)
            rendered = _apply_mdp_overrides(rendered, {"gen-vel": "no"})
        target.write_text(stochastic_mdp(rendered, seed, first.stem))
        files.append(target)
    plan = {
        "count": count,
        "velocity_seeds": seeds,
        "equilibration": equilibration,
        "branch_stage": first.stem,
        "stages": [p.stem for p in stages],
        "atomistic": atomistic,
        "hardware": hardware,
    }
    if equilibration == "shared":
        plan["shared_velocity_seed"] = base
    write_replica_script(root, plan)
    return plan, files


def launcher_template(name):
    return resource_files("gmxbuilder").joinpath("data", "launchers", name).read_text("utf-8")


def write_replica_script(root, plan, *, fixed_cpu_default=False):
    """Embed the build plan as literal Bash values, without parsing JSON on the node."""
    hardware = plan["hardware"]
    stages = plan["stages"]
    seeds = plan["velocity_seeds"]
    branch = stages.index(plan["branch_stage"]) if "branch_stage" in plan else 1
    stamp = [plan["atomistic"], stages, seeds]
    if branch > 1:
        stamp.append(["shared", branch])
    defaults = {
        "launcher_version": __version__,
        "default_threads": hardware["cpu_threads"],
        "default_ranks": hardware["mpi_ranks"],
        "default_gpu": int(hardware["use_gpu"]),
        "default_gmx": hardware["gmx_command"],
        "default_mode": hardware["mode"],
        "default_launcher": hardware["mpi_launcher"],
        "default_pin": hardware["pin"],
        "atomistic": int(plan["atomistic"]),
        "stamp_header": json.dumps(stamp),
        "branch_index": branch,
    }
    parts = ["#!/usr/bin/env bash", "set -euo pipefail", "export LC_ALL=C"]
    parts.extend(f"{name}={shlex.quote(str(value))}" for name, value in defaults.items())
    parts += [f"stages=({shlex.join(stages)})", f"seeds=({shlex.join(list(map(str, seeds)))})"]
    if fixed_cpu_default:
        parts.append("CPU_THREADS=${CPU_THREADS-$default_threads}")
    parts += [
        launcher_template(name)
        for name in (
            "resources.bash",
            "monitor.bash",
            "extensions.bash",
            "replicas.bash",
            "supervisor.bash",
        )
    ]
    run = root / "run_md.sh"
    run.write_text("\n".join(parts), encoding="utf-8")
    run.chmod(0o755)


def replica_instructions(count, equilibration="independent"):
    if equilibration == "shared":
        preparation = (
            "Minimization and equilibration run once in runs/shared-equilibration/. "
            "The replicas start production from its final GRO coordinates and box, "
            "with new velocities at the production temperature. Each then continues "
            "from its own checkpoint. See independent_replicas in manifest.json for the seeds."
        )
    else:
        preparation = (
            "Minimization runs once. Each replica starts from the minimized coordinates "
            "with independent velocities."
        )
    return (
        f"Simulation replicas ({count} trajectories)\n"
        f"Run ./run_md.sh to launch the trajectories. {preparation}\n"
        "On Linux, use Bash, standard system utilities and GROMACS.\n"
        "The launcher prompts for concurrency in a terminal. In batch, pass --jobs N;\n"
        "without it, the launcher uses the largest safe number of replicas.\n"
        "Use --dry-run to inspect the allocation or --replica N to run/resume one replica.\n"
        "Each replica has its own seed, checkpoints and output in runs/replica-NNN/.\n"
        "CPU_THREADS and MPI_RANKS apply to each replica. GPU mode detects available NVIDIA\n"
        "or AMD devices on the execution node. GPU_IDS optionally limits logical device IDs.\n"
        "Use a scheduler allocation for exclusive access against other users' jobs.\n"
        "The common coordinates, topology and minimized state are shared by every replica.\n"
    )
