"""Generate the standalone single-simulation Bash launcher."""

import shlex

from gmxbuilder import __version__
from gmxbuilder.modules.export.replicas import launcher_template
from gmxbuilder.runtime.hardware import normalize_simulation_hardware


def write_single_script(path, stages, execution, *, atomistic):
    hardware = normalize_simulation_hardware(execution)
    ids = ",".join(map(str, hardware["gpu_ids"]))
    defaults = {
        "launcher_version": __version__,
        "atomistic": int(atomistic),
        "DEFAULT_CPU_THREADS": hardware["cpu_threads"],
        "DEFAULT_MPI_RANKS": hardware["mpi_ranks"],
        "DEFAULT_GPU_COUNT": hardware["gpu_count"],
        "default_gpu": int(hardware["use_gpu"]),
        "default_ids": ids,
        "default_selection": ids if ids and ids != "0" else "auto",
        "default_mode": hardware["mode"],
        "default_gmx": hardware["gmx_command"],
        "default_launcher": hardware["mpi_launcher"],
        "default_pin": hardware["pin"],
    }
    parts = ["#!/usr/bin/env bash", "set -euo pipefail", "export LC_ALL=C"]
    parts.extend(f"{key}={shlex.quote(str(value))}" for key, value in defaults.items())
    parts.append(f"stages=({shlex.join([stage for stage, _ in stages])})")
    parts.append("declare -A stage_files=()")
    parts.extend(f"stage_files[{shlex.quote(s)}]={shlex.quote(f)}" for s, f in stages)
    for section in (
        "resources",
        "monitor",
        "extensions",
        "single",
        "supervisor",
    ):
        parts.append(launcher_template(section + ".bash"))
    path.write_text("\n".join(parts), encoding="utf-8")
    path.chmod(0o755)
