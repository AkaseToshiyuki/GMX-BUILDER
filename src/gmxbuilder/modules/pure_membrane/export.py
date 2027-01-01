"""Export for protein-free bilayers."""

from pathlib import Path

from gmxbuilder.modules.export.exporter import ExportModule


class PureMembraneExportModule(ExportModule):
    """Export dry or solvated pure bilayer coordinates and topology."""

    description = "Export a pure bilayer GROMACS package"

    pipeline_type = "pure-membrane"

    @staticmethod
    def _write_readme(
        path: Path, system_name, seed, force_field, water_model, mdp_paths, *args, **kwargs
    ):
        if mdp_paths:
            return ExportModule._write_readme(
                path, system_name, seed, force_field, water_model, mdp_paths, *args, **kwargs
            )
        (path.parent / "run_md.sh").unlink(missing_ok=True)
        path.write_text(
            "GMXBUILDER Pure Bilayer — dry structure export\n"
            "================================================\n\n"
            "Solvation was disabled by the user. This package contains the relaxed "
            "protein-free bilayer coordinates, force-field files, topology, and "
            "index groups. It intentionally contains no solvent, ions, MDP files, "
            "or simulation launcher. Add a physically appropriate environment "
            "before using the dry bilayer for molecular dynamics.\n\n"
            "Coordinates are in structure/, the topology and its force-field "
            "database in topology/. manifest.json records how this bilayer was "
            "built and rebuilds it with `gmxbuilder build -c manifest.json`.\n",
            encoding="utf-8",
        )
