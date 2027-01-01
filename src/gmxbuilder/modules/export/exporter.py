"""Module 5: Export — write complete GROMACS simulation package."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.system import System
from gmxbuilder.io.gro import GROWriter
from gmxbuilder.io.mdp import MDPWriter, derive_velocity_seed
from gmxbuilder.io.pdb import PDBWriter
from gmxbuilder.io.top import TopologyWriter
from gmxbuilder.modules import register_module
from gmxbuilder.modules.export.layout import (
    FORCEFIELD_DIR,
    LEGACY_ROOT_ARTIFACTS,
    LEGACY_TOPOLOGY_SUFFIXES,
    MDP_DIR,
    STRUCTURE_DIR,
    TOPOLOGY_DIR,
)
from gmxbuilder.modules.export.naming import (
    confined_archive_path,
    record_authoritative_archive,
    validated_system_name,
)
from gmxbuilder.modules.export.replicas import (
    prepare_replicas,
    replica_count,
    replica_instructions,
)
from gmxbuilder.modules.export.single import write_single_script
from gmxbuilder.pipeline.base import BaseModule, ModuleResult
from gmxbuilder.pipeline.provenance import build_manifest, readable_summary, write_package_manifest


@register_module
class ExportModule(BaseModule):
    """Write the final GROMACS simulation package.

    The package is sorted rather than flat; see
    :mod:`gmxbuilder.modules.export.layout` for the layout and for why the
    nesting is safe for ``grompp``. The root holds only what a person opens
    first: what to cite, what was built, and the command that runs it.
    """

    name = "export"
    pipeline_type = "membrane-bilayer"
    description = "Write complete GROMACS simulation package (.gro, .top, .ndx, .itp, .mdp)"

    def validate_config(self, config: dict) -> bool:
        self.validate_config_keys(
            config,
            {
                "output_dir",
                "system_name",
                "write_mdp",
                "mdp_params",
                "simparams",
                "execution_hardware",
                "replica_count",
                "replica_equilibration",
                "ion_restraints",
                "seed",
            },
        )
        replica_count(config)
        if "ion_restraints" in config:
            from gmxbuilder.modules.ions.structural import checked_ids

            try:
                checked_ids(config["ion_restraints"])
            except ValueError as exc:
                raise ModuleConfigError(str(exc)) from exc
            if config["ion_restraints"] and not config.get("write_mdp", True):
                raise ModuleConfigError("Ion restraints require equilibration MDP files")
        if "write_mdp" in config and not isinstance(config["write_mdp"], bool):
            raise ModuleConfigError("export.write_mdp must be true or false")
        for key in ("mdp_params", "simparams", "execution_hardware"):
            if key in config and not isinstance(config[key], dict):
                raise ModuleConfigError(f"export.{key} must be an object")
        if "system_name" in config:
            validated_system_name(config["system_name"], default="system")
        return True

    def run(self, system: System, config: dict) -> ModuleResult:
        from gmxbuilder.modules.solvation.membrane_exclusion import assert_membrane_water_free
        from gmxbuilder.pipeline.progress import report_progress

        assert_membrane_water_free(system)

        output_dir = Path(config.get("output_dir", "./output"))
        system_name = validated_system_name(config.get("system_name"), default="system")
        write_mdp = config.get("write_mdp", True)
        count = replica_count(config)
        equilibration = config.get("replica_equilibration", "independent")
        replica_plan = None
        extra_files = []
        log = []

        output_dir.mkdir(parents=True, exist_ok=True)
        structure_dir = output_dir / STRUCTURE_DIR
        topology_dir = output_dir / TOPOLOGY_DIR
        self._clear_previous_export(output_dir)
        for directory in (structure_dir, topology_dir):
            directory.mkdir(parents=True, exist_ok=True)

        # ---- 0. Write index (.ndx) file ----
        report_progress(0.02, "Writing the index file")
        ndx_path = structure_dir / "index.ndx"
        self._write_index(system, ndx_path)
        log.append("Wrote index.ndx")

        # ---- 1. Write .gro + .pdb (input.gro + input.pdb) ----
        report_progress(0.05, "Writing coordinates")
        gro_path = structure_dir / "input.gro"
        GROWriter.write(system.structure, gro_path, title=f"GMXBUILDER: {system_name}")
        from gmxbuilder.modules.membrane.galactose_rings import validate_export

        validate_export(system, gro_path)
        log.append("Wrote input.gro")
        # Optional visual reference: both serials and residue IDs must fit.
        # Use the writer's own check so a PDB limit cannot block a GRO package.
        if PDBWriter.identifiers_fit(system.structure):
            pdb_path = structure_dir / "input.pdb"
            PDBWriter.write(system.structure, pdb_path, title=f"GMXBUILDER: {system_name}")
            log.append("Wrote input.pdb")
        else:
            log.append(
                "Skipped input.pdb (PDB identifier limits exceeded: at most 99999 atoms "
                "and residue IDs from -999 to 9999; use structure/input.gro instead)"
            )

        # ---- 2. Write topology and flat root-level parameter files ----
        report_progress(0.10, "Writing the topology and parameter files")
        top_path = topology_dir / "topol.top"
        # Read the force field from system metadata (set by ForceFieldAssigner)
        ff_name = system.metadata.get("force_field", config.get("protein", "amber14sb"))
        ff_config = {
            "protein": ff_name,
            "lipid_ff": system.metadata.get("lipid_ff", ff_name),
            "water_model": system.metadata.get(
                "water_model", system.metadata.get("ff_water_model", "tip3p")
            ),
            "ligand_parameters": system.metadata.get("ligand_parameters", {}),
            "native_nucleic_topologies": system.metadata.get("native_nucleic_topologies", []),
        }
        tw = TopologyWriter(force_field=ff_name, ff_config=ff_config, simulation_restraints=True)
        tw.write_top(system.structure, top_path, system_name=system_name, topology=system.topology)
        log.append("Wrote topol.top")

        # ---- 3. Write MDP files ----
        report_progress(0.15, "Writing the MDP protocol")
        written: list[Path] = []
        execution_hardware: dict[str, object] = {}
        if write_mdp:
            mdp_dir = output_dir / MDP_DIR
            mdp_writer = MDPWriter()

            # simparams comes from system.metadata (set by web server or CLI)
            sim = system.metadata.get("simparams", config.get("simparams", {}))
            requested = dict(config.get("mdp_params", {}))
            from gmxbuilder.core.enums import ComponentKind

            has_membrane = bool(system.component_by_kind(ComponentKind.MEMBRANE))
            has_protein = bool(system.component_by_kind(ComponentKind.PROTEIN))
            has_nucleic = bool(system.component_by_kind(ComponentKind.NUCLEIC_ACID))
            lipid_ff = str(system.metadata.get("lipid_ff", "")).lower()
            has_lipid_dihedral_restraints = has_membrane and tw.has_lipid_dihedrals
            # Workflow metadata, execution hardware, and per-stage MDP values
            # are separate contracts. The completed system supplies only the
            # scientific context that a browser must not be allowed to forge.
            mdp_context = {
                "force_field": ff_name,
                "force_field_family": (
                    "charmm"
                    if str(ff_name).lower().startswith("charmm")
                    else "opls"
                    if str(ff_name).lower().startswith("opls")
                    else "amber"
                ),
                "has_membrane": has_membrane,
                "n_tc_groups": 3 if has_membrane and has_protein else 2,
                # The existing POSRES macro controls all solute macromolecule
                # ITPs, including native DNA/RNA position restraints.
                "protein_position_restraints": has_protein or has_nucleic,
                "lipid_position_restraints": has_membrane,
                "lipid_dihedral_restraints": has_lipid_dihedral_restraints,
                "gen_seed": derive_velocity_seed(
                    system.metadata.get("seed", config.get("seed", 42))
                ),
                **self._scientific_geometry_context(system, has_membrane=has_membrane),
            }
            raw_sim = {**requested, **dict(sim or {})}
            self._validate_override_keys(raw_sim)
            normalized_sim = mdp_writer.normalize_simulation_config(raw_sim, mdp_context)
            minimization = normalized_sim["minimization"]
            eq_stages = normalized_sim["eq_stages"]
            prod_iters = normalized_sim["prod_iters"]
            derived_velocity_seed = int(mdp_context["gen_seed"])
            for stage in [*eq_stages, *prod_iters]:
                if int(stage.get("gen_seed", -1)) == -1:
                    stage["gen_seed"] = derived_velocity_seed
            requested_dih = eq_stages or []
            if eq_stages:
                enabled_indices = [
                    index for index, stage in enumerate(eq_stages) if stage.get("enabled", True)
                ]
                if enabled_indices and enabled_indices[-1] < len(eq_stages) - 1:
                    last_enabled = eq_stages[enabled_indices[-1]]
                    remaining_restraints = {
                        key: float(last_enabled.get(key, 0.0))
                        for key in ("bb", "sc", "lipid", "dih")
                        if float(last_enabled.get(key, 0.0)) > 0.0
                    }
                    if remaining_restraints:
                        log.append(
                            "WARNING: later equilibration stages were disabled while the "
                            "last enabled stage still has restraints "
                            f"{remaining_restraints}; production removes them immediately"
                        )
            if not has_lipid_dihedral_restraints and any(
                stage.get("enabled", True) and float(stage.get("dih", 0)) > 0
                for stage in requested_dih
            ):
                log.append(
                    "WARNING: lipid dihedral restraints were requested but are unavailable "
                    f"for the exact {lipid_ff or 'selected'} lipid topology; the generated "
                    "MDP omits DIHRES instead of silently declaring an unused macro"
                )

            written = mdp_writer.generate_all(
                mdp_dir,
                mdp_context,
                eq_stages=eq_stages,
                prod_iters=prod_iters,
                minimization=minimization,
            )
            velocity_seed = mdp_writer.last_velocity_seed
            log.append(f"Wrote {len(written)} .mdp files to {MDP_DIR}/")
            from gmxbuilder.runtime.hardware import normalize_simulation_hardware

            execution_hardware = normalize_simulation_hardware(
                config.get("execution_hardware"), replicas=count > 1
            )

        ion_plan = None
        if config.get("ion_restraints"):
            from gmxbuilder.modules.export.structural_ions import apply_ion_restraints

            ion_plan = apply_ion_restraints(system, config["ion_restraints"], top_path, written)
            log.append(f"Equilibration restraints for {len(ion_plan['atoms'])} uploaded ions")

        # ---- 3.5 Write run script + README (one-click launcher) ----
        report_progress(0.19, "Writing the run script")
        readme_path = output_dir / "README.txt"
        self._write_readme(
            readme_path,
            system_name,
            system.metadata.get("seed", 42),
            ff_name,
            ff_config["water_model"],
            written,
            execution_hardware,
            velocity_seed=velocity_seed if write_mdp else None,
            build_summary=readable_summary(system),
            count=count,
            equilibration=equilibration,
        )
        advice = system.metadata.get("membrane_composition_warnings") or []
        if advice:
            with readme_path.open("a", encoding="utf-8") as handle:
                for item in advice:
                    handle.write(f"\nMembrane warning: {item['message']}\n")
        log.append("Wrote README.txt")
        research_ligands = [
            name
            for name, params in ff_config["ligand_parameters"].items()
            if params.get("export_eligibility") == "research_only"
        ]
        if research_ligands:
            notice = (
                "EXPERIMENTAL LOCAL CHARMM LIGAND ASSIGNMENT: "
                + ", ".join(research_ligands)
                + "\nPhysical accuracy has not been validated. This is not official CGenFF "
                "output. Review topology/*_assignment.json before using this model.\n\n"
            )
            readme_path.write_text(notice + readme_path.read_text())
            log.append(notice.strip())
        from gmxbuilder.runtime.citations import atomistic_citations

        citations_path = output_dir / "CITATIONS.json"
        citations_path.write_text(
            json.dumps(atomistic_citations(system.metadata), indent=2) + "\n",
            encoding="utf-8",
        )
        log.append("Wrote CITATIONS.json")
        if count > 1:
            replica_plan, extra_files = prepare_replicas(
                output_dir,
                written,
                count,
                execution_hardware,
                atomistic=True,
                equilibration=equilibration,
            )

        elif write_mdp:
            run_script_path = output_dir / "run_md.sh"
            self._write_run_script(
                run_script_path,
                system_name,
                system.metadata.get("seed", 42),
                written,
                execution_hardware,
            )
            log.append("Wrote run_md.sh")

        if write_mdp:
            from gmxbuilder.core.enums import ComponentKind

            if system.component_by_kind(ComponentKind.SOLVENT):
                preflight = self._preflight(
                    output_dir,
                    [*written, *(f for f in extra_files if f.suffix == ".mdp")],
                )
            else:
                preflight = {"status": "not_run", "reason": "Dry coordinate export"}
            message = "GROMACS input preflight: " + (
                str(preflight["unique_inputs"]) + " distinct stage inputs passed"
                if preflight["status"] == "passed"
                else "NOT VERIFIED - " + preflight["reason"]
            )
            log.append(message)
            with readme_path.open("a") as fp:
                fp.write("\n" + message + "\n")

        # ---- 3.9 Write the replayable manifest ----
        # After every other file exists so the inventory is complete, and
        # before the archive so the manifest is inside it.
        report_progress(0.91, "Recording how the system was built")
        manifest = build_manifest(
            system,
            system_name=system_name,
            seed=int(system.metadata.get("seed", config.get("seed", 42))),
            files=[],
        )
        manifest["pipeline_type"] = self.pipeline_type
        manifest["modules"]["export"] = {"write_mdp": write_mdp}
        if write_mdp:
            manifest["modules"]["export"]["execution_hardware"] = execution_hardware
            manifest["provenance"]["initial_velocity_seed"] = velocity_seed
            manifest["grompp_preflight"] = preflight
            manifest["modules"]["simparams"] = normalized_sim
        if replica_plan:
            manifest["independent_replicas"] = replica_plan
            manifest["modules"]["export"].update(
                replica_count=count,
                replica_equilibration=equilibration,
            )
        if ion_plan:
            manifest["structural_ions"] = ion_plan
            manifest["modules"]["export"]["ion_restraints"] = config["ion_restraints"]
        manifest["membrane_composition_warnings"] = advice
        if diagnostics := system.metadata.get("galactose_ring_diagnostics"):
            manifest["galactose_ring_diagnostics"] = diagnostics

        # ---- 4. Write ZIP archive ----
        report_progress(0.95, "Packing the download archive")
        zip_path = confined_archive_path(output_dir, system_name)
        self._write_archive(
            output_dir,
            zip_path,
            written,
            manifest=manifest,
            include_run_script=write_mdp,
            extra_files=extra_files,
        )
        log.extend(["Wrote manifest.json", f"Wrote {zip_path.name}"])

        return ModuleResult(
            success=True,
            system=system,
            log=log
            + [
                f"  {STRUCTURE_DIR}/input.gro — {system.num_atoms} atoms",
                f"  {STRUCTURE_DIR}/index.ndx — index groups (System/SOLU/MEMB/SOLV)",
                f"  {TOPOLOGY_DIR}/topol.top — simulation-ready topology",
                f"  {TOPOLOGY_DIR}/{FORCEFIELD_DIR}/ — bundled force-field database",
                f"  {MDP_DIR}/ — {len(written)} generated MD parameter files",
                "  manifest.json — replay this build with `gmxbuilder build -c manifest.json`",
                "  run_md.sh — executable one-click GROMACS launcher",
                f"  {system_name}.zip — complete package",
            ],
        )

    @staticmethod
    def _validate_override_keys(value):
        """Detect aliases before the stage writer combines them into a single spelling."""
        if isinstance(value, list):
            for item in value:
                ExportModule._validate_override_keys(item)
        elif isinstance(value, dict):
            for key, items in value.items():
                if key in ("mdp_overrides", "em_overrides") and isinstance(items, dict):
                    names = {str(k).lower().replace("_", "-") for k in items}
                    if len(names) != len(items):
                        raise ModuleConfigError(f"Duplicate MDP key aliases in {key}")
                elif isinstance(items, (list, dict)):
                    ExportModule._validate_override_keys(items)

    @staticmethod
    def _preflight(root, mdps):
        """Compile final inputs, including branch MDPs, without any dynamics."""
        from gmxbuilder.modules.export.preflight import check_inputs
        from gmxbuilder.runtime.hardware import find_gromacs_executable

        executable = find_gromacs_executable()
        if not executable:
            return {"status": "not_run", "reason": "GROMACS executable unavailable"}
        seen = set()
        stages = []
        unique = []
        for path in mdps:
            stage = str(path.relative_to(root))
            stages.append(stage)
            # Replica seed substitutions are the only permitted numeric difference.
            content = re.sub(
                r"(?im)^([ \t]*(?:gen|ld)[-_]seed[ \t]*=[ \t]*)[0-9]+[ \t]*$",
                r"\g<1>1",
                path.read_text(),
            )
            if content in seen:
                continue
            seen.add(content)
            unique.append(stage)
        check_inputs(root, executable, unique, atomistic=True)
        return {"status": "passed", "unique_inputs": len(unique), "stages": stages, "maxwarn": 0}

    @staticmethod
    def _clear_previous_export(output_dir: Path) -> None:
        """Remove what an earlier export left in the package root.

        An export directory is reused across reruns. Before the layout was
        sorted, every topology and coordinate file lived here; leaving those
        behind would put a stale ``topol.top`` beside the new
        ``topology/topol.top``, and nothing on disk would say which one
        ``grompp`` had actually read. Only the flat artefacts of an earlier
        export are removed -- never a subdirectory a user may have added.
        """
        (output_dir / "replica_runner.py").unlink(missing_ok=True)
        for name in LEGACY_ROOT_ARTIFACTS:
            (output_dir / name).unlink(missing_ok=True)
        for path in output_dir.glob("*"):
            if path.is_file() and path.suffix in LEGACY_TOPOLOGY_SUFFIXES:
                path.unlink(missing_ok=True)
        for directory in (MDP_DIR, STRUCTURE_DIR, TOPOLOGY_DIR):
            shutil.rmtree(output_dir / directory, ignore_errors=True)

    @staticmethod
    def _scientific_geometry_context(
        system: System, *, has_membrane: bool
    ) -> dict[str, list[float]]:
        """Return trusted periodic geometry used by final MDP validation.

        For a membrane, X/Y are intentionally periodic through the bilayer, so
        solute-to-face clearance is meaningful only along Z.  Solution systems
        require clearance on all three periodic axes.
        """
        box = np.asarray(system.structure.box_vectors, dtype=float)
        try:
            inverse = np.linalg.inv(box)
        except np.linalg.LinAlgError as exc:
            raise ModuleConfigError("Periodic box vectors are singular") from exc
        heights = 1.0 / np.linalg.norm(inverse, axis=0)
        if not np.isfinite(heights).all() or np.any(heights <= 0):
            raise ModuleConfigError("Periodic box heights must be finite and positive")

        context = {"periodic_box_heights_nm": heights.tolist()}
        from gmxbuilder.core.enums import ComponentKind

        solute_indices = sorted(
            {
                int(index)
                for component in system.components
                if component.kind not in {ComponentKind.SOLVENT, ComponentKind.IONS}
                for index in component.atom_indices
            }
        )
        if not solute_indices:
            return context
        coordinates = np.asarray(system.structure.coordinates[solute_indices], dtype=float)
        fractional = (coordinates @ inverse) % 1.0
        axes = (2,) if has_membrane else (0, 1, 2)
        face_distances = [
            float(np.min(np.minimum(fractional[:, axis], 1.0 - fractional[:, axis])))
            * float(heights[axis])
            for axis in axes
        ]
        context["solute_face_distances_nm"] = face_distances
        return context

    @staticmethod
    def _topology_members(output_dir: Path) -> set[Path]:
        """Resolve only safe, reachable local topology includes.

        An include is resolved against the directory of the file that contains
        it, exactly as ``grompp`` resolves it. That is what lets the
        force-field database sit in its own directory while still including
        its own members by bare name, and it is why this cannot simply join
        every include onto the package root.

        The confinement check is unchanged and still the point: a topology
        that includes its way outside the package is not packaged.
        """
        root = output_dir.resolve()
        pending = [output_dir / TOPOLOGY_DIR / "topol.top"]
        members: set[Path] = set()
        include_pattern = re.compile(r'^\s*#include\s+"([^"]+)"')
        while pending:
            path = pending.pop()
            resolved = path.resolve()
            if resolved in members or root not in (resolved, *resolved.parents):
                continue
            if not resolved.is_file() or resolved.is_symlink():
                continue
            members.add(resolved)
            for line in resolved.read_text(errors="replace").splitlines():
                match = include_pattern.match(line)
                if match:
                    pending.append(resolved.parent / match.group(1))
        return members

    @classmethod
    def _write_archive(
        cls,
        output_dir: Path,
        zip_path: Path,
        written_mdp: list[Path],
        *,
        manifest: dict,
        include_run_script: bool,
        extra_files=(),
    ) -> None:
        """Archive the current run manifest, never unrelated stale files."""
        topology_members = cls._topology_members(output_dir)
        candidates = {
            output_dir / STRUCTURE_DIR / "input.gro",
            output_dir / STRUCTURE_DIR / "input.pdb",
            output_dir / STRUCTURE_DIR / "index.ndx",
            output_dir / "README.txt",
            output_dir / "CITATIONS.json",
            *topology_members,
            # Only reports beside molecule ITPs reachable from this topology.
            *(
                path.with_name(path.stem + "_assignment.json")
                for path in topology_members
                if path.suffix == ".itp" and path.parent == (output_dir / TOPOLOGY_DIR).resolve()
            ),
            *written_mdp,
            *extra_files,
        }
        if include_run_script:
            candidates.add(output_dir / "run_md.sh")
        members = sorted(
            path.resolve() for path in candidates if path.is_file() and not path.is_symlink()
        )
        members.append(write_package_manifest(output_dir, manifest, members))
        zip_path.unlink(missing_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in members:
                archive.write(path, path.relative_to(output_dir.resolve()))
        record_authoritative_archive(zip_path)

    @staticmethod
    def _index_groups(system) -> dict[str, list[int]]:
        """Return non-overlapping, scientifically named 1-based index groups.

        Uses System components for reliable classification:
        MEMBRANE → MEMB, SOLVENT+IONS → SOLV, everything else → SOLU.
        Ligands and cofactors are solutes, not membrane atoms.
        """
        from gmxbuilder.core.enums import ComponentKind

        solu: list[int] = []
        memb: list[int] = []
        solv: list[int] = []

        for comp in system.components:
            indices = [int(i) + 1 for i in comp.atom_indices]  # 1-based
            if comp.kind == ComponentKind.MEMBRANE:
                memb.extend(indices)
            elif comp.kind in (ComponentKind.SOLVENT, ComponentKind.IONS):
                solv.extend(indices)
            else:
                solu.extend(indices)

        solu.sort()
        memb.sort()
        solv.sort()
        groups = {
            "System": list(range(1, system.num_atoms + 1)),
            "SOLU": solu,
        }
        if memb:
            groups["MEMB"] = memb
        groups["SOLV"] = solv
        if memb:
            groups["SOLU_MEMB"] = sorted(solu + memb)
        return groups

    @classmethod
    def _write_index(cls, system, path):
        """Generate the exact index groups referenced by generated MDP files."""
        groups = cls._index_groups(system)

        with open(path, "w") as fh:
            fh.write("; GMXBUILDER — index file\n")
            for name, indices in groups.items():
                fh.write(f"\n[ {name} ]\n")
                fh.writelines(
                    " ".join(str(x) for x in indices[j : j + 15]) + "\n"
                    for j in range(0, len(indices), 15)
                )

    @staticmethod
    def _write_readme(
        path: Path,
        system_name: str,
        seed: int,
        force_field: str,
        water_model: str,
        mdp_paths: list[Path],
        execution_hardware: dict[str, object] | None = None,
        *,
        velocity_seed: int | None = None,
        build_summary: str = "",
        count: int = 1,
        equilibration: str = "independent",
    ) -> None:
        """Generate a README with usage instructions and file descriptions."""
        mdp_listing = (
            "\n".join(
                f"    {mdp_path.name:<20s} — generated simulation stage" for mdp_path in mdp_paths
            )
            or "    (MDP generation was disabled)"
        )
        root = path.parent
        coordinate_listing = [
            f"    {STRUCTURE_DIR}/input.gro       — starting coordinates",
        ]
        if (root / STRUCTURE_DIR / "input.pdb").is_file():
            coordinate_listing.append(
                f"    {STRUCTURE_DIR}/input.pdb       — optional visualization coordinates"
            )
        coordinate_listing.extend(
            [
                f"    {STRUCTURE_DIR}/index.ndx       — index groups referenced by the MDP files",
                f"    {TOPOLOGY_DIR}/topol.top         — master topology",
            ]
        )
        parameter_suffixes = set(LEGACY_TOPOLOGY_SUFFIXES)

        def _listing(directory: Path, prefix: str) -> list[str]:
            if not directory.is_dir():
                return []
            return [
                f"    {prefix}{candidate.name}"
                for candidate in sorted(directory.iterdir())
                if candidate.is_file() and candidate.suffix.lower() in parameter_suffixes
            ]

        molecule_files = _listing(root / TOPOLOGY_DIR, f"{TOPOLOGY_DIR}/")
        forcefield_files = _listing(
            root / TOPOLOGY_DIR / FORCEFIELD_DIR, f"{TOPOLOGY_DIR}/{FORCEFIELD_DIR}/"
        )
        parameter_listing = (
            "\n".join(molecule_files + forcefield_files)
            or "    (no separate parameter files were generated)"
        )
        production_names = [
            mdp_path.stem for mdp_path in mdp_paths if mdp_path.stem.startswith("production")
        ]
        final_production = production_names[-1] if production_names else "production"
        hardware = execution_hardware or {}
        cpu_threads = int(hardware.get("cpu_threads", 1))
        mpi_ranks = int(hardware.get("mpi_ranks", 1))
        omp_threads = int(hardware.get("omp_threads", 1))
        mpi_mode = str(hardware.get("mode", "thread-mpi"))
        gpu_ids = ",".join(str(value) for value in hardware.get("gpu_ids", []))
        gpu_description = gpu_ids if hardware.get("use_gpu") else "disabled"
        quick_start = (
            replica_instructions(count, equilibration).rstrip()
            if count > 1
            else f"""  1. Make the run script executable:
       chmod +x run_md.sh

  2. Run the full simulation pipeline:
       ./run_md.sh

     An interactive terminal opens the simulation monitor. Q stops this run.
     Position restraints reference structure/input.gro at every stage.
     Run the script again to continue, or choose Archive & restart.
     The generated hardware defaults can be overridden with the
     environment variables listed below.

  3. Inspect progress without starting a simulation:
       ./run_md.sh --status
     Or follow the production log:
       tail -f {final_production}.log"""
        )
        readme = f"""==================================================================
  GMXBUILDER — GROMACS Simulation Package
==================================================================

  System:      {system_name}
  Force field: {force_field}
  Water model: {water_model.upper()}
  Seed:        {seed}
  Velocity seed: {velocity_seed if velocity_seed is not None else "not generated"}
  Date:        {__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M")}

==================================================================
  Quick Start
==================================================================

{quick_start}

==================================================================
  How This System Was Built
==================================================================

{build_summary or "  (no build record was available)"}

  Per-file sizes and the full machine-readable record are in
  manifest.json. Restore the original inputs under the names recorded
  there, beside the manifest. Replay with:

    gmxbuilder build -c manifest.json

==================================================================
  File Listing
==================================================================

  Coordinates & Topology
{chr(10).join(coordinate_listing)}

  Force-field and molecule parameters
  Everything below is included by topol.top. The files directly under
  {TOPOLOGY_DIR}/ describe this system; {TOPOLOGY_DIR}/{FORCEFIELD_DIR}/ is the
  bundled force-field database, copied unchanged. GROMACS resolves each
  #include against the directory of the file containing it, so the package
  works wherever it is unpacked -- but keep the directories together.
{parameter_listing}

  MD Parameters (mdp/)
{mdp_listing}

  Package root
    run_md.sh             — One-click MD simulation launcher
    README.txt            — This file
    manifest.json         — The whole build, machine-readable. Rebuild this
                            exact system with:
                              gmxbuilder build -c manifest.json
    CITATIONS.json        — What to cite for this system

"""
        if count == 1:
            readme += f"""==================================================================
  Running Individual Stages
==================================================================

  To run a single stage manually (e.g., minimisation):

    gmx grompp -f {MDP_DIR}/mini.mdp \\
               -c {STRUCTURE_DIR}/input.gro \\
               -r {STRUCTURE_DIR}/input.gro \\
               -p {TOPOLOGY_DIR}/topol.top \\
               -n {STRUCTURE_DIR}/index.ndx \\
               -o mini.tpr
    gmx mdrun -deffnm mini -c mini.gro

  To continue production from a checkpoint:

    gmx mdrun -s {final_production}.tpr -cpi {final_production}.cpt -append

==================================================================
  Environment Variables
==================================================================

  GMX_BIN      GROMACS executable             [default: {hardware.get("gmx_command", "gmx")}]
  MPI_MODE     thread-mpi | external-mpi      [default: {mpi_mode}]
  CPU_THREADS  total CPU threads              [default: {cpu_threads}]
  MPI_RANKS    MPI or thread-MPI ranks        [default: {mpi_ranks}]
  OMP_THREADS  OpenMP threads per rank        [default: {omp_threads}]
  GPU_COUNT    number of selected GPUs        [default: {hardware.get("gpu_count", 0)}]
  GPU_IDS      comma-separated logical IDs    [default: {gpu_description}]
  USE_GPU      1 to expose GPU_IDS to mdrun   [default: {1 if hardware.get("use_gpu") else 0}]
  MPI_LAUNCHER mpirun | mpiexec | srun        [default: {hardware.get("mpi_launcher", "mpirun")}]

  CPU_THREADS must equal MPI_RANKS × OMP_THREADS. For external MPI,
  use a GROMACS executable compiled with external MPI (usually gmx_mpi).

==================================================================
"""
        path.write_text(readme)

    @staticmethod
    def _write_run_script(
        path: Path,
        system_name: str,
        seed: int,
        _mdp_paths: list[Path],
        execution_hardware: dict[str, object] | None = None,
    ) -> None:
        write_single_script(
            path,
            [(p.stem, p.name) for p in _mdp_paths],
            execution_hardware,
            atomistic=True,
        )
