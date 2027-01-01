"""Module 7: neutralize a solvated system and add salt by replacing water."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from gmxbuilder.core.chemistry import WATER_VOLUME_NM3
from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.geometry.periodic import wrap_periodic_coordinates
from gmxbuilder.modules import register_module
from gmxbuilder.modules.ions.catalog import (
    KNOWN_ANIONS,
    KNOWN_CATIONS,
    ion_charge,
    supported_ions,
    validate_ion_identities,
)
from gmxbuilder.modules.ions.neutralize import compute_net_charge
from gmxbuilder.modules.solvation.water_models import WaterRegistry
from gmxbuilder.pipeline.base import BaseModule, ModuleResult

# Avogadro's constant times 1e-24 L/nm^3: convert mol/L * nm^3 to ion count.
_AVOGADRO_NM3 = 0.602214076
_METHODS = {"replace", "random", "mc"}


@dataclass(frozen=True)
class _WaterSite:
    oxygen_index: int
    atom_indices: tuple[int, ...]
    coordinate: np.ndarray


@register_module
class IonBuilder(BaseModule):
    """Add ions at solvent sites, removing each selected water molecule."""

    name = "ions"
    description = "Neutralize system charge and add salt ions"

    def validate_config(self, config: dict) -> bool:
        self.validate_config_keys(
            config,
            {
                "cations",
                "anions",
                "cation",
                "anion",
                "concentration",
                "neutralize",
                "neutralize_cation",
                "neutralize_anion",
                "ion_method",
                "exclusion_radius",
                "seed",
            },
        )
        cations, anions, concentrations, neutralize, neut_cat, neut_ani = self._parse(config)
        if not cations or not anions:
            raise ModuleConfigError("At least one cation and one anion are required")
        if len(cations) != len(set(cations)) or len(anions) != len(set(anions)):
            raise ModuleConfigError("Each ion species may be selected only once")
        unknown_cat = sorted(set(cations) - KNOWN_CATIONS)
        unknown_ani = sorted(set(anions) - KNOWN_ANIONS)
        if unknown_cat:
            raise ModuleConfigError(f"Unknown or non-cation species: {', '.join(unknown_cat)}")
        if unknown_ani:
            raise ModuleConfigError(f"Unknown or non-anion species: {', '.join(unknown_ani)}")
        if neut_cat not in KNOWN_CATIONS:
            raise ModuleConfigError(f"Invalid neutralizing cation: {neut_cat}")
        if neut_ani not in KNOWN_ANIONS:
            raise ModuleConfigError(f"Invalid neutralizing anion: {neut_ani}")
        for name in cations + anions:
            value = concentrations.get(name)
            if value is None or not math.isfinite(value) or value < 0 or value > 2.0:
                raise ModuleConfigError(
                    f"Concentration for {name} must be finite and between 0 and 2 M"
                )
        continuous_charge = sum(
            concentrations[name] * ion_charge(name) for name in cations + anions
        )
        if abs(continuous_charge) > 1e-8:
            raise ModuleConfigError(
                "Salt concentrations are not charge-balanced: "
                f"Σ(c×z)={continuous_charge:+.6g} M·e. "
                "For example, 0.15 M CaCl2 requires 0.15 M CA and 0.30 M CL."
            )
        method = str(config.get("ion_method", "random")).strip().lower()
        if method not in _METHODS:
            raise ModuleConfigError(f"Unknown ion placement method: {method}")
        exclusion = self._finite_float(config.get("exclusion_radius", 0.35), "exclusion_radius")
        if not 0.1 <= exclusion <= 1.0:
            raise ModuleConfigError("exclusion_radius must be between 0.1 and 1.0 nm")
        if not isinstance(neutralize, bool):
            raise ModuleConfigError("neutralize must be true or false")
        return True

    @staticmethod
    def _finite_float(value, label: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ModuleConfigError(f"{label} must be a number") from exc
        if not math.isfinite(number):
            raise ModuleConfigError(f"{label} must be finite")
        return number

    def _parse(self, config: dict) -> tuple[list[str], list[str], dict[str, float], bool, str, str]:
        raw_cations = config.get("cations", [config.get("cation", "NA")])
        raw_anions = config.get("anions", [config.get("anion", "CL")])
        if not isinstance(raw_cations, list) or not isinstance(raw_anions, list):
            raise ModuleConfigError("cations and anions must be lists")
        cations = [str(item).strip().upper() for item in raw_cations]
        anions = [str(item).strip().upper() for item in raw_anions]
        raw_conc = config.get("concentration", 0.15)
        if isinstance(raw_conc, dict):
            concentrations = {
                str(key).strip().upper(): self._finite_float(value, f"concentration[{key}]")
                for key, value in raw_conc.items()
            }
        else:
            value = self._finite_float(raw_conc, "concentration")
            concentrations = dict.fromkeys(cations + anions, value)
        return (
            cations,
            anions,
            concentrations,
            config.get("neutralize", True),
            str(config.get("neutralize_cation", cations[0] if cations else "NA")).strip().upper(),
            str(config.get("neutralize_anion", anions[0] if anions else "CL")).strip().upper(),
        )

    def run(self, system: System, config: dict) -> ModuleResult:
        from gmxbuilder.modules.solvation.membrane_exclusion import assert_membrane_water_free
        from gmxbuilder.pipeline.progress import report_progress

        # Older hydration checkpoints could pass with an unsafe Z clearance.
        warning = system.metadata.get("solvation", {}).get("clearance_warning")
        if warning:
            raise ModuleConfigError(str(warning))
        assert_membrane_water_free(system)

        self.validate_config(config)
        cations, anions, concentrations, neutralize, neut_cat, neut_ani = self._parse(config)
        system, pre_topology_log = self._release_validated_crosslink_topology(system)
        force_field = str(system.metadata.get("force_field", "amber14sb"))
        water_model_name = str(system.metadata.get("water_model", "tip3p")).lower()
        solute_charge = compute_net_charge(system)
        rounded_charge = round(solute_charge)
        if abs(solute_charge - rounded_charge) > 1e-6:
            raise ModuleConfigError(
                f"Solute formal charge is non-integral ({solute_charge:+.6f} e); "
                "review protonation and ligand formal charges before adding ions"
            )
        available = supported_ions(force_field, water_model_name)
        retained_indices = [
            int(i)
            for component in system.component_by_kind(ComponentKind.IONS)
            for i in component.atom_indices
        ]
        validate_ion_identities(system.structure, retained_indices)
        retained = Counter(system.structure.resnames[i].strip().upper() for i in retained_indices)
        unsupported = sorted(retained.keys() - available)
        if unsupported:
            raise ModuleConfigError(
                f"Retained ion(s) {', '.join(unsupported)} lack a supported charge and topology "
                f"for {force_field} with {water_model_name.upper()} water"
            )
        retained_charge = sum(count * ion_charge(name) for name, count in retained.items())
        rounded_charge += retained_charge
        requested = set(cations + anions)
        if neutralize and rounded_charge > 0:
            requested.add(neut_ani)
        elif neutralize and rounded_charge < 0:
            requested.add(neut_cat)
        missing = sorted(requested - available)
        if missing:
            raise ModuleConfigError(
                f"Ion(s) {', '.join(missing)} are not defined by {force_field} "
                f"with {water_model_name.upper()} water"
            )
        report_progress(0.1, "Locating replaceable water molecules")
        sites, water_model = self._water_sites(system, water_model_name)
        if not sites:
            raise ModuleConfigError(
                "No complete solvent water molecules are available for ion replacement"
            )
        n_water = len(sites)
        water_volume = n_water * WATER_VOLUME_NM3
        expected = {
            name: concentrations[name] * _AVOGADRO_NM3 * water_volume for name in cations + anions
        }
        salt_counts = {k: round(v) for k, v in expected.items()}
        self._balance_rounded_salt(salt_counts, cations, anions, expected)

        neutralizing_counts: dict[str, int] = {}
        if neutralize and rounded_charge:
            counterion = neut_ani if rounded_charge > 0 else neut_cat
            valence = abs(ion_charge(counterion))
            if abs(rounded_charge) % valence:
                raise ModuleConfigError(
                    f"{counterion} ({ion_charge(counterion):+d}) cannot exactly neutralize "
                    f"a {rounded_charge:+d} e system; choose a monovalent counterion"
                )
            neutralizing_counts[counterion] = abs(rounded_charge) // valence

        counts = dict(salt_counts)
        for name, count in neutralizing_counts.items():
            counts[name] = counts.get(name, 0) + count
        total_ions = sum(counts.values())
        if total_ions == 0:
            result = system.copy()
            result.metadata["ions"] = self._ion_metrics(
                salt_counts,
                neutralizing_counts,
                counts,
                concentrations,
                solute_charge,
                retained,
                0,
                0,
                {**config, "_solvent_volume_nm3": water_volume},
            )
            return ModuleResult(
                True,
                result,
                pre_topology_log
                + ["Requested concentrations round to zero ions; system left unchanged"],
            )
        if total_ions > n_water:
            raise ModuleConfigError(
                f"Requested {total_ions} ions but only {n_water} waters are available"
            )

        report_progress(0.35, "Screening sites against the exclusion radius")
        exclusion = float(config.get("exclusion_radius", 0.35))
        z_regions = self._water_regions(system, sites)
        eligible = self._eligible_sites(system, sites, z_regions, exclusion)
        if len(eligible) < total_ions:
            raise ModuleConfigError(
                f"Only {len(eligible)} water sites satisfy the {exclusion:.2f} nm exclusion "
                f"and membrane-water constraints; {total_ions} ions were requested"
            )
        rng = np.random.default_rng(system.metadata.get("seed", config.get("seed", 42)))
        method = str(config.get("ion_method", "random")).lower()
        report_progress(0.55, "Choosing ion positions")
        chosen = self._select_sites(system, eligible, counts, method, rng, exclusion)
        # _select_sites returns all cation sites followed by all anion sites.
        # Preserve the same order when assigning chemical identities, including
        # a neutralizing species that was not part of the salt selection.
        ion_names = [
            name for name, count in counts.items() if ion_charge(name) > 0 for _ in range(count)
        ] + [name for name, count in counts.items() if ion_charge(name) < 0 for _ in range(count)]
        if len(chosen) != len(ion_names):
            raise ModuleConfigError("Ion placement did not produce every requested ion site")

        report_progress(0.85, "Replacing waters with ions")
        remove_indices = sorted({idx for site in chosen for idx in site.atom_indices})
        stripped = self._remove_atoms(system, remove_indices, len(chosen))
        ion_structure = Structure(
            coordinates=np.asarray([site.coordinate for site in chosen], dtype=np.float64),
            box_vectors=stripped.structure.box_vectors.copy(),
            atom_names=ion_names,
            resnames=ion_names,
            resids=list(range(1, total_ions + 1)),
            elements=[name[0] + name[1:].lower() for name in ion_names],
        )
        merged = stripped.merge(System(structure=ion_structure))
        ion_start = stripped.num_atoms
        metrics = self._ion_metrics(
            salt_counts,
            neutralizing_counts,
            counts,
            concentrations,
            solute_charge,
            retained,
            len(chosen),
            len(remove_indices),
            {**config, "_solvent_volume_nm3": water_volume},
        )
        merged.add_component(
            Component(
                name="IONS_ADDED",
                kind=ComponentKind.IONS,
                atom_indices=np.arange(ion_start, merged.num_atoms, dtype=int),
                metadata=metrics,
            )
        )
        merged.metadata["ions"] = metrics
        if neutralize and abs(metrics["final_charge_e"]) > 1e-6:
            raise ModuleConfigError("Internal ion-count error: final system is not neutral")
        log = pre_topology_log + [
            f"Solute formal charge: {solute_charge:+.0f} e",
            *([f"Retained ion counts: {dict(retained)}"] if retained else []),
            f"Salt ion counts: {salt_counts}",
            f"Neutralizing ion counts: {neutralizing_counts}",
            (
                f"Replaced {len(chosen)} complete {water_model.full_name} "
                f"waters with {len(chosen)} "
                f"ions"
            ),
            f"Final formal charge: {metrics['final_charge_e']:+.0f} e",
        ]
        return ModuleResult(True, merged, log)

    @staticmethod
    def _release_validated_crosslink_topology(system: System) -> tuple[System, list[str]]:
        """Discard only the Step-3 crosslink stub before atom replacement.

        Structure Processing records validated disulfides both as authoritative
        metadata and as a minimal bond-only topology for its own checkpoint.
        Final topology assignment reconstructs those bonds from the metadata.
        Ion placement may therefore release that narrow stub before removing
        waters, but must still reject a complete or unrecognised topology.
        """
        topology = system.topology
        if topology is None:
            return system, []
        has_non_stub_terms = any(
            (
                topology.atom_types,
                topology.angles,
                topology.dihedrals,
                topology.impropers,
                topology.pairs,
                topology.exclusions,
                topology.molecule_blocks,
            )
        )
        crosslinks = system.metadata.get("crosslinks")
        if has_non_stub_terms or not topology.bonds or not isinstance(crosslinks, list):
            raise ModuleConfigError("Ions must be added before final topology assignment")

        expected_pairs: set[tuple[int, int]] = set()
        structure = system.structure
        for record in crosslinks:
            if (
                not isinstance(record, dict)
                or record.get("type") != "disulfide"
                or record.get("status") != "passed"
            ):
                raise ModuleConfigError("Ion placement found an unvalidated crosslink topology")
            endpoints: list[int] = []
            for label in ("first", "second"):
                endpoint = record.get(label)
                if not isinstance(endpoint, dict):
                    raise ModuleConfigError("Ion placement found incomplete disulfide metadata")
                try:
                    resid = int(endpoint["resid"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ModuleConfigError(
                        "Ion placement found invalid disulfide residue metadata"
                    ) from exc
                chain = str(endpoint.get("chain", ""))
                matches = [
                    index
                    for index, (atom_chain, atom_resid, atom_name) in enumerate(
                        zip(
                            structure.chain_ids, structure.resids, structure.atom_names, strict=True
                        )
                    )
                    if str(atom_chain) == chain
                    and int(atom_resid) == resid
                    and str(atom_name).strip().upper() == "SG"
                ]
                if len(matches) != 1:
                    raise ModuleConfigError(
                        "Ion placement could not resolve a validated disulfide SG atom"
                    )
                endpoints.append(matches[0])
            expected_pairs.add(tuple(sorted(endpoints)))
        observed_pairs = {tuple(sorted((bond.i, bond.j))) for bond in topology.bonds}
        if observed_pairs != expected_pairs:
            raise ModuleConfigError(
                "Ion placement found topology bonds not represented by validated crosslinks"
            )
        released = system.copy()
        released.topology = None
        return released, [
            (
                "Validated disulfide topology stub retained through authoritative "
                "crosslink metadata until final topology assignment"
            )
        ]

    @staticmethod
    def _balance_rounded_salt(
        counts: dict[str, int],
        cations: list[str],
        anions: list[str],
        expected: dict[str, float] | None = None,
    ) -> None:
        """Minimize squared count errors at zero net charge, independently of ion order.

        Keep nearest-even rounding if already feasible. Otherwise break ties by
        the lexicographically smallest count vector in sorted species order.
        """
        names = sorted(set(cations + anions))
        if not sum(counts[k] * ion_charge(k) for k in names):
            return
        targets = expected or counts
        radius = 1
        while True:
            states = {0: (0.0, ())}
            for name in names:
                z = ion_charge(name)
                nearest = counts[name]
                nxt = {}
                for net, (cost, vec) in states.items():
                    for n in range(max(0, nearest - radius), nearest + radius + 1):
                        key = net + z * n
                        option = (cost + (n - targets[name]) ** 2, vec + (n,))
                        if key not in nxt or option < nxt[key]:
                            nxt[key] = option
                states = nxt
            # Every excluded count would contribute at least this much alone.
            if 0 in states and states[0][0] < (radius + 0.5) ** 2:
                counts.update(zip(names, states[0][1], strict=True))
                return
            radius *= 2

    @staticmethod
    def _water_sites(system: System, water_model_name: str) -> tuple[list[_WaterSite], object]:
        water_model = WaterRegistry.get(water_model_name)
        sites: list[_WaterSite] = []
        for comp in system.component_by_kind(ComponentKind.SOLVENT):
            indices = [int(item) for item in comp.atom_indices]
            n_molecules = int(comp.metadata.get("n_molecules", 0))
            if len(indices) != n_molecules * water_model.n_atoms:
                raise ModuleConfigError(
                    f"Solvent component {comp.name} has {len(indices)} atoms but metadata "
                    f"declares {n_molecules} {water_model.full_name} waters"
                )
            for offset in range(0, len(indices), water_model.n_atoms):
                molecule = tuple(indices[offset : offset + water_model.n_atoms])
                oxygen = next(
                    (
                        idx
                        for idx in molecule
                        if system.structure.atom_names[idx].strip().upper().startswith("O")
                    ),
                    None,
                )
                if oxygen is None:
                    raise ModuleConfigError(
                        f"Water molecule at solvent offset {offset} has no oxygen atom"
                    )
                sites.append(_WaterSite(oxygen, molecule, system.coordinates[oxygen].copy()))
        return sites, water_model

    @staticmethod
    def _water_regions(system: System, sites: list[_WaterSite]) -> list[tuple[float, float]]:
        z = np.asarray([site.coordinate[2] for site in sites])
        regions = [(float(z.min()), float(z.max()))]
        membranes = system.component_by_kind(ComponentKind.MEMBRANE)
        if membranes:
            indices = np.concatenate([comp.atom_indices for comp in membranes]).astype(int)
            membrane_z = system.coordinates[indices, 2]
            lower, upper = float(membrane_z.min() - 0.4), float(membrane_z.max() + 0.4)
            regions = []
            if z.min() < lower:
                regions.append((float(z.min()), lower))
            if z.max() > upper:
                regions.append((upper, float(z.max())))
        return regions

    @staticmethod
    def _eligible_sites(
        system: System,
        sites: list[_WaterSite],
        regions: list[tuple[float, float]],
        exclusion: float,
    ) -> list[_WaterSite]:
        from scipy.spatial import cKDTree

        solute_indices: list[int] = []
        for comp in system.components:
            if comp.kind != ComponentKind.SOLVENT:
                solute_indices.extend(int(item) for item in comp.atom_indices)
        box = np.asarray(system.structure.dimensions(), dtype=float)
        if not np.isfinite(box).all() or np.any(box <= 0.0):
            raise ModuleConfigError("Ion placement requires positive periodic box dimensions")
        tree = (
            cKDTree(
                wrap_periodic_coordinates(system.coordinates[solute_indices], box),
                boxsize=box,
            )
            if solute_indices
            else None
        )
        if not sites:
            return []
        from gmxbuilder.runtime.hardware import query_workers

        coordinates = np.asarray([site.coordinate for site in sites])
        keep = np.ones(len(sites), dtype=bool)
        if regions:
            keep[:] = False
            for lo, hi in regions:
                keep |= (coordinates[:, 2] >= lo) & (coordinates[:, 2] <= hi)
        indices = np.flatnonzero(keep)
        if tree is not None and len(indices):
            distances = tree.query(
                wrap_periodic_coordinates(coordinates[indices], box),
                k=1,
                # Only a nearer solute disqualifies a site. Keep the final
                # comparison at the original (inclusive) acceptance boundary.
                distance_upper_bound=np.nextafter(exclusion, np.inf),
                workers=query_workers(len(indices)),
            )[0]
            indices = indices[distances >= exclusion]
        return [sites[index] for index in indices]

    def _select_sites(
        self,
        system: System,
        sites: list[_WaterSite],
        counts: dict[str, int],
        method: str,
        rng: np.random.Generator,
        exclusion: float,
    ) -> list[_WaterSite]:
        total_cations = sum(count for name, count in counts.items() if ion_charge(name) > 0)
        total_anions = sum(count for name, count in counts.items() if ion_charge(name) < 0)
        placement_charges = [
            ion_charge(name)
            for name, count in counts.items()
            if ion_charge(name) > 0
            for _ in range(count)
        ] + [
            ion_charge(name)
            for name, count in counts.items()
            if ion_charge(name) < 0
            for _ in range(count)
        ]
        potentials = None
        if method == "random":
            # GROMACS genion-style method: uniformly sample complete solvent
            # molecules using a reproducible seed.
            cation_order = rng.permutation(len(sites)).tolist()
            anion_order = rng.permutation(len(sites)).tolist()
        else:
            potentials = self._site_potentials(system, sites)
            cation_order = np.argsort(potentials).tolist()
            anion_order = list(reversed(cation_order))
        chosen_indices: list[int] = []
        box = np.asarray(system.structure.dimensions(), dtype=float)

        coords = np.asarray([site.coordinate for site in sites])
        used: set[int] = set()
        cells: dict[tuple[int, ...], set[int]] = {}
        dims = (
            np.maximum(1, np.floor(box / exclusion)).astype(int)
            if exclusion > 0
            else np.ones(3, dtype=int)
        )
        keys = np.floor((coords % box) / (box / dims)).astype(int) % dims
        offsets = np.array(list(product((-1, 0, 1), repeat=3)))

        def change_site(index, add):
            bucket = cells.setdefault(tuple(keys[index]), set())
            if add:
                bucket.add(index)
                used.add(index)
            else:
                bucket.remove(index)
                used.remove(index)

        def clashes(index, ignore=None):
            neighbors = []
            for key in (keys[index] + offsets) % dims:
                neighbors.extend(cells.get(tuple(key), ()))
            if ignore is not None:
                neighbors = [i for i in neighbors if i != ignore]
            if not neighbors:
                return False
            delta = coords[neighbors] - coords[index]
            delta -= box * np.round(delta / box)
            return float(np.linalg.norm(delta, axis=1).min()) < exclusion

        def take(candidate_order: list[int], needed: int) -> None:
            if needed <= 0:
                return
            target = len(chosen_indices) + needed
            for index in candidate_order:
                if index in used or clashes(index):
                    continue
                change_site(index, True)
                chosen_indices.append(index)
                if len(chosen_indices) == target:
                    return
            raise ModuleConfigError(
                f"Could not place every ion at least {exclusion:.2f} nm apart; "
                "reduce concentration or exclusion radius"
            )

        take(cation_order, total_cations)
        take(anion_order, total_anions)

        if method == "mc" and chosen_indices:
            # Experimental dimensionless Metropolis-style site optimization.
            # This is not a thermodynamic ion-distribution sampler: the score
            # combines normalized formal-charge potential with a weak screened
            # ion-ion penalty.  The hard periodic exclusion is always enforced.
            potential_scale = float(np.std(potentials))
            if potential_scale < 1e-8:
                potential_scale = 1.0
            scaled_potential = (potentials - float(np.median(potentials))) / potential_scale
            n_steps = max(2000, min(20000, len(chosen_indices) * 50))

            def local_energy(position: int, site_index: int) -> float:
                charge = placement_charges[position]
                energy = charge * float(scaled_potential[site_index])
                other_positions = [
                    other for other in range(len(chosen_indices)) if other != position
                ]
                if other_positions:
                    other_indices = [chosen_indices[other] for other in other_positions]
                    delta = coords[other_indices] - sites[site_index].coordinate
                    delta -= box * np.round(delta / box)
                    distances = np.maximum(np.linalg.norm(delta, axis=1), exclusion)
                    other_charges = np.asarray(
                        [placement_charges[other] for other in other_positions], dtype=float
                    )
                    energy += 0.05 * float(
                        np.sum(charge * other_charges * np.exp(-distances) / distances)
                    )
                return energy

            for _step in range(n_steps):
                position = int(rng.integers(len(chosen_indices)))
                candidate = int(rng.integers(len(sites)))
                if candidate in used:
                    continue
                if clashes(candidate, chosen_indices[position]):
                    continue
                current = chosen_indices[position]
                delta_energy = local_energy(position, candidate) - local_energy(position, current)
                if delta_energy <= 0.0 or float(rng.random()) < math.exp(-delta_energy):
                    change_site(current, False)
                    change_site(candidate, True)
                    chosen_indices[position] = candidate

        return [sites[index] for index in chosen_indices]

    @staticmethod
    def _site_potentials(system: System, sites: list[_WaterSite]) -> np.ndarray:
        from gmxbuilder.modules.membrane.lipids import LipidRegistry

        centers: list[np.ndarray] = []
        charges: list[float] = []
        for comp in system.components:
            if comp.kind == ComponentKind.PROTEIN:
                # Approximate each residue by its net charge at the first CA
                # (first atom for caps). Use the same termini as neutralization.
                for indices, charge in system.protein_residue_charges(comp):
                    if charge:
                        ca = next(
                            (i for i in indices if system.structure.atom_names[i].strip() == "CA"),
                            indices[0],
                        )
                        centers.append(system.coordinates[ca])
                        charges.append(charge)
            elif comp.kind == ComponentKind.IONS:
                for i in comp.atom_indices:
                    centers.append(system.coordinates[i])
                    charges.append(ion_charge(system.structure.resnames[i].strip().upper()))
            elif comp.kind == ComponentKind.LIGAND:
                mapping = comp.metadata.get("molecule_charges")
                instances = {}
                for i in comp.atom_indices:
                    key = (
                        system.structure.resnames[i].strip().upper(),
                        system.structure.resids[i],
                        system.structure.chain_ids[i],
                    )
                    instances.setdefault(key, []).append(i)
                for (name, _, _), indices in instances.items():
                    if not isinstance(mapping, dict):
                        for i in indices:
                            if (
                                not system.topology
                                or i >= len(system.topology.atom_types)
                                or not np.isfinite(system.topology.atom_types[i].charge)
                            ):
                                raise ModuleConfigError(
                                    f"Missing validated ligand charge for {name}"
                                )
                            centers.append(system.coordinates[i])
                            charges.append(system.topology.atom_types[i].charge)
                        continue
                    charge = mapping.get(name)
                    if (
                        isinstance(charge, bool)
                        or not isinstance(charge, (float, int))
                        or not np.isfinite(charge)
                        or charge != round(charge)
                    ):
                        raise ModuleConfigError(f"Missing validated ligand charge for {name}")
                    if charge:
                        box = np.asarray(system.structure.dimensions())
                        xyz = system.coordinates[indices]
                        d = xyz - xyz[0]
                        centers.append(xyz[0] + (d - box * np.round(d / box)).mean(axis=0))
                        charges.append(charge)
            elif comp.kind == ComponentKind.MEMBRANE:
                grouped: dict[tuple[str, int, str], list[int]] = {}
                for index in comp.atom_indices:
                    i = int(index)
                    key = (
                        system.structure.resnames[i],
                        system.structure.resids[i],
                        system.structure.chain_ids[i],
                    )
                    grouped.setdefault(key, []).append(i)
                for (name, _rid, _chain), indices in grouped.items():
                    try:
                        charge = float(LipidRegistry.get(name.strip().upper()).charge)
                    except (KeyError, ValueError):
                        charge = 0.0
                    if charge:
                        heads = [
                            i
                            for i in indices
                            if system.structure.atom_names[i].strip() in {"P", "N"}
                        ]
                        centers.append(system.coordinates[heads or indices].mean(axis=0))
                        charges.append(charge)
            elif comp.kind == ComponentKind.NUCLEIC_ACID:
                net_charge = comp.metadata.get("net_charge")
                if (
                    not comp.metadata.get("prepared")
                    or not isinstance(net_charge, (int, float))
                    or isinstance(net_charge, bool)
                ):
                    raise ModuleConfigError(
                        "Monte Carlo ion placement requires an exact prepared "
                        "nucleic-acid topology and net charge"
                    )
                grouped: dict[tuple[int, str], list[int]] = {}
                for raw_index in comp.atom_indices:
                    index = int(raw_index)
                    key = (
                        int(system.structure.resids[index]),
                        str(system.structure.chain_ids[index]),
                    )
                    grouped.setdefault(key, []).append(index)
                if not grouped:
                    continue
                charge_per_residue = float(net_charge) / len(grouped)
                for indices in grouped.values():
                    marker = next(
                        (
                            index
                            for index in indices
                            if system.structure.atom_names[index].strip() == "P"
                        ),
                        None,
                    )
                    centers.append(
                        system.coordinates[marker]
                        if marker is not None
                        else system.coordinates[indices].mean(axis=0)
                    )
                    charges.append(charge_per_residue)
        if not centers:
            return np.zeros(len(sites))
        center_array = np.asarray(centers)
        charge_array = np.asarray(charges)
        box = np.asarray(system.structure.dimensions(), dtype=float)
        potentials = np.empty(len(sites), dtype=float)
        # Preserve site and reduction order. Benchmarking showed Python-level
        # threading is slower for this small per-site kernel; ion selection
        # remains deterministic and serial.
        for index, site in enumerate(sites):
            delta = center_array - site.coordinate
            delta -= box * np.round(delta / box)
            distance = np.maximum(np.linalg.norm(delta, axis=1), 0.15)
            potentials[index] = np.sum(charge_array / distance)
        return potentials

    @staticmethod
    def _remove_atoms(system: System, remove_indices: list[int], waters_removed: int) -> System:
        remove = np.zeros(system.num_atoms, dtype=bool)
        remove[remove_indices] = True
        keep = ~remove
        old_to_new = np.full(system.num_atoms, -1, dtype=int)
        old_to_new[keep] = np.arange(int(keep.sum()))
        source = system.structure

        structure = source.take(np.flatnonzero(keep))
        components: list[Component] = []
        remaining = waters_removed
        removed_set = set(remove_indices)
        for comp in system.components:
            retained = [int(i) for i in comp.atom_indices if int(i) not in removed_set]
            metadata = dict(comp.metadata)
            if comp.kind == ComponentKind.SOLVENT:
                removed_here = len(comp.atom_indices) - len(retained)
                site_count = WaterRegistry.get(
                    str(
                        metadata.get("water_model", system.metadata.get("water_model", "tip3p"))
                    ).lower()
                ).n_atoms
                if removed_here % site_count:
                    raise ModuleConfigError("Ion replacement would leave a partial water molecule")
                metadata["n_molecules"] = (
                    int(metadata.get("n_molecules", 0)) - removed_here // site_count
                )
                remaining -= removed_here // site_count
            components.append(
                Component(
                    name=comp.name,
                    kind=comp.kind,
                    atom_indices=old_to_new[retained],
                    metadata=metadata,
                )
            )
        if remaining != 0:
            raise ModuleConfigError("Water-removal accounting mismatch")
        return System(structure=structure, components=components, metadata=dict(system.metadata))

    @staticmethod
    def _ion_metrics(
        salt_counts: dict[str, int],
        neutralizing_counts: dict[str, int],
        total_counts: dict[str, int],
        concentrations: dict[str, float],
        solute_charge: float,
        retained: dict[str, int],
        waters_replaced: int,
        water_atoms_removed: int,
        config: dict,
    ) -> dict:
        retained_charge = sum(count * ion_charge(name) for name, count in retained.items())
        added_charge = sum(count * ion_charge(name) for name, count in total_counts.items())
        ion_charge_total = retained_charge + added_charge
        return {
            "salt_counts": dict(salt_counts),
            "neutralizing_counts": dict(neutralizing_counts),
            "total_counts": dict(total_counts),
            "concentrations_m": dict(concentrations),
            "achieved_concentrations_m": {
                name: count / (_AVOGADRO_NM3 * config["_solvent_volume_nm3"])
                for name, count in total_counts.items()
            }
            if config.get("_solvent_volume_nm3", 0) > 0
            else {},
            "solvent_volume_nm3": config.get("_solvent_volume_nm3"),
            "concentration_basis": (
                "initial replaceable water count times 0.0299 nm^3; includes neutralization ions"
            ),
            "water_volume_per_molecule_nm3": WATER_VOLUME_NM3,
            "retained_counts": dict(retained),
            "retained_ion_charge_e": float(retained_charge),
            "added_ion_charge_e": float(added_charge),
            "solute_charge_e": float(solute_charge),
            "ion_charge_e": float(ion_charge_total),
            "final_charge_e": float(solute_charge + ion_charge_total),
            "waters_replaced": int(waters_replaced),
            "water_atoms_removed": int(water_atoms_removed),
            "placement_method": str(config.get("ion_method", "random")),
            "placement_strategy": {
                "random": "uniform_random_water_replacement",
                "replace": "experimental_formal_charge_ranked_water_replacement",
                "mc": "experimental_dimensionless_metropolis_site_optimization",
            }.get(str(config.get("ion_method", "random")).lower(), "unknown"),
            "placement_validation": (
                "recommended_seeded_random_replacement"
                if str(config.get("ion_method", "random")).lower() == "random"
                else "experimental_heuristic_not_equilibrium_sampling"
            ),
            "experimental_placement": str(config.get("ion_method", "random")).lower() != "random",
            "exclusion_radius_nm": float(config.get("exclusion_radius", 0.35)),
        }
