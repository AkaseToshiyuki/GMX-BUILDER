"""Compare native side-chain chemistry against independent pdb2gmx output."""

import os
import subprocess
from collections import Counter

import numpy as np
import pytest

from gmxbuilder.core.exceptions import ModuleConfigError, TopologyError
from gmxbuilder.io.gro import GROReader
from gmxbuilder.io.pdb import PDBWriter
from gmxbuilder.io.top import TopologyWriter
from gmxbuilder.modules.forcefield.assign import ForceFieldAssigner
from gmxbuilder.modules.forcefield.rtp_parser import _force_field_path
from gmxbuilder.modules.ions.add_ions import IonBuilder, _WaterSite
from gmxbuilder.modules.membrane.orient_module import assess_membrane_orientation
from gmxbuilder.modules.modifications.processor import StructureProcessor
from gmxbuilder.modules.modifications.protonation import assign_protonation
from gmxbuilder.modules.solvation.solvate import SolvationBuilder
from gmxbuilder.runtime.hardware import find_gromacs_executable
from tests.prerequisites import requires_gromacs
from tests.test_modification_contracts import peptide
from tests.test_protein_cmap_native import section


def native_topology(tmp_path, ff, sequence, neutral=False):
    PDBWriter.write(peptide(sequence, ff).structure, tmp_path / "input.pdb")
    (tmp_path / f"{ff}.ff").symlink_to(_force_field_path(ff))
    result = subprocess.run(
        [
            find_gromacs_executable(),
            "pdb2gmx",
            "-ff",
            ff,
            "-water",
            "none",
            "-ignh",
            "-f",
            "input.pdb",
            "-o",
            "native.gro",
            "-p",
            "native.top",
            *(["-lys"] if neutral else []),
        ],
        cwd=tmp_path,
        env={**os.environ, "GMXLIB": str(tmp_path)},
        input="0\n" if neutral else "",
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return (tmp_path / "native.top").read_text()


def write_itp(tmp_path, ff, structure):
    path = tmp_path / "builder.itp"
    TopologyWriter(ff)._write_protein_itp_for_indices(
        structure, path, list(range(structure.num_atoms))
    )
    return path.read_text()


@pytest.mark.slow
@requires_gromacs
@pytest.mark.parametrize("ff", ["amber99sb-ildn", "oplsaa"])
@pytest.mark.parametrize("sequence", ["AILNDKA", "ILKND", "NLKDI"])
def test_proper_macros_and_multiplicities_match_native(tmp_path, ff, sequence):
    native = native_topology(tmp_path, ff, sequence)
    structure = GROReader().read(tmp_path / "native.gro")
    structure.chain_ids = ["A"] * structure.num_atoms
    builder = write_itp(tmp_path, ff, structure)

    def terms(text):
        return Counter(min(r[:4], r[:4][::-1]) + r[4:] for r in section(text, "dihedrals"))

    assert any(len(row) > 5 and row[5].startswith(("dih_", "torsion_")) for row in terms(native))
    assert terms(builder) == terms(native)


@pytest.mark.slow
@requires_gromacs
@pytest.mark.parametrize(
    "sequence,neutral,charge", [("AKA", False, 1), ("AKA", True, 0), ("ACA", False, 0)]
)
def test_opls_r2b_hydrogens_atom_parameters_and_ions(tmp_path, sequence, neutral, charge):
    ff = "oplsaa"
    native = native_topology(tmp_path, ff, sequence, neutral)
    config = {"pH": 7.0}
    if neutral:
        config["protonation"] = [
            {"index": 1, "assigned_name": "LYSN", "state_override": True, "charge": 0}
        ]
    system = StructureProcessor().run(peptide(sequence, ff), config).system
    assert system.total_charge() == charge
    assigned = ForceFieldAssigner().run(system.copy(), {}).system
    assert sum(a.charge for a in assigned.topology.atom_types) == pytest.approx(charge)
    builder = write_itp(tmp_path, ff, system.structure)

    def identities(text):
        return Counter((r[2], r[4], r[1], round(float(r[6]), 5)) for r in section(text, "atoms"))

    assert identities(builder) == identities(native)
    wet = SolvationBuilder().run(system, {"box_padding": 1.5}).system
    ions = IonBuilder().run(wet, {"concentration": 0, "neutralize": True}).system
    assert ions.metadata["ions"]["neutralizing_counts"] == ({"CL": 1} if charge else {})


def test_opls_rejects_stale_lysine_inventory_and_unsupported_thiolate(tmp_path):
    system = StructureProcessor().run(peptide("AKA", "oplsaa"), {}).system
    structure = system.structure
    structure.select_atoms([i for i, atom in enumerate(structure.atom_names) if atom != "HZ3"])
    with pytest.raises(TopologyError, match="HZ3"):
        write_itp(tmp_path, "oplsaa", structure)
    assert assign_protonation("CYS", 11, force_field="oplsaa")["force_field_lacks_state"]
    with pytest.raises(ModuleConfigError, match="charge mismatch"):
        StructureProcessor().run(
            peptide("AKA", "oplsaa"),
            {"protonation": [{"index": 1, "assigned_name": "LYS", "charge": 0}]},
        )


@pytest.mark.parametrize("ff", ["amber14sb", "charmm36m", "oplsaa"])
@pytest.mark.parametrize("ph,charged", [(5.0, True), (7.0, False)])
def test_histidine_core_fraction_and_sidechain_screen(ff, ph, charged):
    system = StructureProcessor().run(peptide("AHA", ff), {"pH": ph}).system
    report = assess_membrane_orientation(system)
    assert report["charged_core_fraction"] == (0.3333 if charged else 0.0)
    assert report["topology"]["core_charge_sites"] == int(charged)
    assert any("of core residues are charged" in w for w in report["warnings"]) == charged


@pytest.mark.parametrize("capped", [False, True])
def test_ion_site_scores_use_each_chain_terminal_inventory(capped):
    protein = peptide("AAA")
    second = protein.copy()
    second.structure.chain_ids = ["B"] * second.num_atoms
    second.structure.coordinates[:, 1] += 1
    system = protein.merge(second)
    system.metadata.update(protein.metadata)
    config = {}
    if capped:
        config["termini"] = {chain: {"nter": "ACE", "cter": "NME"} for chain in "AB"}
    system = StructureProcessor().run(system, config).system
    system.structure.box_vectors = np.eye(3) * 5
    ca = system.coordinates[np.array(system.structure.atom_names) == "CA"]
    positions = np.array([[0.4, 0.6, 0.2], [4.5, 0.2, 0.1], [0.1, 1.1, 0.4]])
    sites = [_WaterSite(i, (i,), xyz) for i, xyz in enumerate(positions)]
    delta = ca[None, :, :] - positions[:, None, :]
    delta -= 5 * np.round(delta / 5)
    expected = (1 / np.maximum(np.linalg.norm(delta, axis=2), 0.15)) @ np.array([1, 0, -1] * 2)
    assert np.any(expected)
    np.testing.assert_allclose(
        IonBuilder._site_potentials(system, sites), 0 if capped else expected
    )
    chosen = IonBuilder()._select_sites(
        system, sites, {"NA": 1}, "random", np.random.default_rng(17), 0.0
    )
    assert chosen[0].oxygen_index == np.random.default_rng(17).permutation(len(sites))[0]
