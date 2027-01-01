"""Independent checks of molecule order, rigid geometry and optimized kernels."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.modules.coarse_grained.backend import _integer_leaflet_composition
from gmxbuilder.modules.coarse_grained.common import (
    mapped_molecules,
    normalize_composition,
    write_cg_viewer_pdb,
)
from gmxbuilder.modules.coarse_grained.system_check import CGSystemCheckModule
from gmxbuilder.modules.ions.add_ions import IonBuilder, _WaterSite
from gmxbuilder.modules.martini3_bilayer.orientation import _grid_scores, _profile_score
from gmxbuilder.modules.martini3_solvent import (
    CGEnvironmentModule,
    CGMappingModule,
    CGSolvationModule,
)
from gmxbuilder.modules.membrane.orient import _score_tmd_for_axis, apply_auto_orientation
from gmxbuilder.modules.membrane.orient_module import OrientModule
from tests.prerequisites import requires_martini_assets
from tests.test_coarse_grained import _write_glycine_hairpin
from tests.test_membrane_pose import complex_system


def protein(xyz, chains):
    n = len(xyz)
    return System(
        structure=Structure(
            np.asarray(xyz, dtype=float),
            np.eye(3) * 12,
            atom_names=["BB"] * n,
            resids=list(range(1, n + 1)),
            resnames=["LEU"] * n,
            chain_ids=list(chains),
            elements=["C"] * n,
        ),
        components=[Component("Protein", ComponentKind.PROTEIN, np.arange(n))],
    )


def test_ordered_master_and_mismatched_bead():
    template = "[ moleculetype ]\n{} 1\n[ atoms ]\n1 P2 1 {} BB 1 0\n"
    texts = {
        "protein.top": "[ molecules ]\nmolecule_2 2\nmolecule_10 1\n",
        "molecule_10.itp": template.format("molecule_10", "GLY"),
        "molecule_2.itp": template.format("molecule_2", "LEU"),
    }
    structure = protein(np.zeros((3, 3)), "ABC").structure
    structure.resnames[2] = "GLY"
    assert mapped_molecules(texts, structure) == ["molecule_2", "molecule_2", "molecule_10"]
    structure.atom_names[2] = "SC1"
    with pytest.raises(ModuleConfigError, match="bead order"):
        mapped_molecules(texts, structure)


@requires_martini_assets
def test_real_martinize_dimer_retains_both_chains(tmp_path):
    path = tmp_path / "in.pdb"
    _write_glycine_hairpin(path)
    chain = path.read_text().split("END")[0]
    second = "\n".join(
        line[:6] + f"{i + 33:5d}" + line[11:21] + "B" + line[22:46] + f"{18:8.3f}" + line[54:]
        for i, line in enumerate(chain.splitlines())
    )
    path.write_text(chain + "TER\n" + second + "\nEND\n")
    initial = System(
        structure=Structure(np.zeros((0, 3)), np.eye(3) * 10),
        metadata={
            "cg_environment": "solution",
            "cg_input_file": "in.pdb",
            "cg_include_protein": True,
        },
    )
    cfg = {"_task_dir": str(tmp_path), "_step_dir": str(tmp_path / "steps/cg_mapping")}
    mapped = (
        CGMappingModule()
        .execute(
            initial,
            dict(
                cfg,
                secondary_structure="manual",
                secondary_structure_string="H" * 16,
                elastic=False,
            ),
        )
        .system
    )
    assert mapped.metadata["cg_mapping"]["molecule_types"] == ["molecule_0"] * 2
    out = (
        CGEnvironmentModule()
        .execute(mapped, dict(cfg, _step_dir=str(tmp_path / "steps/cg_environment")))
        .system
    )
    assert out.metadata["cg_molecule_counts"] == {"molecule_0": 2}
    assert out.structure.chain_ids == ["A"] * 8 + ["B"] * 8
    np.testing.assert_allclose(pdist(out.coordinates), pdist(mapped.coordinates), atol=0.002)


@requires_martini_assets
def test_off_center_rotated_protein_clearance_at_each_rebuild(tmp_path):
    xyz = np.array(
        [[x * 0.37, y * 0.37, z * 0.37] for x in range(3) for y in range(4) for z in range(4)]
        + [[0.37, 0.37, i * 0.37] for i in range(4, 26)]
    )
    n = len(xyz)
    out = protein(xyz, "A" * n)
    itp = "[ moleculetype ]\nProt 1\n[ atoms ]\n" + "".join(
        f"{i} P2 {i} LEU BB {i} 0\n" for i in range(1, n + 1)
    )
    out.metadata.update(
        cg_environment="solution",
        cg_include_protein=True,
        cg_protein_pdb="probe.pdb",
        cg_mapping={"molecule_types": ["Prot"]},
        cg_topology_texts={"probe.itp": itp},
    )
    write_cg_viewer_pdb(out, tmp_path / "probe.pdb", task_dir=tmp_path)
    angles = [17, -23, 39]
    target = Rotation.from_euler("XYZ", angles, degrees=True).apply(xyz - xyz.mean(axis=0)) + [
        0,
        0,
        0.4,
    ]
    for module, params, padding in [
        (CGEnvironmentModule(), dict(rotate_x=17, rotate_y=-23, rotate_z=39, z_offset=0.4), 1.5),
        (CGSolvationModule(), dict(padding_nm=1.85), 1.85),
        (CGSystemCheckModule(), dict(salt_molarity=0.15), 1.85),
    ]:
        cfg = dict(params, _task_dir=str(tmp_path), _step_dir=str(tmp_path / module.name))
        out = module.execute(out, cfg).system
        box = out.structure.dimensions()
        observed = out.coordinates[:n]
        np.testing.assert_allclose(observed - box / 2, target, atol=0.001, rtol=0)
        assert np.minimum(observed, box - observed).min() >= padding - 0.001


@pytest.mark.parametrize("chains,gap", [("A" * 10 + "B" * 10, 0), ("A" * 20, 1.8)])
def test_no_cross_chain_or_discontinuous_tm(chains, gap):
    xyz = np.zeros((20, 3))
    xyz[:, 2] = np.arange(20) * 0.33 - 3
    xyz[10:, 2] += gap
    system = protein(xyz, chains)
    system.metadata["cg_mapping"] = {"protein_model": "tm_helix"}
    with pytest.raises(ModuleConfigError, match="continuous"):
        CGSystemCheckModule._report_protein_placement(
            system, {"lower_headgroup_z_nm": -2, "upper_headgroup_z_nm": 2}
        )
    system.structure.atom_names = ["CA"] * 20
    offset, score = _score_tmd_for_axis(system.structure, np.array([0.0, 0.0, 1.0]), 1.4)
    assert np.isinf(score)
    with pytest.warns(UserWarning, match="No continuous"):
        result = apply_auto_orientation(system.structure, method="tmd")
    assert result["z_offset"] == pytest.approx(offset)
    assert system.coordinates[:, 2].mean() == pytest.approx(0.0, abs=1e-12)


def test_ligands_move_rigidly_without_biasing_auto_pose():
    initial = complex_system(False)
    variant = initial.copy()
    variant.coordinates[-1] += [20, 35, -18]
    before = pdist(variant.coordinates)
    one, two = [OrientModule().execute(s, {"method": "ppm"}).system for s in (initial, variant)]
    np.testing.assert_allclose(one.coordinates[:-1], two.coordinates[:-1], atol=1e-12)
    np.testing.assert_allclose(pdist(two.coordinates), before, atol=1e-12)


@pytest.mark.parametrize("n", [19, 3301])
def test_bounded_grid_matches_independent_scalar_loop(n):
    rng = np.random.default_rng(45)
    z = rng.normal(size=n)
    coords = np.column_stack([np.zeros((n, 2)), z])
    energies = rng.normal(size=n)
    tm = np.arange(2, n, 3)
    offsets = np.linspace(-2, 2, 81)
    reference = []
    for shift in offsets:
        depth = z[tm] + shift
        score = _profile_score(coords, energies, shift, 1.4)
        score += 25.0 * (np.median(depth) / 1.4) ** 2
        score += 80.0 * (1 - np.mean(np.abs(depth) <= 1.75)) ** 2
        reference.append(score)
    actual = _grid_scores(z, energies, offsets, 1.4, tm)
    np.testing.assert_allclose(actual, reference, rtol=1e-14, atol=1e-12)
    assert np.argmin(actual) == np.argmin(reference)


def test_interleaved_ion_centers_keep_first_ca_and_first_atom_fallback():
    system = protein([[0, 0, 0], [2, 0, 0], [5, 0, 0], [9, 0, 0]], "ABAA")
    system.structure.atom_names = ["C", "N", "CA", "CA"]
    system.structure.resnames = ["GLU", "LYS", "GLU", "GLU"]
    system.structure.resids = [1] * 4
    sites = [_WaterSite(0, (0,), np.array([11.0, 0.0, 0.0]))]
    actual = IonBuilder._site_potentials(system, sites)
    assert actual[0] == pytest.approx(-1 / 6 + 1 / 3)


@requires_martini_assets
def test_exact_leaflet_halves_sort_by_name_after_merging():
    rows = normalize_composition(
        [
            {"name": "POPG", "ratio": 34},
            {"name": "POPC", "ratio": 35},
            {"name": "POPC", "ratio": 31},
        ],
        label="upper",
    )
    assert _integer_leaflet_composition(rows, 75) == {"POPC": 50, "POPG": 25}


def test_preview_reuses_only_current_validated_checkpoint(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from gmxbuilder.web import server

    mapped = complex_system(True)
    folder = tmp_path / "steps/cg_mapping"
    mapped.save_checkpoint(folder)
    runner = Mock(task_dir=tmp_path)
    runner.step_dir.return_value = folder
    runner.load_system.side_effect = lambda step: System.load_checkpoint(folder)
    monkeypatch.setattr(server, "_get_step_runner", lambda *args: runner)
    monkeypatch.setattr(server, "_cg_orientation_preview_cache", {})
    preview = server._generate_cg_orientation_preview
    manual = preview("isolated", dict(method="manual"))
    auto = preview("isolated", dict(method="ppm"))
    assert runner.load_system.call_count == 2
    assert auto["oriented_pdb"] == manual["oriented_pdb"]
    assert preview("isolated", dict(method="ppm")) == auto
    assert (
        preview("isolated", dict(method="manual", z_offset=1))["oriented_pdb"]
        != auto["oriented_pdb"]
    )
    assert preview("isolated", dict(method="ppm")) == auto
    assert runner.load_system.call_count == 2
    mapped.structure.coordinates[0, 1] += 0.1
    mapped.save_checkpoint(folder)
    with pytest.raises(ModuleConfigError, match="structure or membrane"):
        preview("isolated", dict(method="manual", reference_id=auto["frame"]["reference_id"]))
    assert runner.load_system.call_count == 3
    (folder / "system.json").unlink()
    with pytest.raises(FileNotFoundError):
        preview("isolated", dict(method="ppm"))
