"""Physical-invariant tests for rigid-body leaflet scaling."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.geometry.relax import (
    relax_interleaflet_clashes_xy,
    relax_lipid_clashes,
    rotate_lipids_away_from_clashes,
    rotate_lipids_away_from_external_clashes,
    scale_lipid_centres_xy,
)
from gmxbuilder.modules.membrane.builder import (
    MembraneBuilder,
    _headgroup_anchor_index,
    _leaflet_headgroup_plane,
)
from gmxbuilder.modules.membrane.lipids import LipidRegistry
from tests.prerequisites import require_v4_entries, requires_gaff_runtime


def _distance_matrix(coords):
    delta = coords[:, None, :] - coords[None, :, :]
    return np.linalg.norm(delta, axis=2)


def test_xy_scaling_moves_whole_lipids_without_distorting_geometry():
    lipid_a = np.array(
        [
            [-2.1, -1.0, 0.3],
            [-1.9, -1.0, 0.3],
            [-2.0, -0.8, -0.2],
        ]
    )
    lipid_b = np.array(
        [
            [1.9, 1.0, 0.4],
            [2.1, 1.0, 0.4],
            [2.0, 1.2, -0.1],
        ]
    )
    coords = np.vstack([lipid_a, lipid_b])
    before_a = _distance_matrix(coords[:3].copy())
    before_b = _distance_matrix(coords[3:].copy())
    before_z = coords[:, 2].copy()

    scaled, factors = scale_lipid_centres_xy(coords, [3, 3], target_extent=6.0)

    assert np.allclose(_distance_matrix(scaled[:3]), before_a)
    assert np.allclose(_distance_matrix(scaled[3:]), before_b)
    assert np.array_equal(scaled[:, 2], before_z)
    assert np.allclose(np.ptp(scaled[:, :2], axis=0), [6.0, 6.0], atol=0.005)
    assert np.all(factors > 1.0)


def test_xy_scaling_validates_lipid_partition():
    coords = np.zeros((3, 3))

    with pytest.raises(ValueError, match="sum\\(lipid_sizes\\)"):
        scale_lipid_centres_xy(coords, [2, 2], target_extent=4.0)


def test_cross_leaflet_relaxation_preserves_z_coordinates():
    upper = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 1.9]])
    lower = np.array([[0.01, 0.0, -0.1], [0.0, 0.0, -1.9]])
    upper_z = upper[:, 2].copy()
    lower_z = lower[:, 2].copy()

    relax_interleaflet_clashes_xy(upper, lower, [2], [2])

    assert np.array_equal(upper[:, 2], upper_z)
    assert np.array_equal(lower[:, 2], lower_z)
    assert np.linalg.norm(upper[0] - lower[0]) >= 0.19


def test_cross_leaflet_relaxation_preserves_each_leaflet_lattice():
    upper = np.array(
        [
            [0.0, 0.0, 0.05],
            [0.8, 0.0, 0.05],
        ]
    )
    lower = np.array(
        [
            [0.0, 0.0, -0.05],
            [0.8, 0.0, -0.05],
        ]
    )
    upper_before = upper.copy()
    lower_vector = lower[1] - lower[0]

    relax_interleaflet_clashes_xy(
        upper,
        lower,
        [1, 1],
        [1, 1],
        cutoff=0.20,
        displacement=0.05,
        n_iterations=20,
        box_xy=4.0,
    )

    assert np.array_equal(upper, upper_before)
    assert np.allclose(lower[1] - lower[0], lower_vector)


def test_same_leaflet_relaxation_detects_periodic_face_clashes():
    coordinates = np.array(
        [
            [0.01, 1.0, 0.0],
            [5.99, 1.0, 0.0],
        ]
    )

    relaxed = relax_lipid_clashes(
        coordinates,
        ["C1", "C1"],
        lipid_sizes=[1, 1],
        vdw_cutoff=0.12,
        displacement=0.03,
        n_iterations=20,
        rng=np.random.default_rng(5),
        box_xy=6.0,
    )

    delta = relaxed[0] - relaxed[1]
    delta[:2] -= 6.0 * np.round(delta[:2] / 6.0)
    assert np.linalg.norm(delta) >= 0.119


def test_same_leaflet_relaxation_rejects_invalid_partitions():
    coordinates = np.zeros((3, 3), dtype=float)
    with pytest.raises(ValueError, match="partition"):
        relax_lipid_clashes(
            coordinates,
            ["C1", "C1", "C1"],
            lipid_sizes=[1, 1],
        )


def test_cross_leaflet_relaxation_detects_periodic_face_clashes():
    upper = np.array([[0.01, 1.0, 0.05]])
    lower = np.array([[5.99, 1.0, -0.05]])

    relax_interleaflet_clashes_xy(
        upper,
        lower,
        [1],
        [1],
        cutoff=0.20,
        displacement=0.05,
        n_iterations=10,
        box_xy=6.0,
    )

    delta = upper[0] - lower[0]
    delta[:2] -= 6.0 * np.round(delta[:2] / 6.0)
    assert np.linalg.norm(delta) >= 0.19


def test_azimuthal_declashing_preserves_centres_and_internal_geometry():
    first = np.asarray([[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    second = np.asarray([[0.0, 0.005, 0.0], [0.0, 0.105, 0.0], [0.0, 0.205, 0.0]])
    coordinates = np.vstack((first, second))
    centres_before = np.asarray([first.mean(axis=0), second.mean(axis=0)])
    internal_before = _distance_matrix(second)

    rotated, clearance = rotate_lipids_away_from_clashes(
        coordinates,
        [3, 3],
        min_distance=0.035,
    )

    centres_after = np.asarray([rotated[:3].mean(axis=0), rotated[3:].mean(axis=0)])
    assert clearance >= 0.035
    assert np.allclose(centres_after, centres_before)
    assert np.allclose(_distance_matrix(rotated[3:]), internal_before)


def test_external_azimuthal_declashing_preserves_centre_and_geometry():
    lipid = np.asarray(
        [
            [-0.20, 0.0, 0.0],
            [0.00, 0.0, 0.0],
            [0.20, 0.0, 0.0],
        ]
    )
    external = np.asarray([[0.20, 0.01, 0.0]])
    centre_before = lipid.mean(axis=0)
    internal_before = _distance_matrix(lipid)

    rotated, clearance = rotate_lipids_away_from_external_clashes(
        lipid.copy(),
        [3],
        external,
        min_distance=0.05,
        angle_samples=24,
        max_rounds=2,
    )

    assert np.allclose(rotated.mean(axis=0), centre_before)
    assert np.allclose(_distance_matrix(rotated), internal_before)
    assert clearance >= 0.049


def test_lipid_trimming_retains_whole_molecules_and_aligned_atom_fields():
    structure = Structure(
        coordinates=np.arange(27, dtype=float).reshape(9, 3),
        box_vectors=np.eye(3) * 5.0,
        atom_names=[f"A{i}" for i in range(9)],
        resnames=["L1"] * 2 + ["L2"] * 3 + ["L3"] * 4,
        resids=[1] * 2 + [2] * 3 + [3] * 4,
        chain_ids=["A"] * 9,
        segids=["MEMB"] * 9,
        elements=["C"] * 9,
        occupancies=[1.0] * 9,
        tempfactors=[float(i) for i in range(9)],
    )
    leaflet = System(
        structure=structure,
        metadata={"n_lipids": 3, "lipid_sizes": [2, 3, 4]},
    )

    rng = np.random.default_rng(42)
    # Enough survivors in total, but a required species was lost to clashes.
    with pytest.raises(ModuleConfigError, match="upper leaflet requires 1 L4.*only 0"):
        MembraneBuilder._trim_leaflet_to_count(leaflet, {"L1": 1, "L4": 1}, rng, "upper", [])

    removed = MembraneBuilder._trim_leaflet_to_count(leaflet, {"L2": 1, "L3": 1}, rng, "upper", [])
    assert removed == 1
    assert leaflet.metadata["lipid_sizes"] == [3, 4]
    assert list(leaflet.structure.resnames) == ["L2"] * 3 + ["L3"] * 4
    assert leaflet.metadata["n_lipids"] == 2
    assert sum(leaflet.metadata["lipid_sizes"]) == leaflet.num_atoms
    for field_name in (
        "atom_names",
        "resnames",
        "resids",
        "chain_ids",
        "segids",
        "elements",
        "occupancies",
        "tempfactors",
    ):
        assert len(getattr(leaflet.structure, field_name)) == leaflet.num_atoms


@pytest.mark.slow
def test_explicit_lipid_count_is_the_final_output_contract(empty_system):
    require_v4_entries(["POPC"], "amber14sb", "lipid21")
    # Use an accepted V4 POPC/Lipid21 asset for the count contract.
    empty_system.metadata.update(seed=42, force_field="amber14sb", lipid_ff="lipid21")

    result = MembraneBuilder().run(
        empty_system,
        {"lipid_type": "POPC", "n_lipids_per_leaflet": 64},
    )

    membrane = result.system.component_by_name("MEMBRANE_POPC(100%)")
    assert result.success
    assert membrane is not None
    assert membrane.metadata["n_lipids_upper"] == 64
    assert membrane.metadata["n_lipids_lower"] == 64


@pytest.mark.slow
def test_popc_headgroup_spacing_matches_registered_bilayer_thickness(empty_system):
    require_v4_entries(["POPC"], "charmm36m", "charmm36m")
    empty_system.metadata.update({"seed": 20260713, "force_field": "charmm36m"})

    result = MembraneBuilder().run(
        empty_system,
        {"lipid_type": "POPC", "n_lipids_per_leaflet": 64},
    )

    membrane = result.system.component_by_name("MEMBRANE_POPC(100%)")
    names = np.asarray(result.system.structure.atom_names)
    phosphate_z = result.system.coordinates[names == "P", 2]
    upper = phosphate_z[phosphate_z > 0]
    lower = phosphate_z[phosphate_z < 0]
    measured_dhh = float(upper.mean() - lower.mean())
    assert result.success
    assert len(upper) == len(lower) == 64
    assert measured_dhh == pytest.approx(3.8, abs=0.25)
    assert membrane.metadata["bilayer_thickness"] == pytest.approx(measured_dhh, abs=1e-8)


@requires_gaff_runtime
@pytest.mark.slow
def test_explicit_lipid_count_preserves_apl_derived_periodic_box(empty_system):
    lipid = LipidRegistry.get("DAPC")
    count = 64

    result = MembraneBuilder(use_equilibrated_library=False).run(
        empty_system,
        {"lipid_type": "DAPC", "n_lipids_per_leaflet": count},
    )

    expected_xy = np.sqrt(count * lipid.area_per_lipid)
    membrane = result.system.component_by_name("MEMBRANE_DAPC(100%)")
    assert result.success
    assert result.system.structure.dimensions()[0] == pytest.approx(expected_xy)
    assert membrane.metadata["box_xy"] == pytest.approx(expected_xy)
    assert membrane.metadata["orientation_quality"]["tail_core_gap_nm"] <= 0.62
    assert any("Box XY retained at APL target" in line for line in result.log)
    assert all("protein extent dominates" not in line for line in result.log)


def test_bootstrap_geometry_retries_a_compact_rdkit_conformer(monkeypatch):
    calls = []

    def fake_geometry(*args, seed, **kwargs):
        calls.append(seed)
        names = ["N", "C1", "C2", "C3"]
        if len(calls) == 1:
            # The polar and carbon centroids nearly coincide, so the first
            # conformer is not a usable amphiphile axis.
            coordinates = np.asarray(
                [
                    [0.0, 0.0, 0.05],
                    [-0.05, 0.0, 0.0],
                    [0.00, 0.0, 0.0],
                    [0.05, 0.0, 0.0],
                ]
            )
        else:
            coordinates = np.asarray(
                [
                    [0.0, 0.0, 0.60],
                    [-0.10, 0.0, 0.0],
                    [0.00, 0.0, 0.0],
                    [0.10, 0.0, 0.0],
                ]
            )
        return coordinates, names

    monkeypatch.setattr(
        "gmxbuilder.modules.membrane.builder.build_rdkit_lipid_geometry",
        fake_geometry,
    )
    leaflet = MembraneBuilder(use_equilibrated_library=False)._build_mixed_leaflet(
        np.asarray([[0.0, 0.0]]),
        1.9,
        ["DAPE"],
        np.random.default_rng(20260713),
        force_field="charmm36m",
        lipid_ff="charmm36m",
        box_xy=4.0,
    )

    assert len(calls) == 2
    assert leaflet.metadata["bootstrap_conformer_retries"] == 1
    assert leaflet.num_atoms == 4


@pytest.mark.slow
def test_mixed_gaff2_bilayer_has_inward_tails_and_a_sealed_core(empty_system):
    empty_system.metadata.update({"seed": 20260716, "force_field": "amber14sb"})
    result = MembraneBuilder(use_equilibrated_library=False).run(
        empty_system,
        {
            "lipid_composition": {
                "upper": [
                    {"name": "POPC", "ratio": 50},
                    {"name": "POPE", "ratio": 50},
                ],
                "lower": [
                    {"name": "POPC", "ratio": 25},
                    {"name": "POPE", "ratio": 75},
                ],
            },
            "n_lipids_per_leaflet": 64,
        },
    )

    membrane = result.system.component_by_name("MEMBRANE_POPC(50%)+POPE(50%)_asym")
    assert result.success
    assert membrane is not None
    quality = membrane.metadata["orientation_quality"]
    assert quality["passed"] is True
    # One common area; the POPE-richer leaflet needs more molecules to fill it.
    upper_apl = (
        0.5 * LipidRegistry.get("POPC").area_per_lipid
        + 0.5 * LipidRegistry.get("POPE").area_per_lipid
    )
    lower_apl = (
        0.25 * LipidRegistry.get("POPC").area_per_lipid
        + 0.75 * LipidRegistry.get("POPE").area_per_lipid
    )
    expected_lower = int(np.ceil(64 * upper_apl / lower_apl))
    assert membrane.metadata["n_lipids_upper"] == 64
    assert membrane.metadata["n_lipids_lower"] == expected_lower
    assert quality["n_lipids_checked"] == 64 + expected_lower
    assert quality["minimum_inward_projection_nm"] >= 0.10
    assert quality["minimum_inward_cosine"] >= 0.10
    assert quality["tail_core_gap_nm"] <= quality["maximum_tail_core_gap_nm"]
    sizes = membrane.metadata["lipid_sizes"]
    split = sum(sizes[: membrane.metadata["n_lipids_upper"]])
    coordinates = result.system.coordinates[membrane.atom_indices]
    box = result.system.structure.dimensions()
    z_origin = float(coordinates[:, 2].min()) - 1.0
    z_box = float(np.ptp(coordinates[:, 2])) + 2.0
    upper = coordinates[:split].copy()
    lower = coordinates[split:].copy()
    upper[:, :2] = np.mod(upper[:, :2], box[:2])
    lower[:, :2] = np.mod(lower[:, :2], box[:2])
    upper[:, 2] -= z_origin
    lower[:, 2] -= z_origin
    clearance = (
        cKDTree(upper, boxsize=np.asarray([box[0], box[1], z_box])).query(lower, k=1)[0].min()
    )
    # The geometric pre-relaxation need only avoid singular contacts; the
    # exported minimization performs force-field-specific VDW relaxation.
    assert clearance >= 0.05


def test_asymmetric_box_uses_the_larger_leaflet_natural_area():
    from gmxbuilder.modules.membrane.area_model import leaflet_area_per_lipid

    upper = leaflet_area_per_lipid([("POPC", 100)]).area_per_lipid_nm2
    lower = leaflet_area_per_lipid([("POPC", 80), ("TOCL", 20)]).area_per_lipid_nm2

    assert upper == pytest.approx(LipidRegistry.get("POPC").area_per_lipid)
    assert lower > upper


def test_nonphospholipid_anchor_uses_outer_polar_geometry_not_gaff_o3():
    coordinates = np.asarray(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.8],
            [0.0, 0.0, 0.2],
        ]
    )

    index = _headgroup_anchor_index(coordinates, ["C17", "O14", "O3"])

    assert index == 1


def test_headgroup_plane_reuses_recorded_nonphospholipid_anchor():
    leaflet = System(
        structure=Structure(
            coordinates=np.asarray(
                [
                    [0.0, 0.0, -1.0],
                    [0.0, 0.0, 0.8],
                    [0.0, 0.0, 0.2],
                ]
            ),
            box_vectors=np.eye(3) * 4.0,
            atom_names=["C17", "O14", "O3"],
        ),
        metadata={
            "lipid_sizes": [3],
            "headgroup_anchor_local_indices": [1],
        },
    )

    assert _leaflet_headgroup_plane(leaflet, upper=True) == pytest.approx(0.8)


@pytest.mark.parametrize("usable_second", [True, False])
def test_builder_selects_usable_library_shape_without_bootstrap(monkeypatch, usable_second):
    from types import SimpleNamespace

    calls = []

    def load(*args, **kwargs):
        calls.append(1)
        head = 0.6 if usable_second and len(calls) > 1 else 0.05
        return np.array([[0, 0, head], [-0.05, 0, 0], [0, 0, 0], [0.05, 0, 0]]), [
            "N",
            "C1",
            "C2",
            "C3",
        ]

    def unexpected(*args, **kwargs):
        pytest.fail("Library placement must not replace a molecular source with bootstrap")

    monkeypatch.setattr(
        "gmxbuilder.modules.membrane.equilibrated_library.get_equilibrated_lipid_library",
        lambda: SimpleNamespace(load_one=load),
    )
    monkeypatch.setattr(
        "gmxbuilder.modules.membrane.builder.build_rdkit_lipid_geometry", unexpected
    )
    builder = MembraneBuilder(use_equilibrated_library=True)

    def build():
        return builder._build_mixed_leaflet(
            np.array([[0.0, 0.0]]),
            1.9,
            ["DAPE"],
            np.random.default_rng(12),
            force_field="charmm36m",
            lipid_ff="charmm36m",
            box_xy=4.0,
        )

    if usable_second:
        leaflet = build()
        assert leaflet.num_atoms == 4
        assert len(calls) == 2
        assert leaflet.metadata["bootstrap_conformer_retries"] == 0
    else:
        with pytest.raises(ModuleConfigError, match="pre-equilibrated library"):
            build()
        assert len(calls) == 33


@requires_gaff_runtime
@pytest.mark.slow
@pytest.mark.parametrize("name", ["DAPC", "DAPE"])
def test_polyunsaturated_bootstrap_matches_forcefield_geometry_and_cis_bonds(name):
    from itertools import combinations

    from rdkit import Chem

    from gmxbuilder.geometry.molecular_identity import itp_graph, validate_stereochemistry
    from gmxbuilder.geometry.rdkit_lipid import _validated_gaff_geometry
    from gmxbuilder.modules.forcefield.gaff_backend import prepare_gaff_lipid

    lipid = LipidRegistry.get(name)
    template = prepare_gaff_lipid(name, lipid.smiles, lipid.charge)
    names, elements, bonds = itp_graph(template.itp_path)
    built = _validated_gaff_geometry(template, lipid.smiles)
    assert names == template.atom_names
    # Compare bond lengths and every 1–3 distance to the untouched ACPYPE structure.
    adjacency = [set() for _ in names]
    for a, b in bonds:
        adjacency[a].add(b)
        adjacency[b].add(a)
    pairs = list(bonds) + [pair for neighbors in adjacency for pair in combinations(neighbors, 2)]
    a, b = np.array(pairs).T
    ref = template.coordinates
    np.testing.assert_allclose(
        np.linalg.norm(built[a] - built[b], axis=1),
        np.linalg.norm(ref[a] - ref[b], axis=1),
        rtol=0,
        atol=1e-7,
    )
    molecule = Chem.MolFromSmiles(lipid.smiles)
    assert sum(bond.GetStereo() == Chem.BondStereo.STEREOZ for bond in molecule.GetBonds()) == 8
    validate_stereochemistry(lipid.smiles, elements, bonds, built)


@requires_gaff_runtime
@pytest.mark.slow
def test_scoped_gaff_geometry_reuse_preserves_coordinates_and_identity(monkeypatch, tmp_path):
    from dataclasses import replace
    from shutil import copyfile

    from gmxbuilder.geometry import rdkit_lipid as geometry
    from gmxbuilder.modules.forcefield import gaff_backend

    real = geometry._validated_gaff_geometry
    calls = []

    def counted(template, smiles):
        calls.append(template.itp_path)
        return real(template, smiles)

    lipid = LipidRegistry.get("DAPC")

    def build(cache):
        return geometry.build_rdkit_lipid_geometry(
            lipid.name,
            lipid.smiles,
            force_field="amber14sb",
            lipid_ff="gaff2",
            net_charge=lipid.charge,
            gaff_geometry_cache=cache,
        )

    ref, names = build(None)
    monkeypatch.setattr(geometry, "_validated_gaff_geometry", counted)
    cache = {}
    xyz, atoms = build(cache)
    np.testing.assert_array_equal(xyz, ref)
    xyz[:] = 0
    np.testing.assert_array_equal(build(cache)[0], ref)
    assert len(calls) == 1 and atoms == names
    np.testing.assert_array_equal(build({})[0], ref)
    assert len(calls) == 2

    template = gaff_backend.prepare_gaff_lipid(lipid.name, lipid.smiles, lipid.charge)
    scoped_itp = tmp_path / template.itp_path.name
    copyfile(template.itp_path, scoped_itp)
    scoped = replace(template, itp_path=scoped_itp)
    monkeypatch.setattr(gaff_backend, "prepare_gaff_lipid", lambda *args: scoped)
    np.testing.assert_array_equal(build(cache)[0], ref)
    assert len(calls) == 3
    scoped = replace(scoped, coordinates=template.coordinates + 0.125)
    expected = real(scoped, lipid.smiles)
    np.testing.assert_array_equal(build(cache)[0], expected)
    assert len(calls) == 4
    with scoped_itp.open("a") as stream:
        stream.write("\n; updated template revision\n")
    np.testing.assert_array_equal(build(cache)[0], expected)
    assert len(calls) == 5
