"""Signed membrane coordinates from automatic positioning through GRO export."""

import numpy as np
import pytest

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.step_metrics import compute_step_metrics
from gmxbuilder.geometry.membrane_pose import depth_grid
from gmxbuilder.io.gro import GROWriter
from gmxbuilder.modules.martini3_bilayer.orientation import _best_automatic_pose
from gmxbuilder.modules.membrane.embed import embed_protein
from gmxbuilder.modules.membrane.orient import apply_auto_orientation
from gmxbuilder.modules.verify.system_verify import SystemVerificationModule
from tests.test_membrane_pose import complex_system
from tests.test_orient_membrane_wysiwyg import _synthetic_helical_bundle


@pytest.mark.parametrize("method", ["ppm", "tmd", "hmoment", "pca", "com"])
def test_automatic_pose_is_invariant_to_input_z_origin(method):
    bundle = _synthetic_helical_bundle()
    # Break symmetry so that PCA and the hydrophobic moment have unique axes.
    bundle.resnames[0] = "GLU"
    bundle.coordinates[0, 0] += 0.05
    translated = _synthetic_helical_bundle()
    translated.resnames[0] = "GLU"
    translated.coordinates[:] = bundle.coordinates + [0, 0, 36.125]
    for structure in (bundle, translated):
        apply_auto_orientation(structure, method=method, half_thickness=1.52)
    np.testing.assert_allclose(bundle.coordinates, translated.coordinates, rtol=0, atol=1e-9)


def test_separated_subunits_never_offer_an_empty_core_as_a_candidate():
    z = np.array([-10.0, -9.8, 5.0, 6.0])
    offsets = depth_grid(z, 1.52, 81)
    assert offsets.size > 1
    assert all(np.min(abs(z + offset)) <= 1.52 for offset in offsets)
    np.testing.assert_allclose(depth_grid(z + 25, 1.52, 81) + 25, offsets, atol=1e-12)


def test_martini_polar_domains_cannot_choose_empty_water():
    structure = complex_system(True).structure.take(np.arange(25))
    structure.resnames[:] = ["GLU"] * 25
    structure.coordinates[-1, 2] += 12
    rotation, offset, metrics = _best_automatic_pose(structure, 1.52)
    transformed = (structure.coordinates - structure.coordinates.mean(axis=0)) @ rotation.T + offset
    assert metrics["core_residues"] == np.count_nonzero(abs(transformed[:, 2]) <= 1.52) > 0


@pytest.mark.parametrize("method", ["com", "hydrophobic"])
def test_embedding_preserves_chain_offsets_and_ligand(method):
    system = complex_system(False)
    system.components = [
        Component("A", ComponentKind.PROTEIN, np.arange(11)),
        Component("BC", ComponentKind.PROTEIN, np.arange(11, 25)),
        system.components[-1],
    ]
    system.coordinates[:11, 2] += 1.0
    before = system.coordinates.copy()
    embed_protein(system, 3.8, method=method)
    delta = system.coordinates - before
    np.testing.assert_allclose(delta[:, :2], 0)
    np.testing.assert_allclose(delta[:, 2], delta[0, 2])
    assert abs(system.coordinates[:25, 2].mean()) < 1.52
    if method == "com":
        assert system.coordinates[:25, 2].mean() == pytest.approx(0.0)


def test_asymmetric_membrane_and_protein_use_same_reference_after_export(tmp_path):
    system = complex_system(False)
    system.components = [
        Component("AB", ComponentKind.PROTEIN, np.arange(22)),
        Component("membrane", ComponentKind.MEMBRANE, np.arange(22, 25)),
        system.components[-1],
    ]
    system.coordinates[22:25, 2] = [1, 1, 5]
    system.structure.atom_names[0] = "CB"
    system.coordinates[0, 2] = 3
    assert compute_step_metrics(system, "membrane")["membrane"]["lipid_z_span_nm"] == 4
    path = tmp_path / "input.gro"
    GROWriter.write(system.structure, path)
    verifier = SystemVerificationModule()
    built = verifier._compute_metrics(system)
    exported = verifier._compute_metrics_from_gro(path, system)
    for result in (built, exported):
        assert result["protein"]["center_of_mass_nm"][2] == 8
        assert result["membrane"]["midplane_z_nm"] == 3
    assert not verifier._compare_gro_vs_system(built, exported)
    system.coordinates[1, 2] += 1
    GROWriter.write(system.structure, path)
    assert verifier._compare_gro_vs_system(built, verifier._compute_metrics_from_gro(path, system))


@pytest.mark.browser
@pytest.mark.slow
def test_viewer_measures_asymmetry_from_the_fixed_membrane_plane(page):
    pdb = "\n".join(
        f"ATOM      1  CA  ALA A   1    {0:8.3f}{0:8.3f}{10 * z:8.3f}  1.00  0.00           C"
        for z in (-4, 1, 11)
    )
    extent, metrics, box_height = page.execute_script(
        """state.pdbInfo = {pdb_content:arguments[0]};
        state.taskType = {pipeline:'membrane'};
        _orientZOffset = 5.7;
        window._membraneActualCounts = {lipid_z_span_nm:4.1};
        return [_proteinExtent(arguments[0]), _captureViewerMetrics(),
                _hydratedMembraneHeight(3.8, 12, 22)];""",
        pdb,
    )
    assert box_height == 28.1
    assert extent["z"] == 15
    assert extent["membraneZ"] == 22
    assert metrics["protein"]["center_of_mass_nm"][2] == 2.667
    assert metrics["membrane"]["midplane_z_nm"] == 0


def test_tmd_mean_in_water_gap_falls_back_to_a_real_domain():
    structure = _synthetic_helical_bundle(tilt_degrees=0)
    structure.coordinates[:48, 2] -= 8
    structure.coordinates[48:, 2] += 8
    apply_auto_orientation(structure, method="tmd", half_thickness=1.52)
    heights = structure.coordinates[:, 2].reshape(4, 24)
    assert np.any((heights.min(axis=1) < -1.52) & (heights.max(axis=1) > 1.52))


def test_zero_hydrophobic_moment_preserves_axes():
    structure = complex_system(False).structure.take(np.arange(11))
    before = structure.coordinates.copy()
    apply_auto_orientation(structure, method="hmoment")
    np.testing.assert_allclose(structure.coordinates, before - [0, 0, 8], atol=1e-12)
