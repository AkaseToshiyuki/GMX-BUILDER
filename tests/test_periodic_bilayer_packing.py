"""Packing regressions using independent distances, gradients and molecular invariants."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from gmxbuilder.geometry.bilayer_packing import _LipidKinematics, refine_bilayer
from gmxbuilder.modules.solvation.solvate import SolvationBuilder


def test_packing_repairs_periodic_contacts_without_moving_solute_or_stretching_lipids():
    lipid = np.array([[0.02, 1.0, 0.0], [0.02, 1.0, 0.15], [0.02, 1.14, 0.11]])
    other = lipid + [1.96, 0, 0]
    coords = np.vstack([lipid, other])
    fixed = np.array([[0.0, 0.96, 0.0]])
    saved = fixed.copy()
    packed, quality = refine_bilayer(
        coords, ["C"] * 6, [3, 3], fixed, ["O"], [2.0, 2.0], np.random.default_rng(42)
    )
    assert quality["initial_contacts"] > 0 and quality["remaining_contacts"] == 0
    for a, b in [(packed[:3], packed[3:]), (packed, fixed)]:
        delta = a[:, None, :] - b
        delta[:, :, :2] -= 2 * np.rint(delta[:, :, :2] / 2)
        assert np.linalg.norm(delta, axis=2).min() > 0.21
    assert np.array_equal(fixed, saved)
    for section in (slice(0, 3), slice(3, 6)):
        np.testing.assert_allclose(pdist(packed[section]), pdist(coords[section]), atol=1e-13)


@pytest.mark.parametrize("offender", [0, 1], ids=["upper", "lower"])
def test_orientation_repair_restarts_only_folded_lipids_from_the_input(monkeypatch, offender):
    from gmxbuilder.geometry import bilayer_packing

    names = ["O1", "C1", "C2", "C3"]
    upper = np.array([[0, 0, 0.8], [0, 0, 0.2], [0.1, 0, 0.1], [-0.1, 0, 0]])
    original = np.vstack((upper, -upper))
    seen = []

    def repack(lipids, *args):
        protected = args[-1].copy()
        seen.append(protected)
        np.testing.assert_array_equal(lipids, original)
        result = lipids.copy()
        if not protected:
            # Two different failures at zero steric contacts: a head folded
            # into the tail centroid, or an intact molecule facing inward.
            if offender == 0:
                result[0] = result[1:4].mean(axis=0)
            else:
                result[4:, 2] *= -1
        return result, {"remaining_contacts": 0, "objective_evaluations": 4}

    monkeypatch.setattr(bilayer_packing, "_refine_contacts", repack)
    final, quality = refine_bilayer(
        original,
        names * 2,
        [4, 4],
        np.empty((0, 3)),
        [],
        5,
        np.random.default_rng(2),
        names=names * 2,
        upper_count=1,
    )
    assert seen == [set(), {offender}]
    assert quality["orientation_repacked_lipids"] == 1
    assert quality["objective_evaluations"] == 8
    np.testing.assert_array_equal(final, original)


def test_protected_lipid_can_move_without_folding_or_tilting():
    xyz = np.array([[0, 0.2, 0], [0, 0, 0], [0.15, 0, 0], [0.15, 0.1, 0.2]])
    groups = np.array([0, 0, 1, 1])
    links = [[(1, 1, 2)], [(0, 2, 1)]]
    model = _LipidKinematics(
        np.vstack((xyz, xyz + 2)),
        np.array([4, 4]),
        [(groups, links, 0)] * 2,
        preserve_orientation={1},
    )
    root, pinned = model.levels[0]
    assert model.bounds[model.split + pinned] == (None, None)
    assert model.bounds[model.split + pinned + 1 : model.split + pinned + 3] == [(0, 0)] * 2
    assert len(set(model.group[:4])) == 2 and len(set(model.group[4:])) == 1
    q = np.zeros(len(model.bounds))
    q[:6] = [0.1, 0.2, 0.1, -0.1, -0.2, -0.1]
    q[model.split + root + 3] = 0.7
    q[model.split + pinned] = 1.2
    packed, _ = model.forward(q)
    np.testing.assert_allclose(pdist(packed[4:]), pdist(xyz), atol=1e-14)
    np.testing.assert_allclose(np.diff(packed[4:, 2]), np.diff(xyz[:, 2]), atol=1e-14)
    assert not np.allclose(pdist(packed[:4]), pdist(xyz))


def test_single_bond_kinematics_preserve_geometry_and_propagate_torques():
    # Four atoms joined around the central B-C bond of a non-planar chain.
    xyz = np.array([[-0.07, 0.12, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.21, -0.09, 0.08]])
    groups = np.array([0, 0, 1, 1])
    links = [[(1, 1, 2)], [(0, 2, 1)]]
    model = _LipidKinematics(xyz, np.array([4]), [(groups, links, 0)])
    rng = np.random.default_rng(17)
    q = rng.normal(size=len(model.bounds)) * 0.3
    packed, state = model.forward(q)
    i, j = np.triu_indices(4, k=1)
    preserve = (j - i) <= 2  # Every covalent bond and every bond angle.
    np.testing.assert_allclose(pdist(packed)[preserve], pdist(xyz)[preserve], atol=2e-14)
    assert abs(pdist(packed)[~preserve] - pdist(xyz)[~preserve]).item() > 0.001
    external_gradient = rng.normal(size=xyz.shape)
    grad = model.gradient(state, external_gradient)

    def energy(x):
        return np.sum(model.forward(x)[0] * external_gradient)

    eps = 1e-6
    finite = [(energy(q + v * eps) - energy(q - v * eps)) / (2 * eps) for v in np.eye(len(q))]
    np.testing.assert_allclose(grad, finite, atol=1e-8)


@pytest.mark.parametrize("sites", [3, 4, 5])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_water_periodic_seam_preserves_complete_molecules(sites, axis):
    box = np.array([2.0, 2.4, 3.2])
    waters = np.array([[0.7, 0.8, 0.9], [0.7, 0.8, 0.9], [1.4, 1.5, 1.6]])
    waters[0, axis] = -1.0e-18
    waters[1, axis] = box[axis] - 0.06
    local = np.arange(sites * 3).reshape(-1, 3) * 0.004
    xyz = (waters[:, None, :] + local).reshape(-1, 3)
    cleaned, quality = SolvationBuilder._repair_water_contacts(xyz, sites, box)
    assert quality["initial_pairs"] == quality["removed_molecules"] == 1
    assert len(cleaned) == 2 * sites
    for molecule in cleaned.reshape(-1, sites, 3):
        assert any(np.array_equal(molecule, old) for old in xyz.reshape(-1, sites, 3))
    oxygen = cleaned[::sites]
    delta = oxygen[0] - oxygen[1]
    assert np.linalg.norm(delta - box * np.rint(delta / box)) > 0.24


def test_neighbour_distances_match_all_pairs_across_rebuild_and_reuse():
    from itertools import combinations

    from gmxbuilder.geometry.bilayer_packing import _SKIN, _TARGET, _Contacts
    from gmxbuilder.geometry.overlap import _DEFAULT_VDW_RADII

    xy = np.array([2.0, 3.0])
    rest = np.array([[0.01, 0.12, 1.0], [1.91, 2.91, 1.0], [0.25, 0.08, 1.04], [0.1, 2.9, 1.12]])
    fixed = np.array([[1.97, 0.02, 0.99], [0.21, 2.94, 1.1]])
    elements = ["C", "O", "P", "C", "N", "S"]
    owners = [0, 0, 1, 1, 2, 2]
    groups = [0, 0, 1, 2, 3, 3]
    contacts = _Contacts(rest, fixed, elements[:4], elements[4:], owners[:4], groups[:4], xy)
    previous = None
    for offset, rebuild in [(0.0, True), (0.001, False), (0.1, True)]:
        coords = rest.copy()
        coords[1, 1] += offset
        xyz = np.vstack((coords, fixed))
        delta, distances = contacts.distances(coords)
        assert (contacts.reference is not previous) == rebuild
        previous = contacts.reference
        got = dict(
            zip(
                zip(contacts.a, contacts.b, strict=True),
                zip(delta, distances, strict=True),
                strict=True,
            )
        )
        for a, b in combinations(range(len(xyz)), 2):
            if groups[a] == groups[b]:
                assert (a, b) not in got
                continue
            d = xyz[a] - xyz[b]
            d[:2] -= xy * np.rint(d[:2] / xy)
            distance = np.linalg.norm(d)
            target = _TARGET * (_DEFAULT_VDW_RADII[elements[a]] + _DEFAULT_VDW_RADII[elements[b]])
            if owners[a] == owners[b]:
                target = min(target, np.linalg.norm(rest[a] - rest[b]) - 0.0001)
            if rebuild:
                assert ((a, b) in got) == (distance < target + _SKIN)
            if distance < target:
                assert (a, b) in got
            if (a, b) in got:
                np.testing.assert_array_equal(got[a, b][0], d)
                assert got[a, b][1] == pytest.approx(distance)
