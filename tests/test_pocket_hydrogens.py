"""Interfacial hydrogen placement must not alter chemistry or heavy atoms."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.modules.modifications import pocket_hydrogens as pocket
from gmxbuilder.pipeline.provenance import build_manifest, readable_summary


def system_for(tmp_path, monkeypatch, *, atom="O", protein_rotor=False, block=False):
    # The terminal group points towards a fixed pocket carbon. All coordinates in nm.
    names = ["C0", "C1", "C2", atom, "H1"]
    xyz = [[0, 0, 0], [-0.070, 0, 0.124], [-0.070, 0, -0.124], [0.14, 0, 0], [0.17, 0.092, 0]]
    bonds = [(1, 2), (1, 3), (1, 4), (4, 5)]
    if atom in ("N", "C"):
        names += ["H2", "H3", "H4"]
        xyz.extend([[0.17, -0.046, 0.080], [0.17, -0.046, -0.080], [-0.04, -0.10, 0]])
        bonds += [(4, 6), (4, 7), (1, 8)]
    obstacles = [[0.22, 0.215, 0]]
    if block:
        obstacles.append([0.22, -0.215, 0])
    indices = np.arange(len(names))
    others = np.arange(len(names), len(names) + len(obstacles))
    full_names = names + [f"CX{i}" for i in others]
    st = Structure(
        coordinates=np.array(xyz + obstacles),
        atom_names=full_names,
        elements=[x[0] for x in full_names],
        chain_ids=["B"] * len(names) + ["A"] * len(others),
        resnames=["ROT"] * len(names) + ["FIX"] * len(others),
        resids=[1] * len(full_names),
        box_vectors=np.eye(3),
    )
    protein, ligand = (indices, others) if protein_rotor else (others, indices)
    system = System(
        st,
        components=[
            Component("protein", ComponentKind.PROTEIN, protein),
            Component("ligand", ComponentKind.LIGAND, ligand),
        ],
    )
    rtl = {"bonds": [(names[i - 1], names[j - 1]) for i, j in bonds]}
    monkeypatch.setattr(
        pocket,
        "load_force_field_rtp",
        lambda _: SimpleNamespace(get_residue=lambda r: rtl if r == "ROT" else None),
    )
    if not protein_rotor:
        itp = tmp_path / "test.itp"
        itp.write_text(
            "[ atoms ]\n"
            + "".join(f"{i} T 1 ROT {n} {i} 0\n" for i, n in enumerate(names, 1))
            + "[ bonds ]\n"
            + "".join(f"{i} {j} 1\n" for i, j in bonds)
        )
        system.metadata["ligand_parameters"] = {"ROT": {"itp_path": str(itp)}}
    return system


@pytest.mark.parametrize("protein_rotor", [True, False])
def test_polar_flip_preserves_structure_and_mapping(tmp_path, monkeypatch, protein_rotor):
    s = system_for(tmp_path, monkeypatch, protein_rotor=protein_rotor)
    xyz = s.structure.coordinates
    saved = xyz.copy()
    report = pocket.optimize_pocket_hydrogens(s, "test")
    assert report["before"]["count"] == 1 and report["after"]["count"] == 0
    assert len(report["rotations"]) == 1
    np.testing.assert_allclose(xyz[4], [0.17, -0.092, 0], atol=1e-12)
    np.testing.assert_array_equal(np.delete(xyz, 4, 0), np.delete(saved, 4, 0))
    fixed = xyz.copy()
    assert pocket.optimize_pocket_hydrogens(s, "test") is None
    np.testing.assert_array_equal(xyz, fixed)


@pytest.mark.parametrize("atom", ["N", "C"])
def test_three_hydrogens_move_rigidly_together(tmp_path, monkeypatch, atom):
    s = system_for(tmp_path, monkeypatch, atom=atom)
    xyz = s.structure.coordinates
    saved = xyz.copy()
    report = pocket.optimize_pocket_hydrogens(s, "test")
    assert len(report["rotations"]) == 1
    assert np.linalg.norm(xyz[4] - xyz[-1]) > np.linalg.norm(saved[4] - saved[-1])
    np.testing.assert_allclose(
        pdist(xyz[[0, 3, 4, 5, 6]]), pdist(saved[[0, 3, 4, 5, 6]]), atol=1e-12
    )
    np.testing.assert_array_equal(xyz[[0, 1, 2, 3, 7, 8]], saved[[0, 1, 2, 3, 7, 8]])


def test_cannot_trade_one_clash_for_another(tmp_path, monkeypatch):
    s = system_for(tmp_path, monkeypatch, block=True)
    saved = s.structure.coordinates.copy()
    report = pocket.optimize_pocket_hydrogens(s, "test")
    assert not report["rotations"] and report["before"] == report["after"]
    np.testing.assert_array_equal(s.structure.coordinates, saved)
    s.metadata["pocket_hydrogens"] = report
    manifest = build_manifest(s, system_name="test", seed=1, files=[])
    assert json.loads(json.dumps(manifest))["provenance"]["pocket_hydrogens"] == report
    assert "Review remaining contacts" in readable_summary(s)


@pytest.mark.parametrize(
    "change", ["missing", "reordered", "incomplete", "planar", "distorted", "acid", "malformed"]
)
def test_ambiguous_or_unsafe_rotors_left_alone(tmp_path, monkeypatch, change):
    s = system_for(tmp_path, monkeypatch)
    path = tmp_path / "test.itp"
    if change == "missing":
        path.unlink()
    elif change == "reordered":
        s.structure.atom_names[2] = "C9"
    elif change == "incomplete":
        path.write_text(path.read_text().replace("4 5 1", ""))
    elif change == "planar":
        s.structure.elements[3] = "N"
    elif change == "acid":
        s.structure.elements[1] = "O"
    elif change == "malformed":
        path.write_text(path.read_text().replace("4 5 1", "4 invalid 1"))
    elif change == "distorted":
        s.structure.coordinates[4] = [0.18, 0.16, 0]
    saved = s.structure.coordinates.copy()
    report = pocket.optimize_pocket_hydrogens(s, "test")
    assert report["before"]["count"] > 0 and not report["rotations"]
    np.testing.assert_array_equal(s.structure.coordinates, saved)


def test_protect_hydrogen_bonds_and_ignore_non_interfaces(tmp_path, monkeypatch):
    s = system_for(tmp_path, monkeypatch)
    s.structure.elements[-1] = "O"
    s.structure.coordinates[-1] = [0.22, 0.235, 0]
    assert pocket.optimize_pocket_hydrogens(s, "test")["before"]["count"] == 0
    s.structure.coordinates[-1] += 10
    assert pocket.optimize_pocket_hydrogens(s, "test") is None
    s.components.pop()
    assert pocket.optimize_pocket_hydrogens(s, "test") is None


def test_marginal_overlap_does_not_flip_a_linear_donor(tmp_path, monkeypatch):
    gap = 0.159
    sys1 = system_for(tmp_path, monkeypatch, block=True)
    st = sys1.structure
    a = st.coordinates.copy()
    a[1:3] = [[-0.07, 0.124, 0], [-0.07, -0.124, 0]]  # C1-C0-C2 in plane of OH
    u = a[4] - a[3]
    u /= np.linalg.norm(u)
    a[5] = a[4] + u * 0.17
    a[6] = a[4] + [0.11, 0, np.sqrt(gap**2 - 0.11**2)]
    a = np.vstack((a, a[5] + u * 0.123, a[6] + [0, 0, 0.109]))
    atom_names = st.atom_names[:5] + ["O", "HX", "C", "CX"]
    st = Structure(
        coordinates=a,
        atom_names=atom_names,
        elements=[x[0] for x in atom_names],
        chain_ids=["B"] * 5 + ["A"] * 4,
        resnames=["ROT"] * 5 + ["FIX"] * 4,
        resids=[1] * 9,
        box_vectors=np.eye(3),
    )
    sys1.structure = st
    sys1.components[0].atom_indices = np.arange(5, 9)
    monkeypatch.setattr(
        pocket,
        "load_force_field_rtp",
        lambda _: SimpleNamespace(get_residue=lambda r: {"bonds": [("O", "C"), ("HX", "CX")]}),
    )

    def geo():
        xyz = st.coordinates
        a = xyz[3] - xyz[4]
        b = xyz[5] - xyz[4]
        return round(float(np.linalg.norm(b)), 5), round(
            float(
                np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
            ),
            2,
        )

    before = geo()
    report = pocket.optimize_pocket_hydrogens(sys1, "test")

    assert geo() == before == (0.17, 180)
    assert report["donor_contacts"][0]["guarded"]
    assert report["before"] == report["after"] and report["after"]["count"] == 1
    assert not report["rotations"]
