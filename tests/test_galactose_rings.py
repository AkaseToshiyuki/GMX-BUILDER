"""CCD and independent V4 ring references for CHARMM initialization and replay."""

import json

import numpy as np
import pytest

from gmxbuilder.modules.membrane import equilibrated_library, v4_trajectory
from gmxbuilder.modules.membrane.builder import MembraneBuilder
from gmxbuilder.modules.membrane.equilibrated_library import EquilibratedLipidLibrary, LibraryEntry
from gmxbuilder.modules.membrane.galactose_rings import (
    final_diagnostics,
    measure_rings,
    require_chairs,
)
from gmxbuilder.modules.membrane.galactose_sampling import (
    POLICY,
    Selection,
    legacy_replay,
    prepare_selection,
    replacement_groups,
    replay_scope,
    verify_replay,
)

# O5, C1..C5, the substituents at C1..C4, and C6. Coordinates in nm.
NAMES = [a + "G" for a in "O5 C1 C2 C3 C4 C5 O1 O2 O3 O4 C6".split()]
OUTER_NAMES = ["O6G" if n == "O1G" else n[:-1] + "A" for n in NAMES]
# wwPDB CCD GAL, ideal Cartesian coordinates (Angstrom).
GAL = (
    np.array(
        [
            [-0.793, 0.992, 0.202],
            [0.516, 1.409, -0.191],
            [1.522, 0.302, 0.136],
            [1.103, -0.986, -0.578],
            [-0.322, -1.352, -0.152],
            [-1.258, -0.182, -0.468],
            [0.87, 2.599, 0.517],
            [2.823, 0.693, -0.308],
            [1.995, -2.044, -0.22],
            [-0.348, -1.618, 1.251],
            [-2.672, -0.516, 0.009],
        ]
    )
    / 10
)
# Relative coordinates of the CHARMM36m conf_0422 and conf_2198 headgroups.
OPPOSITE_G = np.array(
    [
        [0, 0, 0],
        [-0.064106, 0.125522, -0.004324],
        [-0.169858, 0.157527, 0.099436],
        [-0.275217, 0.047193, 0.089444],
        [-0.206623, -0.088839, 0.104650],
        [-0.093080, -0.111264, -0.000698],
        [-0.109562, 0.157009, -0.133728],
        [-0.115886, 0.174884, 0.232803],
        [-0.352440, 0.054335, -0.034747],
        [-0.298338, -0.198814, 0.114651],
        [-0.134958, -0.147949, -0.144122],
    ]
)
OPPOSITE_A = np.array(
    [
        [0, 0, 0],
        [0.137664, 0.034031, 0.023824],
        [0.201390, -0.047819, 0.140247],
        [0.110493, -0.041259, 0.270913],
        [-0.038625, -0.058825, 0.231162],
        [-0.078649, 0.033183, 0.118740],
        [0.209446, 0.005404, -0.091297],
        [0.223077, -0.183319, 0.096082],
        [0.133894, 0.080990, 0.343794],
        [-0.123802, -0.044268, 0.344383],
        [-0.085749, 0.178800, 0.143034],
    ]
)


def test_ccd_reference_and_two_v4_examples_are_order_and_rotation_invariant():
    xyz = np.vstack((GAL, OPPOSITE_A + 0.5))
    # Rotate by pi around X, as used for the lower leaflet. Reverse the storage order.
    rotated = xyz[::-1] @ np.diag([1, -1, -1]) + 7
    inner, outer = measure_rings("DGDG", (NAMES + OUTER_NAMES)[::-1], rotated)
    (mono,) = measure_rings("MGDG", NAMES, OPPOSITE_G)
    # Signed angles computed separately with Gemmi from the unrounded references.
    for record, label, angles in [
        (inner, "reference", [57.61, -57, 56.99, -57.58, 61.11, -61.12]),
        (outer, "opposite", [-51.06, 43.07, -50.05, 62.46, -67.69, 63.00]),
        (mono, "opposite", [-56.39, 54.64, -56.75, 52.19, -48.17, 54.15]),
    ]:
        assert record["torsion_signs"] == label
        assert record["substituents_match"]
        np.testing.assert_allclose(record["torsions_deg"], angles, atol=0.01)
    assert outer["ccd"] == "GLA"
    assert inner["ccd"] == mono["ccd"] == "GAL"


def test_planarity_mixed_torsions_and_substituents_are_separate_observations():
    flat = GAL.copy()
    flat[:, 2] = 0
    (report,) = measure_rings("MGDG", NAMES, flat)
    assert report["torsion_signs"] == "unresolved"
    assert report["height_l2_nm"] == report["torsion_rms_deg"] == 0
    flat[:, 2] = GAL[:, 2] * 1e-5
    (weak,) = measure_rings("MGDG", NAMES, flat)
    assert weak["height_l2_nm"] < 1e-5 and weak["torsion_rms_deg"] < 0.01
    unusual = GAL.copy()
    unusual[1, 2] += 0.2
    (mixed,) = measure_rings("MGDG", NAMES, unusual)
    assert mixed["torsion_signs"] == "mixed"
    unusual = GAL.copy()
    unusual[6] = 2 * unusual[1] - unusual[6]
    (wrong,) = measure_rings("MGDG", NAMES, unusual)
    assert wrong["torsion_signs"] == "reference"
    assert not wrong["substituents_match"]


@pytest.mark.parametrize("family", ["charmm36-lipid", "charmm36m-lipid"])
def test_admission_audit_and_actual_draw_keep_physical_source(tmp_path, monkeypatch, family):
    xyz = np.vstack((OPPOSITE_G, [[0, 0, -1.6], [0, 0, -1.8], [0, 0, -2.0]]))
    names = NAMES + ["C210", "C211", "C212"]
    path = tmp_path / "conf_0422.npz"
    np.savez(path, coords=xyz, atom_names=names)
    item = dict(
        file=path.name, replica="replica-1", leaflet="lower", time_ps=46000.0, molecule_index=214
    )
    metadata = {
        "parameter_family": family,
        "lipid_name": "MGDG",
        "atom_names": names,
        "conformer_provenance": [item],
        "conformer_sampling": "equal-replica-then-uniform-conformer",
    }
    if family == "charmm36-lipid":
        metadata["reused_from"] = {"source_metadata": {"parameter_family": "charmm36m-lipid"}}
    entry = LibraryEntry(tmp_path, metadata)
    (audit,) = entry.galactose_diagnostics()
    assert audit["rings"][0]["torsion_signs"] == "opposite"
    assert bool(audit["source"].get("reused_from")) == (family == "charmm36-lipid")
    library = EquilibratedLipidLibrary([tmp_path])
    monkeypatch.setattr(library, "inspect", lambda *args: entry)
    source = {}
    generator = np.random.default_rng(24)
    original = np.random.default_rng(24)
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="4C1"):
        library.load_one("MGDG", family.split("-")[0], rng=generator)
    import hashlib

    from gmxbuilder.modules.membrane.galactose_sampling import _REVIEW

    aggregate = hashlib.sha256(
        path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
    ).hexdigest()
    with replay_scope({"molecules": [audit]}), pytest.raises(ValueError, match="library changed"):
        library.load_one("MGDG", family.split("-")[0], rng=generator)
    monkeypatch.setitem(
        _REVIEW["MGDG"],
        family,
        hashlib.sha256((tmp_path / "metadata.json").read_bytes()).hexdigest(),
    )
    monkeypatch.setitem(_REVIEW["MGDG"], "coordinates", aggregate)
    with pytest.raises(ValueError, match="C318"):
        library.load_one("MGDG", family.split("-")[0], rng=generator)
    with replay_scope({"molecules": [audit]}):
        coords, actual = library.load_one(
            "MGDG", family.split("-")[0], rng=generator, source=source
        )
    np.testing.assert_array_equal(coords, xyz)
    assert actual == names
    assert source == audit["source"] and all(source[k] == v for k, v in item.items())
    original.integers(1)
    original.integers(1)
    assert original.random() == generator.random()


def test_retained_draw_is_remeasured_after_trimming_and_final_packing(monkeypatch):
    class Draws:
        def load_one(self, *args, source, **kwargs):
            source["file"] = next(files)
            return np.vstack((GAL, [[0, 0, -1.6], [0, 0, -1.8], [0, 0, -2.0]])), NAMES + [
                "C210",
                "C211",
                "C212",
            ]

    files = iter(["removed", "upper", "lower"])
    monkeypatch.setattr(equilibrated_library, "get_equilibrated_lipid_library", lambda: Draws())
    builder = MembraneBuilder()
    rng = np.random.default_rng(44)
    upper = builder._build_mixed_leaflet(
        np.array([[0, 0], [1, 0]]), 1.9, ["MGDG", "MGDG"], rng, force_field="charmm36m"
    )
    lower = builder._build_mixed_leaflet(
        np.array([[0, 0]]), -1.9, ["MGDG"], rng, force_field="charmm36m"
    )
    builder._retain_lipids(upper, np.array([False, True]))
    system = upper.merge(lower)
    assert final_diagnostics(system, 0, upper, lower) == []
    system.structure.coordinates[-14:-3] = OPPOSITE_G
    expected = system.metadata["galactose_ring_diagnostics"]["molecules"]
    with pytest.raises(ValueError, match="4C1"):
        final_diagnostics(system, 0, upper, lower)
    with replay_scope({"molecules": expected}):
        (warning,) = final_diagnostics(system, 0, upper, lower)
    records = system.metadata["galactose_ring_diagnostics"]["molecules"]
    assert [r["source"]["file"] for r in records] == ["upper", "lower"]
    assert records[1]["input_rings"][0]["torsion_signs"] == "reference"
    assert records[1]["rings"][0]["torsion_signs"] == "opposite"
    assert warning["affected_leaflets"] == ["lower"] and not warning["blocking"]
    assert "1/2" in warning["message"]
    json.dumps(system.metadata, allow_nan=False)


def test_collection_sidecar_does_not_change_snapshot_or_provenance(tmp_path, monkeypatch):
    # Isolate the collection writer from host geometry and trajectory I/O.
    sampler = v4_trajectory.TrajectorySampler.__new__(v4_trajectory.TrajectorySampler)
    sampler.protocol = {"lipid": "MGDG", "family": "charmm36m-lipid"}
    sampler.groups = [
        {
            "name": "MGDG",
            "names": NAMES,
            "molecule_ids": [214],
            "upper": [False],
            "smiles": "fixture",
            "elements": [],
            "bonds": [],
        }
    ]
    sampler.target_group = sampler.groups[0]
    monkeypatch.setattr(sampler, "frames", lambda _: iter([(100, np.eye(3), [OPPOSITE_G[None]])]))
    monkeypatch.setattr(sampler, "metrics", lambda *a, **kw: (None, True, {"core_gap_nm": 0.0}))
    monkeypatch.setattr(
        v4_trajectory,
        "assess_local",
        lambda x: {"analysis_window_ps": [0, 500], "sample_spacing_ps": 100},
    )
    monkeypatch.setattr(v4_trajectory, "validate_stereochemistry", lambda *args: None)
    monkeypatch.setattr(v4_trajectory, "validate_intrinsic_geometry", lambda *args: None)
    monkeypatch.setattr(
        v4_trajectory, "definition_for", lambda g: {"anchor": 0, "polar": [1], "tails": [2]}
    )
    path = tmp_path / "evidence.json"
    with pytest.raises(ValueError, match="candidate set rejected"):
        sampler.collect("fixture", {"local_conformations": {}}, tmp_path, evidence_path=path)
    assert not list(tmp_path.glob("conf_*.npz"))
    assert json.loads(path.read_text())["disposition"] == "candidate_rejected"
    monkeypatch.setattr(sampler, "frames", lambda _: iter([(100, np.eye(3), [GAL[None]])]))
    records = sampler.collect("fixture", {"local_conformations": {}}, tmp_path, evidence_path=path)
    assert records == [dict(file="conf_0000.npz", time_ps=100, molecule_index=214, leaflet="lower")]
    (report,) = json.loads(path.read_text())["galactose_ring_diagnostics"]
    assert report["rings"][0]["torsion_signs"] == "reference"
    with np.load(tmp_path / records[0]["file"], allow_pickle=False) as raw:
        assert measure_rings("MGDG", raw["atom_names"], raw["coords"]) == report["rings"]


def test_initial_chair_and_flat_or_inverted_ring():
    (reference,) = measure_rings("MGDG", NAMES, GAL)
    assert reference["theta_deg"] == pytest.approx(1.4565, abs=0.001)
    assert reference["Q_nm"] == pytest.approx(0.05928, abs=0.00001)
    require_chairs("MGDG", [reference])
    for x in (OPPOSITE_G, GAL * [1, 1, 1e-6], GAL * [1, -1, 1]):
        with pytest.raises(ValueError, match="4C1"):
            require_chairs("MGDG", measure_rings("MGDG", NAMES, x))
    with pytest.raises(ValueError, match="Incomplete"):
        require_chairs("DGDG", [reference])


def test_replacements_preserve_original_replica_snapshot_and_leaflet():
    items = [
        dict(file=str(i), replica=r, time_ps=t, leaflet=leaf)
        for i, (r, t, leaf) in enumerate(
            [(1, 0, "upper")] * 3 + [(1, 0, "lower"), (2, 0, "upper"), (1, 1, "upper")]
        )
    ]
    assert replacement_groups(items, {"0"}) == {"0": ("1", "2")}
    with pytest.raises(ValueError, match="No eligible"):
        replacement_groups(items, {"0", "1", "2"})
    with pytest.raises(ValueError, match="Incomplete"):
        replacement_groups(items, {"missing"})
    seed = np.random.default_rng(12)
    selection = Selection(replacement_groups(items, {"0"}), "a", "b")
    assert {selection.select("0", seed) for _ in range(100)} == {"1", "2"}
    assert selection.select("3", seed) == "3"


def test_replay_must_preserve_the_recorded_source():
    item = dict(lipid="DGDG", leaflet="lower", leaflet_index=1, source={"file": "conf_0023.npz"})
    with replay_scope({"molecules": [item]}):
        assert legacy_replay()
        verify_replay([item])
        with pytest.raises(ValueError, match="source mismatch"):
            verify_replay([{**item, "source": {"file": "conf_0000.npz"}}])
    assert not legacy_replay()
    with replay_scope({"molecules": [item], "sampling_policy": POLICY}):
        assert not legacy_replay()
    with pytest.raises(ValueError, match="Unsupported"):
        with replay_scope({"molecules": [item], "sampling_policy": "unrecognized"}):
            pass


def test_revised_library_checks_every_ring_and_does_not_reuse_file_exclusions(tmp_path):
    names = NAMES + OUTER_NAMES
    meta = {"lipid_name": "DGDG", "parameter_family": "charmm36m-lipid", "atom_names": names}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    path = tmp_path / "conf_2198.npz"
    good = np.vstack([GAL, OPPOSITE_A * [1, 1, -1]])
    # Reflecting just the outer ring flips stereochemistry and must fail too.
    np.savez(path, coords=good, atom_names=names)
    with pytest.raises(ValueError, match="4C1"):
        prepare_selection(LibraryEntry(tmp_path, meta), [path])
    meta.update(lipid_name="MGDG", atom_names=NAMES)
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    np.savez(path, coords=GAL, atom_names=NAMES)
    selected = prepare_selection(LibraryEntry(tmp_path, meta), [path])
    assert not selected.replacements
    np.savez(path, coords=OPPOSITE_G, atom_names=NAMES)
    with pytest.raises(ValueError, match="4C1"):
        prepare_selection(LibraryEntry(tmp_path, meta), [path])
