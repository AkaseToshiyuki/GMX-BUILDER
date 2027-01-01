"""Independent signed-depth and rigid-geometry checks for both Step 4 implementations."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.geometry import membrane_pose
from gmxbuilder.io.pdb import PDBParser
from gmxbuilder.modules.martini3_bilayer import (
    CGEnvironmentModule,
    CGOrientationModule,
    CGSolvationModule,
    CGSystemCheckModule,
)
from gmxbuilder.modules.membrane.orient_module import OrientModule
from gmxbuilder.web import server
from tests.prerequisites import requires_martini_assets


def complex_system(cg):
    # Antiparallel spans, a water site, an interface exception, an unassigned
    # site and a separate ligand. Translate far away from the viewer origin.
    a = np.column_stack((np.linspace(-1.9, 1.9, 11), np.zeros(11), np.zeros(11)))
    coords = np.vstack(
        (a, a[::-1] + [0, 1, 0], [[2.3, 0, 1], [0, -1, 1], [0, 0, 1], [0.5, 0.5, 1]])
    )
    return System(
        structure=Structure(
            coordinates=coords + [5.0, -4.0, 8.0],
            box_vectors=np.eye(3) * 30,
            atom_names=["BB" if cg else "CA"] * 25 + ["C1"],
            resnames=["LEU"] * 25 + ["LIG"],
            resids=list(range(1, 12)) * 2 + [1, 2, 3, 4],
            chain_ids=["A"] * 11 + ["B"] * 11 + ["C"] * 3 + ["D"],
            elements=["C"] * 26,
        ),
        components=[
            Component("PROT", ComponentKind.PROTEIN, np.arange(25)),
            Component("LIG", ComponentKind.LIGAND, np.array([25])),
        ],
        metadata={"cg_environment": "bilayer", "cg_include_protein": True} if cg else {},
    )


def ranges():
    return [
        dict(chain=chain, start=start, end=end, role=role)
        for chain, start, end, role in [
            ("A", 1, 11, "up"),
            ("B", 1, 11, "down"),
            ("C", 1, 1, "upper"),
            ("C", 2, 2, "interface"),
        ]
    ]


@pytest.mark.parametrize("cg", [False, True])
def test_guided_preview_check_roundtrip(tmp_path, monkeypatch, cg):
    monkeypatch.setattr(server.task_manager, "root", tmp_path)
    system = complex_system(cg)
    source = system.coordinates.copy()
    url = "cg-orient-preview" if cg else "orient-preview"
    module = CGOrientationModule() if cg else OrientModule()
    with TestClient(server.app) as client:
        if cg:
            task = client.post("/api/tasks", json={"task_type": "martini3-bilayer"}).json()
        else:
            task = server.task_manager.create_task(filename="protein.pdb")
        root = tmp_path / task["task_id"]
        prior = root / "steps" / ("cg_mapping" if cg else "structure")
        system.save_checkpoint(prior)
        url = f"/api/{url}/{task['task_id']}"
        ref = client.post(url, json={"config": {"method": "tm_reference", "half_thickness": 1.4}})
        assert ref.status_code == 200, ref.text
        frame = ref.json()["frame"]
        assert len(frame["residues"]) == 25
        config = dict(
            method="tm_guided",
            half_thickness=1.4,
            tm_segments=ranges(),
            reference_id=frame["reference_id"],
        )
        with pytest.raises(ModuleConfigError, match="Optimize"):
            module.validate_config(config)
        response = client.post(url, json={"config": config})
        assert response.status_code == 200, response.text
        result = response.json()
        guide = result["frame"]["guide"]
        assert guide["buried"] == [24]
        assert not (root / "steps" / module.name).exists()
        np.testing.assert_array_equal(System.load_checkpoint(prior).coordinates, source)
    config["optimization_id"] = guide["optimization_id"]
    if cg:
        config.update(_task_dir=str(root), _step_dir=str(root / "steps" / module.name))
    checked = module.execute(System.load_checkpoint(prior), config).system
    xyz = checked.coordinates
    assert xyz[[0, 21], 2].max() <= -1.4 + 1e-9
    assert xyz[[10, 11, 22], 2].min() >= 1.4 - 1e-9
    np.testing.assert_allclose(pdist(source), pdist(xyz), atol=1e-10)
    # Distances alone would also admit a reflection.
    assert (
        np.linalg.det(np.linalg.lstsq(source - source.mean(0), xyz - xyz.mean(0), rcond=None)[0])
        > 0.999999
    )
    pdb = tmp_path / "preview.pdb"
    pdb.write_text(result["oriented_pdb"])
    np.testing.assert_allclose(PDBParser().parse(pdb).coordinates, xyz, atol=0.0001)
    with pytest.raises(ModuleConfigError, match="Optimize"):
        module.execute(system.copy(), dict(config, optimization_id="wrong"))
    changed = ranges()
    changed[0]["role"] = "span"
    with pytest.raises(ModuleConfigError, match="Optimize"):
        module.execute(system.copy(), dict(config, tm_segments=changed))
    with pytest.raises(ModuleConfigError, match="changed"):
        module.execute(system.copy(), dict(config, half_thickness=1.41))
    system.coordinates[-1, 0] += 0.1
    with pytest.raises(ModuleConfigError, match="changed"):
        module.execute(system.copy(), config)


@pytest.mark.parametrize(
    "error", ["gap", "duplicate", "missing", "overlap", "short", "incompatible"]
)
def test_guided_rejects_impossible_or_ambiguous_selection(error):
    s = complex_system(False)
    rows = ranges()
    if error == "gap":
        s.coordinates[4, 1] += 3
    elif error == "duplicate":
        s.structure.resids[1] = 1
    elif error == "missing":
        rows[0]["end"] = 42
    elif error == "short":
        rows[0]["start"] = 8
    elif error == "incompatible":
        rows[1]["role"] = "up"
    else:
        rows.append(dict(rows[0]))
    before = s.coordinates.copy()
    with pytest.raises(ModuleConfigError):
        membrane_pose.apply_guidance(
            s, dict(method="tm_guided", tm_segments=rows), 1.4, cg=False, preview=True
        )
    np.testing.assert_array_equal(before, s.coordinates)


@pytest.mark.parametrize("base", ["ppm", "hmoment", "com", "tmd", "pca", "martini"])
def test_zero_and_relative_adjustment_from_current_auto_pose(tmp_path, base):
    cg = base == "martini"
    s = complex_system(cg)
    module = CGOrientationModule() if cg else OrientModule()
    common = {"half_thickness": 1.4}
    if cg:
        common.update(_task_dir=str(tmp_path), _step_dir=str(tmp_path / "cg"))
    auto = module.execute(s.copy(), dict(common, method="ppm" if cg else base)).system
    config = dict(common, method="manual", reference_id=membrane_pose.reference_id(s, 1.4, cg))
    if not cg:
        config["base_method"] = base
    baseline = module.execute(s.copy(), config).system
    np.testing.assert_allclose(baseline.coordinates, auto.coordinates, atol=1e-10)
    config.update(z_offset=-0.51, tilt=19.33, phi=127.25)
    manual = module.execute(s.copy(), config).system
    phi = np.deg2rad(config["phi"])
    rotation = Rotation.from_rotvec(
        np.deg2rad(config["tilt"]) * np.array([-np.sin(phi), np.cos(phi), 0])
    )
    c = auto.coordinates.mean(0)
    expected = rotation.apply(auto.coordinates - c) + c + [0, 0, -0.51]
    np.testing.assert_allclose(manual.coordinates, expected, atol=1e-10)
    with pytest.raises(ModuleConfigError, match="changed"):
        module.execute(s.copy(), dict(config, reference_id="old"))


@requires_martini_assets
@pytest.mark.parametrize("dz", [-0.6, 0.6])
@pytest.mark.parametrize(
    "layers", [dict(padding_nm=2.0), dict(padding_lower_nm=1.5, padding_upper_nm=3.5)]
)
def test_coby_keeps_signed_z_after_check(tmp_path, dz, layers):
    n = 8
    xyz = np.column_stack([np.linspace(-1.3, 1.3, n), np.zeros(n), np.zeros(n)])
    itp = "[ moleculetype ]\nProt 1\n[ atoms ]\n" + "".join(
        f"{i} P2 {i} LEU BB {i} 0\n" for i in range(1, n + 1)
    )
    s = System(
        structure=Structure(
            coordinates=xyz,
            box_vectors=np.eye(3) * 12,
            atom_names=["BB"] * n,
            resnames=["LEU"] * n,
            resids=list(range(1, n + 1)),
            chain_ids=["A"] * n,
            elements=["C"] * n,
        ),
        components=[Component("Synthetic", ComponentKind.PROTEIN, np.arange(n))],
        metadata={
            "cg_environment": "bilayer",
            "cg_include_protein": True,
            "cg_mapping": {"molecule_types": ["Prot"]},
            "cg_topology_texts": {"probe.itp": itp},
        },
    )
    for module, config in [
        (CGOrientationModule(), dict(method="manual", z_offset=dz)),
        (CGEnvironmentModule(), dict(n_lipids_per_leaflet=64)),
        (CGSolvationModule(), layers),
        (CGSystemCheckModule(), dict(salt_molarity=0.15)),
    ]:
        s = module.execute(
            s, dict(config, _task_dir=str(tmp_path), _step_dir=str(tmp_path / module.name))
        ).system
        if module.name == "cg_orientation":
            checked = s.coordinates[:, 2].copy()
        else:
            z = (
                s.coordinates[np.array(s.structure.atom_names) == "BB", 2]
                - s.structure.box_vectors[2, 2] / 2
            )
            if module.name == "cg_environment":
                membrane = s.coordinates[
                    s.component_by_kind(ComponentKind.MEMBRANE)[0].atom_indices, 2
                ]
                dry_origin = s.structure.box_vectors[2, 2] / 2 - membrane.min()
            elif "padding_lower_nm" in layers:
                z += s.structure.box_vectors[2, 2] / 2 - (layers["padding_lower_nm"] + dry_origin)
            np.testing.assert_allclose(z, checked, atol=0.001)


def test_legacy_manual_config_does_not_apply_auto_offset_or_tilt(monkeypatch):
    from gmxbuilder.modules.membrane import orient

    s = complex_system(False)
    coords = s.coordinates.copy()
    # The previous release only took the normal from PPM, ignoring the
    # automatic depth and tilt. Use a +Z normal to make the reference exact.
    monkeypatch.setattr(
        orient,
        "_find_best_ppm_orientation",
        lambda *args, **kwargs: (np.array([0.0, 0.0, 1.0]), 7.0, np.zeros(3), 0.8, 0.0, 0.0),
    )
    config = dict(method="manual", z_offset=0.65, tilt=18.0, phi=90.0)
    expected = Rotation.from_euler("x", -18.0, degrees=True).apply(coords - coords.mean(0))
    expected += coords.mean(0) + [0, 0, 0.65]
    got = OrientModule().execute(s, config).system
    np.testing.assert_allclose(got.coordinates, expected, atol=1e-10)


def test_processed_number_keeps_deposited_insertion_code():
    system = complex_system(False)
    system.structure.source_info["residue_mapping"] = [
        {"chain": "A", "resid": 1, "author_resid": "122", "insertion_code": "B"}
    ]
    first = membrane_pose.landmarks(system, False)[0]
    assert first["number"] == 1 and first["source"] == "A:122B"


@pytest.mark.parametrize("cg", [False, True])
def test_depth_limits_use_tilted_protein_and_preserve_rigid_ligand(cg):
    from gmxbuilder.web.server_parts.orientation_preview import frame_data

    system = complex_system(cg)
    system.coordinates[0] = [-10, 2, 25]
    system.coordinates[-1] = [2, 4, 80]  # ligand affects pivot only
    frame = frame_data(system, "example", cg)
    center = system.coordinates.mean(axis=0)
    rotation = Rotation.from_euler("y", 35, degrees=True)
    all_xyz = rotation.apply(system.coordinates - center) + center
    hull = rotation.apply(np.asarray(frame["protein_vertices"]) - center) + center
    protein = all_xyz[:-1, 2]
    np.testing.assert_allclose([hull[:, 2].min(), hull[:, 2].max()], [protein.min(), protein.max()])
    dz = np.floor((-protein.max() - 1.52) * 100) / 100
    assert dz < -10
    moved = system.copy()
    membrane_pose.adjust_pose(moved, 35, 0, dz, 1.52)
    np.testing.assert_allclose(moved.coordinates, all_xyz + [0, 0, dz], atol=1e-10)
    with pytest.raises(ModuleConfigError, match="Z-offset"):
        membrane_pose.adjust_pose(system.copy(), 35, 0, dz - 0.01, 1.52)


@pytest.mark.parametrize("cg", [False, True])
def test_named_topology_enforces_chain_roles_and_reports_unmarked_crossings(cg):
    from gmxbuilder.geometry.membrane_topology import assess_topology

    s = complex_system(cg)
    rows = ranges()
    for r, role in zip(
        rows, ["cyto_to_extra", "extra_to_cyto", "extracellular", "interface"], strict=True
    ):
        r["role"] = role
    config = dict(method="tm_guided", tm_segments=rows)
    before = s.coordinates.copy()
    impossible = [*rows[:1], dict(rows[1], role="cyto_to_extra")]
    with pytest.raises(ModuleConfigError, match="No rigid pose"):
        membrane_pose.apply_guidance(
            s, dict(config, tm_segments=impossible), 1.4, cg=cg, preview=True
        )
    np.testing.assert_array_equal(s.coordinates, before)
    report = membrane_pose.apply_guidance(s, config, 1.4, cg=cg, preview=True)
    assert s.coordinates[[0, 21], 2].max() <= -1.4 + 1e-9
    assert s.coordinates[[10, 11, 22], 2].min() >= 1.4 - 1e-9
    top = assess_topology(s, 1.4, set(), cg=cg, guide=report)
    assert top["extra_crossings"] == 0
    assert top["chains"]["A"][0]["direction"] == "up"
    assert top["chains"]["B"][0]["direction"] == "down"
    assert top["chains"]["C"] == []
    assert any("opposite" in warning for warning in top["warnings"])
    missing = {"span_sites": list(range(11))}
    assert assess_topology(s, 1.4, set(), cg=cg, guide=missing)["extra_crossings"] == 1
    s.coordinates[15, 0] += 4
    assert assess_topology(s, 1.4, set(), cg=cg, guide=missing)["extra_crossings"] == 0


def test_charge_burial_uses_ionized_groups_instead_of_backbone():
    from gmxbuilder.geometry.membrane_topology import assess_topology

    names = ["CA", "NZ", "CA", "NZ", "CA", "OD1", "OD2", "CA", "OD1", "CA", "OD1", "OD2"]
    z = [1.1, 0.66, 0, 1.7, 0.1, 1.3, 1.1, 0, 0, 0, 0, 0]
    s = System(
        structure=Structure(
            coordinates=np.column_stack([np.zeros((len(z), 2)), z]),
            atom_names=names,
            box_vectors=np.eye(3) * 10,
            resnames=["LYS"] * 4 + ["ASP"] * 5 + ["ASPP"] * 3,
            resids=[1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5],
            chain_ids=["A"] * len(z),
            elements=["C"] * len(z),
        ),
        components=[Component("Protein", ComponentKind.PROTEIN, np.arange(len(z)))],
    )
    quality = assess_topology(s, 1.4, set())
    assert quality["charge_sites"] == 3
    assert quality["incomplete_charge_sites"] == 1
    assert [(r["number"], r["deep"]) for r in quality["charged"]] == [(1, True), (3, False)]
