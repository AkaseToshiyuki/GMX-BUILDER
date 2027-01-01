"""Construction-only regressions for state, pose, provenance and special LJ terms."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError, TopologyError
from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.io.top import TopologyWriter
from gmxbuilder.modules.forcefield import gaff_backend as ga
from gmxbuilder.modules.forcefield.cgenff_import import _special_pairs, prepare_cgenff_molecule
from gmxbuilder.modules.forcefield.gaff_state import prepare_state, toolchain
from gmxbuilder.modules.forcefield.ligand_geometry import external_pose, topology_bonds
from gmxbuilder.modules.forcefield.selector import ForceFieldSelector
from gmxbuilder.web import server
from tests.prerequisites import requires_forcefield, requires_gaff_runtime
from tests.test_cgenff_import import MOL2, STREAM
from tests.test_ligand_identity import ethanol_mol2, task


def ligand(smiles, *, second=None):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=228) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)
    pos = mol.GetConformer().GetPositions() / 10
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    names = [f"{a}{i + 1}" for i, a in enumerate(elements)]
    copies = 1
    if second:
        if second == "mirror":
            other = pos * [-1, 1, 1]
        else:
            conf = mol.GetConformer()
            angle = rdMolTransforms.GetDihedralDeg(conf, 0, 1, 3, 4)
            rdMolTransforms.SetDihedralDeg(conf, 0, 1, 3, 4, angle + 180)
            other = conf.GetPositions() / 10
        pos = np.concatenate([pos, other + 2])
        copies = 2
    return Structure(
        coordinates=pos + 1,
        box_vectors=np.eye(3) * 6,
        atom_names=names * copies,
        resnames=["LIG"] * len(pos),
        elements=elements * copies,
        resids=[i + 1 for i in range(copies) for _ in elements],
        chain_ids=["A"] * len(pos),
    )


@requires_gaff_runtime
@pytest.mark.parametrize(
    "smiles,mapped,formula",
    [
        ("c1c[nH]cn1", "[cH:1]1[cH:2][nH:3][cH:4][n:5]1", "C3H4N2"),
        ("C[N+](C)(C)C", "C[N+](C)(C)C", "C4H12N+"),
    ],
)
def test_perception_failures_require_clarification_before_fitting(
    smiles, mapped, formula, monkeypatch, tmp_path
):
    st = ligand(smiles)
    indices = list(range(st.num_atoms))
    monkeypatch.setenv("GMXBUILDER_GAFF_CACHE", str(tmp_path))
    original = ga._run_external

    def run(command, **kw):
        assert not command[0].endswith("/acpype")
        res = original(command, **kw)
        # Do not require any particular tool version to misperceive this molecule.
        res.stderr += "\n*** Open Babel Warning: Failed to kekulize aromatic bonds"
        return res

    monkeypatch.setattr(ga, "_run_external", run)
    with pytest.raises(ModuleConfigError, match="uncertain"):
        ga.estimate_gaff_net_charge("LIG", st, indices, 7)
    with pytest.raises(ModuleConfigError, match="uncertain"):
        ga.prepare_gaff_molecule("LIG", st, indices, 0)
    monkeypatch.setattr(ga, "_run_external", original)
    result = prepare_state("LIG", st, indices, 7, smiles=mapped)
    assert result.formula == formula
    if "nH" in mapped:
        assert sorted(i for i, j in result.bonds if j >= 5) == [0, 1, 2, 3]


@requires_gaff_runtime
@pytest.mark.parametrize("second", ["mirror", "twist"])
def test_same_name_copies_require_mapped_stereo_and_generate_own_hydrogens(
    second, tmp_path, monkeypatch
):
    monkeypatch.setenv("GMXBUILDER_GAFF_CACHE", str(tmp_path))
    monkeypatch.setenv("GMXBUILDER_GAFF_CHARGE_METHOD", "gas")
    structure = ligand("C[C@H]([NH3+])Cc1ccccc1", second=second)
    source = System(
        structure, components=[Component("UNKNOWN", ComponentKind.UNKNOWN, np.arange(20))]
    )
    if second == "mirror":
        with pytest.raises(ModuleConfigError, match="stereochemistry"):
            ForceFieldSelector._parameterize_gaff2_ligands(source, {"LIG": 1}, 7)
        return
    expected = structure.coordinates.copy()
    out, params = ForceFieldSelector._parameterize_gaff2_ligands(source, {"LIG": 1}, 7)
    from pathlib import Path

    path = Path(params["LIG"]["itp_path"])
    for k, xyz in enumerate(out.coordinates.reshape((2, 24, 3))):
        np.testing.assert_array_equal(xyz[:10], expected[k * 10 : (k + 1) * 10])
        lengths = [10 * np.linalg.norm(xyz[i] - xyz[j]) for i, j in topology_bonds(path) if j >= 10]
        assert len(lengths) == 14 and min(lengths) > 0.9 and max(lengths) < 1.2
    assert ga.gaff_molecule_is_cached("LIG", structure, list(range(10)), 1)
    path.write_text(path.read_text() + "\n; altered\n")
    assert not ga.gaff_molecule_is_cached("LIG", structure, list(range(10)), 1)


def test_tool_fingerprint_changes_with_data(tmp_path):
    data = tmp_path / "dat/leap/parm/gaff2.dat"
    data.parent.mkdir(parents=True)
    data.write_text("v1")
    first = toolchain(tmp_path)
    data.write_text("v2")
    assert first != toolchain(tmp_path)


def test_terminal_hydrogens_follow_local_frame(tmp_path):
    path = tmp_path / "lig.itp"
    path.write_text("[ bonds ]\n1 2 1\n2 3 1\n3 4 1\n4 5 1 0.1 100\n")
    tpl = SimpleNamespace(
        name="LIG",
        itp_path=path,
        elements=["C"] * 4 + ["H"],
        coordinates=np.array(
            [[0, 0, 0], [0.15, 0, 0], [0.15, 0.15, 0], [0.30, 0.15, 0], [0.30, 0.15, 0.10]]
        ),
    )
    xyz = tpl.coordinates[:4].copy()
    xyz[3] = [0.15, 0.15, 0.15]
    placed = external_pose(tpl, list(range(4)), xyz)
    np.testing.assert_array_equal(placed[:4], xyz)
    np.testing.assert_allclose(placed[4], [0.05, 0.15, 0.15], atol=1e-9)
    assert tpl.coordinates[4, 0] == 0.30


def test_no_export_of_detached_hydrogen_in_old_checkpoint(tmp_path):
    from tests.test_external_ligand_order import _itp, _ligand_structure

    st = _ligand_structure()
    st.coordinates[6, 2] += 0.3
    with pytest.raises(TopologyError, match="X-H"):
        TopologyWriter._validate_external_ligand_order(
            st, "LIG", "MOL_LIG", _itp(tmp_path), check_geometry=True
        )


def test_special_lj14_terms_and_explicit_nbfix():
    atoms = [("C1", "T", 0), ("C2", "X", 0), ("C3", "X", 0), ("C4", "T", 0)]

    def pair(e, *, fixed=False):
        key = ("T", "T")
        return _special_pairs(
            [(1, 4)],
            atoms,
            {"T": (-0.11, 2)},
            {"T": (-e, 1.9)},
            {key: (-0.22, 4)} if fixed else {},
            {key: (-0.07, 3.6)} if fixed else {},
            set(),
        )[0].split()

    for eps in (0.02, 0.09):
        vals = pair(eps)
        assert float(vals[3]) * 2 ** (1 / 6) == pytest.approx(0.38)
        assert float(vals[4]) == pytest.approx(eps * 4.184)
    vals = pair(0.02, fixed=True)
    assert float(vals[3]) * 2 ** (1 / 6) == pytest.approx(0.36)
    assert float(vals[4]) == pytest.approx(0.07 * 4.184)
    with pytest.raises(ModuleConfigError, match="bundled"):
        _special_pairs([(1, 4)], atoms, {}, {"T": (-0.02, 1.9)}, {}, {}, {"T"})


@requires_forcefield("charmm36m")
def test_malformed_extended_lj14_is_not_ignored(tmp_path):
    path = tmp_path / "input.mol2"
    path.write_text(MOL2)
    stream = tmp_path / "input.str"
    stream.write_text(STREAM.replace("2.0000", "2.0000 0.0 -0.06"))
    with pytest.raises(ModuleConfigError, match="1-4"):
        prepare_cgenff_molecule("LIG", path, stream, "charmm36m", tmp_path)


@requires_gaff_runtime
def test_gaff2_uses_only_task_scoped_mol2_and_validated_smiles(tmp_path, monkeypatch):
    tid = task(tmp_path, monkeypatch)
    url = f"/api/ligand-charge-suggestions/{tid}"
    with TestClient(server.app) as client:
        assert (
            client.post(url, json={"charmm_compat_mol2": {"LIG": "/tmp/input"}}).status_code == 400
        )
        r = client.post(
            f"/api/ligand-chemistry-upload/{tid}",
            data={"ligand_name": "LIG"},
            files={"mol2_file": ("ligand.mol2", ethanol_mol2())},
        )
        assert r.status_code == 200
        config = {"charmm_compat_mol2": {"LIG": {"uploaded": True, "sha256": r.json()["sha256"]}}}
        result = client.post(url, json=config).json()["suggestions"]["LIG"]
        assert result["method"] == "user_mol2" and result["formula"] == "C2H6O"
        result = client.post(url, json={"charmm_compat_smiles": {"LIG": "CC[O-]"}}).json()
        assert result["suggestions"]["LIG"]["net_charge"] == -1
        assert (
            client.post(url, json={"charmm_compat_smiles": {"LIG": ""}}).json()["suggestions"][
                "LIG"
            ]["status"]
            == "needs_input"
        )
