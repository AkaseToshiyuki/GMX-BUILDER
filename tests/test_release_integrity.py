"""Cross-stage admission and geometry counterexamples. No dynamics."""

import subprocess
from itertools import permutations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.modules.coarse_grained.common import verify_martini_topology
from gmxbuilder.modules.ions.add_ions import IonBuilder, _WaterSite


@pytest.mark.parametrize("factor", [40, 143, 180, 255, 398])
def test_mixed_salt_matches_brute_force(factor):
    target = {"CA": 0.01 * factor, "CL": 0.001 * factor, "BR": 0.019 * factor}
    keys = sorted(target)
    candidates = (x for x in product(range(13), repeat=3) if x[0] + x[2] == 2 * x[1])
    expected = min(
        candidates,
        key=lambda x: (sum((n - target[k]) ** 2 for n, k in zip(x, keys, strict=True)), x),
    )
    for order in permutations(["CL", "BR"]):
        counts = {k: round(target[k]) for k in ["CA", *order]}
        IonBuilder._balance_rounded_salt(counts, ["CA"], list(order), target)
        assert tuple(counts[k] for k in keys) == expected


@pytest.mark.parametrize("seed", range(6))
def test_periodic_grid_matches_exhaustive_selection(seed):
    box = np.array([0.65, 3.0, 5.0])
    points = np.random.default_rng(seed).random((300, 3)) * box
    points[:3] = [[0.0, 0.0, 0.0], [0.0, 0.35, 0.0], [0.64, 0.0, 0.0]]
    sites = [_WaterSite(i, (i,), x) for i, x in enumerate(points)]
    system = SimpleNamespace(structure=SimpleNamespace(dimensions=lambda: box))
    rng = np.random.default_rng(seed)
    chosen = []
    for total in [25, 50]:
        for i in rng.permutation(len(points)):
            d = np.abs(points[chosen] - points[i])
            if (np.linalg.norm(np.minimum(d, box - d), axis=1) >= 0.35).all():
                chosen.append(i)
            if len(chosen) == total:
                break
    observed = IonBuilder()._select_sites(
        system, sites, {"NA": 25, "CL": 25}, "random", np.random.default_rng(seed), 0.35
    )
    assert [s.oxygen_index for s in observed] == chosen
    with pytest.raises(ModuleConfigError, match="Could not place"):
        IonBuilder()._select_sites(system, sites[:3], {"NA": 3}, "random", rng, 0.35)


@pytest.mark.parametrize(
    "height,expected",
    [(0.025, True), (-0.025, False), (0.0001, False), (0.0, False), (0.005, False)],
)
def test_chair_phase_and_amplitude(height, expected):
    from gmxbuilder.geometry.inositol import matches_headgroup

    angle = np.arange(6) * np.pi / 3
    r = np.sqrt(0.154**2 - 4 * height**2)
    ring = np.column_stack((r * np.cos(angle), r * np.sin(angle), -height * (-1.0) ** np.arange(6)))
    oxygens = ring + np.column_stack((np.zeros((6, 2)), np.array([1, 1, 1, -1, 1, -1]) * 0.142))
    xyz = np.vstack([ring, oxygens])[:, [1, 2, 0]] + 2.0
    perm = np.random.default_rng(4).permutation(12)
    indices = np.argsort(perm)
    assert matches_headgroup(xyz[perm], (indices[:6], indices[6:]), chair=True) == expected


@pytest.mark.parametrize(
    "field,water,bead",
    [
        ("0", 1, "BB"),
        ("bad", 1, "BB"),
        ("NaN", 1, "BB"),
        ("inf", 1, "BB"),
        ("0", 100, "BB"),
        ("0", 1, "SC1"),
        ("1", 1, "BB"),
    ],
)
def test_martini_order_and_charge(field, water, bead, monkeypatch):
    from gmxbuilder.modules.coarse_grained import common

    monkeypatch.setattr(common, "lipid_viewer_topologies", lambda: {})
    itp = f"[ moleculetype ]\nProtein 1\n[ atoms ]\n1 P2 1 ALA BB 1 {field} 72.0\n"
    structure = SimpleNamespace(num_atoms=2, resnames=["ALA", "W"], atom_names=[bead, "W"])
    s = SimpleNamespace(structure=structure, metadata={"cg_topology_texts": {"Protein.itp": itp}})
    text = f"[ molecules ]\nProtein 1\nW {water}\n"
    if (field, water, bead) == ("0", 1, "BB"):
        assert verify_martini_topology(s, text) == 0
    else:
        with pytest.raises(ModuleConfigError):
            verify_martini_topology(s, text)


@pytest.mark.parametrize(
    "reason,force,finished,ok",
    [
        ("converged to Fmax < 1000", "9.9e2", True, True),
        ("converged to Fmax < 1000", "NaN", True, False),
        ("converged to Fmax < 1000", "1000", True, False),
        ("did not converge to Fmax < 1000", "25000", True, False),
        ("converged to machine precision", "10", True, False),
        ("converged to Fmax < 1000", "10", False, False),
    ],
)
def test_em_log_required_for_finish_resume_and_extension(tmp_path, reason, force, finished, ok):
    launchers = Path(__file__).parents[1] / "src/gmxbuilder/data/launchers"
    (tmp_path / "mdp").mkdir()
    (tmp_path / "mdp/mini.mdp").write_text("emtol = 1000 ; kJ/mol/nm\n")
    log = f"Steepest Descents {reason} in 30 steps\nMaximum force = {force}\n"
    (tmp_path / "mini.log").write_text(log + ("Finished mdrun\n" if finished else ""))
    (tmp_path / "mini.tpr").touch()
    (tmp_path / "mini.gro").write_text("final")
    for action in ["finish_stage mini", "stage_finished mini", "work_complete . 0 1"]:
        path = tmp_path / "mini.done"
        if not action.startswith("finish"):
            path.touch()
        proc = subprocess.run(
            [
                "bash",
                "-c",
                """
set -eu
root=$PWD
source "$1/extensions.bash"
source "$1/monitor.bash"
state_event() { :; }
die() { exit 2; }
stages=(mini)
"""
                + action,
                "test",
                str(launchers),
            ],
            cwd=tmp_path,
        )
        assert (proc.returncode == 0) == ok
        if action.startswith("finish"):
            assert path.exists() == ok


def test_grompp_solvent_export_rejects_typo(tmp_path):
    from gmxbuilder.modules.export.exporter import ExportModule
    from gmxbuilder.modules.forcefield.assign import ForceFieldAssigner
    from gmxbuilder.modules.modifications.processor import StructureProcessor
    from gmxbuilder.modules.solvation.solvate import SolvationBuilder
    from tests.prerequisites import forcefield_parameters_available
    from tests.test_gromacs_smoke import _find_gmx, _two_residue_system

    _find_gmx()
    if not forcefield_parameters_available("amber14sb"):
        pytest.skip("Amber14SB is installed separately")
    system = _two_residue_system("amber14sb")
    system.metadata["water_model"] = "tip3p"
    for cls, params in [
        (StructureProcessor, {"skip_protonation": True}),
        (SolvationBuilder, {}),
        (IonBuilder, {}),
        (ForceFieldAssigner, {}),
    ]:
        system = cls().run(system, params).system
    with pytest.raises(ModuleConfigError, match="nstlisst"):
        ExportModule().execute(
            system,
            {
                "output_dir": str(tmp_path),
                "simparams": {"minimization": {"mdp_overrides": {"nstlisst": "10"}}},
            },
        )
    assert not list(tmp_path.glob("*.zip"))
