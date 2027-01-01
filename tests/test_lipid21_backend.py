from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.geometry.rdkit_lipid import build_rdkit_lipid_geometry
from gmxbuilder.io.top import TopologyWriter
from gmxbuilder.modules.forcefield import compatibility
from gmxbuilder.modules.forcefield.lipid21_backend import (
    lipid21_capability,
    lipid21_lipids,
    load_lipid21_geometry,
)
from gmxbuilder.modules.forcefield.lipid_policy import (
    amber_lipid_backend,
    amber_lipid_backend_candidates,
)
from gmxbuilder.modules.membrane.equilibrated_library import lipid_parameter_family
from gmxbuilder.modules.membrane.lipid_orientation import infer_lipid_orientation


def test_exact_lipid21_inventory_and_nonester_exclusion():
    assert len(lipid21_lipids()) == 39
    assert lipid21_capability("POPC")[0]
    assert lipid21_capability("CHOL")[0]
    assert not lipid21_capability("PPCPL")[0]


def test_amber_backend_priority_and_coherent_fallback(
    monkeypatch, unpopulated_default_lipid_library
):
    monkeypatch.setattr("gmxbuilder.modules.forcefield.gaff_backend.gaff_available", lambda: True)
    assert amber_lipid_backend(["DPPC"])[0] == "lipid21"
    assert amber_lipid_backend(["DPPC", "CHOL"])[0] == "lipid21"
    backend, reason = amber_lipid_backend(["DPPC", "DPPE"])
    assert backend == "lipid21"
    assert "exact Amber Lipid21" in reason
    assert amber_lipid_backend(["DPPC", "CER16"])[0] == "amber-mixed"


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [(None, None), ({}, None), ({"v4_protocol": {"revision": 4}}, "amber-mixed")],
    ids=["missing", "legacy", "admitted"],
)
def test_amber_gm1_fallback_requires_v4(
    metadata, expected, monkeypatch, unpopulated_default_lipid_library
):
    library = unpopulated_default_lipid_library
    monkeypatch.setattr("gmxbuilder.modules.forcefield.gaff_backend.gaff_available", lambda: True)

    def inspect(name, force_field, lipid_ff):
        if (name, force_field, lipid_ff) == ("GM1", "amber14sb", "gaff2") and metadata is not None:
            return SimpleNamespace(metadata=metadata)
        return None

    monkeypatch.setattr(library, "inspect", inspect)
    assert amber_lipid_backend(["DPPC", "GM1"])[0] == expected


def test_amber_candidates_include_exact_and_gaff_backends():
    assert amber_lipid_backend_candidates(["DPPC", "CHOL"]) == ("lipid21",)


def test_exact_lipid21_membrane_can_explicitly_switch_to_gaff2(monkeypatch):
    monkeypatch.setattr(compatibility, "gaff_available", lambda: True)
    system = System(
        Structure(
            coordinates=np.empty((0, 3)),
            box_vectors=np.eye(3),
        )
    )

    report = compatibility.compatibility_report(
        system,
        "amber14sb",
        ["DPPC"],
    )
    enabled = {option["value"] for option in report["lipid_options"] if option["enabled"]}

    assert enabled == {"lipid21", "gaff2"}


def test_lipid21_geometry_is_unique_and_amphiphilic():
    for name in lipid21_lipids():
        assert lipid21_capability(name)[0]
        coordinates, atom_names = load_lipid21_geometry(name)
        assert coordinates.shape == (len(atom_names), 3)
        assert len(atom_names) == len(set(atom_names))
        assert infer_lipid_orientation(coordinates, atom_names).separation >= 0.15


def test_geometry_dispatches_to_exact_lipid21():
    expected, expected_names = load_lipid21_geometry("POPC")
    coordinates, atom_names = build_rdkit_lipid_geometry(
        "POPC", "unused", force_field="amber14sb", lipid_ff="lipid21"
    )
    assert atom_names == expected_names
    assert coordinates.shape == expected.shape


def test_lipid21_topology_writer_preserves_coordinate_order(tmp_path: Path):
    coordinates, atom_names = load_lipid21_geometry("POPC")
    structure = Structure(
        coordinates=coordinates,
        box_vectors=np.eye(3) * 8.0,
        atom_names=atom_names,
        resnames=["POPC"] * len(atom_names),
        resids=[1] * len(atom_names),
        elements=[next(char for char in name if char.isalpha()) for name in atom_names],
    )
    topology = tmp_path / "topol.top"
    TopologyWriter(
        "amber14sb",
        {"protein": "amber14sb", "lipid_ff": "lipid21", "water_model": "tip3p"},
    ).write_top(structure, topology)
    assert '#include "lipid21_atomtypes.itp"' in topology.read_text()
    lipid_itp = (tmp_path / "POPC.itp").read_text()
    assert "Explicit [pairs] preserve Lipid21-specific 1-4 scaling" in lipid_itp
    assert "#ifdef POSRES" in lipid_itp
    assert "POSRES_FC_LIPID" in lipid_itp


def test_lipid21_uses_separate_strict_library_namespace():
    assert lipid_parameter_family("amber14sb", "lipid21") == "amber-lipid21"
    assert lipid_parameter_family("amber14sb", "gaff2") == "amber-gaff2"
