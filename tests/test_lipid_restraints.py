"""Signed reference terms and molecule-specific exclusions in simulation exports."""

from pathlib import Path

import numpy as np
import pytest

from gmxbuilder.modules.forcefield.lipid_policy import lipid_rtp_template
from gmxbuilder.modules.membrane import parameter_provenance
from gmxbuilder.modules.membrane.lipid_orientation import atom_element
from gmxbuilder.modules.membrane.lipid_restraints import lipid_restraints
from tests.prerequisites import requires_forcefield


def test_sampling_writer_compatibility_is_byte_pinned(tmp_path):
    current = Path(parameter_provenance.__file__).parents[2] / "io/top.py"
    historical = "5ce9933396e00dd8a5c38fe462c42f190a3980db9034a52cdfd6e344e4a0dbea"
    assert parameter_provenance._implementation_hash(current, "io/top.py") == historical
    changed = tmp_path / "writer.py"
    changed.write_bytes(current.read_bytes() + b"\n")
    assert parameter_provenance._implementation_hash(changed, "io/top.py") != historical
    assert parameter_provenance._implementation_hash(current, "io/other.py") != historical


@requires_forcefield("charmm36m")
@pytest.mark.parametrize(
    "name,count,quartet,target",
    [
        ("ERG", 1, ("C20", "C22", "C23", "C24"), 180.0),
        ("STIG", 1, ("C20", "C22", "C23", "C24"), 180.0),
        ("CHOL", 0, None, None),
        ("PSM", 3, ("C3S", "C1S", "C2S", "NF"), 120.0),
        ("TMCL", 2, ("C11", "C13", "C12", "O12"), -120.0),
        ("MGDG", 13, ("O5G", "C1G", "C2G", "C3G"), 60.0),
        ("DGDG", 19, ("O5A", "C1A", "C2A", "C3A"), 60.0),
        ("GM1", 33, ("O6A", "C2A", "C3A", "C4A"), -60.0),
        ("POP3", 8, ("C11", "C12", "C13", "C14"), 60.0),
    ],
)
def test_charmm_gui_reference_restraints(name, count, quartet, target):
    _, rtp = lipid_rtp_template(name, "charmm36m")
    names = [a[0] for a in reversed(rtp["atoms"])]
    bonds = [(names.index(a), names.index(b)) for a, b in rtp["bonds"]]
    rows = lipid_restraints(
        name, names, tuple(map(atom_element, names)), bonds, np.zeros((len(names), 3))
    )
    assert len(rows) == count
    if quartet:
        found = [(tuple(names[i - 1] for i in q), angle) for q, angle, _ in rows]
        assert (quartet, target) in found or (quartet[::-1], target) in found


def test_lipid21_popc_uses_its_own_atom_map():
    from gmxbuilder.geometry.molecular_identity import itp_graph
    from gmxbuilder.modules.forcefield.lipid21_backend import (
        lipid21_itp_path,
        load_lipid21_geometry,
    )

    xyz, _ = load_lipid21_geometry("POPC")
    names, elements, bonds = itp_graph(lipid21_itp_path("POPC"))
    rows = lipid_restraints("POPC", names, elements, bonds, xyz)
    assert [(tuple(names[i - 1] for i in q), target) for q, target, _ in rows] == [
        (("C3", "C1", "C2", "O21"), -120.0),
        (("C8Y", "C9Y", "C10Y", "C11Y"), 0.0),
    ]
