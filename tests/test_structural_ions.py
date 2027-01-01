"""Original ion identities must survive filtering and remain distinct from added salt."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gmxbuilder.core.component import Component
from gmxbuilder.core.enums import ComponentKind
from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.core.system import System
from gmxbuilder.io.input_document import canonical_path, read_input
from gmxbuilder.modules.export.structural_ions import apply_ion_restraints, selected_atoms
from gmxbuilder.modules.ions.structural import input_ions
from gmxbuilder.web import server
from gmxbuilder.web.task_manager import TaskManager

PDB = """ATOM      1  OD1 ASP A  79       0.000   0.000   0.000  1.00  0.00           O
HETATM    2 NA    NA C   1       2.270   0.000   0.000  1.00  0.00          NA
HETATM    3 NA    NA C   2       8.000   0.000   0.000  1.00  0.00          NA
HETATM    4 CL    CL H   1       2.900   0.000   0.000  1.00  0.00          CL
END
"""


def test_web_ion_selection_and_resume(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(server, "_schedule_propka_precompute", lambda *args: None)
    with TestClient(server.app) as client:
        response = client.post(
            "/api/upload-pdb",
            files={"file": ("ions.pdb", PDB, "chemical/x-pdb")},
            data={"task_type": "solvator"},
        )
        assert response.status_code == 200, response.text
        uploaded = response.json()
        tid = uploaded["task_id"]
        sites = {
            site["label"]: site for m in uploaded["small_molecules"] for site in m["ion_sites"]
        }
        assert sites["C NA 1"]["contacts"] == [{"atom": "A ASP 79 OD1", "distance_A": 2.27}]
        assert not sites["C NA 2"]["contacts"]
        first = sites["C NA 1"]["id"]
        second = sites["C NA 2"]["id"]
        assert first != second
        url = f"/api/filter-pdb/{tid}"
        response = client.post(url, json={"exclude_ion_ids": [second]})
        assert response.status_code == 200, response.text
        selection = canonical_path(manager.get_task_dir(tid) / "filtered.pdb")
        ids = [k for _, k in input_ions(read_input(selection))]
        assert ids == [first, sites["H CL 1"]["id"]]
        manager.update_state(tid, {"ion_restraints": [first]})
        # Older upload summaries only contain grouped molecule names.
        old = manager.get_state(tid)["structure_summary"]
        old["chain_identity_version"] = 4
        for molecule in old["small_molecules"]:
            molecule.pop("ion_sites", None)
        manager.update_state(tid, {"structure_summary": old})
        resumed = client.get(f"/api/task/{tid}/resume").json()
        assert resumed["input_selection"]["exclude_ion_ids"] == [second]
        assert resumed["ion_restraints"] == [first]
        assert resumed["input_selection_summary"]["small_molecules"] == uploaded["small_molecules"]
        for invalid in [[second, second], ["0" * 64], "NA"]:
            assert client.post(url, json={"exclude_ion_ids": invalid}).status_code == 400
        assert [k for _, k in input_ions(read_input(selection))] == ids
        assert client.post(url, json={"exclude_ion_ids": []}).status_code == 200
        assert len(list(input_ions(read_input(selection)))) == 3
        assert not manager.get_state(tid)["ion_restraints"]


def test_stage_specific_ion_restraints_exclude_bulk_salt(tmp_path):
    pdb = tmp_path / "ions.pdb"
    pdb.write_text(PDB)
    structure = read_input(pdb)
    first, second, chloride = [uid for _, uid in input_ions(structure)]
    system = System(
        structure,
        components=[
            Component("IONS", ComponentKind.IONS, np.array([1, 2])),
            Component("IONS_ADDED", ComponentKind.IONS, np.array([3])),
        ],
    )
    with pytest.raises(ModuleConfigError, match="missing"):
        selected_atoms(system, [chloride])
    top = tmp_path / "topol.top"
    top.write_text(
        '#include "forcefield/ions.itp"\n[ system ]\nIon test\n'
        "[ molecules ]\nProtein 1\nNA 2\nCL 1\n"
    )
    ff = tmp_path / "forcefield"
    ff.mkdir()
    (ff / "ions.itp").write_text("[ moleculetype ]\nNA 3\n[ atoms ]\n1 SOD 1 NA NA 1 1.0 22.99\n")
    stages = [
        tmp_path / (key + ".mdp")
        for key in ("mini", "equili_1", "equili_3", "equili_4", "production_1")
    ]
    for path in stages:
        path.write_text("define = -DPOSRES ; comment\n")
    with pytest.raises(ModuleConfigError, match="two"):
        apply_ion_restraints(system, [second], top, stages[:2])
    result = apply_ion_restraints(system, [second], top, stages)
    assert result["force_kJ_mol_nm2"] == {"equili_1": 1000, "equili_3": 500, "equili_4": 0}
    assert "NA 1\nGBI_NA 1\n#else\nNA 2" in top.read_text()
    assert "1 SOD 1 NA NA 1 1.0 22.99" in top.read_text()
    assert "-DPOSRES -DGMXB_INPUT_ION_FC=1000 ; comment" in stages[1].read_text()
    for i in (0, 3, 4):
        assert "GMXB_INPUT_ION_FC" not in stages[i].read_text()
    assert selected_atoms(system, [first]) == {1: first}
