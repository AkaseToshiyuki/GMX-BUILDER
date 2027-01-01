"""A transient gap is diagnostic; chemically invalid stage outputs cannot advance."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gmxbuilder.modules.membrane import lipid_equilibration as equil
from gmxbuilder.modules.membrane.stage_evidence import record_stage_geometry


def test_open_nvt_gap_is_recorded_without_waiving_or_rejecting_admission(tmp_path, monkeypatch):
    from gmxbuilder.modules.membrane import leaflet_identity, v4_trajectory

    (tmp_path / "nvt.gro").write_text("coordinate evidence")
    structure = SimpleNamespace(coordinates=np.zeros((1, 3)), box_vectors=np.eye(3))
    monkeypatch.setattr(equil, "_validated_stage_geometry", lambda *a: (structure, [[0]], {}))
    monkeypatch.setattr(equil.GROReader, "read", lambda *a: structure)
    monkeypatch.setattr(leaflet_identity, "initial_leaflets", lambda *a: [([0], True)])
    monkeypatch.setattr(
        v4_trajectory,
        "TrajectorySampler",
        lambda *a: SimpleNamespace(
            groups=[{"indices": [[0]]}],
            metrics=lambda *a, **kw: ({}, False, {"core_gap_nm": 2.0}),
        ),
    )
    result = record_stage_geometry(
        tmp_path,
        {"force_field": "charmm36", "lipid_ff": "charmm36"},
        {"sha256": "protocol"},
        "nvt",
        "nvt.gro",
    )
    assert result["chemical_identity_passed"]
    assert not result["geometry_passed"]
    assert not result["is_library_admission"]
    assert result["disposition"] == "stage_diagnostic"
    assert json.loads((tmp_path / "stage-geometry.jsonl").read_text()) == result


def test_bad_nvt_identity_preserves_reason_and_blocks_npt(tmp_path, monkeypatch):
    from gmxbuilder.modules.membrane import grompp_policy

    record = {
        "lipid_name": "POPC",
        "force_field": "charmm36",
        "lipid_ff": "charmm36",
        "replica_seed": 1,
    }
    for name in ["em.gro", "nvt.gro", "ionized.gro"]:
        (tmp_path / name).write_text("retained")
    builder = equil.LipidEquilibrationBuilder.__new__(equil.LipidEquilibrationBuilder)
    builder.gmx = "gmx"
    builder.v4_protocol = {"sha256": "protocol"}
    monkeypatch.setattr(equil, "validate_prepared_work", lambda *a: record)
    monkeypatch.setattr(builder, "_entry_context", lambda *a, **kw: None)
    monkeypatch.setattr(grompp_policy, "ensure_dynamics_policy", lambda *a: None)
    calls = []
    monkeypatch.setattr(builder, "_mdrun", lambda stage, *a, **kw: calls.append(stage) or stage)
    monkeypatch.setattr(builder, "_run", lambda *a, **kw: pytest.fail("NPT must not start"))
    import gmxbuilder.modules.membrane.stage_evidence as module

    real = module.record_stage_geometry

    def stage(*args):
        if args[3] == "em":
            return {}
        return real(*args)

    monkeypatch.setattr(module, "record_stage_geometry", stage)

    def invalid(*args):
        raise ValueError("Host stereochemistry mismatch")

    monkeypatch.setattr(equil, "_validated_stage_geometry", invalid)
    with pytest.raises(ValueError, match="Host stereochemistry mismatch"):
        builder._run_prepared_once(tmp_path, retain_work=tmp_path)
    assert calls == ["nvt"]
    evidence = json.loads((tmp_path / "stage-geometry.jsonl").read_text())
    assert evidence["disposition"] == "invalid_state"
    assert not evidence["chemical_identity_passed"]
    assert (tmp_path / "nvt.gro").read_text() == "retained"
