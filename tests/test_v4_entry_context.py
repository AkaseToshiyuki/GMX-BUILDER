"""Historical budget compatibility must reach analysis without changing its protocol."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from gmxbuilder.modules.membrane import lipid_equilibration as equil
from gmxbuilder.modules.membrane.v4_protocol import resolve_protocol


def signed(protocol):
    payload = {key: value for key, value in protocol.items() if key != "sha256"}
    return {
        **payload,
        "sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def builder_for(protocol, tmp_path, monkeypatch):
    builder = object.__new__(equil.LipidEquilibrationBuilder)
    builder.v4_protocol = protocol
    builder.library = SimpleNamespace(entry_dir=lambda *args, **kwargs: tmp_path / "POP2")
    # Protocol validation does not depend on an installed force-field cache.
    monkeypatch.setattr(
        equil, "_simulation_lipid_resname_map", lambda names, *args: {name: name for name in names}
    )
    return builder


@pytest.mark.parametrize("maximum_ns", [200.0, 300.0])
def test_pop2_analysis_context_accepts_reviewed_budget_and_keeps_execution_identity(
    tmp_path, monkeypatch, maximum_ns
):
    protocol = resolve_protocol("POP2", "charmm36-lipid")
    protocol["construction_policy"]["maximum_npt_ns"] = maximum_ns
    protocol = signed(protocol)
    original = copy.deepcopy(protocol)
    builder = builder_for(protocol, tmp_path, monkeypatch)
    context = builder._entry_context("POP2", "charmm36", "charmm36", replica_seed=137)
    assert builder.v4_protocol == original
    assert context.name == "POP2" and context.host_lipid.name == "POPC"
    assert context.membrane_config == {
        "lipid_composition": {
            side: [{"name": "POPC", "ratio": 90}, {"name": "POP2", "ratio": 10}]
            for side in ("upper", "lower")
        },
        "n_lipids_per_leaflet": 200,
        "seed": 137,
    }
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "path,value",
    [
        (("temperature_K",), 310.15),
        (("lipid",), "PIPI"),
        (("family",), "charmm36m-lipid"),
        (("smiles",), "C"),
        (("host_smiles",), "C"),
        (("composition", "POP2"), 20),
        (("lipids_per_leaflet",), 100),
        (("environment",), "pure"),
        (("construction_policy", "maximum_npt_ns"), 199.0),
        (("construction_policy", "maximum_npt_ns"), 400.0),
        (("construction_policy", "minimum_effective_samples"), 9),
        (("construction_policy", "minimum_segment_blocks"), 1),
        (("construction_policy", "bond_mean_margin_nm"), 0.003),
        (("construction_policy", "angle_mean_margin_degrees"), 3.0),
        (("construction_policy", "shape_relative_margin"), 0.1),
        (("construction_policy", "hydration_cutoff_nm"), 0.4),
        (("construction_policy", "hydration_relative_margin"), 0.2),
    ],
)
def test_analysis_context_rejects_signed_changes_to_physics_or_acceptance(
    tmp_path, monkeypatch, path, value
):
    protocol = resolve_protocol("POP2", "charmm36-lipid")
    protocol["construction_policy"]["maximum_npt_ns"] = 200.0
    target = protocol
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    builder = builder_for(signed(protocol), tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="protocol identity or fingerprint mismatch"):
        builder._entry_context("POP2", "charmm36", "charmm36")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("signature", [None, "forged"])
def test_analysis_context_rejects_unsigned_or_corrupted_historical_protocol(
    tmp_path, monkeypatch, signature
):
    protocol = resolve_protocol("POP2", "charmm36-lipid")
    protocol["construction_policy"]["maximum_npt_ns"] = 200.0
    protocol = signed(protocol)
    if signature is None:
        protocol.pop("sha256")
    else:
        protocol["sha256"] = signature
    builder = builder_for(protocol, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="protocol identity or fingerprint mismatch"):
        builder._entry_context("POP2", "charmm36", "charmm36")
