"""A compute-budget increase must preserve every scientific acceptance rule."""

import copy

import pytest

from gmxbuilder.modules.membrane.v4_budget import protocol_compatible
from gmxbuilder.modules.membrane.v4_protocol import resolve_protocol
from gmxbuilder.modules.membrane.v4_reanalysis import _digest, analysis_upgrade_allowed


def budget_pair():
    current = resolve_protocol("POPC", "charmm36m-lipid")
    previous = copy.deepcopy(current)
    previous["construction_policy"]["maximum_npt_ns"] = 200.0
    previous["sha256"] = _digest(previous)
    return previous, current


def test_exact_budget_change_preserves_signed_protocol_compatibility():
    previous, current = budget_pair()
    assert protocol_compatible(previous, current)
    assert protocol_compatible(current, current)
    assert analysis_upgrade_allowed(previous, current)
    assert not protocol_compatible(current, previous)


@pytest.mark.parametrize(
    "field,value",
    [("temperature_K", 300), ("smiles", "CCO"), ("trajectory_interval_ps", 100)],
)
def test_budget_compatibility_cannot_hide_changed_physics(field, value):
    previous, current = budget_pair()
    previous[field] = value
    previous["sha256"] = _digest(previous)
    assert not protocol_compatible(previous, current)
    assert not analysis_upgrade_allowed(previous, current)


@pytest.mark.parametrize(
    "field,value",
    [("hydration_relative_margin", 0.2), ("maximum_npt_ns", 400), ("minimum_effective_samples", 5)],
)
def test_budget_compatibility_cannot_hide_changed_acceptance(field, value):
    previous, current = budget_pair()
    previous["construction_policy"][field] = value
    previous["sha256"] = _digest(previous)
    assert not protocol_compatible(previous, current)
    assert not analysis_upgrade_allowed(previous, current)


def test_unsigned_or_corrupted_protocol_is_not_budget_compatible():
    previous, current = budget_pair()
    previous["sha256"] = "changed"
    assert not protocol_compatible(previous, current)
    assert not protocol_compatible(None, current)
