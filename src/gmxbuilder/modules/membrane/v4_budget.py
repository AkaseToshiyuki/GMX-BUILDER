"""Reviewed compute budgets; changing one never changes molecular acceptance."""

from __future__ import annotations

import hashlib
import json

MAXIMUM_NS = 300.0
PREVIOUS_MAXIMUM_NS = 200.0


def compatible_policies(current):
    """The exact current policy and its previously recorded 200 ns budget."""
    if not isinstance(current, dict) or current.get("maximum_npt_ns") != MAXIMUM_NS:
        return ()
    return current, {**current, "maximum_npt_ns": PREVIOUS_MAXIMUM_NS}


def policy_compatible(recorded, current):
    """Allow only the reviewed budget difference, retaining every other field."""
    if isinstance(current, dict) and current.get("maximum_npt_ns") == PREVIOUS_MAXIMUM_NS:
        return recorded == current
    return isinstance(recorded, dict) and recorded in compatible_policies(current)


def protocol_compatible(recorded, current):
    """Match signed protocols with identical physics and acceptance criteria."""
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    payloads = []
    for protocol in (recorded, current):
        payload = {key: value for key, value in protocol.items() if key != "sha256"}
        signature = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if protocol.get("sha256") != signature:
            return False
        payloads.append(payload)
    before, after = payloads
    if not policy_compatible(before.get("construction_policy"), after.get("construction_policy")):
        return False
    return {k: v for k, v in before.items() if k != "construction_policy"} == {
        k: v for k, v in after.items() if k != "construction_policy"
    }
