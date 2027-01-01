"""Versioned selection of galactolipid starting coordinates, without editing V4."""

import hashlib
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

from gmxbuilder.modules.membrane.galactose_rings import RINGS, require_chairs

POLICY = "galactose-4c1-v1"
LEGACY = "original-v4"
_replay = ContextVar("galactose_replay", default=None)

# A review applies only to the exact coordinate set AND its provenance.
# Time (ps) and molecule IDs below refer to the original zero-based V4 records.
_REVIEW = {
    "DGDG": {
        "charmm36m-lipid": "9d1ac45cf2fd589f2c83f9690e20927d242c47b82f58488771819dcaa076e109",
        "charmm36-lipid": "848a5484afa65564f2213e5deefcf236866e61742a14a3114cd597ab40ceee92",
        "coordinates": "16f5bcab1c15199b277ad39d838e3ff4f0b51eab793626367b83a7cac794a199",
        "excluded": 69,
    },
    "MGDG": {
        "charmm36m-lipid": "630d7b418bc6c95f68e876327e34a4516ee32125d120cc2b84208805772f48ea",
        "charmm36-lipid": "0186b58d784f978614d8a0edd9376c63a3cf37e14d7a33e20ed70cf07977bea1",
        "coordinates": "5f3676cedb5dc3ed2c3c93c70fc8495cfd7462cefda6b23c8deed4bcc0eded81",
        "excluded": 64,
    },
}

HOLD_REASON = (
    "MGDG: the reviewed CHARMM library fails the lower-leaflet C318 shape "
    "check after chair selection. New builds require revalidated conformers."
)


@lru_cache(maxsize=8)
def _metadata_digest(path, stamp):
    # The catalog deliberately omits trajectory records. Cache only a digest
    # keyed by the file identity, never an eligibility decision.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviewed_count(entry, lipid, family):
    count = entry.metadata["n_conformations"]
    if reviewed_metadata(entry, lipid, family):
        return 0 if lipid == "MGDG" else count - _REVIEW[lipid]["excluded"]
    return count


def reviewed_metadata(entry, lipid, family):
    from gmxbuilder.modules.membrane.conformer_reader import stamp

    if lipid not in RINGS or family not in {"charmm36m-lipid", "charmm36-lipid"}:
        return False
    path = entry.path / "metadata.json"
    return _metadata_digest(path, stamp(path)) == _REVIEW[lipid][family]


def _reviewed_outlier(lipid, item):
    identity = item["replica"], item["molecule_index"]
    if lipid == "MGDG":
        return identity in {("replica-1", 214), ("replica-1", 271)}
    return (
        identity in {("replica-1", 23), ("replica-2", 382)}
        or (identity == ("replica-1", 80) and 123000 <= item["time_ps"] <= 150600)
        or (identity == ("replica-1", 190) and item["time_ps"] == 100000)
    )


@dataclass(frozen=True)
class Selection:
    replacements: dict[str, tuple[str, ...]]
    metadata_sha256: str
    coordinate_sha256: str

    def select(self, name, rng):
        # Draw from the original population first. Reassign only excluded
        # draws uniformly within their exact replica/time/source leaflet.
        choices = self.replacements.get(name)
        return name if choices is None else choices[int(rng.integers(len(choices)))]


def replacement_groups(items, excluded):
    by_group = defaultdict(list)

    def key(item):
        return item["replica"], item["time_ps"], item["leaflet"]

    for item in items:
        if item["file"] not in excluded:
            by_group[key(item)].append(item["file"])
    result = {}
    for item in items:
        if item["file"] in excluded:
            choices = tuple(by_group[key(item)])
            if not choices:
                raise ValueError("No eligible galactolipid for source replica, time and leaflet")
            result[item["file"]] = choices
    if set(result) != excluded:
        raise ValueError("Incomplete galactolipid provenance")
    return result


def legacy_replay():
    record = _replay.get()
    return record is not None and record.get("sampling_policy", LEGACY) == LEGACY


@contextmanager
def replay_scope(diagnostics):
    """Only the CLI manifest reader supplies a historical draw record."""
    if diagnostics is not None:
        if not isinstance(diagnostics, dict) or not diagnostics.get("molecules"):
            raise ValueError("Incomplete galactolipid replay evidence")
        if diagnostics.get("sampling_policy", LEGACY) not in {POLICY, LEGACY}:
            raise ValueError("Unsupported galactolipid sampling policy")
    token = _replay.set(diagnostics)
    try:
        yield
    finally:
        _replay.reset(token)


def verify_replay(records):
    expected = _replay.get()
    if expected is None:
        return

    def identity(m):
        return m["lipid"], m["leaflet"], m["leaflet_index"], m["source"]

    if [identity(m) for m in records] != [identity(m) for m in expected["molecules"]]:
        raise ValueError("Galactolipid source mismatch during manifest replay")


def prepare_selection(entry, files):
    lipid = entry.metadata.get("lipid_name")
    family = entry.metadata.get("parameter_family")
    if lipid not in RINGS or family not in {"charmm36-lipid", "charmm36m-lipid"}:
        return None
    metadata = hashlib.sha256((entry.path / "metadata.json").read_bytes()).hexdigest()
    content = hashlib.sha256()
    for file in sorted(files):
        content.update(file.name.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
    fingerprint = content.hexdigest()
    review = _REVIEW[lipid]
    if legacy_replay():
        if metadata != review[family] or fingerprint != review["coordinates"]:
            raise ValueError(
                "Legacy galactolipid library changed. Restore the original V4 sources."
            )
        return None
    if lipid == "MGDG" and (metadata == review[family] or fingerprint == review["coordinates"]):
        raise ValueError(HOLD_REASON)
    if metadata == review[family] and fingerprint == review["coordinates"]:
        items = entry.metadata["conformer_provenance"]
        excluded = {i["file"] for i in items if _reviewed_outlier(lipid, i)}
        if len(excluded) != review["excluded"]:
            raise ValueError("Reviewed galactolipid source count differs")
        groups = replacement_groups(items, excluded)
    else:
        # An unfamiliar release must pass independently. Never carry the old
        # exclusions across changed files or silently filter a new candidate.
        for item in entry.galactose_diagnostics():
            require_chairs(lipid, item["rings"])
        groups = {}
    return Selection(groups, metadata, fingerprint)
