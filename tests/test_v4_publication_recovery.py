"""Publication tests with synthetic arrays and inert replica/assembly doubles."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gmxbuilder.modules.membrane import replica_publication, v4_protocol
from gmxbuilder.modules.membrane.v4_reanalysis import archive_analysis
from scripts import build_v4_library as queue

ENTRY = {"family": "synthetic", "lipid": "X", "force_field": "fake"}


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("success", 0),
        ("assembly error", 1),
        ("bad code", 1),
        ("worker error", 1),
        ("missing receipt", 1),
        ("recovered", 0),
        ("recovery error", 1),
    ],
)
def test_exit_requires_worker_success_accepted_evidence_and_assembly(
    tmp_path, monkeypatch, outcome, expected
):
    arguments = SimpleNamespace(
        v3_root=tmp_path / "empty",
        v4_root=tmp_path / "synthetic",
        gpus="",
        replicas=2,
        ns=30,
        only="",
        families="",
        dry_run=False,
        stop_after_entry=False,
    )
    accepted = outcome in {"recovered", "recovery error"}
    calls = []

    def run_pair(*args):
        nonlocal accepted
        assert not accepted, "A recovered complete pair must never re-enter production"
        accepted = True
        if outcome == "worker error":
            raise RuntimeError("post-write worker error")
        return {1: 0, 2: int(outcome == "bad code")}

    def assess(*args):
        return {
            "queue_complete": accepted,
            "built": accepted,
            "area_converged": True,
            "reason": None,
        }

    def assemble(*args):
        calls.append(args)
        assert accepted
        if outcome in {"assembly error", "recovery error"}:
            raise OSError("synthetic assembly error")
        if outcome == "missing receipt":
            return {}
        return {"status": "assembled"}

    monkeypatch.setattr(queue, "discover_entries", lambda *a, **k: [ENTRY])
    monkeypatch.setattr(queue, "unresolved_stereochemistry", lambda *a, **k: None)
    monkeypatch.setattr(queue, "policy_refusal", lambda *a: None)
    monkeypatch.setattr(v4_protocol, "protocol_refusal", lambda *a: None)
    monkeypatch.setattr(v4_protocol, "resolve_protocol", lambda *a: {"approved": True})
    monkeypatch.setattr(queue, "verify_launch_source", lambda *a: None)
    monkeypatch.setattr(queue, "entry_assessment", assess)
    monkeypatch.setattr(queue, "build_pair", run_pair)
    monkeypatch.setattr(queue, "assemble_completed", assemble)
    monkeypatch.setattr(queue, "effective_samples", lambda *a: 11)
    monkeypatch.setattr(queue, "sampling_summary", lambda *a: [])
    monkeypatch.setattr(queue, "launch", lambda *a, **k: pytest.fail("unexpected launch"))
    monkeypatch.setattr(queue, "launch_extension", lambda *a, **k: pytest.fail("unexpected MD"))
    assert queue.run_queue(arguments) == expected
    assert len(calls) == (0 if outcome in {"bad code", "worker error"} else 1)
    if outcome not in {"recovered", "recovery error"}:
        record = json.loads((arguments.v4_root / "queue-progress.jsonl").read_text())
        assert record["evidence_accepted"] is True
        assert record["ok"] == (expected == 0)
        assert bool(record["process_error"]) == (outcome in {"bad code", "worker error"})


def make_replica(path, length):
    path.mkdir(parents=True)
    (path / "metadata.json").write_text(
        json.dumps({"npt_ps": length, "atom_names": ["C1"], "n_conformations": 2})
    )
    for n in range(2):
        np.savez(
            path / f"conf_{n:04d}.npz",
            coords=np.array([[n, length, 0.0]]),
            atom_names=np.array(["C1"]),
        )
    return hashes(path)


def hashes(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}


@pytest.mark.parametrize("failure", ["rename", "crash before", "crash after", "damaged", "cleanup"])
def test_recovery_preserves_complete_replica_bytes(tmp_path, monkeypatch, failure):
    target = tmp_path / "synthetic/X"
    staged = target.with_name(".X.building")
    before = make_replica(target, 100000)
    after = make_replica(staged, 150000)
    archive_analysis(tmp_path, target)
    replace = Path.replace

    class Crash(BaseException):
        pass

    def interrupt(path, destination):
        assert path == staged and destination == target
        if failure == "rename":
            raise OSError("storage failure")
        if failure == "crash after":
            replace(path, destination)
        raise Crash

    def cleanup(path):
        (path / "conf_0000.npz").unlink()
        raise OSError("interrupted cleanup")

    with monkeypatch.context() as patch:
        if failure == "damaged":
            (staged / "conf_0000.npz").unlink()
        elif failure == "cleanup":
            patch.setattr(replica_publication.shutil, "rmtree", cleanup)
        else:
            patch.setattr(Path, "replace", interrupt)
        with pytest.raises((ValueError, OSError, Crash)):
            replica_publication.publish_replica(staged, target)
    if failure in {"rename", "damaged"}:
        assert hashes(target) == before
    replica_publication.recover_for_queue(tmp_path, ENTRY)
    assert hashes(target) == (after if failure in {"crash after", "cleanup"} else before)
    assert not target.with_name(".X.previous").exists()
    assert len(list((tmp_path / "analysis_history").glob("*/metadata.json"))) == 1


def test_failed_attempts_keep_separate_evidence(tmp_path):
    target = tmp_path / "X.failed"
    first = make_replica(target, 100000)
    second = make_replica(tmp_path / ".staging", 150000)
    replica_publication.publish_replica(tmp_path / ".staging", target)
    assert hashes(target) == second
    (prior,) = tmp_path.glob(".X.failed.history-*")
    assert hashes(prior) == first
