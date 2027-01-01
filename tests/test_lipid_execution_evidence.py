"""Process failures retain their first warning, signal and checkpoint lineage."""

import json
import subprocess

import pytest

from gmxbuilder.modules.membrane.lipid_equilibration import LipidEquilibrationBuilder


def test_signal_failure_retains_full_output_and_does_not_retry(tmp_path, monkeypatch):
    (tmp_path / "npt.tpr").write_bytes(b"abc")
    (tmp_path / "npt.cpt").write_bytes(b"checkpoint")
    calls = []
    warning = "FIRST INVALID PAIR\n" + "x" * 9000

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, -11, "", warning)

    monkeypatch.setattr(subprocess, "run", run)
    instance = LipidEquilibrationBuilder.__new__(LipidEquilibrationBuilder)
    with pytest.raises(RuntimeError, match="exit SIGSEGV"):
        instance._run(["gmx", "mdrun", "-deffnm", "npt", "-cpi", "npt.cpt"], tmp_path)
    assert len(calls) == 1
    event = json.loads((tmp_path / "execution-events.jsonl").read_text())
    assert event["returncode"] == -11 and event["signal"] == "SIGSEGV"
    assert event["input"]["sha256"] == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert (tmp_path / event["outputs"]["stderr"]).read_text() == warning
    assert (tmp_path / "npt.cpt").read_bytes() == b"checkpoint"
    assert not (tmp_path / "npt.gro").exists()


def test_timeout_preserves_partial_bytes_and_exception_type(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 10, output=b"started", stderr=b"last warning")

    monkeypatch.setattr(subprocess, "run", timeout)
    instance = LipidEquilibrationBuilder.__new__(LipidEquilibrationBuilder)
    with pytest.raises(subprocess.TimeoutExpired):
        instance._run(["gmx", "mdrun", "-s", "missing.tpr"], tmp_path, timeout=10)
    event = json.loads((tmp_path / "execution-events.jsonl").read_text())
    assert event["timed_out"] and event["returncode"] is None
    assert event["input"] == {"path": "missing.tpr", "exists": False}
    assert (tmp_path / event["outputs"]["stderr"]).read_text() == "last warning"


def test_success_and_later_failure_have_distinct_records(tmp_path, monkeypatch):
    results = iter([0, 1])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, next(results), "", "failure"),
    )
    instance = LipidEquilibrationBuilder.__new__(LipidEquilibrationBuilder)
    instance._run(["gmx", "mdrun", "-deffnm", "nvt"], tmp_path)
    with pytest.raises(RuntimeError, match="exit 1"):
        instance._run(["gmx", "mdrun", "-deffnm", "npt"], tmp_path)
    events = [
        json.loads(line) for line in (tmp_path / "execution-events.jsonl").read_text().splitlines()
    ]
    assert [event["returncode"] for event in events] == [0, 1]
    assert "outputs" not in events[0]
    assert len(list((tmp_path / "execution-failures").glob("*.json"))) == 1
