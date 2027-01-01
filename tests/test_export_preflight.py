"""Final all-atom checks share a CPU budget but never an output file."""

import os
import sys
import threading
from pathlib import Path

import pytest

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.modules.coarse_grained import common
from gmxbuilder.modules.export.exporter import ExportModule
from gmxbuilder.pipeline.progress import module_progress_scope
from gmxbuilder.runtime import hardware


@pytest.mark.parametrize(("budget", "affinity", "limit"), [(1, 8, 1), (8, 2, 2), (8, 8, 4)])
def test_budget_order_dedup_and_scratch(tmp_path, monkeypatch, budget, affinity, limit):
    root = tmp_path / "package"
    root.mkdir()
    mdps = []
    # Only seed differences may collapse. A different dt must survive.
    for i, dt in enumerate([1, 1, 2, 3, 4, 5, 6]):
        path = root / f"stage{i}.mdp"
        path.write_text(f"dt = {dt}\ngen-seed = {i}\nld_seed = {i}\n")
        mdps.append(path)
    monkeypatch.setattr(hardware, "find_gromacs_executable", lambda: "gmx")
    monkeypatch.setattr(hardware, "available_cpu_ids", lambda: tuple(range(affinity)))
    monkeypatch.setenv("GMXBUILDER_TASK_THREADS", "12")
    barrier = threading.Barrier(limit, timeout=5)
    active = 0
    peak = 0
    calls = {}
    lock = threading.Lock()
    progress = []
    owner = threading.get_ident()

    def check(args, *, cwd, timeout, native_threads):
        nonlocal active, peak
        assert cwd == root and timeout == 120 and native_threads == 1
        assert args[args.index("-r") + 1] == "structure/input.gro"
        assert args[-2:] == ["-maxwarn", "0"]
        tpr, mdp = (Path(args[args.index(key) + 1]) for key in ("-o", "-po"))
        assert mdp.parent == tpr.parent and mdp.parent.parent == tmp_path
        with lock:
            active += 1
            peak = max(peak, active)
            calls[args[args.index("-f") + 1]] = tpr.parent
            first = len(calls) <= limit
        for path in (tpr, mdp):
            path.touch(exist_ok=False)
        if first:
            barrier.wait()
        with lock:
            active -= 1

    def record(fraction, phase):
        assert threading.get_ident() == owner
        progress.append((fraction, phase))

    monkeypatch.setattr(common, "run_checked", check)
    with hardware.task_thread_scope(budget), module_progress_scope(record):
        manifest = ExportModule._preflight(root, mdps)
    assert peak == limit and not active
    assert set(calls) == {path.name for path in mdps} - {"stage1.mdp"}
    assert len(set(calls.values())) == 6 and not any(d.exists() for d in calls.values())
    assert [f for f, _ in progress] == pytest.approx([0.2 + 0.7 * i / 6 for i in range(7)])
    assert [phase for _, phase in progress] == [
        f"GROMACS preflight — {i}/6 passed · parallel limit {limit}" for i in range(7)
    ]
    assert manifest == {
        "status": "passed",
        "unique_inputs": 6,
        "stages": [path.name for path in mdps],
        "maxwarn": 0,
    }


def test_parallel_failure_is_fatal_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "find_gromacs_executable", lambda: "gmx")
    monkeypatch.setattr(hardware, "available_cpu_ids", lambda: (0, 1))
    mdps = [tmp_path / f"{i}.mdp" for i in range(5)]
    for index, path in enumerate(mdps):
        path.write_text(f"nsteps = {index}")
    barrier = threading.Barrier(2, timeout=5)
    scratch = []

    def fail(args, **kwargs):
        scratch.append(Path(args[args.index("-o") + 1]).parent)
        barrier.wait()
        raise ModuleConfigError("controlled diagnostic")

    monkeypatch.setattr(common, "run_checked", fail)
    with (
        hardware.task_thread_scope(4),
        pytest.raises(ModuleConfigError, match=r"failed for [01]\.mdp: controlled diagnostic"),
    ):
        ExportModule._preflight(tmp_path, mdps)
    assert len(scratch) == 2 and all(not path.exists() for path in scratch)


def test_child_thread_cap_does_not_change_other_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("GMXBUILDER_TASK_THREADS", "8")
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    command = [sys.executable, "-c", "import os; print(os.environ['OMP_NUM_THREADS'])"]
    assert common.run_checked(command, cwd=tmp_path, native_threads=1).stdout.strip() == "1"
    assert common.run_checked(command, cwd=tmp_path).stdout.strip() == "8"
    assert os.environ["OMP_NUM_THREADS"] == "7"


def test_martini_preserves_every_selected_input_without_reference(tmp_path, monkeypatch):
    from gmxbuilder.modules.coarse_grained.export import CGExportModule

    monkeypatch.setattr(hardware, "find_gromacs_executable", lambda: "gmx")
    paths = [tmp_path / name for name in ("first.mdp", "second.mdp")]
    calls = []

    def capture(args, **kwargs):
        assert "-r" not in args and args[-2:] == ["-maxwarn", "0"]
        calls.append(args[args.index("-f") + 1])

    monkeypatch.setattr(common, "run_checked", capture)
    CGExportModule._validate_with_gromacs(tmp_path, paths)
    assert sorted(calls) == [p.name for p in paths]
