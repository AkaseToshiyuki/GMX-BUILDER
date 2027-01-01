import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.io.mdp import _rendered_assignments
from gmxbuilder.modules.export.exporter import ExportModule
from gmxbuilder.modules.export.replicas import prepare_replicas, replica_count
from gmxbuilder.modules.forcefield.assign import ForceFieldAssigner
from tests.prerequisites import requires_forcefield
from tests.test_export_layout import _tiny_system


@pytest.mark.parametrize("value", [1, 101, 0, True, 2.5, "2", None])
def test_invalid_replica_counts(value):
    with pytest.raises(ModuleConfigError, match="2 to 100"):
        replica_count({"replica_count": value})


def test_dry_package_rejects_replicas():
    with pytest.raises(ModuleConfigError, match="solvated"):
        replica_count({"replica_count": 2, "write_mdp": False})


@requires_forcefield("amber14sb")
def test_archive_contains_100_distinct_velocities_for_one_confirmed_structure(tmp_path):
    assigned = ForceFieldAssigner().execute(_tiny_system(), {})
    assert assigned.success
    config = {"replica_count": 100, "output_dir": str(tmp_path), "system_name": "repeats"}
    result = ExportModule().execute(assigned.system, config)
    assert result.success, result.log
    with zipfile.ZipFile(tmp_path / "repeats.zip") as archive:
        plan = json.loads(archive.read("manifest.json"))["independent_replicas"]
        assert len(plan["velocity_seeds"]) == len(set(plan["velocity_seeds"])) == 100
        assert sum(name.endswith("/input.gro") for name in archive.namelist()) == 1
        assert sum(name.endswith("/topol.top") for name in archive.namelist()) == 1
        for i, seed in enumerate(plan["velocity_seeds"], 1):
            mdp = archive.read(f"mdp/replicas/replica-{i:03}/{plan['stages'][1]}.mdp").decode()
            values = _rendered_assignments(mdp)
            assert values["gen-vel"] == "yes" and int(values["gen-seed"]) == seed
        assert not any(n.endswith(".py") for n in archive.namelist())
        assert b"python" not in archive.read("run_md.sh").lower()


@pytest.mark.parametrize(
    ("equilibration", "barostat"),
    [("independent", "C-rescale"), ("shared", "C-rescale"), ("shared", "Parrinello-Rahman")],
)
@pytest.mark.parametrize("atomistic", [True, False])
def test_launcher_shares_minimization_and_isolates_parallel_trajectories(
    tmp_path, equilibration, barostat, atomistic
):
    mdp = tmp_path / "mdp"
    mdp.mkdir()
    stages = [mdp / f"{name}.mdp" for name in ("mini", "equilibration_1", "production")]
    for path, content in zip(
        stages,
        [
            "integrator = steep\nemtol = 1000",
            "gen-vel = yes\ngen-seed = 13",
            f"gen-vel = no\nref-t = 309 309\ncontinuation = yes\npcoupl = {barostat}",
        ],
        strict=True,
    ):
        path.write_text(content + "\n")
    (tmp_path / "structure").mkdir()
    for name in ("input.gro", "index.ndx"):
        (tmp_path / "structure" / name).touch()
    (tmp_path / "topology").mkdir()
    (tmp_path / "topology/topol.top").touch()
    hw = {"cpu_threads": 1, "mpi_ranks": 1, "use_gpu": True, "gpu_count": 2, "gpu_ids": [0, 1]}
    plan, _ = prepare_replicas(
        tmp_path, stages, 3, hw, atomistic=atomistic, equilibration=equilibration
    )
    (tmp_path / "manifest.json").write_text(json.dumps({"independent_replicas": plan}))
    stub = tmp_path / "fake-gmx"
    stub.write_text(
        f"#!{sys.executable}\n"
        + """
import json, sys, os
from pathlib import Path
a=sys.argv[1:]
if a==['--version']:
    print('GPU support: CUDA')
    sys.exit(0)
if a[0]=='mdrun':
    Path('gpu.txt').write_text(os.environ['CUDA_VISIBLE_DEVICES'])
with open('calls.jsonl','a') as f: f.write(json.dumps(a)+'\\n')
if a[0]=='editconf':
    assert Path(a[a.index('-f')+1]).is_file()
    Path(a[a.index('-o')+1]).touch()
elif a[0]=='grompp':
    assert Path(a[a.index('-c')+1]).exists()
    Path(a[a.index('-o')+1]).touch()
else:
    name=a[a.index('-deffnm')+1]
    if name!='mini':
        Path(name+'.cpt').touch()
        if name=='equilibration_1' and Path.cwd().name=='shared-equilibration' and '-cpi' not in a:
            import fcntl
            # A second package must be able to claim GPU 1 during the common phase.
            other = f"nvidia-GPU-{os.environ['TEST_GPU_PREFIX']}1"
            with (Path(f"/tmp/gmxbuilder-gpu-{os.getuid()}") / other).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.exit(1)
        if name=='production' and Path.cwd().name=='replica-001' and '-cpi' not in a:
            sys.exit(1)
        if hasattr(os,'sched_getaffinity'):
            if not Path('cpus.json').exists():
                Path('cpus.json').write_text(json.dumps(sorted(os.sched_getaffinity(0))))
    if name=='mini':
        Path('mini.log').write_text('Steepest Descents converged to Fmax < 1000 in 40 steps\\n'
                                    'Maximum force = 950\\nFinished mdrun\\n')
    Path(name+'.gro').touch()
"""
    )
    stub.chmod(0o755)
    script = str(tmp_path / "run_md.sh")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        "case $1 in --query-gpu=*) "
        'printf \'0, GPU-%s0\\n1, GPU-%s1\\n\' "$TEST_GPU_PREFIX" "$TEST_GPU_PREFIX";; esac\n'
    )
    smi.chmod(0o755)
    env = {
        **os.environ,
        "GMX_BIN": str(stub),
        "TEST_GPU_PREFIX": f"test{os.getpid()}",
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CUDA_VISIBLE_DEVICES": "0,1",
    }

    preview = subprocess.check_output([script, "--dry-run"], env={**env, "USE_GPU": "0"}, text=True)
    concurrency = min(2, int(re.search(r"(\d+) allocatable CPU threads", preview)[1]))
    cmd = [script, "--jobs", str(concurrency)]
    runs = tmp_path / "runs"
    if equilibration == "shared":
        interrupted = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert interrupted.returncode and "Shared preparation failed" in interrupted.stderr
        assert not (runs / "replica-001").exists()
        snapshot = subprocess.check_output([script, "--status"], text=True)
        assert "Waiting" in snapshot and "Failed" in snapshot and "equilibration_1" in snapshot
    assert subprocess.run(cmd, env=env).returncode != 0
    assert not (runs / "replica-001/production.done").exists()
    assert (runs / "replica-003/production.done").exists()
    subprocess.run([*cmd, "--replica", "1"], check=True, env=env)
    subprocess.run(cmd, check=True, env=env)

    def calls(work):
        history = [json.loads(line) for line in (work / "calls.jsonl").read_text().splitlines()]
        for args in history:
            if args[0] == "grompp":
                assert args[args.index("-maxwarn") + 1] == "0"
                assert Path(args[args.index("-n") + 1]) == tmp_path / "structure/index.ndx"
                assert ("-r" in args) is atomistic
                if atomistic:
                    assert Path(args[args.index("-r") + 1]) == tmp_path / "structure/input.gro"
        return history

    shared = equilibration == "shared"
    common = runs / ("shared-equilibration" if shared else "shared-em")
    assert len(calls(common)) == (5 if shared else 2)
    if shared:
        last = calls(common)[-1]
        assert Path(last[last.index("-cpi") + 1]) == common / "equilibration_1.cpt"
    separate = barostat == "Parrinello-Rahman"
    for i in range(1, 4):
        work = runs / f"replica-{i:03}"
        history = calls(work)
        first = history[0]
        expected_calls = 2 if shared and not separate else 4
        if i == 1:
            assert len(history) == expected_calls + 1
            assert Path(history[-1][history[-1].index("-cpi") + 1]) == work / "production.cpt"
        else:
            assert len(history) == expected_calls
        assert "-t" not in first
        if shared:
            assert Path(first[first.index("-c") + 1]) == common / "equilibration_1.gro"
            branch_mdp = Path(first[first.index("-f") + 1])
            values = _rendered_assignments(branch_mdp.read_text())
            assert (values["gen-vel"], values["continuation"]) == ("yes", "no")
            if separate:
                assert values["pcoupl"] == "no" and history[1][0] == "editconf"
                prod = history[2]
                prod_mdp = _rendered_assignments(Path(prod[prod.index("-f") + 1]).read_text())
                assert prod_mdp["gen-vel"] == "no" and prod_mdp["pcoupl"] == barostat
                assert Path(prod[prod.index("-c") + 1]) == work / "initial-velocities.g96"
            assert float(values["gen-temp"]) == 309
            assert int(values["gen-seed"]) == plan["velocity_seeds"][i - 1]
            assert not (work / "equilibration_1.tpr").exists()
        else:
            assert Path(first[first.index("-c") + 1]) == common / "mini.gro"
            next_stage = history[2]
            assert Path(next_stage[next_stage.index("-t") + 1]) == work / "equilibration_1.cpt"
        assert (work / "production.done").is_file()
    if concurrency == 2:
        # The two first mdruns occupy different GPU and CPU slots.
        first_two = [
            next(args for args in calls(runs / f"replica-{i:03}") if args[0] == "mdrun")
            for i in (1, 2)
        ]
        assert {args[args.index("-gpu_id") + 1] for args in first_two} == {"0"}
        assert {(runs / f"replica-{i:03}/gpu.txt").read_text() for i in (1, 2)} == {
            "0",
            "1",
        }
        cores = [json.loads((runs / f"replica-{i:03}/cpus.json").read_text()) for i in (1, 2)]
        assert len(cores[0]) == len(cores[1]) == 1 and cores[0] != cores[1]


@pytest.mark.browser
@pytest.mark.slow
def test_build_replica_controls(page):
    result = page.execute_script("""
        const input = document.getElementById('replica-count');
        const box = document.getElementById('enable-replicas');
        const settings = document.getElementById('replica-settings');
        const hidden = () => settings.classList.contains('hidden');
        const initial = [box.checked, hidden()];
        box.click();
        const opened = !hidden();
        const limits = ['1', '2', '2.5', '100', '101'].map(n => {
          input.value = n;
          try { return replicaExportSettings(true).replica_count; } catch (_) { return null; }
        });
        const dry = replicaExportSettings(false);
        box.click();
        return [initial, opened, limits, dry, hidden(), replicaExportSettings(true)];
    """)
    assert result == [[False, True], True, [None, 2, None, 100, None], {}, True, {}]


@pytest.mark.slow
@pytest.mark.browser
def test_select_shared_branch_and_reset(page):
    result = page.execute_script("""
        const toggle = document.getElementById('enable-replicas');
        const shared = document.getElementById('replica-shared');
        toggle.checked = true; toggle.dispatchEvent(new Event('change'));
        shared.checked = true; shared.dispatchEvent(new Event('change'));
        const settings = replicaExportSettings(true);
        const summary = document.getElementById('replica-plan').textContent;
        state.taskType = {id: 'membrane-bilayer', default_config: {}};
        loadTaskDefaults();
        return [settings, summary, shared.checked, replicaExportSettings(true)];
    """)
    assert result == [
        {"replica_count": 3, "replica_equilibration": "shared"},
        "1 minimization · 1 shared equilibration · 3 production runs",
        False,
        {},
    ]


def test_shared_branch_need_stages_and_one_temperature(tmp_path):
    with pytest.raises(ModuleConfigError, match="requires independent replicas"):
        replica_count({"replica_equilibration": "shared"})
    with pytest.raises(ModuleConfigError, match="must be independent or shared"):
        replica_count({"replica_count": 2, "replica_equilibration": "unknown"})
    mini, eq, prod = [tmp_path / (s + ".mdp") for s in ("mini", "equili_3", "production")]
    eq.write_text("gen-vel=yes\ngen-seed=23")
    prod.write_text(eq.read_text())
    with pytest.raises(ModuleConfigError, match="before production"):
        prepare_replicas(tmp_path, [mini, prod], 2, None, atomistic=True, equilibration="shared")
    prod.write_text("ref-t = 309 311\ncontinuation=yes")
    with pytest.raises(ModuleConfigError, match="reference temperature"):
        prepare_replicas(
            tmp_path, [mini, eq, prod], 2, None, atomistic=True, equilibration="shared"
        )
