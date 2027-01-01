"""Run the exported launcher with only Linux utilities and instrumented native command stand-ins."""

import hashlib
import json
import os
import pty
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from gmxbuilder.modules.export.replicas import prepare_replicas, stochastic_mdp


def executable(path, content):
    path.write_text("#!/bin/bash\nset -eu\n" + content)
    path.chmod(0o755)


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "export with spaces"
    for name in ("structure", "topology", "mdp"):
        (root / name).mkdir(parents=True)
    for name in ("structure/input.gro", "structure/index.ndx", "topology/topol.top"):
        (root / name).write_text(name)
    stages = [root / f"mdp/{stage}.mdp" for stage in ("mini", "equili_1", "production")]
    for f, content in zip(
        stages, ["emtol = 1000", "gen-vel = yes\ngen-seed = 15", "ld_seed = 12 ; prior"]
    ):
        f.write_text(content + "\n")
    plan, _ = prepare_replicas(root, stages, 5, {"use_gpu": True, "cpu_threads": 1}, atomistic=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in (
        "bash",
        "awk",
        "cat",
        "date",
        "dirname",
        "env",
        "flock",
        "mkdir",
        "mv",
        "realpath",
        "sed",
        "sha256sum",
        "sleep",
        "sort",
        "stat",
        "tail",
        "taskset",
        "touch",
        "true",
    ):
        (bin_dir / name).symlink_to(shutil.which(name))
    executable(
        bin_dir / "nvidia-smi",
        """
case $1 in
    --query-gpu=*) printf '%s\\n' '2, GPU-cc' '0, GPU-aa' '1, GPU-bb' '3, GPU-dd';;
    --query-compute-apps=*) echo "${BUSY-}";;
    *) exit 3;;
esac
""",
    )
    executable(
        bin_dir / "rocminfo",
        """
for i in 0 1 2; do
    printf 'Agent %d\\n  Uuid: GPU-deadbee%d\\n  Device Type: GPU\\n' "$i" "$i"
done
""",
    )
    executable(
        bin_dir / "gmx",
        """
if [[ $1 == --version ]]; then echo "GPU support: $BACKEND"; exit; fi
cmd=$1; shift; stage=; target=
while (($#)); do
    case $1 in
        -deffnm) stage=$2; shift 2;;
        -o) target=$2; shift 2;;
        *) shift;;
    esac
done
if [[ $cmd == grompp ]]; then touch "$target"; exit; fi
name=${PWD##*/}
cpu=$(awk '/Cpus_allowed_list:/{print $2}' /proc/self/status)
gpu=${CUDA_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-cpu}}
printf '%s %s start %s %s\\n' "$name" "$stage" "$gpu" "$cpu" >> "$EVENTS"
if [[ $name == replica-001 && $stage == production ]]; then sleep 1.0; else sleep 0.08; fi
touch "$stage.gro"
if [[ $stage == mini ]]; then echo 'Steepest Descents converged to Fmax < 1000 in 40 steps
Maximum force = 9.5e+02 on atom 4
Finished mdrun' > mini.log; fi
if [[ $stage != mini ]]; then touch "$stage.cpt"; fi
printf '%s %s end %s %s\\n' "$name" "$stage" "$gpu" "$cpu" >> "$EVENTS"
""",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "SLURM_",
                "CUDA_",
                "NVIDIA_",
                "ROCR_",
                "HIP_",
                "GPU_",
                "GMX_",
                "CPU_THREADS",
                "USE_GPU",
            )
        )
    }
    env.update(PATH=str(bin_dir), EVENTS=str(tmp_path / "events"), BACKEND="CUDA")
    return root, env, plan


def run(package, *options, **env):
    root, defaults, _ = package
    return subprocess.run(
        [str(root / "run_md.sh"), *options],
        env={**defaults, **env},
        cwd=root,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=30,
    )


def require_threads(package, count):
    preview = run(package, "--dry-run", USE_GPU="0")
    assert preview.returncode == 0, preview.stderr
    if int(re.search(r"(\d+) allocatable CPU threads", preview.stdout)[1]) < count:
        pytest.skip(f"This concurrency check needs {count} allocated OS threads")


@pytest.mark.parametrize("backend", ["CUDA", "HIP", "CPU"])
def test_no_interpreter_dynamic_queue_and_disjoint_resources(package, backend):
    require_threads(package, 3)
    root, env, plan = package
    args = {"BACKEND": backend, "BUSY": "GPU-aa", "SLURM_CPUS_ON_NODE": "3"}
    if backend == "CPU":
        args["USE_GPU"] = "0"
    proc = run(package, "--jobs", "3", **args)
    assert proc.returncode == 0, proc.stderr
    events = [line.split() for line in Path(env["EVENTS"]).read_text().splitlines()]
    starts = {row[0]: row for row in events if row[1:3] == ["equili_1", "start"]}
    assert len(starts) == 5
    initial = [starts[f"replica-{i:03}"] for i in (1, 2, 3)]
    wanted = {
        "CUDA": ["GPU-bb", "GPU-cc", "GPU-dd"],
        "HIP": ["GPU-deadbee0", "GPU-deadbee1", "GPU-deadbee2"],
        "CPU": ["cpu"] * 3,
    }
    assert [row[3] for row in initial] == wanted[backend]
    assert len({row[4] for row in initial}) == 3
    live = set()
    for name, stage, action, gpu, cpu in events:
        key = gpu if backend != "CPU" else cpu
        if stage == "equili_1" and action == "start":
            assert key not in live
            live.add(key)
        elif stage == "production" and action == "end":
            live.remove(key)
    assert not live
    slow_finished = next(
        i for i, r in enumerate(events) if r[:3] == ["replica-001", "production", "end"]
    )
    assert events.index(starts["replica-004"]) < slow_finished
    for i, seed in enumerate(plan["velocity_seeds"], 1):
        expected = stochastic_mdp((root / "mdp/production.mdp").read_text(), seed, "production")
        actual = (root / f"runs/replica-{i:03}/production.mdp").read_text()
        assert (
            re.search(r"ld-seed = (\d+)", expected)[1] == re.search(r"ld-seed = (\d+)", actual)[1]
        )

    # Compare the resume stamp against the previous standalone launcher's byte-level protocol.
    digest = hashlib.sha256(json.dumps([True, plan["stages"], plan["velocity_seeds"]]).encode())
    inputs = [*root.glob("mdp/**/*.mdp"), *root.glob("topology/**/*"), *root.glob("structure/*")]
    for p in sorted(p for p in inputs if p.is_file()):
        digest.update(str(p.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    assert (root / "runs/shared-em/inputs.sha256").read_text() == digest.hexdigest()
    (root / "structure/input.gro").write_text("changed")
    changed = run(package, "--jobs", "1", USE_GPU="0")
    assert changed.returncode and "inputs changed" in changed.stderr


@pytest.mark.parametrize(
    "opts,env,fragment",
    [
        (["--jobs", "3"], {"CUDA_VISIBLE_DEVICES": "0,2"}, "resource limit (2)"),
        (
            ["--jobs", "2"],
            {"USE_GPU": "0", "CPU_THREADS": "2", "SLURM_CPUS_ON_NODE": "3"},
            "resource limit (1)",
        ),
        ([], {"CUDA_VISIBLE_DEVICES": ""}, "No idle GPU"),
        ([], {"BACKEND": "HIP", "HIP_VISIBLE_DEVICES": ""}, "No idle GPU"),
        ([], {"CUDA_VISIBLE_DEVICES": "2", "GPU_IDS": "1"}, "Invalid GPU_IDS"),
        (["--jobs", "1"], {"MPI_RANKS": "3", "CPU_THREADS": "4"}, "divisible"),
    ],
)
def test_refuses_unavailable_allocations_before_em(package, opts, env, fragment):
    if "resource limit" in fragment:
        require_threads(package, 2)
    result = run(package, *opts, **env)
    assert result.returncode and fragment in result.stderr
    assert not (package[0] / "runs").exists()


def test_fewer_replicas_than_devices_and_remapped_ids(package):
    require_threads(package, 2)
    proc = run(package, "--dry-run", "--replica", "5", "--jobs", "2", CUDA_VISIBLE_DEVICES="2,0")
    assert proc.returncode == 0, proc.stderr
    assert "Slot 1: GPU 0 (nvidia GPU-cc)" in proc.stdout and "Slot 2" not in proc.stdout
    assert not (package[0] / "runs").exists()
    proc = run(package, "--dry-run", BACKEND="HIP", HIP_VISIBLE_DEVICES="2,0")
    assert "Slot 1: GPU 0 (amd GPU-deadbee2)" in proc.stdout
    assert "Slot 2: GPU 1 (amd GPU-deadbee0)" in proc.stdout


def test_interactive_invalid_answer_then_run(package):
    root, env, _ = package
    master, slave = pty.openpty()
    try:
        os.write(master, b"4\n1\n")
        result = subprocess.run(
            [str(root / "run_md.sh"), "--replica", "1"],
            stdin=slave,
            capture_output=True,
            text=True,
            env={**env, "USE_GPU": "0"},
            timeout=15,
        )
    finally:
        os.close(master)
        os.close(slave)
    assert result.returncode == 0, result.stderr
    assert "How many replicas" in result.stderr and "Enter an integer" in result.stderr


def test_parallel_selector_uses_alternate_screen_and_cancels_before_launch(package):
    import select
    import time

    require_threads(package, 3)
    root, env, _ = package
    master, slave = pty.openpty()
    try:
        with subprocess.Popen(
            [str(root / "run_md.sh")],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**env, "USE_GPU": "0", "TERM": "xterm", "SLURM_CPUS_ON_NODE": "3"},
        ) as proc:

            def read_until(text):
                data = bytearray()
                deadline = time.monotonic() + 5
                while text not in data and time.monotonic() < deadline:
                    if select.select([master], [], [], 0.05)[0]:
                        data.extend(os.read(master, 8192))
                assert text in data, bytes(data[-800:])
                return data

            try:
                screen = read_until(b"Q cancels")
                assert b"\x1b[?1049h" in screen and b"Parallel replicas (1-3)" in screen
                assert b"How many replicas" not in screen
                os.write(master, b"4\n")
                read_until(b"Enter an integer from 1 to 3.")
                os.write(master, b"\x1b[D")
                read_until(b"<  2  >")
                os.write(master, b"q")
                assert proc.wait(timeout=5) == 130
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(slave)
        os.close(master)
    assert not (root / "runs").exists()


def test_status_joins_gpu_sensors_to_physical_device_and_accepts_old_state(package):
    import socket

    root, env, _ = package
    bins = Path(env["PATH"])
    (bins / "timeout").symlink_to(shutil.which("timeout"))
    executable(
        bins / "nvidia-smi",
        "[[ $1 == --query-gpu=uuid,utilization.gpu,temperature.gpu ]]\n"
        'echo query >> "$EVENTS"\n'
        'printf "%s\\n" "GPU-bb, N/A, 62" "GPU-aa, 91, 48"\n',
    )
    sensors = bins.parent / "drm"
    hwmon = sensors / "renderD132/device/hwmon/hwmon6"
    hwmon.mkdir(parents=True)
    (hwmon / "temp1_input").write_text("57000\n")
    (hwmon.parents[1] / "gpu_busy_percent").write_text("76\n")
    script = root / "run_md.sh"
    script.write_text(script.read_text().replace("/sys/class/drm/", str(sensors) + "/"))
    proc = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    host = env.get("HOSTNAME") or socket.gethostname()
    for i, fields in enumerate(
        [("nvidia", "GPU-bb", "-"), ("nvidia", "GPU-aa", "-"), ("amd", "kfd-50", "132"), ()]
    ):
        work = root / "runs" / f"replica-{i + 1:03}"
        work.mkdir(parents=True)
        record = ["Running", str(os.getpid()), proc[19], boot, host, "equili_1", str(i), "1"]
        (work / ".gmx-state").write_text("\t".join([*record, *fields]) + "\n")
    p = run(package, "--status")
    assert p.returncode == 0, p.stderr
    rows = [line.split() for line in p.stdout.splitlines() if line.strip().startswith("replica-")]
    assert len(rows) == 5 and "Shared-EM" not in p.stdout
    assert [row[4:6] for row in rows] == [
        ["--", "62"],
        ["91", "48"],
        ["76", "57"],
        ["--", "--"],
        ["--", "--"],
    ]
    assert Path(env["EVENTS"]).read_text() == "query\n"


@pytest.mark.parametrize("launcher", ["mpirun", "srun"])
def test_external_mpi_reapplies_lane_visibility(package, launcher):
    require_threads(package, 4)
    root, env, _ = package
    # An MPI step may overwrite the parent's device mask. Each rank must recover its slot.
    executable(
        Path(env["PATH"]) / launcher,
        """
printf '%s\\n' "$*" >> "$EVENTS.mpi"
while [[ $1 != taskset ]]; do shift; done
export CUDA_VISIBLE_DEVICES=wrong
exec "$@"
""",
    )
    proc = run(
        package,
        "--replica",
        "2",
        "--jobs",
        "1",
        MPI_MODE="external-mpi",
        MPI_LAUNCHER=launcher,
        CPU_THREADS="4",
        MPI_RANKS="2",
    )
    assert proc.returncode == 0, proc.stderr
    lines = Path(env["EVENTS"] + ".mpi").read_text().splitlines()
    assert len(lines) == 3 and all("-ntmpi" not in line and "-ntomp 2" in line for line in lines)
    assert all(i.split()[3] == "GPU-aa" for i in Path(env["EVENTS"]).read_text().splitlines())


def test_amd_restricted_topology_busy_queue_and_scheduling(package):
    require_threads(package, 2)
    root, env, _ = package
    rocminfo = Path(env["PATH"]) / "rocminfo"
    kfd = root / "sys-kfd"
    devices = root / "dev"
    (devices / "dri").mkdir(parents=True)
    (devices / "kfd").touch()
    for i in range(3):
        node = kfd / "topology/nodes" / str(i + 1)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(f"{i + 100}\n")
        (node / "properties").write_text(
            f"location_id {i + 256}\ndrm_render_minor {i + 128}\nunique_id {i + 500}\n"
        )
        (devices / "dri" / f"renderD{i + 128}").touch()
    # A directory passes -r but read(2) fails. A second node loses its properties.
    (kfd / "topology/nodes/0/gpu_id").mkdir(parents=True)
    (kfd / "topology/nodes/4").mkdir()
    (kfd / "topology/nodes/4/gpu_id").write_text("103\n")
    queues = kfd / "proc/123/queues/3"
    queues.mkdir(parents=True)
    (queues / "gpuid").write_text("100\n")
    script = root / "run_md.sh"
    # Redirect kernel and device paths only in the isolated test copy.
    s = (
        script.read_text()
        .replace("/sys/class/kfd/kfd", str(kfd))
        .replace("/sys/class/kfd", str(kfd))
        .replace("/sys/class/drm", str(root / "drm"))
    )
    s = s.replace("/dev/kfd", str(devices / "kfd")).replace("/dev/dri/", str(devices / "dri") + "/")
    # The fixture has a space in its export directory; use an ordinary path for the sysfs root.
    alias = Path(env["PATH"]).parent / "fixtures"
    alias.symlink_to(root, target_is_directory=True)
    script.write_text(s.replace(str(root), str(alias)))

    # Preserve ROCr ordinals across a busy device and an unmapped agent.
    executable(
        rocminfo,
        """
for i in 0 3 1 2; do
    printf 'Agent %d\\n  Uuid: GPU-%016x\\n  BDFID: %d\\n  Device Type: GPU\\n' \\
        "$i" "$((i+500))" "$((i+256))"
done
""",
    )
    proc = run(package, "--dry-run", BACKEND="HIP")
    assert proc.returncode == 0, proc.stderr
    assert "Skipped 2 inaccessible" in proc.stderr
    assert "Slot 1: GPU 2 (amd GPU-00000000000001f5)" in proc.stdout
    assert "Slot 2: GPU 3 (amd GPU-00000000000001f6)" in proc.stdout
    assert "Slot 3" not in proc.stdout
    blocked = run(package, "--dry-run", BACKEND="HIP", GPU_IDS="1")
    assert blocked.returncode != 0 and "No idle GPU" in blocked.stderr

    rocminfo.unlink()
    proc = run(package, "--dry-run", BACKEND="HIP")
    assert proc.returncode == 0, proc.stderr
    assert "Slot 1: GPU 1 (amd GPU-00000000000001f5)" in proc.stdout
    assert "Slot 2: GPU 2 " in proc.stdout
    assert "Slot 3" not in proc.stdout

    # Devices with no ROCr UUID still use the ordinal *inside* the ROCR mask.
    for props in kfd.glob("topology/nodes/*/properties"):
        props.write_text(re.sub(r"unique_id \d+", "unique_id 0", props.read_text()))
    (Path(env["PATH"]) / "gmx").write_text(
        (Path(env["PATH"]) / "gmx")
        .read_text()
        .replace(
            "gpu=${CUDA_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-cpu}}",
            "gpu=${HIP_VISIBLE_DEVICES:-unset}",
        )
    )
    proc = run(package, "--replica", "2", BACKEND="HIP", ROCR_VISIBLE_DEVICES="2,1")
    assert proc.returncode == 0, proc.stderr
    assert "Slot 1: GPU 0 (amd kfd-102)" in proc.stdout
    assert {s.split()[3] for s in Path(env["EVENTS"]).read_text().splitlines()} == {"0"}
    state = (root / "runs/replica-002/.gmx-state").read_text().split()
    assert state[-3:] == ["amd", "kfd-102", "130"]


def test_termination_releases_slot_and_prevents_later_replicas(package):
    import time

    root, env, _ = package
    with subprocess.Popen(
        [str(root / "run_md.sh"), "--jobs", "1"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        events = Path(env["EVENTS"])
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if events.exists() and "replica-001 production start" in events.read_text():
                break
            time.sleep(0.03)
        else:
            proc.kill()
            pytest.fail("worker never reached production")
        # A simultaneous launcher must see the original physical GPU locked even between stages.
        other = run(package, "--dry-run", "--replica", "5", GPU_IDS="0")
        assert other.returncode and "No idle GPU" in other.stderr
        proc.terminate()
        assert proc.wait(timeout=8) != 0
    assert not (root / "runs/replica-002").exists()
    later = run(package, "--dry-run", "--replica", "5", GPU_IDS="0")
    assert later.returncode == 0, later.stderr


def test_slurm_allocated_cards_with_step_local_cuda_ordinals(package):
    require_threads(package, 2)
    proc = run(package, "--dry-run", CUDA_VISIBLE_DEVICES="0,1", SLURM_STEP_GPUS="2,3")
    assert proc.returncode == 0, proc.stderr
    assert (
        "Slot 1: GPU 0 (nvidia GPU-cc)" in proc.stdout
        and "Slot 2: GPU 1 (nvidia GPU-dd)" in proc.stdout
    )
    proc = run(package, "--dry-run", CUDA_VISIBLE_DEVICES="3", SLURM_STEP_GPUS="2,3")
    assert proc.returncode == 0, proc.stderr
    assert "Slot 1: GPU 0 (nvidia GPU-dd)" in proc.stdout and "Slot 2" not in proc.stdout


@pytest.mark.parametrize("cg", [False, True])
def test_single_simulation_selects_first_idle_device(package, cg):
    from gmxbuilder.modules.coarse_grained.protocol import write_run_script
    from gmxbuilder.modules.export.exporter import ExportModule

    root, env, _ = package
    # Exercise the ordinary package entry points too; all GROMACS stages are stand-ins.
    for name in ("basename", "sort"):
        target = Path(env["PATH"]) / name
        if not target.exists():
            target.symlink_to(shutil.which(name))
    hw = {"cpu_threads": 1, "use_gpu": True, "gpu_ids": [0], "gpu_count": 1}
    stages = [
        (p.stem, p.name)
        for p in (root / "mdp" / f"{s}.mdp" for s in ("mini", "equili_1", "production"))
    ]
    if cg:
        write_run_script(root / "run_md.sh", stages, {}, hw)
    else:
        ExportModule._write_run_script(root / "run_md.sh", "ordinary", 17, [], hw)
    r = subprocess.run(
        [str(root / "run_md.sh")],
        cwd=root,
        env={**env, "BUSY": "GPU-aa"},
        capture_output=True,
        text=True,
        timeout=12,
    )
    assert r.returncode == 0, r.stderr
    assert {line.split()[-2] for line in Path(env["EVENTS"]).read_text().splitlines()} == {"GPU-bb"}


@pytest.mark.parametrize(
    "action",
    [
        "q",
        "ctrl-c",
        "ctrl-d",
        "hangup",
        "terminate",
        "kill-ui",
        "force-stop",
        "shared-em",
        "single",
    ],
)
def test_leaving_terminal_stops_all_owned_jobs(package, action):
    """Use a controlling PTY, real process groups and a child in a different session."""
    import contextlib
    import select
    import signal
    import time

    require_threads(package, 2)
    root, env, _ = package
    bins = Path(env["PATH"])
    (bins / "setsid").symlink_to(shutil.which("setsid"))
    env = {**env, "TERM": "xterm-256color", "CASE": action, "GMX_STOP_GRACE_SECONDS": "2"}
    executable(
        bins / "gmx",
        r"""
if [[ $1 == --version ]]; then echo "GPU support: CUDA"; exit; fi
kind=$1; shift; stage=; out=
while (($#)); do
    case $1 in -deffnm) stage=$2; shift 2;; -o) out=$2; shift 2;; *) shift;; esac
done
if [[ $kind == grompp ]]; then touch "$out"; exit; fi
if [[ $stage == mini && $CASE != shared-em ]]; then
  touch mini.gro; echo 'Steepest Descents converged to Fmax < 1000 in 40 steps
Maximum force = 9.5e+02 on atom 4
Finished mdrun' > mini.log; exit; fi
echo $$ > solver.pid
echo 17 > "$stage.cpt"
if [[ $CASE == force-stop ]]; then trap '' TERM; printf '%s\n' ready > ready; exec sleep 90; fi
setsid bash -c 'echo $$ > separate.pid; exec sleep 90' &
trap 'sleep 0.2; echo flushed > flushed; exit 0' TERM
printf '%s\n' ready > ready
while :; do sleep 0.2; done
""",
    )

    def live(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0] not in "ZX"
        except (FileNotFoundError, ProcessLookupError):
            return False

    options = ["--jobs", "2"]
    if action == "single":
        from gmxbuilder.modules.export.single import write_single_script

        write_single_script(
            root / "run_md.sh",
            [(s, s + ".mdp") for s in ("mini", "equili_1", "production")],
            {"use_gpu": True, "gpu_ids": [0], "cpu_threads": 1},
            atomistic=True,
        )
        options = []
    ui, master = pty.fork()
    if ui == 0:
        import termios

        termios.tcsetwinsize(0, (20, 94))
        os.chdir(root)
        os.execve(str(root / "run_md.sh"), ["run_md.sh", *options], env)
    got = bytearray()
    workers = []
    try:
        paths = [root / "runs" / name for name in ("replica-001", "replica-002")]
        if action == "single":
            paths = [root]
        if action == "shared-em":
            paths = [root / "runs/shared-em"]
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.03)[0]:
                got.extend(os.read(master, 8192))
            if b"Simulation monitor" in got and all(
                (p / "ready").exists() and (action == "force-stop" or (p / "separate.pid").exists())
                for p in paths
            ):
                break
        else:
            pytest.fail(bytes(got[-1500:]).decode(errors="replace"))
        workers = [int(f.read_text()) for p in paths for f in p.glob("*.pid")]

        def parent(pid):
            return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[1])

        # A forcibly killed UI cannot wait. The independent supervisor releases the slot
        # locks after reaping its workers, so include that process in the stop condition.
        scheduler = parent(parent(int((paths[0] / "solver.pid").read_text())))
        workers.append(scheduler)
        if action == "single":
            fields = (root / ".gmx-state").read_text().split()
            assert fields[0] == "Running" and int(fields[2]) > 0
            assert fields[6] == "0" and fields[9] == "GPU-aa"
        assert all(live(pid) for pid in workers)
        if action in ("q", "single"):
            for tab_label in (b"[ Hardware ]", b"[ Progress ]"):
                os.write(master, b"\t")
                page_output = bytearray()
                deadline = time.monotonic() + 5
                while tab_label not in page_output and time.monotonic() < deadline:
                    if select.select([master], [], [], 0.05)[0]:
                        page_output.extend(os.read(master, 8192))
                assert tab_label in page_output, bytes(page_output[-1000:])
        if action == "hangup":
            os.close(master)
            master = None
        elif action in ("terminate", "kill-ui"):
            os.kill(ui, signal.SIGTERM if action == "terminate" else signal.SIGKILL)
        else:
            os.write(master, {"ctrl-c": b"\x03", "ctrl-d": b"\x04"}.get(action, b"q"))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (live(ui) or any(live(pid) for pid in workers)):
            time.sleep(0.05)
        assert not live(ui) and not any(live(pid) for pid in workers)
        if action != "force-stop":
            assert all((p / "flushed").exists() for p in paths)
        assert not (root / "runs/replica-003").exists()
        if action == "shared-em":
            assert not (root / "runs/replica-001").exists()
        if action == "single":
            assert (root / "mini.done").is_file()
            assert (root / "equili_1.cpt").is_file()
            assert not (root / "equili_1.done").exists()
            status = run(package, "--status")
            assert status.returncode == 0 and "equili_1" in status.stdout
            return
        assert all(list(p.glob("*.cpt")) and not list(p.glob("*.done")) for p in paths)
        allocated = run(package, "--dry-run", "--jobs", "2", GPU_IDS="0,1")
        assert allocated.returncode == 0, allocated.stderr
    finally:
        for pid in [ui, *workers]:
            if live(pid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        os.waitpid(ui, 0)
        if master is not None:
            os.close(master)


def test_single_resume_retains_flat_outputs_and_archives_only_results(package):
    from gmxbuilder.modules.export.single import write_single_script

    root, env, _ = package
    stages = ("mini", "equili_1", "production")
    write_single_script(
        root / "run_md.sh",
        [(s, s + ".mdp") for s in stages],
        {"use_gpu": False, "cpu_threads": 1},
        atomistic=True,
    )
    (root / "mdp/production.mdp").write_text("nsteps=10\ndt=0.002\n")
    fake = Path(env["PATH"]) / "gmx"
    executable(
        fake,
        """
case $1 in
    dump) cat "$3"; exit ;;
    grompp) while [[ $1 != -o ]]; do shift; done; touch "$2"; exit ;;
esac
shift
while [[ $1 != -deffnm ]]; do shift; done
stage=$2; shift 2
printf '%s %s\\n' "$stage" "$*" >> "$EVENTS"
touch "$stage.gro"
if [[ $stage == mini ]]; then echo 'Steepest Descents converged to Fmax < 1000 in 40 steps
Maximum force = 9.5e+02 on atom 4
Finished mdrun' > mini.log; fi
if [[ $stage != mini ]]; then
    printf 'step = %s\\n' "${STOP_STEP:-10}" > "$stage.cpt"
fi
""",
    )
    user_file = root / "notes.txt"
    user_file.write_text("Keep")
    paused = run(package, STOP_STEP="4")
    assert paused.returncode != 0 and "before its target" in paused.stderr
    resumed = run(package, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    events = Path(env["EVENTS"]).read_text().splitlines()
    assert [e.split()[0] for e in events] == [*stages, "production"]
    assert events[-1] == "production -cpi production.cpt -append"
    assert "Done" in run(package, "--status").stdout
    (root / "mdp/equili_1.mdp").write_text("nsteps=5\n")
    mismatch = run(package, "--resume")
    assert mismatch.returncode != 0 and "Inputs changed" in mismatch.stderr
    restarted = run(package, "--restart")
    assert restarted.returncode == 0, restarted.stderr
    (archive,) = root.glob("run.previous-*")
    assert (archive / "production.cpt").is_file() and (root / "production.done").is_file()
    assert user_file.read_text() == "Keep" and not (root / "runs").exists()


@pytest.mark.parametrize("mask", ["0,1", "1,2"])
def test_amd_slurm_allocation_precedes_hip_ordinals(package, mask):
    p = run(
        package,
        "--dry-run",
        BACKEND="HIP",
        SLURM_STEP_GPUS="1,2",
        HIP_VISIBLE_DEVICES=mask,
        CUDA_VISIBLE_DEVICES="",
    )
    assert p.returncode == 0, p.stderr
    assert "GPU 0 (amd GPU-deadbee1)" in p.stdout
    assert "GPU 1 (amd GPU-deadbee2)" in p.stdout
    assert "GPU-deadbee0" not in p.stdout


@pytest.mark.parametrize("atomistic", [True, False])
@pytest.mark.parametrize("backend", ["HIP", "SYCL (AdaptiveCpp)\nSYCL targets: hip:gfx1100"])
def test_single_gpu_on_amd_with_inherited_ordinal(package, atomistic, backend):
    from gmxbuilder.modules.export.single import write_single_script

    root, env, plan = package
    write_single_script(
        root / "run_md.sh",
        [(s, s + ".mdp") for s in plan["stages"]],
        {"use_gpu": True, "gpu_ids": [0], "cpu_threads": 1},
        atomistic=atomistic,
    )
    r = run(package, BACKEND=backend, HIP_VISIBLE_DEVICES="2")
    assert r.returncode == 0, r.stderr
    assert {line.split()[-2] for line in Path(env["EVENTS"]).read_text().splitlines()} == {
        "GPU-deadbee2"
    }


def test_amd_rocr_mask_intersection_never_reexposes_outside_slurm(package):
    root, env, _ = package
    executable(
        Path(env["PATH"]) / "rocminfo",
        """
for i in ${ROCR_VISIBLE_DEVICES//,/ }; do
    printf 'Agent %d\\n  Uuid: GPU-abcdef%d\\n  Device Type: GPU\\n' "$i" "$i"
done
""",
    )
    p = run(
        package,
        "--dry-run",
        BACKEND="HIP",
        ROCR_VISIBLE_DEVICES="2,0,1",
        HIP_VISIBLE_DEVICES="0,1",
        SLURM_STEP_GPUS="1,2",
    )
    assert p.returncode == 0, p.stderr
    assert "GPU 0 (amd GPU-abcdef2)" in p.stdout and "Slot 2" not in p.stdout
    p = run(
        package,
        "--dry-run",
        BACKEND="HIP",
        ROCR_VISIBLE_DEVICES="0",
        HIP_VISIBLE_DEVICES="0",
        SLURM_STEP_GPUS="1,2",
    )
    assert p.returncode != 0 and "No idle GPU" in p.stderr


def test_single_external_mpi_restores_amd_mask_inside_rank(package):
    from gmxbuilder.modules.export.single import write_single_script

    root, env, plan = package
    write_single_script(
        root / "run_md.sh",
        [(s, s + ".mdp") for s in plan["stages"]],
        {
            "mode": "external-mpi",
            "gmx_command": "gmx",
            "mpi_launcher": "srun",
            "use_gpu": True,
            "gpu_ids": [0],
            "cpu_threads": 1,
        },
        atomistic=True,
    )
    executable(
        Path(env["PATH"]) / "srun",
        """
[[ $1 == -n && $2 == 1 ]]; shift 2
export CUDA_VISIBLE_DEVICES=wrong HIP_VISIBLE_DEVICES=wrong ROCR_VISIBLE_DEVICES=wrong
exec "$@"
""",
    )
    p = run(package, BACKEND="HIP", HIP_VISIBLE_DEVICES="2")
    assert p.returncode == 0, p.stderr
    assert {line.split()[-2] for line in Path(env["EVENTS"]).read_text().splitlines()} == {
        "GPU-deadbee2"
    }


@pytest.mark.parametrize("mode", ["single", "independent", "shared"])
def test_extend_completed_production_and_resume_its_checkpoint(package, mode):
    from gmxbuilder.modules.export.single import write_single_script

    root, env, plan = package
    single = mode == "single"
    if single:
        write_single_script(
            root / "run_md.sh",
            [(s, s + ".mdp") for s in ("mini", "equili_1", "production")],
            {"use_gpu": False, "cpu_threads": 1},
            atomistic=True,
        )
    (root / "mdp/production.mdp").write_text("init-step=100\nnsteps=20\ndt=.002\nref-t=310\n")
    if mode == "shared":
        stages = [root / f"mdp/{stage}.mdp" for stage in plan["stages"]]
        prepare_replicas(root, stages, 5, plan["hardware"], atomistic=True, equilibration=mode)
        before = run(package, "--status", "--replica", "2").stdout
        assert "Shared" in before and "Waiting" in before and "replica-002" in before
    executable(
        Path(env["PATH"]) / "gmx",
        """
cmd=$1; shift
if [[ $cmd == dump ]]; then cat "$2"; exit; fi
stage= cpi= steps= output=
while (($#)); do
    case $1 in
        -deffnm) stage=$2; shift 2;;
        -cpi) cpi=$2; shift 2;;
        -nsteps) steps=$2; shift 2;;
        -o) output=$2; shift 2;;
        *) shift;;
    esac
done
case $cmd in
    grompp) touch "$output";;
    convert-tpr) echo "$steps" > "$output";;
    mdrun)
        if [[ $stage != production_ext_* ]]; then
            touch "$stage.gro"
if [[ $stage == mini ]]; then echo 'Steepest Descents converged to Fmax < 1000 in 40 steps
Maximum force = 9.5e+02 on atom 4
Finished mdrun' > mini.log; fi
            if [[ $stage != mini ]]; then echo 'step = 120' > "$stage.cpt"; fi
            exit
        fi
        read -r _ _ start < "$cpi"
        end=$((100 + $(<"$stage.tpr")))
        part=0002
        if [[ $cpi == "$stage.cpt" ]]; then part=0003; fi
        if [[ -n ${STOP_EARLY:-} ]]; then end=$((start+2)); fi
        echo "$start $end" > "$stage.part$part.log"
        touch "$stage.part$part.gro"
        echo "step = $end" > "$stage.cpt";;
esac
""",
    )

    def launch(*options, **extra):
        return run(package, *options, USE_GPU="0", CPU_THREADS="1", **extra)

    assert launch("--extend-steps", "0").returncode != 0
    assert launch("--extend-steps", "4", "--extend-stages", "2").returncode != 0
    assert launch("--extend-steps", "4").returncode != 0
    assert launch().returncode == 0
    if not single:
        assert launch("--replica", "1", "--extend-steps", "5").returncode != 0
    assert launch("--extend-stages", "2").returncode == 0
    paused = launch("--extend-steps", "7", STOP_EARLY="1")
    assert paused.returncode != 0 and "before its target" in paused.stderr
    assert launch("--extend-steps", "7").returncode != 0
    resumed = launch("--resume")
    assert resumed.returncode == 0, resumed.stderr
    dirs = [root] if single else sorted((root / "runs").glob("replica-*"))
    for work in dirs:
        assert (work / "production.cpt").read_text().strip() == "step = 120"
        for segment, part, expected in [
            (1, 2, "120 140"),
            (2, 2, "140 160"),
            (3, 2, "160 162"),
            (3, 3, "162 167"),
        ]:
            assert (
                work / f"production_ext_{segment}.part{part:04}.log"
            ).read_text().strip() == expected
        assert (work / "production_ext_3.done").is_file()
    assert "production_ext_3" in launch("--status").stdout
    assert launch("--restart").returncode == 0
    assert not ((root if single else root / "runs") / ".gmx-extensions").exists()


def test_completed_package_extension_dialogs_in_terminal(package):
    import select
    import time

    root, env, _ = package
    (root / "mdp/production.mdp").write_text("nsteps=20\ndt=.002\n")
    executable(Path(env["PATH"]) / "gmx", '[[ $1 == dump ]] && cat "$3"')
    shared = root / "runs/shared-em"
    shared.mkdir(parents=True)
    (shared / "mini.log").write_text(
        "Steepest Descents converged to Fmax < 1000 in 3 steps\n"
        "Maximum force = 200\nFinished mdrun\n"
    )
    for suffix in ("gro", "done"):
        (shared / f"mini.{suffix}").touch()
    for number in range(1, 6):
        work = root / f"runs/replica-{number:03}"
        work.mkdir()
        for stage in ("equili_1", "production"):
            for suffix in ("gro", "done", "tpr"):
                (work / f"{stage}.{suffix}").touch()
            (work / f"{stage}.cpt").write_text("step = 20\n")
    master, slave = pty.openpty()
    try:
        with subprocess.Popen(
            [str(root / "run_md.sh")],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**env, "TERM": "xterm", "USE_GPU": "0"},
        ) as proc:

            def frame(end):
                buf = bytearray()
                start = time.monotonic()
                while end not in buf and time.monotonic() - start < 5:
                    if select.select([master], [], [], 0.1)[0]:
                        buf.extend(os.read(master, 8192))
                assert end in buf, buf
                return buf

            try:
                first = frame(b"Q cancels")
                assert b"\x1b[?1049h" in first and b"\x1b[30;46m  > Finish [N]" in first
                os.write(master, b"\x1b[B")
                assert b"\x1b[30;46m  > Extend production [Y]" in frame(b"Q cancels")
                os.write(master, b"\r")
                assert b"\x1b[30;46m  > Add segments (20 steps each)" in frame(b"Q cancels")
                os.write(master, b"2")
                assert b"Number of additional steps" in frame(b"Q cancels")
                os.write(master, b"\r")
                assert b"Enter an integer" in frame(b"Q cancels")
                os.write(master, b"9")
                assert b"\x1b[30;46m  > 9 " in frame(b"Q cancels")
                os.write(master, b"q")
                assert proc.wait(timeout=5) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(master)
        os.close(slave)
    assert not (root / "runs/.gmx-extensions").exists()


@pytest.mark.parametrize(
    "target,other_tool,vendor",
    [("cuda:sm_80,sm_90", "rocminfo", "nvidia"), ("hip:gfx908,gfx90a", "nvidia-smi", "amd")],
)
def test_explicit_sycl_target_only_probes_matching_vendor(package, target, other_tool, vendor):
    _, env, _ = package
    executable(Path(env["PATH"]) / other_tool, "exit 17")
    result = run(package, "--dry-run", BACKEND=f"SYCL (AdaptiveCpp)\nSYCL targets: {target}")
    assert result.returncode == 0, result.stderr
    assert f"({vendor} GPU-" in result.stdout


def test_scheduler_ids_in_sparse_nvidia_inventory(package):
    _, env, _ = package
    executable(
        Path(env["PATH"]) / "nvidia-smi",
        """if [[ $1 == --query-gpu=* ]]; then printf '%s\\n' '7, GPU-dd' '4, GPU-bb'; fi""",
    )
    result = run(package, "--dry-run", SLURM_STEP_GPUS="7")
    assert result.returncode == 0, result.stderr
    assert "(nvidia GPU-dd)" in result.stdout
    assert "GPU-bb" not in result.stdout
    for ids in ("1", "7,7"):
        assert run(package, "--dry-run", SLURM_STEP_GPUS=ids).returncode != 0


@pytest.mark.parametrize("terminal", [False, True])
def test_drained_gpu_available_to_next_package_while_long_replica_runs(package, tmp_path, terminal):
    import time

    require_threads(package, 2)
    root, env, _ = package
    other = tmp_path / "other"
    shutil.copytree(root, other)
    fake = Path(env["PATH"]) / "gmx"
    # Keep replica one alive until the two independent device checks complete.
    fake.write_text(
        fake.read_text().replace("sleep 1.0", "while [[ ! -f $GATE ]]; do sleep 0.05; done")
    )
    gate = tmp_path / "finish"
    env = {**env, "GATE": str(gate), "GPU_IDS": "0,1", "TERM": "xterm"}
    master, slave = pty.openpty()
    with open(os.devnull, "r+b") as null:
        stream = slave if terminal else null
        process = subprocess.Popen(
            [str(root / "run_md.sh"), "--jobs", "2"],
            cwd=root,
            env=env,
            stdin=stream,
            stdout=stream,
            stderr=stream,
        )
        os.close(slave)
        try:

            def can_select(device):
                result = subprocess.run(
                    [str(other / "run_md.sh"), "--replica", "1", "--dry-run"],
                    cwd=other,
                    env={**env, "GPU_IDS": str(device)},
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode:
                    assert "No idle GPU available" in result.stderr
                return result.returncode == 0

            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                assert process.poll() is None
                if (root / "runs/replica-005/production.done").exists() and can_select(1):
                    break
                time.sleep(0.05)
            else:
                pytest.fail("The completed slot retained its GPU lock")
            assert not can_select(0)
            gate.touch()
            assert process.wait(timeout=10) == 0
            assert can_select(0)
        finally:
            gate.touch(exist_ok=True)
            try:
                process.wait(timeout=10)
            finally:
                os.close(master)
