"""Bounded GROMACS input checks shared by both package writers."""

from __future__ import annotations

import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from gmxbuilder.core.exceptions import ModuleConfigError
from gmxbuilder.modules.export.layout import STRUCTURE_DIR, TOPOLOGY_DIR
from gmxbuilder.pipeline.progress import report_progress


def check_inputs(root: Path, executable: str, stages: list[str], *, atomistic: bool) -> None:
    """Compile the exact inputs selected by the exporter without running dynamics."""
    from gmxbuilder.modules.coarse_grained.common import run_checked
    from gmxbuilder.runtime.hardware import available_cpu_ids, current_task_threads

    if not stages:
        return
    # Capture the caller's grant before starting threads. Each child uses one CPU.
    total = len(stages)
    workers = max(1, min(4, total, current_task_threads(), len(available_cpu_ids())))
    gro = f"{STRUCTURE_DIR}/input.gro"
    model = "All-atom" if atomistic else "Martini"

    def compile_stage(stage: str) -> None:
        # Keep the original cwd for relative includes. Isolate every generated file.
        with tempfile.TemporaryDirectory(prefix="gmxbuilder-grompp-", dir=root.parent) as tmp:
            scratch = Path(tmp).resolve()
            args = [executable, "grompp", "-f", stage, "-c", gro]
            if atomistic:
                args.extend(["-r", gro])
            args.extend(
                [
                    "-p",
                    f"{TOPOLOGY_DIR}/topol.top",
                    "-n",
                    f"{STRUCTURE_DIR}/index.ndx",
                    "-o",
                    str(scratch / "check.tpr"),
                    "-po",
                    str(scratch / "check.mdp"),
                    "-maxwarn",
                    "0",
                ]
            )
            try:
                run_checked(args, cwd=root, timeout=120.0, native_threads=1)
            except ModuleConfigError as exc:
                raise ModuleConfigError(f"{model} preprocessing failed for {stage}: {exc}") from exc

    def publish(done: int) -> None:
        # Only the caller has the progress sink. A completed child must pass first.
        report_progress(
            0.20 + 0.70 * done / total,
            f"GROMACS preflight — {done}/{total} passed · parallel limit {workers}",
        )

    publish(0)
    if workers == 1:
        for done, stage in enumerate(stages, 1):
            compile_stage(stage)
            publish(done)
        return

    # Keep just one input per worker outstanding. On error, stop submitting
    # and join running checks before the caller can remove the package tree.
    remaining = iter(stages)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="grompp") as pool:
        pending = {pool.submit(compile_stage, next(remaining)) for _ in range(workers)}
        done = 0
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
            for _ in finished:
                done += 1
                publish(done)
                stage = next(remaining, None)
                if stage is not None:
                    pending.add(pool.submit(compile_stage, stage))
