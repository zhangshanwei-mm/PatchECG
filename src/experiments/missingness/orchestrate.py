#!/usr/bin/env python3
"""Schedule retraining and evaluation jobs across the available GPUs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

sys.dont_write_bytecode = True

from exp_common import CODE_ROOT, CODE_TEMP, atomic_write_json, ensure_allowed_directories


EVAL_GROUPS = (
    "simmtm",
    "brits",
    "grud",
    "medformer",
    "timexer",
    "ecgfounder",
    "net1d",
    "projection",
)


@dataclass
class Task:
    name: str
    command: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("train", "eval", "report", "all"), default="all"
    )
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--eval-groups", nargs="+", choices=EVAL_GROUPS, default=list(EVAL_GROUPS)
    )
    return parser.parse_args()


def train_tasks() -> List[Task]:
    tasks: List[Task] = []
    for model in ("medformer", "timexer", "simmtm"):
        for fold in range(1, 6):
            tasks.append(
                Task(
                    f"train_{model}_fold{fold}",
                    [
                        sys.executable,
                        str(CODE_ROOT / "train_models.py"),
                        "--model",
                        model,
                        "--fold",
                        str(fold),
                        "--device",
                        "cuda:0",
                        "--num-workers",
                        "0",
                    ],
                )
            )
    return tasks


def evaluation_tasks(selected_groups: Sequence[str]) -> List[Task]:
    tasks: List[Task] = []
    # Start the longest groups first so shorter CNN/Transformer jobs fill freed GPUs.
    groups = tuple(group for group in EVAL_GROUPS if group in selected_groups)
    for group in groups:
        for fold in range(1, 6):
            tasks.append(
                Task(
                    f"eval_{group}_fold{fold}",
                    [
                        sys.executable,
                        str(CODE_ROOT / "evaluate_models.py"),
                        "--model",
                        group,
                        "--fold",
                        str(fold),
                        "--device",
                        "cuda:0",
                    ],
                )
            )
    return tasks


def child_environment(gpu: int) -> Dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "TMPDIR": str(CODE_TEMP / "runtime_tmp"),
            "XDG_CACHE_HOME": str(CODE_TEMP / "xdg_cache"),
            "MPLCONFIGDIR": str(CODE_TEMP / "mpl_cache"),
            "TORCH_HOME": str(CODE_TEMP / "torch_cache"),
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
        }
    )
    return environment


def write_status(phase: str, pending: Sequence[Task], running, completed, failed):
    payload = {
        "phase": phase,
        "updated_at_unix": time.time(),
        "pending": [task.name for task in pending],
        "running": {
            name: {"gpu": item[1], "pid": item[0].pid}
            for name, item in running.items()
        },
        "completed": list(completed),
        "failed": dict(failed),
    }
    atomic_write_json(CODE_TEMP / f"orchestrator_{phase}_status.json", payload)


def run_parallel(phase: str, tasks: Sequence[Task], gpus: Sequence[int]) -> None:
    if not gpus:
        raise ValueError("At least one GPU is required")
    pending = list(tasks)
    available = list(gpus)
    running = {}
    completed: List[str] = []
    failed: Dict[str, int] = {}
    log_root = CODE_TEMP / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    while pending or running:
        while pending and available:
            task = pending.pop(0)
            gpu = available.pop(0)
            log_path = log_root / f"{task.name}.log"
            log_handle = log_path.open("ab", buffering=0)
            log_handle.write(
                f"\nSTART {time.strftime('%Y-%m-%d %H:%M:%S')} gpu={gpu}\n".encode()
            )
            process = subprocess.Popen(
                task.command,
                cwd=str(CODE_ROOT),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=child_environment(gpu),
            )
            running[task.name] = (process, gpu, log_handle, log_path)
            print(
                f"LAUNCH phase={phase} task={task.name} gpu={gpu} pid={process.pid}",
                flush=True,
            )
        finished = []
        for name, (process, gpu, log_handle, log_path) in running.items():
            return_code = process.poll()
            if return_code is None:
                continue
            log_handle.write(
                f"END {time.strftime('%Y-%m-%d %H:%M:%S')} return={return_code}\n".encode()
            )
            log_handle.close()
            available.append(gpu)
            available.sort()
            if return_code == 0:
                completed.append(name)
                print(f"COMPLETE phase={phase} task={name} gpu={gpu}", flush=True)
            else:
                failed[name] = int(return_code)
                print(
                    f"FAILED phase={phase} task={name} gpu={gpu} "
                    f"return={return_code} log={log_path}",
                    flush=True,
                )
            finished.append(name)
        for name in finished:
            del running[name]
        write_status(phase, pending, running, completed, failed)
        if pending or running:
            time.sleep(15)
    if failed:
        raise RuntimeError(f"{phase} jobs failed: {failed}")


def run_report() -> None:
    log_path = CODE_TEMP / "logs" / "aggregate_results.log"
    with log_path.open("ab", buffering=0) as log_handle:
        result = subprocess.run(
            [sys.executable, str(CODE_ROOT / "aggregate_results.py")],
            cwd=str(CODE_ROOT),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=child_environment(0),
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Report aggregation failed; inspect {log_path}")
    print("COMPLETE phase=report", flush=True)


def main() -> None:
    args = parse_args()
    ensure_allowed_directories()
    for directory in (
        CODE_TEMP / "runtime_tmp",
        CODE_TEMP / "xdg_cache",
        CODE_TEMP / "mpl_cache",
        CODE_TEMP / "torch_cache",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    if args.phase in ("train", "all"):
        run_parallel("train", train_tasks(), args.gpus)
    if args.phase in ("eval", "all"):
        run_parallel("eval", evaluation_tasks(args.eval_groups), args.gpus)
    if args.phase in ("report", "all"):
        run_report()
    atomic_write_json(
        CODE_TEMP / f"orchestrator_{args.phase}_status.json",
        {
            "phase": args.phase,
            "status": "complete",
            "updated_at_unix": time.time(),
        },
    )
    print("ALL REQUESTED PHASES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
