#!/usr/bin/env python3
"""Ten-GPU queue runner, retry mechanism, and progress reporter."""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

from experiment_config import (
    CODE_DIR,
    LOG_DIR,
    ROOT,
    SMOKE_DIR,
    ExperimentConfig,
    canonical_configs,
)
from runtime_utils import (
    atomic_write_json,
    cache_environment,
    ensure_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("smoke", "train", "retry-failed", "status"),
        required=True,
    )
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def smoke_report(config: ExperimentConfig) -> Path:
    return SMOKE_DIR / config.category / config.encoder / f"{config.name}.json"


def fold_has_legacy_checkpoint(config: ExperimentConfig, fold: int) -> bool:
    path = config.result_dir / f"fold_{fold}" / "complete.json"
    if config.encoder != "Net1D" or not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return True
    return (
        payload.get("checkpoint_format_version") != 2
        or payload.get("checkpoint_state_scope")
        != "trainable_parameters_and_persistent_buffers"
    )


def fold_complete(config: ExperimentConfig, fold: int) -> bool:
    path = config.result_dir / f"fold_{fold}" / "complete.json"
    return path.is_file() and not fold_has_legacy_checkpoint(config, fold)


def fold_failed(config: ExperimentConfig, fold: int) -> bool:
    return (config.result_dir / f"fold_{fold}" / "failure.json").is_file()


def build_jobs(mode: str) -> List[Tuple[ExperimentConfig, int]]:
    configs = canonical_configs()
    if mode == "smoke":
        return [(config, 1) for config in configs if not smoke_report(config).is_file()]
    jobs = [
        (config, fold)
        for config in configs
        for fold in range(1, 6)
        if not fold_complete(config, fold)
    ]
    if mode == "retry-failed":
        jobs = [
            (config, fold)
            for config, fold in jobs
            if fold_failed(config, fold) or fold_has_legacy_checkpoint(config, fold)
        ]
    return jobs


def status_payload() -> Dict[str, object]:
    configs = canonical_configs()
    smoke_ok = 0
    smoke_failed = 0
    complete = 0
    failed = 0
    legacy = 0
    for config in configs:
        report = smoke_report(config)
        if report.is_file():
            try:
                if json.loads(report.read_text(encoding="utf-8")).get("status") == "ok":
                    smoke_ok += 1
            except Exception:
                smoke_failed += 1
        if report.with_suffix(".failure.json").is_file():
            smoke_failed += 1
        for fold in range(1, 6):
            is_complete = fold_complete(config, fold)
            is_legacy = fold_has_legacy_checkpoint(config, fold)
            complete += int(is_complete)
            legacy += int(is_legacy)
            failed += int(
                (fold_failed(config, fold) or is_legacy)
                and not is_complete
            )
    active_dir = ROOT / "state" / "active_jobs"
    active = []
    if active_dir.is_dir():
        for path in sorted(active_dir.glob("*.json")):
            try:
                active.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                active.append({"unreadable": str(path)})
    return {
        "unique_configurations": len(configs),
        "smoke_ok": smoke_ok,
        "smoke_failed": smoke_failed,
        "smoke_pending": len(configs) - smoke_ok,
        "unique_fold_jobs": len(configs) * 5,
        "folds_complete": complete,
        "folds_failed_pending_retry": failed,
        "legacy_net1d_checkpoint_folds": legacy,
        "folds_pending": len(configs) * 5 - complete,
        "active_jobs": active,
    }


def check_smoke_gate() -> None:
    missing = []
    for config in canonical_configs():
        report = smoke_report(config)
        try:
            ok = report.is_file() and json.loads(
                report.read_text(encoding="utf-8")
            ).get("status") == "ok"
        except Exception:
            ok = False
        if not ok:
            missing.append(config.job_id)
    if missing:
        raise RuntimeError(
            "Formal training is blocked until every unique configuration passes "
            f"smoke testing. Missing/failed ({len(missing)}): {missing[:10]}"
        )


def append_failure(payload: Dict[str, object], lock: threading.Lock) -> None:
    path = ROOT / "state" / "failures.jsonl"
    ensure_dir(path.parent)
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def cuda_unavailable_since(log_path: Path, attempt_start: int) -> bool:
    try:
        attempt_output = log_path.read_bytes()[attempt_start:].decode(
            "utf-8", errors="replace"
        )
    except OSError:
        return False
    return any(
        marker in attempt_output
        for marker in (
            "CUDA was requested but is unavailable",
            "CUDA driver initialization failed",
            "Unable to determine the device handle",
        )
    )


def execute_job(
    config: ExperimentConfig,
    fold: int,
    gpu: str,
    mode: str,
    failure_lock: threading.Lock,
) -> Tuple[bool, bool]:
    smoke = mode == "smoke"
    if smoke:
        log_path = LOG_DIR / "smoke" / config.category / config.encoder / f"{config.name}.log"
    else:
        log_path = config.log_dir / f"fold_{fold}.log"
    ensure_dir(log_path.parent)
    attempt_start = log_path.stat().st_size if log_path.is_file() else 0
    active_dir = ensure_dir(ROOT / "state" / "active_jobs")
    active_path = active_dir / f"gpu_{gpu}.json"
    command = [
        sys.executable,
        str(CODE_DIR / "train_fold.py"),
        "--job-id",
        config.job_id,
        "--fold",
        str(fold),
        "--device",
        "cuda:0",
    ]
    if smoke:
        command.append("--smoke-test")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = gpu
    environment["PYTHONUNBUFFERED"] = "1"
    active_payload = {
        "gpu": gpu,
        "job_id": config.job_id,
        "fold": fold,
        "mode": mode,
        "pid": None,
        "started_unix_time": time.time(),
        "command": command,
    }
    atomic_write_json(active_path, active_payload)
    success = False
    try:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(
                f"\n===== START unix={time.time():.3f} gpu={gpu} "
                f"mode={mode} job={config.job_id} fold={fold} =====\n"
            )
            log.flush()
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                cwd=ROOT,
                start_new_session=True,
            )
            active_payload["pid"] = process.pid
            atomic_write_json(active_path, active_payload)
            return_code = process.wait()
            log.write(
                f"===== END unix={time.time():.3f} return_code={return_code} =====\n"
            )
            log.flush()
            success = return_code == 0
        if not success:
            append_failure(
                {
                    "unix_time": time.time(),
                    "gpu": gpu,
                    "mode": mode,
                    "job_id": config.job_id,
                    "fold": fold,
                    "return_code": return_code,
                    "log": str(log_path),
                },
                failure_lock,
            )
        return (
            success,
            not success and cuda_unavailable_since(log_path, attempt_start),
        )
    finally:
        active_path.unlink(missing_ok=True)


def run_queue(mode: str, gpus: List[str], limit: int) -> int:
    jobs = build_jobs(mode)
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        print(f"NO_PENDING_JOBS mode={mode}", flush=True)
        return 0
    print(
        json.dumps(
            {
                "mode": mode,
                "job_count": len(jobs),
                "gpus": gpus,
                "python": sys.executable,
            },
            indent=2,
        ),
        flush=True,
    )
    work_queue: queue.Queue[Tuple[ExperimentConfig, int]] = queue.Queue()
    for job in jobs:
        work_queue.put(job)
    results: List[bool] = []
    result_lock = threading.Lock()
    failure_lock = threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                config, fold = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                result, gpu_unavailable = execute_job(
                    config,
                    fold,
                    gpu,
                    mode,
                    failure_lock,
                )
                if gpu_unavailable:
                    work_queue.put((config, fold))
                    print(
                        f"GPU_OFFLINE_REQUEUED gpu={gpu} "
                        f"job={config.job_id} fold={fold}",
                        flush=True,
                    )
                    return
                with result_lock:
                    results.append(result)
                print(
                    f"JOB_DONE success={result} gpu={gpu} "
                    f"job={config.job_id} fold={fold}",
                    flush=True,
                )
            finally:
                work_queue.task_done()

    threads = [
        threading.Thread(target=worker, args=(gpu,), name=f"gpu-{gpu}", daemon=False)
        for gpu in gpus
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = sum(not result for result in results)
    remaining = work_queue.qsize()
    print(
        json.dumps(
            {
                "mode": mode,
                "attempted": len(results),
                "succeeded": len(results) - failures,
                "failed": failures,
                "remaining": remaining,
            },
            indent=2,
        ),
        flush=True,
    )
    return 1 if failures or remaining else 0


def main() -> None:
    args = parse_args()
    cache_environment()
    ensure_dir(ROOT / "state" / "active_jobs")
    if args.mode == "status":
        print(json.dumps(status_payload(), indent=2, ensure_ascii=False))
        return
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("At least one GPU must be supplied")
    if args.mode in ("train", "retry-failed"):
        check_smoke_gate()
    raise SystemExit(run_queue(args.mode, gpus, args.limit))


if __name__ == "__main__":
    main()
