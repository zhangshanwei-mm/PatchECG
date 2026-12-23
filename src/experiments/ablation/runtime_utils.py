#!/usr/bin/env python3
"""Shared safety, reproducibility, and atomic-I/O helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np

from experiment_config import ROOT


def require_inside_root(path: Path) -> Path:
    resolved_root = ROOT.resolve()
    resolved = path.resolve(strict=False)
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise RuntimeError(f"Refusing to write outside {resolved_root}: {resolved}") from error
    return resolved


def ensure_dir(path: Path) -> Path:
    require_inside_root(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def atomic_write_text(path: Path, text: str) -> None:
    require_inside_root(path)
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=json_default)
        + "\n",
    )


def atomic_write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    require_inside_root(path)
    ensure_dir(path.parent)
    materialized = list(rows)
    if fieldnames is None:
        if not materialized:
            raise ValueError(f"fieldnames are required for an empty CSV: {path}")
        fieldnames = list(materialized[0].keys())
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(materialized)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(path: Path, payload: Any) -> None:
    import torch

    require_inside_root(path)
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def cache_environment() -> Dict[str, str]:
    required = {
        "PYTHONPYCACHEPREFIX": ROOT / "cache" / "pycache",
        "MPLCONFIGDIR": ROOT / "cache" / "matplotlib",
        "XDG_CACHE_HOME": ROOT / "cache" / "xdg",
        "TORCH_HOME": ROOT / "cache" / "torch",
        "HF_HOME": ROOT / "cache" / "huggingface",
        "TRANSFORMERS_CACHE": ROOT / "cache" / "huggingface" / "transformers",
        "NUMBA_CACHE_DIR": ROOT / "cache" / "numba",
        "JOBLIB_TEMP_FOLDER": ROOT / "cache" / "joblib",
        "TMPDIR": ROOT / "cache" / "tmp",
        "CUDA_CACHE_PATH": ROOT / "cache" / "cuda",
    }
    result: Dict[str, str] = {}
    for key, expected_path in required.items():
        expected = str(expected_path)
        os.environ[key] = expected
        ensure_dir(expected_path)
        result[key] = expected
    return result


def temporary_path(suffix: str = "") -> Path:
    temp_dir = ensure_dir(ROOT / "cache" / "tmp")
    descriptor, raw_path = tempfile.mkstemp(prefix="ablation_", suffix=suffix, dir=temp_dir)
    os.close(descriptor)
    path = Path(raw_path)
    require_inside_root(path)
    return path


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def environment_versions() -> Dict[str, str]:
    import pandas
    import sklearn
    import torch
    import wfdb

    return {
        "python": os.sys.version.replace("\n", " "),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
        "cudnn": str(torch.backends.cudnn.version()),
        "wfdb": wfdb.__version__,
    }
