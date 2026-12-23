#!/usr/bin/env python3
"""Snapshot and verify that reference code, data, and sibling paths remain unchanged."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import argparse
import hashlib
import json
import os
from typing import Dict, Iterable, List

from experiment_config import (
    FOUNDER_CHECKPOINT,
    PTBXL_DIR,
    REFERENCE_SRC,
    ROOT,
)
from runtime_utils import (
    atomic_write_json,
    cache_environment,
    ensure_dir,
    sha256_file,
)


OURS_ROOT = paths.SRC
TEXT_SUFFIXES = {
    ".py", ".sh", ".md", ".json", ".yaml", ".yml", ".toml", ".ipynb",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("snapshot", "verify"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def is_excluded(path: Path, exclusions: Iterable[Path]) -> bool:
    resolved = path.resolve()
    for exclusion in exclusions:
        try:
            resolved.relative_to(exclusion.resolve())
            return True
        except ValueError:
            pass
    return False


def file_metadata_digest(root: Path, exclusions: Iterable[Path] = ()) -> Dict[str, object]:
    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    newest_mtime_ns = 0
    exclusions = list(exclusions)
    for current, directories, files in os.walk(root):
        current_path = Path(current)
        directories[:] = sorted(
            directory
            for directory in directories
            if not is_excluded(current_path / directory, exclusions)
        )
        for filename in sorted(files):
            path = current_path / filename
            if is_excluded(path, exclusions):
                continue
            stat = path.stat()
            relative = str(path.relative_to(root))
            record = f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
            digest.update(record.encode("utf-8", errors="surrogateescape"))
            count += 1
            total_bytes += stat.st_size
            newest_mtime_ns = max(newest_mtime_ns, stat.st_mtime_ns)
    return {
        "root": str(root),
        "file_count": count,
        "total_bytes": total_bytes,
        "newest_mtime_ns": newest_mtime_ns,
        "metadata_sha256": digest.hexdigest(),
    }


def text_content_digest(root: Path) -> Dict[str, object]:
    digest = hashlib.sha256()
    files: List[str] = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = str(path.relative_to(root))
        content_hash = sha256_file(path)
        digest.update(f"{relative}\0{content_hash}\n".encode("utf-8"))
        files.append(relative)
    return {
        "root": str(root),
        "file_count": len(files),
        "content_manifest_sha256": digest.hexdigest(),
        "files": files,
    }


def make_snapshot() -> Dict[str, object]:
    database_csv = PTBXL_DIR / "ptbxl_database.csv"
    statements_csv = PTBXL_DIR / "scp_statements.csv"
    return {
        "reference_src_metadata": file_metadata_digest(REFERENCE_SRC),
        "reference_src_text_content": text_content_digest(REFERENCE_SRC),
        "ptbxl_metadata": file_metadata_digest(PTBXL_DIR),
        "ptbxl_database_csv_sha256": sha256_file(database_csv),
        "ptbxl_statements_csv_sha256": sha256_file(statements_csv),
        "ecgfounder_checkpoint": {
            "path": str(FOUNDER_CHECKPOINT),
            "size": FOUNDER_CHECKPOINT.stat().st_size,
            "mtime_ns": FOUNDER_CHECKPOINT.stat().st_mtime_ns,
            "sha256": sha256_file(FOUNDER_CHECKPOINT),
        },
        "ours_tree_outside_ablation_v1": file_metadata_digest(
            OURS_ROOT,
            exclusions=(ROOT,),
        ),
        "scope_note": (
            "The manifest covers the supplied reference source, all PTB-XL 1.0.3 "
            "file metadata plus full hashes of both metadata CSVs, the ECGFounder "
            "checkpoint and the organized src tree, excluding run outputs."
        ),
    }


def main() -> None:
    args = parse_args()
    cache_environment()
    state_dir = ensure_dir(ROOT / "state")
    before_path = state_dir / "integrity_before.json"
    if args.mode == "snapshot":
        if before_path.exists() and not args.force:
            print(f"Using existing integrity snapshot: {before_path}")
            return
        payload = make_snapshot()
        atomic_write_json(before_path, payload)
        print(f"INTEGRITY_SNAPSHOT_READY={before_path}")
        return

    if not before_path.is_file():
        raise FileNotFoundError(f"Integrity baseline missing: {before_path}")
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = make_snapshot()
    keys = [
        "reference_src_metadata",
        "reference_src_text_content",
        "ptbxl_metadata",
        "ptbxl_database_csv_sha256",
        "ptbxl_statements_csv_sha256",
        "ecgfounder_checkpoint",
        "ours_tree_outside_ablation_v1",
    ]
    comparisons = {
        key: {
            "unchanged": before.get(key) == after.get(key),
            "before": before.get(key),
            "after": after.get(key),
        }
        for key in keys
    }
    unchanged = all(item["unchanged"] for item in comparisons.values())
    report = {
        "status": "pass" if unchanged else "fail",
        "all_scoped_references_unchanged": unchanged,
        "comparisons": comparisons,
        "scope_note": after["scope_note"],
    }
    report_path = state_dir / "integrity_report.json"
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not unchanged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
