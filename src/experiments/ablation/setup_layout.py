#!/usr/bin/env python3
"""Create the requested directory topology and explicit baseline aliases."""

from __future__ import annotations

import json
import os
from pathlib import Path

from experiment_config import (
    BASELINE,
    CATEGORIES,
    ENCODERS,
    LOG_DIR,
    RESULT_DIR,
    ROOT,
    all_configs,
    aliases,
    canonical_config,
    canonical_configs,
)
from runtime_utils import (
    atomic_write_json,
    atomic_write_text,
    cache_environment,
    ensure_dir,
    require_inside_root,
)


def safe_relative_symlink(target: Path, link: Path) -> None:
    require_inside_root(link)
    require_inside_root(target)
    ensure_dir(link.parent)
    relative_target = os.path.relpath(target, link.parent)
    if link.is_symlink():
        if os.readlink(link) == relative_target:
            return
        link.unlink()
    elif link.exists():
        raise RuntimeError(f"Cannot replace non-symlink alias path: {link}")
    link.symlink_to(relative_target)


def pending_document(category: str, encoder: str) -> str:
    return f"""# {category} — {encoder}

本记录由汇总程序自动维护。实验尚未完成时仅报告进度，不填入任何推测数字。

- 消融类别：{category}
- 分块编码器：{encoder}
- 状态入口：`python src/experiments/ablation/run_ablation.py --mode status`
- 重新汇总入口：`python src/experiments/ablation/summarize.py`
- 配置、逐折指标、计算成本和失败记录将在对应文件生成后自动写入本页。
"""


def main() -> None:
    cache_environment()
    for directory in (
        ROOT / "log",
        ROOT / "result",
        ROOT / "cache",
        ROOT / "smoke",
        ROOT / "state",
    ):
        ensure_dir(directory)

    alias_map = aliases()
    requested_manifest = []
    for config in all_configs():
        canonical = canonical_config(config)
        config_dir = config.result_dir
        log_dir = config.log_dir
        ensure_dir(config_dir)
        ensure_dir(log_dir)
        alias_payload = {
            "requested_job_id": config.job_id,
            "canonical_job_id": canonical.job_id,
            "is_alias": config.job_id != canonical.job_id,
            "reason": (
                "Identical model/training signature is trained once; fold artifacts "
                "are linked to avoid duplicate GPU work and weight storage."
            ),
            "requested_config": config.as_dict(),
            "canonical_config": canonical.as_dict(),
        }
        atomic_write_json(config_dir / "config_manifest.json", alias_payload)
        if config.job_id != canonical.job_id:
            for fold in range(1, 6):
                safe_relative_symlink(
                    canonical.result_dir / f"fold_{fold}",
                    config_dir / f"fold_{fold}",
                )
                safe_relative_symlink(
                    canonical.log_dir / f"fold_{fold}.log",
                    log_dir / f"fold_{fold}.log",
                )
        requested_manifest.append(alias_payload)

    for category in CATEGORIES:
        for encoder in ENCODERS:
            category_dir = RESULT_DIR / category / encoder
            ensure_dir(category_dir)
            document = category_dir / "EXPERIMENT.md"
            if not document.exists():
                atomic_write_text(document, pending_document(category, encoder))

    root_document = ROOT / "EXPERIMENTS.md"
    if not root_document.exists():
        atomic_write_text(
            root_document,
            """# PatchECG 系统性消融实验

本文件由 `code/summarize.py` 从逐折结果自动生成。当前状态：等待实验结果。
""",
        )

    atomic_write_json(
        ROOT / "state" / "experiment_manifest.json",
        {
            "root": str(ROOT),
            "baseline": BASELINE,
            "requested_configuration_count": len(all_configs()),
            "unique_configuration_count": len(canonical_configs()),
            "requested_fold_jobs": len(all_configs()) * 5,
            "unique_fold_jobs": len(canonical_configs()) * 5,
            "aliases": alias_map,
            "configurations": requested_manifest,
        },
    )
    print(
        json.dumps(
            {
                "requested_configs": len(all_configs()),
                "unique_configs": len(canonical_configs()),
                "requested_fold_jobs": len(all_configs()) * 5,
                "unique_fold_jobs": len(canonical_configs()) * 5,
                "aliases": len(alias_map),
            },
            indent=2,
        ),
        flush=True,
    )
    print("LAYOUT_READY", flush=True)


if __name__ == "__main__":
    main()
