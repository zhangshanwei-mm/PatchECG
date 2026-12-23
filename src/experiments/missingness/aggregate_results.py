#!/usr/bin/env python3
"""Aggregate all fold-level outputs into the two requested Markdown reports."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np

from exp_common import (
    EXPECTED_COUNTS,
    LABELS,
    MODEL_NAMES,
    RESULT_ROOT,
    RESULT_TEMP,
    assert_allowed_write,
    condition_output_paths,
    ensure_allowed_directories,
    experiment_conditions,
)


REPORT_PATHS = {
    "spatial_blackout": RESULT_ROOT
    / "correlated_spatial_blackout"
    / "correlated_spatial_blackout_5fold.md",
    "whole_lead_missing": RESULT_ROOT
    / "random_whole_lead_missing"
    / "random_whole_lead_missing_5fold.md",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=tuple(REPORT_PATHS),
        default=tuple(REPORT_PATHS),
    )
    return parser.parse_args()


def load_result(experiment: str, model: str, fold: int, condition: int) -> Dict:
    json_path, npz_path = condition_output_paths(experiment, model, fold, condition)
    if not json_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(
            f"Missing result for {experiment}, {model}, fold {fold}, "
            f"condition {condition}: {json_path}, {npz_path}"
        )
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("model") != model or int(payload.get("fold", -1)) != fold:
        raise ValueError(f"Result metadata mismatch: {json_path}")
    if int(payload.get("condition", -1)) != condition:
        raise ValueError(f"Condition metadata mismatch: {json_path}")
    return payload


def fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def fmt_mean_std(values: Sequence[float], digits: int = 4) -> str:
    array = np.asarray(values, dtype=np.float64)
    return f"{array.mean():.{digits}f} ± {array.std(ddof=1):.{digits}f}"


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> List[str]:
    lines = [
        "| " + " | ".join(str(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |" for row in rows
    )
    return lines


def load_all(experiment: str):
    conditions = experiment_conditions(experiment)
    records: Dict[Tuple[str, int, int], Dict] = {}
    for model in MODEL_NAMES:
        for fold in range(1, 6):
            for condition in conditions:
                records[(model, fold, condition)] = load_result(
                    experiment, model, fold, condition
                )
    for fold in range(1, 6):
        for condition in conditions:
            checksums = {
                records[(model, fold, condition)]["mask"]["mask_sha256"]
                for model in MODEL_NAMES
            }
            if len(checksums) != 1:
                raise ValueError(
                    f"Models received different masks: {experiment}, fold={fold}, "
                    f"condition={condition}"
                )
    return records


def condition_label(experiment: str, condition: int) -> str:
    return f"{condition}%" if experiment == "spatial_blackout" else str(condition)


def setup_lines(experiment: str) -> List[str]:
    test_sizes = ", ".join(
        f"fold {fold}: {EXPECTED_COUNTS[fold][2]}"
        for fold in range(1, 6)
    )
    lines = [
        "## 实验设置",
        "",
        "本实验使用 PTB-XL 的 23 个 diagnostic subclass 标签，并沿用训练阶段的五组固定划分：验证/测试折依次为 (1,2)、(3,4)、(5,6)、(7,8) 和 (9,10)。每个模型只在对应的内部测试折上评估。测试样本数分别为 "
        + test_sizes
        + "。",
        "",
        "主指标为 23 个标签的 macro AUROC。表格中的 `mean ± std` 表示五折算术平均值与样本标准差（ddof=1）。每个样本、每个缺失强度的掩码由固定种子 20260929 和全局样本索引确定；十个模型在同一折、同一强度下接收完全相同的掩码。",
        "",
    ]
    if experiment == "spatial_blackout":
        lines.extend(
            [
                "每个样本生成一个连续矩形，矩形横跨连续时间点和至少两个相邻导联。矩形面积严格等于 12,000 个输入值的 10%、20%、…、80%；矩形高度从所有能够精确实现目标面积的导联数中确定，位置在时间轴和导联轴上独立平移。掩码值设为 NaN，再由每个模型原有的缺失值处理流程编码。",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "每个样本从 12 个导联中无放回抽取 1–11 个导联，并将所选导联的全部 1,000 个时间点设为 NaN。不同缺失数量使用独立的确定性随机抽样。",
                "",
            ]
        )
    lines.extend(
        [
            "our-Projection、our-Net1D、our-ECGFounder、BRITS 和 GRU-D 直接加载已有五折权重。缺少可复用五折权重的 SimMTM、Medformer 和 TimeXer 按其现有 PM-ECG-ID 评估脚本中的训练配置重训，权重保存在授权代码目录的 `temp/checkpoints` 下。SimMTM、SimMTM-KNN 和 SimMTM-SAITS 共用同一折的 SimMTM 分类器，仅缺失值处理不同。",
            "",
        ]
    )
    return lines


def main_table(records: Mapping, experiment: str) -> List[str]:
    conditions = experiment_conditions(experiment)
    headers = ["Model"] + [condition_label(experiment, c) for c in conditions]
    rows = []
    for model in MODEL_NAMES:
        row = [model]
        for condition in conditions:
            values = [
                records[(model, fold, condition)]["macro_auroc"]
                for fold in range(1, 6)
            ]
            row.append(fmt_mean_std(values))
        rows.append(row)
    return table(headers, rows)


def detailed_condition_tables(records: Mapping, experiment: str) -> List[str]:
    lines: List[str] = []
    for condition in experiment_conditions(experiment):
        label = condition_label(experiment, condition)
        suffix = "输入缺失" if experiment == "spatial_blackout" else "个完整导联缺失"
        lines.extend([f"### {label} {suffix}", ""])
        rows = []
        for model in MODEL_NAMES:
            values = [
                float(records[(model, fold, condition)]["macro_auroc"])
                for fold in range(1, 6)
            ]
            rows.append(
                [model]
                + [fmt(value) for value in values]
                + [fmt_mean_std(values)]
            )
        lines.extend(
            table(
                ["Model", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Mean ± Std"],
                rows,
            )
        )
        lines.append("")
        winner = max(
            MODEL_NAMES,
            key=lambda model: np.mean(
                [
                    records[(model, fold, condition)]["macro_auroc"]
                    for fold in range(1, 6)
                ]
            ),
        )
        winner_values = [
            records[(winner, fold, condition)]["macro_auroc"]
            for fold in range(1, 6)
        ]
        lines.extend(
            [
                f"**Takeaway.** 在该条件下，{winner} 的五折 macro AUROC 最高（{fmt_mean_std(winner_values)}）。",
                "",
            ]
        )
    return lines


def per_class_tables(records: Mapping, experiment: str) -> List[str]:
    lines: List[str] = []
    for condition in experiment_conditions(experiment):
        label = condition_label(experiment, condition)
        lines.extend([f"### 条件 {label}", ""])
        rows = []
        for class_index, class_name in enumerate(LABELS):
            row: List[object] = [class_name]
            for model in MODEL_NAMES:
                values = [
                    records[(model, fold, condition)]["per_class"][class_index]["auroc"]
                    for fold in range(1, 6)
                ]
                row.append(fmt_mean_std(values))
            rows.append(row)
        lines.extend(table(["Subclass"] + list(MODEL_NAMES), rows))
        lines.append("")
    return lines


def synthesis(records: Mapping, experiment: str) -> List[str]:
    conditions = experiment_conditions(experiment)
    average_scores = {}
    for model in MODEL_NAMES:
        values = [
            records[(model, fold, condition)]["macro_auroc"]
            for fold in range(1, 6)
            for condition in conditions
        ]
        average_scores[model] = float(np.mean(values))
    ranking = sorted(average_scores, key=average_scores.get, reverse=True)
    low, high = conditions[0], conditions[-1]
    rows = []
    for model in ranking:
        low_values = [
            records[(model, fold, low)]["macro_auroc"] for fold in range(1, 6)
        ]
        high_values = [
            records[(model, fold, high)]["macro_auroc"] for fold in range(1, 6)
        ]
        rows.append(
            [
                model,
                fmt(average_scores[model]),
                fmt_mean_std(low_values),
                fmt_mean_std(high_values),
                fmt(float(np.mean(high_values) - np.mean(low_values))),
            ]
        )
    condition_winners = []
    for condition in conditions:
        winner = max(
            MODEL_NAMES,
            key=lambda model: np.mean(
                [
                    records[(model, fold, condition)]["macro_auroc"]
                    for fold in range(1, 6)
                ]
            ),
        )
        condition_winners.append(winner)
    counts = Counter(condition_winners)
    dominant, wins = counts.most_common(1)[0]
    return [
        "## 跨强度汇总",
        "",
        *table(
            [
                "Model",
                "全部条件平均 AUROC",
                f"最低强度 ({condition_label(experiment, low)})",
                f"最高强度 ({condition_label(experiment, high)})",
                "最高−最低",
            ],
            rows,
        ),
        "",
        f"**Takeaway.** {ranking[0]} 在全部强度和五折上的平均 AUROC 最高（{fmt(average_scores[ranking[0]])}）。{dominant} 在 {len(conditions)} 个强度中的 {wins} 个取得最高五折均值。表中的“最高−最低”直接量化性能随缺失强度变化的方向和幅度。",
        "",
    ]


def write_report(experiment: str, records: Mapping) -> Path:
    if experiment == "spatial_blackout":
        title = "相关矩形遮挡下的五折评估结果"
        lead = "连续空间遮挡实验检验十种模型应对跨导联、跨时间相关缺失的能力。"
    else:
        title = "随机完整导联缺失下的五折评估结果"
        lead = "完整导联缺失实验检验十种模型在 1–11 个导联完全不可用时的诊断性能。"
    lines = [f"# {title}", "", lead, ""]
    lines.extend(setup_lines(experiment))
    lines.extend(["## 五折平均结果", ""])
    lines.extend(main_table(records, experiment))
    lines.append("")
    lines.extend(synthesis(records, experiment))
    lines.extend(["## 每个强度的五折结果", ""])
    lines.extend(detailed_condition_tables(records, experiment))
    lines.extend(["## 每个诊断亚类的五折 AUROC", ""])
    lines.append(
        "下列表格报告每个亚类在五折上的 `mean ± std`。全部逐折 AUROC、样本级标签和预测概率保存在 `result/temp/raw`。"
    )
    lines.append("")
    lines.extend(per_class_tables(records, experiment))
    lines.extend(
        [
            "## 可复核文件",
            "",
            f"本报告对应的逐条件 JSON 指标与 NPZ 预测位于 `{RESULT_TEMP / 'raw' / experiment}`。JSON 包含每折 macro AUROC、23 个亚类 AUROC、每类阳性/阴性样本数、掩码 SHA-256 和模型协议；NPZ 包含全局样本索引、ECG ID、标签与预测概率。",
            "",
        ]
    )
    path = assert_allowed_write(REPORT_PATHS[experiment])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


def main() -> None:
    args = parse_args()
    ensure_allowed_directories()
    for experiment in args.experiments:
        records = load_all(experiment)
        path = write_report(experiment, records)
        print(f"WROTE {path}", flush=True)


if __name__ == "__main__":
    main()
