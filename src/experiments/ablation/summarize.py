#!/usr/bin/env python3
"""Rebuild all tabular and Markdown reports from saved per-fold artifacts."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import csv
import json
import math
import re
from collections import defaultdict
from statistics import mean, stdev

from experiment_config import (
    CATEGORIES, ENCODERS, NONINFERIORITY_MARGIN, RESULT_DIR, ROOT,
    all_configs, canonical_config, canonical_configs,
)
from runtime_utils import (
    atomic_write_csv, atomic_write_json, atomic_write_text,
    cache_environment, ensure_dir,
)


METRICS = (
    "validation_macro_auroc", "validation_micro_auroc",
    "validation_macro_f1", "validation_micro_f1",
    "test_macro_auroc", "test_micro_auroc",
    "test_macro_f1", "test_micro_f1",
)
COSTS = (
    "total_parameters", "trainable_parameters", "model_parameter_bytes_fp32",
    "saved_checkpoint_bytes", "mean_epoch_training_seconds",
    "total_epoch_training_seconds", "peak_gpu_memory_allocated_bytes",
    "inference_latency_ms_fixed_batch", "inference_latency_ms_single_sample",
    "inference_throughput_samples_per_second", "flops_per_sample",
    "macs_per_sample_approx",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ok(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def fnum(value, digits=6):
    return f"{float(value):.{digits}f}" if ok(value) else "NA"


def fint(value):
    return f"{int(round(float(value))):,}" if ok(value) else "NA"


def stats(values):
    values = [float(value) for value in values if ok(value)]
    if not values:
        return float("nan"), float("nan")
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def read_fold(config, fold):
    directory = config.result_dir / f"fold_{fold}"
    required = ("complete.json", "metrics.json", "cost.json", "config.json",
                "history.csv", "best_model.pt")
    if not all((directory / item).exists() for item in required):
        return None
    metrics, cost = load(directory / "metrics.json"), load(directory / "cost.json")
    fixed = cost.get("inference", {}).get("fixed_batch", {})
    single = cost.get("inference", {}).get("single_sample", {})
    flops = cost.get("flops", {})
    row = {
        "job_id": config.job_id, "canonical_job_id": canonical_config(config).job_id,
        "fold": fold, "best_validation_epoch": metrics.get("best_validation_epoch"),
        **{key: metrics.get(key) for key in METRICS},
        "total_parameters": cost.get("total_parameters"),
        "trainable_parameters": cost.get("trainable_parameters"),
        "model_parameter_bytes_fp32": cost.get("model_parameter_bytes_fp32"),
        "saved_checkpoint_bytes": cost.get("saved_checkpoint_bytes"),
        "mean_epoch_training_seconds": cost.get("mean_epoch_training_seconds"),
        "total_epoch_training_seconds": cost.get("total_epoch_training_seconds"),
        "peak_gpu_memory_allocated_bytes": cost.get("peak_gpu_memory_allocated_bytes"),
        "inference_latency_ms_fixed_batch": fixed.get("latency_ms_per_batch"),
        "inference_latency_ms_single_sample": single.get("latency_ms_per_batch"),
        "inference_throughput_samples_per_second": fixed.get("throughput_samples_per_second"),
        "flops_per_sample": flops.get("flops_per_sample"),
        "macs_per_sample_approx": flops.get("macs_per_sample_approx"),
    }
    return row


def collect():
    return {
        config.job_id: [
            row for fold in range(1, 6)
            if (row := read_fold(config, fold)) is not None
        ]
        for config in all_configs()
    }


def make_summary(config, rows):
    result = {
        "job_id": config.job_id, "canonical_job_id": canonical_config(config).job_id,
        "category": config.category, "encoder": config.encoder, "name": config.name,
        "study_axis": config.study_axis, "study_value": config.study_value,
        "completed_folds": len(rows), "is_baseline": config.is_baseline,
        "patch_size": config.patch_size, "s3_layers": config.s3_layers,
        "s3_multiplier": config.s3_multiplier,
        "transformer_depth": config.transformer_depth,
        "attention_heads": config.attention_heads,
        "embedding_dim": config.embedding_dim,
        "number_of_patches": config.number_of_patches,
    }
    for key in (*METRICS, *COSTS, "best_validation_epoch"):
        result[f"{key}_mean"], result[f"{key}_std"] = stats(
            [row.get(key) for row in rows]
        )
    return result


def add_deltas(summary, baseline):
    for key in METRICS:
        current = summary.get(f"{key}_mean")
        reference = baseline.get(f"{key}_mean") if baseline else None
        summary[f"{key}_baseline_mean"] = reference
        summary[f"{key}_absolute_change"] = (
            float(current) - float(reference) if ok(current) and ok(reference)
            else float("nan")
        )


def write_class_summary(config):
    grouped = defaultdict(list)
    for fold in range(1, 6):
        path = config.result_dir / f"fold_{fold}" / "per_class_metrics.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                grouped[(row["split"], row["class_index"], row["class_name"])].append(row)
    output = []
    for (split, index, name), rows in sorted(grouped.items()):
        auroc = stats([row["auroc"] for row in rows])
        f1 = stats([row["f1"] for row in rows])
        threshold = stats([row["threshold"] for row in rows])
        output.append({
            "split": split, "class_index": index, "class_name": name,
            "n_folds": len(rows), "auroc_mean": auroc[0], "auroc_std": auroc[1],
            "f1_mean": f1[0], "f1_std": f1[1],
            "threshold_mean": threshold[0], "threshold_std": threshold[1],
        })
    atomic_write_csv(
        config.result_dir / "per_class_summary.csv", output,
        fieldnames=("split", "class_index", "class_name", "n_folds",
                    "auroc_mean", "auroc_std", "f1_mean", "f1_std",
                    "threshold_mean", "threshold_std"),
    )


def write_config_tables(config, rows, summary, baseline_rows):
    atomic_write_csv(
        config.result_dir / "fold_metrics.csv", rows,
        fieldnames=("job_id", "canonical_job_id", "fold",
                    "best_validation_epoch", *METRICS, *COSTS),
    )
    tidy = [{
        "metric": key, "n_folds": len(rows),
        "mean": summary.get(f"{key}_mean"), "std": summary.get(f"{key}_std"),
        "baseline_mean": summary.get(f"{key}_baseline_mean"),
        "absolute_change": summary.get(f"{key}_absolute_change"),
    } for key in (*METRICS, *COSTS, "best_validation_epoch")]
    atomic_write_csv(
        config.result_dir / "summary.csv", tidy,
        fieldnames=("metric", "n_folds", "mean", "std",
                    "baseline_mean", "absolute_change"),
    )
    baseline = {int(row["fold"]): row for row in baseline_rows}
    paired = []
    for row in rows:
        reference = baseline.get(int(row["fold"]))
        for key in METRICS:
            paired.append({
                "fold": row["fold"], "metric": key,
                "configuration_value": row.get(key),
                "baseline_value": reference.get(key) if reference else None,
                "paired_difference": (
                    float(row[key]) - float(reference[key])
                    if reference and ok(row.get(key)) and ok(reference.get(key))
                    else float("nan")
                ),
            })
    atomic_write_csv(
        config.result_dir / "paired_differences.csv", paired,
        fieldnames=("fold", "metric", "configuration_value",
                    "baseline_value", "paired_difference"),
    )
    write_class_summary(config)


def failures(config):
    result = []
    canonical = canonical_config(config)
    for fold in range(1, 6):
        directory = canonical.result_dir / f"fold_{fold}"
        path = directory / "failure.json"
        if path.is_file() and not (directory / "complete.json").is_file():
            failure = load(path)
            result.append(f"fold {fold}: {failure.get('error_type')}: {failure.get('error')}")
    return result


def hypothesis(category):
    return {
        "P": "分块大小控制局部时间分辨率与 Transformer token 数量的权衡。",
        "S3": "S3 层数或分段倍增系数控制局部重排与全局时序保持的权衡。",
        "Transformer": "Transformer 深度或注意力头数控制全局依赖容量及计算代价。",
        "D": "嵌入维度控制编码容量、过拟合风险与部署成本。",
    }[category]


def frontier(rows):
    rows = [row for row in rows if row["completed_folds"] == 5
            and ok(row.get("validation_macro_auroc_mean"))
            and ok(row.get("inference_latency_ms_single_sample_mean"))
            and ok(row.get("trainable_parameters_mean"))]
    output = []
    for candidate in rows:
        dominated = any(
            other is not candidate
            and float(other["validation_macro_auroc_mean"]) >= float(candidate["validation_macro_auroc_mean"])
            and float(other["inference_latency_ms_single_sample_mean"]) <= float(candidate["inference_latency_ms_single_sample_mean"])
            and float(other["trainable_parameters_mean"]) <= float(candidate["trainable_parameters_mean"])
            and (
                float(other["validation_macro_auroc_mean"]) > float(candidate["validation_macro_auroc_mean"])
                or float(other["inference_latency_ms_single_sample_mean"]) < float(candidate["inference_latency_ms_single_sample_mean"])
                or float(other["trainable_parameters_mean"]) < float(candidate["trainable_parameters_mean"])
            )
            for other in rows
        )
        if not dominated:
            output.append(candidate)
    return output


def select(rows, baseline):
    complete = [row for row in rows if row["completed_folds"] == 5
                and ok(row.get("validation_macro_auroc_mean"))]
    if not complete or not baseline or baseline["completed_folds"] != 5:
        return None, None, []
    best = max(complete, key=lambda row: float(row["validation_macro_auroc_mean"]))
    eligible = [row for row in complete
                if float(row["validation_macro_auroc_mean"])
                >= float(baseline["validation_macro_auroc_mean"]) - NONINFERIORITY_MARGIN]
    def cost(row):
        return (
            float(row["flops_per_sample_mean"]) if ok(row.get("flops_per_sample_mean")) else math.inf,
            float(row["inference_latency_ms_single_sample_mean"]) if ok(row.get("inference_latency_ms_single_sample_mean")) else math.inf,
            float(row["trainable_parameters_mean"]) if ok(row.get("trainable_parameters_mean")) else math.inf,
        )
    return best, min(eligible, key=cost) if eligible else None, frontier(complete)


def config_document(config, rows, summary):
    canonical = canonical_config(config)
    lines = [
        f"# {config.job_id}", "", "## 实验目的和假设", "", hypothesis(config.category),
        "", "## 模型结构及唯一改动", "",
        f"- 研究轴 `{config.study_axis}`={config.study_value}；编码器 {config.encoder}。",
        f"- P={config.patch_size}，S3 L={config.s3_layers}/R={config.s3_multiplier}，depth={config.transformer_depth}，heads={config.attention_heads}，D={config.embedding_dim}。",
        f"- Patch 数量 {config.number_of_patches}；S3 分段 {config.requested_segments}。",
        "", "## 数据处理、五折与超参数", "",
        "- PTB-XL 100 Hz、10 秒、12 导联、23 类；validation/test=1/2、3/4、5/6、7/8、9/10。",
        "- 1000 个有效采样点右补至 1024，结构 mask 排除补齐区域。",
        "- 有效 batch size 64；30 epoch；验证 Macro AUROC 保存最佳模型；阈值仅由验证集选择。",
        "", "## 运行命令", "",
        f"`python src/experiments/ablation/train_fold.py --job-id {canonical.job_id} --fold <1..5> --device cuda:0`",
    ]
    if canonical.job_id != config.job_id:
        lines += ["", f"该目录复用完全相同的规范配置 `{canonical.job_id}`。"]
    lines += [
        "", "## 每折训练过程与结果", "",
        "| Fold | Best epoch | Val Macro AUROC | Test Macro AUROC | Test Macro F1 | GPU MiB | Latency ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['fold']} | {fint(row['best_validation_epoch'])} | "
            f"{fnum(row['validation_macro_auroc'])} | {fnum(row['test_macro_auroc'])} | "
            f"{fnum(row['test_macro_f1'])} | "
            f"{fnum(float(row['peak_gpu_memory_allocated_bytes'])/2**20, 2)} | "
            f"{fnum(row['inference_latency_ms_single_sample'], 3)} |"
        )
    if not rows:
        lines.append("| — | — | — | — | — | — | — |")
    memory = summary.get("peak_gpu_memory_allocated_bytes_mean")
    lines += [
        "", "## 五折均值、标准差与计算成本", "",
        f"- 完成 {len(rows)}/5 折。",
        f"- Validation Macro AUROC：{fnum(summary.get('validation_macro_auroc_mean'))} ± {fnum(summary.get('validation_macro_auroc_std'))}。",
        f"- Test Macro/Micro AUROC：{fnum(summary.get('test_macro_auroc_mean'))} ± {fnum(summary.get('test_macro_auroc_std'))} / {fnum(summary.get('test_micro_auroc_mean'))} ± {fnum(summary.get('test_micro_auroc_std'))}。",
        f"- Test Macro/Micro F1：{fnum(summary.get('test_macro_f1_mean'))} ± {fnum(summary.get('test_macro_f1_std'))} / {fnum(summary.get('test_micro_f1_mean'))} ± {fnum(summary.get('test_micro_f1_std'))}。",
        f"- 总/可训练参数：{fint(summary.get('total_parameters_mean'))} / {fint(summary.get('trainable_parameters_mean'))}。",
        f"- 单 epoch：{fnum(summary.get('mean_epoch_training_seconds_mean'),2)} s；峰值显存：{fnum(float(memory)/2**20 if ok(memory) else None,2)} MiB。",
        f"- 单样本延迟：{fnum(summary.get('inference_latency_ms_single_sample_mean'),3)} ms；吞吐量：{fnum(summary.get('inference_throughput_samples_per_second_mean'),2)} samples/s。",
        "", "## 异常、失败及重试", "",
    ]
    lines += [f"- {item}" for item in failures(config)] or ["- 无未解决失败记录。"]
    lines += [
        "", "## 结果分析和结论", "",
        (
            f"相对基线的验证 Macro AUROC 绝对变化为 {fnum(summary.get('validation_macro_auroc_absolute_change'))}；测试集未参与选择。"
            if len(rows) == 5 else "五折尚未完成，暂不生成性能结论。"
        ), "",
    ]
    return "\n".join(lines)


def group_document(category, encoder, rows, baseline):
    best, minimum, pareto = select(rows, baseline)
    lines = [
        f"# {category} 消融 — {encoder}", "", "## 实验目的和假设", "",
        hypothesis(category), "", "## 统一协议", "",
        "- 数据、五折、随机种子、缺失增强、固定缺失版式和评价方法保持一致。",
        "- 最低有效配置：验证 Macro AUROC 均值不低于基线减 0.01，并依次最小化 FLOPs、延迟和参数量。",
        "- Pareto 同时最大化验证 Macro AUROC并最小化延迟与可训练参数量。",
        "", "## 统一结果表", "",
        "| 配置 | 折 | Val Macro AUROC | Δ baseline | Test Macro AUROC | Test Macro F1 | Params | Latency ms | FLOPs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['completed_folds']}/5 | "
            f"{fnum(row.get('validation_macro_auroc_mean'))} ± {fnum(row.get('validation_macro_auroc_std'))} | "
            f"{fnum(row.get('validation_macro_auroc_absolute_change'))} | "
            f"{fnum(row.get('test_macro_auroc_mean'))} | {fnum(row.get('test_macro_f1_mean'))} | "
            f"{fint(row.get('trainable_parameters_mean'))} | "
            f"{fnum(row.get('inference_latency_ms_single_sample_mean'),3)} | "
            f"{fint(row.get('flops_per_sample_mean'))} |"
        )
    lines += [
        "", "## 选择与结论", "",
        f"- 最佳性能：{best['name'] if best else '待完成'}。",
        f"- 最低有效：{minimum['name'] if minimum else '待完成'}。",
        "- Pareto：" + ("、".join(row["name"] for row in pareto) if pareto else "待完成") + "。",
        "- 配置选择只使用验证指标和计算成本；测试指标仅作无偏报告。", "",
        "## 异常、失败及重试", "",
    ]
    unresolved = []
    for config in all_configs():
        if config.category == category and config.encoder == encoder:
            unresolved += [f"{config.name}: {item}" for item in failures(config)]
    lines += [f"- {item}" for item in unresolved] or ["- 无未解决失败记录。"]
    return "\n".join(lines) + "\n"


def consistency(rows):
    root = paths.OUTPUT / "training/logs"
    pv = re.compile(r"validation_macro_auroc_23classes=([0-9.]+)")
    pt = re.compile(r"test_macro_auroc_23classes=([0-9.]+)")
    output = []
    for encoder in ENCODERS:
        new = {int(row["fold"]): row for row in rows[f"P/{encoder}/P64"]}
        for fold in range(1, 6):
            path = root / f"{encoder.lower()}_{fold}fold.log"
            old_v = old_t = float("nan")
            if path.is_file():
                text = path.read_text(encoding="utf-8", errors="replace")
                vm, tm = pv.findall(text), pt.findall(text)
                old_v, old_t = (float(vm[-1]) if vm else float("nan"),
                                float(tm[-1]) if tm else float("nan"))
            current = new.get(fold, {})
            output.append({
                "encoder": encoder, "fold": fold,
                "legacy_protocol": "P64, 15 patches/960 samples, final epoch",
                "new_protocol": "P64, 16 patches/1000+24 mask, best validation epoch",
                "legacy_validation_macro_auroc": old_v,
                "new_validation_macro_auroc": current.get("validation_macro_auroc"),
                "validation_absolute_difference": (
                    float(current["validation_macro_auroc"])-old_v
                    if current and ok(old_v) else float("nan")
                ),
                "legacy_test_macro_auroc": old_t,
                "new_test_macro_auroc": current.get("test_macro_auroc"),
                "test_absolute_difference": (
                    float(current["test_macro_auroc"])-old_t
                    if current and ok(old_t) else float("nan")
                ),
            })
    return output


def root_document(summaries, progress, consistency_rows):
    lines = [
        "# PatchECG 系统性消融实验", "", "## 状态", "",
        f"- 已完成唯一折任务：{progress['folds_complete']}/{progress['unique_fold_jobs']}；未解决失败：{progress['unresolved_failures']}。",
        "- 所有数字由逐折 JSON/CSV 自动生成。", "", "## 统一结果表", "",
        "| 类别 | 编码器 | 配置 | 折 | Val Macro AUROC | Test Macro AUROC | Test Macro F1 | Params | Latency ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['category']} | {row['encoder']} | {row['name']} | {row['completed_folds']}/5 | "
            f"{fnum(row.get('validation_macro_auroc_mean'))} | {fnum(row.get('test_macro_auroc_mean'))} | "
            f"{fnum(row.get('test_macro_f1_mean'))} | {fint(row.get('trainable_parameters_mean'))} | "
            f"{fnum(row.get('inference_latency_ms_single_sample_mean'),3)} |"
        )
    canonical_ids = {config.job_id for config in canonical_configs()}
    canonical_rows = [row for row in summaries if row["job_id"] in canonical_ids]
    lines += ["", "## 性能—效率、最低有效和部署配置", ""]
    for encoder in ENCODERS:
        subset = [row for row in canonical_rows if row["encoder"] == encoder]
        baseline = next((row for row in subset if row["job_id"] == f"P/{encoder}/P64"), None)
        best, minimum, pareto = select(subset, baseline)
        eligible = [
            row for row in subset if best and row["completed_folds"] == 5
            and float(row["validation_macro_auroc_mean"]) >= float(best["validation_macro_auroc_mean"])-NONINFERIORITY_MARGIN
            and ok(row.get("inference_latency_ms_single_sample_mean"))
        ]
        deployment = min(eligible, key=lambda row: float(row["inference_latency_ms_single_sample_mean"])) if eligible else None
        lines.append(
            f"- {encoder}：最佳 {best['job_id'] if best else '待完成'}；最低有效 "
            f"{minimum['job_id'] if minimum else '待完成'}；部署推荐 "
            f"{deployment['job_id'] if deployment else '待完成'}；Pareto "
            f"{'、'.join(row['job_id'] for row in pareto) if pareto else '待完成'}。"
        )
    lines += [
        "", "## P=64 既有结果一致性检查", "",
        "旧协议截取 960 点并报告最终 epoch；新协议保留 1000 点、补齐 1024 并报告验证最佳 epoch。因此比较用于趋势核验。",
        "", "| Encoder | Fold | Legacy test AUROC | New test AUROC | Difference |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in consistency_rows:
        lines.append(
            f"| {row['encoder']} | {row['fold']} | {fnum(row['legacy_test_macro_auroc'])} | "
            f"{fnum(row['new_test_macro_auroc'])} | {fnum(row['test_absolute_difference'])} |"
        )
    complete = progress["folds_complete"] == progress["unique_fold_jobs"]
    lines += [
        "", "## 审稿回复和论文结论", "",
        (
            "全部配置已按验证集完成选择；测试折只用于最终无偏报告。"
            if complete else "五折尚未全部完成，不生成结论性数字。"
        ), "", "## 入口", "",
        "- 训练入口：`python -B src/experiments/ablation/run_ablation.py --mode train --gpus 0`",
        "- 仅汇总：`python -B src/experiments/ablation/summarize.py`",
        "- 状态：`python -B src/experiments/ablation/run_ablation.py --mode status`",
        "- 重试：`python -B src/experiments/ablation/run_ablation.py --mode retry-failed --gpus 0`", "",
    ]
    return "\n".join(lines)


def main():
    cache_environment()
    rows = collect()
    summaries = {config.job_id: make_summary(config, rows[config.job_id])
                 for config in all_configs()}
    for config in all_configs():
        add_deltas(summaries[config.job_id], summaries.get(f"P/{config.encoder}/P64"))
    for config in all_configs():
        write_config_tables(config, rows[config.job_id], summaries[config.job_id],
                            rows[f"P/{config.encoder}/P64"])
        atomic_write_text(config.result_dir / "EXPERIMENT.md",
                          config_document(config, rows[config.job_id], summaries[config.job_id]))
    summary_rows = [summaries[config.job_id] for config in all_configs()]
    atomic_write_csv(RESULT_DIR / "all_config_summary.csv", summary_rows,
                     fieldnames=list(summary_rows[0].keys()))
    for category in CATEGORIES:
        for encoder in ENCODERS:
            group = [summaries[config.job_id] for config in all_configs()
                     if config.category == category and config.encoder == encoder]
            directory = ensure_dir(RESULT_DIR / category / encoder)
            atomic_write_csv(directory / "all_config_summary.csv", group,
                             fieldnames=list(group[0].keys()))
            atomic_write_text(directory / "EXPERIMENT.md",
                              group_document(category, encoder, group,
                                             summaries.get(f"P/{encoder}/P64")))
    check_rows = consistency(rows)
    atomic_write_csv(RESULT_DIR / "baseline_consistency.csv", check_rows,
                     fieldnames=list(check_rows[0].keys()))
    canonical_ids = {config.job_id for config in canonical_configs()}
    progress = {
        "unique_configs": len(canonical_ids),
        "unique_fold_jobs": len(canonical_ids)*5,
        "folds_complete": sum(len(rows[job]) for job in canonical_ids),
        "unresolved_failures": sum(len(failures(config)) for config in canonical_configs()),
    }
    atomic_write_json(ROOT / "state" / "summary_status.json", progress)
    atomic_write_text(ROOT / "EXPERIMENTS.md",
                      root_document(summary_rows, progress, check_rows))
    print(json.dumps(progress, indent=2, ensure_ascii=False))
    print(f"SUMMARY_REGENERATED={ROOT / 'EXPERIMENTS.md'}")


if __name__ == "__main__":
    main()
