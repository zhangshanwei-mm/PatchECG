# 实验运行指南

在 `PatchECG/` 目录、已激活的 `cinc` 环境中运行。下面的命令沿用[根目录说明](../../README.md)设置的绝对路径 `PATCHECG_OUTPUT` 与 `PATCHECG_PTBXL`。每个实验单独启动 Python 进程，避免不同方法中的同名模块互相覆盖。示例的 `cuda:0` 指当前可见的第一张卡，需按可用资源指定。

## 输入和输出

| 变量 | 用途 | 服务器上的来源或默认位置 |
| --- | --- | --- |
| `PATCHECG_ARCHIVE` | 原工作区，仅作输入参照 | 项目上一级 `cinc/` |
| `PATCHECG_OUTPUT` | 新实验输出根目录 | 默认 `PatchECG/runs/`，建议使用项目外的新目录 |
| `PATCHECG_PTBXL` | WFDB 原始数据和标签字典 | `../../data/2024cinc/ptb-xl/physionet.org/files/ptb-xl/1.0.3` |
| `PATCHECG_CACHE` | 对照、遮挡与 AF 推理的公共缓存 | 原缓存 `../other-baseline/brits/cache/ptbxl`，新建时默认在输出目录的 `baseline/brits/cache/ptbxl` |
| `PATCHECG_CHECKPOINTS` | 3 种 PatchEncoder 的模型根目录 | 新训练默认在输出目录的 `training/` |
| `PATCHECG_FOUNDER` | ECGFounder 预训练权重目录 | `../../ECG_founder/ECGFounder-master/checkpoint` |
| `PATCHECG_PM_CSV` | PM 主索引 | `../data/pmcardio_ecg_image_database_extracted/data.csv` |
| `PATCHECG_CHAOYANG` | 朝阳 3 份 HDF5 所在目录 | `../ours/data` |
| `PATCHECG_AF_CHECKPOINTS` | 朝阳重评使用的分类器 | 新训练默认在输出目录的 `chaoyang/checkpoints` |
| `PATCHECG_BASELINE_MODELS` | BRITS、GRU-D 和传统 SAITS 外部检查点根目录 | 默认在输出目录的 `baseline/` |
| `PATCHECG_SAITS` | 单独覆盖传统 SAITS 检查点 | 与图 7、8 各自的分折插补器分开使用 |

训练缓存包含 `signals.npy`、`labels.npy` 和 `strat_folds.npy`。推理公共缓存使用 `diagnostic_labels.npy`、`af_labels.npy` 和 `ecg_ids.npy` 等文件。两套缓存字段不同。新建公共缓存可运行 `python -B baseline/brits/src/prepare_cache.py`。复用服务器已有缓存只需执行下面的命令。

```bash
export PATCHECG_CACHE="$PWD/../other-baseline/brits/cache/ptbxl"
```

## PTB-XL 布局、遮挡和数字化

[固定模型推理指南](missingness/README.md)给出图 5–8 及表 2 的命令。重训时将 `--fold` 或位置参数依次设为 1 至 5。下面以第 1 个划分为例。

```bash
python -B src/experiments/missingness/train_models.py --model medformer --fold 1 --device cuda:0
python -B src/experiments/missingness/train_models.py --model timexer --fold 1 --device cuda:0
python -B baseline/SimMTM1000/train1000.py 1
python -B baseline/SimMTM1000/train_saits8.py 1
```

SimMTM1000 的训练和重建版 SAITS 需要 CUDA，后者使用 BF16。训练脚本中保留的 178 点 SimMTM 选项用于旧版实验。图 5–8 的正式复算请使用 [1,000 点版本](../../baseline/SimMTM1000/)及 [Bootstrap 入口](../statistics/ptbxl/README.md)。图 8 的输入整理还要读取 `from_picture_to_signal.h5`。原工作区未提供从任意新图像自动生成该特定 HDF5 映射的通用脚本。

## PM-ECG-ID

训练候选的设置见 [train_pm.py](../training/train_pm.py)，默认使用 `mixed75_weighted_bce_norm`。该设置使用种子 37 加划分编号、75% 布局增强、加权 BCE 与余弦学习率。训练选择时仅使用内部验证集。运行五个划分后，指定候选目录及 `--variant net1d` 即可评估。

```bash
cache="$PWD/../ours/Ablation/Ablation_v1/cache/ptbxl"
for f in 1 2 3 4 5; do
  python -B src/training/train_pm.py --fold "$f" --cache-dir "$cache" --device cuda:0
done
python -B src/experiments/pm/run_saved.py Ours --device cuda:0 \
  --model-root "$PATCHECG_OUTPUT/training/.net1d_tuning/candidates/mixed75_weighted_bce_norm" \
  --variant net1d
```

已有权重时可直接使用下面的入口。每种方法均取 5 个已训练模型的预测。

```bash
python -B src/experiments/pm/run_saved.py Ours --model-root ../ours/src/our-modules-patchencoder-PM-v2
python -B src/experiments/pm/run_saved.py BRITS --model-root ../other-baseline/brits
python -B src/experiments/pm/run_saved.py GRU-D --model-root ../other-baseline/grud
```

另三种信号模型用 `python -B src/experiments/pm/run_training.py Medformer 1`，方法还可选 `TimeXer`、`SimMTM`。SimMTM 共享一个分类器，分别处理零填补、KNN、SAITS。使用旧 SAITS 时，设置 `PATCHECG_BASELINE_MODELS="$PWD/../baseline"`，并在[对照方法索引](../../baseline/README.md)核对依赖。

```bash
python -B baseline/image/CeZIS-Physionet2024/code/evaluate_external.py \
  --dataset pm --model cezis --output-root "$PATCHECG_OUTPUT/revision/PM/table/CeZIS-ConvNeXt"
python -B baseline/image/PhysionetChallenge2024-Dsail-Nyeri/code/evaluate_external.py \
  --dataset pm --model dsail --output-root "$PATCHECG_OUTPUT/revision/PM/table/DSAIL-EfficientNet-B5"
```

图像入口默认从原图像方法目录读取各自权重，迁移时用 `--repo-root` 指定资源目录。DSAIL 还需要 `timm`。以上入口面向复现实验，会产生新的权重或逐样本预测。仅复算现有统计时请运行[外部队列统计](../statistics/external/README.md)。

## 朝阳 AF 外部验证

[训练程序](chaoyang/train_models.py)在 PTB-XL 上拟合 AF 二分类器。可用方法有 `patchecg`、`ecgfounder`、`timexer`、`medformer`、`simmtm`，例如 `python -B src/experiments/chaoyang/train_models.py --model patchecg --fold 1 --device cuda:0`。BRITS 和 GRU-D 使用各自训练入口。原服务器已有权重时，以下命令可单独复评第 1 个划分。不要将归档检查点目录设为新训练的输出。

```bash
export PATCHECG_AF_CHECKPOINTS="$PWD/../ours/eva/ex-chaoyang/checkpoints"
export PATCHECG_BASELINE_MODELS="$PWD/../other-baseline"
export PATCHECG_SAITS="$PWD/../baseline/SAITS-main/NIPS_results/ptb_SAITS_base/models/2025-02-05_T18:51:50/model_trainStep_2555_valStep_365_imputationMAE_0.0149"
python -B src/experiments/chaoyang/reassess.py patchecg --fold 1 --device cuda:0
```

省略 `--fold` 可评估全部五个模型。`--scale` 将输入除以 1,000，只用于量纲敏感性分析，结果在单独目录中。评估使用内部验证阈值。归档中的 400 条 ECG 不能视作 400 位可确认身份的独立患者。新 PM 和朝阳推理全部完成后，可对 `--revision "$PATCHECG_OUTPUT/revision"` 使用统计入口，去掉针对旧归档的 `--verify`。

## 消融与计算成本

[配置矩阵](ablation/experiment_config.py)对 patch 长度、S3 深度和分段倍数、Transformer 深度、注意力头数、隐藏维度逐项修改。75 个展示位置合并为 60 个唯一配置。完整训练为 300 个任务。以下 `--gpus 0` 只使用指定的一张卡，可按实际资源修改。

```bash
a=src/experiments/ablation
python -B "$a/setup_layout.py"
python -B "$a/integrity.py" snapshot
python -B "$a/prepare_cache.py"
python -B "$a/run_ablation.py" --mode status
python -B "$a/run_ablation.py" --mode smoke --gpus 0
python -B "$a/run_ablation.py" --mode train --gpus 0
python -B "$a/summarize.py"
python -B "$a/integrity.py" verify
python -B "$a/validate_results.py"
```

## 病例解释与医生标注

- [PM Gradient SHAP](explainability/run_pm_explainability.py)每类默认选取 20 个样本，目标为 NORM、LVH、STTC、IMI 和 CRBBB。可通过 `--checkpoint`、`--samples-per-label`、`--device` 自定义。
- [朝阳 Gradient SHAP](explainability/run_chaoyang_explainability.py)读取历史病例分析的第 29 轮权重，沿用该脚本先将缺失值置零、再生成第二通道的处理。用 `--plot 0 1` 选择绘图索引，`--limit` 只用于调试。病例分析不参与表 4 的阈值选择。
- [医生匹配指标](explainability/overlap.py)按表 5 的公式补写。输入 CSV 列为 `cohort,reader,case,ranked,selected`，最后两列为存有 patch 标识的 JSON 数组，分别按模型排序和医生选择提供。两者的标识与数据类型应一致。每个病例的 K 等于医生所选 patch 数，输出分队列、分医生的 Top-K 重合率与 Jaccard 指数的百分比均值和样本标准差。运行 `python -B src/experiments/explainability/overlap.py annotations.csv --out summary.csv`。需自行提供配对标注，程序不会推测病例对应关系。
