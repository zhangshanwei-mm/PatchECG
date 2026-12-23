# 图 5–8 的固定模型推理

从 `PatchECG/` 运行 `predict.py`，每次选择一个图号、一个方法和一折。只需缓存、相应折的权重及图 8 的数字化输入。脚本复用本项目内的模型和掩码函数，输出可直接交给 [配对 Bootstrap](../../statistics/ptbxl/README.md)。

## 示例

以下路径对应服务器已有的实验资源。输出另存到新的预测目录，已有预测文件不会被覆盖。

```bash
export PATCHECG_CACHE=../other-baseline/brits/cache/ptbxl
export PATCHECG_CHECKPOINTS=../ours/src/our-modules-patchencoder-PM-v2
export PATCHECG_BASELINE_MODELS=../other-baseline

python -B src/experiments/missingness/predict.py \
  --figure 5 --method net1d --fold 1 --output ../new_predictions

python -B src/experiments/missingness/predict.py \
  --figure 8 --method saits --fold 1 --output ../new_predictions \
  --inputs ../statustics-2026-12-13/SimMTM1000/Figure8/method/inputs \
  --checkpoint ../statustics-2026-12-13/SimMTM1000/model/fold1.pt \
  --imputer ../statustics-2026-12-13/SimMTM1000/Figure8/method/saits/fold1.pt
```

- `--device` 默认 `cpu`，可改为 `cuda:0`。加 `--limit 3` 可在前三条记录上试运行，结果隔离到输出目录下的 `smoke/`。统计要求每个方法均有完整五折预测。
- `--checkpoint` 可显式指定每个方法的分类权重，未指定时按项目路径配置加载。不同折的权重须与 `--fold` 对应。请只加载可信的 PyTorch 权重。
- `--inputs` 指图 8 的逐折输入目录。也可以先运行 `python -B src/experiments/missingness/prepare8.py --h5 /path/to/from_picture_to_signal.h5`，再使用默认输入路径。数字化记录按原始行序、标签和波形相关性核对，HDF5 未提供显式 ECG ID。

| 方法参数 | 可用图号 | 推理设置 |
| --- | --- | --- |
| `net1d` | 5–8 | 使用观测值标准化，保留边界处部分可见的 patch |
| `projection`、`ecgfounder` | 6、7 | 分别使用投影层、ECGFounder 作为 PatchECG 编码器 |
| `medformer`、`timexer` | 5–8 | 保留训练振幅并将缺失处置零。历史权重在 `../ours/eva/ex-lead/code/temp/checkpoints/<方法>/foldN.pt` |
| `brits`、`grud` | 5–8 | 观测值标准化、缺失掩码和时间间隔 |
| `simmtm`、`knn`、`saits` | 5–8 | 共享每折 SimMTM 1,000 点分类器，分别使用零填补、训练折 5 近邻和分折 SAITS |

图 5 使用六种固定布局，再按原来的随机种子为每条记录选择一种布局。图 6 遮挡面积依次为 10% 至 80%，图 7 随机移除 1 至 11 条导联。图 8 一次生成带连续 II 导联和严格 3×4 两组预测。输出包含逐记录预测、标签和对齐键，需留在受控存储中。

图 5、6 归档的 SAITS 预测曾使用旧版分折插补器，原件在本次整理时未找到。这两图必须显式提供 `--imputer`。图 7、8 使用重新训练的逐折插补器。使用新权重重跑图 5、6 属于另一次推理，无法保证重现旧分数。直接复算已归档的置信区间无需插补器或其他模型权重。

## 核验范围

在服务器用第 1 折前三条记录对十种方法分别试跑了至少一幅图。相同 CPU、种子和掩码下，整理后的 Projection、Net1D（图 6 的 10% 遮挡）和 ECGFounder（图 7 的单导联缺失）与原推理代码的分数完全一致。

与归档的 GPU 分数相比，CPU 试跑的图 5 Net1D、图 6 Projection 和图 7 ECGFounder 分别出现约 0.00023、0.093 和 0.062 的最大绝对差。后两种模型的 S3 排序权重存在并列值，原实现的 `torch.argsort` 未指定稳定排序，跨设备排序差异是一个可能因素。本次未重跑 GPU 推理，不能确定全部偏差的来源。核对论文统计数值时使用归档的固定预测。

## 表 2 的三种编码器

下列命令对三种编码器使用同一测试集、相同布局与固定轮次的权重，保留尾批。输出逐分区 macro AUROC、均值及样本标准差。它是一次统一条件下的重评。历史表格的选模和尾批处理有差异，不能用本命令声称精确重现论文表 2。

```bash
for m in projection net1d ecgfounder; do
  for f in 1 2 3 4 5; do
    python -B src/experiments/missingness/predict.py --encoder-study \
      --method "$m" --fold "$f" --output ../encoder_predictions --device cuda:0
  done
done
python -B src/experiments/missingness/summarize_encoders.py \
  --predictions ../encoder_predictions --out ../encoder_predictions/summary.csv
```
