# PTB-XL 图 5–8 的配对 Bootstrap

`bootstrap.py` 直接从固定预测复算 AUROC、逐项 95% 置信区间和方法间的配对差值。脚本只需 CPU、Python、NumPy 和支持 OpenMP 的 g++，无需模型权重、原始波形、旧版分析代码或历史图表。在 `cinc` 环境中已用 Python 3.10.13、NumPy 1.26.4、g++ 7.5.0 核验。

## 运行

在项目根目录 `PatchECG/` 执行下列命令。将 `--output` 指向项目外的新目录或空目录。

```bash
python -B src/statistics/ptbxl/bootstrap.py \
  --predictions ../statustics-2026-12-13/SimMTM1000 \
  --database ../../data/2024cinc/ptb-xl/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv \
  --output ../ptbxl_recomputed \
  --check
```

- `--check` 可选。它读取对应图目录内的 `method/resampling.csv` 和 `table/`，逐折核对抽样权重的 SHA-256，并校验点估计、各折 AUROC、区间、配对差值、极端计数和 p 值。仅有预测与数据库时，去掉该参数。
- 默认计算全部四图。可用 `--figures 7 8` 选择部分图，用 `--threads 8` 指定 OpenMP 线程数，默认 4。调试可设 `--replicates 20`，此时移除 `--check`。正式结果用默认的 2,000 次。
- 每次运行在系统临时目录中编译原实验的 `rank.cpp`，退出时清理动态库。输出仅含各图的 `figureN_points.csv`、`figureN_comparisons.csv` 和各折抽样信息 `resampling.csv`。

## 输入与比较

预测根目录内每个文件按 `<图目录>/result/<方法>/fold{1..5}.npz` 存放。图 8 在方法和文件名之间增加 `with_II/` 或 `strict_3x4/`。共同字段为 `source_indices`、`ecg_ids`、`labels` 和 `scores`。标签为记录数 × 23，分数为 float32，图 5–7 额外带前置条件维。图 5 另核对 `random_layout`，图 6 和 7 核对 `mask_sha256` 及 `percent` 或 `missing_leads`。PTB-XL 元数据必须保留原始行序。

| 图目录 | 条件 | 参照模型 | 估计数 | Holm 比较数 |
| --- | --- | --- | ---: | ---: |
| Figure5 | 7 种布局，完整输入不重复列 KNN 和 SAITS | PatchECG-Net1D | 54 | 47 |
| Figure6 | 10% 至 80% 局部遮挡 | our-ECGFounder | 80 | 72 |
| Figure7_with_SAITS | 缺失 1 至 11 条导联 | our-ECGFounder | 110 | 99 |
| Figure8 | 数字化 3×4 + 连续 II 导联，另做严格 3×4 敏感性分析 | Ours | 8 + 8 | 7 + 7 |

`our-ECGFounder` 指使用 ECGFounder 编码器的 PatchECG。图 8 的 `Ours` 为 PatchECG-Net1D。沿用存档内的方法名，`SimMTM` 表示零填补。

## 统计口径

五个测试分区共 10,684 条 ECG、9,271 名患者。每个分区先平均 23 个分类 AUROC，再等权平均五个分区。患者在分区内按阳性患者少于 15 人的各标签联合出现模式分层。按患者有放回重抽样，所有方法及条件共享每位患者的重复次数。第 `f` 折使用 `SeedSequence([20261214, f])`。每个区间取重抽样分布的 2.5% 和 97.5% 分位数，单患者分层不贡献变异。

差值 Δ 为参照减对照。令 k 为满足 `|Δ* − Δ| ≥ |Δ|` 的重复次数，双侧中心化 p 值为 `(k + 1) / (B + 1)`。各图分别做 Holm 校正，图 8 的两个布局各自校正。区间反映固定模型和掩码下的测试患者抽样变异，未覆盖重新训练的波动。此入口复算图中主要比较及图 8 的严格布局对照，不生成图像，也不执行历史版本审计或校正 t 检验。

## 绘制图 5–8

在包含 Matplotlib 的环境中，使用上面正式运行生成的 `figureN_points.csv` 作图。绘图只读取汇总表，不加载原始数据、预测或权重。

```bash
python -B src/statistics/ptbxl/plot.py \
  --input ../ptbxl_recomputed \
  --output ../ptbxl_plots \
  --formats pdf svg png
```

- `--output` 指向新目录或空目录。默认输出 PDF 和 300 dpi PNG。可用 `--figures 7 8` 只绘制指定图。
- 点表示五个分区等权平均的宏 AUROC，误差线直接使用 `ci95_low` 和 `ci95_high`。脚本核对各条件下的方法是否齐全，并要求每行的 `B` 为 2,000。图 5 的完整输入不展示重复的插补结果。
- 图 8 主分析保存为 `figure8_with_II`，严格 3×4 敏感性分析保存为 `figure8_strict_3x4`。图中 `Ours` 为 PatchECG-Net1D，`SimMTM` 为零填补版本。
