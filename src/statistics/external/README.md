# 外部队列的 95% 置信区间

`external_ci.py` 从已保存的逐样本预测重算 PM-ECG-ID 和朝阳医院的统计表。只需 Python、NumPy 和 pandas，使用 CPU。代码不读取波形或模型权重，不执行训练或推理。表号沿用修订实验目录。

## 运行

在 `PatchECG/` 目录、已激活的 `cinc` 环境下运行。请将 `--out` 指向尚不存在的新目录。以下命令按原服务器的相对路径读取外部输入。

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B src/statistics/external/external_ci.py \
  --revision ../statustics-2026-12-13 \
  --pm-metadata ../data/pmcardio_ecg_image_database_extracted/data.csv \
  --ptbxl-metadata ../../data/2024cinc/ptb-xl/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv \
  --chaoyang-ids ../data/chaoyang/image_csv \
  --out ../external_ci_run \
  --include-scale --verify
```

- 选用 `--cohort pm` 或 `--cohort chaoyang` 可省略另一队列的元数据参数。单独运行 PM 时请去掉 `--include-scale`。
- `--verify` 在计算后对照原归档 `PM/result/Table3_final/` 和 `Chaoyang/result/Table4_final/` 的所有对应 CSV，绝对容差为 `2e-12`。去掉此选项可独立重算，无需原结果表。
- `--include-scale` 额外读取 `Chaoyang/table/scale_0p001/` 已保存的预测并单独输出。此选项不改变主分析。

## 输入与输出

| 队列 | 相对于修订目录的输入 | 相对于输出目录的主要结果 |
|---|---|---|
| PM | `PM/table/` 下各方法的 NPZ 或图像预测 CSV，以及 `PM/method/BRITS/cache/pm/records.csv` | `PM/Table3.csv`、`PM/AUROC_2000.csv` 和配对差值 |
| 朝阳 | `Chaoyang/table/<方法>/fold{1..5}.npz`，另需 `--chaoyang-ids` 中的 `AF_200.csv`、`naf_0.csv` | `Chaoyang/Table4.csv`、各指标的区间、比较表、抽样值和记录级敏感性分析 |
| 朝阳幅值敏感性 | `Chaoyang/table/scale_0p001/` 下同名预测 | `Chaoyang/scale_0p001/` 下同结构结果 |

## 统计口径与限制

固定已有模型和阈值，同一队列各方法共享 2,000 次配对抽样。先逐模型计算指标，再对模型等权平均。区间取第 2.5 和 97.5 百分位。双侧检验使用以观测差值为中心的抽样差值及加一校正，差值方向为 PatchECG 减对照方法。

- PM 使用种子 `20261213` 和 97 位患者的指数随机权重。信号方法评估 700 个信号版本，图像方法评估 6,600 张单独图像，均使用有阳性样本的 20 个子类。九项比较进行 Holm 校正。原 PM 预测中的 SimMTM 使用 I 导联前 178 个采样点。信号与图像的评价单位有别，且可能存在训练样本重叠，结果仅供探索。
- 朝阳使用种子 `20261214`，按 AF 与非 AF 分层，对组内 ID 簇有放回抽样，各层总权重固定为 200。145 和 146 个簇是组内代理标识，不能视为已确认的独立患者数。每个指标的八项比较和全部 48 项比较分别进行 Holm 校正。额外提供按记录抽样的敏感性分析。
- **朝阳结果对应修订时的重新评估。** 不能将这些区间和 p 值配给旧稿的点估计。幅值缩放的诊断分析亦单独报告。所有原始输入及结果均保留在代码包外。

### 与论文预览稿核对

表 3 的 SimMTM-KNN 按最终归档预测复算为 0.685，预览稿列为 0.687。此处模型读取的 I 导联前 178 点在 700 个版本中均可见，KNN 与零填补得到相同预测。表 4 的 PatchECG AUROC 在预览稿中是 0.778，归档重评为 0.642925。主分析和缩放敏感性结果均单独保存。
