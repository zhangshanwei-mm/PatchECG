# PatchECG

*Masked Training for Robust Arrhythmia Detection from Digitalized Multiple Layout ECG Images*

## Abstract

Electrocardiogram (ECG) as an important tool for diagnosing cardiovascular diseases such as arrhythmia. Due to the differences in ECG layouts used by different hospitals, the digitized signals exhibit asynchronous lead time and partial blackout loss, which poses a serious challenge to existing models. To address this challenge, the study introduced PatchECG, a framework for adaptive variable block count missing representation learning based on a masking training strategy, which automatically focuses on key patches with collaborative dependencies between leads, thereby achieving key recognition of arrhythmia in ECGs with different layouts. Experiments were conducted on the PTB-XL dataset and 21388 asynchronous ECG images generated using ECG image kit tool, using the 23 Subclasses as labels. The proposed method demonstrated strong robustness under different layouts, with average Area Under the Receiver Operating Characteristic Curve (AUROC) of 0.835 and remained stable (unchanged with layout changes). In external validation based on 400 real ECG images data from Chaoyang Hospital, the AUROC for atrial fibrillation diagnosis reached 0.778; On 12 x 1 layout ECGs, AUROC reaches 0.893. This result is superior to various classic interpolation and baseline methods, and compared to the current optimal large-scale pre-training model ECGFounder, it has improved by 0.111 and 0.19.

> **版本说明**　以上为 [GitHub 原版摘要](https://github.com/zhangshanwei-mm/PatchECG/blob/main/README.md)，其中的 AUROC 和性能差值来自早期实验。修订版的点估计、95% CI 和 2,000 次配对 Bootstrap 结果请结合下文第 1、4 节阅读。

## Framework Overview

![Framework Overview](https://raw.githubusercontent.com/zhangshanwei-mm/PatchECG/main/overview.png)

PatchECG 将不同步、局部遮挡或整条导联缺失的 12 导联 ECG 切分成片段，利用导联与时间位置嵌入、Segment–Shuffle–Stitch（S3）及 Transformer 完成分类。这里整理了模型、论文实验、对照方法和 2026 年 12 月的统计重评代码。

## Data

### PTB-XL

[PTB-XL 1.0.3 on PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)

We used the tool provided by ECG-image-kit to generate 21388 ECG images with 3 x 4 layouts of different noise levels on the PTB-XL dataset, and further transformed these images into high-quality ECG signal data that can be used for subsequent analysis using the digital tool , which ranked first in the 2024 CINC competition.

[ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser)

**复算修订结果请从第 1 节开始。** 服务器上已保存逐条预测，复算 95% CI 无需训练或读取模型权重。目录中仅包含源代码、运行配置、说明和上游许可，不包含数据、权重、预测、图表或论文。

## 1. 从已有预测复算 95% CI

以下命令从项目根目录执行。输出写入新建的独立目录，重跑时请更换输出目录。路径中的 `statustics` 沿用服务器的实际拼写。

```bash
conda activate cinc
export PATCHECG_OUTPUT="$(mktemp -d "$PWD/../patchecg-run-XXXXXXXX")"
export PATCHECG_PTBXL="$PWD/../../data/2024cinc/ptb-xl/physionet.org/files/ptb-xl/1.0.3"
revision="$PWD/../statustics-2026-12-13"
database="$PATCHECG_PTBXL/ptbxl_database.csv"

# Figures 5–8 / Tables S8–S11
python -B src/statistics/ptbxl/bootstrap.py \
  --predictions "$revision/SimMTM1000" --database "$database" \
  --output "$PATCHECG_OUTPUT/ptbxl" --check
python -B src/statistics/ptbxl/plot.py \
  --input "$PATCHECG_OUTPUT/ptbxl" --output "$PATCHECG_OUTPUT/figures" \
  --formats pdf svg png

# PM-ECG-ID 和朝阳重评，另含幅值敏感性分析
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B src/statistics/external/external_ci.py \
  --revision "$revision" --ptbxl-metadata "$database" \
  --pm-metadata ../data/pmcardio_ecg_image_database_extracted/data.csv \
  --chaoyang-ids ../data/chaoyang/image_csv \
  --out "$PATCHECG_OUTPUT/external" --include-scale --verify
```

`--check` 与 `--verify` 用于和服务器原归档比对。迁移到仅有预测和元数据的环境时，可去掉这两个选项。统计入口分别说明了[逐折预测字段和输出列](src/statistics/ptbxl/README.md)及[外部队列输入和敏感性分析](src/statistics/external/README.md)。

### 统计口径

- **PTB-XL** 使用 5 个预设训练、验证、测试划分。每次以奇数折验证、相邻偶数折测试，其余 8 折训练。排除没有任何诊断子类标签的记录后，五个测试分区共 10,684 条 ECG、9,271 名患者。先在分区内平均 23 个子类的 AUROC，再对五个分区等权平均。
- **95% CI** 采用 2,000 次配对重采样的 2.5% 和 97.5% 分位数。图 5–8 在各测试分区内按稀有标签组合分层，按患者有放回抽样。所有方法共享抽样权重，固定模型与遮挡。保留原始双侧 p 值与 Holm 校正结果。这些区间不包含重新训练的波动。
- **PM-ECG-ID** 使用 97 位患者共享的指数随机权重。信号方法评估 700 个信号版本，图像方法评估 6,600 张图像，保留有阳性样本的 20 个子类。**朝阳**按 AF 与非 AF 分层，在组内按 ID 簇抽样，另作按记录抽样与幅值缩放分析。
- 表 2 与附录 B 保留描述性汇总。图 5–8 的区间不能用于其他实验的点估计。

## 2. 论文与代码对应关系

| 论文内容 | 代码入口 | 要点 |
| --- | --- | --- |
| 图 2，PatchECG | [编码器与分类器](src/models/) · [训练](src/training/train_patchencoder.py) | Projection、Net1D、ECGFounder |
| 图 3–4、8，图像数字化 | [数字化工具](src/digitization/README.md) · [时序对齐](src/experiments/missingness/prepare8.py) | 图 8 同时评估 3×4 + II 和严格 3×4 |
| 图 5–8，表 S8–S11 | [推理与掩码](src/experiments/missingness/README.md) · [Bootstrap 与绘图](src/statistics/ptbxl/README.md) | 7 种布局、10%–80% 局部遮挡、缺失 1–11 条导联、数字化信号 |
| 表 2，编码器对照 | [七布局推理和汇总](src/experiments/missingness/README.md#表-2-的三种编码器) | 统一测试样本的重评，保留尾批 |
| 表 3，PM-ECG-ID | [训练配置](src/training/train_pm.py) · [推理](src/experiments/pm/) | 使用验证集选择的 Net1D，另含两种图像基线 |
| 图 9、表 4，朝阳 AF | [训练](src/experiments/chaoyang/train_models.py) · [重评](src/experiments/chaoyang/reassess.py) | 200 条 AF、200 条非 AF，独立评估 |
| 图 10、表 5 | [Gradient SHAP 与匹配指标](src/experiments/explainability/) | 按病例比较模型排序与医生标注 |
| 附录 B，表 S1–S6 | [消融](src/experiments/ablation/) | 60 种独立配置，每种 5 个划分 |
| 所有对照方法 | [baseline 索引](baseline/README.md) | 两批基线合并，PTB-XL 的 SimMTM 使用 1,000 点，PM 使用 178 点 |

## 3. 环境与训练

主流程在 Python 3.10、PyTorch 2.2.2 环境测试。新环境可从 `python -m pip install -r src/requirements.txt` 开始。PTB-XL 重采样核使用支持 OpenMP 的 g++。数字化、SAITS 上游训练和图像对照有独立依赖，详见对应子目录。模型目录随附研究环境使用的 S3 0.1.0 和 Apache 2.0 许可。各上游项目沿用各自的许可。

```bash
# 无需数据或权重
python -B src/tests/test_core.py -v

# 用 PTB-XL 1.0.3 的两份 CSV 和 records100 建立训练缓存
cache="$PATCHECG_OUTPUT/ptbxl-cache"
python -B src/training/prepare_ptbxl_cache.py --ptbxl-dir "$PATCHECG_PTBXL" --cache-dir "$cache"

# 单个划分的训练与验证检查，不保存权重
python -B src/training/train_patchencoder.py --method net1d --fold 1 \
  --cache-dir "$cache" --device cpu --batch-size 2 --smoke-test

# 完整训练一个编码器
for f in 1 2 3 4 5; do
  python -B src/training/train_patchencoder.py --method net1d --fold "$f" \
    --cache-dir "$cache" --device cuda:0
done
```

原服务器上可直接设置 `cache="$PWD/../ours/Ablation/Ablation_v1/cache/ptbxl"` 复用训练缓存。输入为 100 Hz 的 10 秒 ECG。每导联取 15 个长度 64 的非重叠 patch，末尾 40 点不进入模型。主训练默认 30 轮、批量 64，隐藏维 768，3 层 8 头 Transformer，S3 分段数 4、8、16。默认权重写入 `$PATCHECG_OUTPUT/training/<method>/model/<fold>fold/checkpoint_30.pth`。

`--method` 还可选择 `projection`、`ecgfounder`。后者需要外部 `1_lead_ECGFounder.pth`，朝阳完整 12 导联对照另需 `12_lead_ECGFounder.pth`。训练沿用原始缺失处理和注意力计算，以兼容原检查点。完全缺失的片段置零，保留固定的 token 网格。原版 attention 掩码沿 query 轴广播，并将非零 token 所在行的注意力分数设为相同负值。这些行经 softmax 后为均匀权重。整理时保留了这一行为。若改为按 key 屏蔽缺失 token，需要单独验证并重新训练。

[实验运行指南](src/experiments/README.md)列出了推理缓存、各基线、PM、朝阳、消融与病例解释的命令。[路径配置](src/patchecg_paths.py)从项目位置和环境变量解析目录。未指定 `PATCHECG_OUTPUT` 时，适配后的训练入口默认使用 `PatchECG/runs/`。建议如上设置独立输出目录，避免将新数据和权重写入代码树。

## 4. 复核记录与限制

- 以 `statustics-2026-12-13` 中的归档预测与修订表为准。图 5–8 的 260 个点估计、232 项配对比较（含图 8 的 7 项敏感性比较）以及各折抽样权重已通过核对。PM、朝阳及幅值敏感性分析的 27 张表均通过核验。
- **表 3** 的 SimMTM-KNN 在预览稿中为 0.687，归档复算为 0.685，与零填补相同。两个方法使用相同分类器，所读 I 导联前 178 点在该数据中均可见。**表 4** 的 PatchECG AUROC 在预览稿中为 0.778，朝阳重评为 0.642925。请勿将新 CI 套到旧数值上。
- 三种编码器与原始 CPU 代码的小样本输出一致。部分 CPU 分数与历史 GPU 预测有差异，详见[推理核验范围](src/experiments/missingness/README.md#核验范围)。图 5、6 的旧 SAITS 分折权重未找到，现有固定预测足以复算统计。
- 未重跑完整训练、全部 GPU 推理或人工标注。表 5 的汇总工具依据正文公式补写。原工作区中未找到附录 C 的独立交互界面源码。医院记录、医生标注、个体级预测和外部模型均需另行提供。

整理时从 `ours/src` 提取实际引用的网络和损失，从 `our-modules-patchencoder-PM-v2`、`ours/eva`、`ours/Ablation` 整理训练和实验。对照方法来源为 `baseline`、`other-baseline` 以及修订目录中的 SimMTM1000。图 7 使用含 SAITS 的最终版本。旧调试脚本、重复的逐折代码快照、手稿打包脚本和实验输出未纳入。

## Reference

We appreciate your citations if you find our paper related and useful to your research!

```
@article{zhang2025masked,
  title={Masked Training for Robust Arrhythmia Detection from Digitalized Multiple Layout ECG Images},
  author={Zhang, Shanwei and Zhang, Deyun and Tao, Yirao and Wang, Kexin and Geng, Shijia and Li, Jun and Zhao, Qinghao and Liu, Xingpeng and Zhou, Yuxi and Hong, Shenda},
  journal={arXiv preprint arXiv:2508.09165},
  year={2025}
}
```
