# PatchECG 对照方法

以项目根目录为工作目录。各模型沿用原项目的导入方式，请为每个方法单独启动 Python 进程，避免 `models`、`utils`、`config` 等同名模块互相覆盖。

## 论文实验对应关系

| 方法 | 实现和入口（相对本目录） | 用途 |
|---|---|---|
| Medformer | [模型](Medformer-main/models/Medformer.py) · [PM 训练和评估](Medformer-main/eva_PM/code/train_evaluate_pmcardio.py) | 12 导联分类 |
| TimeXer | [模型](TimeXer-main/models/TimeXer.py) · [PM 训练和评估](TimeXer-main/eva_PM/code/train_evaluate_pmcardio.py) | 12 导联分类 |
| SimMTM | [1,000 点版本](SimMTM1000/train1000.py) · [178 点模型](SimMTM-main/SimMTM_Classification/code/model.py) · [PM 三种填补](SimMTM-main/SimMTM_Classification/eva_PM/code/train_evaluate_pmcardio.py) | PTB-XL 修订版图 5–8 输入 I 导联 1,000 点。PM 保留原 178 点输入。每次训练得到的分类器分别用于零填充、KNN 和 SAITS |
| SAITS | [插补网络](SAITS-main/modeling/saits.py) · [原实验配置](SAITS-main/configs/Ptb_SAITS_base.ini) · [通用训练入口](SAITS-main/run_models.py) | SimMTM 的输入插补。分区实验应使用相应训练集拟合的插补器 |
| BRITS | [准备缓存](brits/src/prepare_cache.py) · [模型](brits/src/model.py) · [训练](brits/src/train.py) · [评估](brits/src/evaluate.py) | 多标签分类及房颤二分类 |
| GRU-D | [准备缓存](grud/prepare_ptbxl_cache.py) · [模型](grud/model.py) · [训练](grud/train.py) · [评估](grud/evaluate.py) | 多标签分类及房颤二分类 |
| CeZIS ConvNeXt | [训练](image/CeZIS-Physionet2024/train_convnext.py) · [外部评估](image/CeZIS-Physionet2024/code/evaluate_external.py) | 直接对 ECG 图像推理，使用五组旋转及诊断模型 |
| DSAIL EfficientNet-B5 | [训练](image/PhysionetChallenge2024-Dsail-Nyeri/team_code.py) · [外部评估](image/PhysionetChallenge2024-Dsail-Nyeri/code/evaluate_external.py) | 直接对 ECG 图像推理，使用官方最终分类权重 |

[缺失实验](../src/experiments/missingness/)和[朝阳实验](../src/experiments/chaoyang/)调用本目录中的网络。修订版的 95% 置信区间和 2,000 次 bootstrap 见[统计程序](../src/statistics/)。原有的 Medformer 和 TimeXer `run.py` 仅保留 ECG 分类分支，SimMTM 的 `code/main.py` 保留旧实验逻辑。这些历史入口使用原来的数据划分及部分固定实验设置，不用于生成修订版的统计表。

## 路径与运行

统一设置见 [patchecg_paths.py](../src/patchecg_paths.py)。`PATCHECG_ARCHIVE` 指向原 `cinc` 目录，`PATCHECG_PTBXL` 指向存放 `ptbxl_database.csv`、`scp_statements.csv` 和 `records100` 的目录。可分别指定 `PATCHECG_PM_CSV` 和 `PATCHECG_CHAOYANG`。项目适配入口默认写入 `runs/baseline/`，可用 `PATCHECG_OUTPUT` 修改 `runs` 的位置。独立的上游 SAITS 和图像模型训练脚本仍按各自配置和工作目录读写。

在项目根目录执行以下合成输入测试，无需数据和检查点。

```bash
python -B baseline/brits/tests/test_core.py
python -B baseline/grud/self_test.py
```

下面是有 PTB-XL 数据时训练第一个分区的示例。两个方法的缓存格式不同，分别准备一次即可。将 `--fold` 依次设为 1 至 5 可运行其余分区。房颤任务统一使用 `--task af`。

```bash
python baseline/brits/src/prepare_cache.py
python baseline/brits/src/train.py --task multilabel --fold 1
python baseline/grud/prepare_ptbxl_cache.py
python baseline/grud/train.py --task subclasses --fold 1
```

PM 的 SimMTM 入口可用 `--saits-checkpoint` 直接指定权重，或用 `PATCHECG_BASELINE_MODELS` 指定包含 `SAITS-main/NIPS_results` 的目录。图像评估使用 `--dataset pm` 或 `--dataset chaoyang` 选择数据，通过 `--repo-root` 指向包含上游 `pretrained/` 或 `model/` 的目录。两套图像入口共用评估逻辑，保留各自的目录名以识别模型。数据、缓存、预测、权重和外部依赖包均未打包。

## 依赖和来源

主流程使用 Python、PyTorch、NumPy、pandas、SciPy、scikit-learn、WFDB 和 h5py。Medformer 和 TimeXer 额外依赖 `einops`、`reformer-pytorch`，BRITS 和 GRU-D 使用 `pypots==1.5`。图像评估需要 torchvision、Pillow，DSAIL 还需要 `timm`（原环境版本为 0.9.16）。其他上游依赖见各自的 `requirements.txt`、`conda_env_dependencies.yml` 或 Dockerfile。各项目锁定的版本不同，建议按需独立建环境。

保留了原目录中的 [Medformer 许可](Medformer-main/LICENSE)、[SAITS 许可](SAITS-main/LICENSE)、[CeZIS 许可](image/CeZIS-Physionet2024/LICENSE)和 [DSAIL 许可](image/PhysionetChallenge2024-Dsail-Nyeri/LICENSE)。上游来源中未附带的许可未另行指定。
