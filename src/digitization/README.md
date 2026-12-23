# ECG 图像生成与数字化

本目录源自服务器的 `physionet24`，保留原项目的 ECG 图像生成、分割和波形恢复代码及许可。其环境与 PatchECG 分类环境独立，原项目使用 Python 3.11。上游来源见 [ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser) 和 [ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit)。

从本目录执行。先在单独环境中安装 `requirements.txt`，并安装本地 `nnUNet/` 包。合成图像另用 `ecg-image-generator/requirements.txt`，可能需要另行准备字体、模板素材或手写文本模型。代码包不含图像、模型、权重和字体素材。

| 步骤 | 入口 |
| --- | --- |
| 预处理 PTB-XL | [prepare_ptbxl_data.py](src/ptb_xl/prepare_ptbxl_data.py) |
| 合成多布局图像 | [gen_ecg_images_from_data_batch.py](ecg-image-generator/gen_ecg_images_from_data_batch.py) |
| 分割训练准备 | [prepare_image_data.py](src/ptb_xl/prepare_image_data.py) · [create_train_test.py](src/ptb_xl/create_train_test.py) |
| 对图像运行数字化 | [digitize.py](src/run/digitize.py) |
| 对齐已有数字化信号 | [prepare8.py](../experiments/missingness/prepare8.py) |

```bash
python -m pip install -r requirements.txt
python -m pip install ./nnUNet
python -m src.run.digitize -d "$IMAGE_DIR" -m "$SEGMENTATION_MODEL_DIR" -o "$WFDB_OUTPUT_DIR" -v
```

最后一条命令输出 WFDB 记录。图 8 的历史实验从单独准备的 `from_picture_to_signal.h5` 开始。其 `signals` 为 21,388 × 12 × 1,000，`labels` 与有诊断子类的 PTB-XL 源记录等序。对齐脚本还会检查标签、时间槽及与参考波形的相关性。该 HDF5 没有显式 ECG ID，不能对任意顺序的 WFDB 输出直接套用此映射。朝阳人工数字化是独立流程。
