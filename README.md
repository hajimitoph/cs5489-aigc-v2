# CS5489 AIGC Detection — ResNet18-UNet (4500/500)

用 **ImageNet 预训练的 ResNet18** 作为编码器，替换原来的随机初始化小 U-Net。
在固定 4500/500 划分上，验证集原图 micro-IoU 从 **18.97% 提升到 35.03%**。

> 本分支（`main`）放的是 **4500 张训练、500 张验证**的模型，指标干净可复现。
> 最终 5000 全量模型在 `final-5000` 分支。

---

## 1. 结果

| 模型 | 训练数据 | 阈值 | IoU | Precision | Recall | 预测前景 |
|---|---|---|---|---|---|---|
| 小 U-Net + 增广 | 4500 | 0.35 | 18.97% | 23.0% | 51.9% | 29.5% |
| ResNet18-UNet，冻结编码器 | 4500 | 0.45 | 29.63% | 38.7% | 55.9% | 18.9% |
| **ResNet18-UNet，微调编码器** | **4500** | **0.45** | **35.03%** | **42.2%** | **67.5%** | **20.9%** |

阈值对照（微调版，原图分辨率，TTA + fill）：

| 阈值 | IoU | Precision | Recall | 预测前景 |
|---|---|---|---|---|
| 0.35 | 32.83% | 37.2% | 73.6% | 25.8% |
| 0.40 | 33.98% | 39.6% | 70.7% | 23.3% |
| **0.45** | **35.03%** | **42.2%** | **67.5%** | **20.9%** |

- 预训练编码器本身贡献约 +10.7（18.97 → 29.63）；
- 解冻微调再贡献约 +5.4（29.63 → 35.03）。

---

## 2. 结构

```
输入 256×256 RGB
  → ResNet18（ImageNet 预训练）1/4、1/8、1/16、1/32 特征
  → U-Net 解码器（4 级跳跃连接）
  → 1×1 卷积 → mask
```

- 编码器：ResNet18，约 11.2M 参数；
- 解码器：约 2.3M 参数；
- 输入归一化：ImageNet mean/std，写在模型 buffer 里。

---

## 3. 训练流程

| 阶段 | 编码器 | 解码器 | 数据 | epoch |
|---|---|---|---|---|
| 1 | 冻结 | lr 1e-3 | 4500 | 8 |
| 2 | lr 1e-4 | lr 1e-3 | 4500 | 5 |
| 3（final-5000 分支） | 同阶段 2 | 同阶段 2 | 5000 | 8 |

损失：加权 BCE（pos_weight≈2.76）+ soft Dice。

---

## 4. 推理

```
图像 resize 256
→ ResNet18-UNet
→ sigmoid
→ 上采样回原图
→ 阈值 0.45
→ 水平翻转 TTA 平均
→ 填洞（scipy.ndimage.binary_fill_holes）
→ RLE（列优先、1-based）
```

---

## 5. 文件

```
submission_candidate/
├── test.ipynb        # Canvas 提交用，自动加载 model.pth
├── project.py        # 模型、数据、predict_mask（含 threshold/tta/fill）
├── resnet_unet.py    # ResNet18UNet 结构
└── model.pth         # 4500 微调版（51.6 MB）
tools/
├── train_resnet_pipeline.py
├── eval_resnet.py
└── make_submission_resnet.py
results/resnet_4500_metrics.json
```

---

## 6. 复现

```bash
# 训练（需要 GPU 或 CPU）
python tools/train_resnet_pipeline.py

# 验证集评估
python tools/eval_resnet.py --checkpoint submission_candidate/model.pth \
  --thresholds 0.35 0.4 0.45 --tta --fill
```

数据路径需要在脚本顶部改成本机路径（`cache256`、`split.json`、`train_images`）。

---

## 7. Canvas 提交

把以下文件一起提交：

```
test.ipynb
project.py
resnet_unet.py
model.pth
```

`test.ipynb` 会自动选择 CUDA/CPU；`model.pth` 是 4500 微调版权重。
TA 运行 500 张测试图约 3～5 分钟（CPU）。

---

## 8. 环境说明

- 训练：AMD RX 9070 GRE，通过 `torch-directml` 0.2.5；
- 推理：CPU / CUDA 均可，代码自动选择；
- DirectML 每次进程退出后需要重启，训练脚本把三个阶段放在同一进程里；
- CPU 与 GPU 的差异主要来自训练随机性，推理阶段 <0.3 个 IoU。

---

## 9. 局限

- 阈值 0.45 是在 500 张验证集上选的，存在选择偏差；
- 预测前景 20.9%，真实约 13%，仍偏过分割；
- 小目标（<1%）的 IoU 仍然很低；
- ResNet18 仍是轻量模型，和 SOTA 篡改定位方法有差距。
