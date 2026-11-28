# CS5489 AIGC Detection — ResNet18-UNet（5000 全量，最终提交）

本分支（`final-5000`）放的是 **5000 张全量重训**的最终模型和提交文件。

> 干净的验证集结果在 `main` 分支：4500 训练 / 500 验证，微调版 **35.03%** micro-IoU。
> 本分支的模型把验证集也并入了训练，因此**没有独立验证分数**，不能宣称具体提升。

---

## 1. 最终提交

| 项目 | 值 |
|---|---|
| 模型 | `submission_candidate/model.pth`（51.6 MB） |
| 提交 | `submission/submission_resnet_045.csv.gz` |
| 行数 | 500 |
| 列名 | `ID,Predicted` |
| 空 mask | 34 张 |
| 预测前景 | 11.89% |

解压：

```bash
gunzip submission/submission_resnet_045.csv.gz
```

---

## 2. 训练配置

| 项目 | 值 |
|---|---|
| 编码器 | ResNet18，ImageNet 预训练 |
| 初始化 | `main` 分支的微调版权重 |
| 数据 | 全部 5000 张，无验证集 |
| epoch | 8 |
| 优化器 | Adam：编码器 1e-4，解码器 1e-3 |
| 损失 | 加权 BCE（pos_weight≈2.75）+ soft Dice |
| 训练设备 | AMD RX 9070 GRE / DirectML |

---

## 3. 结构

```
输入 256×256 RGB
  → ResNet18（ImageNet 预训练）1/4、1/8、1/16、1/32 特征
  → U-Net 解码器（4 级跳跃连接）
  → 1×1 卷积 → mask
```

---

## 4. 推理

```
resize 256 → ResNet18-UNet → sigmoid
→ 上采样回原图 → 阈值 0.45
→ 水平翻转 TTA → 填洞 → RLE（列优先、1-based）
```

阈值 0.45 是在 `main` 分支的 500 张验证集上选的，本分支直接沿用，未再调整。

---

## 5. Canvas 提交

```
test.ipynb
project.py
resnet_unet.py
model.pth
```

`test.ipynb` 自动选择 CUDA/CPU，加载 `model.pth` 后输出 `submission.csv`。

---

## 6. 局限

- 没有独立验证集，无法报告该模型的真实泛化分数；
- 报告中的 35.03% 来自 `main` 分支的 4500 模型；
- 阈值与 TTA 配置来自验证集，存在选择偏差。
