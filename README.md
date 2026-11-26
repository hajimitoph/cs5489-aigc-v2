# CS5489 AIGC Detection — Tier-0 推理优化

在 **Weighted BCE 复现权重** 上做的推理阶段优化：不重新训练，只改阈值、TTA 和后处理。
验证集 500 张、原图分辨率、micro-IoU 从 **12.92% 提升到 17.90%**。

> 注意：本仓库的权重是 CPU 复现值（0.5 阈值 12.92%），不是组里原始 `model.pth`（原记录 14.05%）。
> 结论和趋势可直接参考，绝对数值会差约 1 个点。

---

## 1. 改了什么

| 改动 | 说明 |
|---|---|
| 阈值 0.5 → 0.35 | 模型偏保守，降低判定线以找回更多前景 |
| 水平翻转 TTA | 原图和翻转图各推理一次，概率平均 |
| 填洞（`scipy.ndimage.binary_fill_holes`） | 补上前景区域内部的小黑洞 |

`project.py` 的 `predict_mask` 新增三个参数：

```python
predict_mask(model, image, device, size, threshold=0.5, tta=False, fill=False)
```

`test.ipynb` 的 `predict_binary_mask` 改为：

```python
return predict_mask(model, image, device, model.image_size,
                    threshold=0.35, tta=True, fill=True)
```

---

## 2. 结果（500 张验证图，原图 micro-IoU）

| 模型 | 阈值 | TTA | fill | IoU | Precision | Recall | 预测前景 |
|---|---|---:|---:|---:|---:|---:|---:|
| Weighted（复现） | 0.50 | 否 | 否 | 12.92% | 29.3% | 18.8% | 8.4% |
| Weighted（复现） | 0.40 | 否 | 否 | 15.22% | 22.0% | 33.2% | 19.7% |
| Weighted（复现） | 0.35 | 否 | 否 | 17.55% | 20.4% | 55.5% | 35.5% |
| Weighted（复现） | 0.35 | 是 | 否 | 17.72% | 20.4% | 57.3% | 36.6% |
| **Weighted（复现）** | **0.35** | **是** | **是** | **17.90%** | **20.2%** | **61.2%** | **39.6%** |
| Weighted（复现） | 0.30 | 是 | 是 | 16.02% | 16.6% | 83.3% | 65.7% |

- 主要提升来自阈值（0.5→0.35，+4.6 个点）；
- TTA +0.17，填洞 +0.18；
- 0.30 反而降到 16.02%，预测前景 65.7%，误报过多。

### 指标含义

```
IoU       = TP / (TP + FP + FN)
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
预测前景  = (TP + FP) / 总像素
```

真实前景约 13%。

---

## 3. 最终提交

- `weights/model.pth`：复现的 Weighted BCE 权重（468 KB，含 `model_state`、`image_size`）
- `submission/submission_final.csv.gz`：完整提交文件（gzip 压缩，解压后 26 MB）
- `submission/submission_sample.csv`：前 20 行，方便直接看格式

完整提交的格式：

- 500 行，列名 `ID,Predicted`
- ID 保留前导零
- 空 mask 2 张
- 预测前景 41.5%

解压：

```bash
gunzip submission/submission_final.csv.gz
```

或者重新生成（见第 4 节）。

---

## 4. 复现

```bash
# 依赖：numpy pandas pillow scipy torch
python tools/tier0_eval.py            # 在 500 张验证图上重算上面的表
python tools/make_tier0_submission.py # 用测试图生成完整 submission（会覆盖 submission/ 下的文件）
```

数据路径写在脚本顶部：

```python
DATA = Path(r"D:\AIGC_Dataset")              # train.csv / train_images / test_images
CAND = Path(r"...submission_candidate")       # 本目录的父级，含 project.py
```

---

## 5. 如何合并到组里的仓库

1. 把 `project.py` 覆盖到 `experiments/phase6/submission_candidate/project.py`；
2. 把 `test.ipynb` 覆盖到同目录；
3. 把 `weights/model.pth` 放到同目录，命名 `model.pth`；
4. 确认 `environment/requirements.txt` 里有 `scipy`（已有 `scipy==1.17.1`）。

---

## 6. 局限

- 权重是 CPU 复现，比组里原始记录低约 1 个点；
- 0.35 阈值明显过分割（预测 41.5% vs 真实 13%），分数靠 recall 撑起来；
- 如果报告里要放可视化，建议用 0.40（IoU 15.76%，预测前景 20.5%）并说明取舍；
- 阈值是在这 500 张验证集上选的，存在选择偏差，正式报告应同时给出 0.5 的协议值。
