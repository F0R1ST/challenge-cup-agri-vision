# 最终像素分割模型

本目录只保留挑战杯演示采用的最终模型及其最小推理代码，不包含训练脚本、数据集、调参日志或未通过验收的蒸馏模型。

## 模型信息

- 架构：双头 SegFormer-B3
- 检查点：`checkpoint/epoch29_best.pt`
- 输入：RGB，512 × 672，ImageNet 均值/方差归一化
- 草坪头：`non_mowable`、`mowable`
- 覆盖物头：`none`、`snow`、`fallen_leaves`
- SHA-256：`35c259ab1cfeaef8aa6544ee6e4dc2adb2307409830a26b1f6e4d8859db877dd`

公开数据回归指标见 `checkpoint/epoch29_metrics.json`。这些指标不等同于最终机器人相机上的实机准确率。

## 推理

先按设备安装 PyTorch，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
python infer.py path/to/image.jpg --device auto
```

也可把输入改为图像目录。结果默认写入 `outputs/`，包括草坪掩膜、覆盖物掩膜、保守可作业掩膜、叠加图和 `summary.json`。

默认 `mowable_threshold=0.65`、`cover_threshold=0.50` 是演示起点；正式装车前必须使用目标相机冻结集重新标定。视觉结果不能替代急停、碰撞条或雷达安全链路。
