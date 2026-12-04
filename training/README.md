# 双头 SegFormer-B3 训练与评估

同一幅图像经过共享编码器后，草坪分支预测可修剪与不可修剪区域，覆盖物分支预测无覆盖、积雪与落叶。草坪样本只监督草坪分支，GOOSE 样本只监督覆盖物分支。训练前的冒烟测试验证新增覆盖物分支后草坪预测是否保持一致，同时检查覆盖物分支的输出形状和梯度。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| `scripts/train_multitask.py` | 从草坪分割权重初始化双头模型，分阶段训练并保存检查点 |
| `scripts/evaluate_multitask.py` | 分别评估草坪、覆盖物，保存分割指标和可视化样例 |
| `tests/smoke_test_multitask.py` | 读取两个数据源的真实样本，检查分支初始化、输出和反向传播 |
| `src/grassseghb/` | 数据加载、标签映射、模型、损失与指标 |

## 运行条件

在本目录运行下列命令。按设备安装兼容的 PyTorch 和 torchvision，再执行 `python -m pip install -r requirements.txt`。示例为 Bash 语法。所有相对路径均可换为自己的目录。

- 数据使用 GrassSegHB 草坪图像与掩膜，以及 GOOSE RGB 图像与原始类别 ID 掩膜。两个数据源分别需要 `manifests/train.csv` 和 `manifests/val.csv`。下方评估示例使用草坪的 `test.csv` 与 GOOSE 的 `holdout.csv`。
- 两种清单均含 `image`、`mask` 两列，填写相对于各自数据目录的路径。GOOSE 训练清单还需从掩膜统计 `snow_pixels`、`leaves_pixels`、`valid_pixels`，供采样和类别加权使用。冒烟测试至少需要一个有积雪或落叶的样本。
- 初始权重应是训练好的单头草坪分割模型。历史运行使用的初始化文件 SHA-256 为 `59f039498ba0dbd8f5b2909914b335ce5de9722aa46166a792d8019e884aefc3`。评估时请提供双头训练输出，或使用正式的 epoch29 双头权重。

```bash
GRASS=../data/grass
GOOSE=../data/goose
INIT=../weights/grass_initial.pt
RUN=./runs/dual_head

python tests/smoke_test_multitask.py \
  --grass-root "$GRASS" --grass-manifests "$GRASS/manifests" \
  --goose-root "$GOOSE" --goose-manifests "$GOOSE/manifests" \
  --grass-checkpoint "$INIT"

python scripts/train_multitask.py \
  --grass-root "$GRASS" --grass-manifests "$GRASS/manifests" \
  --goose-root "$GOOSE" --goose-manifests "$GOOSE/manifests" \
  --init-grass-checkpoint "$INIT" --output-dir "$RUN" \
  --height 512 --width 672 --warmup-epochs 4 --partial-epochs 6 --joint-epochs 30 \
  --batch-size 32 --num-workers 4 --prefetch-factor 2 --amp-dtype bf16 \
  --channels-last --fused-optimizer

python scripts/evaluate_multitask.py \
  --grass-root "$GRASS" --grass-manifest "$GRASS/manifests/test.csv" \
  --goose-root "$GOOSE" --goose-manifest "$GOOSE/manifests/holdout.csv" \
  --checkpoint "$RUN/best.pt" --output-dir "$RUN/final_holdout" \
  --batch-size 32 --num-workers 4 --amp-dtype bf16
```

训练参数沿用历史 H800 启动脚本中的阶段设置。复核原有 epoch29 指标需要使用对应双头检查点、相同数据版本、预处理与留出集划分。要重新得到同一训练结果，还需要原始训练环境、随机状态与恢复进度。本目录提供可复用源码，训练数据、样本清单和权重均需另备。
