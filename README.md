# 挑战杯 · 农业机器人作业区域识别

针对农业机器人的草坪作业场景，双头 SegFormer-B3 通过共享编码器分别预测可修剪区域和地表覆盖物。当草坪分支判为可修剪、覆盖物分支判为无覆盖物，且两者的置信度都达到阈值时，该像素被标记为可作业。ROS 2 节点向上层发布掩膜与有效状态。

## 项目导航

| 模块 | 内容 |
| --- | --- |
| [分割模型与图像推理](challenge_cup_vision_submission/final_model/) | 双头 SegFormer-B3，输入为 512 × 672 RGB 图像，输出草坪、覆盖物和可作业区域三张掩膜 |
| [训练与评估](training/) | 训练入口、评估脚本、依赖与数据准备说明 |
| [ROS 2 接口](challenge_cup_vision_submission/ros2_ws/src/grassseghb_vision/) | 订阅相机图像，发布像素掩膜、有效状态与诊断信息。输入超时或推理异常时将视觉输出标记为无效 |
| [语义演示](challenge_cup_vision_submission/vlm_branch/) | Qwen3-VL-2B-Instruct 低频描述场景和关注物，供人查看 |

![Epoch 29 草坪分支的预测掩膜，绿色表示预测可修剪区域，深灰表示预测不可修剪区域](docs/lawn-prediction.png)

上图是草坪分支的一次预测。绿色表示可修剪，深灰表示不可修剪。最终可作业掩膜还会结合覆盖物分支的置信度，排除积雪和落叶区域。

## 离线评估

| 数据与任务 | 图像数 | 指标 |
| --- | ---: | ---: |
| GrassSegHB 测试集 · 可割 / 不可割区域 | 641 | 两类 mIoU **95.57%** |
| GOOSE 留出集 · 无覆盖物 / 积雪 / 落叶 | 1,010 | 三类 mIoU **70.13%** |

在 GOOSE 留出集上，积雪 IoU 为 49.69%，落叶 IoU 为 62.42%，两类前景平均为 **56.05%**。数值来自第 29 轮检查点的离线评估。ROS 2 节点提供双输出 ONNX 接口，树莓派部署仍需导出合格模型并完成目标硬件回归。[逐类评估数据](challenge_cup_vision_submission/final_model/checkpoint/epoch29_metrics.json) · [指标图](docs/segmentation-metrics.png)

## 运行单图推理

1. 从仓库的 **Releases → v1.0.0** 下载 `epoch29_best.pt`，放入 `challenge_cup_vision_submission/final_model/checkpoint/`。
2. 在项目根目录执行以下命令，核对下载的权重和原交付文件。请在首次推理前校验，确保交付目录中只有原始文件。

   ```sh
   python -B challenge_cup_vision_submission/tools/verify_package.py
   ```

3. 按本机 CPU 或 CUDA 环境安装 PyTorch，在同一环境安装推理依赖，然后传入一张照片。

   ```sh
   python -m pip install -r challenge_cup_vision_submission/final_model/requirements.txt
   python challenge_cup_vision_submission/final_model/infer.py photo.jpg --device auto --output-dir predictions
   ```

结果写入 `predictions/`，包含掩膜、叠加图和 `summary.json`。权重的 SHA-256 记录在[模型清单](challenge_cup_vision_submission/final_model/checkpoint/model_manifest.json)中。
