# 挑战杯视觉项目最终代码包

本目录是视觉部分的最终交付版，只保留已经用于最终方案的模型、VLM 语义支路和 ROS 2 接口。训练数据、训练脚本、中间检查点、蒸馏试验、提示词 A/B 记录、筛查输出、报告素材、缓存和历史版本均未纳入。

## 目录

```text
challenge_cup_vision_submission/
├─ final_model/          # 最终 epoch29 双头 SegFormer-B3、最小推理代码与指标
├─ vlm_branch/           # Qwen3-VL 低频语义支路及双路融合演示
├─ ros2_ws/              # ROS 2 Humble 视觉节点、配置、启动文件和单元测试
├─ tools/                # 提交包完整性检查
├─ PACKAGE_MANIFEST.json # 自动生成的文件大小和 SHA-256 清单
└─ SHA256SUMS.txt         # 自动生成的全包校验值
```

## 三部分关系

1. `final_model` 连续输出草坪、积雪、落叶和保守可作业像素掩膜，是主视觉链路。
2. `vlm_branch` 低频输出场景、关注物和文字说明，只用于展示与否决建议，`control_authority=false`。
3. `ros2_ws` 负责相机订阅、掩膜/状态发布、诊断和超时失效关闭，不直接控制底盘或刀具。

请分别阅读三个子目录的 `README.md`。首次收到代码包后可先运行：

```bash
python tools/verify_package.py
python -m compileall -q final_model vlm_branch ros2_ws/src
```

## 最终产物口径

- 正式模型：`final_model/checkpoint/epoch29_best.pt`，SHA-256 为 `35c259ab1cfeaef8aa6544ee6e4dc2adb2307409830a26b1f6e4d8859db877dd`。
- VLM 底座：Qwen3-VL-2B-Instruct，作为第三方可下载依赖，不把约 4.1 GB 的模型缓存重复打入代码包。
- ROS2：保留双输出 ONNX 接口和失效关闭逻辑。被锁定测试拒绝的 B0 学生模型没有进入最终包，因此部署 ONNX 需要在正式导出并通过目标硬件回归后另行提供。

安全说明：本项目视觉输出只能作为机器人决策输入之一，不能替代急停、碰撞检测、激光雷达和人工使能链路。
