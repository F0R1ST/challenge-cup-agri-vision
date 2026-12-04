# GrassSegHB ROS 2 视觉接口

该 ROS 2 Humble Python 包订阅相机图像，运行双输出 ONNX 部署模型，发布草坪、覆盖物、保守可作业掩膜、有效性和诊断信息。节点不发布 `/cmd_vel`，也不直接控制刀具；异常、输入过期或输出超时均失效关闭。

## 输出话题

| 话题 | 类型 | 含义 |
|---|---|---|
| `/vision/lawn_mask` | `sensor_msgs/Image` (`mono8`) | 0=non_mowable，1=mowable |
| `/vision/cover_mask` | `sensor_msgs/Image` (`mono8`) | 0=none，1=snow，2=fallen_leaves |
| `/vision/mowable_mask` | `sensor_msgs/Image` (`mono8`) | 0=禁止，255=视觉允许区域 |
| `/vision/vision_valid` | `std_msgs/Bool` | 最新视觉输出是否有效 |
| `/vision/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 延迟、置信度、模型哈希和状态 |
| `/vision/debug_panel` | `sensor_msgs/Image` (`bgr8`) | 可选三联调试图 |

## 构建

```bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select grassseghb_vision
source install/setup.bash
```

额外安装 `onnxruntime>=1.20,<2`。树莓派虚拟环境应使用 `--system-site-packages`，以便读取 ROS 2 Python 包。

## 启动

```bash
ros2 launch grassseghb_vision vision.launch.py \
  model:=/absolute/path/to/accepted_dual_head.onnx \
  input_topic:=/camera/image_raw
```

预处理参数默认读取包内 `config/preprocess.json`。ONNX 输入必须命名为 `image`，输出须包含 `lawn_logits` 和 `cover_logits`。

## 交付边界

本提交包中的正式验收模型是 `final_model/checkpoint/epoch29_best.pt`。此前 B0 学生模型未通过锁定集验收，因此本包不伪装提供“最终 ONNX 模型”；ROS2 部分交付的是经测试的接口、发布与失效关闭逻辑。正式部署时应只把重新导出且通过目标硬件回归的 ONNX 文件传给本节点。
