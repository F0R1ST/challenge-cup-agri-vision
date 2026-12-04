# VLM 低频语义支路

这是最终演示支路：Qwen3-VL-2B-Instruct 负责低频场景与关注物语义说明，`final_model` 中的像素模型持续负责草坪、积雪和落叶定位。VLM 输出明确包含 `control_authority=false`，不发布运动指令。

## 文件

- `camera_demo.py`：摄像头双路融合演示；空格触发语义分析，`A` 切换低频自动分析，`S` 保存画面，`Q/Esc` 退出。
- `analyze_image.py`：单图融合分析并生成 JSON/预览图。
- `batch_analyze.py`：批量运行固定 ROI 的 VLM 语义分析。
- `vlm_runtime.py`：最终提示词、短 JSON Schema、解析和失效保守逻辑。
- `segmentation_runtime.py`：调用相邻 `final_model` 的正式检查点。

## 准备模型

第三方 Qwen 权重约 4.1 GB，不随本代码包重复提交。安装依赖和 PyTorch 后执行：

```bash
python -m pip install -r requirements.txt
python download_model.py --output models/Qwen3-VL-2B-Instruct
```

默认模型 ID 为 `Qwen/Qwen3-VL-2B-Instruct`。也可以在运行命令中通过 `--model` 指定本地目录或模型 ID。

## 运行

```bash
python analyze_image.py path/to/image.jpg
python camera_demo.py --camera 0
python batch_analyze.py path/to/images --max-images 10
```

摄像头融合演示默认需要 CUDA；如只演示 VLM，可传入 `--no-segmentation`。VLM 只提供 `CLEAR/ALERT/REVIEW` 建议和文字解释，不能单独作为车辆放行依据。
