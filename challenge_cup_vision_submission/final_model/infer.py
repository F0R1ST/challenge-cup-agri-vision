from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoint" / "epoch29_best.pt"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grassseghb.multitask_model import load_multitask_checkpoint  # noqa: E402


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用最终 epoch29 双头 SegFormer 模型进行单图或目录推理。"
    )
    parser.add_argument("input", type=Path, help="输入图像或图像目录")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--mowable-threshold", type=float, default=0.65)
    parser.add_argument("--cover-threshold", type=float, default=0.50)
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前环境未检测到可用 GPU。")
    return torch.device(requested)


def list_images(input_path: Path) -> list[Path]:
    resolved = input_path.expanduser().resolve()
    if resolved.is_file() and resolved.suffix.lower() in IMAGE_SUFFIXES:
        return [resolved]
    if resolved.is_dir():
        return sorted(
            path for path in resolved.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    raise FileNotFoundError(f"没有找到可读取的图像：{resolved}")


def read_image(path: Path) -> np.ndarray:
    payload = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"图像解码失败：{path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"图像编码失败：{path}")
    encoded.tofile(path)


class FinalModelRuntime:
    def __init__(
        self,
        checkpoint: Path,
        device: torch.device,
        *,
        height: int,
        width: int,
        mowable_threshold: float,
        cover_threshold: float,
    ) -> None:
        if height <= 0 or width <= 0:
            raise ValueError("输入尺寸必须为正整数。")
        for name, value in (
            ("mowable_threshold", mowable_threshold),
            ("cover_threshold", cover_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须位于 [0, 1]。")
        self.device = device
        self.height = height
        self.width = width
        self.mowable_threshold = mowable_threshold
        self.cover_threshold = cover_threshold
        self.model, self.metadata = load_multitask_checkpoint(
            checkpoint.expanduser().resolve(), device=device
        )
        self.model.eval()
        if device.type == "cuda":
            self.model.to(memory_format=torch.channels_last)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> dict[str, object]:
        original_height, original_width = frame_bgr.shape[:2]
        resized = cv2.resize(
            frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(self.device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)
        tensor = (tensor - self.mean) / self.std
        if self.device.type == "cuda":
            tensor = tensor.contiguous(memory_format=torch.channels_last)
            autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize()
        else:
            tensor = tensor.contiguous()
            autocast = nullcontext()

        started = time.perf_counter()
        with autocast:
            output = self.model(tensor)
        lawn_probability = torch.softmax(output["lawn"].float(), dim=1)[0, 1]
        cover_probability = torch.softmax(output["cover"].float(), dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000.0

        cover_mask = cover_probability.argmax(dim=0)
        target_confidence = torch.maximum(cover_probability[1], cover_probability[2])
        cover_mask = torch.where(
            (cover_mask != 0) & (target_confidence < self.cover_threshold),
            torch.zeros_like(cover_mask),
            cover_mask,
        )
        lawn_mask = (lawn_probability >= 0.50).to(torch.uint8)
        mowable_mask = (
            (lawn_probability >= self.mowable_threshold) & (cover_mask == 0)
        ).to(torch.uint8)

        lawn_small = lawn_mask.cpu().numpy()
        cover_small = cover_mask.to(torch.uint8).cpu().numpy()
        mowable_small = mowable_mask.cpu().numpy()
        size = (original_width, original_height)
        lawn = cv2.resize(lawn_small, size, interpolation=cv2.INTER_NEAREST)
        cover = cv2.resize(cover_small, size, interpolation=cv2.INTER_NEAREST)
        mowable = cv2.resize(mowable_small, size, interpolation=cv2.INTER_NEAREST)

        overlay = frame_bgr.copy()
        tint = np.zeros_like(overlay)
        safe = mowable == 1
        snow = cover == 1
        leaves = cover == 2
        tint[safe] = (70, 210, 80)
        tint[snow] = (255, 200, 70)
        tint[leaves] = (45, 145, 240)
        active = safe | snow | leaves
        overlay[active] = cv2.addWeighted(overlay, 0.58, tint, 0.42, 0)[active]
        return {
            "lawn_mask": lawn,
            "cover_mask": cover,
            "mowable_mask": mowable * 255,
            "overlay": overlay,
            "metrics": {
                "mowable_ratio": round(float(mowable_small.mean()), 6),
                "snow_ratio": round(float((cover_small == 1).mean()), 6),
                "fallen_leaves_ratio": round(float((cover_small == 2).mean()), 6),
                "latency_ms": round(latency_ms, 1),
            },
        }


def main() -> int:
    args = parse_args()
    images = list_images(args.input)
    if not images:
        raise FileNotFoundError(f"目录中没有支持的图像：{args.input.resolve()}")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = FinalModelRuntime(
        args.checkpoint,
        resolve_device(args.device),
        height=args.height,
        width=args.width,
        mowable_threshold=args.mowable_threshold,
        cover_threshold=args.cover_threshold,
    )

    summary: list[dict[str, object]] = []
    for index, image_path in enumerate(images):
        frame = read_image(image_path)
        prediction = runtime.predict(frame)
        prefix = f"{index:04d}_{image_path.stem}" if len(images) > 1 else image_path.stem
        write_image(output_dir / f"{prefix}_overlay.jpg", prediction["overlay"])
        write_image(output_dir / f"{prefix}_lawn.png", prediction["lawn_mask"])
        write_image(output_dir / f"{prefix}_cover.png", prediction["cover_mask"])
        write_image(output_dir / f"{prefix}_mowable.png", prediction["mowable_mask"])
        row = {"image": str(image_path), **prediction["metrics"]}
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False))

    payload = {
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "architecture": runtime.metadata.get("architecture"),
        "global_epoch": runtime.metadata.get("global_epoch"),
        "loaded_weight_key": runtime.metadata.get("loaded_weight_key"),
        "device": str(runtime.device),
        "images": summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"结果已保存：{output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
