from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from vlm_runtime import ROI_TOP_RATIO


PROJECT_ROOT = Path(__file__).resolve().parent
SUBMISSION_ROOT = PROJECT_ROOT.parent
MODEL_PROJECT = SUBMISSION_ROOT / "final_model"
DEFAULT_CHECKPOINT = (
    MODEL_PROJECT / "checkpoint" / "epoch29_best.pt"
)
sys.path.insert(0, str(MODEL_PROJECT / "src"))

from grassseghb.multitask_model import load_multitask_checkpoint  # noqa: E402


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class SegmentationResult:
    overlay_bgr: np.ndarray
    lawn_mask: np.ndarray
    cover_mask: np.ndarray
    mowable_mask: np.ndarray
    mowable_ratio: float
    snow_ratio: float
    fallen_leaves_ratio: float
    latency_ms: float

    def as_dict(self) -> dict[str, float]:
        return {
            "mowable_ratio": round(self.mowable_ratio, 6),
            "snow_ratio": round(self.snow_ratio, 6),
            "fallen_leaves_ratio": round(self.fallen_leaves_ratio, 6),
            "latency_ms": round(self.latency_ms, 1),
        }


class SegmentationRuntime:
    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        *,
        height: int = 512,
        width: int = 672,
        mowable_threshold: float = 0.65,
        cover_threshold: float = 0.50,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到CUDA，无法加载实时分割模型。")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"分割模型不存在：{self.checkpoint}")
        self.height = height
        self.width = width
        self.mowable_threshold = mowable_threshold
        self.cover_threshold = cover_threshold
        self.device = torch.device("cuda")
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

        print(f"正在加载实时分割模型：{self.checkpoint}")
        self.model, self.metadata = load_multitask_checkpoint(self.checkpoint, device=self.device)
        self.model.eval().to(memory_format=torch.channels_last)
        print(f"分割模型加载完成：epoch {self.metadata.get('global_epoch')}")

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> SegmentationResult:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must be an HxWx3 BGR image")
        original_height, original_width = frame_bgr.shape[:2]
        resized = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(self.device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)
        tensor = ((tensor - self.mean) / self.std).contiguous(memory_format=torch.channels_last)

        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = self.model(tensor)
        lawn_probability = torch.softmax(output["lawn"].float(), dim=1)[0, 1]
        cover_probability = torch.softmax(output["cover"].float(), dim=1)[0]
        cover_mask_tensor = cover_probability.argmax(dim=0)
        cover_confidence = torch.maximum(cover_probability[1], cover_probability[2])
        cover_mask_tensor = torch.where(
            (cover_mask_tensor != 0) & (cover_confidence < self.cover_threshold),
            torch.zeros_like(cover_mask_tensor),
            cover_mask_tensor,
        )
        lawn_mask_tensor = (lawn_probability >= 0.50).to(torch.uint8)
        mowable_mask_tensor = (
            (lawn_probability >= self.mowable_threshold) & (cover_mask_tensor == 0)
        ).to(torch.uint8)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000.0

        lawn_small = lawn_mask_tensor.cpu().numpy()
        cover_small = cover_mask_tensor.to(torch.uint8).cpu().numpy()
        mowable_small = mowable_mask_tensor.cpu().numpy()
        lawn_mask = cv2.resize(lawn_small, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
        cover_mask = cv2.resize(cover_small, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
        mowable_mask = cv2.resize(
            mowable_small, (original_width, original_height), interpolation=cv2.INTER_NEAREST
        )
        overlay = frame_bgr.copy()
        tint = np.zeros_like(overlay)
        active = np.zeros((original_height, original_width), dtype=bool)
        mowable = mowable_mask == 1
        snow = cover_mask == 1
        leaves = cover_mask == 2
        tint[mowable] = (70, 210, 80)
        tint[snow] = (255, 200, 70)
        tint[leaves] = (45, 145, 240)
        active |= mowable | snow | leaves
        overlay[active] = cv2.addWeighted(overlay, 0.58, tint, 0.42, 0)[active]

        return SegmentationResult(
            overlay_bgr=overlay,
            lawn_mask=lawn_mask,
            cover_mask=cover_mask,
            mowable_mask=mowable_mask,
            mowable_ratio=float(mowable_small.mean()),
            snow_ratio=float((cover_small == 1).mean()),
            fallen_leaves_ratio=float((cover_small == 2).mean()),
            latency_ms=latency_ms,
        )

    def prewarm(self) -> SegmentationResult:
        return self.predict(np.zeros((480, 640, 3), dtype=np.uint8))


def select_detail_roi(
    frame_bgr: np.ndarray,
    result: SegmentationResult,
    *,
    min_component_ratio: float = 0.0005,
    margin_ratio: float = 0.30,
) -> tuple[np.ndarray, dict[str, object]]:
    """Choose a model-guided cover crop, falling back to the robot-front ROI."""
    height, width = frame_bgr.shape[:2]
    target = (result.cover_mask != 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(target, connectivity=8)
    minimum_area = max(8, round(height * width * min_component_ratio))
    candidates = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= minimum_area]
    if candidates:
        index = max(candidates, key=lambda item: stats[item, cv2.CC_STAT_AREA])
        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        box_width = int(stats[index, cv2.CC_STAT_WIDTH])
        box_height = int(stats[index, cv2.CC_STAT_HEIGHT])
        margin_x = max(24, round(box_width * margin_ratio))
        margin_y = max(24, round(box_height * margin_ratio))
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(width, x + box_width + margin_x)
        y2 = min(height, y + box_height + margin_y)
        if x2 - x1 >= 32 and y2 - y1 >= 32:
            classes = result.cover_mask[y : y + box_height, x : x + box_width]
            snow = int((classes == 1).sum())
            leaves = int((classes == 2).sum())
            return frame_bgr[y1:y2, x1:x2].copy(), {
                "strategy": "segmentation_cover_component",
                "bbox_xyxy": [x1, y1, x2, y2],
                "dominant_cover": "snow" if snow >= leaves else "fallen_leaves",
            }

    top = max(0, min(height - 1, round(height * ROI_TOP_RATIO)))
    return frame_bgr[top:height].copy(), {
        "strategy": "robot_front_fallback",
        "bbox_xyxy": [0, top, width, height],
        "dominant_cover": None,
    }


__all__ = [
    "DEFAULT_CHECKPOINT",
    "SegmentationResult",
    "SegmentationRuntime",
    "select_detail_roi",
]
