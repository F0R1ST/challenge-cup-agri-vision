from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np


LAWN_COLORS = np.asarray(((45, 45, 45), (40, 190, 75)), dtype=np.uint8)
COVER_COLORS = np.asarray(
    ((45, 45, 45), (80, 190, 255), (225, 135, 45)), dtype=np.uint8
)


class OnnxSession(Protocol):
    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]: ...


@dataclass(frozen=True)
class Prediction:
    lawn_mask: np.ndarray
    cover_mask: np.ndarray
    mowable_mask: np.ndarray
    mean_lawn_confidence: float
    mean_cover_confidence: float
    mowable_ratio: float


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_session(model_path: str | Path, threads: int = 4) -> OnnxSession:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on target environment
        raise RuntimeError(
            "onnxruntime is required; install on the Pi with "
            "'python -m pip install onnxruntime>=1.20,<2'"
        ) from exc

    resolved = Path(model_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX model does not exist: {resolved}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads))
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(resolved),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_names = [item.name for item in session.get_inputs()]
    output_names = [item.name for item in session.get_outputs()]
    if input_names != ["image"]:
        raise ValueError(f"Unexpected ONNX inputs: {input_names}; expected ['image']")
    required_outputs = {"lawn_logits", "cover_logits"}
    if not required_outputs.issubset(output_names):
        raise ValueError(
            f"Unexpected ONNX outputs: {output_names}; expected {sorted(required_outputs)}"
        )
    return session


def load_preprocess(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Preprocess configuration does not exist: {resolved}")
    config = json.loads(resolved.read_text(encoding="utf-8"))
    required = {"height", "width", "mean", "std"}
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Preprocess configuration is missing keys: {missing}")
    if config.get("color_order", "RGB") != "RGB":
        raise ValueError("Only RGB model input is supported")
    if config.get("geometry", "center_crop_to_model_aspect_then_resize") != (
        "center_crop_to_model_aspect_then_resize"
    ):
        raise ValueError("Unsupported preprocess geometry")
    height = int(config["height"])
    width = int(config["width"])
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid model input size: {(height, width)}")
    if len(config["mean"]) != 3 or len(config["std"]) != 3:
        raise ValueError("mean and std must each contain three channels")
    if any(float(value) <= 0.0 for value in config["std"]):
        raise ValueError("std values must be positive")
    return config


def center_crop(frame_bgr: np.ndarray, target_ratio: float) -> np.ndarray:
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got {frame_bgr.shape}")
    if target_ratio <= 0.0:
        raise ValueError("target_ratio must be positive")
    height, width = frame_bgr.shape[:2]
    current = width / height
    if current > target_ratio:
        crop_width = max(1, round(height * target_ratio))
        left = (width - crop_width) // 2
        return frame_bgr[:, left : left + crop_width]
    crop_height = max(1, round(width / target_ratio))
    top = (height - crop_height) // 2
    return frame_bgr[top : top + crop_height, :]


def prepare_image(frame_bgr: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    import cv2

    height = int(config["height"])
    width = int(config["width"])
    cropped = center_crop(frame_bgr, width / height)
    resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray(config["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config["std"], dtype=np.float32).reshape(1, 1, 3)
    normalized = (rgb - mean) / std
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def prediction_from_logits(
    lawn_logits: np.ndarray,
    cover_logits: np.ndarray,
    *,
    min_lawn_confidence: float,
    min_cover_none_confidence: float,
) -> Prediction:
    if lawn_logits.ndim != 4 or lawn_logits.shape[0] != 1 or lawn_logits.shape[1] != 2:
        raise ValueError(
            f"Expected lawn logits [1,2,H,W], got {lawn_logits.shape}"
        )
    if cover_logits.ndim != 4 or cover_logits.shape[0] != 1 or cover_logits.shape[1] != 3:
        raise ValueError(
            f"Expected cover logits [1,3,H,W], got {cover_logits.shape}"
        )
    if lawn_logits.shape[2:] != cover_logits.shape[2:]:
        raise ValueError("Lawn and cover output sizes differ")
    for name, value in (
        ("min_lawn_confidence", min_lawn_confidence),
        ("min_cover_none_confidence", min_cover_none_confidence),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")

    lawn_probabilities = _softmax(lawn_logits.astype(np.float32, copy=False))[0]
    cover_probabilities = _softmax(cover_logits.astype(np.float32, copy=False))[0]
    lawn_mask = lawn_probabilities.argmax(axis=0).astype(np.uint8)
    cover_mask = cover_probabilities.argmax(axis=0).astype(np.uint8)
    lawn_confidence = lawn_probabilities.max(axis=0)
    cover_confidence = cover_probabilities.max(axis=0)

    safe = (
        (lawn_mask == 1)
        & (lawn_probabilities[1] >= float(min_lawn_confidence))
        & (cover_mask == 0)
        & (cover_probabilities[0] >= float(min_cover_none_confidence))
    )
    mowable_mask = np.where(safe, 255, 0).astype(np.uint8)
    return Prediction(
        lawn_mask=lawn_mask,
        cover_mask=cover_mask,
        mowable_mask=mowable_mask,
        mean_lawn_confidence=float(lawn_confidence.mean()),
        mean_cover_confidence=float(cover_confidence.mean()),
        mowable_ratio=float(safe.mean()),
    )


def predict(
    session: OnnxSession,
    input_tensor: np.ndarray,
    *,
    min_lawn_confidence: float,
    min_cover_none_confidence: float,
) -> Prediction:
    lawn_logits, cover_logits = session.run(
        ["lawn_logits", "cover_logits"], {"image": input_tensor}
    )
    return prediction_from_logits(
        lawn_logits,
        cover_logits,
        min_lawn_confidence=min_lawn_confidence,
        min_cover_none_confidence=min_cover_none_confidence,
    )


def make_debug_panel(frame_bgr: np.ndarray, prediction: Prediction) -> np.ndarray:
    import cv2

    height, width = prediction.lawn_mask.shape
    cropped = center_crop(frame_bgr, width / height)
    original = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    lawn_rgb = LAWN_COLORS[prediction.lawn_mask]
    cover_rgb = COVER_COLORS[prediction.cover_mask]
    lawn_bgr = cv2.cvtColor(lawn_rgb, cv2.COLOR_RGB2BGR)
    cover_bgr = cv2.cvtColor(cover_rgb, cv2.COLOR_RGB2BGR)
    lawn_overlay = cv2.addWeighted(original, 0.55, lawn_bgr, 0.45, 0.0)
    cover_overlay = cv2.addWeighted(original, 0.55, cover_bgr, 0.45, 0.0)
    return np.concatenate((original, lawn_overlay, cover_overlay), axis=1)
