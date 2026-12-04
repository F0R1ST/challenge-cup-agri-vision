from __future__ import annotations

import os
import pathlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import nn

from .model import (
    DEFAULT_SEGFORMER_MODEL_ID,
    SEGFORMER_MODEL_IDS,
    create_model,
)


LAWN_LABELS = {0: "non_mowable", 1: "mowable"}
COVER_LABELS = {0: "none", 1: "snow", 2: "fallen_leaves"}


@contextmanager
def _portable_pathlib_unpickling() -> Iterator[None]:
    """Allow Linux checkpoints containing PosixPath values to load on Windows."""
    if os.name != "nt":
        yield
        return
    original = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    try:
        yield
    finally:
        pathlib.PosixPath = original  # type: ignore[misc,assignment]


def portable_torch_load(path: str | Path, map_location: Any = "cpu") -> dict[str, Any]:
    with _portable_pathlib_unpickling():
        return torch.load(
            Path(path),
            map_location=map_location,
            weights_only=False,
        )


class DualTaskClassifier(nn.Module):
    """Two independent semantic heads operating on one SegFormer decode map."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.lawn = nn.Conv2d(in_channels, len(LAWN_LABELS), kernel_size=1)
        self.cover = nn.Conv2d(in_channels, len(COVER_LABELS), kernel_size=1)
        nn.init.xavier_uniform_(self.lawn.weight)
        nn.init.zeros_(self.lawn.bias)
        nn.init.xavier_uniform_(self.cover.weight)
        nn.init.zeros_(self.cover.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        lawn_logits = self.lawn(features)
        cover_logits = self.cover(features)
        return torch.cat((lawn_logits, cover_logits), dim=1)


class MultiTaskSegformerAdapter(nn.Module):
    """Return lawn and temporary-cover logits from a single SegFormer pass."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.model(pixel_values=x).logits
        logits = F.interpolate(
            logits,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        lawn_logits = logits[:, : len(LAWN_LABELS)]
        cover_logits = logits[:, len(LAWN_LABELS) :]
        return {
            "out": lawn_logits,
            "lawn": lawn_logits,
            "cover": cover_logits,
        }


def _replace_classifier_with_dual_head(
    legacy_adapter: nn.Module,
    copy_lawn_head: bool,
) -> MultiTaskSegformerAdapter:
    if not hasattr(legacy_adapter, "model"):
        raise TypeError("Expected the legacy SegformerAdapter with a .model member.")
    hf_model = legacy_adapter.model
    old_classifier = hf_model.decode_head.classifier
    if not isinstance(old_classifier, nn.Conv2d):
        raise TypeError(
            "Unexpected SegFormer classifier type: "
            f"{type(old_classifier).__name__}"
        )
    if copy_lawn_head and old_classifier.out_channels != len(LAWN_LABELS):
        raise ValueError(
            "The warm-start classifier must have exactly two lawn classes, got "
            f"{old_classifier.out_channels}."
        )

    dual_classifier = DualTaskClassifier(old_classifier.in_channels)
    if copy_lawn_head:
        with torch.no_grad():
            dual_classifier.lawn.weight.copy_(old_classifier.weight)
            dual_classifier.lawn.bias.copy_(old_classifier.bias)
    hf_model.decode_head.classifier = dual_classifier
    hf_model.config.num_labels = len(LAWN_LABELS) + len(COVER_LABELS)
    hf_model.config.id2label = {
        0: "non_mowable",
        1: "mowable",
        2: "none",
        3: "snow",
        4: "fallen_leaves",
    }
    hf_model.config.label2id = {
        label: index for index, label in hf_model.config.id2label.items()
    }
    return MultiTaskSegformerAdapter(hf_model)


def create_multitask_from_grass_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[MultiTaskSegformerAdapter, dict[str, Any]]:
    """Warm-start a dual-head model while preserving the trained lawn logits."""
    checkpoint = portable_torch_load(checkpoint_path, map_location="cpu")
    architecture = checkpoint.get("architecture", "segformer_b3")
    if architecture != "segformer_b3":
        raise ValueError(
            "This final multi-task runtime requires a SegFormer-B3 checkpoint; "
            f"received {architecture!r}."
        )
    model_id = checkpoint.get("model_id", DEFAULT_SEGFORMER_MODEL_ID)
    legacy_model = create_model(
        architecture="segformer_b3",
        num_classes=len(LAWN_LABELS),
        pretrained=False,
        model_id=str(model_id),
    )
    missing, unexpected = legacy_model.load_state_dict(checkpoint["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Legacy checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    model = _replace_classifier_with_dual_head(legacy_model, copy_lawn_head=True)
    model.to(device)
    return model, checkpoint


def create_empty_multitask_model(
    device: torch.device | str = "cpu",
    architecture: str = "segformer_b3",
    model_id: str | None = None,
) -> MultiTaskSegformerAdapter:
    if architecture not in SEGFORMER_MODEL_IDS:
        raise ValueError(
            f"Multi-task SegFormer architecture must be one of "
            f"{tuple(SEGFORMER_MODEL_IDS)}, got {architecture!r}."
        )
    resolved_model_id = model_id or SEGFORMER_MODEL_IDS[architecture]
    legacy_model = create_model(
        architecture=architecture,
        num_classes=len(LAWN_LABELS),
        pretrained=False,
        model_id=resolved_model_id,
    )
    model = _replace_classifier_with_dual_head(legacy_model, copy_lawn_head=False)
    model.to(device)
    return model


def create_pretrained_multitask_model(
    architecture: str = "segformer_b0",
    model_id: str | None = None,
    device: torch.device | str = "cpu",
) -> MultiTaskSegformerAdapter:
    """Create a dual-head student from an official SegFormer initialization."""
    if architecture not in SEGFORMER_MODEL_IDS:
        raise ValueError(
            f"Student architecture must be one of {tuple(SEGFORMER_MODEL_IDS)}, "
            f"got {architecture!r}."
        )
    resolved_model_id = model_id or SEGFORMER_MODEL_IDS[architecture]
    legacy_model = create_model(
        architecture=architecture,
        num_classes=len(LAWN_LABELS),
        pretrained=True,
        model_id=resolved_model_id,
    )
    model = _replace_classifier_with_dual_head(
        legacy_model,
        copy_lawn_head=False,
    )
    model.to(device)
    return model


def load_multitask_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    weights: str = "auto",
) -> tuple[MultiTaskSegformerAdapter, dict[str, Any]]:
    checkpoint = portable_torch_load(checkpoint_path, map_location="cpu")
    if checkpoint.get("task") != "lawn_snow_leaves_multitask":
        raise ValueError(f"Not a supported multi-task checkpoint: {checkpoint_path}")
    if weights not in {"auto", "model", "ema"}:
        raise ValueError("weights must be one of: auto, model, ema")
    if weights == "ema" and "ema_model" not in checkpoint:
        raise KeyError(f"Checkpoint has no ema_model weights: {checkpoint_path}")
    weight_key = "ema_model" if weights in {"auto", "ema"} and "ema_model" in checkpoint else "model"
    architecture = str(checkpoint.get("architecture", "segformer_b3"))
    model_id = str(
        checkpoint.get("model_id")
        or SEGFORMER_MODEL_IDS.get(architecture, DEFAULT_SEGFORMER_MODEL_ID)
    )
    model = create_empty_multitask_model(
        device="cpu",
        architecture=architecture,
        model_id=model_id,
    )
    missing, unexpected = model.load_state_dict(checkpoint[weight_key], strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Multi-task checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    model.to(device)
    checkpoint["loaded_weight_key"] = weight_key
    return model, checkpoint


def verify_lawn_logits_preserved(
    legacy_checkpoint_path: str | Path,
    multitask_model: MultiTaskSegformerAdapter,
    height: int = 64,
    width: int = 96,
) -> float:
    """Return max absolute lawn-logit difference after expanding the classifier."""
    checkpoint = portable_torch_load(legacy_checkpoint_path, map_location="cpu")
    legacy_model = create_model(
        architecture="segformer_b3",
        num_classes=len(LAWN_LABELS),
        pretrained=False,
        model_id=str(checkpoint.get("model_id", DEFAULT_SEGFORMER_MODEL_ID)),
    )
    legacy_model.load_state_dict(checkpoint["model"], strict=True)
    legacy_model.eval()
    multitask_model = multitask_model.cpu().eval()
    generator = torch.Generator().manual_seed(20260805)
    sample = torch.randn((1, 3, height, width), generator=generator)
    with torch.inference_mode():
        old_logits = legacy_model(sample)["out"]
        new_logits = multitask_model(sample)["lawn"]
    return float((old_logits - new_logits).abs().max())


def multitask_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
