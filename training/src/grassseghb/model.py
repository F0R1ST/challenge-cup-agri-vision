from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)


DEFAULT_ARCHITECTURE = "segformer_b3"
DEFAULT_SEGFORMER_MODEL_ID = "nvidia/segformer-b3-finetuned-ade-512-512"
SUPPORTED_ARCHITECTURES = ("segformer_b3", "lraspp")
LABELS = {0: "non_mowable", 1: "mowable"}


class SegformerAdapter(nn.Module):
    """Expose Hugging Face SegFormer through the torchvision-style ``out`` API."""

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
        return {"out": logits}


def _segformer_b3_config(num_classes: int) -> object:
    try:
        from transformers import SegformerConfig
    except ImportError as exc:
        raise RuntimeError(
            "SegFormer 需要 transformers。请运行: "
            "python -m pip install "
            "--index-url https://pypi.org/simple \"transformers>=4.50,<6\" safetensors"
        ) from exc

    return SegformerConfig(
        num_channels=3,
        num_labels=num_classes,
        depths=[3, 4, 18, 3],
        hidden_sizes=[64, 128, 320, 512],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        sr_ratios=[8, 4, 2, 1],
        decoder_hidden_size=768,
        drop_path_rate=0.1,
        classifier_dropout_prob=0.1,
        id2label=LABELS,
        label2id={value: key for key, value in LABELS.items()},
        semantic_loss_ignore_index=255,
    )


def _create_segformer_b3(
    num_classes: int,
    pretrained: bool,
    model_id: str,
) -> nn.Module:
    try:
        from transformers import SegformerForSemanticSegmentation
    except ImportError as exc:
        _segformer_b3_config(num_classes)
        raise AssertionError("unreachable") from exc

    if pretrained:
        from transformers import SegformerConfig

        config = SegformerConfig.from_pretrained(model_id)
        config.num_labels = num_classes
        config.id2label = LABELS
        config.label2id = {value: key for key, value in LABELS.items()}
        config.semantic_loss_ignore_index = 255
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_id,
            config=config,
            ignore_mismatched_sizes=True,
        )
    else:
        model = SegformerForSemanticSegmentation(_segformer_b3_config(num_classes))
    return SegformerAdapter(model)


def _create_lraspp(num_classes: int, pretrained: bool) -> nn.Module:
    if pretrained:
        model = lraspp_mobilenet_v3_large(
            weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT
        )
        low_channels = model.classifier.low_classifier.in_channels
        high_channels = model.classifier.high_classifier.in_channels
        model.classifier.low_classifier = nn.Conv2d(low_channels, num_classes, 1)
        model.classifier.high_classifier = nn.Conv2d(high_channels, num_classes, 1)
        return model
    return lraspp_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
    )


def create_model(
    architecture: str = DEFAULT_ARCHITECTURE,
    num_classes: int = 2,
    pretrained: bool = True,
    model_id: str = DEFAULT_SEGFORMER_MODEL_ID,
) -> nn.Module:
    architecture = architecture.lower()
    if architecture == "segformer_b3":
        return _create_segformer_b3(num_classes, pretrained, model_id)
    if architecture == "lraspp":
        return _create_lraspp(num_classes, pretrained)
    raise ValueError(
        f"不支持的模型 {architecture!r}，可选值: {SUPPORTED_ARCHITECTURES}"
    )


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=device,
        weights_only=False,
    )
    architecture = checkpoint.get("architecture", "lraspp")
    model_id = checkpoint.get("model_id", DEFAULT_SEGFORMER_MODEL_ID)
    model = create_model(
        architecture=architecture,
        num_classes=2,
        pretrained=False,
        model_id=model_id,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


class MowableProbabilityWrapper(nn.Module):
    """ONNX-friendly wrapper returning the mowable probability map."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)["out"]
        return torch.softmax(logits, dim=1)[:, 1:2]
