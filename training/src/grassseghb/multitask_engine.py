from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .engine import binary_boundary
from .multitask_data import IGNORE_INDEX


def masked_multiclass_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    foreground_classes: tuple[int, ...],
) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    valid = target != IGNORE_INDEX
    losses: list[torch.Tensor] = []
    for class_index in foreground_classes:
        class_target = (target == class_index) & valid
        if not bool(class_target.any()):
            continue
        class_probability = probabilities[:, class_index] * valid
        target_float = class_target.float()
        intersection = (class_probability * target_float).sum()
        denominator = class_probability.sum() + target_float.sum()
        losses.append(1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def multitask_segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    foreground_classes: tuple[int, ...],
    dice_weight: float = 0.5,
    boundary_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = target != IGNORE_INDEX
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return zero, {"loss": 0.0, "ce": 0.0, "dice": 0.0}

    per_pixel_ce = F.cross_entropy(
        logits,
        target,
        weight=class_weights,
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    pixel_weights = valid.float()
    if boundary_weight > 0:
        boundary_target = target.clone()
        boundary_target[~valid] = 0
        boundary = binary_boundary(boundary_target).float() * valid
        pixel_weights = pixel_weights * (1.0 + boundary_weight * boundary)
    ce = (per_pixel_ce * pixel_weights).sum() / pixel_weights.sum().clamp_min(1.0)
    dice = masked_multiclass_dice_loss(logits, target, foreground_classes)
    total = ce + dice_weight * dice
    return total, {
        "loss": float(total.detach()),
        "ce": float(ce.detach()),
        "dice": float(dice.detach()),
    }


@dataclass
class MultiClassMetricAccumulator:
    num_classes: int
    device: torch.device

    def __post_init__(self) -> None:
        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes),
            dtype=torch.float64,
            device=self.device,
        )

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        valid = (target >= 0) & (target < self.num_classes)
        encoded = self.num_classes * target[valid] + prediction[valid]
        self.confusion += torch.bincount(
            encoded,
            minlength=self.num_classes**2,
        ).reshape(self.num_classes, self.num_classes)

    def compute(self, label_names: dict[int, str]) -> dict[str, float]:
        cm = self.confusion
        true_count = cm.sum(dim=1)
        pred_count = cm.sum(dim=0)
        intersection = cm.diag()
        union = true_count + pred_count - intersection
        iou = intersection / union.clamp_min(1.0)
        precision = intersection / pred_count.clamp_min(1.0)
        recall = intersection / true_count.clamp_min(1.0)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-9)
        result = {
            "pixel_accuracy": float(
                (intersection.sum() / cm.sum().clamp_min(1.0)).cpu()
            ),
            "miou": float(iou.mean().cpu()),
        }
        for index in range(self.num_classes):
            name = label_names[index]
            result[f"iou_{name}"] = float(iou[index].cpu())
            result[f"precision_{name}"] = float(precision[index].cpu())
            result[f"recall_{name}"] = float(recall[index].cpu())
            result[f"f1_{name}"] = float(f1[index].cpu())
        return result


def add_lawn_safety_metrics(
    metrics: dict[str, float],
    accumulator: MultiClassMetricAccumulator,
) -> dict[str, float]:
    cm = accumulator.confusion
    true_non_mowable = cm[0].sum().clamp_min(1.0)
    metrics["dangerous_false_mowable_rate"] = float(
        (cm[0, 1] / true_non_mowable).cpu()
    )
    return metrics

