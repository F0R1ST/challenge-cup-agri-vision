from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def binary_boundary(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Return a one-pixel-ish morphological boundary for N×H×W binary masks."""
    mask_float = mask.unsqueeze(1).float()
    padding = kernel_size // 2
    dilated = F.max_pool2d(mask_float, kernel_size, stride=1, padding=padding)
    eroded = -F.max_pool2d(-mask_float, kernel_size, stride=1, padding=padding)
    return (dilated - eroded > 0).squeeze(1)


def foreground_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits, dim=1)[:, 1]
    target_float = (target == 1).float()
    intersection = (probability * target_float).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + target_float.sum(dim=(1, 2))
    dice = (2 * intersection + 1.0) / (denominator + 1.0)
    return 1.0 - dice.mean()


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    dice_weight: float = 0.5,
    boundary_weight: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    per_pixel_ce = F.cross_entropy(
        logits,
        target,
        weight=class_weights,
        reduction="none",
    )
    if boundary_weight > 0:
        boundary = binary_boundary(target).float()
        ce = (per_pixel_ce * (1.0 + boundary_weight * boundary)).mean()
    else:
        ce = per_pixel_ce.mean()
    dice = foreground_dice_loss(logits, target)
    total = ce + dice_weight * dice
    return total, {
        "loss": float(total.detach()),
        "ce": float(ce.detach()),
        "dice": float(dice.detach()),
    }


@dataclass
class MetricAccumulator:
    device: torch.device
    boundary_tolerance: int = 2

    def __post_init__(self) -> None:
        self.confusion = torch.zeros((2, 2), dtype=torch.float64, device=self.device)
        self.matched_pred_boundary = torch.tensor(0.0, device=self.device)
        self.total_pred_boundary = torch.tensor(0.0, device=self.device)
        self.matched_true_boundary = torch.tensor(0.0, device=self.device)
        self.total_true_boundary = torch.tensor(0.0, device=self.device)

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        valid = (target >= 0) & (target < 2)
        encoded = 2 * target[valid] + prediction[valid]
        self.confusion += torch.bincount(encoded, minlength=4).reshape(2, 2)

        pred_boundary = binary_boundary(prediction)
        true_boundary = binary_boundary(target)
        kernel = 2 * self.boundary_tolerance + 1
        pred_dilated = F.max_pool2d(
            pred_boundary.unsqueeze(1).float(),
            kernel,
            stride=1,
            padding=self.boundary_tolerance,
        ).squeeze(1) > 0
        true_dilated = F.max_pool2d(
            true_boundary.unsqueeze(1).float(),
            kernel,
            stride=1,
            padding=self.boundary_tolerance,
        ).squeeze(1) > 0
        self.matched_pred_boundary += (pred_boundary & true_dilated).sum()
        self.total_pred_boundary += pred_boundary.sum()
        self.matched_true_boundary += (true_boundary & pred_dilated).sum()
        self.total_true_boundary += true_boundary.sum()

    def compute(self) -> dict[str, float]:
        cm = self.confusion
        true_count = cm.sum(dim=1)
        pred_count = cm.sum(dim=0)
        intersection = cm.diag()
        union = true_count + pred_count - intersection
        iou = intersection / union.clamp_min(1.0)
        pixel_accuracy = intersection.sum() / cm.sum().clamp_min(1.0)

        boundary_precision = self.matched_pred_boundary / self.total_pred_boundary.clamp_min(1)
        boundary_recall = self.matched_true_boundary / self.total_true_boundary.clamp_min(1)
        boundary_f1 = (
            2
            * boundary_precision
            * boundary_recall
            / (boundary_precision + boundary_recall).clamp_min(1e-9)
        )

        dangerous_false_mowable = cm[0, 1] / true_count[0].clamp_min(1.0)
        mowable_recall = cm[1, 1] / true_count[1].clamp_min(1.0)
        mowable_precision = cm[1, 1] / pred_count[1].clamp_min(1.0)
        return {
            "pixel_accuracy": float(pixel_accuracy.cpu()),
            "iou_non_mowable": float(iou[0].cpu()),
            "iou_mowable": float(iou[1].cpu()),
            "miou": float(iou.mean().cpu()),
            "mowable_precision": float(mowable_precision.cpu()),
            "mowable_recall": float(mowable_recall.cpu()),
            "dangerous_false_mowable_rate": float(dangerous_false_mowable.cpu()),
            "boundary_precision": float(boundary_precision.cpu()),
            "boundary_recall": float(boundary_recall.cpu()),
            "boundary_f1": float(boundary_f1.cpu()),
        }

