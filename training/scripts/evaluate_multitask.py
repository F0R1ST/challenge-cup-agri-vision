from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grassseghb.data import denormalize  # noqa: E402
from grassseghb.multitask_data import (  # noqa: E402
    GooseCoverDataset,
    GrassMultiTaskDataset,
)
from grassseghb.multitask_engine import (  # noqa: E402
    MultiClassMetricAccumulator,
    add_lawn_safety_metrics,
)
from grassseghb.multitask_model import (  # noqa: E402
    COVER_LABELS,
    LAWN_LABELS,
    load_multitask_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate lawn and cover heads.")
    parser.add_argument("--grass-root", type=Path, required=True)
    parser.add_argument("--grass-manifest", type=Path, required=True)
    parser.add_argument("--goose-root", type=Path, required=True)
    parser.add_argument("--goose-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--save-samples", type=int, default=24)
    parser.add_argument("--amp-dtype", choices=("none", "fp16", "bf16"), default="bf16")
    return parser.parse_args()


def make_loader(dataset: Any, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def autocast_context(device: torch.device, amp_dtype: str):
    enabled = device.type == "cuda" and amp_dtype != "none"
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=enabled)


def colorize(mask: np.ndarray, task: str) -> Image.Image:
    if task == "lawn":
        palette = np.asarray(((45, 45, 45), (40, 190, 75)), dtype=np.uint8)
    else:
        palette = np.asarray(((45, 45, 45), (80, 190, 255), (225, 135, 45)), dtype=np.uint8)
    safe = np.clip(mask, 0, len(palette) - 1)
    output = palette[safe]
    output[mask == 255] = (0, 0, 0)
    return Image.fromarray(output, mode="RGB")


def save_triptych(
    image_tensor: torch.Tensor,
    target: torch.Tensor,
    prediction: torch.Tensor,
    task: str,
    path: Path,
) -> None:
    original_array = (
        denormalize(image_tensor.cpu()).permute(1, 2, 0).numpy() * 255
    ).astype(np.uint8)
    original = Image.fromarray(original_array, mode="RGB")
    target_image = colorize(target.cpu().numpy(), task)
    prediction_image = colorize(prediction.cpu().numpy(), task)
    canvas = Image.new("RGB", (original.width * 3, original.height + 28), "white")
    canvas.paste(original, (0, 28))
    canvas.paste(target_image, (original.width, 28))
    canvas.paste(prediction_image, (original.width * 2, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "image", fill="black")
    draw.text((original.width + 8, 7), "ground truth", fill="black")
    draw.text((original.width * 2 + 8, 7), "prediction", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    task: str,
    output_dir: Path,
    save_samples: int,
    amp_dtype: str,
) -> dict[str, float]:
    labels = LAWN_LABELS if task == "lawn" else COVER_LABELS
    mask_key = "lawn_mask" if task == "lawn" else "cover_mask"
    meter = MultiClassMetricAccumulator(len(labels), device)
    model.eval()
    saved = 0
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        target = batch[mask_key].to(device, non_blocking=True)
        with autocast_context(device, amp_dtype):
            logits = model(image)[task]
        prediction = logits.argmax(dim=1)
        meter.update(prediction, target)
        for index in range(image.shape[0]):
            if saved >= save_samples:
                break
            if task == "cover" and not bool(((target[index] == 1) | (target[index] == 2)).any()):
                continue
            save_triptych(
                batch["image"][index],
                batch[mask_key][index],
                prediction[index].cpu(),
                task,
                output_dir / "visualizations" / task / f"{saved:03d}.jpg",
            )
            saved += 1
    metrics = meter.compute(labels)
    if task == "lawn":
        add_lawn_safety_metrics(metrics, meter)
    else:
        metrics["target_miou"] = 0.5 * (
            metrics["iou_snow"] + metrics["iou_fallen_leaves"]
        )
    return metrics


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_multitask_checkpoint(args.checkpoint, device=device)
    input_size = checkpoint.get("input_size", [512, 672])
    height, width = int(input_size[0]), int(input_size[1])
    grass_dataset = GrassMultiTaskDataset(
        args.grass_root,
        args.grass_manifest,
        height,
        width,
        train=False,
    )
    goose_dataset = GooseCoverDataset(
        args.goose_root,
        args.goose_manifest,
        height,
        width,
        train=False,
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    grass_metrics = evaluate(
        model,
        make_loader(grass_dataset, args.batch_size, args.num_workers),
        device,
        "lawn",
        output_dir,
        args.save_samples,
        args.amp_dtype,
    )
    goose_metrics = evaluate(
        model,
        make_loader(goose_dataset, args.batch_size, args.num_workers),
        device,
        "cover",
        output_dir,
        args.save_samples,
        args.amp_dtype,
    )
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint.get("global_epoch"),
        "grass_manifest": str(args.grass_manifest.resolve()),
        "goose_manifest": str(args.goose_manifest.resolve()),
        "grass_images": len(grass_dataset),
        "goose_images": len(goose_dataset),
        "grass_metrics": grass_metrics,
        "goose_metrics": goose_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

