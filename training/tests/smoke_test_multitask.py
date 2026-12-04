from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grassseghb.multitask_data import (  # noqa: E402
    GooseCoverDataset,
    GrassMultiTaskDataset,
    cover_class_weights_from_manifest,
)
from grassseghb.multitask_engine import multitask_segmentation_loss  # noqa: E402
from grassseghb.multitask_model import (  # noqa: E402
    create_multitask_from_grass_checkpoint,
    verify_lawn_logits_preserved,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-data multi-task smoke test.")
    parser.add_argument("--grass-root", type=Path, required=True)
    parser.add_argument("--grass-manifests", type=Path, required=True)
    parser.add_argument("--goose-root", type=Path, required=True)
    parser.add_argument("--goose-manifests", type=Path, required=True)
    parser.add_argument("--grass-checkpoint", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, _ = create_multitask_from_grass_checkpoint(args.grass_checkpoint)
    difference = verify_lawn_logits_preserved(args.grass_checkpoint, model)
    assert difference <= 1e-6, difference
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.decode_head.classifier.cover.parameters():
        parameter.requires_grad_(True)

    height, width = 128, 160
    grass = GrassMultiTaskDataset(
        args.grass_root,
        args.grass_manifests / "train.csv",
        height,
        width,
        train=False,
    )[0]
    goose_dataset = GooseCoverDataset(
        args.goose_root,
        args.goose_manifests / "train.csv",
        height,
        width,
        train=True,
    )
    goose_index = next(
        index
        for index, row in enumerate(goose_dataset.rows)
        if int(row["snow_pixels"]) > 0 or int(row["leaves_pixels"]) > 0
    )
    goose = goose_dataset[goose_index]
    with torch.no_grad():
        grass_output = model(grass["image"].unsqueeze(0))
    goose_output = model(goose["image"].unsqueeze(0))
    assert grass_output["lawn"].shape == (1, 2, height, width)
    assert grass_output["cover"].shape == (1, 3, height, width)
    assert goose_output["cover"].shape == (1, 3, height, width)

    class_weights = cover_class_weights_from_manifest(
        args.goose_manifests / "train.csv"
    )
    loss, parts = multitask_segmentation_loss(
        goose_output["cover"],
        goose["cover_mask"].unsqueeze(0),
        class_weights,
        foreground_classes=(1, 2),
    )
    assert torch.isfinite(loss), parts
    loss.backward()
    gradient = model.model.decode_head.classifier.cover.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    print(
        "MULTITASK_SMOKE_OK",
        f"lawn_max_abs_diff={difference:.3g}",
        f"cover_loss={float(loss.detach()):.4f}",
        f"grass_shape={tuple(grass_output['lawn'].shape)}",
        f"cover_shape={tuple(goose_output['cover'].shape)}",
    )


if __name__ == "__main__":
    main()
