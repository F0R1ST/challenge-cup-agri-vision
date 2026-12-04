from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

from .data import GrassSegDataset, IMAGENET_MEAN, IMAGENET_STD


IGNORE_INDEX = 255
GOOSE_SNOW_ID = 2
GOOSE_LEAVES_ID = 5
GOOSE_IGNORE_IDS = (0, 8, 56)  # undefined, ego_vehicle, outlier


def read_rows(manifest_path: str | Path) -> list[dict[str, str]]:
    with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")
    return rows


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


class GrassMultiTaskDataset(Dataset):
    """Expose the existing GrassSegHB transforms through the multi-task API."""

    def __init__(
        self,
        dataset_root: str | Path,
        manifest_path: str | Path,
        height: int,
        width: int,
        train: bool,
    ) -> None:
        self.dataset = GrassSegDataset(
            dataset_root=dataset_root,
            manifest_path=manifest_path,
            height=height,
            width=width,
            train=train,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, lawn_mask, path = self.dataset[index]
        cover_mask = torch.full_like(lawn_mask, IGNORE_INDEX)
        return {
            "image": image,
            "lawn_mask": lawn_mask,
            "cover_mask": cover_mask,
            "source": "grassseghb",
            "path": path,
        }


class GooseCoverDataset(Dataset):
    """GOOSE visible-light data mapped to none/snow/fallen-leaves."""

    def __init__(
        self,
        dataset_root: str | Path,
        manifest_path: str | Path,
        height: int,
        width: int,
        train: bool,
    ) -> None:
        self.root = Path(dataset_root).expanduser().resolve()
        self.rows = read_rows(manifest_path)
        self.height = height
        self.width = width
        self.train = train
        self.color_jitter = ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.12,
            hue=0.025,
        )

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _positive_bbox(mask_array: np.ndarray) -> tuple[int, int, int, int] | None:
        positive = (mask_array == GOOSE_SNOW_ID) | (mask_array == GOOSE_LEAVES_ID)
        ys, xs = np.nonzero(positive)
        if xs.size == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    def _crop_box(
        self,
        image_width: int,
        image_height: int,
        bbox: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, int, int]:
        target_ratio = self.width / self.height
        if self.train:
            scale = float(torch.empty(1).uniform_(0.72, 1.0).item())
        else:
            scale = 1.0

        crop_height = max(1, min(image_height, round(image_height * scale)))
        crop_width = max(1, round(crop_height * target_ratio))
        if crop_width > image_width:
            crop_width = image_width
            crop_height = max(1, round(crop_width / target_ratio))

        max_left = max(0, image_width - crop_width)
        max_top = max(0, image_height - crop_height)
        if not self.train:
            return max_top // 2, max_left // 2, crop_height, crop_width

        use_positive = bbox is not None and torch.rand(1).item() < 0.85
        if use_positive:
            x0, y0, x1, y1 = bbox
            target_x = int(torch.randint(x0, max(x0 + 1, x1), (1,)).item())
            target_y = int(torch.randint(y0, max(y0 + 1, y1), (1,)).item())
            left_low = max(0, target_x - crop_width + 1)
            left_high = min(max_left, target_x)
            top_low = max(0, target_y - crop_height + 1)
            top_high = min(max_top, target_y)
            left = (
                int(torch.randint(left_low, left_high + 1, (1,)).item())
                if left_high >= left_low
                else min(max_left, max(0, target_x - crop_width // 2))
            )
            top = (
                int(torch.randint(top_low, top_high + 1, (1,)).item())
                if top_high >= top_low
                else min(max_top, max(0, target_y - crop_height // 2))
            )
        else:
            left = int(torch.randint(0, max_left + 1, (1,)).item())
            top = int(torch.randint(0, max_top + 1, (1,)).item())
        return top, left, crop_height, crop_width

    @staticmethod
    def _map_cover_mask(mask_array: np.ndarray) -> np.ndarray:
        cover = np.zeros(mask_array.shape, dtype=np.uint8)
        cover[mask_array == GOOSE_SNOW_ID] = 1
        cover[mask_array == GOOSE_LEAVES_ID] = 2
        ignore = np.isin(mask_array, np.asarray(GOOSE_IGNORE_IDS, dtype=mask_array.dtype))
        cover[ignore] = IGNORE_INDEX
        return cover

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = _resolve(self.root, row["image"])
        mask_path = _resolve(self.root, row["mask"])

        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        with Image.open(mask_path) as handle:
            raw_mask = np.asarray(handle, dtype=np.uint8)
        if image.size != (raw_mask.shape[1], raw_mask.shape[0]):
            raise ValueError(
                f"GOOSE image/mask size mismatch: {image_path} {image.size} vs "
                f"{mask_path} {(raw_mask.shape[1], raw_mask.shape[0])}"
            )

        bbox = self._positive_bbox(raw_mask) if self.train else None
        top, left, crop_height, crop_width = self._crop_box(
            image.width,
            image.height,
            bbox,
        )
        image = TF.resized_crop(
            image,
            top,
            left,
            crop_height,
            crop_width,
            [self.height, self.width],
            InterpolationMode.BILINEAR,
            antialias=True,
        )
        mask_image = Image.fromarray(raw_mask)
        mask_image = TF.resized_crop(
            mask_image,
            top,
            left,
            crop_height,
            crop_width,
            [self.height, self.width],
            InterpolationMode.NEAREST,
        )

        if self.train and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            mask_image = TF.hflip(mask_image)
        if self.train:
            image = self.color_jitter(image)
            if torch.rand(1).item() < 0.15:
                image = TF.gaussian_blur(image, [3, 3], sigma=[0.1, 1.2])

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)
        resized_raw_mask = np.asarray(mask_image, dtype=np.uint8)
        cover_mask = torch.from_numpy(self._map_cover_mask(resized_raw_mask).copy()).long()
        lawn_mask = torch.full_like(cover_mask, IGNORE_INDEX)
        return {
            "image": image_tensor,
            "lawn_mask": lawn_mask,
            "cover_mask": cover_mask,
            "source": "goose",
            "path": str(image_path),
        }


def make_balanced_goose_sampler(
    dataset: GooseCoverDataset,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    buckets: list[str] = []
    for row in dataset.rows:
        snow_pixels = int(row.get("snow_pixels", "0") or 0)
        leaves_pixels = int(row.get("leaves_pixels", "0") or 0)
        if snow_pixels > 0 or leaves_pixels > 0:
            bucket = "snow" if snow_pixels >= leaves_pixels else "leaves"
        else:
            bucket = "none"
        buckets.append(bucket)

    counts = {name: buckets.count(name) for name in ("none", "snow", "leaves")}
    if any(count == 0 for count in counts.values()):
        raise RuntimeError(f"GOOSE sampler found an empty class bucket: {counts}")
    weights = [1.0 / counts[bucket] for bucket in buckets]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples or len(dataset),
        replacement=True,
    )


def cover_class_weights_from_manifest(
    manifest_path: str | Path,
    maximum: float = 5.0,
) -> torch.Tensor:
    rows = read_rows(manifest_path)
    snow = sum(int(row.get("snow_pixels", "0") or 0) for row in rows)
    leaves = sum(int(row.get("leaves_pixels", "0") or 0) for row in rows)
    total = sum(int(row.get("valid_pixels", "0") or 0) for row in rows)
    none = max(1, total - snow - leaves)
    counts = torch.tensor([none, max(1, snow), max(1, leaves)], dtype=torch.float64)
    inverse_sqrt = torch.sqrt(counts.max() / counts)
    inverse_sqrt = inverse_sqrt.clamp(max=maximum)
    inverse_sqrt = inverse_sqrt / inverse_sqrt[0]
    return inverse_sqrt.float()

