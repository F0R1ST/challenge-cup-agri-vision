from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, RandomResizedCrop
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _candidate_named_dirs(root: Path, name: str) -> list[Path]:
    direct = root / name
    found = [direct] if direct.is_dir() else []
    found.extend(
        path
        for path in root.rglob(name)
        if path.is_dir() and path.resolve() != direct.resolve()
    )
    return sorted(set(found))


def find_dataset_dirs(dataset_root: str | Path) -> tuple[Path, Path]:
    """Find matching images/annotations directories under an extracted archive."""
    root = Path(dataset_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"数据目录不存在: {root}")

    image_dirs = _candidate_named_dirs(root, "images")
    annotation_dirs = _candidate_named_dirs(root, "annotations")
    pairs: list[tuple[Path, Path]] = []
    for image_dir in image_dirs:
        for annotation_dir in annotation_dirs:
            if image_dir.parent == annotation_dir.parent:
                pairs.append((image_dir, annotation_dir))

    if not pairs and len(image_dirs) == 1 and len(annotation_dirs) == 1:
        pairs = [(image_dirs[0], annotation_dirs[0])]
    if not pairs:
        raise FileNotFoundError(
            f"在 {root} 下没有找到成对的 images/annotations 目录。"
        )
    if len(pairs) > 1:
        formatted = "\n".join(f"- {a} | {b}" for a, b in pairs)
        raise RuntimeError(f"找到多组数据目录，请把 --dataset-root 指向其中一组:\n{formatted}")
    return pairs[0]


def list_media_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def pair_images_and_masks(
    image_dir: Path, annotation_dir: Path
) -> tuple[list[tuple[Path, Path]], list[Path], list[str]]:
    images = list_media_files(image_dir)
    masks = list_media_files(annotation_dir)

    by_stem: dict[str, list[Path]] = {}
    for mask in masks:
        normalized_stem = mask.stem.lower()
        for suffix in ("_mask", "-mask", "_annotation", "-annotation", "_label", "-label"):
            if normalized_stem.endswith(suffix):
                normalized_stem = normalized_stem[: -len(suffix)]
                break
        by_stem.setdefault(normalized_stem, []).append(mask)

    pairs: list[tuple[Path, Path]] = []
    missing: list[Path] = []
    ambiguous: list[str] = []
    for image in images:
        candidates = by_stem.get(image.stem.lower(), [])
        if len(candidates) == 1:
            pairs.append((image, candidates[0]))
        elif not candidates:
            missing.append(image)
        else:
            ambiguous.append(image.stem)
    return pairs, missing, ambiguous


def read_manifest(manifest_path: str | Path, dataset_root: str | Path) -> list[dict[str, str]]:
    root = Path(dataset_root).expanduser().resolve()
    rows: list[dict[str, str]] = []
    with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            image = Path(row["image"])
            mask = Path(row["mask"])
            if not image.is_absolute():
                image = root / image
            if not mask.is_absolute():
                mask = root / mask
            rows.append(
                {
                    "image": str(image.resolve()),
                    "mask": str(mask.resolve()),
                    "group": row.get("group", ""),
                }
            )
    if not rows:
        raise RuntimeError(f"清单为空: {manifest_path}")
    return rows


def denormalize(image_tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=image_tensor.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=image_tensor.device)[:, None, None]
    return (image_tensor * std + mean).clamp(0, 1)


class GrassSegDataset(Dataset):
    """Dataset for binary masks: 0=non-mowable, 1=mowable."""

    def __init__(
        self,
        dataset_root: str | Path,
        manifest_path: str | Path,
        height: int = 384,
        width: int = 512,
        train: bool = False,
        seed: int = 42,
    ) -> None:
        self.rows = read_manifest(manifest_path, dataset_root)
        self.height = height
        self.width = width
        self.train = train
        self.seed = seed
        self.color_jitter = ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.15,
            hue=0.03,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.rows[index]
        image_path = Path(row["image"])
        mask_path = Path(row["mask"])

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        with Image.open(mask_path) as mask_file:
            mask = mask_file.convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"图像与掩膜尺寸不一致: {image_path} {image.size} vs {mask_path} {mask.size}"
            )

        output_size = [self.height, self.width]
        if self.train and torch.rand(1).item() < 0.80:
            top, left, crop_height, crop_width = RandomResizedCrop.get_params(
                image,
                scale=(0.65, 1.0),
                ratio=(1.10, 1.55),
            )
            image = TF.resized_crop(
                image,
                top,
                left,
                crop_height,
                crop_width,
                output_size,
                InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = TF.resized_crop(
                mask,
                top,
                left,
                crop_height,
                crop_width,
                output_size,
                InterpolationMode.NEAREST,
            )
        else:
            image = TF.resize(
                image,
                output_size,
                InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = TF.resize(mask, output_size, InterpolationMode.NEAREST)

        # DataLoader 会为每个 worker 设置独立的 torch 随机种子，避免多个
        # Windows worker 复用相同的 Python Random 状态。
        if self.train and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if self.train:
            image = self.color_jitter(image)
            if torch.rand(1).item() < 0.15:
                image = TF.gaussian_blur(image, kernel_size=[3, 3], sigma=[0.1, 1.2])

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)
        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.int64)
        mask_tensor = torch.from_numpy(mask_array.copy())

        return image_tensor, mask_tensor, str(image_path)


def image_paths_from_input(input_path: str | Path) -> Iterable[Path]:
    path = Path(input_path).expanduser().resolve()
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
        return [path]
    if path.is_dir():
        return list_media_files(path)
    raise FileNotFoundError(f"没有找到可读取的图片或目录: {path}")
