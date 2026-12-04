from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grassseghb.multitask_data import (  # noqa: E402
    GooseCoverDataset,
    GrassMultiTaskDataset,
    cover_class_weights_from_manifest,
    make_balanced_goose_sampler,
)
from grassseghb.multitask_engine import (  # noqa: E402
    MultiClassMetricAccumulator,
    add_lawn_safety_metrics,
    multitask_segmentation_loss,
)
from grassseghb.multitask_model import (  # noqa: E402
    COVER_LABELS,
    LAWN_LABELS,
    create_multitask_from_grass_checkpoint,
    load_multitask_checkpoint,
    multitask_parameter_count,
    verify_lawn_logits_preserved,
)


@dataclass(frozen=True)
class Phase:
    name: str
    epochs: int
    encoder_lr: float
    decoder_lr: float
    lawn_head_lr: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one SegFormer-B3 with lawn and snow/leaves heads."
    )
    parser.add_argument("--grass-root", type=Path, required=True)
    parser.add_argument("--grass-manifests", type=Path, required=True)
    parser.add_argument("--goose-root", type=Path, required=True)
    parser.add_argument("--goose-manifests", type=Path, required=True)
    parser.add_argument("--init-grass-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--partial-epochs", type=int, default=6)
    parser.add_argument("--joint-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--lawn-boundary-weight", type=float, default=1.5)
    parser.add_argument("--non-mowable-weight", type=float, default=1.5)
    parser.add_argument("--mowable-weight", type=float, default=1.0)
    parser.add_argument("--max-cover-class-weight", type=float, default=5.0)
    parser.add_argument("--grass-regression-tolerance", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp-dtype", choices=("none", "fp16", "bf16"), default="bf16")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--fused-optimizer", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_loader(
    dataset: Any,
    batch_size: int,
    workers: int,
    prefetch_factor: int,
    train: bool,
    sampler: Any = None,
) -> DataLoader:
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": train and sampler is None,
        "sampler": sampler,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": train,
        # Recreate the small worker pool at every iterator boundary.  This is
        # slightly slower, but avoids persistent-worker deadlocks when the
        # paired grass/GOOSE loaders have different lengths.
        "persistent_workers": False,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


def autocast_context(device: torch.device, amp_dtype: str):
    enabled = device.type == "cuda" and amp_dtype != "none"
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def set_phase_trainability(model: torch.nn.Module, phase_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if phase_name == "cover_warmup":
            trainable = "decode_head.classifier.cover" in name
        elif phase_name == "partial_finetune":
            trainable = (
                "decode_head" in name
                or "segformer.stages.3" in name
            ) and "decode_head.classifier.lawn" not in name
        elif phase_name == "joint_finetune":
            trainable = True
        else:
            raise ValueError(f"Unknown training phase: {phase_name}")
        parameter.requires_grad_(trainable)


def set_phase_training_mode(model: torch.nn.Module, phase_name: str) -> None:
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.train()
    hf_model = raw_model.model
    if phase_name == "cover_warmup":
        hf_model.segformer.eval()
        hf_model.decode_head.eval()
        hf_model.decode_head.classifier.cover.train()
    elif phase_name == "partial_finetune":
        for stage in hf_model.segformer.stages[:3]:
            stage.eval()
        hf_model.decode_head.classifier.lawn.eval()


def optimizer_groups(model: torch.nn.Module, phase: Phase) -> list[dict[str, Any]]:
    groups: dict[str, list[torch.nn.Parameter]] = {
        "encoder": [],
        "decoder": [],
        "lawn_head": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "decode_head.classifier.lawn" in name:
            groups["lawn_head"].append(parameter)
        elif "decode_head" in name:
            groups["decoder"].append(parameter)
        else:
            groups["encoder"].append(parameter)
    learning_rates = {
        "encoder": phase.encoder_lr,
        "decoder": phase.decoder_lr,
        "lawn_head": phase.lawn_head_lr,
    }
    result = []
    for name, parameters in groups.items():
        if parameters:
            result.append({"params": parameters, "lr": learning_rates[name], "name": name})
    if not result:
        raise RuntimeError(f"No trainable parameters for phase {phase.name}")
    return result


def make_optimizer(
    model: torch.nn.Module,
    phase: Phase,
    weight_decay: float,
    fused: bool,
) -> torch.optim.Optimizer:
    kwargs: dict[str, Any] = {"weight_decay": weight_decay}
    if fused:
        kwargs["fused"] = True
    return torch.optim.AdamW(optimizer_groups(model, phase), **kwargs)


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, round(total_steps * warmup_ratio))

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(1e-6, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, (1.0 - progress) ** 0.9)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def move_batch(
    batch: dict[str, Any],
    device: torch.device,
    channels_last: bool,
) -> dict[str, Any]:
    image = batch["image"].to(device, non_blocking=True)
    if channels_last:
        image = image.to(memory_format=torch.channels_last)
    return {
        **batch,
        "image": image,
        "lawn_mask": batch["lawn_mask"].to(device, non_blocking=True),
        "cover_mask": batch["cover_mask"].to(device, non_blocking=True),
    }


def cycle_loader(loader: DataLoader) -> Iterator[dict[str, Any]]:
    while True:
        yield from loader


def optimizer_step(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    model: torch.nn.Module,
    grad_clip: float,
) -> None:
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            grad_clip,
        )
    if scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    scheduler.step()


def backward(loss: torch.Tensor, scaler: torch.amp.GradScaler) -> None:
    if scaler.is_enabled():
        scaler.scale(loss).backward()
    else:
        loss.backward()


def train_cover_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cover_weights: torch.Tensor,
    args: argparse.Namespace,
    phase_name: str,
) -> dict[str, float]:
    set_phase_training_mode(model, phase_name)
    totals = {"loss": 0.0, "ce": 0.0, "dice": 0.0}
    batches = len(loader) if not args.max_train_batches else min(len(loader), args.max_train_batches)
    for index, batch in enumerate(loader, 1):
        if index > batches:
            break
        batch = move_batch(batch, device, args.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, args.amp_dtype):
            output = model(batch["image"])
            loss, parts = multitask_segmentation_loss(
                output["cover"],
                batch["cover_mask"],
                cover_weights,
                foreground_classes=(1, 2),
                dice_weight=args.dice_weight,
            )
        backward(loss, scaler)
        optimizer_step(optimizer, scheduler, scaler, model, args.grad_clip)
        for name in totals:
            totals[name] += parts[name]
        if index % 25 == 0:
            print(f"  cover batch {index}/{batches} loss={parts['loss']:.4f}", flush=True)
    return {name: value / max(1, batches) for name, value in totals.items()}


def train_joint_epoch(
    model: torch.nn.Module,
    grass_loader: DataLoader,
    goose_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    lawn_weights: torch.Tensor,
    cover_weights: torch.Tensor,
    args: argparse.Namespace,
    phase_name: str,
) -> dict[str, float]:
    set_phase_training_mode(model, phase_name)
    # Stop at the shorter loader.  Cycling the shorter persistent loader at
    # its epoch boundary can strand workers, while balanced sampling still
    # exposes all GOOSE examples across epochs.
    steps = min(len(grass_loader), len(goose_loader))
    if args.max_train_batches:
        steps = min(steps, args.max_train_batches)
    grass_iterator = cycle_loader(grass_loader)
    goose_iterator = cycle_loader(goose_loader)
    totals = {"lawn_loss": 0.0, "cover_loss": 0.0}
    for step in range(1, steps + 1):
        grass = move_batch(next(grass_iterator), device, args.channels_last)
        goose = move_batch(next(goose_iterator), device, args.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, args.amp_dtype):
            grass_output = model(grass["image"])
            lawn_loss, _ = multitask_segmentation_loss(
                grass_output["lawn"],
                grass["lawn_mask"],
                lawn_weights,
                foreground_classes=(1,),
                dice_weight=args.dice_weight,
                boundary_weight=args.lawn_boundary_weight,
            )
        backward(lawn_loss * 0.5, scaler)
        with autocast_context(device, args.amp_dtype):
            goose_output = model(goose["image"])
            cover_loss, _ = multitask_segmentation_loss(
                goose_output["cover"],
                goose["cover_mask"],
                cover_weights,
                foreground_classes=(1, 2),
                dice_weight=args.dice_weight,
            )
        backward(cover_loss * 0.5, scaler)
        optimizer_step(optimizer, scheduler, scaler, model, args.grad_clip)
        totals["lawn_loss"] += float(lawn_loss.detach())
        totals["cover_loss"] += float(cover_loss.detach())
        if step % 25 == 0:
            print(
                f"  paired step {step}/{steps} lawn={float(lawn_loss.detach()):.4f} "
                f"cover={float(cover_loss.detach()):.4f}",
                flush=True,
            )
    return {name: value / max(1, steps) for name, value in totals.items()}


@torch.no_grad()
def validate_task(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    task: str,
    class_weights: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, float]:
    model.eval()
    if task == "lawn":
        labels = LAWN_LABELS
        mask_key = "lawn_mask"
        foreground = (1,)
        boundary_weight = args.lawn_boundary_weight
    else:
        labels = COVER_LABELS
        mask_key = "cover_mask"
        foreground = (1, 2)
        boundary_weight = 0.0
    meter = MultiClassMetricAccumulator(len(labels), device)
    loss_total = 0.0
    batches = len(loader) if not args.max_val_batches else min(len(loader), args.max_val_batches)
    for index, batch in enumerate(loader, 1):
        if index > batches:
            break
        batch = move_batch(batch, device, args.channels_last)
        with autocast_context(device, args.amp_dtype):
            output = model(batch["image"])[task]
            loss, _ = multitask_segmentation_loss(
                output,
                batch[mask_key],
                class_weights,
                foreground_classes=foreground,
                dice_weight=args.dice_weight,
                boundary_weight=boundary_weight,
            )
        prediction = output.argmax(dim=1)
        meter.update(prediction, batch[mask_key])
        loss_total += float(loss)
    metrics = meter.compute(labels)
    metrics["loss"] = loss_total / max(1, batches)
    if task == "lawn":
        add_lawn_safety_metrics(metrics, meter)
    else:
        metrics["target_miou"] = 0.5 * (
            metrics["iou_snow"] + metrics["iou_fallen_leaves"]
        )
    return metrics


def primitive_args(args: argparse.Namespace) -> dict[str, Any]:
    result = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    grass_train = GrassMultiTaskDataset(
        args.grass_root,
        args.grass_manifests / "train.csv",
        args.height,
        args.width,
        train=True,
    )
    grass_val = GrassMultiTaskDataset(
        args.grass_root,
        args.grass_manifests / "val.csv",
        args.height,
        args.width,
        train=False,
    )
    goose_train = GooseCoverDataset(
        args.goose_root,
        args.goose_manifests / "train.csv",
        args.height,
        args.width,
        train=True,
    )
    goose_val = GooseCoverDataset(
        args.goose_root,
        args.goose_manifests / "val.csv",
        args.height,
        args.width,
        train=False,
    )
    grass_train_loader = make_loader(
        grass_train,
        args.batch_size,
        args.num_workers,
        args.prefetch_factor,
        train=True,
    )
    grass_val_loader = make_loader(
        grass_val,
        args.batch_size,
        args.num_workers,
        args.prefetch_factor,
        train=False,
    )
    goose_sampler = make_balanced_goose_sampler(goose_train)
    goose_train_loader = make_loader(
        goose_train,
        args.batch_size,
        args.num_workers,
        args.prefetch_factor,
        train=True,
        sampler=goose_sampler,
    )
    goose_val_loader = make_loader(
        goose_val,
        args.batch_size,
        args.num_workers,
        args.prefetch_factor,
        train=False,
    )

    resume_checkpoint: dict[str, Any] | None = None
    if args.resume:
        checkpoint_model, resume_checkpoint = load_multitask_checkpoint(
            args.resume,
            device=device,
        )
        baseline_grass_miou = float(resume_checkpoint["baseline_grass_val_miou"])
        print(f"Resuming from {args.resume}")
    else:
        checkpoint_model, legacy_checkpoint = create_multitask_from_grass_checkpoint(
            args.init_grass_checkpoint,
            device=device,
        )
        baseline_grass_miou = float(
            legacy_checkpoint.get("val_metrics", {}).get("miou", 0.0)
        )
        difference = verify_lawn_logits_preserved(
            args.init_grass_checkpoint,
            checkpoint_model,
        )
        checkpoint_model.to(device)
        if difference > 1e-6:
            raise RuntimeError(
                f"Lawn-head regression check failed: max_abs_diff={difference}"
            )
        print(f"Lawn-logit regression check passed: max_abs_diff={difference:.3g}")

    if args.channels_last:
        checkpoint_model = checkpoint_model.to(memory_format=torch.channels_last)
    model: torch.nn.Module = checkpoint_model
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("--compile requires PyTorch 2.0 or newer.")
        model = torch.compile(checkpoint_model, mode=args.compile_mode)

    lawn_weights = torch.tensor(
        [args.non_mowable_weight, args.mowable_weight],
        dtype=torch.float32,
        device=device,
    )
    cover_weights = cover_class_weights_from_manifest(
        args.goose_manifests / "train.csv",
        maximum=args.max_cover_class_weight,
    ).to(device)
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and args.amp_dtype == "fp16",
    )
    phases = [
        Phase("cover_warmup", args.warmup_epochs, 0.0, 3e-4, 0.0),
        Phase("partial_finetune", args.partial_epochs, 1e-5, 1e-4, 0.0),
        Phase("joint_finetune", args.joint_epochs, 5e-6, 5e-5, 1e-5),
    ]

    print(
        f"model=segformer_b3_dual_head params={multitask_parameter_count(checkpoint_model)/1e6:.3f}M "
        f"device={device} input={args.height}x{args.width} batch={args.batch_size}"
    )
    print(
        f"grass train/val={len(grass_train)}/{len(grass_val)}; "
        f"GOOSE train/val={len(goose_train)}/{len(goose_val)}"
    )
    init_checkpoint_sha256 = sha256(args.init_grass_checkpoint)
    print(f"cover class weights={cover_weights.tolist()}")
    print(f"grass init sha256={init_checkpoint_sha256}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)} amp={args.amp_dtype}")

    history: list[dict[str, Any]] = []
    history_path = output_dir / "history.json"
    if resume_checkpoint and history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    best_score = float(resume_checkpoint.get("best_score", -math.inf)) if resume_checkpoint else -math.inf
    best_feasible_cover = (
        float(resume_checkpoint.get("best_feasible_cover_miou", -math.inf))
        if resume_checkpoint
        else -math.inf
    )
    resume_phase_index = int(resume_checkpoint.get("phase_index", 0)) if resume_checkpoint else 0
    resume_phase_epoch = int(resume_checkpoint.get("phase_epoch", 0)) if resume_checkpoint else 0
    global_epoch = int(resume_checkpoint.get("global_epoch", 0)) if resume_checkpoint else 0

    for phase_index, phase in enumerate(phases):
        if phase.epochs <= 0 or phase_index < resume_phase_index:
            continue
        start_epoch = 1
        if resume_checkpoint and phase_index == resume_phase_index:
            start_epoch = resume_phase_epoch + 1
        if start_epoch > phase.epochs:
            continue

        set_phase_trainability(checkpoint_model, phase.name)
        optimizer = make_optimizer(
            checkpoint_model,
            phase,
            args.weight_decay,
            fused=args.fused_optimizer and device.type == "cuda",
        )
        phase_steps = len(goose_train_loader)
        if phase.name != "cover_warmup":
            phase_steps = min(len(grass_train_loader), len(goose_train_loader))
        if args.max_train_batches:
            phase_steps = min(phase_steps, args.max_train_batches)
        scheduler = make_scheduler(
            optimizer,
            max(1, phase_steps * phase.epochs),
            args.warmup_ratio,
        )
        if resume_checkpoint and phase_index == resume_phase_index and start_epoch > 1:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
            if resume_checkpoint.get("scaler"):
                scaler.load_state_dict(resume_checkpoint["scaler"])

        print(
            f"phase={phase.name} epochs={phase.epochs} start={start_epoch} "
            f"trainable={sum(p.numel() for p in checkpoint_model.parameters() if p.requires_grad)/1e6:.3f}M"
        )
        for phase_epoch in range(start_epoch, phase.epochs + 1):
            global_epoch += 1
            start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if phase.name == "cover_warmup":
                train_stats = train_cover_epoch(
                    model,
                    goose_train_loader,
                    optimizer,
                    scheduler,
                    scaler,
                    device,
                    cover_weights,
                    args,
                    phase.name,
                )
            else:
                train_stats = train_joint_epoch(
                    model,
                    grass_train_loader,
                    goose_train_loader,
                    optimizer,
                    scheduler,
                    scaler,
                    device,
                    lawn_weights,
                    cover_weights,
                    args,
                    phase.name,
                )
            grass_metrics = validate_task(
                model,
                grass_val_loader,
                device,
                "lawn",
                lawn_weights,
                args,
            )
            cover_metrics = validate_task(
                model,
                goose_val_loader,
                device,
                "cover",
                cover_weights,
                args,
            )
            grass_deficit = max(
                0.0,
                baseline_grass_miou
                - args.grass_regression_tolerance
                - grass_metrics["miou"],
            )
            score = cover_metrics["target_miou"] - 5.0 * grass_deficit
            feasible = grass_deficit == 0.0
            seconds = time.perf_counter() - start
            peak_memory_mb = (
                torch.cuda.max_memory_allocated() / 1024**2
                if device.type == "cuda"
                else 0.0
            )
            record = {
                "global_epoch": global_epoch,
                "phase": phase.name,
                "phase_epoch": phase_epoch,
                "seconds": seconds,
                "peak_gpu_memory_mb": peak_memory_mb,
                "learning_rates": {
                    group.get("name", str(index)): group["lr"]
                    for index, group in enumerate(optimizer.param_groups)
                },
                "train": train_stats,
                "grass_val": grass_metrics,
                "goose_val": cover_metrics,
                "selection_score": score,
                "grass_constraint_feasible": feasible,
            }
            history.append(record)
            history_path.write_text(
                json.dumps(history, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"epoch={global_epoch:03d} phase={phase.name}:{phase_epoch}/{phase.epochs} "
                f"grass_mIoU={grass_metrics['miou']:.4f} "
                f"snow_IoU={cover_metrics['iou_snow']:.4f} "
                f"leaves_IoU={cover_metrics['iou_fallen_leaves']:.4f} "
                f"cover_mIoU={cover_metrics['target_miou']:.4f} "
                f"feasible={feasible} seconds={seconds:.1f} peakVRAM={peak_memory_mb:.0f}MB",
                flush=True,
            )

            checkpoint = {
                "task": "lawn_snow_leaves_multitask",
                "model": checkpoint_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "phase_index": phase_index,
                "phase": phase.name,
                "phase_epoch": phase_epoch,
                "global_epoch": global_epoch,
                "best_score": max(best_score, score),
                "best_feasible_cover_miou": max(
                    best_feasible_cover,
                    cover_metrics["target_miou"] if feasible else -math.inf,
                ),
                "baseline_grass_val_miou": baseline_grass_miou,
                "input_size": [args.height, args.width],
                "lawn_labels": LAWN_LABELS,
                "cover_labels": COVER_LABELS,
                "grass_val_metrics": grass_metrics,
                "goose_val_metrics": cover_metrics,
                "init_grass_checkpoint_sha256": init_checkpoint_sha256,
                "args": primitive_args(args),
            }
            torch.save(checkpoint, output_dir / "last.pt")
            if score > best_score:
                best_score = score
                torch.save(checkpoint, output_dir / "best_score.pt")
            if feasible and cover_metrics["target_miou"] > best_feasible_cover:
                best_feasible_cover = cover_metrics["target_miou"]
                torch.save(checkpoint, output_dir / "best.pt")

    print("Multi-task training complete.")
    print(f"Best feasible checkpoint: {output_dir / 'best.pt'}")
    print(f"Last checkpoint: {output_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
