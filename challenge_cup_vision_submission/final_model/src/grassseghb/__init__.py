"""Final dual-head SegFormer runtime used by the Challenge Cup demo."""

from .multitask_model import (
    COVER_LABELS,
    LAWN_LABELS,
    load_multitask_checkpoint,
)

__all__ = ["COVER_LABELS", "LAWN_LABELS", "load_multitask_checkpoint"]
