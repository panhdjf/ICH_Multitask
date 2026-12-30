"""Điểm vào duy nhất: chọn engine theo ``experiment.engine``."""

from __future__ import annotations

from ..config import Config
from .meanteacher import train_meanteacher
from .self_training import train_self_training
from .slice_labels import train_slice_labels
from .supervised import train_supervised

ENGINES = {
    "supervised": train_supervised,
    "meanteacher": train_meanteacher,
    "self_training": train_self_training,
    "slice_labels": train_slice_labels,
}


def run(cfg: Config, device: str | None = None) -> dict:
    return ENGINES[cfg.experiment.engine](cfg, device)
