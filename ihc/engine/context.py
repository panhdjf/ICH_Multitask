"""Dựng mọi thành phần cần cho một lần chạy huấn luyện."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import optim

from ..config import Config
from ..data.builders import build_dataloaders
from ..losses.builders import Criteria, build_criteria
from ..models.builders import build_model, warm_start
from ..utils.logging import setup_logger
from ..utils.scheduler import build_scheduler
from ..utils.seeding import set_seed
from .averaging import WeightAverage
from .checkpoint import CheckpointManager
from .ema import EMAModel


@dataclass
class TrainingContext:
    cfg: Config
    device: torch.device
    logger: Any
    model: torch.nn.Module
    criteria: Criteria
    optimizer: optim.Optimizer
    scheduler: Any
    loaders: dict
    manager: CheckpointManager
    ema: EMAModel | None = None
    average: WeightAverage = field(default_factory=WeightAverage)
    start_epoch: int = 1

    @property
    def amp_enabled(self) -> bool:
        return self.cfg.optim.amp and self.device.type == "cuda"


def resolve_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_optimizer(cfg: Config, model, criteria: Criteria) -> optim.Optimizer:
    """Gộp tham số mô hình với tham số của bộ cân bằng nhiệm vụ.

    Với ``loss.weighting.type: uncertainty``, hai log-phương sai là tham số học
    được; quên đưa chúng vào optimizer thì chúng đứng yên và cơ chế mất tác dụng
    một cách âm thầm.
    """
    params = list(model.parameters()) + criteria.trainable_parameters()
    slow_encoder = cfg.optim.encoder_lr_scale != 1.0
    if cfg.optim.no_decay_norm_bias or slow_encoder:
        encoder = {id(p) for p in model.seg_model.encoder.parameters()} if slow_encoder else set()
        groups: dict = {}
        for p in params:
            key = (id(p) in encoder, cfg.optim.no_decay_norm_bias and p.ndim <= 1)
            groups.setdefault(key, []).append(p)
        params = []
        for is_encoder, no_decay in sorted(groups):
            group = {"params": groups[is_encoder, no_decay]}
            if is_encoder:
                group["lr"] = cfg.optim.lr * cfg.optim.encoder_lr_scale
            if no_decay:
                group["weight_decay"] = 0.0
            params.append(group)
    common = dict(lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    if cfg.optim.name == "adam":
        return optim.Adam(params, betas=(0.9, 0.999), eps=1e-8, **common)
    if cfg.optim.name == "adamw":
        return optim.AdamW(params, betas=(0.9, 0.999), eps=1e-8, **common)
    raise ValueError(f"optim.name='{cfg.optim.name}' không hợp lệ")


def build_context(cfg: Config, device: str | None = None) -> TrainingContext:
    set_seed(cfg.experiment.seed)
    dev = resolve_device(device)

    logger = setup_logger(cfg.experiment.name, cfg.experiment.output_dir)
    logger.info(f"Thiết bị: {dev}")
    logger.info(
        f"Cửa sổ HU: {cfg.data.windows} -> {cfg.data.in_channels} kênh | "
        f"đầu phân loại: {cfg.model.cls_head} | "
        f"cân bằng nhiệm vụ: {cfg.loss.weighting.type}"
    )

    loaders = build_dataloaders(cfg)
    logger.info(
        f"Số mẫu — train: {len(loaders['train'].dataset)}, "
        f"val: {len(loaders['val'].dataset)}"
        + (f", không nhãn: {len(loaders['unlabeled'].dataset)}" if "unlabeled" in loaders else "")
    )

    model = build_model(cfg).to(dev)
    logger.info(f"Tham số huấn luyện được: {_count_params(model):,}")

    if cfg.model.warm_start:
        report = warm_start(model, cfg.model.warm_start, map_location=dev,
                            keep_cls_head=cfg.model.warm_start_cls_head)
        logger.info(f"Warm-start từ {cfg.model.warm_start}: {report.summary()}")

    criteria = build_criteria(
        cfg, device=dev, train_loader=loaders["train"] if cfg.loss.pos_weight_from_data else None
    )
    optimizer = build_optimizer(cfg, model, criteria)
    scheduler = build_scheduler(optimizer, cfg.optim.scheduler, cfg.optim.lr, cfg.train.epochs)

    ema = None
    if cfg.experiment.engine == "meanteacher":
        ema = EMAModel(model, decay=cfg.ssl.ema_decay).to(dev)
        logger.info(f"Teacher EMA khởi tạo từ student, decay={cfg.ssl.ema_decay}")

    manager = CheckpointManager(
        cfg.experiment.output_dir, patience=cfg.train.patience, save_every=cfg.train.save_every,
        f1_weight=cfg.train.select_f1_weight,
    )

    return TrainingContext(
        cfg=cfg, device=dev, logger=logger, model=model, criteria=criteria,
        optimizer=optimizer, scheduler=scheduler, loaders=loaders, manager=manager, ema=ema,
    )


def _count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
