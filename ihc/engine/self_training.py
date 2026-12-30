"""Nhánh self-training: huấn luyện có giám sát trên dữ liệu thật + nhãn giả.

Sau khi ``scripts/generate_pseudo_labels.py`` đã sinh nhãn, phần huấn luyện
không khác gì Pha 1 — chỉ là tập train lớn hơn. Vì vậy engine này dùng lại
nguyên vòng lặp có giám sát thay vì viết bản sao thứ hai.

Không nằm trong bài báo ICPR; đây là phase3 sau semi.
"""

from __future__ import annotations

import os

import torch
from torch.utils.data import ConcatDataset, DataLoader

from ..config import Config
from ..data.builders import build_labeled_datasets
from ..data.pseudo import BHSDPseudoLabeledDataset
from ..data.transforms import build_transform
from .checkpoint import resume
from .context import build_context
from .supervised import run_supervised_loop


def train_self_training(cfg: Config, device: str | None = None) -> dict:
    if not cfg.ssl.pseudo_label_dir:
        raise ValueError("engine 'self_training' cần ssl.pseudo_label_dir")

    ctx = build_context(cfg, device)
    ctx.loaders["train"] = _build_combined_loader(cfg, ctx.logger)

    if cfg.model.resume:
        ctx.start_epoch = resume(
            cfg.model.resume, ctx.model, ctx.optimizer, ctx.scheduler, ctx.manager,
            map_location=ctx.device, average=ctx.average,
        )
        ctx.logger.info(f"Chạy tiếp từ epoch {ctx.start_epoch}")

    return run_supervised_loop(ctx)


def _build_combined_loader(cfg: Config, logger) -> DataLoader:
    labeled_ds, _ = build_labeled_datasets(cfg)
    pseudo_ds = BHSDPseudoLabeledDataset(
        image_dir=cfg.data.unlabeled_images,
        pseudo_mask_dir=os.path.join(cfg.ssl.pseudo_label_dir, "mask_2d"),
        meta_path=os.path.join(cfg.ssl.pseudo_label_dir, "meta.json"),
        windows=cfg.data.windows,
        num_classes_cls=cfg.data.num_classes_cls,
        img_size=cfg.data.img_size,
        transform=build_transform(
            cfg.data.augmentation, cfg.data.img_size, mode="train", windows=cfg.data.windows
        ),
        include_negative=cfg.ssl.pseudo_include_negative,
        max_neg_ratio=cfg.ssl.pseudo_max_neg_ratio,
        cls_threshold=cfg.ssl.pseudo_cls_threshold,
    )
    logger.info(
        f"Tập train ghép: {len(labeled_ds)} lát thật + {len(pseudo_ds)} lát nhãn giả "
        f"(dương {pseudo_ds.n_positive}, âm {pseudo_ds.n_negative})"
    )

    return DataLoader(
        ConcatDataset([labeled_ds, pseudo_ds]),
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
