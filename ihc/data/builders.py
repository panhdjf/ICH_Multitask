"""Dựng Dataset/DataLoader từ Config."""

from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader

from ..config import Config
from .bhsd import BHSDLabeledDataset, BHSDUnlabeledDataset
from .slice_labels import BHSDSliceLabeledDataset
from .transforms import build_transform


def _path(root: str, rel: str) -> str:
    return os.path.join(root, rel)


def build_labeled_datasets(cfg: Config):
    """Trả về (train_ds, val_ds).

    Chỉ tập train mới lọc nền và tăng cường; tập validation giữ nguyên phân bố
    thật (cả lát có và không có tổn thương) — đây là giao thức mà các con số
    trong bài báo được tính theo.
    """
    d = cfg.data
    train_ds = BHSDLabeledDataset(
        image_dir=_path(d.root, d.train_images),
        mask_dir=_path(d.root, d.train_masks),
        windows=d.windows,
        num_classes_cls=d.num_classes_cls,
        img_size=d.img_size,
        transform=build_transform(d.augmentation, d.img_size, mode="train", windows=d.windows),
        only_foreground=d.only_foreground,
        bg_keep_ratio=d.bg_keep_ratio,
        window_jitter=d.window_jitter,
        labeled_ratio=d.labeled_ratio,
        split_seed=d.split_seed,
        bg_resample_seed=cfg.experiment.seed if d.bg_resample_each_epoch else None,
        cutmix_prob=d.cutmix_prob,
    )
    val_ds = BHSDLabeledDataset(
        image_dir=_path(d.root, d.val_images),
        mask_dir=_path(d.root, d.val_masks),
        windows=d.windows,
        num_classes_cls=d.num_classes_cls,
        img_size=d.img_size,
        transform=build_transform(d.augmentation, d.img_size, mode="eval", windows=d.windows),
        only_foreground=False,
        window_jitter=False,
    )
    return train_ds, val_ds


def build_unlabeled_dataset(cfg: Config) -> BHSDUnlabeledDataset:
    if not cfg.data.unlabeled_images:
        raise ValueError("data.unlabeled_images chưa được khai báo")
    return BHSDUnlabeledDataset(
        image_dir=cfg.data.unlabeled_images,
        windows=cfg.data.windows,
        img_size=cfg.data.img_size,
    )


def build_slice_labeled_dataset(cfg: Config, n_slices: int) -> BHSDSliceLabeledDataset:
    """Mỗi epoch ``n_slices`` lát, tỉ lệ lát không có máu theo ``data.bg_keep_ratio``."""
    d = cfg.data
    n_positive = round(n_slices / (1 + d.bg_keep_ratio))
    return BHSDSliceLabeledDataset(
        image_dir=d.unlabeled_images,
        pseudo_label_dir=cfg.ssl.pseudo_label_dir,
        slice_labels=d.slice_labels,
        windows=d.windows,
        n_positive=n_positive,
        n_negative=n_slices - n_positive,
        transform=build_transform(d.augmentation, d.img_size, mode="train", windows=d.windows),
        window_jitter=d.window_jitter,
        cutmix_prob=d.cutmix_prob,
        seed=cfg.experiment.seed,
    )


def build_dataloaders(cfg: Config) -> dict[str, DataLoader]:
    """Dựng loader cho engine đang chạy; khóa 'unlabeled' chỉ có với SSL."""
    train_ds, val_ds = build_labeled_datasets(cfg)
    # pin_memory chỉ tăng tốc khi chép sang CUDA; trên CPU/MPS nó vô ích và gây
    # cảnh báo, làm nhiễu log huấn luyện.
    pin_memory = torch.cuda.is_available()
    val_workers = cfg.data.val_num_workers
    if val_workers is None:
        val_workers = cfg.data.num_workers

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            drop_last=cfg.experiment.engine != "supervised",
            num_workers=cfg.data.num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=cfg.train.val_batch_size,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=pin_memory,
        ),
    }

    if cfg.experiment.engine in ("meanteacher", "slice_labels"):
        loaders["unlabeled"] = DataLoader(
            build_unlabeled_dataset(cfg) if cfg.experiment.engine == "meanteacher"
            else build_slice_labeled_dataset(cfg, len(train_ds)),
            batch_size=cfg.ssl.batch_size_unlabeled,
            shuffle=True,
            drop_last=True,
            num_workers=cfg.data.num_workers,
            pin_memory=pin_memory,
        )

    return loaders
