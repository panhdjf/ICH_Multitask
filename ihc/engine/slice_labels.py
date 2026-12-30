"""Pha 2 với nhãn loại máu ở mức lát.

Mỗi bước huấn luyện chung hai nguồn trong một lượt truyền xuôi:

* lát có mask thật: loss có giám sát như Pha 1
* lát có nhãn loại ở mức lát: loss mask theo mask giả của mô hình Pha 1, loss loại
  theo nhãn thật (``Criteria.slice_labeled``)
"""

from __future__ import annotations

import sys
from itertools import islice

import torch
from tqdm import tqdm

from ..config import Config
from ..data.bhsd import resample_background
from .context import TrainingContext
from .supervised import optimizer_step, train_supervised


def train_slice_labels(cfg: Config, device: str | None = None) -> dict:
    return train_supervised(cfg, device, _train_one_epoch)


def _train_one_epoch(ctx: TrainingContext, scaler, epoch: int) -> float:
    cfg = ctx.cfg
    labeled_loader, weak_loader = ctx.loaders["train"], ctx.loaders["unlabeled"]
    resample_background(weak_loader.dataset, epoch)
    ctx.model.train()
    ctx.optimizer.zero_grad()

    accum = cfg.train.accum_steps
    n_iters = min(len(labeled_loader), len(weak_loader)) // accum * accum
    labeled_total = weak_total = 0.0

    progress = tqdm(
        islice(zip(labeled_loader, weak_loader), n_iters), total=n_iters,
        desc=f"Epoch {epoch}/{cfg.train.epochs}", leave=False, disable=not sys.stdout.isatty(),
    )
    for index, batches in enumerate(progress):
        labeled, weak = (_to_device(batch, ctx.device) for batch in batches)
        n = len(labeled["image"])

        with torch.amp.autocast(ctx.device.type, enabled=ctx.amp_enabled):
            output = ctx.model(torch.cat([labeled["image"], weak["image"]]))
            labeled_loss, _, _ = ctx.criteria.supervised(
                output.seg[:n], labeled["mask"], output.cls[:n], labeled["label_classification"],
                aux_seg_logits=[aux[:n] for aux in output.aux],
                aux_weight=cfg.loss.deep_supervision_weight,
            )
            weak_loss, _, _ = ctx.criteria.slice_labeled(
                output.seg[n:], weak["mask"], weak["has_mask"],
                output.cls[n:], weak["label_classification"],
            )

        scaler.scale((labeled_loss + weak_loss) / accum).backward()
        if (index + 1) % accum == 0:
            optimizer_step(ctx, scaler)

        labeled_total += labeled_loss.item()
        weak_total += weak_loss.item()
        if index % 100 == 0 or index == n_iters - 1:
            ctx.logger.info(
                f"  Epoch {epoch} | step {index + 1}/{n_iters} | "
                f"có mask={labeled_total / (index + 1):.4f} | "
                f"nhãn mức lát={weak_total / (index + 1):.4f}"
            )

    return (labeled_total + weak_total) / max(1, n_iters)


def _to_device(batch: dict, device) -> dict:
    return {
        key: value.to(device, dtype=torch.float32)
        for key, value in batch.items() if torch.is_tensor(value)
    }
