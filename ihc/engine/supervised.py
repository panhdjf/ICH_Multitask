"""Pha 1: huấn luyện có giám sát đa nhiệm.
"""

from __future__ import annotations

import sys
import time

import torch
from tqdm import tqdm

from ..config import Config
from ..data.bhsd import resample_background
from .checkpoint import metrics_snapshot, resume, save_resumable
from .context import TrainingContext, build_context
from .evaluator import evaluate, format_metrics


def train_supervised(cfg: Config, device: str | None = None, train_one_epoch=None) -> dict:
    ctx = build_context(cfg, device)
    if cfg.model.resume:
        ctx.start_epoch = resume(
            cfg.model.resume, ctx.model, ctx.optimizer, ctx.scheduler, ctx.manager,
            map_location=ctx.device, average=ctx.average,
        )
        ctx.logger.info(f"Chạy tiếp từ epoch {ctx.start_epoch}")
    return run_supervised_loop(ctx, train_one_epoch)


def run_supervised_loop(ctx: TrainingContext, train_one_epoch=None) -> dict:
    """Vòng lặp theo epoch; ``train_one_epoch(ctx, scaler, epoch)`` mặc định là của Pha 1."""
    cfg, logger = ctx.cfg, ctx.logger
    scaler = torch.amp.GradScaler(ctx.device.type, enabled=ctx.amp_enabled)
    metrics: dict = {}

    for epoch in range(ctx.start_epoch, cfg.train.epochs + 1):
        started = time.time()
        resample_background(ctx.loaders["train"].dataset, epoch)
        train_loss = (train_one_epoch or _train_one_epoch)(ctx, scaler, epoch)
        ctx.scheduler.step()

        lr = ctx.scheduler.get_last_lr()[0]
        logger.info(
            f"[Train] Epoch {epoch}/{cfg.train.epochs} | Loss: {train_loss:.4f} | "
            f"LR: {lr:.2e} | {time.time() - started:.1f}s"
        )

        metrics = evaluate(ctx.model, ctx.loaders["val"], ctx.device, ctx.criteria)
        logger.info(f"[Val]   Epoch {epoch} | {format_metrics(metrics)}")

        written = ctx.manager.update(
            epoch, metrics,
            {
                "model_state_dict": ctx.model.state_dict(),
                "optimizer_state_dict": ctx.optimizer.state_dict(),
                "scheduler_state_dict": ctx.scheduler.state_dict(),
                "manager_state_dict": ctx.manager.state_dict(),
                "config": cfg.to_dict(),
            },
        )
        for name in written:
            logger.info(f"  đã ghi {name}")
        if not written:
            logger.info(
                f"  không cải thiện "
                f"({ctx.manager.epochs_without_improvement}/{cfg.train.patience})"
            )

        if epoch > cfg.train.epochs - cfg.train.average_last:
            ctx.average.update(ctx.model)

        save_resumable(
            ctx.manager.path("last.pth"), epoch, ctx.model, ctx.optimizer,
            ctx.scheduler, ctx.manager, cfg.to_dict(), average=ctx.average,
        )

        if ctx.manager.should_stop:
            logger.info(f"Dừng sớm ở epoch {epoch}")
            break

    logger.info(
        f"Kết thúc. Dice tốt nhất: {ctx.manager.best_dice:.4f} | "
        f"Điểm tổng hợp tốt nhất: {ctx.manager.best_overall:.4f}"
    )
    return _finish_average(ctx) if ctx.average.count else metrics


def _finish_average(ctx: TrainingContext) -> dict:
    """Nạp trọng số trung bình vào mô hình, chấm trên validation và ghi ``averaged.pth``."""
    ctx.model.load_state_dict(ctx.average.weights)
    metrics = evaluate(ctx.model, ctx.loaders["val"], ctx.device, ctx.criteria)
    ctx.logger.info(f"[Val]   Trung bình {ctx.average.count} epoch cuối | {format_metrics(metrics)}")
    torch.save(
        {
            "epoch": ctx.cfg.train.epochs, **metrics_snapshot(metrics),
            "model_state_dict": ctx.average.weights, "config": ctx.cfg.to_dict(),
        },
        ctx.manager.path("averaged.pth"),
    )
    return metrics


def optimizer_step(ctx: TrainingContext, scaler) -> None:
    scaler.unscale_(ctx.optimizer)
    torch.nn.utils.clip_grad_norm_(ctx.model.parameters(), ctx.cfg.optim.grad_clip)
    scaler.step(ctx.optimizer)
    scaler.update()
    ctx.optimizer.zero_grad()


def _train_one_epoch(ctx: TrainingContext, scaler, epoch: int) -> float:
    cfg = ctx.cfg
    ctx.model.train()
    ctx.optimizer.zero_grad()

    accum = cfg.train.accum_steps
    loader = ctx.loaders["train"]
    total = 0.0

    progress = tqdm(
        loader, desc=f"Epoch {epoch}/{cfg.train.epochs}", leave=False,
        disable=not sys.stdout.isatty(),
    )
    for index, batch in enumerate(progress):
        images = batch["image"].to(ctx.device, dtype=torch.float32)
        masks = batch["mask"].to(ctx.device, dtype=torch.float32)
        labels = batch["label_classification"].to(ctx.device, dtype=torch.float32)

        with torch.amp.autocast(ctx.device.type, enabled=ctx.amp_enabled):
            output = ctx.model(images)
            loss, _, _ = ctx.criteria.supervised(
                output.seg, masks, output.cls, labels,
                aux_seg_logits=output.aux,
                aux_weight=cfg.loss.deep_supervision_weight,
            )

        scaler.scale(loss / accum).backward()

        is_last = index == len(loader) - 1
        if (index + 1) % accum == 0 or is_last:
            optimizer_step(ctx, scaler)

        total += loss.item()
        progress.set_postfix(loss=f"{total / (index + 1):.4f}", refresh=False)
        if index % 100 == 0 or is_last:
            ctx.logger.info(
                f"  Epoch {epoch} | step {index + 1}/{len(loader)} | "
                f"loss={total / (index + 1):.4f}"
            )

    return total / max(1, len(loader))
