"""Pha 2: bán giám sát bằng Mean Teacher có lọc độ tin cậy.
"""

from __future__ import annotations

import sys
import time

import torch
from tqdm import tqdm

from ..config import Config
from ..data.bhsd import resample_background
from ..losses.consistency import rampup_weight
from .checkpoint import resume, save_resumable
from .context import TrainingContext, build_context
from .evaluator import evaluate, format_metrics


def train_meanteacher(cfg: Config, device: str | None = None) -> dict:
    ctx = build_context(cfg, device)
    if cfg.model.resume:
        ctx.start_epoch = resume(
            cfg.model.resume, ctx.model, ctx.optimizer, ctx.scheduler, ctx.manager,
            ema=ctx.ema, map_location=ctx.device,
        )
        ctx.logger.info(f"Chạy tiếp từ epoch {ctx.start_epoch}")
    elif cfg.model.warm_start:
        # Teacher phải xuất phát từ đúng trọng số Phase 1 như student, nếu không
        # pseudo-label ở epoch đầu sẽ do một mô hình ImageNet chưa học gì sinh ra.
        ctx.ema.ema_model.load_state_dict(ctx.model.state_dict())
        ctx.logger.info("Teacher đồng bộ với student sau warm-start")

    return run_meanteacher_loop(ctx)


def run_meanteacher_loop(ctx: TrainingContext) -> dict:
    cfg, logger = ctx.cfg, ctx.logger
    metrics: dict = {}

    for epoch in range(ctx.start_epoch, cfg.train.epochs + 1):
        started = time.time()
        resample_background(ctx.loaders["train"].dataset, epoch)
        stats = _train_one_epoch(ctx, epoch)
        ctx.scheduler.step()

        logger.info(
            f"[Train] Epoch {epoch}/{cfg.train.epochs} | "
            f"tổng: {stats['total']:.4f} | có giám sát: {stats['supervised']:.4f} | "
            f"nhất quán: {stats['consistency']:.6f} | λ_u: {stats['lambda_u']:.3f} | "
            f"điểm ảnh tin cậy: {stats['coverage']:.1%} | {time.time() - started:.1f}s"
        )

        metrics = evaluate(ctx.model, ctx.loaders["val"], ctx.device, ctx.criteria)
        logger.info(f"[Val]   Epoch {epoch} | {format_metrics(metrics)}")

        teacher_metrics = evaluate(
            ctx.ema.ema_model, ctx.loaders["val"], ctx.device, ctx.criteria
        )
        logger.info(f"[Val-T] Epoch {epoch} | {format_metrics(teacher_metrics)}")

        written = ctx.manager.update(
            epoch, metrics,
            {
                "model_state_dict": ctx.model.state_dict(),
                "ema_state_dict": ctx.ema.state_dict(),
                "optimizer_state_dict": ctx.optimizer.state_dict(),
                "scheduler_state_dict": ctx.scheduler.state_dict(),
                "manager_state_dict": ctx.manager.state_dict(),
                "config": cfg.to_dict(),
                "teacher_metrics": {k: v for k, v in teacher_metrics.items()
                                    if isinstance(v, float)},
            },
        )
        for name in written:
            logger.info(f"  đã ghi {name}")
        if not written:
            logger.info(
                f"  không cải thiện "
                f"({ctx.manager.epochs_without_improvement}/{cfg.train.patience})"
            )

        save_resumable(
            ctx.manager.path("last.pth"), epoch, ctx.model, ctx.optimizer,
            ctx.scheduler, ctx.manager, cfg.to_dict(), ema=ctx.ema,
        )

        if ctx.manager.should_stop:
            logger.info(f"Dừng sớm ở epoch {epoch}")
            break

    logger.info(
        f"Kết thúc. Dice tốt nhất: {ctx.manager.best_dice:.4f} | "
        f"Điểm tổng hợp tốt nhất: {ctx.manager.best_overall:.4f}"
    )
    return metrics


def _train_one_epoch(ctx: TrainingContext, epoch: int) -> dict:
    cfg = ctx.cfg
    ctx.model.train()
    ctx.ema.ema_model.eval()
    ctx.optimizer.zero_grad()

    labeled_loader, unlabeled_loader = ctx.loaders["train"], ctx.loaders["unlabeled"]
    labeled_iter, unlabeled_iter = iter(labeled_loader), iter(unlabeled_loader)
    n_iters = max(len(labeled_loader), len(unlabeled_loader))
    accum = cfg.train.accum_steps

    sums = {"total": 0.0, "supervised": 0.0, "consistency": 0.0, "coverage": 0.0}
    lambda_u = 0.0

    progress = tqdm(
        range(n_iters), desc=f"Epoch {epoch}/{cfg.train.epochs}", leave=False,
        disable=not sys.stdout.isatty(),
    )
    for index in progress:
        labeled_batch, labeled_iter = _next(labeled_iter, labeled_loader)
        unlabeled_batch, unlabeled_iter = _next(unlabeled_iter, unlabeled_loader)

        images = labeled_batch["image"].to(ctx.device, dtype=torch.float32)
        masks = labeled_batch["mask"].to(ctx.device, dtype=torch.float32)
        labels = labeled_batch["label_classification"].to(ctx.device, dtype=torch.float32)

        output = ctx.model(images)
        loss_supervised, _, _ = ctx.criteria.supervised(
            output.seg, masks, output.cls, labels,
            aux_seg_logits=output.aux, aux_weight=cfg.loss.deep_supervision_weight,
        )

        teacher_view = unlabeled_batch["image_teacher"].to(ctx.device, dtype=torch.float32)
        student_view = unlabeled_batch["image_student"].to(ctx.device, dtype=torch.float32)

        with torch.no_grad():
            teacher_seg = ctx.ema(teacher_view).seg
        student_seg = ctx.model(student_view).seg
        loss_consistency, coverage = ctx.criteria.consistency(student_seg, teacher_seg)

        step = (epoch - 1) * n_iters + index
        lambda_u = rampup_weight(step, n_iters, cfg.ssl.rampup_epochs, cfg.ssl.lambda_u)
        loss = loss_supervised + lambda_u * loss_consistency

        (loss / accum).backward()

        if (index + 1) % accum == 0 or index == n_iters - 1:
            torch.nn.utils.clip_grad_norm_(ctx.model.parameters(), cfg.optim.grad_clip)
            ctx.optimizer.step()
            ctx.optimizer.zero_grad()
            ctx.ema.update(ctx.model)  # chỉ sau bước optimizer thật

        sums["total"] += loss.item()
        sums["supervised"] += loss_supervised.item()
        sums["consistency"] += loss_consistency.item()
        sums["coverage"] += coverage
        progress.set_postfix(
            sup=f"{loss_supervised.item():.4f}",
            unsup=f"{loss_consistency.item():.5f}",
            lam=f"{lambda_u:.3f}",
            refresh=False,
        )
        if index % 100 == 0 or index == n_iters - 1:
            ctx.logger.info(
                f"  Epoch {epoch} | step {index + 1}/{n_iters} | "
                f"sup={loss_supervised.item():.4f} | "
                f"unsup={loss_consistency.item():.5f} | lam={lambda_u:.3f}"
            )

    stats = {key: value / max(1, n_iters) for key, value in sums.items()}
    stats["lambda_u"] = lambda_u
    return stats


def _next(iterator, loader):
    """Lấy batch kế tiếp, khởi tạo lại iterator khi loader ngắn hơn đã hết."""
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator
