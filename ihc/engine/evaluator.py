"""Đánh giá trên tập validation.
"""

from __future__ import annotations

import numpy as np
import torch

from ..losses.builders import Criteria
from ..metrics import multilabel_auroc, multilabel_f1, overall_score

SMOOTH = 1e-6


@torch.no_grad()
def evaluate(model, dataloader, device, criteria: Criteria) -> dict:
    """Chạy toàn bộ tập validation, trả về dict các độ đo.

    Khoá trả về: ``val_loss``, ``dice``, ``iou``, ``auc_macro``, ``auc_per_class``,
    ``f1_macro``, ``f1_micro``, ``f1_per_class``, ``f1_macro_ungated``, ``overall``.

    ``f1_macro``, ``f1_micro`` và ``f1_per_class`` đặt mọi nhãn dự đoán bằng 0 ở lát có
    mask dự đoán rỗng; ``f1_macro_ungated`` dùng thẳng đầu ra phân loại.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    dices: list[float] = []
    ious: list[float] = []
    seg_empty: list[bool] = []
    probs_all: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []

    for batch in dataloader:
        images = batch["image"].to(device, dtype=torch.float32)
        masks = batch["mask"].to(device, dtype=torch.float32)
        labels = batch["label_classification"].to(device, dtype=torch.float32)

        output = model(images)
        loss, _, _ = criteria.supervised(output.seg, masks, output.cls, labels)
        total_loss += loss.item()
        n_batches += 1

        _accumulate_segmentation(output.seg, masks, dices, ious, seg_empty)
        if output.cls is not None:
            probs_all.append(torch.sigmoid(output.cls).cpu())
            labels_all.append(labels.cpu())

    dice = float(np.mean(dices)) if dices else 0.0
    iou = float(np.mean(ious)) if ious else 0.0

    results = {
        "val_loss": total_loss / max(1, n_batches),
        "dice": dice,
        "iou": iou,
        "auc_macro": 0.0,
        "auc_per_class": [],
        "f1_macro": 0.0,
        "f1_micro": 0.0,
        "f1_per_class": [],
        "f1_macro_ungated": 0.0,
    }

    if probs_all:
        probs = torch.cat(probs_all).numpy()
        targets = torch.cat(labels_all).numpy()
        auc_macro, auc_per_class = multilabel_auroc(targets, probs)
        f1_macro, f1_micro, f1_per_class = multilabel_f1(
            targets, np.where(np.asarray(seg_empty)[:, None], -1.0, probs)
        )
        results.update(
            auc_macro=auc_macro,
            auc_per_class=auc_per_class,
            f1_macro=f1_macro,
            f1_micro=f1_micro,
            f1_per_class=f1_per_class,
            f1_macro_ungated=multilabel_f1(targets, probs)[0],
        )

    results["overall"] = overall_score(dice, iou, results["f1_macro"])
    return results


def _accumulate_segmentation(seg_logits, masks, dices: list, ious: list,
                             seg_empty: list) -> None:
    preds = (torch.sigmoid(seg_logits) > 0.5).float().reshape(seg_logits.size(0), -1)
    targets = masks.reshape(masks.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    p_sum, t_sum = preds.sum(dim=1), targets.sum(dim=1)
    seg_empty.extend((p_sum == 0).cpu().tolist())

    dices.extend(((2 * intersection + SMOOTH) / (p_sum + t_sum + SMOOTH)).cpu().tolist())
    ious.extend(
        ((intersection + SMOOTH) / (p_sum + t_sum - intersection + SMOOTH)).cpu().tolist()
    )


def format_metrics(metrics: dict) -> str:
    """Một dòng tóm tắt để ghi log."""
    return (
        f"Loss: {metrics['val_loss']:.4f} | "
        f"Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f} | "
        f"F1: {metrics['f1_macro']:.4f} | AUC: {metrics['auc_macro']:.4f} | "
        f"Overall: {metrics['overall']:.4f}"
    )
