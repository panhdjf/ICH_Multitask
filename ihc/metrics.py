"""Độ đo cho segmentation nhị phân và phân loại đa nhãn.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

# Thứ tự nhãn trong toàn bộ codebase, khớp với chỉ số phân nhóm trong mask
# (giá trị v của mask bật bit v-1).
CLASS_NAMES = (
    "Epidural",
    "Intraparenchymal",
    "Intraventricular",
    "Subarachnoid",
    "Subdural",
)


@torch.no_grad()
def dice_score(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> float:
    """Dice trung bình theo mẫu. ``preds`` và ``targets`` là nhị phân (B,1,H,W)."""
    preds = preds.reshape(preds.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    dice = (2 * intersection + smooth) / (preds.sum(dim=1) + targets.sum(dim=1) + smooth)
    return dice.mean().item()


@torch.no_grad()
def iou_score(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> float:
    preds = preds.reshape(preds.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection
    return ((intersection + smooth) / (union + smooth)).mean().item()


def multilabel_auroc(y_true: np.ndarray, y_prob: np.ndarray):
    """AUROC macro, **bỏ qua lớp không có đủ hai nhãn** trong tập đánh giá.

    Trả về ``(macro, danh_sách_theo_lớp)``. Lớp bị bỏ không xuất hiện trong danh
    sách, nên độ dài danh sách có thể nhỏ hơn số lớp.
    """
    aucs = []
    for c in range(y_true.shape[1]):
        if np.unique(y_true[:, c]).size == 1:
            continue
        aucs.append(roc_auc_score(y_true[:, c], y_prob[:, c]))
    return (float(np.mean(aucs)) if aucs else 0.0), aucs


def multilabel_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5):
    """Trả về ``(f1_macro, f1_micro, f1_theo_lớp)`` ở ngưỡng cho trước."""
    y_pred = (y_prob >= threshold).astype(np.int32)
    return (
        f1_score(y_true, y_pred, average="macro", zero_division=0),
        f1_score(y_true, y_pred, average="micro", zero_division=0),
        f1_score(y_true, y_pred, average=None, zero_division=0),
    )


def overall_score(dice: float, iou: float, f1_macro: float, f1_weight: float = 0.5) -> float:
    """Điểm tổng hợp dùng để chọn checkpoint tốt nhất và dừng sớm.
    """
    return (1 - f1_weight) * ((dice + iou) / 2) + f1_weight * f1_macro
