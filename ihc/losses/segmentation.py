"""Hàm mất mát cho nhánh segmentation nhị phân.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DiceLoss(nn.Module):
    """1 - Dice, tính theo từng mẫu rồi lấy trung bình."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).reshape(logits.size(0), -1)
        targets = targets.reshape(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Tổng có trọng số của BCE và Dice."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(
            logits, targets
        )


class FocalLoss(nn.Module):
    """Focal loss ở mức điểm ảnh, cho mất cân bằng nền/tổn thương."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        return (self.alpha * (1 - p_t) ** self.gamma * bce).mean()


class FocalDiceLoss(nn.Module):
    """Focal + Dice. Theo ghi chú ở đầu ``train_improved_org.py`` thì bản này
    "quá khó tối ưu khi khởi động lạnh" nên các kết quả báo cáo không dùng."""

    def __init__(
        self,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.dice = DiceLoss()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.focal_weight * self.focal(logits, targets) + self.dice_weight * self.dice(
            logits, targets
        )


def build_segmentation_loss(name: str, gamma: float = 2.0) -> nn.Module:
    if name == "dice":
        return DiceLoss()
    if name == "bce_dice":
        return BCEDiceLoss(bce_weight=1.0, dice_weight=1.0)
    if name == "focal_dice":
        return FocalDiceLoss(alpha=0.25, gamma=gamma)
    raise ValueError(f"loss.segmentation='{name}' không hợp lệ")
