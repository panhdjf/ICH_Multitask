"""Hàm mất mát cho nhánh phân loại đa nhãn 5 phân nhóm ICH.

Hai lựa chọn:

* ``bce_pos_weight`` — BCE có trọng số dương theo lớp. **Đây là thứ code gốc
  thực sự dùng** cho mọi kết quả đã báo cáo.
* ``class_balanced_focal`` — focal loss cân bằng lớp

Cả hai dùng chung một cách ước lượng độ mất cân bằng: ``α_c = N_neg_c / N_pos_c``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Số lát dương/âm theo từng phân nhóm trên tập train BHSD, thứ tự khớp
# `ihc.metrics.CLASS_NAMES` = [EDH, IPH, IVH, SAH, SDH].
#
# Lưu ý: tổng pos + neg của mỗi lớp là 1114 — tức thống kê chỉ tính trên các lát
# **có tổn thương** (Bảng 1 của bài báo: 1.114 lát dương), không tính 557 lát nền
# cũng nằm trong tập train. Đây là hằng số;
# đặt `loss.pos_weight_from_data: true` để đếm lại từ dữ liệu thật.
BHSD_POS_COUNT = (63.0, 441.0, 355.0, 488.0, 344.0)
BHSD_NEG_COUNT = (1051.0, 673.0, 759.0, 626.0, 770.0)


def class_weights(
    pos_count: torch.Tensor,
    neg_count: torch.Tensor,
    clamp_max: float | None = 10.0,
) -> torch.Tensor:
    """``N_neg / N_pos``, chặn trên để lớp hiếm nhất không lấn át.

    Với BHSD, EDH cho tỉ lệ 1051/63 ≈ 16,7 — code gốc chặn ở 10. Bài báo không
    nhắc đến việc chặn này; đặt ``loss.pos_weight_clamp: null`` để bỏ chặn.
    """
    weights = neg_count / (pos_count + 1e-6)
    if clamp_max is not None:
        weights = torch.clamp(weights, max=clamp_max)
    return weights


def count_labels(dataloader, num_classes: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Đếm số mẫu dương/âm từng lớp bằng một lượt duyệt dữ liệu."""
    pos = torch.zeros(num_classes, dtype=torch.float64)
    total = 0
    for batch in dataloader:
        labels = batch["label_classification"]
        pos += labels.sum(dim=0).double()
        total += labels.shape[0]
    return pos.float(), (total - pos).float()


class BCEWithPosWeight(nn.Module):
    """BCEWithLogitsLoss có ``pos_weight`` theo lớp — bản dùng trong code gốc."""

    def __init__(self, pos_weight: torch.Tensor):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(
            logits, targets.clamp(min=0), pos_weight=self.pos_weight, reduction="none"
        )
        return (loss * (targets >= 0)).mean()


class ClassBalancedFocalLoss(nn.Module):
    """Focal loss cân bằng lớp, công thức (7) của bài báo::

        L = -1/(B·C) Σ_b Σ_c α_c (1 - p_t^bc)^γ log(p_t^bc)

    trong đó ``p_t = y·p + (1-y)·(1-p)`` là xác suất gán cho nhãn đúng và
    ``α_c = N_neg_c / N_pos_c``.

    Bài báo viết ``α_c`` nhân vào **mọi** số hạng của lớp c, kể cả mẫu âm — tức
    α đóng vai trò hệ số tỉ lệ cho toàn bộ lớp đó, chứ không phải trọng số riêng
    cho mẫu dương như focal loss của RetinaNet. Ở đây hiện thực đúng như viết.

    **Chưa được kiểm chứng bằng số liệu** — code gốc dùng ``BCEWithPosWeight``.
    """

    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.logsigmoid(logits)
        log_1_p = F.logsigmoid(-logits)  # ổn định số học hơn log(1 - sigmoid(x))
        log_p_t = targets * log_p + (1 - targets) * log_1_p

        p_t = torch.exp(log_p_t)
        loss = -self.alpha * (1 - p_t).pow(self.gamma) * log_p_t
        return loss.mean()


def build_classification_loss(
    name: str,
    pos_count: torch.Tensor,
    neg_count: torch.Tensor,
    clamp_max: float | None = 10.0,
    gamma: float = 2.0,
) -> nn.Module | None:
    if name == "none":
        return None
    weights = class_weights(pos_count, neg_count, clamp_max)
    if name == "bce_pos_weight":
        return BCEWithPosWeight(weights)
    if name == "class_balanced_focal":
        return ClassBalancedFocalLoss(weights, gamma=gamma)
    raise ValueError(f"loss.classification='{name}' không hợp lệ")
