"""Mất mát nhất quán giữa student và teacher trên dữ liệu không nhãn.

Chỉ áp cho nhánh segmentation. Bài báo nêu rõ lý do: nhãn phân loại suy ra từ
teacher trên ảnh không nhãn không đủ tin cậy, nên nhánh phân loại chỉ hưởng lợi
gián tiếp qua bộ mã hoá dùng chung. Trong code cũ điều này thể hiện bằng
``weight_consistency_cls = 0``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MaskedBCEConsistency(nn.Module):
    """Nhất quán kiểu FixMatch: BCE chỉ trên các điểm ảnh teacher đủ chắc chắn.

    Với ngưỡng ``τ``, một điểm ảnh được tính vào loss khi xác suất của teacher
    nằm ngoài vùng lưỡng lự::

        c_ij = 1[ p_ij > τ  hoặc  p_ij < 1-τ ]

    Pseudo-label là ``1[p_ij > 0.5]``. Loss là trung bình BCE trên các điểm được
    giữ; nếu không điểm nào đạt ngưỡng thì trả về 0.

    Port từ ``code_ssl/train_ssl.py:392-408``, ``τ = 0,8`` như bài báo.
    """

    def __init__(self, tau: float = 0.8):
        super().__init__()
        if not 0.5 < tau < 1.0:
            raise ValueError(f"ssl.fixmatch_tau phải trong (0.5, 1.0), nhận {tau}")
        self.tau = tau

    def forward(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Trả về ``(loss, tỉ_lệ_điểm_ảnh_được_giữ)``.

        Tỉ lệ thứ hai đáng ghi log: nếu nó tiến về 0 thì consistency loss không
        còn tác dụng, và đó chính là điều đã xảy ra trong các lần chạy cũ
        (loss không giám sát chỉ khoảng 1e-4 so với 3e-2 của loss có giám sát).
        """
        with torch.no_grad():
            probs = torch.sigmoid(teacher_logits)
            confident = (probs > self.tau) | (probs < 1.0 - self.tau)
            pseudo = (probs > 0.5).float()

        n_confident = confident.sum()
        coverage = (n_confident / confident.numel()).item()
        if n_confident == 0:
            return student_logits.sum() * 0.0, coverage

        bce = F.binary_cross_entropy_with_logits(student_logits, pseudo, reduction="none")
        return (bce * confident.float()).sum() / n_confident, coverage


class MSEConsistency(nn.Module):
    """Nhất quán MSE trên xác suất — bản Mean Teacher nguyên gốc.

    Port từ ``code_ssl/ssl_loss.py``. Không lọc theo độ chắc chắn nên mọi điểm
    ảnh đều đóng góp, kể cả những chỗ teacher còn lưỡng lự.
    """

    def forward(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        student = torch.sigmoid(student_logits)
        with torch.no_grad():
            teacher = torch.sigmoid(teacher_logits)
        return F.mse_loss(student, teacher), 1.0


def build_consistency_loss(name: str, tau: float = 0.8) -> nn.Module:
    if name == "masked_bce":
        return MaskedBCEConsistency(tau)
    if name == "mse":
        return MSEConsistency()
    raise ValueError(f"ssl.consistency='{name}' không hợp lệ")


def rampup_weight(step: int, steps_per_epoch: int, rampup_epochs: int, lambda_u: float) -> float:
    """Tăng tuyến tính trọng số không giám sát từ 0 lên ``lambda_u``.

    Tính theo **bước** chứ không theo epoch (``train_ssl.py:412-414``), nên
    trọng số tăng mượt trong epoch chứ không nhảy bậc. Pseudo-label ở giai đoạn
    đầu còn nhiễu; ramp-up tránh để chúng phá hỏng mục tiêu có giám sát.
    """
    if rampup_epochs <= 0:
        return lambda_u
    return lambda_u * min(1.0, step / (rampup_epochs * steps_per_epoch))
