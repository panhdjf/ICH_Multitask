"""Cân bằng trọng số giữa hai nhiệm vụ segmentation và classification.
"""

from __future__ import annotations

import torch
from torch import nn


class FixedWeighting(nn.Module):
    """``L = α·L_seg + (1-α)·L_cls``.
    """

    def __init__(self, alpha: float = 0.7):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"loss.weighting.alpha phải trong [0,1], nhận {alpha}")
        self.alpha = alpha

    def forward(self, loss_seg: torch.Tensor, loss_cls: torch.Tensor | None) -> torch.Tensor:
        if loss_cls is None:
            return loss_seg
        return self.alpha * loss_seg + (1 - self.alpha) * loss_cls

    def extra_repr(self) -> str:
        return f"alpha={self.alpha}"


class UncertaintyWeighting(nn.Module):
    """Trọng số học được dựa trên độ bất định đồng biến, công thức (8)::

        L = 1/(2·e^ŝ1)·L_seg + ŝ1 + 1/(2·e^ŝ2)·L_cls + ŝ2

    """

    def __init__(self, init_log_var: float = 0.0):
        super().__init__()
        self.log_var_seg = nn.Parameter(torch.tensor(float(init_log_var)))
        self.log_var_cls = nn.Parameter(torch.tensor(float(init_log_var)))

    def forward(self, loss_seg: torch.Tensor, loss_cls: torch.Tensor | None) -> torch.Tensor:
        total = 0.5 * torch.exp(-self.log_var_seg) * loss_seg + self.log_var_seg
        if loss_cls is not None:
            total = total + 0.5 * torch.exp(-self.log_var_cls) * loss_cls + self.log_var_cls
        return total

    @property
    def weights(self) -> tuple[float, float]:
        """Trọng số hiệu dụng hiện tại của hai nhiệm vụ — tiện để ghi log."""
        with torch.no_grad():
            return (
                (0.5 * torch.exp(-self.log_var_seg)).item(),
                (0.5 * torch.exp(-self.log_var_cls)).item(),
            )


def build_weighting(name: str, alpha: float = 0.7) -> nn.Module:
    if name == "fixed":
        return FixedWeighting(alpha)
    if name == "uncertainty":
        return UncertaintyWeighting()
    raise ValueError(f"loss.weighting.type='{name}' không hợp lệ")
