"""Mô hình teacher là trung bình trượt luỹ thừa (EMA) của student.

    θ_teacher ← α·θ_teacher + (1-α)·θ_student

Với α = 0,999, teacher biến đổi chậm hơn student rất nhiều, nên pseudo-label nó
sinh ra ổn định và đã được "làm mượt" qua hàng nghìn bước cập nhật nhiễu của
student.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


class EMAModel:
    """Bọc một bản sao đông cứng của mô hình và cập nhật nó theo EMA."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ssl.ema_decay phải trong (0,1), nhận {decay}")
        self.decay = decay
        self.num_updates = 0

        self.ema_model = deepcopy(model)
        self.ema_model.eval()
        for param in self.ema_model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1

        student_params = dict(model.named_parameters())
        for name, param in self.ema_model.named_parameters():
            param.data.mul_(self.decay).add_(student_params[name].data, alpha=1 - self.decay)

        student_buffers = dict(model.named_buffers())
        for name, buffer in self.ema_model.named_buffers():
            if name in student_buffers:
                buffer.data.copy_(student_buffers[name].data)

    def __call__(self, *args, **kwargs):
        return self.ema_model(*args, **kwargs)

    def to(self, device) -> "EMAModel":
        self.ema_model = self.ema_model.to(device)
        return self

    def state_dict(self) -> dict:
        return {
            "ema_model": self.ema_model.state_dict(),
            "decay": self.decay,
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, state: dict) -> None:
        self.ema_model.load_state_dict(state["ema_model"])
        self.decay = state["decay"]
        self.num_updates = state["num_updates"]
