"""Trung bình cộng trọng số của nhiều epoch."""

from __future__ import annotations

import torch
from torch import nn


class WeightAverage:
    """Cộng dồn ``state_dict`` sau mỗi epoch; tensor số nguyên giữ giá trị của lần đầu."""

    def __init__(self):
        self.count = 0
        self.weights: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.count += 1
        for name, value in model.state_dict().items():
            if name not in self.weights:
                self.weights[name] = value.clone()
            elif value.is_floating_point():
                self.weights[name] += (value - self.weights[name]) / self.count

    def state_dict(self) -> dict:
        return {"count": self.count, "weights": self.weights}

    def load_state_dict(self, state: dict) -> None:
        self.count, self.weights = state["count"], state["weights"]
