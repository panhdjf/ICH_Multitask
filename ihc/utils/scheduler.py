"""Lịch học suất (learning-rate scheduler).
"""

from __future__ import annotations

from torch import optim

from ..config import SchedulerConfig


class WarmupScheduler:
    """Hâm nóng tuyến tính ``warmup_epochs`` epoch, sau đó nhường cho lịch nền.

    Học suất trong giai đoạn hâm nóng là ``base_lr · epoch / warmup_epochs``.
    Với ``from_first_epoch``, epoch ``e`` dùng ``base_lr · (e - 0,5) / warmup_epochs``.
    Gọi ``step()`` một lần sau mỗi epoch.
    """

    def __init__(self, optimizer, warmup_epochs: int, base_scheduler, base_lr: float,
                 from_first_epoch: bool = False):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_scheduler = base_scheduler
        self.base_lr = base_lr
        self.current_epoch = 0
        self.offset = 0.5 if from_first_epoch and warmup_epochs > 0 else 0.0
        if self.offset:
            self._warm()

    def _warm(self) -> None:
        factor = min(1.0, (self.current_epoch + self.offset) / self.warmup_epochs)
        for group in self.optimizer.param_groups:
            group["lr"] = group.get("initial_lr", self.base_lr) * factor

    def step(self) -> None:
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            self._warm()
        else:
            self.base_scheduler.step()

    def get_last_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "current_epoch": self.current_epoch,
            "base_scheduler": self.base_scheduler.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.current_epoch = state["current_epoch"]
        self.base_scheduler.load_state_dict(state["base_scheduler"])


class ConstantScheduler:
    """Không đổi học suất; giữ cùng giao diện với các lịch khác."""

    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self) -> None:
        pass

    def get_last_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


def build_scheduler(optimizer, cfg: SchedulerConfig, base_lr: float, epochs: int):
    if cfg.type == "none":
        return ConstantScheduler(optimizer)

    if cfg.type == "cosine_warmup":
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - cfg.warmup_epochs), eta_min=cfg.eta_min
        )
        return WarmupScheduler(optimizer, cfg.warmup_epochs, cosine, base_lr, cfg.warmup_first_epoch)

    if cfg.type == "cosine_warm_restarts":
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=cfg.t_0, T_mult=cfg.t_mult, eta_min=cfg.eta_min
        )

    raise ValueError(f"optim.scheduler.type='{cfg.type}' không hợp lệ")
