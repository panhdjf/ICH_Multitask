"""Lưu, nạp và theo dõi checkpoint tốt nhất.

Định dạng giữ tương thích với code cũ: khoá ``model_state_dict``,
``optimizer_state_dict``, ``scheduler_state_dict``, ``ema_state_dict``, cộng
thêm ``config`` và các độ đo tại thời điểm lưu.
"""

from __future__ import annotations

import os

import torch

from ..metrics import overall_score


class CheckpointManager:
    """Ghi checkpoint và quyết định khi nào dừng sớm.

    Theo dõi hai mốc riêng như code cũ: ``best_model_dice.pth`` (Dice cao nhất)
    và ``best_model_overall.pth`` (điểm tổng hợp cao nhất). Bộ đếm dừng sớm bám
    theo **điểm tổng hợp**, vì đó là tiêu chí chọn mô hình cuối. Điểm tổng hợp là
    ``overall_score`` với trọng số F1 bằng ``f1_weight``.
    """

    def __init__(self, output_dir: str, patience: int = 20, save_every: int = 10,
                 f1_weight: float = 0.5):
        self.output_dir = output_dir
        self.patience = patience
        self.save_every = save_every
        self.f1_weight = f1_weight
        os.makedirs(output_dir, exist_ok=True)

        self.best_dice = 0.0
        self.best_overall = 0.0
        self.epochs_without_improvement = 0

    def path(self, name: str) -> str:
        return os.path.join(self.output_dir, name)

    def score(self, metrics: dict) -> float:
        if self.f1_weight == 0.5:
            return metrics["overall"]
        return overall_score(metrics["dice"], metrics["iou"], metrics["f1_macro"], self.f1_weight)

    def update(self, epoch: int, metrics: dict, payload: dict) -> list[str]:
        """Ghi các checkpoint cần thiết cho epoch này, trả về danh sách tệp đã ghi."""
        written = []
        score = self.score(metrics)
        state = {"epoch": epoch, **metrics_snapshot(metrics), **payload}

        if metrics["dice"] > self.best_dice:
            self.best_dice = metrics["dice"]
            torch.save(state, self.path("best_model_dice.pth"))
            written.append("best_model_dice.pth")

        if score > self.best_overall:
            self.best_overall = score
            self.epochs_without_improvement = 0
            torch.save(state, self.path("best_model_overall.pth"))
            written.append("best_model_overall.pth")
        else:
            self.epochs_without_improvement += 1

        if self.save_every > 0 and epoch % self.save_every == 0:
            name = f"checkpoint_epoch_{epoch}.pth"
            torch.save(state, self.path(name))
            written.append(name)

        return written

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def state_dict(self) -> dict:
        return {
            "best_dice": self.best_dice,
            "best_overall": self.best_overall,
            "epochs_without_improvement": self.epochs_without_improvement,
        }

    def load_state_dict(self, state: dict) -> None:
        self.best_dice = state.get("best_dice", 0.0)
        self.best_overall = state.get("best_overall", 0.0)
        self.epochs_without_improvement = state.get("epochs_without_improvement", 0)


def metrics_snapshot(metrics: dict) -> dict:
    """Chỉ giữ các số vô hướng — tránh nhét mảng theo lớp vào checkpoint."""
    return {
        "val_dice": metrics["dice"],
        "val_iou": metrics["iou"],
        "val_f1": metrics["f1_macro"],
        "val_auc": metrics["auc_macro"],
        "overall": metrics["overall"],
    }


def save_resumable(path: str, epoch: int, model, optimizer, scheduler, manager,
                   config: dict, ema=None, average=None) -> None:
    """Ghi đầy đủ trạng thái để chạy tiếp đúng chỗ đã dừng."""
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "manager_state_dict": manager.state_dict(),
        "config": config,
    }
    if ema is not None:
        state["ema_state_dict"] = ema.state_dict()
    if average is not None and average.count:
        state["average_state_dict"] = average.state_dict()
    torch.save(state, path)


def resume(path: str, model, optimizer=None, scheduler=None, manager=None, ema=None,
           map_location="cpu", average=None) -> int:
    """Khôi phục trạng thái, trả về epoch tiếp theo cần chạy."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    if manager is not None and "manager_state_dict" in state:
        manager.load_state_dict(state["manager_state_dict"])
    if ema is not None and "ema_state_dict" in state:
        ema.load_state_dict(state["ema_state_dict"])
    if average is not None and "average_state_dict" in state:
        average.load_state_dict(state["average_state_dict"])
    return state["epoch"] + 1
