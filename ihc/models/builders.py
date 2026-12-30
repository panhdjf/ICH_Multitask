"""Dựng mô hình từ Config và nạp trọng số từ checkpoint cũ lẫn mới."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from ..config import Config
from .multitask import MultiTaskSegModel


def build_model(cfg: Config) -> MultiTaskSegModel:
    """Số kênh đầu vào suy ra từ ``data.windows`` — không khai báo lại ở đây."""
    return MultiTaskSegModel(
        arch=cfg.model.arch,
        encoder=cfg.model.encoder,
        in_channels=cfg.data.in_channels,
        seg_classes=cfg.model.seg_classes,
        num_classes_cls=cfg.data.num_classes_cls,
        cls_head=cfg.model.cls_head,
        dropout=cfg.model.dropout,
        encoder_weights=cfg.model.encoder_weights,
        deep_supervision=cfg.model.deep_supervision,
        lesion_guided_attention_floor=cfg.model.lesion_guided.attention_floor,
        lesion_guided_norm=cfg.model.lesion_guided.norm,
        lesion_guided_multiscale=cfg.model.lesion_guided.multiscale,
        lesion_guided_detach_attention=cfg.model.lesion_guided.detach_attention,
        encoder_drop_path=cfg.model.encoder_drop_path,
    )


@dataclass
class LoadReport:
    """Kết quả nạp trọng số — luôn ghi ra log để biết cái gì đã thực sự nạp."""

    loaded: list[str] = field(default_factory=list)
    skipped_cls: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"nạp {len(self.loaded)} tensor | "
            f"bỏ đầu phân loại {len(self.skipped_cls)} | "
            f"thiếu {len(self.missing)} | thừa {len(self.unexpected)}"
        )


_CLS_PREFIXES = ("cls_head.", "seg_model.classification_head.", "classification_head.")


def extract_state_dict(checkpoint: dict | nn.Module) -> dict[str, torch.Tensor]:
    """Lấy state_dict từ checkpoint, chấp nhận cả file cũ lẫn mới."""
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()
    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint:
            return checkpoint[key]
    return checkpoint


def normalise_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Đưa khoá của checkpoint cũ về bố cục của ``MultiTaskSegModel``.

    Checkpoint Phase 1 sinh bởi ``multitask_model()`` (smp trực tiếp) có khoá
    ``encoder.* / decoder.* / segmentation_head.* / classification_head.*``.
    Mô hình mới bọc phần segmentation trong ``seg_model.`` nên cần thêm tiền tố.
    Checkpoint đã có tiền tố này thì giữ nguyên.
    """
    if any(k.startswith("seg_model.") for k in state):
        return dict(state)
    return {f"seg_model.{k}": v for k, v in state.items()}


def load_weights(
    model: MultiTaskSegModel,
    checkpoint: dict,
    skip_cls_head: bool = False,
) -> LoadReport:
    """Nạp trọng số vào mô hình, báo lỗi rõ ràng khi hình dạng không khớp.

    Args:
        skip_cls_head: bỏ qua trọng số đầu phân loại. Bật khi warm-start Phase 2
            từ checkpoint Phase 1, vì hai pha có thể dùng đầu phân loại khác
            kiến trúc (``smp_aux`` 1 lớp so với ``pooled`` 2 lớp).
    """
    state = normalise_keys(extract_state_dict(checkpoint))
    target = model.state_dict()
    report = LoadReport()

    _check_input_channels(state, target)

    filtered: dict[str, torch.Tensor] = {}
    mismatched: list[str] = []
    for key, value in state.items():
        if skip_cls_head and key.startswith(_CLS_PREFIXES):
            report.skipped_cls.append(key)
            continue
        if key not in target:
            report.unexpected.append(key)
            continue
        if target[key].shape != value.shape:
            if key.startswith(_CLS_PREFIXES):
                report.skipped_cls.append(key)
                continue
            mismatched.append(f"{key}: checkpoint {tuple(value.shape)} "
                              f"≠ mô hình {tuple(target[key].shape)}")
            continue
        filtered[key] = value
        report.loaded.append(key)

    if mismatched:
        raise ValueError(
            "Trọng số không khớp hình dạng:\n  " + "\n  ".join(mismatched[:10])
        )

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    report.missing = list(missing)
    report.unexpected.extend(unexpected)
    return report


def _check_input_channels(state: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> None:
    """Bắt lỗi số kênh đầu vào sớm, với thông điệp chỉ thẳng vào `data.windows`.

    Ví dụ: checkpoint Phase 1 hai kênh nạp vào mô hình ba kênh.
    """
    for key in state:
        if not key.endswith("weight") or key not in target:
            continue
        old, new = state[key], target[key]
        if old.dim() == 4 and new.dim() == 4 and old.shape[1] != new.shape[1] \
                and old.shape[0] == new.shape[0] and "encoder" in key:
            raise ValueError(
                f"Checkpoint huấn luyện với {old.shape[1]} kênh đầu vào nhưng "
                f"cấu hình hiện tại dùng {new.shape[1]} kênh "
                f"(khoá '{key}'). Sửa `data.windows` cho khớp với checkpoint — "
                f"Phase 1 của bài báo dùng ['brain', 'subdural']."
            )
        break


def warm_start(model: MultiTaskSegModel, path: str, map_location="cpu",
               keep_cls_head: bool = False) -> LoadReport:
    """Khởi tạo Phase 2 từ checkpoint Phase 1; mặc định bỏ đầu phân loại."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    report = load_weights(model, checkpoint, skip_cls_head=not keep_cls_head)
    if keep_cls_head and (
        report.skipped_cls or any(key.startswith(_CLS_PREFIXES) for key in report.missing)
    ):
        raise ValueError(
            f"model.warm_start_cls_head=true nhưng đầu phân loại trong {path} "
            "không khớp với model.cls_head"
        )
    return report
