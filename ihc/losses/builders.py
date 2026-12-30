"""Dựng bộ hàm mất mát từ Config."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..config import Config
from .classification import (
    BHSD_NEG_COUNT,
    BHSD_POS_COUNT,
    build_classification_loss,
    count_labels,
)
from .consistency import build_consistency_loss
from .segmentation import PseudoMaskLoss, build_segmentation_loss
from .weighting import build_weighting


@dataclass
class Criteria:
    """Gộp các thành phần mất mát của một lần chạy.

    ``weighting`` có thể chứa tham số học được (khi dùng ``uncertainty``), nên
    ``trainable_parameters()`` phải được cộng vào optimizer.
    """

    segmentation: nn.Module
    classification: nn.Module | None
    weighting: nn.Module
    consistency: nn.Module | None = None
    pseudo_mask: nn.Module | None = None

    def to(self, device) -> "Criteria":
        self.segmentation = self.segmentation.to(device)
        if self.classification is not None:
            self.classification = self.classification.to(device)
        self.weighting = self.weighting.to(device)
        if self.consistency is not None:
            self.consistency = self.consistency.to(device)
        if self.pseudo_mask is not None:
            self.pseudo_mask = self.pseudo_mask.to(device)
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.weighting.parameters() if p.requires_grad]

    def supervised(
        self,
        seg_logits,
        masks,
        cls_logits,
        labels,
        aux_seg_logits: list | None = None,
        aux_weight: float = 0.6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Trả về ``(tổng, loss_seg, loss_cls)``; ``loss_cls`` là None nếu tắt.

        Khi có ``aux_seg_logits`` (deep supervision), phần segmentation được trộn
        **trước** khi cân bằng hai nhiệm vụ::

            loss_seg = w·chính + (1-w)·trung bình các nhánh phụ

        Thứ tự này quan trọng: trộn sau khi nhân trọng số nhiệm vụ sẽ cho kết quả
        khác, và khác cả với công thức trong ``train_improved.py:259-263``.
        """
        loss_seg = self.segmentation(seg_logits, masks)
        if aux_seg_logits:
            loss_aux = sum(self.segmentation(a, masks) for a in aux_seg_logits) / len(
                aux_seg_logits
            )
            loss_seg = aux_weight * loss_seg + (1 - aux_weight) * loss_aux

        loss_cls = (
            None
            if self.classification is None or cls_logits is None
            else self.classification(cls_logits, labels)
        )
        return self.weighting(loss_seg, loss_cls), loss_seg, loss_cls

    def slice_labeled(
        self, seg_logits, probs, has_mask, cls_logits, labels
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Như ``supervised`` cho lát có mask giả và nhãn loại ở mức lát."""
        loss_seg = self.pseudo_mask(seg_logits, probs, has_mask)
        loss_cls = self.classification(cls_logits, labels)
        return self.weighting(loss_seg, loss_cls), loss_seg, loss_cls


def build_criteria(cfg: Config, device="cpu", train_loader=None) -> Criteria:
    """Dựng ``Criteria``.

    Khi ``loss.pos_weight_from_data`` bật, trọng số lớp được đếm lại từ
    ``train_loader`` thay vì dùng hằng số của BHSD — cần thiết nếu đổi
    ``labeled_ratio`` hoặc dùng bộ dữ liệu khác.
    """
    if cfg.loss.pos_weight_from_data:
        if train_loader is None:
            raise ValueError("loss.pos_weight_from_data cần truyền train_loader")
        pos, neg = count_labels(train_loader, cfg.data.num_classes_cls)
    else:
        pos = torch.tensor(BHSD_POS_COUNT)
        neg = torch.tensor(BHSD_NEG_COUNT)

    criteria = Criteria(
        segmentation=build_segmentation_loss(
            cfg.loss.segmentation, cfg.loss.focal_gamma,
            tversky_alpha=cfg.loss.tversky_alpha, tversky_beta=cfg.loss.tversky_beta,
            dice_empty_smooth=cfg.loss.dice_empty_smooth,
        ),
        classification=build_classification_loss(
            cfg.loss.classification, pos, neg,
            clamp_max=cfg.loss.pos_weight_clamp, gamma=cfg.loss.focal_gamma,
        ),
        weighting=build_weighting(cfg.loss.weighting.type, cfg.loss.weighting.alpha),
        consistency=(
            build_consistency_loss(cfg.ssl.consistency, cfg.ssl.fixmatch_tau)
            if cfg.experiment.engine == "meanteacher"
            else None
        ),
        pseudo_mask=(
            PseudoMaskLoss(cfg.loss.dice_empty_smooth)
            if cfg.experiment.engine == "slice_labels"
            else None
        ),
    )
    return criteria.to(device)
