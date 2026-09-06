"""Đối chiếu tầng loss và metric với code cũ.

``get_criterion()`` của code cũ gọi ``.to('cuda')`` cứng nên không chạy được
trên máy không GPU; ở đây đối chiếu trực tiếp từng lớp thành phần, còn giá trị
``pos_weight`` đã được kiểm trong ``test_losses.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ihc.losses.consistency import MaskedBCEConsistency
from ihc.losses.segmentation import (
    BCEDiceLoss,
    DiceLoss,
    FocalDiceLoss,
    FocalLoss,
)
from ihc.metrics import dice_score, iou_score, multilabel_auroc, multilabel_f1


@pytest.fixture
def seg_pair():
    torch.manual_seed(7)
    logits = torch.randn(4, 1, 32, 32)
    target = torch.zeros(4, 1, 32, 32)
    target[:2, :, 8:20, 8:20] = 1.0  # hai mẫu có tổn thương, hai mẫu nền
    return logits, target


# ── Loss segmentation ────────────────────────────────────────────────────
def test_dice_loss_matches_old(seg_pair, old_sl):
    old_loss = old_sl.loss

    logits, target = seg_pair
    torch.testing.assert_close(
        DiceLoss()(logits, target), old_loss.DiceLoss()(logits, target), rtol=0, atol=0
    )


def test_bce_dice_loss_matches_old(seg_pair, old_sl):
    old_loss = old_sl.loss

    logits, target = seg_pair
    torch.testing.assert_close(
        BCEDiceLoss(bce_weight=1.0, dice_weight=1.0)(logits, target),
        old_loss.BCEDiceLoss(bce_weight=1.0, dice_weight=1.0)(logits, target),
        rtol=0, atol=0,
    )


def test_focal_losses_match_old(seg_pair, old_sl):
    old_loss = old_sl.loss

    logits, target = seg_pair
    torch.testing.assert_close(
        FocalLoss(alpha=0.25, gamma=2.0)(logits, target),
        old_loss.FocalLoss(alpha=0.25, gamma=2.0)(logits, target),
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        FocalDiceLoss(alpha=0.25, gamma=2.0)(logits, target),
        old_loss.FocalDiceLoss(alpha=0.25, gamma=2.0)(logits, target),
        rtol=0, atol=0,
    )


# ── Consistency ──────────────────────────────────────────────────────────
def _old_masked_bce(student_logits, teacher_logits, tau):
    """Chép nguyên đoạn tính nội tuyến trong `code_ssl/train_ssl.py:390-408`."""
    prob_teacher = torch.sigmoid(teacher_logits)
    confidence_mask = (prob_teacher > tau) | (prob_teacher < (1.0 - tau))
    pseudo_mask = (prob_teacher > 0.5).float()

    n_confident = confidence_mask.float().sum()
    if n_confident > 0:
        loss_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            student_logits, pseudo_mask, reduction="none"
        )
        return (loss_bce * confidence_mask.float()).sum() / n_confident
    return torch.tensor(0.0)


@pytest.mark.parametrize("seed", range(5))
def test_masked_bce_consistency_matches_old_inline_code(seed):
    torch.manual_seed(seed)
    student = torch.randn(4, 1, 32, 32)
    teacher = torch.randn(4, 1, 32, 32) * 3.0  # đủ tản để có điểm vượt ngưỡng

    new_loss, coverage = MaskedBCEConsistency(tau=0.8)(student, teacher)
    old = _old_masked_bce(student, teacher, tau=0.8)

    torch.testing.assert_close(new_loss, old, rtol=0, atol=0)
    assert 0.0 < coverage < 1.0


def test_masked_bce_matches_old_when_nothing_is_confident():
    student, teacher = torch.randn(2, 1, 8, 8), torch.zeros(2, 1, 8, 8)
    new_loss, _ = MaskedBCEConsistency(tau=0.8)(student, teacher)
    torch.testing.assert_close(new_loss, _old_masked_bce(student, teacher, 0.8))


# ── Metrics ──────────────────────────────────────────────────────────────
def test_segmentation_metrics_match_old(seg_pair, old_sl):
    old_metrics = old_sl.metrics

    logits, target = seg_pair
    preds = (torch.sigmoid(logits) > 0.5).float()

    assert dice_score(preds, target) == old_metrics.dice_score(preds, target)
    assert iou_score(preds, target) == old_metrics.iou_score(preds, target)


def test_classification_metrics_match_old(old_sl):
    old_metrics = old_sl.metrics

    rng = np.random.default_rng(0)
    y_true = (rng.random((40, 5)) > 0.6).astype(np.int32)
    y_prob = rng.random((40, 5))

    new_auc, new_per_class = multilabel_auroc(y_true, y_prob)
    old_auc, old_per_class = old_metrics.multilabel_auroc(y_true, y_prob)
    assert new_auc == pytest.approx(old_auc)
    assert new_per_class == pytest.approx(old_per_class)

    new_f1 = multilabel_f1(y_true, y_prob)
    old_f1 = old_metrics.multilabel_f1(y_true, y_prob)
    assert new_f1[0] == pytest.approx(old_f1[0])
    assert new_f1[1] == pytest.approx(old_f1[1])
    np.testing.assert_allclose(new_f1[2], old_f1[2])


def test_auroc_skips_single_class_columns():
    """Lớp không có đủ hai nhãn bị bỏ khỏi trung bình macro — như code cũ."""
    y_true = np.zeros((10, 5), dtype=np.int32)
    y_true[:5, 0] = 1  # chỉ lớp 0 có cả dương lẫn âm
    y_prob = np.random.default_rng(0).random((10, 5))

    macro, per_class = multilabel_auroc(y_true, y_prob)
    assert len(per_class) == 1
    assert macro == pytest.approx(per_class[0])
