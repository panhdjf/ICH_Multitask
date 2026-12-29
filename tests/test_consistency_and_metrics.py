from __future__ import annotations

import numpy as np
import pytest
import torch

from ihc.losses.consistency import MaskedBCEConsistency
from ihc.metrics import multilabel_auroc


def _reference_masked_bce(student_logits, teacher_logits, tau):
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
def test_masked_bce_consistency_matches_reference(seed):
    torch.manual_seed(seed)
    student = torch.randn(4, 1, 32, 32)
    teacher = torch.randn(4, 1, 32, 32) * 3.0  # đủ tản để có điểm vượt ngưỡng

    new_loss, coverage = MaskedBCEConsistency(tau=0.8)(student, teacher)
    expected = _reference_masked_bce(student, teacher, tau=0.8)

    torch.testing.assert_close(new_loss, expected, rtol=0, atol=0)
    assert 0.0 < coverage < 1.0


def test_masked_bce_matches_reference_when_nothing_is_confident():
    student, teacher = torch.randn(2, 1, 8, 8), torch.zeros(2, 1, 8, 8)
    new_loss, _ = MaskedBCEConsistency(tau=0.8)(student, teacher)
    torch.testing.assert_close(new_loss, _reference_masked_bce(student, teacher, 0.8))


def test_auroc_skips_single_class_columns():
    """Lớp không có đủ hai nhãn bị bỏ khỏi trung bình macro."""
    y_true = np.zeros((10, 5), dtype=np.int32)
    y_true[:5, 0] = 1  # chỉ lớp 0 có cả dương lẫn âm
    y_prob = np.random.default_rng(0).random((10, 5))

    macro, per_class = multilabel_auroc(y_true, y_prob)
    assert len(per_class) == 1
    assert macro == pytest.approx(per_class[0])
