from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ihc.config import Config
from ihc.losses.builders import build_criteria
from ihc.losses.classification import (
    BHSD_NEG_COUNT,
    BHSD_POS_COUNT,
    BCEWithPosWeight,
    ClassBalancedFocalLoss,
    class_weights,
    count_labels,
)
from ihc.losses.consistency import (
    MaskedBCEConsistency,
    MSEConsistency,
    rampup_weight,
)
from ihc.losses.segmentation import (
    BCEDiceLoss,
    DiceLoss,
    PseudoMaskLoss,
    build_segmentation_loss,
)
from ihc.losses.weighting import FixedWeighting, UncertaintyWeighting

LOGIT_HIGH, LOGIT_LOW = 20.0, -20.0


# ── Segmentation ─────────────────────────────────────────────────────────
def test_dice_loss_is_zero_for_perfect_prediction():
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 4:12, 4:12] = 1.0
    logits = torch.where(target > 0, LOGIT_HIGH, LOGIT_LOW)
    assert DiceLoss()(logits, target).item() == pytest.approx(0.0, abs=1e-5)


def test_dice_loss_is_one_for_inverted_prediction():
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 4:12, 4:12] = 1.0
    logits = torch.where(target > 0, LOGIT_LOW, LOGIT_HIGH)
    assert DiceLoss()(logits, target).item() == pytest.approx(1.0, abs=1e-4)


def test_dice_loss_on_empty_mask_is_dominated_by_smoothing():
    """Lát nền hoàn toàn: Dice loss **không** về 0, mà do hằng số làm trơn quyết định.

    Với `smooth = 1e-6`, ngay cả khi mô hình dự đoán gần như chắc chắn "không có
    tổn thương" thì tổng xác suất tích luỹ trên toàn ảnh vẫn cùng cỡ với hằng số
    đó, nên loss ra một giá trị khác 0 và phụ thuộc vào kích thước ảnh:

        dice = smooth / (Σp + smooth)

    Đây là hành vi của code gốc, giữ nguyên chứ không "sửa". Evaluator hiện tại
    tính cả lát TN (pred=0, gt=0) và cho Dice metric = smooth/smooth = 1.0 —
    xem `ihc/engine/evaluator.py`.
    """
    n_pixels = 16 * 16
    target = torch.zeros(2, 1, 16, 16)
    loss = DiceLoss()(torch.full((2, 1, 16, 16), LOGIT_LOW), target)

    prob_sum = n_pixels * torch.sigmoid(torch.tensor(LOGIT_LOW))
    expected = 1 - 1e-6 / (prob_sum + 1e-6)
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-4)
    assert 0.0 < loss.item() < 1.0


def test_bce_dice_is_sum_of_parts():
    logits, target = torch.randn(2, 1, 8, 8), (torch.rand(2, 1, 8, 8) > 0.5).float()
    combined = BCEDiceLoss()(logits, target)
    expected = torch.nn.BCEWithLogitsLoss()(logits, target) + DiceLoss()(logits, target)
    torch.testing.assert_close(combined, expected)


@pytest.mark.parametrize("name", ["dice", "bce_dice", "focal_dice"])
def test_segmentation_losses_are_finite_and_differentiable(name):
    loss_fn = build_segmentation_loss(name)
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss = loss_fn(logits, (torch.rand(2, 1, 16, 16) > 0.5).float())
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_unknown_segmentation_loss_rejected():
    with pytest.raises(ValueError, match="loss.segmentation"):
        build_segmentation_loss("tversky")


# ── Classification ───────────────────────────────────────────────────────
def test_class_weights_match_old_hardcoded_values():
    """`neg/pos` chặn ở 10."""
    weights = class_weights(torch.tensor(BHSD_POS_COUNT), torch.tensor(BHSD_NEG_COUNT))
    expected = torch.clamp(
        torch.tensor(BHSD_NEG_COUNT) / (torch.tensor(BHSD_POS_COUNT) + 1e-6), max=10.0
    )
    torch.testing.assert_close(weights, expected)
    assert weights[0].item() == pytest.approx(10.0)  # EDH: 1051/63 ≈ 16.7 -> bị chặn


def test_class_weights_without_clamp():
    weights = class_weights(
        torch.tensor(BHSD_POS_COUNT), torch.tensor(BHSD_NEG_COUNT), clamp_max=None
    )
    assert weights[0].item() == pytest.approx(1051 / 63, rel=1e-4)


def test_bhsd_counts_are_consistent_with_paper_table1():
    """Mỗi lớp: pos + neg = 1114 = số lát dương trong Bảng 1."""
    for pos, neg in zip(BHSD_POS_COUNT, BHSD_NEG_COUNT):
        assert pos + neg == 1114


def test_count_labels_from_dataloader():
    batches = [
        {"label_classification": torch.tensor([[1.0, 0, 0, 0, 0], [1.0, 1, 0, 0, 0]])},
        {"label_classification": torch.tensor([[0.0, 1, 0, 0, 0]])},
    ]
    pos, neg = count_labels(batches, num_classes=5)
    torch.testing.assert_close(pos, torch.tensor([2.0, 2.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(neg, torch.tensor([1.0, 1.0, 3.0, 3.0, 3.0]))


def test_focal_loss_downweights_easy_examples():
    """Mẫu đã đoán đúng chắc chắn phải đóng góp ít hơn nhiều so với BCE thường."""
    alpha = torch.ones(5)
    focal = ClassBalancedFocalLoss(alpha, gamma=2.0)
    targets = torch.ones(1, 5)

    easy = focal(torch.full((1, 5), 5.0), targets)
    hard = focal(torch.full((1, 5), 0.0), targets)
    assert easy < hard / 50


def test_focal_loss_gamma_zero_reduces_to_weighted_bce():
    alpha = torch.ones(5)
    logits, targets = torch.randn(4, 5), (torch.rand(4, 5) > 0.5).float()
    focal = ClassBalancedFocalLoss(alpha, gamma=0.0)(logits, targets)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    torch.testing.assert_close(focal, bce)


def test_focal_loss_is_numerically_stable_at_extreme_logits():
    focal = ClassBalancedFocalLoss(torch.ones(5), gamma=2.0)
    for value in (-100.0, 100.0):
        loss = focal(torch.full((2, 5), value), torch.ones(2, 5))
        assert torch.isfinite(loss), f"loss không hữu hạn tại logit={value}"


def test_bce_pos_weight_matches_torch():
    weights = class_weights(torch.tensor(BHSD_POS_COUNT), torch.tensor(BHSD_NEG_COUNT))
    logits, targets = torch.randn(4, 5), (torch.rand(4, 5) > 0.5).float()
    torch.testing.assert_close(
        BCEWithPosWeight(weights)(logits, targets),
        torch.nn.BCEWithLogitsLoss(pos_weight=weights)(logits, targets),
    )


# ── Cân bằng nhiệm vụ ────────────────────────────────────────────────────
def test_fixed_weighting_matches_old_formula():
    seg, cls = torch.tensor(0.4), torch.tensor(0.9)
    total = FixedWeighting(alpha=0.7)(seg, cls)
    assert total.item() == pytest.approx(0.7 * 0.4 + 0.3 * 0.9)


def test_fixed_weighting_without_classification():
    seg = torch.tensor(0.4)
    assert FixedWeighting(0.7)(seg, None).item() == pytest.approx(0.4)


def test_fixed_weighting_rejects_alpha_outside_range():
    with pytest.raises(ValueError, match="phải trong"):
        FixedWeighting(alpha=1.5)


def test_uncertainty_weighting_matches_paper_formula():
    """Công thức (8): 1/(2·e^ŝ)·L + ŝ cho từng nhiệm vụ."""
    w = UncertaintyWeighting()
    with torch.no_grad():
        w.log_var_seg.fill_(0.5)
        w.log_var_cls.fill_(-0.3)
    seg, cls = torch.tensor(0.4), torch.tensor(0.9)

    expected = (
        0.5 * torch.exp(torch.tensor(-0.5)) * 0.4 + 0.5
        + 0.5 * torch.exp(torch.tensor(0.3)) * 0.9 - 0.3
    )
    assert w(seg, cls).item() == pytest.approx(expected.item(), rel=1e-5)


def test_uncertainty_weighting_parameters_are_learnable():
    w = UncertaintyWeighting()
    assert [p.requires_grad for p in w.parameters()] == [True, True]
    w(torch.tensor(0.4), torch.tensor(0.9)).backward()
    assert w.log_var_seg.grad is not None and w.log_var_cls.grad is not None


def test_uncertainty_weighting_downweights_noisier_task():
    """Nhiệm vụ có loss lớn hơn phải bị kéo trọng số xuống sau vài bước học."""
    w = UncertaintyWeighting()
    opt = torch.optim.SGD(w.parameters(), lr=0.5)
    for _ in range(200):
        opt.zero_grad()
        w(torch.tensor(0.05), torch.tensor(5.0)).backward()
        opt.step()

    weight_seg, weight_cls = w.weights
    assert weight_seg > weight_cls


# ── Consistency ──────────────────────────────────────────────────────────
def test_masked_bce_is_zero_when_teacher_is_never_confident():
    """Teacher ở đúng 0.5 -> không điểm ảnh nào vượt ngưỡng -> loss = 0."""
    loss_fn = MaskedBCEConsistency(tau=0.8)
    loss, coverage = loss_fn(torch.randn(2, 1, 8, 8), torch.zeros(2, 1, 8, 8))
    assert loss.item() == 0.0 and coverage == 0.0


def test_masked_bce_is_zero_when_student_agrees_with_confident_teacher():
    loss_fn = MaskedBCEConsistency(tau=0.8)
    teacher = torch.full((2, 1, 8, 8), LOGIT_HIGH)
    loss, coverage = loss_fn(torch.full((2, 1, 8, 8), LOGIT_HIGH), teacher)
    assert coverage == 1.0
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_masked_bce_only_counts_confident_pixels():
    """Chỉ nửa ảnh có teacher chắc chắn; nửa lưỡng lự không được tính."""
    teacher = torch.zeros(1, 1, 4, 4)
    teacher[:, :, :2, :] = LOGIT_HIGH  # nửa trên chắc chắn dương
    student = torch.zeros(1, 1, 4, 4)  # student đoán 0.5 ở mọi nơi

    loss, coverage = MaskedBCEConsistency(tau=0.8)(student, teacher)
    assert coverage == pytest.approx(0.5)
    # BCE(logit=0, target=1) = ln 2, tính trung bình chỉ trên 8 điểm được giữ
    assert loss.item() == pytest.approx(0.6931, abs=1e-3)


def test_masked_bce_gradient_flows_to_student_only():
    student = torch.randn(2, 1, 8, 8, requires_grad=True)
    teacher = torch.full((2, 1, 8, 8), LOGIT_HIGH, requires_grad=True)
    loss, _ = MaskedBCEConsistency(tau=0.8)(student, teacher)
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None or teacher.grad.abs().sum() == 0


def test_masked_bce_rejects_invalid_tau():
    with pytest.raises(ValueError, match="fixmatch_tau"):
        MaskedBCEConsistency(tau=0.4)


def test_mse_consistency_is_zero_when_views_agree():
    logits = torch.randn(2, 1, 8, 8)
    loss, coverage = MSEConsistency()(logits, logits)
    assert loss.item() == pytest.approx(0.0) and coverage == 1.0


# ── Ramp-up ──────────────────────────────────────────────────────────────
def test_rampup_rises_linearly_by_step_not_epoch():
    steps, epochs, lam = 10, 5, 1.0
    assert rampup_weight(0, steps, epochs, lam) == 0.0
    assert rampup_weight(25, steps, epochs, lam) == pytest.approx(0.5)
    assert rampup_weight(50, steps, epochs, lam) == pytest.approx(1.0)
    assert rampup_weight(999, steps, epochs, lam) == pytest.approx(1.0)  # bị chặn trên


def test_rampup_disabled_returns_full_weight():
    assert rampup_weight(0, 10, 0, 5.0) == 5.0


# ── build_criteria ───────────────────────────────────────────────────────
def test_build_criteria_defaults_reproduce_old_behaviour():
    criteria = build_criteria(Config())
    assert isinstance(criteria.segmentation, BCEDiceLoss)
    assert isinstance(criteria.classification, BCEWithPosWeight)
    assert isinstance(criteria.weighting, FixedWeighting)
    assert criteria.weighting.alpha == 0.7
    assert criteria.consistency is None       # engine mặc định là supervised
    assert criteria.trainable_parameters() == []


def test_build_criteria_uncertainty_exposes_trainable_parameters():
    cfg = Config()
    cfg.loss.weighting.type = "uncertainty"
    criteria = build_criteria(cfg)
    assert len(criteria.trainable_parameters()) == 2


def test_build_criteria_supervised_combines_both_tasks():
    criteria = build_criteria(Config())
    total, loss_seg, loss_cls = criteria.supervised(
        torch.randn(2, 1, 16, 16), (torch.rand(2, 1, 16, 16) > 0.5).float(),
        torch.randn(2, 5), (torch.rand(2, 5) > 0.5).float(),
    )
    assert loss_cls is not None
    torch.testing.assert_close(total, 0.7 * loss_seg + 0.3 * loss_cls)


def test_build_criteria_segmentation_only():
    cfg = Config()
    cfg.model.cls_head, cfg.loss.classification = "none", "none"
    criteria = build_criteria(cfg)
    total, loss_seg, loss_cls = criteria.supervised(
        torch.randn(2, 1, 16, 16), (torch.rand(2, 1, 16, 16) > 0.5).float(), None, None
    )
    assert loss_cls is None
    torch.testing.assert_close(total, loss_seg)


# ── Mask giả ─────────────────────────────────────────────────────────────
def _pseudo_batch():
    torch.manual_seed(0)
    probs = torch.zeros(3, 1, 8, 8)
    probs[0, :, 2:5, 2:5], probs[0, :, 5, 2:5], probs[2, :, 1:4, 1:4] = 0.8, 0.3, 0.7
    return torch.randn(3, 1, 8, 8, requires_grad=True), probs


def test_pseudo_mask_loss_is_soft_bce_plus_dice_on_the_thresholded_mask():
    logits, probs = _pseudo_batch()
    loss = PseudoMaskLoss(empty_smooth=100.0)(logits, probs, torch.ones(3))
    expected = F.binary_cross_entropy_with_logits(logits, probs) + DiceLoss(empty_smooth=100.0)(
        logits, (probs > 0.5).float()
    )
    torch.testing.assert_close(loss, expected)


def test_pseudo_mask_loss_ignores_slices_without_a_mask():
    logits, probs = _pseudo_batch()
    criterion = PseudoMaskLoss(empty_smooth=100.0)
    loss = criterion(logits, probs, torch.tensor([1.0, 0.0, 1.0]))
    torch.testing.assert_close(loss, criterion(logits[[0, 2]], probs[[0, 2]], torch.ones(2)) * 2 / 3)

    loss.backward()
    assert logits.grad[1].abs().sum() == 0 < logits.grad[0].abs().sum()


def test_pseudo_mask_loss_is_zero_when_no_slice_has_a_mask():
    logits, probs = _pseudo_batch()
    loss = PseudoMaskLoss()(logits, probs, torch.zeros(3))
    loss.backward()
    assert loss.item() == 0 and logits.grad.abs().sum() == 0


def test_slice_labeled_loss_weights_mask_and_type_like_the_supervised_loss():
    cfg = Config()
    cfg.experiment.engine = "slice_labels"
    cfg.loss.weighting.alpha = 0.4
    criteria = build_criteria(cfg)
    logits, probs = _pseudo_batch()
    cls_logits = torch.randn(3, 5)
    labels = torch.tensor([[1.0, 0, 0, 0, 0], [0, -1.0, -1.0, 0, 0], [0, 0, 0, 0, 1.0]])

    total, loss_seg, loss_cls = criteria.slice_labeled(
        logits, probs, torch.tensor([1.0, 0.0, 1.0]), cls_logits, labels
    )
    torch.testing.assert_close(loss_seg, criteria.pseudo_mask(logits, probs, torch.tensor([1.0, 0.0, 1.0])))
    torch.testing.assert_close(loss_cls, criteria.classification(cls_logits, labels))
    torch.testing.assert_close(total, 0.4 * loss_seg + 0.6 * loss_cls)


def test_pseudo_mask_loss_is_built_for_the_slice_label_engine_only():
    assert build_criteria(Config()).pseudo_mask is None
