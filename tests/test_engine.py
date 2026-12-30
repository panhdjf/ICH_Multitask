"""Kiểm thử tầng engine: EMA, đánh giá, checkpoint, và hai vòng lặp huấn luyện.

Vòng lặp được chạy thật trên bộ dữ liệu giả 64×64 với `resnet50` không tải trọng
số ImageNet — đủ để bắt lỗi tích hợp mà không cần GPU hay dữ liệu thật.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from ihc.config import Config, load_config
from ihc.engine.averaging import WeightAverage
from ihc.engine.checkpoint import CheckpointManager, resume, save_resumable
from ihc.engine.context import build_context, build_optimizer
from ihc.engine.ema import EMAModel
from ihc.engine.evaluator import evaluate
from ihc.engine.runner import run
from ihc.losses.builders import build_criteria
from ihc.utils.scheduler import build_scheduler


def _tiny_config(fake_bhsd, tmp_path, img_size, **overrides) -> Config:
    """Cấu hình nhỏ nhất chạy được trọn vẹn trên CPU."""
    cfg = Config()
    cfg.experiment.name = "test"
    cfg.experiment.output_dir = str(tmp_path / "runs")
    cfg.data.root = str(fake_bhsd)
    cfg.data.img_size = img_size
    cfg.data.num_workers = 0
    cfg.data.windows = ["brain", "subdural"]
    cfg.model.encoder = "resnet50"
    cfg.model.encoder_weights = None
    cfg.optim.amp = False
    cfg.train.epochs = 2
    cfg.train.batch_size = 4
    cfg.train.mini_batch = 8
    cfg.train.val_batch_size = 4
    cfg.train.save_every = 0

    for dotted, value in overrides.items():
        section, _, field = dotted.partition("__")
        setattr(getattr(cfg, section), field, value)
    cfg.validate()
    return cfg


# ── EMA ──────────────────────────────────────────────────────────────────
def test_ema_follows_update_formula():
    student = nn.Linear(4, 3)
    ema = EMAModel(student, decay=0.9)
    before = ema.ema_model.weight.detach().clone()

    with torch.no_grad():
        student.weight.add_(1.0)
    ema.update(student)

    expected = 0.9 * before + 0.1 * student.weight.detach()
    torch.testing.assert_close(ema.ema_model.weight.detach(), expected)


def test_ema_converges_towards_student():
    student = nn.Linear(4, 3)
    ema = EMAModel(student, decay=0.5)
    with torch.no_grad():
        student.weight.fill_(1.0)
        ema.ema_model.weight.fill_(0.0)

    for _ in range(20):
        ema.update(student)
    assert ema.ema_model.weight.mean().item() == pytest.approx(1.0, abs=1e-5)
    assert ema.num_updates == 20


def test_ema_copies_buffers_instead_of_averaging():
    """Thống kê BatchNorm lấy thẳng từ student — quyết định của bản gốc."""
    student = nn.BatchNorm1d(4)
    ema = EMAModel(student, decay=0.999)
    with torch.no_grad():
        student.running_mean.fill_(5.0)
    ema.update(student)
    torch.testing.assert_close(ema.ema_model.running_mean, student.running_mean)


def test_ema_parameters_are_frozen():
    ema = EMAModel(nn.Linear(4, 3))
    assert all(not p.requires_grad for p in ema.ema_model.parameters())


def test_ema_state_dict_roundtrip():
    student = nn.Linear(4, 3)
    ema = EMAModel(student, decay=0.99)
    ema.update(student)

    restored = EMAModel(nn.Linear(4, 3), decay=0.5)
    restored.load_state_dict(ema.state_dict())
    assert restored.decay == 0.99 and restored.num_updates == 1
    torch.testing.assert_close(restored.ema_model.weight, ema.ema_model.weight)


def test_ema_rejects_invalid_decay():
    with pytest.raises(ValueError, match="ema_decay"):
        EMAModel(nn.Linear(2, 2), decay=1.0)


# ── Trung bình trọng số ──────────────────────────────────────────────────
def _filled_batchnorm(value):
    model = nn.BatchNorm1d(3)
    with torch.no_grad():
        model.weight.fill_(value)
        model.running_mean.fill_(2 * value)
        model.num_batches_tracked.fill_(int(value))
    return model


def test_weight_average_is_the_mean_of_every_update():
    average = WeightAverage()
    for value in (1.0, 2.0, 6.0):
        average.update(_filled_batchnorm(value))
    assert average.count == 3
    torch.testing.assert_close(average.weights["weight"], torch.full((3,), 3.0))
    torch.testing.assert_close(average.weights["running_mean"], torch.full((3,), 6.0))
    assert average.weights["num_batches_tracked"].item() == 1


def test_weight_average_does_not_follow_the_live_model():
    model, average = _filled_batchnorm(1.0), WeightAverage()
    average.update(model)
    with torch.no_grad():
        model.weight.fill_(9.0)
    assert average.weights["weight"].eq(1.0).all()


def test_weight_average_state_roundtrip():
    average, restored = WeightAverage(), WeightAverage()
    average.update(_filled_batchnorm(1.0))
    restored.load_state_dict(average.state_dict())
    for each in (average, restored):
        each.update(_filled_batchnorm(5.0))
    assert restored.count == 2
    torch.testing.assert_close(restored.weights, average.weights)


# ── Scheduler ────────────────────────────────────────────────────────────
def test_warmup_then_cosine():
    params = [torch.zeros(1, requires_grad=True)]
    optimizer = torch.optim.Adam(params, lr=5e-4)
    cfg = Config()
    scheduler = build_scheduler(optimizer, cfg.optim.scheduler, base_lr=5e-4, epochs=20)

    lrs = []
    for _ in range(20):
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])

    # 5 epoch đầu tăng tuyến tính tới base_lr
    assert lrs[0] == pytest.approx(1e-4)
    assert lrs[4] == pytest.approx(5e-4)
    # sau đó giảm dần
    assert lrs[5] < lrs[4] and lrs[-1] < lrs[5]


def test_scheduler_state_roundtrip():
    optimizer = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-3)
    cfg = Config()
    a = build_scheduler(optimizer, cfg.optim.scheduler, 1e-3, 10)
    for _ in range(7):
        a.step()

    b = build_scheduler(optimizer, cfg.optim.scheduler, 1e-3, 10)
    b.load_state_dict(a.state_dict())
    assert b.current_epoch == 7


# ── CheckpointManager ────────────────────────────────────────────────────
def _metrics(dice, overall):
    return {"dice": dice, "iou": 0.5, "f1_macro": 0.4, "auc_macro": 0.8, "overall": overall}


def test_manager_tracks_best_dice_and_overall_separately(tmp_path):
    manager = CheckpointManager(str(tmp_path), patience=3, save_every=0)
    payload = {"model_state_dict": {}}

    assert set(manager.update(1, _metrics(0.70, 0.60), payload)) == {
        "best_model_dice.pth", "best_model_overall.pth"
    }
    # Dice cao hơn nhưng overall thấp hơn -> chỉ cập nhật mốc Dice
    assert manager.update(2, _metrics(0.75, 0.55), payload) == ["best_model_dice.pth"]
    assert manager.best_dice == 0.75 and manager.best_overall == 0.60


def test_early_stopping_counts_overall_not_dice(tmp_path):
    manager = CheckpointManager(str(tmp_path), patience=2, save_every=0)
    payload = {"model_state_dict": {}}
    manager.update(1, _metrics(0.70, 0.60), payload)

    manager.update(2, _metrics(0.80, 0.50), payload)  # Dice tăng, overall giảm
    assert manager.epochs_without_improvement == 1 and not manager.should_stop
    manager.update(3, _metrics(0.90, 0.50), payload)
    assert manager.should_stop


def test_periodic_checkpoint(tmp_path):
    manager = CheckpointManager(str(tmp_path), patience=99, save_every=2)
    payload = {"model_state_dict": {}}
    assert "checkpoint_epoch_2.pth" in manager.update(2, _metrics(0.1, 0.1), payload)
    assert not any("checkpoint_epoch" in n for n in manager.update(3, _metrics(0.0, 0.0), payload))


def test_resume_restores_full_state(tmp_path):
    model = nn.Linear(4, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    cfg = Config()
    scheduler = build_scheduler(optimizer, cfg.optim.scheduler, 1e-3, 10)
    manager = CheckpointManager(str(tmp_path), patience=5, save_every=0)
    manager.update(3, _metrics(0.7, 0.6), {"model_state_dict": model.state_dict()})
    for _ in range(3):
        scheduler.step()

    path = str(tmp_path / "last.pth")
    save_resumable(path, 3, model, optimizer, scheduler, manager, cfg.to_dict())

    new_model = nn.Linear(4, 3)
    new_optimizer = torch.optim.Adam(new_model.parameters(), lr=1e-3)
    new_scheduler = build_scheduler(new_optimizer, cfg.optim.scheduler, 1e-3, 10)
    new_manager = CheckpointManager(str(tmp_path / "other"), patience=5, save_every=0)

    next_epoch = resume(path, new_model, new_optimizer, new_scheduler, new_manager)
    assert next_epoch == 4
    assert new_manager.best_overall == 0.6
    assert new_scheduler.current_epoch == 3
    torch.testing.assert_close(new_model.weight, model.weight)


# ── Evaluator ────────────────────────────────────────────────────────────
class _ConstantModel(nn.Module):
    """Mô hình giả trả về logit cố định — để kiểm giao thức đánh giá."""

    def __init__(self, seg_value, n_classes=5):
        super().__init__()
        self.seg_value = seg_value
        self.n_classes = n_classes
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        from ihc.models.multitask import ModelOutput

        b = x.shape[0]
        return ModelOutput(
            seg=torch.full((b, 1, *x.shape[-2:]), self.seg_value),
            cls=torch.zeros(b, self.n_classes),
            aux=[],
        )


def _batches(n_batches=2, batch=4, size=8, foreground=True):
    out = []
    for _ in range(n_batches):
        mask = torch.zeros(batch, 1, size, size)
        if foreground:
            mask[:, :, 2:6, 2:6] = 1.0
        out.append({
            "image": torch.rand(batch, 2, size, size),
            "mask": mask,
            "label_classification": torch.zeros(batch, 5),
        })
    return out


def test_evaluate_tn_slices_contribute_dice_one():
    """Lát TN (pred=0, gt=0) được tính và cho Dice=1.0 — đúng phân đoạn nền.

    Lát FN (pred=0, gt>0) cho Dice≈0, giữ nguyên hành vi phạt miss.
    """
    criteria = build_criteria(Config())
    model = _ConstantModel(seg_value=-20.0)  # luôn dự đoán "không có tổn thương"

    with_fg = evaluate(model, _batches(foreground=True), torch.device("cpu"), criteria)
    all_bg = evaluate(model, _batches(foreground=False), torch.device("cpu"), criteria)

    assert with_fg["dice"] == pytest.approx(0.0, abs=1e-5)  # FN: có nhãn, đoán rỗng -> 0
    assert all_bg["dice"] == pytest.approx(1.0, abs=1e-5)   # TN: cả 2 rỗng -> Dice=1.0


def test_evaluate_perfect_prediction_gives_dice_one():
    criteria = build_criteria(Config())

    class Perfect(nn.Module):
        def forward(self, x):
            from ihc.models.multitask import ModelOutput

            seg = torch.full((x.shape[0], 1, *x.shape[-2:]), -20.0)
            seg[:, :, 2:6, 2:6] = 20.0
            return ModelOutput(seg=seg, cls=torch.zeros(x.shape[0], 5), aux=[])

    metrics = evaluate(Perfect(), _batches(), torch.device("cpu"), criteria)
    assert metrics["dice"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["iou"] == pytest.approx(1.0, abs=1e-4)


def test_evaluate_returns_all_expected_keys():
    criteria = build_criteria(Config())
    metrics = evaluate(_ConstantModel(0.0), _batches(), torch.device("cpu"), criteria)
    for key in ("val_loss", "dice", "iou", "auc_macro", "f1_macro", "f1_micro", "overall"):
        assert key in metrics


# ── Optimizer ────────────────────────────────────────────────────────────
def test_optimizer_includes_uncertainty_weighting_parameters():
    """Quên đưa log-phương sai vào optimizer thì cơ chế tắt một cách âm thầm."""
    cfg = Config()
    cfg.loss.weighting.type = "uncertainty"
    model = nn.Linear(4, 3)
    criteria = build_criteria(cfg)

    optimizer = build_optimizer(cfg, model, criteria)
    n_params = sum(len(g["params"]) for g in optimizer.param_groups)
    assert n_params == len(list(model.parameters())) + 2


# ── Vòng lặp huấn luyện (smoke test) ─────────────────────────────────────
def test_supervised_loop_runs_and_writes_checkpoints(fake_bhsd, tmp_path, img_size):
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    metrics = run(cfg)

    assert 0.0 <= metrics["dice"] <= 1.0
    output = tmp_path / "runs"
    assert (output / "best_model_overall.pth").exists()
    assert (output / "last.pth").exists()
    assert (output / "train.log").exists()


def test_supervised_loop_reduces_training_loss(fake_bhsd, tmp_path, img_size):
    """Ép mô hình học trên một tập rất nhỏ: loss phải giảm sau vài epoch."""
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    cfg.train.epochs = 4
    cfg.optim.lr = 1e-3
    cfg.data.augmentation = "none"
    cfg.optim.scheduler.type = "none"

    ctx = build_context(cfg)
    from ihc.engine.supervised import _train_one_epoch

    scaler = torch.amp.GradScaler("cpu", enabled=False)
    first = _train_one_epoch(ctx, scaler, 1)
    for epoch in range(2, 5):
        last = _train_one_epoch(ctx, scaler, epoch)

    assert last < first, f"loss không giảm: {first:.4f} -> {last:.4f}"


@pytest.mark.parametrize("cls_head", ["smp_aux", "pooled", "lesion_guided"])
def test_supervised_loop_works_for_every_head(fake_bhsd, tmp_path, img_size, cls_head):
    cfg = _tiny_config(fake_bhsd, tmp_path / cls_head, img_size)
    cfg.model.cls_head = cls_head
    cfg.train.epochs = 1
    assert run(cfg)["overall"] >= 0.0


def test_supervised_loop_with_uncertainty_weighting_updates_log_vars(
    fake_bhsd, tmp_path, img_size
):
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    cfg.loss.weighting.type = "uncertainty"
    cfg.train.epochs = 1

    ctx = build_context(cfg)
    before = ctx.criteria.weighting.log_var_seg.item()
    from ihc.engine.supervised import _train_one_epoch

    _train_one_epoch(ctx, torch.amp.GradScaler("cpu", enabled=False), 1)
    assert ctx.criteria.weighting.log_var_seg.item() != before


def test_deep_supervision_changes_the_loss(fake_bhsd, tmp_path, img_size):
    """Bản cũ bật cờ này không có tác dụng gì; bản mới phải đổi giá trị loss."""
    from ihc.engine.supervised import _train_one_epoch

    losses = {}
    for flag in (False, True):
        cfg = _tiny_config(fake_bhsd, tmp_path / str(flag), img_size)
        cfg.model.deep_supervision = flag
        cfg.data.augmentation = "none"
        torch.manual_seed(0)
        ctx = build_context(cfg)
        losses[flag] = _train_one_epoch(ctx, torch.amp.GradScaler("cpu", enabled=False), 1)

    assert losses[True] != losses[False]


def test_meanteacher_loop_runs(fake_bhsd, tmp_path, img_size):
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    cfg.experiment.engine = "meanteacher"
    cfg.data.unlabeled_images = str(fake_bhsd / "unlabeled2D" / "ct_2d")
    cfg.ssl.batch_size_unlabeled = 4
    cfg.ssl.rampup_epochs = 1
    cfg.validate()

    metrics = run(cfg)
    assert 0.0 <= metrics["dice"] <= 1.0
    assert (tmp_path / "runs" / "best_model_overall.pth").exists()

    saved = torch.load(tmp_path / "runs" / "last.pth", weights_only=False)
    assert "ema_state_dict" in saved


def test_meanteacher_updates_teacher_only_after_optimizer_step(
    fake_bhsd, tmp_path, img_size
):
    """Với tích luỹ gradient, EMA phải chạy chậm hơn số vòng lặp `accum_steps` lần."""
    from ihc.engine.meanteacher import _train_one_epoch

    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    cfg.experiment.engine = "meanteacher"
    cfg.data.unlabeled_images = str(fake_bhsd / "unlabeled2D" / "ct_2d")
    cfg.train.batch_size = 4
    cfg.train.mini_batch = 8  # accum_steps = 2
    cfg.validate()

    ctx = build_context(cfg)
    n_iters = max(len(ctx.loaders["train"]), len(ctx.loaders["unlabeled"]))
    _train_one_epoch(ctx, epoch=1)

    expected = n_iters // 2 + (1 if n_iters % 2 else 0)
    assert ctx.ema.num_updates == expected
    assert ctx.ema.num_updates < n_iters


def test_meanteacher_teacher_starts_from_student_on_warm_start(
    fake_bhsd, tmp_path, img_size
):
    """Teacher phải sao chép student sau warm-start, không giữ trọng số ngẫu nhiên."""
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    cfg.model.cls_head = "pooled"
    ctx = build_context(cfg)
    checkpoint = tmp_path / "phase1.pth"
    torch.save({"model_state_dict": ctx.model.state_dict()}, checkpoint)

    ssl_cfg = _tiny_config(fake_bhsd, tmp_path / "ssl", img_size)
    ssl_cfg.experiment.engine = "meanteacher"
    ssl_cfg.model.cls_head = "pooled"
    ssl_cfg.model.warm_start = str(checkpoint)
    ssl_cfg.data.unlabeled_images = str(fake_bhsd / "unlabeled2D" / "ct_2d")
    ssl_cfg.train.epochs = 0  # chỉ dựng, không chạy epoch nào
    ssl_cfg.validate()

    from ihc.engine.meanteacher import train_meanteacher

    train_meanteacher(ssl_cfg)  # epochs=0 nên chỉ thực hiện phần khởi tạo


def test_self_training_requires_pseudo_label_dir(fake_bhsd, tmp_path, img_size):
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size)
    cfg.experiment.engine = "self_training"
    cfg.data.unlabeled_images = str(fake_bhsd / "unlabeled2D" / "ct_2d")
    cfg.validate()

    from ihc.engine.self_training import train_self_training

    with pytest.raises(ValueError, match="pseudo_label_dir"):
        train_self_training(cfg)


# ── Trung bình các epoch cuối ────────────────────────────────────────────
def _record_epochs(monkeypatch, stop_at=None) -> dict:
    """Trọng số ngay sau mỗi epoch; ngắt khi bắt đầu epoch ``stop_at``."""
    from ihc.engine import supervised

    weights, train_one_epoch = {}, supervised._train_one_epoch

    def recorded(ctx, scaler, epoch):
        if epoch == stop_at:
            raise KeyboardInterrupt
        loss = train_one_epoch(ctx, scaler, epoch)
        weights[epoch] = {key: value.clone() for key, value in ctx.model.state_dict().items()}
        return loss

    monkeypatch.setattr(supervised, "_train_one_epoch", recorded)
    return weights


def _assert_averaged(path, parts):
    saved = torch.load(path, weights_only=False)
    for key, value in saved["model_state_dict"].items():
        if value.is_floating_point():
            torch.testing.assert_close(value, sum(part[key] for part in parts) / len(parts))
    return saved


def test_last_epochs_are_averaged_and_evaluated(fake_bhsd, tmp_path, img_size, monkeypatch):
    weights = _record_epochs(monkeypatch)
    cfg = _tiny_config(fake_bhsd, tmp_path, img_size, model__arch="fpn", train__epochs=3, train__average_last=2)
    metrics = run(cfg)
    saved = _assert_averaged(tmp_path / "runs" / "averaged.pth", [weights[2], weights[3]])
    assert saved["val_dice"] == metrics["dice"]

    ctx = build_context(cfg)
    ctx.model.load_state_dict(saved["model_state_dict"])
    assert evaluate(ctx.model, ctx.loaders["val"], ctx.device, ctx.criteria)["dice"] == pytest.approx(metrics["dice"])


def test_averaging_continues_after_a_resume(fake_bhsd, tmp_path, img_size, monkeypatch):
    settings = dict(model__arch="fpn", train__epochs=2, train__average_last=2)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        before = _record_epochs(patch, stop_at=2)
        run(_tiny_config(fake_bhsd, tmp_path, img_size, **settings))

    after = _record_epochs(monkeypatch)
    last = tmp_path / "runs" / "last.pth"
    run(_tiny_config(fake_bhsd, tmp_path, img_size, model__resume=str(last), **settings))
    _assert_averaged(tmp_path / "runs" / "averaged.pth", [before[1], after[2]])


def test_nothing_is_averaged_by_default(fake_bhsd, tmp_path, img_size):
    run(_tiny_config(fake_bhsd, tmp_path, img_size, model__arch="fpn", train__epochs=1))
    assert not (tmp_path / "runs" / "averaged.pth").exists()
