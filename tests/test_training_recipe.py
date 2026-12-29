"""Công thức huấn luyện của ``model_lesion_guided_seg_focus.yaml``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ihc.config import Config, load_config
from ihc.data.bhsd import BHSDLabeledDataset
from ihc.engine.checkpoint import CheckpointManager
from ihc.engine.context import build_optimizer
from ihc.engine.evaluator import evaluate
from ihc.engine.runner import run
from ihc.losses.builders import build_criteria
from ihc.losses.classification import BCEWithPosWeight
from ihc.losses.segmentation import DiceLoss, build_segmentation_loss
from ihc.metrics import overall_score
from ihc.models.multitask import ModelOutput, MultiTaskSegModel
from ihc.utils.scheduler import build_scheduler

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "model_lesion_guided_seg_focus.yaml"


def _config(**changes):
    cfg = Config()
    for dotted, value in changes.items():
        *parents, name = dotted.split("__")
        node = cfg
        for parent in parents:
            node = getattr(node, parent)
        setattr(node, name, value)
    return cfg


# ── Loss ─────────────────────────────────────────────────────────────────
def _batch():
    torch.manual_seed(0)
    target = torch.zeros(2, 1, 64, 64)
    target[0, 0, 10:20, 10:20] = 1.0
    return torch.randn(2, 1, 64, 64), target


def test_bce_tversky_value():
    logits, target = _batch()
    p, y = torch.sigmoid(logits[0]), target[0]
    tp, fp, fn = (p * y).sum(), (p * (1 - y)).sum(), ((1 - p) * y).sum()
    area = torch.sigmoid(logits[1]).sum()
    lesion, empty = 1 - tp / (tp + 0.3 * fp + 0.7 * fn), area / (area + 100.0)
    expected = F.binary_cross_entropy_with_logits(logits, target) + (lesion + empty) / 2
    loss = build_segmentation_loss("bce_tversky", tversky_alpha=0.3, tversky_beta=0.7, dice_empty_smooth=100.0)
    torch.testing.assert_close(loss(logits, target), expected)


def test_dice_empty_smooth_only_touches_empty_slices():
    logits, target = _batch()
    assert torch.equal(DiceLoss(empty_smooth=100.0)(logits[:1], target[:1]), DiceLoss()(logits[:1], target[:1]))
    area = torch.sigmoid(logits[1]).sum()
    torch.testing.assert_close(DiceLoss(empty_smooth=100.0)(logits[1:], target[1:]), area / (area + 100.0))


def test_unknown_labels_give_no_gradient():
    logits = torch.zeros(1, 3, requires_grad=True)
    loss = BCEWithPosWeight(torch.ones(3))(logits, torch.tensor([[1.0, -1.0, 0.0]]))
    loss.backward()
    assert loss.item() == pytest.approx(2 * np.log(2) / 3)
    assert logits.grad[0].tolist() == pytest.approx([-1 / 6, 0.0, 1 / 6])


# ── Mô hình ──────────────────────────────────────────────────────────────
def _net(**kwargs):
    return MultiTaskSegModel(encoder="tu-resnet18", encoder_weights=None, cls_head="lesion_guided", **kwargs)


def _drop_rates(model):
    return [m.drop_prob for m in model.modules() if type(m).__name__ == "DropPath"]


def test_encoder_drop_path():
    plain, dropped = _net(), _net(encoder_drop_path=0.2)
    assert _drop_rates(plain) == []
    assert _drop_rates(dropped) == pytest.approx([0.2 * i / 7 for i in range(1, 8)])
    assert list(plain.state_dict()) == list(dropped.state_dict())


@pytest.mark.parametrize("detach", [False, True])
def test_detach_attention(detach):
    model = _net(lesion_guided_norm="layernorm", lesion_guided_detach_attention=detach)
    model(torch.randn(2, 2, 64, 64)).cls.sum().backward()
    grads = [p.grad for p in model.seg_model.segmentation_head.parameters()]
    assert all(g is None for g in grads) if detach else any(g.abs().sum() > 0 for g in grads)


# ── Optimizer, lịch học suất ─────────────────────────────────────────────
def test_no_decay_norm_bias():
    cfg = _config(optim__name="adamw", optim__weight_decay=0.05, optim__no_decay_norm_bias=True)
    model = nn.Sequential(nn.Conv2d(2, 4, 3), nn.BatchNorm2d(4), nn.Conv2d(4, 1, 1))
    optimizer = build_optimizer(cfg, model, build_criteria(cfg))
    decay = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    assert len(decay) == len(list(model.parameters()))
    for name, p in model.named_parameters():
        assert decay[id(p)] == (0.05 if name in ("0.weight", "2.weight") else 0.0), name


def _lrs(first):
    cfg = _config(optim__scheduler__warmup_epochs=4, optim__scheduler__warmup_first_epoch=first)
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    schedule, used = build_scheduler(optimizer, cfg.optim.scheduler, 1.0, 10), []
    for _ in range(10):
        used.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    return used


def test_warmup_first_epoch():
    assert _lrs(True)[:5] == pytest.approx([0.125, 0.375, 0.625, 0.875, 1.0])
    assert _lrs(False)[:5] == pytest.approx([1.0, 0.25, 0.5, 0.75, 1.0])
    assert _lrs(True)[5:] == pytest.approx(_lrs(False)[5:])


@pytest.mark.parametrize("split_decay", [False, True])
def test_encoder_lr_scale(split_decay):
    cfg = _config(optim__name="adamw", optim__weight_decay=0.05, optim__encoder_lr_scale=0.2,
                  optim__no_decay_norm_bias=split_decay, optim__scheduler__warmup_epochs=4,
                  optim__scheduler__warmup_first_epoch=True, optim__scheduler__eta_min=0.0)
    model = _net()
    optimizer = build_optimizer(cfg, model, build_criteria(cfg))
    schedule = build_scheduler(optimizer, cfg.optim.scheduler, cfg.optim.lr, 10)
    encoder = {id(p) for p in model.seg_model.encoder.parameters()}
    main = []
    for _ in range(10):
        rate = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
        assert len(rate) == len(list(model.parameters()))
        slow, rest = {rate[i] for i in encoder}, {v for i, v in rate.items() if i not in encoder}
        assert len(slow) == len(rest) == 1
        main.append(rest.pop())
        assert slow.pop() == pytest.approx(0.2 * main[-1])
        assert schedule.get_last_lr()[0] == main[-1]
        optimizer.step()
        schedule.step()
    assert main[:5] == pytest.approx([cfg.optim.lr * f for f in (0.125, 0.375, 0.625, 0.875, 1.0)])
    decay = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    assert all(decay[id(p)] == (0.0 if split_decay and p.ndim <= 1 else 0.05) for p in model.parameters())


# ── Lát nền ──────────────────────────────────────────────────────────────
def _dataset(root, **kwargs):
    return BHSDLabeledDataset(str(root / "train2D/ct_2d"), str(root / "train2D/mask_2d"), ["brain"],
                              img_size=64, **kwargs)


def test_background_resampling(fake_bhsd):
    ds = _dataset(fake_bhsd, bg_resample_seed=7)
    lesion = {n for n in ds.image_list if np.load(f"{ds.mask_dir}/{n}").any()}
    seen, lists = set(), []
    for epoch in range(1, 11):
        ds.resample_background(epoch)
        assert lesion <= set(ds.image_list) and len(ds) == 30 and ds.image_list == ds.mask_list
        seen |= set(ds.image_list) - lesion
        lists.append(list(ds.image_list))
    assert len(lesion) == 20 and len(seen) == 16
    other = _dataset(fake_bhsd, bg_resample_seed=7)
    other.resample_background(5)
    assert other.image_list == lists[4] != lists[5]


# ── Đánh giá, chọn checkpoint ────────────────────────────────────────────
def test_f1_is_zeroed_where_the_predicted_mask_is_empty():
    class Model(nn.Module):
        def forward(self, x):
            seg = torch.full((2, 1, 8, 8), -5.0)
            seg[0] = 5.0
            return ModelOutput(seg=seg, cls=torch.full((2, 5), 5.0), aux=[])

    batch = {"image": torch.zeros(2, 2, 8, 8), "mask": torch.ones(2, 1, 8, 8),
             "label_classification": torch.ones(2, 5)}
    metrics = evaluate(Model(), [batch], torch.device("cpu"), build_criteria(Config()))
    assert metrics["f1_macro"] == pytest.approx(2 / 3)
    assert metrics["f1_macro_ungated"] == pytest.approx(1.0)
    assert metrics["overall"] == pytest.approx(overall_score(metrics["dice"], metrics["iou"], 2 / 3))


def test_select_f1_weight(tmp_path):
    def epoch(dice, iou, f1):
        return {"dice": dice, "iou": iou, "f1_macro": f1, "auc_macro": 0.8, "overall": overall_score(dice, iou, f1)}

    first, second = epoch(0.7733, 0.7345, 0.5981), epoch(0.7563, 0.7164, 0.6117)
    for weight, chosen in ((0.5, 1), (0.7, 2)):
        manager = CheckpointManager(str(tmp_path), patience=5, save_every=0, f1_weight=weight)
        manager.update(1, first, {})
        manager.update(2, second, {})
        saved = torch.load(tmp_path / "best_model_overall.pth", weights_only=False)
        assert saved["epoch"] == chosen
        assert saved["overall"] == (first, second)[chosen - 1]["overall"]


@pytest.mark.parametrize(("changes", "match"), [
    ({"model__encoder_drop_path": 1.0}, "encoder_drop_path"),
    ({"model__encoder_drop_path": 0.2, "model__encoder": "resnet50"}, "encoder_drop_path"),
    ({"loss__dice_empty_smooth": 0.0}, "dice_empty_smooth"),
    ({"loss__dice_empty_smooth": 100.0, "loss__segmentation": "focal_dice"}, "dice_empty_smooth"),
    ({"train__select_f1_weight": 1.1}, "select_f1_weight"),
    ({"optim__encoder_lr_scale": 0.0}, "encoder_lr_scale"),
])
def test_invalid_config_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        _config(**changes).validate()


# ── Chạy trọn vòng ───────────────────────────────────────────────────────
@pytest.fixture
def volumes(tmp_path):
    rng = np.random.default_rng(0)
    for folder in ("ct", "mask"):
        (tmp_path / folder).mkdir()
    for volume in range(4):
        for z in range(4):
            hu, mask = np.full((64, 64), -1000, np.int16), np.zeros((64, 64), np.uint8)
            hu[8:56, 10:54] = rng.integers(20, 45, (48, 44))
            if z:
                mask[20:34, 14:30], hu[20:34, 14:30] = volume + 1, 70
            np.save(tmp_path / "ct" / f"V{volume}_{z:03d}.npy", hu)
            np.save(tmp_path / "mask" / f"V{volume}_{z:03d}_seg.npy", mask)
    return tmp_path


def _overrides(root):
    return [f"data.root={root}", "data.train_images=ct", "data.val_images=ct", "data.train_masks=mask",
            "data.val_masks=mask", "data.img_size=64", "data.num_workers=0", "model.encoder_weights=null",
            "train.batch_size=4", "train.mini_batch=8", "train.val_batch_size=8",
            f"experiment.output_dir={root / 'run'}"]


@pytest.mark.parametrize("config", [CONFIG, CONFIG.with_name("model_lesion_guided_cls_focus.yaml")], ids=lambda p: p.stem)
def test_recipe_trains_and_resumes(volumes, config):
    base = _overrides(volumes)
    metrics = run(load_config(config, [*base, "train.epochs=1"]), device="cpu")
    assert np.isfinite([metrics["dice"], metrics["f1_macro"], metrics["val_loss"]]).all()
    last = torch.load(volumes / "run/last.pth", weights_only=False)
    assert {g["weight_decay"] for g in last["optimizer_state_dict"]["param_groups"]} == {0.05, 0.0}
    run(load_config(config, [*base, "train.epochs=2", f"model.resume={volumes / 'run/last.pth'}"]), device="cpu")
    assert "Chạy tiếp từ epoch 2" in (volumes / "run/train.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("engine", ["supervised", "meanteacher", "self_training"])
def test_every_engine_resamples_background_each_epoch(volumes, monkeypatch, engine):
    epochs = []
    original = BHSDLabeledDataset.resample_background
    monkeypatch.setattr(BHSDLabeledDataset, "resample_background",
                        lambda self, epoch: (epochs.append(epoch), original(self, epoch))[1])
    pseudo = volumes / "pseudo"
    (pseudo / "mask_2d").mkdir(parents=True)
    names = sorted(p.name for p in (volumes / "ct").iterdir())[:4]
    for name in names:
        np.save(pseudo / "mask_2d" / f"{name[:-4]}_seg.npy", np.ones((64, 64), np.uint8))
    (pseudo / "meta.json").write_text(json.dumps({n: {"type": "positive", "cls_prob": [0.9] * 5} for n in names}))
    run(load_config(CONFIG, [
        *_overrides(volumes), "train.epochs=2", f"experiment.engine={engine}", "model.encoder=resnet50",
        "model.encoder_drop_path=0", f"data.unlabeled_images={volumes / 'ct'}", f"ssl.pseudo_label_dir={pseudo}",
    ]), device="cpu")
    assert [e for e in epochs if e] == [1, 2]
