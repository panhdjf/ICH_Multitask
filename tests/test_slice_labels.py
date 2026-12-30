"""Pha 2 với nhãn loại máu ở mức lát (engine ``slice_labels``)."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ihc.config import load_config
from ihc.data.bhsd import resample_background
from ihc.data.builders import build_dataloaders
from ihc.data.cutmix import SliceLabelCutMix, kept_types
from ihc.data.preprocessing import unwrap_hu
from ihc.data.slice_labels import BHSDSliceLabeledDataset, read_slice_labels
from ihc.data.windowing import stack_windows
from ihc.engine.context import build_context
from ihc.engine.runner import run
from ihc.engine.views import average_views
from ihc.metrics import CLASS_NAMES
from ihc.models.builders import build_model

CONFIG = Path(__file__).resolve().parents[1] / "configs/phase2_slice_labels_from_seg_focus.yaml"
SIZE = 64
AIR, BRAIN, BLOOD = -1000, 30, 70
# mỗi volume 5 lát: (loại máu theo nhãn, mask giả có khoanh vùng hay không)
SLICES = [((), False), ((), True), ((1,), True), ((1, 2), True), ((3,), False)]
VOLUMES = [f"BHSD_ID_{name}" for name in "ABCDEF"]


def _types(classes) -> np.ndarray:
    return np.isin(np.arange(5), classes).astype(np.float32)


def _write_unlabeled(root):
    """6 volume x 5 lát; đầu và vùng nghi có máu nằm lệch nhau giữa các volume."""
    images, probs = root / "ct_2d", root / "pseudo" / "prob_2d"
    images.mkdir(parents=True), probs.mkdir(parents=True)
    rows, meta = [], {}
    for v, volume in enumerate(VOLUMES):
        for z, (classes, located) in enumerate(SLICES):
            name = f"{volume}_{z:03d}.npy"
            hu, prob = np.full((SIZE, SIZE), AIR, np.int16), np.zeros((SIZE, SIZE), np.uint8)
            hu[6 + v:54 + v, 8:56] = BRAIN + v
            if located:
                hu[16 + v:32 + v, 14:30], prob[16 + v:32 + v, 14:30] = BLOOD, 200
            np.save(images / name, hu)
            np.save(probs / f"{name[:-4]}_prob.npy", prob)
            meta[name] = {"type": "probability", "fg_pixels": int((prob > 127).sum())}
            rows.append({"split": "anybleed", "filename": name, "any": int(bool(classes)),
                         **dict(zip(("EDH", "IPH", "IVH", "SAH", "SDH"), _types(classes).astype(int)))})
    (root / "pseudo" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    random.Random(0).shuffle(rows)
    with open(root / "labels.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["split", "filename", "EDH", "IPH", "IVH", "SAH", "SDH", "any"])
        writer.writeheader()
        writer.writerows(rows)
    return SimpleNamespace(images=str(images), pseudo=str(root / "pseudo"), labels=str(root / "labels.csv"),
                           names=sorted(meta))


@pytest.fixture(scope="module")
def weak(tmp_path_factory):
    return _write_unlabeled(tmp_path_factory.mktemp("weak"))


def _ds(weak, **kwargs):
    kwargs = {"n_positive": 6, "n_negative": 3, "windows": ["brain"], **kwargs}
    return BHSDSliceLabeledDataset(weak.images, weak.pseudo, weak.labels, **kwargs)


def _item(ds, name):
    ds.image_list = [name]
    return ds[0]


# ── Nhãn mức lát ─────────────────────────────────────────────────────────
def test_slice_labels_follow_the_requested_order(weak):
    names = weak.names[::-1]
    types, blood = read_slice_labels(weak.labels, names)
    expected = [SLICES[int(name[-7:-4])][0] for name in names]
    np.testing.assert_array_equal(types, [_types(classes) for classes in expected])
    np.testing.assert_array_equal(blood, [bool(classes) for classes in expected])


def test_slice_labels_columns_follow_the_model_class_order():
    from ihc.data.slice_labels import TYPE_COLUMNS

    assert len(TYPE_COLUMNS) == len(CLASS_NAMES)
    assert TYPE_COLUMNS == ("EDH", "IPH", "IVH", "SAH", "SDH")


def test_slice_labels_reject_an_unlisted_slice(weak):
    with pytest.raises(ValueError, match="BHSD_ID_Z_000.npy"):
        read_slice_labels(weak.labels, [*weak.names, "BHSD_ID_Z_000.npy"])


# ── HU cuộn vòng ─────────────────────────────────────────────────────────
def test_unwrap_hu_restores_a_wrapped_background():
    hu = np.full((SIZE, SIZE), 3072, np.int16)
    hu[20:40, 20:40] = BRAIN
    fixed = unwrap_hu(hu)
    assert fixed[0, 0] == 3072 - 4096
    assert (fixed[20:40, 20:40] == BRAIN).all()


def test_unwrap_hu_leaves_metal_in_a_normal_slice_untouched():
    hu = np.full((SIZE, SIZE), AIR, np.int16)
    hu[30:34, 30:34] = 3071
    np.testing.assert_array_equal(unwrap_hu(hu), hu)


# ── Dataset ──────────────────────────────────────────────────────────────
def test_mask_is_blank_when_the_slice_label_says_no_blood(weak):
    item = _item(_ds(weak), "BHSD_ID_A_001.npy")
    assert np.load(f"{weak.pseudo}/prob_2d/BHSD_ID_A_001_prob.npy").max() == 200
    assert item["mask"].max() == 0 and item["label_classification"].max() == 0
    assert item["has_mask"] == 1


def test_located_blood_keeps_the_soft_pseudo_mask(weak):
    item = _item(_ds(weak), "BHSD_ID_A_003.npy")
    assert item["image"].shape == item["mask"].shape == (1, SIZE, SIZE)
    assert item["mask"].max().item() == pytest.approx(200 / 255)
    assert (item["mask"] > 0).sum() == 16 * 16
    np.testing.assert_array_equal(item["label_classification"], _types((1, 2)))
    assert item["has_mask"] == 1


def test_unlocated_blood_teaches_types_only(weak):
    item = _item(_ds(weak), "BHSD_ID_A_004.npy")
    np.testing.assert_array_equal(item["label_classification"], _types((3,)))
    assert item["has_mask"] == 0


def test_dataset_requires_a_pseudo_mask_for_every_slice(weak, tmp_path):
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="generate_pseudo_labels.py"):
        BHSDSliceLabeledDataset(weak.images, str(tmp_path), weak.labels, windows=["brain"],
                                n_positive=6, n_negative=3)


# ── Chọn lát cho từng epoch ──────────────────────────────────────────────
def _drawn(ds, epoch):
    resample_background(ds, epoch)
    return list(ds.image_list)


def _has_blood(name):
    return bool(SLICES[int(name[-7:-4])][0])


def test_each_epoch_holds_the_requested_blood_and_blank_slices(weak):
    ds = _ds(weak, n_positive=6, n_negative=3)
    for epoch in range(1, 6):
        names = _drawn(ds, epoch)
        assert len(ds) == len(names) == 9
        assert sum(map(_has_blood, names)) == 6


def test_every_slice_is_visited_before_any_repeats(weak):
    ds = _ds(weak, n_positive=6, n_negative=3)   # 18 lát có máu, 12 lát trống
    blood = [n for epoch in range(3) for n in _drawn(ds, epoch) if _has_blood(n)]
    blank = [n for epoch in range(4) for n in _drawn(ds, epoch) if not _has_blood(n)]
    assert len(blood) == len(set(blood)) == 18
    assert len(blank) == len(set(blank)) == 12


def test_drawn_slices_depend_only_on_seed_and_epoch(weak):
    first, resumed, other = _ds(weak, seed=3), _ds(weak, seed=3), _ds(weak, seed=4)
    for epoch in range(1, 5):
        _drawn(first, epoch)
    assert _drawn(first, 5) == _drawn(resumed, 5) != _drawn(other, 5)


def test_an_epoch_larger_than_the_pool_repeats_slices(weak):
    names = _drawn(_ds(weak, n_positive=40, n_negative=3), 0)
    counts = {n: names.count(n) for n in set(names) if _has_blood(n)}
    assert sum(counts.values()) == 40 and set(counts.values()) == {2, 3}


# ── Nhãn loại sau khi cắt ghép ───────────────────────────────────────────
def _half(size=100):
    keep = np.zeros((size, size), bool)
    keep[:, :size // 2] = True
    return keep


def _lesion(columns, size=100):
    prob = np.zeros((size, size), np.int32)
    prob[10:90, columns] = 200
    return prob


@pytest.mark.parametrize(
    ("columns", "types", "known", "unknown"),
    [
        (slice(60, 90), (1,), (), ()),              # vùng máu bị thay hết
        (slice(10, 40), (1, 2), (1, 2), ()),        # vùng máu còn nguyên
        (slice(30, 70), (1,), (1,), ()),            # còn một nửa, chỉ có một loại
        (slice(30, 70), (1, 2), (), (1, 2)),        # còn một nửa, không rõ loại nào còn
        (slice(49, 90), (1,), (1,), ()),            # mẩu sót 80 điểm ảnh, trên mức quá nhỏ
    ],
)
def test_kept_types_after_replacing_half_a_slice(columns, types, known, unknown):
    kept, unsure = kept_types(_lesion(columns), _half(), _types(types) > 0)
    np.testing.assert_array_equal(kept, _types(known) > 0)
    np.testing.assert_array_equal(unsure, _types(unknown) > 0)


def test_kept_types_treats_a_tiny_leftover_as_unknown():
    prob = np.zeros((400, 400), np.int32)
    prob[100:110, 199:300] = 200                    # còn 10 trong 1.010 điểm ảnh
    kept, unsure = kept_types(prob, _half(400), _types((1,)) > 0)
    assert not kept.any()
    np.testing.assert_array_equal(unsure, _types((1,)) > 0)


# ── Cắt ghép ─────────────────────────────────────────────────────────────
def test_cutmix_partners_are_located_blood_or_blank_slices_of_other_volumes(weak):
    ds = _ds(weak, cutmix_prob=1.0)
    random.seed(0)
    partners = [ds.cutmix.partner("BHSD_ID_A_002.npy") for _ in range(200)]
    names = {pair[0] for pair in partners if pair is not None}
    assert names and not any(name.startswith("BHSD_ID_A") for name in names)
    assert not any(name.endswith("_004.npy") for name in names)


def test_cutmix_heights_count_every_slice_of_the_volume(weak):
    cutmix = _ds(weak, cutmix_prob=1.0).cutmix
    assert [cutmix.height[f"BHSD_ID_B_{z:03d}.npy"] for z in range(5)] == [0, 0.25, 0.5, 0.75, 1]


def test_cutmix_never_touches_unlocated_blood(weak):
    plain, mixed = _ds(weak), _ds(weak, cutmix_prob=1.0)
    random.seed(0)
    for volume in VOLUMES:
        a, b = (_item(ds, f"{volume}_004.npy") for ds in (plain, mixed))
        assert (a["image"] == b["image"]).all() and b["has_mask"] == 0


def test_cutmix_labels_agree_with_the_mixed_mask(weak):
    ds = _ds(weak, cutmix_prob=1.0)
    random.seed(1)
    seen = set()
    for _ in range(30):
        for name in weak.names:
            item = _item(ds, name)
            if not item["has_mask"]:
                continue
            labels = item["label_classification"].numpy()
            lesion = bool((item["mask"] * 255 > 127).any())
            assert set(np.unique(labels)) <= {-1.0, 0.0, 1.0}
            assert (labels != 0).any() == lesion
            seen.update(labels.tolist())
    assert seen == {-1.0, 0.0, 1.0}


def test_cutmix_blanks_the_false_alarms_it_pastes(weak):
    """Lát 001 có mask giả nhưng nhãn ghi không có máu: phần dán vào không được mang mask."""
    ds = _ds(weak, cutmix_prob=1.0)
    ds.cutmix.pools = ([("BHSD_ID_B_001.npy",) * 2],) * 2
    random.seed(0)
    for _ in range(20):
        item = _item(ds, "BHSD_ID_A_000.npy")
        assert item["mask"].max() == 0 and (item["label_classification"] == 0).all()


def test_cutmix_is_off_by_default(weak):
    assert _ds(weak).cutmix is None
    assert isinstance(_ds(weak, cutmix_prob=0.5).cutmix, SliceLabelCutMix)


def test_an_epoch_without_blank_slices_holds_blood_only(weak, tmp_path):
    rows = list(csv.DictReader(open(weak.labels, encoding="utf-8")))
    with open(tmp_path / "all_blood.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows({**row, "SAH": "1", "any": "1"} for row in rows)
    ds = BHSDSliceLabeledDataset(weak.images, weak.pseudo, str(tmp_path / "all_blood.csv"),
                                 windows=["brain"], n_positive=6, n_negative=3)
    assert len(ds) == 6 and not ds.negatives


# ── Engine ───────────────────────────────────────────────────────────────
def _config(fake_bhsd, weak, output_dir, config=CONFIG, **changes):
    values = {
        "experiment.output_dir": output_dir, "data.root": fake_bhsd, "data.unlabeled_images": weak.images,
        "data.slice_labels": weak.labels, "ssl.pseudo_label_dir": weak.pseudo, "data.img_size": SIZE,
        "data.num_workers": 0, "model.arch": "fpn", "model.encoder": "resnet50", "model.encoder_weights": "null",
        "model.encoder_drop_path": 0, "model.warm_start": "null", "train.epochs": 1, "train.average_last": 1,
        "train.mini_batch": 8, "train.val_batch_size": 8,
        **{key.replace("__", "."): value for key, value in changes.items()},
    }
    return load_config(config, [f"{key}={value}" for key, value in values.items()])


def test_unlabeled_loader_mirrors_the_labelled_epoch(fake_bhsd, weak, tmp_path):
    loaders = build_dataloaders(_config(fake_bhsd, weak, tmp_path, ssl__batch_size_unlabeled=2))
    labeled, unlabeled = loaders["train"].dataset, loaders["unlabeled"].dataset
    assert len(labeled) == len(unlabeled) == 30     # 20 lát có máu + 10 lát trống
    assert (unlabeled.n_positive, unlabeled.n_negative) == (20, 10)
    assert loaders["unlabeled"].batch_size == 2 and loaders["unlabeled"].drop_last
    assert type(unlabeled.transform) is type(labeled.transform)
    assert unlabeled.window_jitter and unlabeled.cutmix.prob == 0.5
    assert unlabeled.windows == ["brain", "subdural"]


class _Spy:
    """Ghi lại đối số và kết quả của một hàm loss."""

    def __init__(self, function):
        self.function, self.calls = function, []

    def __call__(self, *args, **kwargs):
        result = self.function(*args, **kwargs)
        self.calls.append((args, result[0].item()))
        return result


def test_every_step_trains_on_both_sets_in_one_forward_pass(fake_bhsd, weak, tmp_path):
    from ihc.engine.slice_labels import _train_one_epoch

    ctx = build_context(_config(fake_bhsd, weak, tmp_path, ssl__batch_size_unlabeled=2), "cpu")
    sizes, steps = [], []
    ctx.model.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
    ctx.optimizer.register_step_post_hook(lambda *_: steps.append(1))
    ctx.criteria.supervised = labeled = _Spy(ctx.criteria.supervised)
    ctx.criteria.slice_labeled = weak_part = _Spy(ctx.criteria.slice_labeled)
    loss = _train_one_epoch(ctx, torch.amp.GradScaler("cpu", enabled=False), 1)

    assert sizes == [4 + 2] * 6 and len(steps) == 3   # 7 lô, tích luỹ 2 lô mỗi bước
    assert [len(args[0]) for args, _ in labeled.calls] == [4] * 6
    assert [len(args[0]) for args, _ in weak_part.calls] == [2] * 6
    assert loss == pytest.approx(np.mean([a + b for (_, a), (_, b) in zip(labeled.calls, weak_part.calls)]))


def test_uncertainty_weights_learn_from_both_sets(fake_bhsd, weak, tmp_path):
    from ihc.engine.slice_labels import _train_one_epoch

    ctx = build_context(_config(fake_bhsd, weak, tmp_path, loss__weighting__type="uncertainty"), "cpu")
    assert ctx.criteria.weighting.weights == (0.5, 0.5)
    assert np.isfinite(_train_one_epoch(ctx, torch.amp.GradScaler("cpu", enabled=False), 1))
    assert all(weight != 0.5 for weight in ctx.criteria.weighting.weights)


def test_both_sets_are_redrawn_every_epoch(fake_bhsd, weak, tmp_path, monkeypatch):
    epochs = []
    original = BHSDSliceLabeledDataset.resample_background
    monkeypatch.setattr(BHSDSliceLabeledDataset, "resample_background",
                        lambda self, epoch: (epochs.append(epoch), original(self, epoch))[1])
    run(_config(fake_bhsd, weak, tmp_path, train__epochs=2), device="cpu")
    assert [epoch for epoch in epochs if epoch] == [1, 2]


def test_engine_writes_the_averaged_model_and_resumes(fake_bhsd, weak, tmp_path):
    metrics = run(_config(fake_bhsd, weak, tmp_path), device="cpu")
    assert np.isfinite([metrics["dice"], metrics["f1_macro"], metrics["val_loss"]]).all()
    for name in ("averaged.pth", "best_model_overall.pth", "last.pth"):
        assert (tmp_path / name).exists()

    run(_config(fake_bhsd, weak, tmp_path, train__epochs=2, model__resume=tmp_path / "last.pth"), device="cpu")
    assert "Chạy tiếp từ epoch 2" in (tmp_path / "train.log").read_text(encoding="utf-8")


def test_model_base_recipe_runs_from_a_full_phase1_checkpoint(fake_bhsd, weak, tmp_path):
    config = CONFIG.with_name("phase2_slice_labels_from_base.yaml")
    cfg = _config(fake_bhsd, weak, tmp_path, config)
    torch.save({"model_state_dict": build_model(cfg).state_dict()}, tmp_path / "phase1.pth")
    metrics = run(_config(fake_bhsd, weak, tmp_path, config, model__warm_start=tmp_path / "phase1.pth"), device="cpu")
    assert np.isfinite([metrics["dice"], metrics["f1_macro"], metrics["val_loss"]]).all()
    assert (tmp_path / "averaged.pth").exists()


# ── Sinh mask giả dạng xác suất ──────────────────────────────────────────
def test_generated_probabilities_average_the_views_of_the_unwrapped_slice(fake_bhsd, weak, tmp_path):
    from scripts.generate_pseudo_labels import generate

    images, pseudo = tmp_path / "ct_2d", tmp_path / "pseudo"
    images.mkdir()
    rng = np.random.default_rng(0)
    hu = np.full((SIZE, SIZE), -1024, np.int16)
    hu[8:56, 10:54] = rng.integers(0, 90, (48, 44))
    np.save(images / "V_000.npy", hu)
    np.save(images / "V_001.npy", np.where(hu == -1024, 3072, hu).astype(np.int16))

    cfg = _config(fake_bhsd, weak, tmp_path, data__unlabeled_images=images, ssl__pseudo_label_dir=pseudo)
    model = build_model(cfg)
    torch.save({"model_state_dict": model.state_dict()}, tmp_path / "phase1.pth")
    stats = generate(cfg, str(tmp_path / "phase1.pth"), torch.device("cpu"), batch_size=2)

    image = torch.from_numpy(stack_windows(hu.astype(np.float32), cfg.data.windows)).float()[None]
    expected = (average_views(model.eval(), image)[0][0, 0] * 255).round().numpy()
    meta = json.loads((pseudo / "meta.json").read_text(encoding="utf-8"))
    assert set(meta) == {"V_000.npy", "V_001.npy"} and stats["total"] == 2
    for name, entry in meta.items():
        prob = np.load(pseudo / "prob_2d" / f"{name[:-4]}_prob.npy")
        assert prob.dtype == np.uint8 and entry["fg_pixels"] == int((prob > 127).sum())
        assert np.abs(prob - expected).max() <= 1
