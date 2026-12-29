"""Cắt ghép lát giữa hai volume (``data.cutmix_prob``)."""

from __future__ import annotations

import random

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from ihc.config import Config
from ihc.data.bhsd import BHSDLabeledDataset
from ihc.data.builders import build_labeled_datasets
from ihc.data.cutmix import SliceCutMix, align, head_box, leftover_types, random_region

SIZE = 128
# khung đầu (y0, x0, y1, x1) của từng volume; loại máu = thứ tự + 1; volume F không có máu
HEADS = {"A": (20, 30, 110, 100), "B": (10, 14, 100, 118), "C": (40, 40, 120, 96),
         "D": (8, 20, 88, 110), "E": (30, 10, 118, 90), "F": (16, 16, 112, 112)}
AIR, TABLE = -1000, 200


def _head(volume):
    """Một lát: đầu HU 20+i, máu HU 60+5i ở phần tư trái của đầu, mặt bàn chụp mỏng ở đáy ảnh."""
    i = list(HEADS).index(volume)
    y0, x0, y1, x1 = HEADS[volume]
    hu, mask = np.full((SIZE, SIZE), AIR, np.int16), np.zeros((SIZE, SIZE), np.uint8)
    hu[y0:y1, x0:x1] = 20 + i
    hu[SIZE - 2:] = TABLE
    if volume != "F":
        h, w = y1 - y0, x1 - x0
        lesion = np.s_[y0 + h // 4:y0 + 3 * h // 4, x0 + w // 8:x0 + 3 * w // 8]
        hu[lesion], mask[lesion] = 60 + 5 * i, i + 1
    return hu, mask


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cutmix")
    (root / "ct").mkdir(), (root / "mask").mkdir()
    for volume in HEADS:
        for z in range(4):
            hu, mask = _head(volume)
            np.save(root / "ct" / f"BHSD_ID_{volume}_{z:03d}.npy", hu)
            np.save(root / "mask" / f"BHSD_ID_{volume}_{z:03d}_seg.npy", mask)
    return root


def _ds(root, **kwargs):
    random.seed(5)
    return BHSDLabeledDataset(str(root / "ct"), str(root / "mask"), windows=["brain"],
                              img_size=SIZE, only_foreground=True, bg_keep_ratio=0.2, **kwargs)


def _box(binary):
    y, x = np.where(binary)
    return y.min(), x.min(), y.max() + 1, x.max() + 1


def test_head_box_ignores_the_scanner_table():
    for volume, box in HEADS.items():
        assert np.abs(np.subtract(head_box([_head(volume)[0]] * 3), box)).max() <= 1


@pytest.mark.parametrize("flip", [False, True])
def test_align_maps_the_partner_head_onto_the_base_head(flip):
    hu, mask = _head("B")
    base = HEADS["C"]
    moved, moved_mask = align(hu, mask, HEADS["B"], base, (SIZE, SIZE), flip)
    assert moved.shape == moved_mask.shape == (SIZE, SIZE)
    y0, x0, y1, x1 = base
    head = (moved > 0) & (moved < 100)
    assert np.abs(np.subtract(_box(head[:y1 + 2]), base)).max() <= 2
    # máu ở phần tư trái của đầu; lật thì sang phải
    left = (np.where(moved_mask)[1].mean() - x0) / (x1 - x0)
    assert left == pytest.approx(0.75 if flip else 0.25, abs=0.03)
    assert set(np.unique(moved_mask)) == {0, 2}
    assert ((moved > 50) & (moved < 100) & (moved_mask == 0)).sum() < 0.1 * (moved_mask > 0).sum()


def test_region_replaces_part_of_the_head_only():
    random.seed(0)
    y0, x0, y1, x1 = HEADS["B"]
    share = [random_region((SIZE, SIZE), HEADS["B"])[y0:y1, x0:x1].mean() for _ in range(300)]
    assert min(share) > 0.03 and max(share) < 0.97
    assert 0.3 < np.mean(share) < 0.6


def test_leftover_types_flags_only_small_remains():
    base, partner, mixed = (np.zeros((512, 512), np.int32) for _ in range(3))
    base[:40, :40], partner[100:140, 100:140], base[300:310, 300:310] = 1, 2, 3
    mixed[:40, :9] = 1          # còn 360 px = 22% khối gốc: quá ít
    mixed[100:140, 100:112] = 2  # còn 480 px: vẫn tính
    mixed[300:310, 300:310] = 3  # khối nhỏ nhưng còn nguyên: vẫn tính
    assert leftover_types(mixed, base, partner) == [1]


def test_partner_is_another_volume_at_a_similar_height(root):
    names = sorted(p.name for p in (root / "ct").iterdir())
    pairs = [(n, n.replace(".npy", "_seg.npy")) for n in names]
    mixer = SliceCutMix([p for p in pairs if "_F_" not in p[0]], [p for p in pairs if "_F_" in p[0]],
                        str(root / "ct"), str(root / "mask"), prob=1.0)
    random.seed(1)
    gaps, volumes = [], set()
    for _ in range(300):
        name = random.choice(names)
        other = mixer.partner(name)[0]
        assert other.split("_")[2] != name.split("_")[2]
        volumes.add(other.split("_")[2])
        gaps.append(abs(int(other[-7:-4]) - int(name[-7:-4])))
    assert volumes == set(HEADS)        # lát nền cũng được dùng làm lát ghép
    assert np.mean(gaps) < 0.6          # bốc bừa thì trung bình 1,25 lát


def test_mixed_items_keep_image_mask_and_label_consistent(root):
    ds = _ds(root, cutmix_prob=1.0)
    changed = unknown = multi = bg_with_blood = checked = 0
    for _ in range(12):
        for i, name in enumerate(ds.image_list):
            hu = np.load(f"{ds.image_dir}/{name}").astype(np.float32)
            raw = np.load(f"{ds.mask_dir}/{ds.mask_list[i]}").astype(np.int32)
            new_hu, new_raw, unsure = ds.cutmix(name, hu, raw)
            changed += not np.array_equal(new_raw, raw)
            for value in np.unique(new_raw[new_raw > 0]):   # máu loại k mang đúng HU của volume loại k
                inside = binary_erosion(new_raw == value, iterations=2)   # bỏ mép vì ảnh nội suy tuyến tính
                np.testing.assert_allclose(new_hu[inside], 60 + 5 * (value - 1), atol=0.01)
                checked += inside.any()
            unknown += len(unsure)
            multi += len(np.unique(new_raw)) > 2
            bg_with_blood += not raw.any() and new_raw.any()
    assert changed > 0.5 * 12 * len(ds) and checked > 12 * len(ds) and multi and bg_with_blood and unknown


def test_labels_are_recomputed_and_small_remains_marked_unknown(root):
    random.seed(2)
    ds = _ds(root, cutmix_prob=1.0)
    seen = set()
    for _ in range(12):
        for i in range(len(ds)):
            item = ds[i]
            label = item["label_classification"].numpy()
            assert set(np.unique(label)) <= {-1.0, 0.0, 1.0}
            assert bool(item["mask"].any()) == bool((label != 0).any())
            seen.update(np.unique(label))
    assert seen == {-1.0, 0.0, 1.0}


def test_off_leaves_data_and_rng_untouched(root):
    ds = _ds(root)
    assert ds.cutmix is None
    state = random.getstate()
    item = ds[0]
    assert random.getstate() == state
    raw = np.load(f"{ds.mask_dir}/{ds.mask_list[0]}")
    assert np.array_equal(item["mask"][0].numpy(), (raw > 0).astype(np.float32))


def test_background_selection_does_not_change_when_switched_on(root):
    assert _ds(root).image_list == _ds(root, cutmix_prob=0.5).image_list


def test_config_mixes_train_slices_only(root):
    cfg = Config()
    cfg.data.root = str(root)
    cfg.data.train_images = cfg.data.val_images = "ct"
    cfg.data.train_masks = cfg.data.val_masks = "mask"
    cfg.data.img_size, cfg.data.cutmix_prob = SIZE, 0.5
    cfg.validate()
    train_ds, val_ds = build_labeled_datasets(cfg)
    assert train_ds.cutmix.prob == 0.5 and val_ds.cutmix is None


@pytest.mark.parametrize("changes", [
    {"data.cutmix_prob": 1.5},
    {"data.cutmix_prob": -0.1},
    {"data.cutmix_prob": 0.5, "loss.classification": "class_balanced_focal"},
    {"data.cutmix_prob": 0.5, "loss.pos_weight_from_data": True},
])
def test_bad_config_rejected(changes):
    cfg = Config()
    for key, value in changes.items():
        section, field = key.split(".")
        setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError, match="cutmix_prob"):
        cfg.validate()
