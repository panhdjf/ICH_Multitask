"""``data.augmentation: ct_strong``."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from ihc.data.bhsd import BHSDLabeledDataset
from ihc.data.transforms import build_transform

SIZE = 128


def _phantom():
    """Ảnh 2 kênh và mask: khối 24×24 ở góc trên bên trái của tâm ảnh."""
    image, mask = torch.zeros(2, SIZE, SIZE), torch.zeros(1, SIZE, SIZE)
    image[:, 24:48, 40:64] = 0.8
    mask[:, 24:48, 40:64] = 1.0
    return image, mask


def _runs(n=300):
    random.seed(0), torch.manual_seed(0)
    transform = build_transform("ct_strong", SIZE, "train")
    return [transform(*_phantom()) for _ in range(n)]


def test_eval_mode_changes_nothing():
    transform = build_transform("ct_strong", SIZE, "eval")
    image, mask = _phantom()
    out_image, out_mask = transform(image, mask)
    assert torch.equal(out_image, image) and torch.equal(out_mask, mask)
    hu = np.random.default_rng(0).uniform(-1000, 2000, (SIZE, SIZE)).astype(np.float32)
    assert np.array_equal(transform.augment_hu(hu), hu)


def test_image_and_mask_move_together():
    for image, mask in _runs(60):
        assert image.shape == (2, SIZE, SIZE) and mask.shape == (1, SIZE, SIZE)
        assert set(mask.unique().tolist()) <= {0.0, 1.0}
        assert 0.0 <= image.min() and image.max() <= 1.0
        assert ((image[0] > 0.4) != (mask[0] > 0)).float().mean() < 0.01


def test_geometry_stays_in_the_declared_range():
    areas, tops, lefts = [], [], []
    for _, mask in _runs():
        y, x = np.where(mask[0].numpy())
        areas.append(len(y) / 24 ** 2), tops.append(y.mean()), lefts.append(x.mean())
    areas = np.array(areas)
    assert np.exp(-0.44) - 0.06 < areas.min() < 0.75 and 1.3 < areas.max() < np.exp(0.44) + 0.08
    assert max(tops) < SIZE / 2                     # không lật dọc: khối luôn ở nửa trên
    left = np.mean(np.array(lefts) < SIZE / 2)
    assert 0.4 < left < 0.6                         # lật ngang khoảng một nửa số lần


def test_hu_changes_are_small_and_centred_on_brain():
    random.seed(0), torch.manual_seed(0)
    transform = build_transform("ct_strong", SIZE, "train")
    hu = np.full((SIZE, SIZE), 35.0, np.float32)
    hu[:, SIZE // 2:] = 70.0
    brain, gap, noise = [], [], []
    for _ in range(300):
        out = transform.augment_hu(hu.copy())
        assert out.dtype == np.float32 and out.shape == hu.shape
        a, b = out[:, 8:56], out[:, 72:120]
        brain.append(a.mean() - 35), gap.append((b.mean() - a.mean()) / 35), noise.append(a.std())
    assert 3 < np.abs(brain).max() < 4.5            # lệch nền tối đa ±4 HU
    assert 0.87 < min(gap) < 0.92 and 1.08 < max(gap) < 1.13   # tương phản ±12%
    assert 4 < max(noise) < 6.6 and np.mean(np.array(noise) < 0.01) > 0.5


def test_bone_and_air_do_not_leak_into_brain_when_blurred():
    """Cắt HU về [-200, 400] trước khi làm mờ, nên viền sọ 2000 HU không loang vào mô não."""
    random.seed(0), torch.manual_seed(0)
    transform = build_transform("ct_strong", SIZE, "train")
    hu = np.full((SIZE, SIZE), 35.0, np.float32)
    hu[:, :64] = 2000.0
    capped = np.where(hu > 400, 400.0, hu).astype(np.float32)
    state = random.getstate(), torch.random.get_rng_state()
    raw = [transform.augment_hu(hu.copy()) for _ in range(30)]
    random.setstate(state[0]), torch.random.set_rng_state(state[1])
    clipped = [transform.augment_hu(capped.copy()) for _ in range(30)]
    assert all(np.array_equal(a, b) for a, b in zip(raw, clipped))


def test_dataset_applies_hu_changes_before_windowing(tmp_path):
    (tmp_path / "ct").mkdir(), (tmp_path / "mask").mkdir()
    np.save(tmp_path / "ct" / "V_000.npy", np.full((SIZE, SIZE), 40, np.int16))
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[10:20, 10:20] = 2
    np.save(tmp_path / "mask" / "V_000.npy", mask)

    class Shift:
        def augment_hu(self, hu):
            return hu + 20

        def __call__(self, image, mask):
            return image, mask

    ds = BHSDLabeledDataset(str(tmp_path / "ct"), str(tmp_path / "mask"), windows=["brain"],
                            img_size=SIZE, only_foreground=False, transform=Shift())
    assert ds[0]["image"].mean().item() == pytest.approx(60 / 80)   # cửa sổ não: 0..80 HU


def test_bone_window_keeps_its_range():
    from ihc.data.windowing import augmentation_hu_range

    assert augmentation_hu_range(["brain", "subdural"]) == (-200.0, 400.0)
    low, high = augmentation_hu_range(["brain", "subdural", "bone"])
    assert low <= -750 and high >= 1750
    random.seed(0), torch.manual_seed(0)
    transform = build_transform("ct_strong", SIZE, "train", ["bone"])
    out = transform.augment_hu(np.full((SIZE, SIZE), 1500.0, np.float32))
    assert out.mean() > 1200
