from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from ihc.data.bhsd import BHSDLabeledDataset, BHSDUnlabeledDataset
from ihc.data.transforms import (
    AppearanceTransform2D,
    SpatialTransform2D,
    Transform2D,
    build_transform,
)


def _labeled(root, split="train2D", **kwargs):
    kwargs.setdefault("windows", ["brain", "subdural"])
    kwargs.setdefault("img_size", 64)
    kwargs.setdefault("only_foreground", False)
    return BHSDLabeledDataset(
        image_dir=str(root / split / "ct_2d"),
        mask_dir=str(root / split / "mask_2d"),
        **kwargs,
    )


# ── Cấu trúc mẫu trả về ───────────────────────────────────────────────────
def test_sample_shapes_and_types(fake_bhsd, img_size):
    ds = _labeled(fake_bhsd)
    s = ds[0]
    assert s["image"].shape == (2, img_size, img_size)
    assert s["mask"].shape == (1, img_size, img_size)
    assert s["label_classification"].shape == (5,)
    assert s["image"].dtype == torch.float32
    assert isinstance(s["image_name"], str)


def test_mask_is_binary_and_labels_are_multilabel(fake_bhsd):
    ds = _labeled(fake_bhsd)
    for i in range(len(ds)):
        s = ds[i]
        assert set(torch.unique(s["mask"]).tolist()) <= {0.0, 1.0}
        assert set(torch.unique(s["label_classification"]).tolist()) <= {0.0, 1.0}
        # lát có tổn thương <=> có ít nhất một phân nhóm được bật
        assert (s["mask"].sum() > 0) == (s["label_classification"].sum() > 0)


@pytest.mark.parametrize("windows", [["brain"], ["brain", "subdural"], ["brain", "subdural", "bone"]])
def test_channels_follow_config(fake_bhsd, windows, img_size):
    ds = _labeled(fake_bhsd, windows=windows)
    assert ds[0]["image"].shape == (len(windows), img_size, img_size)


def test_class_label_maps_subtype_value_to_index(tmp_path):
    """Giá trị v trong mask bật bit v-1 của vector nhãn."""
    img_dir, msk_dir = tmp_path / "ct_2d", tmp_path / "mask_2d"
    img_dir.mkdir(), msk_dir.mkdir()
    mask = np.zeros((16, 16), dtype=np.int32)
    mask[0:4, 0:4] = 2   # phân nhóm 2 -> index 1
    mask[8:12, 8:12] = 5  # phân nhóm 5 -> index 4
    np.save(img_dir / "a.npy", np.zeros((16, 16), np.float32))
    np.save(msk_dir / "a.npy", mask)

    ds = BHSDLabeledDataset(str(img_dir), str(msk_dir), ["brain"], img_size=16,
                            only_foreground=False)
    assert ds[0]["label_classification"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]


# ── Lọc nền ───────────────────────────────────────────────────────────────
def test_only_foreground_undersamples_background(fake_bhsd):
    """Giữ hết lát có tổn thương + bg_keep_ratio lần số đó lát nền."""
    random.seed(0)
    ds = _labeled(fake_bhsd, only_foreground=True, bg_keep_ratio=0.5)
    assert len(ds) == 20 + int(20 * 0.5)  # fixture train có 20 fg / 16 bg

    random.seed(0)
    ds_all_bg = _labeled(fake_bhsd, only_foreground=True, bg_keep_ratio=1.0)
    assert len(ds_all_bg) == 20 + 16  # chỉ có 16 lát nền nên lấy hết


def test_validation_split_keeps_all_slices(fake_bhsd):
    ds = _labeled(fake_bhsd, split="test2D", only_foreground=False)
    assert len(ds) == 18  # 8 fg + 10 bg, giữ nguyên phân bố thật


def test_mismatched_image_and_mask_counts_are_rejected(tmp_path):
    img_dir, msk_dir = tmp_path / "ct_2d", tmp_path / "mask_2d"
    img_dir.mkdir(), msk_dir.mkdir()
    np.save(img_dir / "a.npy", np.zeros((8, 8), np.float32))
    np.save(img_dir / "b.npy", np.zeros((8, 8), np.float32))
    np.save(msk_dir / "a.npy", np.zeros((8, 8), np.int32))
    with pytest.raises(ValueError, match="Số ảnh .* khác số mask"):
        BHSDLabeledDataset(str(img_dir), str(msk_dir), ["brain"], img_size=8)


def test_missing_directory_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Không tìm thấy thư mục dữ liệu"):
        BHSDLabeledDataset(str(tmp_path / "khong_ton_tai"), str(tmp_path), ["brain"])


# ── labeled_ratio cắt theo volume ─────────────────────────────────────────
def test_labeled_ratio_splits_by_volume(tmp_path):
    """Cắt ở mức volume: mọi lát của một volume phải cùng vào hoặc cùng ra."""
    img_dir, msk_dir = tmp_path / "ct_2d", tmp_path / "mask_2d"
    img_dir.mkdir(), msk_dir.mkdir()
    for vol in range(10):
        for sl in range(4):
            name = f"BHSD_ID_{vol:03d}_{sl:03d}.npy"
            np.save(img_dir / name, np.zeros((8, 8), np.float32))
            np.save(msk_dir / name, np.ones((8, 8), np.int32))

    ds = BHSDLabeledDataset(str(img_dir), str(msk_dir), ["brain"], img_size=8,
                            only_foreground=False, labeled_ratio=0.5, split_seed=42)
    volumes = {n.rsplit("_", 1)[0] for n in ds.image_list}
    assert len(volumes) == 5
    assert len(ds) == 20  # 5 volume x 4 lát — không cắt lẻ giữa volume


def test_labeled_ratio_is_reproducible(tmp_path):
    img_dir, msk_dir = tmp_path / "ct_2d", tmp_path / "mask_2d"
    img_dir.mkdir(), msk_dir.mkdir()
    for vol in range(8):
        name = f"V_{vol:03d}_000.npy"
        np.save(img_dir / name, np.zeros((8, 8), np.float32))
        np.save(msk_dir / name, np.ones((8, 8), np.int32))

    kw = dict(windows=["brain"], img_size=8, only_foreground=False, labeled_ratio=0.5)
    a = BHSDLabeledDataset(str(img_dir), str(msk_dir), split_seed=7, **kw)
    b = BHSDLabeledDataset(str(img_dir), str(msk_dir), split_seed=7, **kw)
    c = BHSDLabeledDataset(str(img_dir), str(msk_dir), split_seed=8, **kw)
    assert a.image_list == b.image_list
    assert a.image_list != c.image_list


# ── Transform ─────────────────────────────────────────────────────────────
def test_eval_transform_only_resizes():
    image = torch.rand(2, 100, 100)
    mask = (torch.rand(1, 100, 100) > 0.5).float()
    out_img, out_mask = Transform2D(img_size=64, mode="eval")(image, mask)
    assert out_img.shape == (2, 64, 64)
    assert out_mask.shape == (1, 64, 64)


@pytest.mark.parametrize("name", ["none", "basic", "strong"])
def test_train_transform_keeps_shape_and_binary_mask(name):
    """Sau mọi phép tăng cường, mask vẫn phải nhị phân (nội suy NEAREST)."""
    tf = build_transform(name, img_size=64, mode="train")
    random.seed(0)
    torch.manual_seed(0)
    for _ in range(20):
        image = torch.rand(2, 96, 96)
        mask = torch.zeros(1, 96, 96)
        mask[:, 20:50, 20:50] = 1.0
        out_img, out_mask = tf(image, mask)
        assert out_img.shape == (2, 64, 64)
        assert out_mask.shape == (1, 64, 64)
        assert set(torch.unique(out_mask).tolist()) <= {0.0, 1.0}


def test_augmentation_none_is_deterministic():
    tf = build_transform("none", img_size=32, mode="train")
    image, mask = torch.rand(2, 64, 64), (torch.rand(1, 64, 64) > 0.5).float()
    a_img, a_mask = tf(image, mask)
    b_img, b_mask = tf(image, mask)
    torch.testing.assert_close(a_img, b_img)
    torch.testing.assert_close(a_mask, b_mask)


# ── Dataset không nhãn ────────────────────────────────────────────────────
def test_unlabeled_views_share_spatial_transform(fake_bhsd, img_size):
    """Hai view phải chịu cùng phép biến đổi không gian.

    Nếu lệch nhau, pseudo-mask của teacher không khớp toạ độ với dự đoán của
    student và consistency loss trở nên vô nghĩa. Ở đây tắt biến đổi cường độ
    để hai view phải trùng khít.
    """
    ds = BHSDUnlabeledDataset(
        image_dir=str(fake_bhsd / "unlabeled2D" / "ct_2d"),
        windows=["brain", "subdural"],
        img_size=img_size,
        spatial=SpatialTransform2D(p_flip=1.0, p_rota=1.0, max_angle=15),
        appearance=AppearanceTransform2D(p_bright=0.0),
    )
    for i in range(5):
        s = ds[i]
        torch.testing.assert_close(s["image_teacher"], s["image_student"])


def test_unlabeled_student_view_differs_when_appearance_on(fake_bhsd, img_size):
    ds = BHSDUnlabeledDataset(
        image_dir=str(fake_bhsd / "unlabeled2D" / "ct_2d"),
        windows=["brain", "subdural"],
        img_size=img_size,
        appearance=AppearanceTransform2D(p_bright=1.0),
    )
    s = ds[0]
    assert s["image_teacher"].shape == s["image_student"].shape == (2, img_size, img_size)
    assert not torch.allclose(s["image_teacher"], s["image_student"])


def test_appearance_transform_defaults_match_old_behaviour():
    """Bản gốc đã comment nhiễu Gauss và CutOut — mặc định phải giữ đúng vậy."""
    tf = AppearanceTransform2D()
    assert (tf.p_noise, tf.p_cutout) == (0.0, 0.0)
    assert tf.p_bright == 0.5


def test_appearance_transform_stays_in_range():
    tf = AppearanceTransform2D(p_bright=1.0, p_noise=1.0, p_cutout=1.0)
    random.seed(0)
    torch.manual_seed(0)
    for _ in range(20):
        out = tf(torch.rand(2, 32, 32))
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_unlabeled_dataset_channels_follow_windows(fake_bhsd, img_size):
    folder = str(fake_bhsd / "unlabeled2D" / "ct_2d")
    for windows in (["brain", "subdural"], ["brain", "subdural", "subdural_2"]):
        dataset = BHSDUnlabeledDataset(folder, windows=windows, img_size=img_size)
        assert dataset[0]["image_teacher"].shape[0] == len(windows)
