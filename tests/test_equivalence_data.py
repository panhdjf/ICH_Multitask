"""Đối chiếu tầng data mới với code cũ trên cùng dữ liệu và cùng trạng thái RNG.

Đây là bằng chứng chính cho việc refactor không làm lệch kết quả: bộ dữ liệu
thật và GPU không có trên máy phát triển, nhưng code cũ vẫn còn nguyên trong
`sl-segment/` và `code_ssl/`, nên có thể chạy song song hai bản và so từng
tensor.

Điều kiện áp dụng: `window_jitter=False` (bản cũ luôn crash khi bật) và
augmentation ở chế độ eval hoặc được seed lại trước mỗi lần gọi.
"""

from __future__ import annotations

import random

import pytest
import torch

from ihc.data.bhsd import BHSDLabeledDataset
from ihc.data.transforms import Transform2D

pytest.importorskip("cv2", reason="data_ids.py của code cũ cần opencv")


def _old_dataset(old_sl, root, split, img_size, **kwargs):
    """Dựng BHSDDataset cũ. Bản cũ hardcode 2 kênh [brain, subdural]."""
    BHSDDataset = old_sl.data.BHSDDataset
    OldTransform2D = old_sl.data.Transform2D

    return BHSDDataset(
        image_dir=str(root / split / "ct_2d"),
        mask_dir=str(root / split / "mask_2d"),
        num_classes_classification=5,
        img_size=img_size,
        transform=OldTransform2D(img_size=img_size, mode=kwargs.pop("mode", "eval")),
        **kwargs,
    )


def _new_dataset(root, windows, split, img_size, mode="eval", **kwargs):
    return BHSDLabeledDataset(
        image_dir=str(root / split / "ct_2d"),
        mask_dir=str(root / split / "mask_2d"),
        windows=windows,
        num_classes_cls=5,
        img_size=img_size,
        transform=Transform2D(img_size=img_size, mode=mode),
        **kwargs,
    )


def _assert_same_sample(old, new, idx):
    torch.testing.assert_close(new["image"], old["image"], rtol=0, atol=0,
                               msg=f"ảnh khác nhau ở mẫu {idx}")
    torch.testing.assert_close(new["mask"], old["mask"], rtol=0, atol=0,
                               msg=f"mask khác nhau ở mẫu {idx}")
    torch.testing.assert_close(new["label_classification"], old["label_classification"],
                               rtol=0, atol=0, msg=f"nhãn khác nhau ở mẫu {idx}")
    assert new["image_name"] == old["image_name"]


def test_labeled_dataset_matches_old_bit_for_bit(fake_bhsd, img_size, old_sl):
    """BHSDDataset cũ (2 kênh brain+subdural) == bản mới với cùng cấu hình."""
    old = _old_dataset(old_sl, fake_bhsd, "test2D", img_size, only_foreground=False)
    new = _new_dataset(fake_bhsd, ["brain", "subdural"], "test2D", img_size,
                       only_foreground=False)

    assert len(old) == len(new)
    assert old.image_list == new.image_list
    for i in range(len(new)):
        _assert_same_sample(old[i], new[i], i)


def test_background_undersampling_selects_same_slices(fake_bhsd, img_size, old_sl):
    """Cùng seed thì tập lát nền được giữ lại phải trùng nhau và cùng thứ tự."""
    random.seed(1234)
    old = _old_dataset(old_sl, fake_bhsd, "train2D", img_size, only_foreground=True)
    random.seed(1234)
    new = _new_dataset(fake_bhsd, ["brain", "subdural"], "train2D", img_size,
                       only_foreground=True, bg_keep_ratio=0.5)

    assert old.image_list == new.image_list
    assert old.mask_list == new.mask_list


def test_train_augmentation_matches_old(fake_bhsd, img_size, old_sl):
    """Cùng trạng thái RNG thì pipeline tăng cường cho ra cùng kết quả."""
    old = _old_dataset(old_sl, fake_bhsd, "train2D", img_size, only_foreground=False,
                       mode="train")
    new = _new_dataset(fake_bhsd, ["brain", "subdural"], "train2D", img_size,
                       mode="train", only_foreground=False)

    for i in range(len(new)):
        random.seed(i)
        torch.manual_seed(i)
        old_sample = old[i]
        random.seed(i)
        torch.manual_seed(i)
        new_sample = new[i]
        _assert_same_sample(old_sample, new_sample, i)


def test_ssl_labeled_dataset_matches_old_three_channel(fake_bhsd, img_size, old_ssl):
    """BHSDLabeledDataset của code_ssl hardcode 3 kênh brain/subdural/subdural_2."""
    old = old_ssl.data.BHSDLabeledDataset(
        image_dir=str(fake_bhsd / "test2D" / "ct_2d"),
        mask_dir=str(fake_bhsd / "test2D" / "mask_2d"),
        num_classes_classification=5,
        img_size=img_size,
        transform=Transform2D(img_size=img_size, mode="eval"),
        only_foreground=False,
    )
    new = _new_dataset(fake_bhsd, ["brain", "subdural", "subdural_2"], "test2D",
                       img_size, only_foreground=False)

    assert len(old) == len(new)
    for i in range(len(new)):
        _assert_same_sample(old[i], new[i], i)


def test_unlabeled_windows_differ_from_old_by_design(fake_bhsd, img_size):
    """Bản cũ cố định 3 kênh cho dữ liệu không nhãn — đây là lỗi được sửa.

    `code_ssl/data_ssl.py:181` luôn xếp 3 kênh, trong khi Phase 1 của bài báo
    huấn luyện với 2 kênh. Vì vậy warm-start từ checkpoint 2 kênh sang
    `train_ssl.py` (IN_CHANNELS=3) không thể chạy. Bản mới lấy số kênh từ
    config nên hai pha luôn khớp nhau.
    """
    from ihc.data.bhsd import BHSDUnlabeledDataset

    ds2 = BHSDUnlabeledDataset(str(fake_bhsd / "unlabeled2D" / "ct_2d"),
                               windows=["brain", "subdural"], img_size=img_size)
    ds3 = BHSDUnlabeledDataset(str(fake_bhsd / "unlabeled2D" / "ct_2d"),
                               windows=["brain", "subdural", "subdural_2"],
                               img_size=img_size)
    assert ds2[0]["image_teacher"].shape[0] == 2
    assert ds3[0]["image_teacher"].shape[0] == 3
