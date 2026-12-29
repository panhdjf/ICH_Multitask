"""Dataset BHSD: lát cắt CT 2D lưu dưới dạng ``.npy``.

Cây thư mục mong đợi::

    BHSD/
      train2D/{ct_2d,mask_2d}/*.npy    # ảnh HU (H,W) và mask phân nhóm (H,W)
      test2D/{ct_2d,mask_2d}/*.npy
      anybleed/ct_2d/*.npy             # không nhãn, cho semi-supervised

Mask lưu chỉ số phân nhóm 0..5 (0 = nền). Từ đó sinh ra hai nhãn:

* mask nhị phân cho segmentation — ``mask > 0``
* vector nhãn đa nhãn 5 chiều cho classification — bit ``v-1`` bật nếu giá trị
  ``v`` xuất hiện trong mask

Ảnh và mask được ghép cặp bằng ``sorted(os.listdir(...))`` ở cả hai thư mục,
đúng như code cũ; do đó **tên file phải tương ứng nhau theo thứ tự sắp xếp**.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .cutmix import SliceCutMix
from .transforms import AppearanceTransform2D, SpatialTransform2D
from .windowing import stack_windows


def _listdir_npy(path: str) -> list[str]:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {path}")
    return sorted(f for f in os.listdir(path) if f.endswith(".npy"))


def _volume_id(filename: str) -> str:
    """``BHSD_ID_xxx_ID_yyy_017.npy`` -> ``BHSD_ID_xxx_ID_yyy``."""
    return filename.rsplit("_", 1)[0]


class BHSDLabeledDataset(Dataset):
    """Lát cắt có nhãn, phục vụ cả train (Phase 1 & 2) lẫn validation.

    Args:
        windows: danh sách preset cửa sổ HU; quyết định số kênh đầu vào.
        only_foreground: giữ toàn bộ lát có tổn thương, cộng thêm
            ``bg_keep_ratio`` lần số đó lát nền lấy ngẫu nhiên. Dùng cho tập
            train. Tập validation phải để ``False`` để phản ánh phân bố thật —
            đây chính là cách bài báo báo cáo kết quả.
        labeled_ratio: tỉ lệ **volume** (không phải lát) dùng làm dữ liệu có
            nhãn, cho các thí nghiệm ít nhãn. Cắt ở mức volume để tránh rò rỉ
            dữ liệu giữa train và val của cùng một bệnh nhân.
        bg_resample_seed: khác ``None`` thì lát nền được chọn lại qua
            :meth:`resample_background`, chỉ phụ thuộc ``(seed, epoch)``.
        cutmix_prob: xác suất cắt ghép với một lát ở volume khác. Nhãn phân loại
            nhận giá trị -1 khi loại máu chỉ còn sót một phần nhỏ.
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        windows: list[str],
        num_classes_cls: int = 5,
        img_size: int = 512,
        transform=None,
        only_foreground: bool = True,
        bg_keep_ratio: float = 0.5,
        window_jitter: bool = False,
        labeled_ratio: float = 1.0,
        split_seed: int = 42,
        bg_resample_seed: int | None = None,
        cutmix_prob: float = 0.0,
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.windows = windows
        self.num_classes_cls = num_classes_cls
        self.img_size = img_size
        self.transform = transform
        self.window_jitter = window_jitter

        images = _listdir_npy(image_dir)
        masks = _listdir_npy(mask_dir)
        if len(images) != len(masks):
            raise ValueError(
                f"Số ảnh ({len(images)}) khác số mask ({len(masks)}) "
                f"giữa {image_dir} và {mask_dir}"
            )

        if labeled_ratio < 1.0:
            images, masks = self._subsample_volumes(images, masks, labeled_ratio, split_seed)
        self.cutmix = None
        if cutmix_prob > 0:
            self.cutmix = SliceCutMix(*self._split_background(images, masks, mask_dir),
                                      image_dir, mask_dir, cutmix_prob, windows)
        self.resamples_background = only_foreground and bg_resample_seed is not None
        if self.resamples_background:
            self._fg, self._bg = self._split_background(images, masks, mask_dir)
            self._bg_keep_ratio = bg_keep_ratio
            self._bg_seed = bg_resample_seed
            self.resample_background(0)
            return
        if only_foreground:
            images, masks = self._undersample_background(images, masks, mask_dir, bg_keep_ratio)

        self.image_list = images
        self.mask_list = masks

    def resample_background(self, epoch: int) -> None:
        n_keep = min(int(len(self._fg) * self._bg_keep_ratio), len(self._bg))
        rng = random.Random(self._bg_seed * 1_000_003 + epoch)
        paired = self._fg + sorted(rng.sample(self._bg, n_keep))
        self.image_list = [img for img, _ in paired]
        self.mask_list = [msk for _, msk in paired]

    @staticmethod
    def _split_background(images, masks, mask_dir):
        fg, bg = [], []
        for img, msk in zip(images, masks):
            target = fg if np.load(os.path.join(mask_dir, msk)).sum() > 0 else bg
            target.append((img, msk))
        return fg, bg

    @staticmethod
    def _subsample_volumes(images, masks, ratio, seed):
        volumes = sorted({_volume_id(f) for f in images})
        rng = random.Random(seed)
        rng.shuffle(volumes)
        keep = set(volumes[: max(1, int(len(volumes) * ratio))])
        paired = [(i, m) for i, m in zip(images, masks) if _volume_id(i) in keep]
        if not paired:
            raise ValueError(f"labeled_ratio={ratio} không giữ lại được lát nào")
        return [list(x) for x in zip(*paired)]

    @staticmethod
    def _undersample_background(images, masks, mask_dir, bg_keep_ratio):
        fg, bg = BHSDLabeledDataset._split_background(images, masks, mask_dir)

        n_keep = int(len(fg) * bg_keep_ratio)
        indices = list(range(len(bg)))
        random.shuffle(indices)  # dùng RNG toàn cục, giống code cũ
        kept_bg = [bg[i] for i in indices[:n_keep]]

        paired = fg + kept_bg
        return [list(x) for x in zip(*paired)] if paired else ([], [])

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, idx: int) -> dict:
        name = self.image_list[idx]
        hu = np.load(os.path.join(self.image_dir, name)).astype(np.float32)
        raw_mask = np.load(os.path.join(self.mask_dir, self.mask_list[idx])).astype(np.int32)

        unknown = []
        if self.cutmix is not None:
            hu, raw_mask, unknown = self.cutmix(name, hu, raw_mask)
        if hasattr(self.transform, "augment_hu"):
            hu = self.transform.augment_hu(hu)

        image = torch.from_numpy(
            stack_windows(hu, self.windows, jitter=self.window_jitter)
        ).float()

        cls_label = np.zeros(self.num_classes_cls, dtype=np.float32)
        for value in np.unique(raw_mask):
            if value > 0:
                cls_label[value - 1] = -1.0 if value in unknown else 1.0

        mask = torch.from_numpy((raw_mask > 0).astype(np.float32)).unsqueeze(0)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return {
            "image": image,                                   # (C,H,W)
            "mask": mask,                                     # (1,H,W)
            "label_classification": torch.from_numpy(cls_label),  # (5,)
            "image_name": name,
        }


def resample_background(dataset, epoch: int) -> None:
    for part in getattr(dataset, "datasets", [dataset]):
        if getattr(part, "resamples_background", False):
            part.resample_background(epoch)


class BHSDUnlabeledDataset(Dataset):
    """Lát cắt không nhãn cho Mean Teacher.

    Trả về hai view của cùng một lát:

    * ``image_teacher`` — chỉ biến đổi không gian
    * ``image_student`` — cùng biến đổi không gian đó, cộng biến đổi cường độ

    Hai view chia sẻ tham số không gian nên pseudo-mask của teacher khớp toạ độ
    với dự đoán của student.
    """

    def __init__(
        self,
        image_dir: str,
        windows: list[str],
        img_size: int = 512,
        spatial: SpatialTransform2D | None = None,
        appearance: AppearanceTransform2D | None = None,
    ):
        self.image_dir = image_dir
        self.windows = windows
        self.img_size = img_size
        self.spatial = spatial or SpatialTransform2D()
        self.appearance = appearance or AppearanceTransform2D()
        self.image_list = _listdir_npy(image_dir)

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, idx: int) -> dict:
        name = self.image_list[idx]
        hu = np.load(os.path.join(self.image_dir, name)).astype(np.float32)

        image = torch.from_numpy(stack_windows(hu, self.windows)).float()
        image = TF.resize(image, [self.img_size, self.img_size], InterpolationMode.BILINEAR)

        params = self.spatial.sample()
        return {
            "image_teacher": self.spatial.apply(image.clone(), params),
            "image_student": self.appearance(self.spatial.apply(image.clone(), params)),
            "image_name": name,
        }
