"""Dataset cho các lát đã được gán nhãn giả (self-training).

Quy trình hai bước, khác hẳn Mean Teacher:

1. ``scripts/generate_pseudo_labels.py`` chạy mô hình đã huấn luyện trên toàn bộ
   ảnh không nhãn, lọc theo độ tin cậy rồi ghi mask giả ra đĩa kèm ``meta.json``.
2. Huấn luyện lại có giám sát trên hợp của dữ liệu thật và dữ liệu gán nhãn giả.

Ưu điểm so với Mean Teacher: nhãn giả cố định và **kiểm tra được bằng mắt** trước
khi huấn luyện. Nhược điểm: sai lầm của mô hình bị đóng băng vào nhãn.

Bố cục thư mục do bước 1 sinh ra::

    pseudo_labeled/
      mask_2d/<stem>_seg.npy    # mask giả nhị phân
      meta.json                 # {"<tên tệp>.npy": {"type": ..., "cls_prob": [...]}}
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .windowing import stack_windows


class BHSDPseudoLabeledDataset(Dataset):
    """Lát không nhãn kèm mask giả đã lọc.

    Args:
        include_negative: giữ các lát được xếp loại "chắc chắn không có tổn
            thương". Chúng giúp hiệu chuẩn nền, nhưng số lượng thường áp đảo nên
            bị lấy mẫu bớt xuống ``max_neg_ratio`` lần số lát dương.
        cls_threshold: ngưỡng biến xác suất phân loại của mô hình thành nhãn giả.
    """

    def __init__(
        self,
        image_dir: str,
        pseudo_mask_dir: str,
        meta_path: str,
        windows: list[str],
        num_classes_cls: int = 5,
        img_size: int = 512,
        transform=None,
        include_negative: bool = True,
        max_neg_ratio: float = 1.0,
        cls_threshold: float = 0.5,
    ):
        self.image_dir = image_dir
        self.pseudo_mask_dir = pseudo_mask_dir
        self.windows = windows
        self.num_classes_cls = num_classes_cls
        self.img_size = img_size
        self.transform = transform
        self.cls_threshold = cls_threshold

        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Không tìm thấy {meta_path}. Chạy scripts/generate_pseudo_labels.py trước."
            )
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)

        positives = [name for name, entry in meta.items() if entry["type"] == "positive"]
        negatives = [name for name, entry in meta.items() if entry["type"] == "negative"]

        if include_negative and negatives:
            limit = int(len(positives) * max_neg_ratio)
            if len(negatives) > limit:
                random.shuffle(negatives)
                negatives = negatives[:limit]
        else:
            negatives = []

        self.files = positives + negatives
        self.meta = {name: meta[name] for name in self.files}
        self.n_positive = len(positives)
        self.n_negative = len(negatives)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        name = self.files[idx]
        stem = name[:-4] if name.endswith(".npy") else name

        hu = np.load(os.path.join(self.image_dir, name)).astype(np.float32)
        if hasattr(self.transform, "augment_hu"):
            hu = self.transform.augment_hu(hu)
        image = torch.from_numpy(stack_windows(hu, self.windows)).float()

        mask_path = os.path.join(self.pseudo_mask_dir, f"{stem}_seg.npy")
        mask = torch.from_numpy(np.load(mask_path).astype(np.float32)).unsqueeze(0)

        cls_prob = np.array(self.meta[name]["cls_prob"], dtype=np.float32)
        cls_label = (cls_prob >= self.cls_threshold).astype(np.float32)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return {
            "image": image,
            "mask": mask,
            "label_classification": torch.from_numpy(cls_label),
            "image_name": name,
        }
