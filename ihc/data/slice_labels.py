"""Lát CT có nhãn loại máu ở mức lát (RSNA 2019) và mask giả dạng xác suất."""

from __future__ import annotations

import csv
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .bhsd import _listdir_npy
from .cutmix import SliceLabelCutMix
from .preprocessing import unwrap_hu
from .windowing import stack_windows

TYPE_COLUMNS = ("EDH", "IPH", "IVH", "SAH", "SDH")


def read_slice_labels(path: str, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Đọc CSV có các cột ``filename``, 5 loại máu và ``any``.

    Trả về nhãn 5 loại ``(N, 5)`` và cờ có máu ``(N,)``, dạng bool, theo thứ tự ``names``.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        rows = {row["filename"]: row for row in csv.DictReader(handle)}
    unlisted = [name for name in names if name not in rows]
    if unlisted:
        raise ValueError(f"{path} thiếu nhãn của {len(unlisted)} lát, ví dụ {unlisted[0]}")
    types = np.array([[rows[name][column] == "1" for column in TYPE_COLUMNS] for name in names])
    return types, np.array([rows[name]["any"] == "1" for name in names])


def _cycle(pool: list[str], start: int, count: int, seed: str) -> list[str]:
    """``count`` phần tử từ vị trí ``start`` khi đi vòng qua ``pool``, mỗi vòng một thứ tự khác."""
    drawn: list[str] = []
    while pool and len(drawn) < count:
        lap, offset = divmod(start + len(drawn), len(pool))
        order = random.Random(f"{seed}/{lap}").sample(pool, len(pool))
        drawn += order[offset:offset + count - len(drawn)]
    return drawn


class BHSDSliceLabeledDataset(Dataset):
    """Lát không có mask thật, dùng nhãn loại ở mức lát và mask giả của mô hình Pha 1.

    * nhãn ghi không có máu: mask trống
    * có máu và mask giả khoanh được vùng: học mask giả và nhãn loại
    * có máu nhưng mask giả trống: ``has_mask`` bằng 0, chỉ học nhãn loại

    Args:
        pseudo_label_dir: thư mục do ``scripts/generate_pseudo_labels.py`` sinh ra với
            engine ``slice_labels``.
        n_positive, n_negative: số lát có máu và không có máu của mỗi epoch. Các lát được
            lấy xoay vòng, chỉ phụ thuộc ``(seed, epoch)``.
        cutmix_prob: xác suất cắt ghép với một lát ở volume khác. Nhãn loại nhận -1 khi
            không rõ loại đó còn trong lát hay không.
    """

    resamples_background = True

    def __init__(
        self,
        image_dir: str,
        pseudo_label_dir: str,
        slice_labels: str,
        windows: list[str],
        n_positive: int,
        n_negative: int,
        transform=None,
        window_jitter: bool = False,
        cutmix_prob: float = 0.0,
        seed: int = 0,
    ):
        self.image_dir = image_dir
        self.prob_dir = os.path.join(pseudo_label_dir, "prob_2d")
        self.windows = windows
        self.transform = transform
        self.window_jitter = window_jitter
        self.n_positive, self.n_negative, self.seed = n_positive, n_negative, seed

        names = _listdir_npy(image_dir)
        types, blood = read_slice_labels(slice_labels, names)
        area = self._pseudo_areas(pseudo_label_dir, names)
        self.types = dict(zip(names, types))
        self.positives = [name for name, has_blood in zip(names, blood) if has_blood]
        self.negatives = [name for name, has_blood in zip(names, blood) if not has_blood]
        self.blank = set(self.negatives)
        self.unlocated = {name for name in self.positives if area[name] == 0}

        self.cutmix = None
        if cutmix_prob > 0:
            located = [name for name in self.positives if name not in self.unlocated]
            self.cutmix = SliceLabelCutMix(names, located, self.negatives, self.types,
                                           self._load_mask, image_dir, cutmix_prob, windows)
        self.resample_background(0)

    @staticmethod
    def _pseudo_areas(pseudo_label_dir: str, names: list[str]) -> dict[str, int]:
        with open(os.path.join(pseudo_label_dir, "meta.json"), encoding="utf-8") as handle:
            meta = json.load(handle)
        absent = [name for name in names if name not in meta]
        if absent:
            raise ValueError(
                f"{pseudo_label_dir} thiếu mask giả của {len(absent)} lát, ví dụ {absent[0]}. "
                "Chạy lại scripts/generate_pseudo_labels.py."
            )
        return {name: meta[name]["fg_pixels"] for name in names}

    def resample_background(self, epoch: int) -> None:
        self.image_list = [
            name
            for kind, pool, count in (("blood", self.positives, self.n_positive),
                                      ("blank", self.negatives, self.n_negative))
            for name in _cycle(pool, epoch * count, count, f"{self.seed}/{kind}")
        ]

    def _load_mask(self, name: str) -> np.ndarray:
        prob = np.load(os.path.join(self.prob_dir, f"{name[:-4]}_prob.npy")).astype(np.int32)
        return np.zeros_like(prob) if name in self.blank else prob

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, idx: int) -> dict:
        name = self.image_list[idx]
        hu = unwrap_hu(np.load(os.path.join(self.image_dir, name))).astype(np.float32)
        prob, labels = self._load_mask(name), self.types[name].astype(np.float32)
        has_mask = name not in self.unlocated

        if self.cutmix is not None and has_mask:
            hu, prob, labels = self.cutmix(name, hu, prob)
        if hasattr(self.transform, "augment_hu"):
            hu = self.transform.augment_hu(hu)

        image = torch.from_numpy(stack_windows(hu, self.windows, jitter=self.window_jitter)).float()
        mask = torch.from_numpy(prob.astype(np.float32) / 255).unsqueeze(0)
        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return {
            "image": image,                                     # (C,H,W)
            "mask": mask,                                       # (1,H,W), xác suất 0..1
            "has_mask": torch.tensor(float(has_mask)),
            "label_classification": torch.from_numpy(labels),   # (5,), -1 là không rõ
            "image_name": name,
        }
