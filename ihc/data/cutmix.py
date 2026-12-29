"""Cắt ghép hai lát CT của hai volume khác nhau, canh theo khung đầu."""

from __future__ import annotations

import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .windowing import augmentation_hu_range

CANDIDATES = 8
FOREGROUND_SHARE = 0.75
MIN_SHARE, MIN_AREA = 0.25, 400 / 512 ** 2


def head_box(slices) -> tuple[int, int, int, int]:
    """Khung ``(y0, x0, y1, x1)`` của vật thể lớn nhất (đầu) khi chồng mọi lát của một volume."""
    step = max(1, slices[0].shape[0] // 128)
    body = np.zeros_like(slices[0][::step, ::step], dtype=bool)
    for hu in slices:
        small = hu[::step, ::step]
        body |= ndimage.binary_opening((small > -200) & (small < 3000))
    labels, count = ndimage.label(body)
    if count == 0:
        return 0, 0, *slices[0].shape
    y, x = np.where(labels == np.bincount(labels.ravel())[1:].argmax() + 1)
    return (int(y.min() * step), int(x.min() * step),
            int((y.max() + 1) * step), int((x.max() + 1) * step))


def align(hu, mask, box, target_box, shape, flip: bool, hu_range=(-200.0, 400.0)):
    """Dời, co giãn (và lật ngang) một lát để khung đầu ``box`` trùng ``target_box``."""
    def centre_size(b, size):
        low, high = 2 * np.array(b[:2]) / size - 1, 2 * np.array(b[2:]) / size - 1
        return (low + high) / 2, high - low

    (cy, cx), (h, w) = centre_size(box, hu.shape)
    (ty, tx), (th, tw) = centre_size(target_box, shape)
    ry, rx = h / th, (-1 if flip else 1) * w / tw
    theta = torch.tensor([[[rx, 0, cx - rx * tx], [0, ry, cy - ry * ty]]], dtype=torch.float32)
    grid = F.affine_grid(theta, (1, 1, *shape), align_corners=False)
    hu = torch.from_numpy(np.clip(hu, *hu_range).astype(np.float32))[None, None]
    mask = torch.from_numpy(mask.astype(np.float32))[None, None]
    return (F.grid_sample(hu, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0].numpy(),
            F.grid_sample(mask, grid, mode="nearest", align_corners=False)[0, 0].numpy().astype(np.int32))


def random_region(shape, box) -> np.ndarray:
    """Vùng được thay (mảng bool): nửa đầu theo một đường cắt bất kỳ, hoặc một khung chữ nhật."""
    y0, x0, y1, x1 = box
    v = ((np.arange(shape[0]) + 0.5) * 2 - (y0 + y1)) / (y1 - y0)
    u = ((np.arange(shape[1]) + 0.5) * 2 - (x0 + x1)) / (x1 - x0)
    if random.random() < 0.5:
        angle = random.uniform(0, 2 * math.pi)
        return (math.cos(angle) * (u[None] - random.uniform(-0.3, 0.3))
                + math.sin(angle) * (v[:, None] - random.uniform(-0.3, 0.3))) > 0
    half_w, half_h = random.uniform(0.35, 0.75), random.uniform(0.35, 0.75)
    cx, cy = random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6)
    return (np.abs(u[None] - cx) < half_w) & (np.abs(v[:, None] - cy) < half_h)


def leftover_types(mixed, base, partner) -> list[int]:
    """Các loại máu chỉ còn sót một mẩu quá nhỏ sau khi ghép."""
    flagged = []
    for value in np.unique(mixed[mixed > 0]):
        left = int((mixed == value).sum())
        whole = max(int((base == value).sum()), int((partner == value).sum()))
        if left < MIN_SHARE * whole and left < MIN_AREA * mixed.size:
            flagged.append(int(value))
    return flagged


class SliceCutMix:
    """Bộ cắt ghép cho tập train.

    Args:
        foreground, background: các cặp ``(ảnh, mask)`` có máu và không có máu của
            **toàn bộ** tập train, kể cả lát nền không được chọn vào epoch.
        prob: xác suất một lát bị ghép.
    """

    def __init__(self, foreground, background, image_dir: str, mask_dir: str, prob: float,
                 windows: list[str] = ("brain", "subdural")):
        self.pools = (foreground, background or foreground)
        self.image_dir, self.mask_dir, self.prob = image_dir, mask_dir, prob
        self.hu_range = augmentation_hu_range(list(windows))
        volumes: dict[str, list[str]] = {}
        for image, _ in sorted(foreground + background):
            volumes.setdefault(image.rsplit("_", 1)[0], []).append(image)
        self.volume, self.height, self.boxes = {}, {}, {}
        for volume, images in volumes.items():
            self.boxes[volume] = head_box([self._load(image_dir, image) for image in images])
            for i, image in enumerate(images):
                self.volume[image], self.height[image] = volume, i / max(1, len(images) - 1)

    @staticmethod
    def _load(folder, name):
        return np.load(os.path.join(folder, name))

    def partner(self, image: str):
        """Cặp ``(ảnh, mask)`` để ghép vào ``image``; ``None`` nếu chỉ bốc trúng cùng volume."""
        drawn = [random.choice(self.pools[random.random() >= FOREGROUND_SHARE]) for _ in range(CANDIDATES)]
        others = [pair for pair in drawn if self.volume[pair[0]] != self.volume[image]]
        return min(others, key=lambda pair: abs(self.height[pair[0]] - self.height[image]), default=None)

    def __call__(self, image: str, hu: np.ndarray, mask: np.ndarray):
        """Trả về ``(hu, mask, các loại không rõ nhãn)``."""
        if random.random() >= self.prob or (pair := self.partner(image)) is None:
            return hu, mask, []
        box = self.boxes[self.volume[image]]
        other_hu, other_mask = align(
            self._load(self.image_dir, pair[0]), self._load(self.mask_dir, pair[1]),
            self.boxes[self.volume[pair[0]]], box, hu.shape,
            flip=random.random() < 0.5, hu_range=self.hu_range)
        region = random_region(hu.shape, box)
        mixed = np.where(region, other_mask, mask)
        return np.where(region, other_hu, hu), mixed, leftover_types(mixed, mask, other_mask)
