"""Tăng cường dữ liệu cho ảnh CT 2D.

Hai nhóm dùng cho hai mục đích khác nhau:

* ``Transform2D`` / ``Transform2DStrong`` — biến đổi đồng bộ ảnh và mask, dùng
  cho dữ liệu có nhãn. ``Transform2D`` là bản đã dùng cho kết quả trong bài báo;
  ``Transform2DStrong`` mạnh hơn (elastic, cutout) nhưng theo ghi chú ở đầu
  ``train_improved_org.py`` thì "quá mạnh", chưa cho kết quả tốt hơn.

* ``SpatialTransform2D`` + ``AppearanceTransform2D`` — dùng cho nhánh
  semi-supervised. Teacher và student phải nhận **cùng một** phép biến đổi
  không gian thì pseudo-mask mới khớp toạ độ với dự đoán của student; chỉ
  student nhận thêm biến đổi cường độ. Vì vậy tham số được lấy mẫu một lần
  (``sample()``) rồi áp cho cả hai view (``apply()``).
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

try:  # elastic deformation là tuỳ chọn
    from scipy.ndimage import gaussian_filter, map_coordinates

    _SCIPY = True
except ImportError:  # pragma: no cover
    _SCIPY = False

from .windowing import augmentation_hu_range


def _resize_pair(image: torch.Tensor, mask: torch.Tensor, size: int):
    image = TF.resize(image, [size, size], InterpolationMode.BILINEAR)
    mask = TF.resize(mask, [size, size], InterpolationMode.NEAREST)
    return image, mask


class Transform2D:
    """Tăng cường cơ bản: lật ngang, xoay ±10°, co giãn 0.9–1.1, nhiễu Gauss.

    Ở chế độ ``eval`` chỉ resize, không tăng cường.
    """

    def __init__(
        self,
        img_size: int = 512,
        mode: str = "eval",
        p_flip: float = 0.5,
        p_rota: float = 0.5,
        p_scale: float = 0.3,
        p_noise: float = 0.3,
        max_angle: float = 10.0,
        scale_range: tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.02,
    ):
        self.img_size = img_size
        self.mode = mode
        self.p_flip = p_flip
        self.p_rota = p_rota
        self.p_scale = p_scale
        self.p_noise = p_noise
        self.max_angle = max_angle
        self.scale_range = scale_range
        self.noise_std = noise_std

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        if self.mode == "train":
            if random.random() < self.p_flip:
                image, mask = TF.hflip(image), TF.hflip(mask)

            if random.random() < self.p_rota:
                angle = random.uniform(-self.max_angle, self.max_angle)
                image = TF.rotate(image, angle=angle,
                                  interpolation=InterpolationMode.BILINEAR, fill=0)
                mask = TF.rotate(mask, angle=angle,
                                 interpolation=InterpolationMode.NEAREST, fill=0)

            if random.random() < self.p_scale:
                scale = random.uniform(*self.scale_range)
                h, w = image.shape[-2:]
                new_hw = [int(h * scale), int(w * scale)]
                image = TF.resize(image, new_hw, InterpolationMode.BILINEAR)
                mask = TF.resize(mask, new_hw, InterpolationMode.NEAREST)
                image = TF.center_crop(image, [h, w])
                mask = TF.center_crop(mask, [h, w])

            if random.random() < self.p_noise:
                image = torch.clamp(image + torch.randn_like(image) * self.noise_std, 0.0, 1.0)

        return _resize_pair(image, mask, self.img_size)


class Transform2DStrong:
    """Bản mạnh hơn: thêm lật dọc, xoay ±20°, elastic và cutout.

    Giữ lại để thử nghiệm; các kết quả trong bài báo **không** dùng bản này.
    """

    def __init__(
        self,
        img_size: int = 512,
        mode: str = "eval",
        p_hflip: float = 0.5,
        p_vflip: float = 0.3,
        p_rota: float = 0.5,
        rot_range: float = 20.0,
        p_scale: float = 0.3,
        scale_range: tuple[float, float] = (0.85, 1.15),
        p_elastic: float = 0.3,
        elastic_alpha: float = 120.0,
        elastic_sigma: float = 10.0,
        p_cutout: float = 0.3,
        cutout_holes: int = 3,
        cutout_max_size: int = 80,
        p_noise: float = 0.3,
        noise_std: float = 0.025,
    ):
        self.img_size = img_size
        self.mode = mode
        self.p_hflip = p_hflip
        self.p_vflip = p_vflip
        self.p_rota = p_rota
        self.rot_range = rot_range
        self.p_scale = p_scale
        self.scale_range = scale_range
        self.p_elastic = p_elastic
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.p_cutout = p_cutout
        self.cutout_holes = cutout_holes
        self.cutout_max_size = cutout_max_size
        self.p_noise = p_noise
        self.noise_std = noise_std

    @staticmethod
    def _elastic(image, mask, alpha, sigma):
        if not _SCIPY:  # pragma: no cover
            return image, mask
        shape = image.shape[-2:]
        dx = gaussian_filter(np.random.rand(*shape) * 2 - 1, sigma) * alpha
        dy = gaussian_filter(np.random.rand(*shape) * 2 - 1, sigma) * alpha
        yy, xx = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        coords = [
            np.clip((yy + dy).ravel(), 0, shape[0] - 1),
            np.clip((xx + dx).ravel(), 0, shape[1] - 1),
        ]

        def _warp(arr, order):
            return np.stack([
                map_coordinates(arr[c], coords, order=order, mode="reflect").reshape(shape)
                for c in range(arr.shape[0])
            ])

        return (
            torch.from_numpy(_warp(image.numpy(), 1)),
            torch.from_numpy(_warp(mask.numpy(), 0)),
        )

    @staticmethod
    def _cutout(image, n_holes, max_size):
        img = image.clone()
        h, w = img.shape[-2:]
        min_size = max(16, max_size // 3)
        for _ in range(n_holes):
            size = random.randint(min_size, max_size)
            y = random.randint(0, max(0, h - size))
            x = random.randint(0, max(0, w - size))
            img[:, y : y + size, x : x + size] = 0.0
        return img

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        if self.mode == "train":
            if random.random() < self.p_hflip:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < self.p_vflip:
                image, mask = TF.vflip(image), TF.vflip(mask)

            if random.random() < self.p_rota:
                angle = random.uniform(-self.rot_range, self.rot_range)
                image = TF.rotate(image, angle=angle,
                                  interpolation=InterpolationMode.BILINEAR, fill=0)
                mask = TF.rotate(mask, angle=angle,
                                 interpolation=InterpolationMode.NEAREST, fill=0)

            if random.random() < self.p_scale:
                scale = random.uniform(*self.scale_range)
                h, w = image.shape[-2:]
                new_h, new_w = int(h * scale), int(w * scale)
                image = TF.resize(image, [new_h, new_w], InterpolationMode.BILINEAR)
                mask = TF.resize(mask, [new_h, new_w], InterpolationMode.NEAREST)
                if new_h < h or new_w < w:
                    pad_h, pad_w = max(0, h - new_h), max(0, w - new_w)
                    padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
                    image, mask = TF.pad(image, padding), TF.pad(mask, padding)
                image = TF.center_crop(image, [h, w])
                mask = TF.center_crop(mask, [h, w])

            if random.random() < self.p_elastic:
                image, mask = self._elastic(image, mask, self.elastic_alpha, self.elastic_sigma)

            if random.random() < self.p_cutout:
                image = self._cutout(image, self.cutout_holes, self.cutout_max_size)

            if random.random() < self.p_noise:
                image = torch.clamp(image + torch.randn_like(image) * self.noise_std, 0.0, 1.0)

        return _resize_pair(image, mask, self.img_size)


class Transform2DCT:
    """Tăng cường ``ct_strong``: ``augment_hu`` áp lên lát HU trước cửa sổ hoá, ``__call__``
    áp một phép affine chung cho ảnh và mask."""

    def __init__(self, img_size: int = 512, mode: str = "eval",
                 hu_range: tuple[float, float] = (-200.0, 400.0)):
        self.hu_range = hu_range
        self.img_size = img_size
        self.mode = mode

    @staticmethod
    def _maybe(p: float, limit: float) -> float:
        return random.uniform(-limit, limit) if random.random() < p else 0.0

    def augment_hu(self, hu: np.ndarray) -> np.ndarray:
        if self.mode != "train":
            return hu
        out = torch.from_numpy(np.clip(hu, *self.hu_range).astype(np.float32))
        out = (out - 35.0) * (1.0 + self._maybe(0.8, 0.12)) + 35.0 + self._maybe(0.8, 4.0)
        if random.random() < 0.25:
            out = TF.gaussian_blur(out[None], kernel_size=5, sigma=random.uniform(0.8, 2.4))[0]
        if random.random() < 0.3:
            out = out + torch.randn_like(out) * random.uniform(0.0, 6.0)
        return out.numpy()

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        if self.mode == "train":
            flip = -1.0 if random.random() < 0.5 else 1.0
            angle = math.radians(self._maybe(0.8, 25.0))
            scale, aspect = math.exp(self._maybe(0.8, 0.22)), math.exp(self._maybe(0.5, 0.08))
            tx, ty = self._maybe(0.5, 0.08), self._maybe(0.5, 0.08)
            c, s = math.cos(angle) / scale, math.sin(angle) / scale
            theta = torch.tensor([[[c * flip * aspect, -s / aspect, tx],
                                   [s * flip * aspect, c / aspect, ty]]], dtype=torch.float32)
            grid = F.affine_grid(theta, (1, 1, *image.shape[-2:]), align_corners=False)
            image = F.grid_sample(image[None], grid, mode="bilinear", align_corners=False)[0].clamp(0.0, 1.0)
            mask = F.grid_sample(mask[None], grid, mode="nearest", align_corners=False)[0]
        return _resize_pair(image, mask, self.img_size)


class SpatialTransform2D:
    """Biến đổi không gian dùng chung cho teacher và student (Mean Teacher).

    ``sample()`` lấy tham số một lần cho mỗi mẫu, ``apply()`` áp cùng tham số
    đó lên từng view. Nếu hai view lệch nhau về không gian thì pseudo-mask của
    teacher không còn khớp với dự đoán của student và consistency loss vô nghĩa.
    """

    def __init__(self, p_flip: float = 0.5, p_rota: float = 0.5, max_angle: float = 15.0):
        self.p_flip = p_flip
        self.p_rota = p_rota
        self.max_angle = max_angle

    def sample(self) -> dict:
        return {
            "do_flip": random.random() < self.p_flip,
            "angle": (
                random.uniform(-self.max_angle, self.max_angle)
                if random.random() < self.p_rota
                else 0.0
            ),
        }

    def apply(self, image: torch.Tensor, params: dict) -> torch.Tensor:
        if params["do_flip"]:
            image = TF.hflip(image)
        if params["angle"] != 0.0:
            image = TF.rotate(image, angle=params["angle"],
                              interpolation=InterpolationMode.BILINEAR, fill=0)
        return image


class AppearanceTransform2D:
    """Biến đổi cường độ chỉ áp cho nhánh student (kiểu FixMatch).

    Không đụng đến toạ độ nên pseudo-mask vẫn khớp.

    Mặc định chỉ jitter độ sáng/tương phản; nhiễu Gauss và CutOut tắt
    (``p_noise=0``, ``p_cutout=0``), muốn bật thì truyền tham số khác.
    """

    def __init__(
        self,
        p_bright: float = 0.5,
        p_noise: float = 0.0,
        p_cutout: float = 0.0,
        brightness_range: tuple[float, float] = (0.7, 1.3),
        shift_range: tuple[float, float] = (-0.1, 0.1),
        noise_std: float = 0.05,
        cutout_ratio: tuple[float, float] = (0.15, 0.25),
    ):
        self.p_bright = p_bright
        self.p_noise = p_noise
        self.p_cutout = p_cutout
        self.brightness_range = brightness_range
        self.shift_range = shift_range
        self.noise_std = noise_std
        self.cutout_ratio = cutout_ratio

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p_bright:
            alpha = random.uniform(*self.brightness_range)
            beta = random.uniform(*self.shift_range)
            image = torch.clamp(image * alpha + beta, 0.0, 1.0)

        if random.random() < self.p_noise:
            image = torch.clamp(image + torch.randn_like(image) * self.noise_std, 0.0, 1.0)

        if random.random() < self.p_cutout:
            h, w = image.shape[-2:]
            ratio = random.uniform(*self.cutout_ratio)
            cut_h, cut_w = int(h * ratio), int(w * ratio)
            y = random.randint(0, h - cut_h)
            x = random.randint(0, w - cut_w)
            image = image.clone()
            image[:, y : y + cut_h, x : x + cut_w] = 0.0

        return image


def build_transform(name: str, img_size: int, mode: str, windows: list[str] | None = None):
    """Chọn pipeline theo ``data.augmentation``; ``mode`` là 'train' hoặc 'eval'."""
    if name == "none":
        return Transform2D(img_size=img_size, mode="eval")
    if name == "basic":
        return Transform2D(img_size=img_size, mode=mode)
    if name == "strong":
        return Transform2DStrong(img_size=img_size, mode=mode)
    if name == "ct_strong":
        hu_range = augmentation_hu_range(windows or ["brain", "subdural"])
        return Transform2DCT(img_size=img_size, mode=mode, hu_range=hu_range)
    raise ValueError(f"data.augmentation='{name}' không hợp lệ")
