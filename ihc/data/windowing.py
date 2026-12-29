"""Cửa sổ HU (CT windowing): ánh xạ dải Hounsfield Unit về [0,1].

Ảnh CT lưu giá trị HU trải trên dải rất rộng (khoảng -1000 đến 3000), vượt xa
dải hiển thị 8-bit. Bác sĩ đọc phim bằng cách chọn "cửa sổ" — một khoảng HU
được kéo giãn ra toàn dải hiển thị, làm nổi bật một loại mô nhất định.

Mỗi preset trở thành một kênh đầu vào của mô hình. Bài báo dùng
``["brain", "subdural"]`` (2 kênh) sau khi khảo sát 5 cấu hình (Bảng 2).
"""

from __future__ import annotations

import numpy as np

# tên preset -> (window_width, window_level)
WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "brain": (80.0, 40.0),
    "subdural": (200.0, 80.0),
    "subdural_2": (150.0, 75.0),
    "bone": (2500.0, 500.0),
}


def apply_window(image: np.ndarray, window_width: float, window_level: float) -> np.ndarray:
    """Chuyển một lát HU (H,W) sang [0,1] theo cửa sổ cho trước.

    Cắt về
    ``[level - width/2, level + width/2]`` rồi chuẩn hóa tuyến tính.
    """
    lower = window_level - window_width / 2.0
    image = np.clip(image, lower, window_level + window_width / 2.0)
    return ((image - lower) / window_width).astype(np.float32)


def resolve_windows(names: list[str]) -> list[tuple[float, float]]:
    """Đổi danh sách tên preset sang danh sách (width, level)."""
    unknown = [n for n in names if n not in WINDOW_PRESETS]
    if unknown:
        raise ValueError(
            f"Preset cửa sổ không tồn tại: {unknown}. "
            f"Hợp lệ: {sorted(WINDOW_PRESETS)}"
        )
    return [WINDOW_PRESETS[n] for n in names]


def augmentation_hu_range(names: list[str]) -> tuple[float, float]:
    """Dải HU ``(thấp, cao)`` phủ hết các cửa sổ đã chọn, kể cả khi nhiễu cửa sổ."""
    params = resolve_windows(names)
    return (
        min(-200.0, *(0.95 * level - 0.55 * width for width, level in params)),
        max(400.0, *(1.05 * level + 0.55 * width for width, level in params)),
    )


def stack_windows(
    hu: np.ndarray,
    names: list[str],
    jitter: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Xếp chồng các cửa sổ thành ảnh nhiều kênh (C,H,W), C = len(names).

    Args:
        hu: lát cắt (H,W) theo đơn vị HU.
        names: danh sách preset, thứ tự quyết định thứ tự kênh.
        jitter: nhiễu ngẫu nhiên tham số cửa sổ (±10% width, ±5% level) —
            tương ứng ``window_aug`` của ``BHSDDataset`` cũ. Chỉ dùng khi train.
        rng: nguồn ngẫu nhiên; mặc định dùng bộ sinh toàn cục của numpy.
    """
    params = resolve_windows(names)
    if jitter:
        rng = rng or np.random.default_rng()
        params = [
            (w * rng.uniform(0.90, 1.10), l * rng.uniform(0.95, 1.05))
            for w, l in params
        ]
    return np.stack([apply_window(hu, w, l) for w, l in params], axis=0)
