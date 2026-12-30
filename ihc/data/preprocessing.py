"""Phần dùng chung của hai script tiền xử lý 3D -> 2D.

``scripts/prepare_labeled_data.py`` và ``scripts/prepare_unlabeled_data.py`` phải
sinh ra lát 2D **cùng hướng và cùng kiểu dữ liệu**, nếu không Pha 2 sẽ ghép dữ
liệu có nhãn với dữ liệu không nhãn lệch nhau mà không báo lỗi. Quy ước chung đặt
ở đây, một chỗ duy nhất.

Hai quy ước:

* **Hướng ảnh — dùng SimpleITK.** ``GetArrayFromImage`` trả ``(z, y, x)`` nên lát
  thứ ``k`` là ``arr[k]``. ``nibabel.get_fdata()`` trả ``(x, y, z)``; lát của nó
  **là transpose** của lát SimpleITK (giá trị giống hệt, hai trục trong mặt
  phẳng hoán đổi). Đã kiểm chứng trên volume thật của BHSD.
* **Kiểu dữ liệu — ``int16``.** Xem :func:`hu_to_int16`.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .windowing import WINDOW_PRESETS


def widest_window_range(jitter_margin: float = 1.10) -> tuple[float, float]:
    """Dải HU rộng nhất mà bất kỳ cấu hình cửa sổ nào còn có thể nhìn thấy.

    Suy ra từ ``WINDOW_PRESETS`` chứ không chép tay, để ai thêm một preset rộng
    hơn thì biên an toàn tự nới theo. ``jitter_margin`` phủ ``data.window_jitter``
    (±10% width, ±5% level trong ``stack_windows``).
    """
    lowers, uppers = [], []
    for width, level in WINDOW_PRESETS.values():
        half = width * jitter_margin / 2.0
        lowers.append(level * 0.95 - half)
        uppers.append(level * 1.05 + half)
    return min(lowers), max(uppers)


def unwrap_hu(hu: np.ndarray) -> np.ndarray:
    """Trả HU về đúng giá trị cho lát bị cuộn vòng 12 bit (nền ngoài vùng quét thành HU cao)."""
    if np.median(hu[:20, :20]) <= 2000:
        return hu
    hu = hu.astype(np.int32)
    return np.where(hu >= 3000, hu - 4096, hu)


def hu_to_int16(hu: np.ndarray, context: str, clipped: Counter | None = None) -> np.ndarray:
    """Lát HU -> ``int16``: nửa dung lượng ``float32``, không đổi đầu vào mô hình.

    HU vốn là số nguyên (đã kiểm trên cả 192 volume có nhãn của BHSD) và cả hai
    dataset đều ``astype(np.float32)`` sau khi load, nên phần lớn phép này là
    trong suốt.

    Ngoại lệ: BHSD có **6 voxel trên 1,68 tỉ** (5 volume) với ``|HU| > 32767`` —
    outlier lẻ, không phải HU vật lý. Chúng bị **clip** về biên ``int16``. Việc
    này không ảnh hưởng đầu vào mô hình vì cửa sổ rộng nhất (``bone``, kể cả
    jitter) đã cắt ở khoảng ``[-900, 1900]``; giá trị nào chạm tới biên ``int16``
    thì mọi cửa sổ đều cắt sẵn. Hàm **kiểm tra thật** bất biến đó thay vì tin vào
    lập luận, và cộng dồn số voxel bị clip vào ``clipped`` để báo cáo.

    Ép kiểu tràn số trong numpy không ném lỗi mà cuộn vòng âm thầm, nên phải clip
    tường minh trước khi ``astype``.
    """
    if not np.all(np.isfinite(hu)):
        raise SystemExit(f"{context}: HU có giá trị NaN/inf")

    rounded = np.rint(hu)
    if not np.array_equal(rounded, hu):
        raise SystemExit(f"{context}: HU không phải số nguyên, ép int16 sẽ mất mát")

    lo16, hi16 = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    n_out = int(((rounded < lo16) | (rounded > hi16)).sum())

    if n_out:
        win_lo, win_hi = widest_window_range()
        if lo16 > win_lo or hi16 < win_hi:
            raise SystemExit(
                f"{context}: biên int16 ([{lo16}, {hi16}]) nằm trong dải cửa sổ "
                f"([{win_lo:.0f}, {win_hi:.0f}]), nên clip sẽ làm đổi đầu vào mô hình. "
                f"Đổi sang int32."
            )
        if clipped is not None:
            clipped["voxels"] += n_out
            clipped["slices"] += 1
        rounded = np.clip(rounded, lo16, hi16)

    return rounded.astype(np.int16)


def format_clip_report(clipped: Counter) -> str:
    """Dòng báo cáo số voxel bị clip; chuỗi rỗng nếu không có voxel nào."""
    if not clipped["voxels"]:
        return ""
    win_lo, win_hi = widest_window_range()
    return (
        f"  clip int16    : {clipped['voxels']} voxel trên {clipped['slices']} lát.\n"
        f"                  Nằm ngoài dải cửa sổ rộng nhất [{win_lo:.0f}, {win_hi:.0f}]\n"
        f"                  nên không đổi đầu vào mô hình."
    )
