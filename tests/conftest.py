"""Fixture dùng chung: bộ dữ liệu BHSD giả, đủ nhỏ để chạy trên CPU.

Dữ liệu thật (BHSD, ~1.671 slice 512×512) không có trên máy phát triển, nên mọi
test dùng slice 64×64 sinh ngẫu nhiên nhưng có cấu trúc giống thật: giá trị HU
trong dải hợp lý, mask nhận giá trị 0..5 (0 = nền, 1..5 = 5 phân nhóm ICH).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
OLD_SL = REPO.parent / "sl-segment"
OLD_SSL = REPO.parent / "code_ssl"

if str(REPO) not in sys.path:  # cho phép `import ihc` mà không cần cài đặt
    sys.path.insert(0, str(REPO))

HU_MIN, HU_MAX = -1000.0, 2000.0


def _load_old_module(path: Path, alias: str):
    """Nạp một module của code cũ theo đường dẫn, dưới một tên riêng.

    Không dùng `sys.path` được: `sl-segment/` và `code_ssl/` có trùng tên module
    (`loss.py`, `model.py`, `metrics.py`) nhưng nội dung khác nhau — chẳng hạn
    `FocalLoss` chỉ có ở bản `sl-segment`. Nếu để cả hai thư mục trên `sys.path`
    thì thư mục nào đứng trước sẽ che thư mục kia, và kết quả test phụ thuộc vào
    thứ tự chạy.
    """
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def old_sl():
    """Các module của `sl-segment/` — nhánh supervised, Phase 1 của bài báo."""
    return SimpleNamespace(
        loss=_load_old_module(OLD_SL / "loss.py", "old_sl_loss"),
        model=_load_old_module(OLD_SL / "model.py", "old_sl_model"),
        metrics=_load_old_module(OLD_SL / "metrics.py", "old_sl_metrics"),
        data=_load_old_module(OLD_SL / "data_ids.py", "old_sl_data_ids"),
    )


@pytest.fixture(scope="session")
def old_ssl():
    """Các module của `code_ssl/` — nhánh semi-supervised."""
    return SimpleNamespace(
        loss=_load_old_module(OLD_SSL / "loss.py", "old_ssl_loss"),
        model=_load_old_module(OLD_SSL / "model.py", "old_ssl_model"),
        metrics=_load_old_module(OLD_SSL / "metrics.py", "old_ssl_metrics"),
        data=_load_old_module(OLD_SSL / "data_ssl.py", "old_ssl_data"),
        ema=_load_old_module(OLD_SSL / "ema.py", "old_ssl_ema"),
    )


def _make_slice(rng: np.random.Generator, size: int, foreground: bool):
    """Sinh một lát cắt CT giả (HU) và mask phân nhóm tương ứng."""
    hu = rng.uniform(-100.0, 100.0, size=(size, size)).astype(np.float32)
    # vành sọ: HU cao ở viền
    hu[:3, :] = hu[-3:, :] = hu[:, :3] = hu[:, -3:] = 1200.0
    mask = np.zeros((size, size), dtype=np.int32)

    if foreground:
        subtype = int(rng.integers(1, 6))  # 1..5
        y, x = rng.integers(8, size - 20, size=2)
        h, w = rng.integers(6, 14, size=2)
        mask[y : y + h, x : x + w] = subtype
        hu[y : y + h, x : x + w] = rng.uniform(55.0, 85.0, size=(h, w))  # máu tụ

    return hu, mask


def _write_split(root: Path, n_fg: int, n_bg: int, size: int, seed: int):
    img_dir, msk_dir = root / "ct_2d", root / "mask_2d"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Tên file xen kẽ fg/bg để `sorted()` không gom nhóm — giống dữ liệu thật.
    flags = [True] * n_fg + [False] * n_bg
    rng.shuffle(flags)
    for i, is_fg in enumerate(flags):
        hu, mask = _make_slice(rng, size, is_fg)
        name = f"slice_{i:04d}.npy"
        np.save(img_dir / name, hu)
        np.save(msk_dir / name, mask)
    return img_dir, msk_dir


@pytest.fixture(scope="session")
def img_size() -> int:
    return 64


@pytest.fixture(scope="session")
def fake_bhsd(tmp_path_factory, img_size):
    """Bộ BHSD giả: train (20 fg / 16 bg), test (8 fg / 10 bg), unlabeled (24)."""
    root = tmp_path_factory.mktemp("bhsd")
    _write_split(root / "train2D", n_fg=20, n_bg=16, size=img_size, seed=0)
    _write_split(root / "test2D", n_fg=8, n_bg=10, size=img_size, seed=1)

    unlabeled = root / "unlabeled2D" / "ct_2d"
    unlabeled.mkdir(parents=True)
    rng = np.random.default_rng(2)
    for i in range(24):
        hu, _ = _make_slice(rng, img_size, foreground=bool(i % 2))
        np.save(unlabeled / f"u_{i:04d}.npy", hu)

    return root


@pytest.fixture(scope="session")
def hu_slice(img_size) -> np.ndarray:
    """Một lát HU cố định, phủ toàn dải giá trị — dùng cho test windowing."""
    rng = np.random.default_rng(1234)
    hu = rng.uniform(HU_MIN, HU_MAX, size=(img_size, img_size)).astype(np.float32)
    # cắm sẵn vài giá trị mốc để kiểm tra clip
    hu[0, 0], hu[0, 1], hu[0, 2] = HU_MIN, 0.0, HU_MAX
    return hu
