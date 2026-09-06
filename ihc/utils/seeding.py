"""Cố định nguồn ngẫu nhiên để chạy lại cho kết quả giống nhau."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Đặt seed cho ``random``, ``numpy`` và ``torch``.

    ``deterministic=True`` bật ``cudnn.deterministic`` như code cũ. Lưu ý điều
    này chỉ giới hạn tính ngẫu nhiên của cuDNN; thứ tự nạp dữ liệu nhiều tiến
    trình vẫn có thể khác nhau giữa các lần chạy nếu ``num_workers > 0``.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
