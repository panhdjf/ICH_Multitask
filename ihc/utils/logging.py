"""Ghi log ra cả tệp lẫn màn hình."""

from __future__ import annotations

import logging
import os
import sys


def setup_logger(name: str, output_dir: str, filename: str = "train.log") -> logging.Logger:
    """Tạo logger ghi song song vào ``output_dir/filename`` và stdout.

    Gọi lại nhiều lần với cùng ``name`` sẽ không nhân đôi handler — điều này
    quan trọng khi chạy nhiều thí nghiệm trong cùng một tiến trình (ví dụ test).
    """
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    path = os.path.join(output_dir, filename)
    if any(
        isinstance(h, logging.FileHandler) and h.baseFilename == os.path.abspath(path)
        for h in logger.handlers
    ):
        return logger

    formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
    handlers: list[logging.Handler] = [logging.FileHandler(path)]
    if sys.stdout.isatty():
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
