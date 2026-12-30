"""Dự đoán trung bình trên nhiều góc nhìn của cùng một lát."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# (lật ngang: -1 | 1, góc xoay theo độ, hệ số co giãn); góc nhìn đầu là lát gốc
VIEWS = ((1, 0, 1.0), (-1, 0, 1.0), (1, 8, 1.0), (-1, -8, 1.0), (1, 0, 1.1), (-1, 0, 0.9))


def warp(images: torch.Tensor, flip: int, degrees: float, scale: float,
         inverse: bool = False) -> torch.Tensor:
    """Đưa ``images`` sang một góc nhìn; ``inverse`` đưa ngược về lát gốc."""
    if degrees == 0 and scale == 1.0:
        return images.flip(-1) if flip < 0 else images
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    matrix = torch.tensor([[cos * flip, -sin], [sin * flip, cos]], dtype=torch.float64) / scale
    if inverse:
        matrix = torch.linalg.inv(matrix)
    theta = F.pad(matrix, (0, 1)).to(images)[None].expand(len(images), 2, 3)
    return F.grid_sample(
        images, F.affine_grid(theta, images.shape, align_corners=False), mode="bilinear",
        padding_mode="zeros" if inverse else "border", align_corners=False,
    )


@torch.no_grad()
def average_views(model, images: torch.Tensor, views=VIEWS):
    """Xác suất mask ``(B,1,H,W)`` và xác suất loại ``(B,C)`` trung bình trên ``views``."""
    seg, cls = 0.0, None
    for view in views:
        output = model(warp(images, *view))
        seg = seg + warp(torch.sigmoid(output.seg.float()), *view, inverse=True) / len(views)
        if output.cls is not None:
            cls = (0.0 if cls is None else cls) + torch.sigmoid(output.cls.float()) / len(views)
    return seg, cls
