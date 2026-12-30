"""Dự đoán trung bình trên nhiều góc nhìn của cùng một lát."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ihc.engine.views import VIEWS, average_views, warp
from ihc.models.multitask import ModelOutput

SIZE = 96


def _blob(cy=30.0, cx=60.0, width=9.0):
    y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    return torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * width ** 2))[None, None]


class _Pixelwise(nn.Module):
    """Mask là chính ảnh đầu vào; phân loại nhìn nửa trái của ảnh."""

    def __init__(self, with_cls=True):
        super().__init__()
        self.with_cls = with_cls
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        left = images[..., : SIZE // 2].mean((1, 2, 3))
        return ModelOutput(seg=20 * images[:, :1] - 10, aux=[],
                           cls=left[:, None].repeat(1, 5) if self.with_cls else None)


def test_views_start_with_the_untouched_slice():
    assert VIEWS[0] == (1, 0, 1.0)
    assert len(VIEWS) == len(set(VIEWS)) == 6
    image = _blob()
    torch.testing.assert_close(warp(image, *VIEWS[0]), image)


@pytest.mark.parametrize("view", VIEWS)
def test_inverse_warp_brings_a_lesion_back(view):
    image = _blob()
    moved = warp(image, *view)
    assert (warp(moved, *view, inverse=True) - image).abs().max() < 0.02
    if view != VIEWS[0]:
        assert (moved - image).abs().max() > 0.02


def test_average_views_keeps_the_lesion_in_place():
    model, image = _Pixelwise(), _blob()
    seg, _ = average_views(model, image, VIEWS)
    single = torch.sigmoid(model(image).seg)
    assert seg.shape == image.shape and model.calls == len(VIEWS) + 1
    assert (seg - single).abs().max() < 0.1


def test_average_views_averages_the_type_probabilities():
    model, image = _Pixelwise(), _blob()
    _, cls = average_views(model, image, VIEWS)
    expected = torch.stack([torch.sigmoid(model(warp(image, *view)).cls) for view in VIEWS]).mean(0)
    torch.testing.assert_close(cls, expected)


def test_one_view_is_a_plain_forward_pass():
    model, image = _Pixelwise(), _blob()
    seg, cls = average_views(model, image, VIEWS[:1])
    output = model(image)
    assert torch.equal(seg, torch.sigmoid(output.seg)) and torch.equal(cls, torch.sigmoid(output.cls))


def test_average_views_without_a_type_head():
    assert average_views(_Pixelwise(with_cls=False), _blob(), VIEWS)[1] is None
