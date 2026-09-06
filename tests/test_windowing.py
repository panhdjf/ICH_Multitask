from __future__ import annotations

import numpy as np
import pytest

from ihc.data.windowing import (
    WINDOW_PRESETS,
    apply_window,
    resolve_windows,
    stack_windows,
)


def test_presets_match_paper():
    """Bảng 2 của bài báo: Brain (c=40,w=80), Subdural (c=80,w=200), Bone (c=500,w=2500)."""
    assert WINDOW_PRESETS["brain"] == (80.0, 40.0)
    assert WINDOW_PRESETS["subdural"] == (200.0, 80.0)
    assert WINDOW_PRESETS["bone"] == (2500.0, 500.0)
    assert WINDOW_PRESETS["subdural_2"] == (150.0, 75.0)


# np.clip ép cận trên (float64) vào mảng float32 nên giá trị sát biên có thể
# vượt 1.0 khoảng 1e-7. Code cũ có đúng hiện tượng này; giữ nguyên phép tính
# để bảo toàn tương đương bit-for-bit thay vì thêm một lần clip nữa.
FLOAT32_SLACK = 1e-6


def test_output_range_and_clipping(hu_slice):
    out = apply_window(hu_slice, 80.0, 40.0)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0 + FLOAT32_SLACK
    # cửa sổ brain: [0, 80] HU -> HU=-1000 về 0, HU=2000 về 1, HU=0 về 0
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 2] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(0.0)


def test_midpoint_maps_to_half():
    """Giá trị đúng tâm cửa sổ phải ra 0.5."""
    hu = np.array([[40.0]], dtype=np.float32)
    assert apply_window(hu, 80.0, 40.0)[0, 0] == pytest.approx(0.5)


def test_stack_windows_channel_count_and_order(hu_slice):
    out = stack_windows(hu_slice, ["brain", "subdural"])
    assert out.shape == (2, *hu_slice.shape)
    np.testing.assert_array_equal(out[0], apply_window(hu_slice, 80.0, 40.0))
    np.testing.assert_array_equal(out[1], apply_window(hu_slice, 200.0, 80.0))

    # đảo thứ tự thì kênh cũng đảo theo
    swapped = stack_windows(hu_slice, ["subdural", "brain"])
    np.testing.assert_array_equal(swapped[0], out[1])


@pytest.mark.parametrize("names", [["brain"], ["brain", "subdural"], ["brain", "subdural", "bone"]])
def test_channel_count_follows_config(hu_slice, names):
    assert stack_windows(hu_slice, names).shape[0] == len(names)


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="Preset cửa sổ không tồn tại"):
        resolve_windows(["brain", "lung"])


def test_jitter_perturbs_within_bounds(hu_slice):
    """window_jitter đổi kết quả nhưng vẫn nằm trong [0,1] — và không crash.

    Bản cũ (`BHSDDataset(window_aug=True)`) luôn ném UnboundLocalError vì biến
    `bonew` chỉ được gán ở nhánh else, nên tính năng này chưa từng chạy được.
    """
    rng = np.random.default_rng(0)
    jittered = stack_windows(hu_slice, ["brain", "subdural"], jitter=True, rng=rng)
    plain = stack_windows(hu_slice, ["brain", "subdural"])

    assert jittered.shape == plain.shape
    assert jittered.min() >= 0.0 and jittered.max() <= 1.0 + FLOAT32_SLACK
    assert not np.allclose(jittered, plain)


def test_matches_old_implementation(hu_slice, old_sl):
    """Tương đương bit-for-bit với `sl-segment/data_ids.py:apply_window`."""
    for width, level in WINDOW_PRESETS.values():
        np.testing.assert_array_equal(
            apply_window(hu_slice, width, level),
            old_sl.data.apply_window(hu_slice, width, level),
        )
