from __future__ import annotations

import pytest
import torch

from ihc.config import Config
from ihc.models.builders import build_model, load_weights, normalise_keys, warm_start
from ihc.models.heads import LesionGuidedClsHead, MultiScaleClsHead, PooledClsHead
from ihc.models.multitask import MultiTaskSegModel

# Bộ mã hoá nhỏ + không tải trọng số ImageNet để test chạy nhanh trên CPU.
BASE = dict(arch="unetpp", encoder="resnet50", encoder_weights=None, in_channels=2)


def _model(**kwargs):
    return MultiTaskSegModel(**{**BASE, **kwargs})


# ── Forward ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls_head", ["smp_aux", "pooled", "multiscale", "lesion_guided"])
@pytest.mark.parametrize("in_channels", [1, 2, 3])
def test_forward_shapes(cls_head, in_channels):
    model = _model(cls_head=cls_head, in_channels=in_channels).eval()
    out = model(torch.randn(2, in_channels, 64, 64))
    assert out.seg.shape == (2, 1, 64, 64)
    assert out.cls.shape == (2, 5)
    assert out.aux == []


def test_output_unpacks_as_tuple():
    """ModelOutput là NamedTuple nên vẫn giải nén được như code cũ."""
    model = _model().eval()
    seg, cls, aux = model(torch.randn(1, 2, 64, 64))
    assert seg.shape == (1, 1, 64, 64) and cls.shape == (1, 5) and aux == []


def test_segmentation_only_mode():
    model = _model(cls_head="none").eval()
    out = model(torch.randn(2, 2, 64, 64))
    assert out.seg.shape == (2, 1, 64, 64)
    assert out.cls is None


@pytest.mark.parametrize("arch", ["unet", "unetpp", "fpn"])
def test_architectures_build(arch):
    out = _model(arch=arch).eval()(torch.randn(1, 2, 64, 64))
    assert out.seg.shape == (1, 1, 64, 64)


def test_invalid_arch_rejected():
    with pytest.raises(ValueError, match="model.arch"):
        _model(arch="vnet")


# ── Đầu phân loại ─────────────────────────────────────────────────────────
def test_smp_aux_head_is_single_linear_layer():
    """Đầu của smp chỉ có 1 lớp Linear (2 tensor) — khác hẳn `pooled`."""
    model = _model(cls_head="smp_aux")
    keys = [k for k in model.state_dict() if "classification_head" in k]
    assert len(keys) == 2
    assert model.cls_head is None


def test_pooled_head_is_two_layer_mlp():
    model = _model(cls_head="pooled")
    n_params = sum(p.numel() for p in model.cls_head.parameters())
    # resnet50: 2048 -> 1024 -> 5
    assert n_params == 2048 * 1024 + 1024 + 1024 * 5 + 5


def test_multiscale_head_uses_last_three_stages():
    head = MultiScaleClsHead([2048, 1024, 512], num_classes=5)
    features = [torch.randn(2, c, 8, 8) for c in (256, 512, 1024, 2048)]
    assert head(features, seg_logits=torch.randn(2, 1, 64, 64)).shape == (2, 5)


def test_pooled_head_ignores_seg_logits():
    """`pooled` không dùng mask; đổi seg_logits không được đổi đầu ra."""
    head = PooledClsHead(64, num_classes=5).eval()
    features = [torch.randn(2, 64, 8, 8)]
    a = head(features, torch.zeros(2, 1, 64, 64))
    b = head(features, torch.ones(2, 1, 64, 64))
    torch.testing.assert_close(a, b)


# ── Lesion-guided: ràng buộc hai chiều ───────────────────────────────────
def test_lesion_guided_head_depends_on_seg_logits():
    head = LesionGuidedClsHead(64, num_classes=5).eval()
    features = [torch.randn(2, 64, 8, 8)]
    a = head(features, torch.full((2, 1, 64, 64), -5.0))
    b = head(features, torch.full((2, 1, 64, 64), 5.0))
    assert not torch.allclose(a, b), "đầu ra phải phụ thuộc vào mask dự đoán"


def test_lesion_guided_gradient_flows_back_into_segmentation():
    """Công thức (3)-(5): gradient của loss phân loại phải chảy về nhánh seg.

    Bài báo nhấn mạnh ràng buộc là **hai chiều** — nếu gradient không về được
    `segmentation_head` thì mask chỉ là tiên nghiệm một chiều, không đúng thiết kế.
    """
    model = _model(cls_head="lesion_guided")
    model.train()
    out = model(torch.randn(2, 2, 64, 64))
    out.cls.sum().backward()

    seg_head_weight = model.seg_model.segmentation_head[0].weight
    assert seg_head_weight.grad is not None
    assert seg_head_weight.grad.abs().sum() > 0


def test_other_heads_do_not_backprop_into_segmentation_head():
    """Đối chứng: `pooled` chỉ đọc đặc trưng bộ mã hoá nên không có đường về."""
    model = _model(cls_head="pooled")
    model.train()
    model(torch.randn(2, 2, 64, 64)).cls.sum().backward()
    assert model.seg_model.segmentation_head[0].weight.grad is None


# ── Lesion-guided: ba biến thể ablation ──────────────────────────────────
def test_lesion_guided_attention_floor_bounds_attention_at_half():
    """Với attention_floor, A' = 0.5 + 0.5*A nên vẫn phụ thuộc seg_logits."""
    head = LesionGuidedClsHead(64, num_classes=5, attention_floor=True).eval()
    features = [torch.randn(2, 64, 8, 8)]
    a = head(features, torch.full((2, 1, 64, 64), -5.0))
    b = head(features, torch.full((2, 1, 64, 64), 5.0))
    assert not torch.allclose(a, b), "đầu ra phải vẫn phụ thuộc vào mask dự đoán"


def test_lesion_guided_layernorm_variant_builds_and_runs():
    model = _model(cls_head="lesion_guided", lesion_guided_norm="layernorm").eval()
    out = model(torch.randn(2, 2, 64, 64))
    assert out.cls.shape == (2, 5)
    norm = model.cls_head.mlp[2]
    assert isinstance(norm, torch.nn.LayerNorm)


def test_lesion_guided_invalid_norm_rejected():
    with pytest.raises(ValueError, match="norm"):
        LesionGuidedClsHead(64, num_classes=5, norm="invalid")


def test_lesion_guided_multiscale_uses_three_stages():
    head = LesionGuidedClsHead([2048, 1024, 512], num_classes=5, multiscale=True)
    features = [torch.randn(2, c, 8, 8) for c in (256, 512, 1024, 2048)]
    out = head(features, seg_logits=torch.randn(2, 1, 64, 64))
    assert out.shape == (2, 5)


def test_lesion_guided_multiscale_builds_via_model():
    model = _model(cls_head="lesion_guided", lesion_guided_multiscale=True).eval()
    out = model(torch.randn(2, 2, 64, 64))
    assert out.cls.shape == (2, 5)


def test_lesion_guided_combined_flags_build_and_run():
    """Cả 3 cờ ablation bật cùng lúc: shape đúng và gradient vẫn về seg head."""
    model = _model(
        cls_head="lesion_guided",
        lesion_guided_attention_floor=True,
        lesion_guided_norm="layernorm",
        lesion_guided_multiscale=True,
    )
    model.train()
    out = model(torch.randn(2, 2, 64, 64))
    assert out.cls.shape == (2, 5)
    out.cls.sum().backward()
    seg_head_weight = model.seg_model.segmentation_head[0].weight
    assert seg_head_weight.grad is not None
    assert seg_head_weight.grad.abs().sum() > 0


# ── Deep supervision ─────────────────────────────────────────────────────
def test_deep_supervision_disabled_by_default():
    """Mặc định phải giống hệt hành vi cũ: không có nhánh phụ."""
    model = _model()
    assert model.aux_keys == [] and len(model.aux_heads) == 0
    model.train()
    assert model(torch.randn(1, 2, 64, 64)).aux == []


def test_deep_supervision_actually_produces_outputs():
    """Bản cũ dùng khoá "2_0"/"3_0" không tồn tại nên aux luôn rỗng; bản mới chạy thật."""
    model = _model(deep_supervision=True)
    assert model.aux_keys == ["x_0_1", "x_0_2", "x_0_3"]
    assert len(model.aux_heads) == 3

    model.train()
    out = model(torch.randn(2, 2, 64, 64))
    assert len(out.aux) == 3
    for aux in out.aux:
        assert aux.shape == (2, 1, 64, 64)  # đã nội suy về độ phân giải đầy đủ


def test_deep_supervision_silent_in_eval_mode():
    model = _model(deep_supervision=True).eval()
    assert model(torch.randn(1, 2, 64, 64)).aux == []


def test_deep_supervision_requires_unetpp():
    with pytest.raises(ValueError, match="chỉ hỗ trợ arch='unetpp'"):
        _model(arch="unet", deep_supervision=True)


# ── build_model từ Config ────────────────────────────────────────────────
def test_build_model_derives_channels_from_windows():
    cfg = Config()
    cfg.model.encoder, cfg.model.encoder_weights = "resnet50", None
    cfg.data.windows = ["brain", "subdural", "bone"]
    model = build_model(cfg)
    assert model(torch.randn(1, 3, 64, 64)).seg.shape == (1, 1, 64, 64)


# ── Nạp checkpoint ───────────────────────────────────────────────────────
def test_normalise_keys_adds_prefix_for_old_phase1_checkpoint():
    old = {"encoder.conv1.weight": torch.zeros(1), "classification_head.3.weight": torch.zeros(1)}
    assert set(normalise_keys(old)) == {
        "seg_model.encoder.conv1.weight",
        "seg_model.classification_head.3.weight",
    }


def test_normalise_keys_leaves_new_checkpoint_untouched():
    new = {"seg_model.encoder.conv1.weight": torch.zeros(1), "cls_head.mlp.1.weight": torch.zeros(1)}
    assert normalise_keys(new) == new


def test_roundtrip_save_and_load():
    src = _model(cls_head="pooled")
    dst = _model(cls_head="pooled")
    report = load_weights(dst, {"model_state_dict": src.state_dict()})
    assert report.missing == [] and report.unexpected == []
    for a, b in zip(src.state_dict().values(), dst.state_dict().values()):
        torch.testing.assert_close(a, b)


def test_warm_start_skips_classification_head(tmp_path):
    """Phase 1 dùng `smp_aux`, Phase 2 dùng `pooled` — đầu phân loại phải bị bỏ."""
    phase1 = _model(cls_head="smp_aux")
    path = tmp_path / "phase1.pth"
    torch.save({"model_state_dict": phase1.state_dict()}, path)

    phase2 = _model(cls_head="pooled")
    encoder_before = phase2.seg_model.encoder.conv1.weight.clone()
    report = warm_start(phase2, str(path))

    assert report.skipped_cls, "phải bỏ qua trọng số đầu phân loại"
    assert all("cls_head" in k for k in report.missing)
    assert not torch.allclose(phase2.seg_model.encoder.conv1.weight, encoder_before)
    torch.testing.assert_close(
        phase2.seg_model.encoder.conv1.weight, phase1.seg_model.encoder.conv1.weight
    )


def test_warm_start_can_keep_the_classification_head(tmp_path):
    phase1, phase2 = _model(cls_head="lesion_guided"), _model(cls_head="lesion_guided")
    path = tmp_path / "phase1.pth"
    torch.save({"model_state_dict": phase1.state_dict()}, path)

    report = warm_start(phase2, str(path), keep_cls_head=True)
    assert not report.skipped_cls and not report.missing
    for a, b in zip(phase1.state_dict().values(), phase2.state_dict().values()):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("cls_head", ["smp_aux", "none"])
def test_keeping_a_classification_head_that_does_not_fit_is_an_error(tmp_path, cls_head):
    path = tmp_path / "phase1.pth"
    torch.save({"model_state_dict": _model(cls_head=cls_head).state_dict()}, path)
    with pytest.raises(ValueError, match="warm_start_cls_head"):
        warm_start(_model(cls_head="lesion_guided"), str(path), keep_cls_head=True)


def test_channel_mismatch_gives_actionable_error(tmp_path):
    """Checkpoint Phase 1 hai kênh không nạp được vào mô hình ba kênh."""
    phase1 = _model(in_channels=2)
    path = tmp_path / "2c.pth"
    torch.save({"model_state_dict": phase1.state_dict()}, path)

    phase2 = _model(in_channels=3)
    with pytest.raises(ValueError, match=r"2 kênh đầu vào nhưng .* 3 kênh"):
        warm_start(phase2, str(path))
