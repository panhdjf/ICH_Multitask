"""Mô hình đa nhiệm: một bộ mã hoá dùng chung cho segmentation và classification."""

from __future__ import annotations

from typing import NamedTuple

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import nn

from .heads import build_cls_head

ARCHITECTURES = {
    "unet": smp.Unet,
    "unetpp": smp.UnetPlusPlus,
    "deeplabv3plus": smp.DeepLabV3Plus,
    "fpn": smp.FPN,
}

UNETPP_AUX_BLOCKS = ("x_0_1", "x_0_2", "x_0_3")


class ModelOutput(NamedTuple):
    """Đầu ra chuẩn hoá của mô hình.

    ``cls`` là ``None`` khi chạy chế độ chỉ segmentation; ``aux`` rỗng khi tắt
    deep supervision hoặc khi đang ở chế độ eval.
    """

    seg: torch.Tensor
    cls: torch.Tensor | None
    aux: list[torch.Tensor]


class MultiTaskSegModel(nn.Module):
    """UNet++ (hoặc kiến trúc khác của smp) + một đầu phân loại đa nhãn.
    """

    def __init__(
        self,
        arch: str = "unetpp",
        encoder: str = "tu-wide_resnet50_2",
        in_channels: int = 2,
        seg_classes: int = 1,
        num_classes_cls: int = 5,
        cls_head: str = "smp_aux",
        dropout: float = 0.4,
        encoder_weights: str | None = "imagenet",
        deep_supervision: bool = False,
        lesion_guided_attention_floor: bool = False,
        lesion_guided_norm: str = "batchnorm",
        lesion_guided_multiscale: bool = False,
        lesion_guided_detach_attention: bool = False,
        encoder_drop_path: float = 0.0,
    ):
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"model.arch='{arch}' không hợp lệ")
        if deep_supervision and arch != "unetpp":
            raise ValueError("deep_supervision chỉ hỗ trợ arch='unetpp'")

        self.cls_head_name = cls_head
        self.deep_supervision = deep_supervision

        aux_params = None
        if cls_head == "smp_aux":
            # Giống hệt `multitask_model()` của code cũ — đường dẫn đã sinh ra
            # các con số trong bài báo.
            aux_params = dict(
                pooling="avg", dropout=0.3, activation=None, classes=num_classes_cls
            )

        self.seg_model = ARCHITECTURES[arch](
            encoder_name=encoder,
            encoder_depth=5,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=seg_classes,
            activation=None,
            aux_params=aux_params,
            **({"drop_path_rate": encoder_drop_path} if encoder_drop_path > 0 else {}),
        )

        self.cls_head = build_cls_head(
            cls_head,
            list(self.seg_model.encoder.out_channels),
            num_classes_cls,
            seg_channels=seg_classes,
            dropout=dropout,
            lesion_guided_attention_floor=lesion_guided_attention_floor,
            lesion_guided_norm=lesion_guided_norm,
            lesion_guided_multiscale=lesion_guided_multiscale,
            lesion_guided_detach_attention=lesion_guided_detach_attention,
        )

        self._aux_cache: dict[str, torch.Tensor] = {}
        self.aux_keys: list[str] = []
        self.aux_heads = nn.ModuleList()
        if deep_supervision:
            self._setup_deep_supervision(in_channels, seg_classes)

    # ── Deep supervision ─────────────────────────────────────────────────
    def _setup_deep_supervision(self, in_channels: int, seg_classes: int) -> None:
        blocks = self.seg_model.decoder.blocks
        keys = [k for k in UNETPP_AUX_BLOCKS if k in blocks]
        if not keys:
            raise RuntimeError(
                f"Không tìm thấy khối decoder nào trong {UNETPP_AUX_BLOCKS}; "
                f"khoá hiện có: {list(blocks.keys())}. "
                "Có thể phiên bản segmentation-models-pytorch đã đổi cách đặt tên."
            )

        # Dò số kênh của từng khối bằng một lượt chạy thử.
        channels: dict[str, int] = {}
        handles = [
            blocks[k].register_forward_hook(
                lambda _m, _i, out, key=k: channels.__setitem__(key, out.shape[1])
            )
            for k in keys
        ]
        was_training = self.training
        self.eval()
        with torch.no_grad():
            self.seg_model(torch.zeros(1, in_channels, 64, 64))
        self.train(was_training)
        for h in handles:
            h.remove()

        self.aux_keys = keys
        self.aux_heads = nn.ModuleList(
            [nn.Conv2d(channels[k], seg_classes, kernel_size=1) for k in keys]
        )
        for key in keys:
            blocks[key].register_forward_hook(self._make_cache_hook(key))

    def _make_cache_hook(self, key: str):
        def hook(_module, _inputs, output):
            if self.training:
                self._aux_cache[key] = output

        return hook

    # ── Forward ──────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> ModelOutput:
        self._aux_cache.clear()

        features = self.seg_model.encoder(x)
        decoder_out = self.seg_model.decoder(features)
        seg_logits = self.seg_model.segmentation_head(decoder_out)

        if self.cls_head_name == "none":
            cls_logits = None
        elif self.cls_head_name == "smp_aux":
            cls_logits = self.seg_model.classification_head(features[-1])
        else:
            cls_logits = self.cls_head(list(features), seg_logits)

        aux_logits: list[torch.Tensor] = []
        if self.training and self._aux_cache:
            size = x.shape[-2:]
            for key, head in zip(self.aux_keys, self.aux_heads):
                if key in self._aux_cache:
                    aux = head(self._aux_cache[key])
                    aux_logits.append(
                        F.interpolate(aux, size=size, mode="bilinear", align_corners=False)
                    )

        return ModelOutput(seg=seg_logits, cls=cls_logits, aux=aux_logits)
