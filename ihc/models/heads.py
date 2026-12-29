from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PooledClsHead(nn.Module):

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(in_channels // 2, num_classes),
        )

    def forward(self, features: list[torch.Tensor], seg_logits: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.pool(features[-1]))


class MultiScaleClsHead(nn.Module):
    """Gộp đặc trưng ba tầng cuối của bộ mã hoá.

    Tầng sâu mang thông tin loại tổn thương, tầng nông hơn giữ vị trí và ngữ
    cảnh; ghép lại cho bộ phân loại cả hai. Với wide_resnet50_2 (depth 5):
    kênh [2048, 1024, 512] → tổng 3584 → ẩn 896.

    """

    def __init__(self, in_channels: list[int], num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        total = sum(in_channels)
        hidden = max(total // 4, 256)
        self.mlp = nn.Sequential(
            nn.Linear(total, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, features: list[torch.Tensor], seg_logits: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat(
            [self.pool(f).flatten(1) for f in features[-3:]], dim=1
        )
        return self.mlp(pooled)


class LesionGuidedClsHead(nn.Module):
    """Dùng mask xuất huyết dự đoán làm tiên nghiệm chú ý không gian.
    """

    def __init__(
        self,
        in_channels: int | list[int],
        num_classes: int,
        seg_channels: int = 1,
        dropout: float = 0.4,
        hidden: int | None = None,
        attention_floor: bool = True,
        norm: str = "layernorm",
        multiscale: bool = True,
        detach_attention: bool = False,
    ):
        super().__init__()
        self.attention = nn.Conv2d(seg_channels, 1, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.attention_floor = attention_floor
        self.multiscale = multiscale
        self.detach_attention = detach_attention

        channels = in_channels if isinstance(in_channels, list) else [in_channels]
        total = sum(channels)
        self._n_scales = len(channels)
        hidden = hidden or max(total // (4 if multiscale else 2), 256)

        norm_layer: nn.Module
        if norm == "batchnorm":
            norm_layer = nn.BatchNorm1d(hidden)
        elif norm == "layernorm":
            norm_layer = nn.LayerNorm(hidden)
        else:
            raise ValueError(f"norm='{norm}' không hợp lệ; phải là batchnorm|layernorm")

        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(total, hidden),
            norm_layer,
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def _attend(self, feature: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        attention = F.interpolate(
            attention, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.pool(feature * attention).flatten(1)

    def forward(self, features: list[torch.Tensor], seg_logits: torch.Tensor) -> torch.Tensor:
        if self.detach_attention:
            seg_logits = seg_logits.detach()
        attention = torch.sigmoid(self.attention(seg_logits))  # (B,1,H,W)
        if self.attention_floor:
            attention = 0.5 + 0.5 * attention

        scales = features[-self._n_scales:] if self.multiscale else [features[-1]]
        pooled = torch.cat([self._attend(f, attention) for f in scales], dim=1)
        return self.mlp(pooled)


def build_cls_head(
    name: str,
    encoder_channels: list[int],
    num_classes: int,
    seg_channels: int = 1,
    dropout: float = 0.4,
    lesion_guided_attention_floor: bool = False,
    lesion_guided_norm: str = "batchnorm",
    lesion_guided_multiscale: bool = False,
    lesion_guided_detach_attention: bool = False,
) -> nn.Module | None:
    """Dựng đầu phân loại; trả về ``None`` cho ``smp_aux`` và ``none``.

    ``smp_aux`` do thư viện smp tự dựng bên trong mô hình segmentation, còn
    ``none`` là chế độ chỉ segmentation.
    """
    if name in ("smp_aux", "none"):
        return None
    if name == "pooled":
        return PooledClsHead(encoder_channels[-1], num_classes, dropout)
    if name == "multiscale":
        return MultiScaleClsHead(encoder_channels[-3:], num_classes, dropout)
    if name == "lesion_guided":
        channels = encoder_channels[-3:] if lesion_guided_multiscale else encoder_channels[-1]
        return LesionGuidedClsHead(
            channels, num_classes, seg_channels, dropout,
            attention_floor=lesion_guided_attention_floor,
            norm=lesion_guided_norm,
            multiscale=lesion_guided_multiscale,
            detach_attention=lesion_guided_detach_attention,
        )
    raise ValueError(f"model.cls_head='{name}' không hợp lệ")
