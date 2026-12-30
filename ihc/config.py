"""Schema cấu hình cho toàn bộ thí nghiệm.

Mọi thí nghiệm được mô tả bằng một file YAML. File con kế thừa file cha qua
khóa `_base_`, và giá trị nào khai báo lại sẽ đè lên giá trị kế thừa (merge sâu
theo từng khóa, không thay cả nhánh).

    cfg = load_config("configs/model_base.yaml")
    cfg = load_config("configs/base.yaml", overrides=["optim.lr=1e-4"])
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

# ── Giá trị hợp lệ ────────────────────────────────────────────────────────
ARCHS = ("unet", "unetpp", "deeplabv3plus", "fpn")
ENCODERS = ("resnet50", "resnext50_32x4d", "tu-wide_resnet50_2", "efficientnet-b4")
CLS_HEADS = ("smp_aux", "pooled", "multiscale", "lesion_guided", "none")
AUGMENTATIONS = ("none", "basic", "strong", "ct_strong")
SEG_LOSSES = ("dice", "bce_dice", "focal_dice", "bce_tversky")
CLS_LOSSES = ("bce_pos_weight", "class_balanced_focal", "none")
WEIGHTINGS = ("fixed", "uncertainty")
CONSISTENCIES = ("masked_bce", "mse")
ENGINES = ("supervised", "meanteacher", "self_training", "slice_labels")


@dataclass
class WandbConfig:
    enabled: bool = False
    project: str = "ihc"
    run_name: str | None = None


@dataclass
class ExperimentConfig:
    name: str = "unnamed"
    seed: int = 1234
    output_dir: str = "./runs/unnamed"
    engine: str = "supervised"
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class DataConfig:
    root: str = ""
    train_images: str = "train2D/ct_2d"
    train_masks: str = "train2D/mask_2d"
    val_images: str = "test2D/ct_2d"
    val_masks: str = "test2D/mask_2d"
    unlabeled_images: str | None = None
    # CSV nhãn loại máu ở mức lát cho `unlabeled_images`: các cột filename, EDH, IPH,
    # IVH, SAH, SDH, any (engine slice_labels).
    slice_labels: str | None = None

    # Danh sách preset cửa sổ HU; độ dài quyết định số kênh đầu vào.
    # Bài báo dùng ["brain", "subdural"] (2 kênh).
    windows: list[str] = field(default_factory=lambda: ["brain", "subdural"])
    window_jitter: bool = False  # `window_aug` của BHSDDataset cũ

    img_size: int = 512
    num_classes_cls: int = 5

    # only_foreground=True giữ toàn bộ slice có tổn thương + `bg_keep_ratio`
    # lần số đó slice nền lấy ngẫu nhiên (BHSDDataset cũ: 1114 fg + 557 bg).
    only_foreground: bool = True
    bg_keep_ratio: float = 0.5
    bg_resample_each_epoch: bool = False
    cutmix_prob: float = 0.0

    # Tỉ lệ volume dùng làm dữ liệu có nhãn (thí nghiệm ít nhãn).
    # Cắt ở mức volume, không ở mức lát, để tránh rò rỉ giữa train và val.
    labeled_ratio: float = 1.0
    split_seed: int = 42

    augmentation: str = "basic"
    num_workers: int = 2
    # Nếu None, dùng chung num_workers. Đặt 0 để tránh deadlock fork worker
    # khi validation chạy ngay sau train trong cùng epoch (đã gặp thực tế).
    val_num_workers: int | None = None

    @property
    def in_channels(self) -> int:
        return len(self.windows)


@dataclass
class LesionGuidedConfig:
    """Ba biến thể của `LesionGuidedClsHead`, mặc định giữ hành vi cũ.

    Xem `ihc/models/heads.py::LesionGuidedClsHead` để biết chi tiết từng cờ.
    """

    attention_floor: bool = False   # A' = 0.5 + 0.5*A thay vì A thuần
    norm: str = "batchnorm"         # "batchnorm" | "layernorm"
    multiscale: bool = False        # pool attention trên 3 tầng cuối thay vì 1
    detach_attention: bool = False


@dataclass
class ModelConfig:
    arch: str = "unetpp"
    encoder: str = "tu-wide_resnet50_2"
    encoder_weights: str | None = "imagenet"
    encoder_drop_path: float = 0.0
    seg_classes: int = 1
    cls_head: str = "smp_aux"
    dropout: float = 0.4
    deep_supervision: bool = False
    lesion_guided: LesionGuidedConfig = field(default_factory=LesionGuidedConfig)
    # Nạp trọng số Phase 1 vào student + teacher (Phase 2 warm-start).
    warm_start: str | None = None
    warm_start_cls_head: bool = False  # nạp cả đầu phân loại của Phase 1
    resume: str | None = None


@dataclass
class WeightingConfig:
    type: str = "fixed"
    alpha: float = 0.7  # trọng số nhánh segmentation khi type="fixed"


@dataclass
class LossConfig:
    segmentation: str = "bce_dice"
    classification: str = "bce_pos_weight"
    weighting: WeightingConfig = field(default_factory=WeightingConfig)
    # pos_weight = clamp(n_neg / n_pos, max=pos_weight_clamp); null = không chặn
    pos_weight_clamp: float | None = 10.0
    # Đếm nhãn từ train loader thay vì dùng hằng số của BHSD.
    pos_weight_from_data: bool = False
    focal_gamma: float = 2.0
    # Hệ số phụ khi deep_supervision bật: loss = a*main + (1-a)*aux
    deep_supervision_weight: float = 0.6
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    dice_empty_smooth: float | None = None


@dataclass
class SchedulerConfig:
    type: str = "cosine_warmup"  # cosine_warmup | cosine_warm_restarts | none
    warmup_epochs: int = 5
    warmup_first_epoch: bool = False
    eta_min: float = 1e-6
    t_0: int = 10  # cho cosine_warm_restarts
    t_mult: int = 2


@dataclass
class OptimConfig:
    name: str = "adam"
    lr: float = 5e-4
    weight_decay: float = 1e-5
    no_decay_norm_bias: bool = False
    encoder_lr_scale: float = 1.0
    grad_clip: float = 5.0
    amp: bool = True
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 8
    mini_batch: int = 32  # batch hiệu dụng qua gradient accumulation
    val_batch_size: int = 16
    patience: int = 20
    save_every: int = 10
    select_f1_weight: float = 0.5
    # Số epoch cuối được lấy trung bình trọng số, ghi vào averaged.pth; 0 = tắt.
    average_last: int = 0

    @property
    def accum_steps(self) -> int:
        return max(1, self.mini_batch // self.batch_size)


@dataclass
class SSLConfig:
    ema_decay: float = 0.999
    lambda_u: float = 1.0
    rampup_epochs: int = 5
    fixmatch_tau: float = 0.8
    consistency: str = "masked_bce"
    batch_size_unlabeled: int = 4

    # ── Pseudo-label sinh ngoại tuyến (engine self_training và slice_labels) ──
    pseudo_label_dir: str | None = None
    # Bộ lọc ba mức: chấp nhận là DƯƠNG nếu max(prob) >= tau_pos, là ÂM nếu
    # max(prob) < tau_neg, còn ở giữa thì loại vì không đủ chắc chắn.
    pseudo_tau_pos: float = 0.8
    pseudo_tau_neg: float = 0.2
    pseudo_min_fg_pixels: int = 10
    pseudo_include_negative: bool = True
    pseudo_max_neg_ratio: float = 1.0
    pseudo_cls_threshold: float = 0.5


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)

    def validate(self) -> None:
        _check(self.experiment.engine, ENGINES, "experiment.engine")
        _check(self.model.arch, ARCHS, "model.arch")
        _check(self.model.encoder, ENCODERS, "model.encoder")
        _check(self.model.cls_head, CLS_HEADS, "model.cls_head")
        _check(
            self.model.lesion_guided.norm, ("batchnorm", "layernorm"),
            "model.lesion_guided.norm",
        )
        _check(self.data.augmentation, AUGMENTATIONS, "data.augmentation")
        _check(self.loss.segmentation, SEG_LOSSES, "loss.segmentation")
        _check(self.loss.classification, CLS_LOSSES, "loss.classification")
        _check(self.loss.weighting.type, WEIGHTINGS, "loss.weighting.type")
        _check(self.ssl.consistency, CONSISTENCIES, "ssl.consistency")

        if not self.data.windows:
            raise ValueError("data.windows không được rỗng")
        if not 0.0 <= self.data.cutmix_prob <= 1.0:
            raise ValueError(f"data.cutmix_prob phải trong [0, 1], nhận {self.data.cutmix_prob}")
        if self.data.cutmix_prob > 0 and (
            self.loss.classification == "class_balanced_focal" or self.loss.pos_weight_from_data
        ):
            raise ValueError(
                "data.cutmix_prob cần loss.classification='bce_pos_weight' "
                "và loss.pos_weight_from_data=false"
            )
        if not 0.0 <= self.model.encoder_drop_path < 1.0:
            raise ValueError(
                f"model.encoder_drop_path phải trong [0, 1), nhận {self.model.encoder_drop_path}"
            )
        if self.model.encoder_drop_path > 0 and not self.model.encoder.startswith("tu-"):
            raise ValueError("model.encoder_drop_path chỉ hỗ trợ encoder 'tu-*'")
        if self.loss.dice_empty_smooth is not None:
            if self.loss.dice_empty_smooth <= 0:
                raise ValueError("loss.dice_empty_smooth phải > 0")
            if self.loss.segmentation not in ("bce_dice", "bce_tversky"):
                raise ValueError(
                    "loss.dice_empty_smooth chỉ hỗ trợ loss.segmentation "
                    "'bce_dice' hoặc 'bce_tversky'"
                )
        if self.optim.encoder_lr_scale <= 0:
            raise ValueError(
                f"optim.encoder_lr_scale phải > 0, nhận {self.optim.encoder_lr_scale}"
            )
        if not 0.0 <= self.train.select_f1_weight <= 1.0:
            raise ValueError(
                f"train.select_f1_weight phải trong [0, 1], nhận {self.train.select_f1_weight}"
            )
        if not 0 <= self.train.average_last <= self.train.epochs:
            raise ValueError(
                f"train.average_last phải trong [0, train.epochs], nhận {self.train.average_last}"
            )
        if self.train.average_last > 0:
            if self.experiment.engine == "meanteacher":
                raise ValueError("train.average_last không hỗ trợ engine 'meanteacher'")
            if self.train.patience < self.train.epochs:
                raise ValueError("train.average_last cần train.patience >= train.epochs")
        if self.train.mini_batch % self.train.batch_size != 0:
            raise ValueError(
                f"train.mini_batch ({self.train.mini_batch}) phải chia hết cho "
                f"train.batch_size ({self.train.batch_size})"
            )
        if self.experiment.engine != "supervised" and not self.data.unlabeled_images:
            raise ValueError(
                f"engine '{self.experiment.engine}' cần data.unlabeled_images"
            )
        if self.experiment.engine == "slice_labels":
            if not self.data.slice_labels:
                raise ValueError("engine 'slice_labels' cần data.slice_labels")
            if not self.ssl.pseudo_label_dir:
                raise ValueError("engine 'slice_labels' cần ssl.pseudo_label_dir")
            if self.loss.classification != "bce_pos_weight":
                raise ValueError("engine 'slice_labels' cần loss.classification='bce_pos_weight'")
        if self.model.cls_head == "none" and self.loss.classification != "none":
            raise ValueError(
                "model.cls_head='none' thì loss.classification cũng phải là 'none'"
            )

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)


def _check(value: str, allowed: tuple[str, ...], where: str) -> None:
    if value not in allowed:
        raise ValueError(f"{where}='{value}' không hợp lệ; phải thuộc {list(allowed)}")


# ── Nạp YAML ──────────────────────────────────────────────────────────────
def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Đọc YAML (kèm chuỗi kế thừa `_base_`) và trả về Config đã kiểm tra."""
    raw = _load_with_bases(Path(path), seen=[])
    for item in overrides or []:
        _apply_override(raw, item)
    cfg = _from_dict(Config, raw)
    cfg.validate()
    return cfg


def _load_with_bases(path: Path, seen: list[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(p.name for p in [*seen, path])
        raise ValueError(f"Vòng lặp _base_ trong config: {chain}")
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy config: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base_ref = data.pop("_base_", None)
    if base_ref is None:
        return data

    merged: dict[str, Any] = {}
    for ref in [base_ref] if isinstance(base_ref, str) else base_ref:
        merged = _deep_merge(merged, _load_with_bases(path.parent / ref, [*seen, path]))
    return _deep_merge(merged, data)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_override(raw: dict[str, Any], item: str) -> None:
    """Áp một override dạng `a.b.c=value`; value được parse như YAML."""
    if "=" not in item:
        raise ValueError(f"Override phải có dạng khóa=giá_trị, nhận được: {item!r}")
    dotted, value = item.split("=", 1)
    node = raw
    parts = dotted.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Override {item!r}: '{part}' không phải nhánh lồng nhau")
    node[parts[-1]] = yaml.safe_load(value)


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    kwargs: dict[str, Any] = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(
                f"Khóa lạ '{key}' cho {cls.__name__}; hợp lệ: {sorted(known)}"
            )
        target = known[key].type
        if isinstance(value, dict) and is_dataclass(_resolve(target)):
            kwargs[key] = _from_dict(_resolve(target), value)
        else:
            kwargs[key] = _coerce(value, target, f"{cls.__name__}.{key}")
    return cls(**kwargs)


def _coerce(value: Any, annotation: Any, where: str) -> Any:
    """Ép giá trị về đúng kiểu khai báo của trường.

    Cần thiết vì YAML 1.1 chỉ nhận dạng số mũ ở dạng đầy đủ: `1.0e-4` là số,
    còn `1e-4` là *chuỗi*. Không ép kiểu thì `lr: 1e-4` sẽ lọt xuống tận
    optimizer rồi mới lỗi, ở chỗ khó lần ra nguyên nhân.
    """
    if value is None or not isinstance(annotation, str):
        return value

    base = annotation.replace(" ", "").split("|")[0]
    if base not in ("float", "int", "bool", "str"):
        return value
    if isinstance(value, bool) != (base == "bool"):
        raise ValueError(f"{where}: cần kiểu {base}, nhận được {value!r}")
    try:
        return {"float": float, "int": int, "bool": bool, "str": str}[base](value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: không ép được {value!r} về {base}") from exc


def _resolve(annotation: Any) -> Any:
    """Đổi annotation dạng chuỗi (do `from __future__ import annotations`) sang lớp."""
    if isinstance(annotation, str):
        return globals().get(annotation, annotation)
    return annotation


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, list):
        return [_to_dict(v) for v in obj]
    return obj
