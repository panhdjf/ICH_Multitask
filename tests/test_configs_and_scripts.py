"""Mọi config được cấp phải nạp được, hợp lệ, và dựng ra đúng mô hình mong đợi.

Một config gõ sai chỉ lộ ra sau khi đã xếp hàng chờ GPU hàng giờ, nên kiểm ở đây.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ihc.config import load_config
from ihc.data.windowing import WINDOW_PRESETS
from ihc.models.builders import build_model

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
ALL_CONFIGS = sorted(CONFIG_DIR.rglob("*.yaml"))


def test_config_directory_is_not_empty():
    assert len(ALL_CONFIGS) >= 10


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=lambda p: p.stem)
def test_every_config_loads_and_validates(path):
    cfg = load_config(path)
    assert cfg.experiment.name
    assert all(w in WINDOW_PRESETS for w in cfg.data.windows)


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=lambda p: p.stem)
def test_every_config_builds_a_working_model(path):
    """Dựng mô hình thật với bộ mã hoá nhẹ và chạy thử một lượt truyền xuôi."""
    cfg = load_config(path, overrides=["model.encoder=resnet50", "model.encoder_weights=null",
                                       "model.encoder_drop_path=0"])
    model = build_model(cfg).eval()

    output = model(torch.randn(2, cfg.data.in_channels, 64, 64))
    assert output.seg.shape == (2, 1, 64, 64)
    if cfg.model.cls_head == "none":
        assert output.cls is None
    else:
        assert output.cls.shape == (2, cfg.data.num_classes_cls)


def test_model_base_config_matches_reported_setup():
    """Cấu hình tái lập DSC 0.7473 phải đúng từng siêu tham số đã kiểm chứng."""
    cfg = load_config(CONFIG_DIR / "model_base.yaml")
    assert cfg.data.windows == ["brain", "subdural"]
    assert cfg.data.in_channels == 2
    assert cfg.model.cls_head == "smp_aux"          # multitask_model(), không phải MLP
    assert cfg.model.deep_supervision is False
    assert cfg.loss.segmentation == "bce_dice"      # không phải focal_dice như log in nhầm
    assert cfg.loss.weighting.alpha == 0.7
    assert cfg.optim.lr == pytest.approx(5e-4)
    assert cfg.train.mini_batch == 32
    assert cfg.optim.scheduler.warmup_epochs == 5


def test_phase2_from_base_config_matches_reported_setup():
    cfg = load_config(CONFIG_DIR / "phase2_meanteacher_from_base.yaml")
    assert cfg.experiment.engine == "meanteacher"
    assert (cfg.ssl.fixmatch_tau, cfg.ssl.lambda_u, cfg.ssl.rampup_epochs) == (0.8, 1.0, 5)
    assert cfg.ssl.ema_decay == 0.999
    assert cfg.optim.lr == pytest.approx(1e-4)
    assert cfg.train.epochs == 150
    assert cfg.model.warm_start, "Pha 2 phải warm-start; khởi động lạnh cho pseudo-label vô nghĩa"


@pytest.mark.parametrize(
    ("phase1_name", "phase2_name"),
    [
        ("model_base", "phase2_meanteacher_from_base"),
        ("model_lesion_guided_seg_focus", "phase2_meanteacher_from_lesion_guided"),
        ("model_lesion_guided_seg_focus", "phase2_slice_labels_from_seg_focus"),
        ("model_lesion_guided_cls_focus", "phase2_slice_labels_from_cls_focus"),
    ],
)
def test_phase2_uses_same_windows_as_its_phase1_model(phase1_name, phase2_name):
    """Lỗi thật của code cũ: Pha 1 hai kênh còn Pha 2 cố định ba kênh."""
    phase1 = load_config(CONFIG_DIR / f"{phase1_name}.yaml")
    phase2 = load_config(CONFIG_DIR / f"{phase2_name}.yaml")
    assert phase1.data.windows == phase2.data.windows
    assert phase1.data.in_channels == phase2.data.in_channels
    assert Path(phase2.model.warm_start).parent == Path(phase1.experiment.output_dir)


def test_lesion_guided_seg_focus_config():
    cfg = load_config(CONFIG_DIR / "model_lesion_guided_seg_focus.yaml")
    assert cfg.model.cls_head == "lesion_guided"
    head = cfg.model.lesion_guided
    assert (head.attention_floor, head.norm, head.multiscale, head.detach_attention) == (True, "layernorm", True, True)
    assert cfg.model.encoder_drop_path == 0.2
    data = cfg.data
    assert (data.augmentation, data.cutmix_prob, data.window_jitter) == ("ct_strong", 0.5, True)
    assert (data.bg_resample_each_epoch, data.bg_keep_ratio) == (True, 0.5)
    loss = cfg.loss
    assert (loss.segmentation, loss.tversky_alpha, loss.tversky_beta) == ("bce_tversky", 0.3, 0.7)
    assert (loss.dice_empty_smooth, loss.classification, loss.pos_weight_clamp) == (100.0, "bce_pos_weight", 10.0)
    assert (loss.weighting.type, loss.weighting.alpha) == ("fixed", 0.65)
    optim = cfg.optim
    assert (optim.name, optim.lr, optim.weight_decay, optim.no_decay_norm_bias) == ("adamw", 5e-4, 0.05, True)
    assert (optim.scheduler.warmup_epochs, optim.scheduler.warmup_first_epoch) == (4, True)
    train = cfg.train
    assert (train.epochs, train.patience, train.batch_size, train.mini_batch) == (60, 60, 8, 32)
    assert train.select_f1_weight == 0.7


def test_lesion_guided_cls_focus_config():
    base = load_config(CONFIG_DIR / "model_lesion_guided_seg_focus.yaml")
    cfg = load_config(CONFIG_DIR / "model_lesion_guided_cls_focus.yaml")
    assert (base.experiment.seed, cfg.experiment.seed) == (1, 0)
    assert (base.optim.encoder_lr_scale, cfg.optim.encoder_lr_scale) == (1.0, 0.2)
    alpha = cfg.loss.weighting.alpha
    assert (1 - alpha) / alpha == pytest.approx(3 * 0.35 / 0.65, rel=1e-3)
    assert cfg.optim.grad_clip / alpha == pytest.approx(base.optim.grad_clip / 0.65, rel=1e-3)
    cfg.optim.encoder_lr_scale, cfg.optim.grad_clip = 1.0, base.optim.grad_clip
    cfg.loss.weighting.alpha = base.loss.weighting.alpha
    for section in ("data", "model", "loss", "optim", "train"):
        assert getattr(cfg, section) == getattr(base, section)


@pytest.mark.parametrize("focus", ["seg_focus", "cls_focus"])
def test_phase2_slice_labels_config(focus):
    phase1 = load_config(CONFIG_DIR / f"model_lesion_guided_{focus}.yaml")
    cfg = load_config(CONFIG_DIR / f"phase2_slice_labels_from_{focus}.yaml")
    assert (cfg.experiment.engine, cfg.experiment.seed) == ("slice_labels", 0)
    assert Path(cfg.model.warm_start) == Path(phase1.experiment.output_dir) / "best_model_overall.pth"
    assert cfg.model.warm_start_cls_head
    assert Path(cfg.ssl.pseudo_label_dir).parent == Path(cfg.experiment.output_dir)
    train, optim = cfg.train, cfg.optim
    assert (train.epochs, train.patience, train.average_last) == (60, 60, 5)
    assert (train.batch_size, cfg.ssl.batch_size_unlabeled, train.mini_batch) == (4, 4, 32)
    assert (optim.lr, optim.scheduler.warmup_epochs, optim.scheduler.eta_min) == (3e-4, 1, 3e-6)

    optim.lr, optim.scheduler = phase1.optim.lr, phase1.optim.scheduler
    cfg.data.unlabeled_images = cfg.data.slice_labels = None
    cfg.model.warm_start, cfg.model.warm_start_cls_head = None, False
    for section in ("data", "model", "loss", "optim"):
        assert getattr(cfg, section) == getattr(phase1, section)


def test_lesion_guided_bcedice_fixed_only_changes_loss():
    """Biến thể loss chỉ được đổi mục `loss`, head/optim/train giữ nguyên."""
    base = load_config(CONFIG_DIR / "model_lesion_guided_seg_focus.yaml").to_dict()
    variant = load_config(CONFIG_DIR / "model_lesion_guided_bcedice_fixed.yaml").to_dict()
    for section in ("model", "optim", "train", "data"):
        assert variant[section] == base[section], (
            f"biến thể đổi cả mục '{section}' — không còn tách bạch nguyên nhân"
        )
    assert variant["loss"] != base["loss"]


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("1ch_brain", ["brain"]),
        ("1ch_subdural", ["subdural"]),
        ("1ch_bone", ["bone"]),
        ("2ch_subdural_bone", ["subdural", "bone"]),
        ("2ch_bone_brain", ["bone", "brain"]),
        ("3ch_all", ["brain", "subdural", "bone"]),
    ],
)
@pytest.mark.parametrize("model_name", ["model_base", "model_lesion_guided"])
def test_channel_variants_cover_all_seven_combinations(model_name, suffix, expected):
    cfg = load_config(CONFIG_DIR / f"{model_name}_{suffix}.yaml")
    assert cfg.data.windows == expected


@pytest.mark.parametrize(
    ("model_name", "baseline_name"),
    [("model_base", "model_base"), ("model_lesion_guided", "model_lesion_guided_seg_focus")],
)
def test_channel_variants_differ_from_their_model_in_data_only(model_name, baseline_name):
    """Biến thể kênh chỉ được đổi `data.windows`, mọi thứ khác giữ nguyên."""
    baseline = load_config(CONFIG_DIR / f"{baseline_name}.yaml").to_dict()

    for path in CONFIG_DIR.glob(f"{model_name}_*ch_*.yaml"):
        variant = load_config(path).to_dict()
        for section in ("model", "loss", "optim", "train"):
            assert variant[section] == baseline[section], (
                f"{path.name} đổi cả mục '{section}' — khảo sát không còn công bằng"
            )
        assert variant["data"]["windows"] != baseline["data"]["windows"]


def test_output_directories_are_unique():
    """Hai config trùng output_dir sẽ âm thầm ghi đè checkpoint của nhau."""
    seen: dict[str, str] = {}
    for path in ALL_CONFIGS:
        if path.name == "base.yaml":
            continue
        output_dir = load_config(path).experiment.output_dir
        assert output_dir not in seen, f"{path.name} và {seen[output_dir]} dùng chung {output_dir}"
        seen[output_dir] = path.name


def test_experiment_names_are_unique():
    seen: dict[str, str] = {}
    for path in ALL_CONFIGS:
        if path.name == "base.yaml":
            continue
        name = load_config(path).experiment.name
        assert name not in seen, f"{path.name} và {seen[name]} trùng tên '{name}'"
        seen[name] = path.name


# ── Script ───────────────────────────────────────────────────────────────
def test_train_script_print_config(capsys):
    import sys

    sys.path.insert(0, str(CONFIG_DIR.parent / "scripts"))
    from scripts.train import main

    assert main(["--config", str(CONFIG_DIR / "model_base.yaml"), "--print-config"]) == 0
    assert "unetpp" in capsys.readouterr().out


def test_train_script_applies_overrides(capsys):
    from scripts.train import main

    main([
        "--config", str(CONFIG_DIR / "model_base.yaml"),
        "--set", "optim.lr=1e-5", "train.epochs=7",
        "--print-config",
    ])
    output = capsys.readouterr().out
    assert "1.0e-05" in output or "1e-05" in output
    assert "epochs: 7" in output
