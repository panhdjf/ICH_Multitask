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
    cfg = load_config(path, overrides=["model.encoder=resnet50", "model.encoder_weights=null"])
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
    "phase2_name",
    ["phase2_meanteacher_from_base", "phase2_meanteacher_from_lesion_guided"],
)
def test_phase2_uses_same_windows_as_its_phase1_model(phase2_name):
    """Lỗi thật của code cũ: Pha 1 hai kênh còn Pha 2 cố định ba kênh."""
    model_name = phase2_name.removeprefix("phase2_meanteacher_from_")
    phase1 = load_config(CONFIG_DIR / f"model_{model_name}.yaml")
    phase2 = load_config(CONFIG_DIR / f"{phase2_name}.yaml")
    assert phase1.data.windows == phase2.data.windows
    assert phase1.data.in_channels == phase2.data.in_channels


def test_lesion_guided_config_enables_all_three_paper_components():
    cfg = load_config(CONFIG_DIR / "model_lesion_guided.yaml")
    assert cfg.model.cls_head == "lesion_guided"
    assert cfg.loss.weighting.type == "uncertainty"
    assert cfg.loss.classification == "class_balanced_focal"
    assert cfg.loss.segmentation == "dice"
    assert cfg.loss.pos_weight_clamp is None
    # Ba sửa đổi giúp head học ổn định hơn — xem model_lesion_guided.yaml.
    assert cfg.model.lesion_guided.attention_floor is True
    assert cfg.model.lesion_guided.norm == "layernorm"
    assert cfg.model.lesion_guided.multiscale is True


def test_lesion_guided_bcedice_fixed_only_changes_loss():
    """Biến thể loss chỉ được đổi mục `loss`, head/optim/train giữ nguyên."""
    base = load_config(CONFIG_DIR / "model_lesion_guided.yaml").to_dict()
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


@pytest.mark.parametrize("model_name", ["model_base", "model_lesion_guided"])
def test_channel_variants_differ_from_their_model_in_data_only(model_name):
    """Biến thể kênh chỉ được đổi `data.windows`, mọi thứ khác giữ nguyên."""
    baseline = load_config(CONFIG_DIR / f"{model_name}.yaml").to_dict()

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
