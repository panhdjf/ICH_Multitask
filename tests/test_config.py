from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ihc.config import Config, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _write(tmp_path: Path, name: str, data: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_base_config_loads_and_validates():
    cfg = load_config(CONFIG_DIR / "base.yaml")
    assert cfg.model.encoder == "tu-wide_resnet50_2"
    assert cfg.data.windows == ["brain", "subdural"]
    assert cfg.loss.weighting.alpha == 0.7


def test_in_channels_derived_from_windows():
    """Số kênh suy ra từ danh sách cửa sổ — không khai báo tay ở hai nơi."""
    cfg = load_config(CONFIG_DIR / "base.yaml")
    assert cfg.data.in_channels == 2
    cfg = load_config(CONFIG_DIR / "base.yaml", overrides=["data.windows=[brain]"])
    assert cfg.data.in_channels == 1


def test_accum_steps():
    cfg = load_config(CONFIG_DIR / "base.yaml")
    assert cfg.train.accum_steps == 4  # mini_batch 32 / batch_size 8


def test_base_inheritance_merges_deeply(tmp_path):
    _write(tmp_path, "parent.yaml", {"optim": {"lr": 1.0, "weight_decay": 9.0}})
    child = _write(tmp_path, "child.yaml", {"_base_": "parent.yaml", "optim": {"lr": 2.0}})

    cfg = load_config(child)
    assert cfg.optim.lr == 2.0
    assert cfg.optim.weight_decay == 9.0  # kế thừa, không bị nhánh con xóa


def test_override_from_cli():
    cfg = load_config(
        CONFIG_DIR / "base.yaml",
        overrides=["optim.lr=1e-4", "experiment.name=thu_nghiem", "train.epochs=3"],
    )
    assert cfg.optim.lr == pytest.approx(1e-4)
    assert cfg.experiment.name == "thu_nghiem"
    assert cfg.train.epochs == 3


@pytest.mark.parametrize("literal", ["1e-4", "1.0e-4", "0.0001"])
def test_scientific_notation_is_coerced_to_float(literal):
    """YAML 1.1 đọc `1e-4` thành chuỗi; config phải ép về float, không để lọt."""
    cfg = load_config(CONFIG_DIR / "base.yaml", overrides=[f"optim.lr={literal}"])
    assert isinstance(cfg.optim.lr, float)
    assert cfg.optim.lr == pytest.approx(1e-4)


def test_scientific_notation_in_yaml_file(tmp_path):
    _write(tmp_path, "sci.yaml", {"optim": {"lr": "1e-4", "weight_decay": "5e-5"}})
    cfg = load_config(tmp_path / "sci.yaml")
    assert cfg.optim.lr == pytest.approx(1e-4)
    assert cfg.optim.weight_decay == pytest.approx(5e-5)


def test_uncoercible_value_is_rejected():
    with pytest.raises(ValueError, match="không ép được"):
        load_config(CONFIG_DIR / "base.yaml", overrides=["optim.lr=nhanh"])


def test_bool_and_number_are_not_confused():
    with pytest.raises(ValueError, match="cần kiểu int"):
        load_config(CONFIG_DIR / "base.yaml", overrides=["train.epochs=true"])
    with pytest.raises(ValueError, match="cần kiểu bool"):
        load_config(CONFIG_DIR / "base.yaml", overrides=["optim.amp=1"])


def test_unknown_key_is_rejected(tmp_path):
    path = _write(tmp_path, "bad.yaml", {"optim": {"learning_rate": 1e-3}})
    with pytest.raises(ValueError, match="Khóa lạ 'learning_rate'"):
        load_config(path)


def test_circular_base_is_detected(tmp_path):
    _write(tmp_path, "a.yaml", {"_base_": "b.yaml"})
    _write(tmp_path, "b.yaml", {"_base_": "a.yaml"})
    with pytest.raises(ValueError, match="Vòng lặp _base_"):
        load_config(tmp_path / "a.yaml")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        (["model.arch=vnet"], "model.arch"),
        (["model.cls_head=fancy"], "model.cls_head"),
        (["loss.weighting.type=learned"], "loss.weighting.type"),
        (["model.lesion_guided.norm=invalid"], "model.lesion_guided.norm"),
        (["train.batch_size=7"], "phải chia hết"),
        (["experiment.engine=meanteacher"], "cần data.unlabeled_images"),
        (["model.cls_head=none"], "loss.classification"),
        (["data.windows=[]"], "không được rỗng"),
        (["train.average_last=101", "train.patience=101"], "train.average_last"),
        (["train.average_last=-1"], "train.average_last"),
        (["train.average_last=5", "train.patience=20"], "train.patience"),
        (["train.average_last=5", "train.patience=100", "experiment.engine=meanteacher",
          "data.unlabeled_images=ct_2d"], "train.average_last"),
    ],
)
def test_validation_rejects_bad_config(override, message):
    with pytest.raises(ValueError, match=message):
        load_config(CONFIG_DIR / "base.yaml", overrides=override)


def test_defaults_match_old_code():
    """Config rỗng phải tái lập đúng siêu tham số của train_improved_org.py."""
    cfg = Config()
    assert cfg.optim.lr == 5e-4            # BASE_LR
    assert cfg.optim.weight_decay == 1e-5  # WEIGHT_DECAY
    assert cfg.optim.grad_clip == 5.0      # clip_grad_norm_
    assert cfg.train.epochs == 100         # EPOCHS
    assert cfg.train.mini_batch == 32      # MINI_BATCH
    assert cfg.train.patience == 20        # PATIENCE
    assert cfg.loss.weighting.alpha == 0.7  # ALPHA
    assert cfg.optim.scheduler.warmup_epochs == 5   # WARMUP_EPOCHS
    assert cfg.data.bg_keep_ratio == 0.5   # bg_keep_ratio trong BHSDDataset
    # tau=0.8, lambda_u=1.0, rampup=5, ema=0.999
    assert (cfg.ssl.fixmatch_tau, cfg.ssl.lambda_u) == (0.8, 1.0)
    assert (cfg.ssl.rampup_epochs, cfg.ssl.ema_decay) == (5, 0.999)


def test_to_dict_roundtrip():
    cfg = load_config(CONFIG_DIR / "base.yaml")
    assert yaml.safe_load(yaml.safe_dump(cfg.to_dict()))["model"]["arch"] == "unetpp"


SLICE_LABELS = {
    "experiment.engine": "slice_labels", "data.unlabeled_images": "ct_2d",
    "data.slice_labels": "labels.csv", "ssl.pseudo_label_dir": "pseudo",
}


def _slice_labels(**changes):
    values = {**SLICE_LABELS, **{key.replace("__", "."): value for key, value in changes.items()}}
    return load_config(CONFIG_DIR / "base.yaml", [f"{key}={value}" for key, value in values.items()])


def test_slice_labels_engine_accepts_a_complete_config():
    cfg = _slice_labels(train__average_last=5, train__patience=100)
    assert (cfg.experiment.engine, cfg.data.slice_labels) == ("slice_labels", "labels.csv")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"data__unlabeled_images": "null"}, "data.unlabeled_images"),
        ({"data__slice_labels": "null"}, "data.slice_labels"),
        ({"ssl__pseudo_label_dir": "null"}, "ssl.pseudo_label_dir"),
        ({"model__cls_head": "none", "loss__classification": "none"}, "bce_pos_weight"),
        ({"loss__classification": "class_balanced_focal"}, "bce_pos_weight"),
    ],
)
def test_slice_labels_engine_rejects_an_incomplete_config(changes, message):
    with pytest.raises(ValueError, match=message):
        _slice_labels(**changes)
