"""Chạy trọn vẹn quy trình trên dữ liệu giả: huấn luyện → đánh giá → nhãn giả → self-training.

Từng script được kiểm riêng thì vẫn có thể vỡ ở chỗ nối: checkpoint pha trước
không nạp được vào pha sau, `meta.json` sai khoá, số kênh lệch nhau. Test này đi
đúng con đường mà người dùng sẽ đi.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ihc.config import load_config
from ihc.engine.runner import run

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_config_file(fake_bhsd, tmp_path, img_size):
    """Ghi ra một YAML nhỏ trỏ vào dữ liệu giả, để gọi script như người dùng thật."""

    def _write(name: str, extra: dict | None = None) -> str:
        config = {
            "experiment": {
                "name": name,
                "engine": "supervised",
                "output_dir": str(tmp_path / name),
                "wandb": {"enabled": False},
            },
            "data": {
                "root": str(fake_bhsd),
                "windows": ["brain", "subdural"],
                "img_size": img_size,
                "num_workers": 0,
            },
            "model": {"encoder": "resnet50", "encoder_weights": None, "cls_head": "smp_aux"},
            "optim": {"amp": False, "lr": 1.0e-3, "scheduler": {"type": "none"}},
            "train": {
                "epochs": 1, "batch_size": 4, "mini_batch": 8,
                "val_batch_size": 4, "save_every": 0,
            },
        }
        if extra:
            config = _merge(config, extra)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        return str(path)

    return _write


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and key in out else value
    return out


def test_full_pipeline(tiny_config_file, fake_bhsd, tmp_path, img_size, capsys):
    unlabeled_dir = str(fake_bhsd / "unlabeled2D" / "ct_2d")
    pseudo_dir = tmp_path / "pseudo_labeled"

    # ── 1. Huấn luyện Pha 1 ──────────────────────────────────────────────
    phase1_config = tiny_config_file("phase1")
    run(load_config(phase1_config))
    checkpoint = tmp_path / "phase1" / "best_model_overall.pth"
    assert checkpoint.exists(), "Pha 1 không ghi ra checkpoint"

    # ── 2. Đánh giá checkpoint vừa tạo ───────────────────────────────────
    from scripts.evaluate import main as evaluate_main

    result_path = tmp_path / "metrics.json"
    assert evaluate_main([
        "--config", phase1_config,
        "--checkpoint", str(checkpoint),
        "--device", "cpu",
        "--out", str(result_path),
    ]) == 0

    metrics = json.loads(result_path.read_text(encoding="utf-8"))
    assert 0.0 <= metrics["dice"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert "Overall" in capsys.readouterr().out

    # ── 3. Sinh nhãn giả từ checkpoint đó ────────────────────────────────
    from scripts.generate_pseudo_labels import main as generate_main

    self_training_config = tiny_config_file(
        "self_training",
        {
            "experiment": {"engine": "self_training"},
            "data": {"unlabeled_images": unlabeled_dir},
            "ssl": {
                "pseudo_label_dir": str(pseudo_dir),
                # Nới ngưỡng: mô hình huấn luyện 1 epoch trên dữ liệu giả gần như
                # chắc chắn không vượt được tau_pos=0.8 mặc định.
                "pseudo_tau_pos": 0.05,
                "pseudo_tau_neg": 0.95,
                "pseudo_min_fg_pixels": 0,
            },
        },
    )

    assert generate_main([
        "--config", self_training_config,
        "--checkpoint", str(checkpoint),
        "--device", "cpu",
        "--batch-size", "8",
    ]) == 0

    meta_path = pseudo_dir / "meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta, "không lát nào qua được bộ lọc"

    for name, entry in meta.items():
        assert entry["type"] in ("positive", "negative")
        assert len(entry["cls_prob"]) == 5
        mask_path = pseudo_dir / "mask_2d" / f"{name[:-4]}_seg.npy"
        assert mask_path.exists(), f"thiếu mask giả cho {name}"
        mask = np.load(mask_path)
        assert set(np.unique(mask)) <= {0, 1}

    # ── 4. Self-training trên dữ liệu thật + nhãn giả ────────────────────
    cfg = load_config(self_training_config)
    cfg.model.warm_start = str(checkpoint)
    result = run(cfg)
    assert 0.0 <= result["dice"] <= 1.0
    assert (tmp_path / "self_training" / "best_model_overall.pth").exists()


def test_slice_label_pipeline(tiny_config_file, fake_bhsd, tmp_path, img_size):
    """Pha 1 → mask giả dạng xác suất → Pha 2 với nhãn mức lát → chấm ``averaged.pth``."""
    from scripts.evaluate import main as evaluate_main
    from scripts.generate_pseudo_labels import main as generate_main

    unlabeled, pseudo = fake_bhsd / "unlabeled2D" / "ct_2d", tmp_path / "pseudo"
    names = sorted(path.name for path in unlabeled.iterdir())
    with open(tmp_path / "labels.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "EDH", "IPH", "IVH", "SAH", "SDH", "any"])
        writer.writerows([name, 0, i % 2, 0, 0, 0, i % 2] for i, name in enumerate(names))

    run(load_config(tiny_config_file("p1")))
    checkpoint = str(tmp_path / "p1" / "best_model_overall.pth")
    config = tiny_config_file("p2", {
        "experiment": {"engine": "slice_labels"},
        "data": {"unlabeled_images": str(unlabeled), "slice_labels": str(tmp_path / "labels.csv")},
        "model": {"warm_start": checkpoint, "warm_start_cls_head": True},
        "train": {"average_last": 1},
        "ssl": {"pseudo_label_dir": str(pseudo)},
    })

    assert generate_main(["--config", config, "--checkpoint", checkpoint, "--device", "cpu", "--batch-size", "8"]) == 0
    assert sorted(json.loads((pseudo / "meta.json").read_text(encoding="utf-8"))) == names
    assert np.load(pseudo / "prob_2d" / f"{names[0][:-4]}_prob.npy").shape == (img_size, img_size)

    metrics = run(load_config(config))
    result = tmp_path / "metrics.json"
    assert evaluate_main(["--config", config, "--checkpoint", str(tmp_path / "p2" / "averaged.pth"),
                          "--device", "cpu", "--out", str(result)]) == 0
    assert json.loads(result.read_text(encoding="utf-8"))["dice"] == pytest.approx(metrics["dice"])
    assert "bỏ đầu phân loại 0 | thiếu 0" in (tmp_path / "p2" / "train.log").read_text(encoding="utf-8")


def test_phase1_checkpoint_warm_starts_phase2(tiny_config_file, fake_bhsd, tmp_path, img_size):
    """Chỗ nối đã hỏng trong code cũ: checkpoint 2 kênh của Pha 1 → Pha 2."""
    phase1_config = tiny_config_file("p1")
    run(load_config(phase1_config))
    checkpoint = tmp_path / "p1" / "best_model_overall.pth"

    phase2_config = tiny_config_file(
        "p2",
        {
            "experiment": {"engine": "meanteacher"},
            "data": {"unlabeled_images": str(fake_bhsd / "unlabeled2D" / "ct_2d")},
            "model": {"warm_start": str(checkpoint)},
            "ssl": {"batch_size_unlabeled": 4, "rampup_epochs": 1},
        },
    )

    metrics = run(load_config(phase2_config))
    assert 0.0 <= metrics["dice"] <= 1.0

    saved = torch.load(tmp_path / "p2" / "last.pth", weights_only=False)
    assert "ema_state_dict" in saved


def test_old_style_checkpoint_loads_without_conversion(tmp_path, tiny_config_file, fake_bhsd):
    """Checkpoint Pha 1 của code cũ (không có tiền tố `seg_model.`) phải nạp thẳng được."""
    from scripts.evaluate import main as evaluate_main

    config_path = tiny_config_file("legacy")
    cfg = load_config(config_path)

    # Dựng bằng smp trực tiếp, đúng như `multitask_model()` cũ, rồi lưu state_dict
    # thô — bố cục khoá là encoder.* / decoder.* / segmentation_head.* / classification_head.*
    import segmentation_models_pytorch as smp

    legacy = smp.UnetPlusPlus(
        encoder_name="resnet50", encoder_depth=5, encoder_weights=None,
        in_channels=2, classes=1, activation=None,
        aux_params=dict(pooling="avg", dropout=0.3, activation=None, classes=5),
    )
    assert not any(k.startswith("seg_model.") for k in legacy.state_dict())

    legacy_path = tmp_path / "legacy.pth"
    torch.save({"model_state_dict": legacy.state_dict()}, legacy_path)

    assert evaluate_main([
        "--config", config_path,
        "--checkpoint", str(legacy_path),
        "--device", "cpu",
    ]) == 0


def test_evaluate_rejects_teacher_flag_on_supervised_checkpoint(
    tiny_config_file, tmp_path
):
    from scripts.evaluate import main as evaluate_main

    config_path = tiny_config_file("no_ema")
    run(load_config(config_path))
    checkpoint = tmp_path / "no_ema" / "best_model_overall.pth"

    with pytest.raises(SystemExit, match="ema_state_dict"):
        evaluate_main([
            "--config", config_path, "--checkpoint", str(checkpoint),
            "--device", "cpu", "--teacher",
        ])


def test_prepare_unlabeled_data_verify_reports_hu_range(tmp_path, capsys):
    """Phần kiểm tra phải chạy được và nêu rõ dải HU — dấu hiệu dữ liệu đúng định dạng."""
    from scripts.prepare_unlabeled_data import verify

    directory = tmp_path / "slices"
    directory.mkdir()
    np.save(directory / "a.npy", np.linspace(-1000, 2000, 64).reshape(8, 8).astype(np.float32))

    verify(str(directory), n_samples=1)
    output = capsys.readouterr().out
    assert "HU [-1000, 2000]" in output
