"""Sinh nhãn giả cho ảnh không nhãn — bước 1 của self-training.

    python scripts/generate_pseudo_labels.py --config configs/phase2_self_training.yaml \\
        --checkpoint runs/phase1/best_model_overall.pth

Với engine ``slice_labels``, ghi xác suất của **mọi** lát, trung bình trên các góc nhìn
trong ``ihc/engine/views.py``, vào ``<pseudo_label_dir>/prob_2d/<stem>_prob.npy``
(uint8, 0..255) cùng ``meta.json``.

Với các engine khác, dùng bộ lọc ba mức trên xác suất segmentation lớn nhất của mỗi lát:

* ``max(p) >= tau_pos``  → nhận là lát **dương**, mask giả = ``p > 0.5``
  (loại thêm nếu số điểm ảnh tổn thương < ``pseudo_min_fg_pixels`` — vùng quá
  nhỏ thường là nhiễu chứ không phải tổn thương thật)
* ``max(p) <  tau_neg``  → nhận là lát **âm**, mask giả toàn 0
* còn lại               → **loại**, vì mô hình chưa đủ chắc chắn

Kết quả ghi vào ``<pseudo_label_dir>/mask_2d/<stem>_seg.npy`` cùng ``meta.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ihc.config import load_config  # noqa: E402
from ihc.data.preprocessing import unwrap_hu  # noqa: E402
from ihc.data.windowing import stack_windows  # noqa: E402
from ihc.engine.context import resolve_device  # noqa: E402
from ihc.engine.views import average_views  # noqa: E402
from ihc.models.builders import build_model, load_weights  # noqa: E402


class _RawSlices(Dataset):
    """Chỉ đọc ảnh và resize — không tăng cường, vì đây là bước suy luận."""

    def __init__(self, image_dir: str, windows: list[str], img_size: int, unwrap: bool = False):
        self.image_dir = image_dir
        self.unwrap = unwrap
        self.windows = windows
        self.img_size = img_size
        self.files = sorted(f for f in os.listdir(image_dir) if f.endswith(".npy"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        name = self.files[idx]
        hu = np.load(os.path.join(self.image_dir, name))
        hu = (unwrap_hu(hu) if self.unwrap else hu).astype(np.float32)
        image = torch.from_numpy(stack_windows(hu, self.windows)).float()
        image = TF.resize(image, [self.img_size, self.img_size], InterpolationMode.BILINEAR)
        return {"image": image, "filename": name}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KHÓA=GIÁ_TRỊ")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args(argv)


@torch.no_grad()
def generate(cfg, checkpoint_path: str, device, batch_size: int) -> dict:
    model = build_model(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print(f"Nạp trọng số: {load_weights(model, checkpoint).summary()}")
    model.eval()

    soft = cfg.experiment.engine == "slice_labels"
    dataset = _RawSlices(cfg.data.unlabeled_images, cfg.data.windows, cfg.data.img_size, unwrap=soft)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=cfg.data.num_workers)
    print(f"Chạy trên {len(dataset)} lát không nhãn")
    if soft:
        return _write_probabilities(cfg, model, loader, device)

    output_dir = cfg.ssl.pseudo_label_dir
    mask_dir = os.path.join(output_dir, "mask_2d")
    os.makedirs(mask_dir, exist_ok=True)

    tau_pos, tau_neg = cfg.ssl.pseudo_tau_pos, cfg.ssl.pseudo_tau_neg
    min_fg = cfg.ssl.pseudo_min_fg_pixels
    meta: dict[str, dict] = {}
    stats = {"total": 0, "positive": 0, "negative": 0, "rejected": 0}

    for batch in tqdm(loader, desc="Sinh nhãn giả"):
        images = batch["image"].to(device, dtype=torch.float32)
        output = model(images)
        seg_probs = torch.sigmoid(output.seg).cpu().numpy()
        cls_probs = (
            torch.sigmoid(output.cls).cpu().numpy()
            if output.cls is not None
            else np.zeros((len(images), cfg.data.num_classes_cls), dtype=np.float32)
        )

        for i, name in enumerate(batch["filename"]):
            stats["total"] += 1
            seg_prob = seg_probs[i, 0]
            max_prob = float(seg_prob.max())

            if max_prob >= tau_pos:
                pseudo = (seg_prob > 0.5).astype(np.uint8)
                if int(pseudo.sum()) < min_fg:
                    stats["rejected"] += 1
                    continue
                slice_type = "positive"
            elif max_prob < tau_neg:
                pseudo = np.zeros_like(seg_prob, dtype=np.uint8)
                slice_type = "negative"
            else:
                stats["rejected"] += 1
                continue

            stem = name[:-4]
            np.save(os.path.join(mask_dir, f"{stem}_seg.npy"), pseudo)
            meta[name] = {
                "type": slice_type,
                "max_prob": max_prob,
                "fg_pixels": int(pseudo.sum()),
                "cls_prob": cls_probs[i].tolist(),
            }
            stats[slice_type] += 1

    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    return stats


def _write_probabilities(cfg, model, loader, device) -> dict:
    output_dir = cfg.ssl.pseudo_label_dir
    prob_dir = os.path.join(output_dir, "prob_2d")
    os.makedirs(prob_dir, exist_ok=True)
    amp = cfg.optim.amp and device.type == "cuda"
    meta: dict[str, dict] = {}

    for batch in tqdm(loader, desc="Sinh mask giả"):
        with torch.amp.autocast(device.type, enabled=amp):
            probs, _ = average_views(model, batch["image"].to(device))
        for name, prob in zip(batch["filename"], (probs[:, 0] * 255).round().byte().cpu().numpy()):
            np.save(os.path.join(prob_dir, f"{name[:-4]}_prob.npy"), prob)
            meta[name] = {"type": "probability", "fg_pixels": int((prob > 127).sum())}

    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    positive = sum(entry["fg_pixels"] > 0 for entry in meta.values())
    return {"total": len(meta), "positive": positive, "negative": len(meta) - positive, "rejected": 0}


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.set)
    if not cfg.ssl.pseudo_label_dir:
        raise SystemExit("Cần khai báo ssl.pseudo_label_dir trong config")
    if not cfg.data.unlabeled_images:
        raise SystemExit("Cần khai báo data.unlabeled_images trong config")

    stats = generate(cfg, args.checkpoint, resolve_device(args.device), args.batch_size)

    total = max(1, stats["total"])
    print(f"\nTổng: {stats['total']} lát")
    print(f"  dương  : {stats['positive']:>6} ({stats['positive'] / total:.1%})")
    print(f"  âm     : {stats['negative']:>6} ({stats['negative'] / total:.1%})")
    print(f"  bị loại: {stats['rejected']:>6} ({stats['rejected'] / total:.1%})")
    print(f"\nĐã ghi vào {cfg.ssl.pseudo_label_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
