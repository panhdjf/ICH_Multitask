"""Đánh giá một checkpoint trên tập test BHSD.

    python scripts/evaluate.py --config configs/model_base.yaml \\
        --checkpoint runs/model_base/best_model_overall.pth

Dùng đúng giao thức đã sinh ra số liệu trong bài báo: đánh giá trên **toàn bộ**
tập test (cả lát có và không có tổn thương), và bỏ qua các lát mà cả dự đoán lẫn
nhãn đều rỗng khi tính Dice/IoU. Xem ``ihc/engine/evaluator.py``.

Thêm ``--teacher`` để chấm mô hình teacher (EMA) trong checkpoint SSL thay vì
student.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ihc.config import load_config  # noqa: E402
from ihc.data.builders import build_labeled_datasets  # noqa: E402
from ihc.engine.context import resolve_device  # noqa: E402
from ihc.engine.evaluator import evaluate  # noqa: E402
from ihc.losses.builders import build_criteria  # noqa: E402
from ihc.metrics import CLASS_NAMES  # noqa: E402
from ihc.models.builders import build_model, load_weights  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KHÓA=GIÁ_TRỊ")
    parser.add_argument("--device", default=None)
    parser.add_argument("--teacher", action="store_true",
                        help="chấm mô hình teacher (EMA) trong checkpoint SSL")
    parser.add_argument("--out", default=None, help="ghi kết quả ra tệp JSON")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.set)
    device = resolve_device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.teacher:
        if "ema_state_dict" not in checkpoint:
            raise SystemExit(f"{args.checkpoint} không chứa 'ema_state_dict'")
        checkpoint = {"model_state_dict": checkpoint["ema_state_dict"]["ema_model"]}

    model = build_model(cfg).to(device)
    report = load_weights(model, checkpoint)
    print(f"Nạp trọng số: {report.summary()}")
    if report.missing:
        print(f"  CẢNH BÁO — thiếu {len(report.missing)} tensor, ví dụ: {report.missing[:3]}")

    _, val_ds = build_labeled_datasets(cfg)
    loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.train.val_batch_size, shuffle=False,
        num_workers=cfg.data.num_workers, pin_memory=torch.cuda.is_available(),
    )
    print(f"Đánh giá trên {len(val_ds)} lát ({cfg.data.in_channels} kênh: {cfg.data.windows})")

    metrics = evaluate(model, loader, device, build_criteria(cfg, device=device))
    _report(metrics)

    if args.out:
        Path(args.out).write_text(
            json.dumps(_serialisable(metrics), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nĐã ghi {args.out}")
    return 0


def _report(metrics: dict) -> None:
    print("\n── Segmentation ──")
    print(f"  Dice : {metrics['dice']:.4f}")
    print(f"  IoU  : {metrics['iou']:.4f}")
    print("\n── Classification ──")
    print(f"  F1 macro : {metrics['f1_macro']:.4f}")
    print(f"  F1 macro (không gating): {metrics['f1_macro_ungated']:.4f}")
    print(f"  F1 micro : {metrics['f1_micro']:.4f}")
    print(f"  AUC macro: {metrics['auc_macro']:.4f}")

    per_class = list(metrics["f1_per_class"])
    if len(per_class) == len(CLASS_NAMES):
        print("\n  F1 theo phân nhóm:")
        for name, value in zip(CLASS_NAMES, per_class):
            print(f"    {name:<18} {value:.4f}")

    print(f"\n  Overall = ((Dice+IoU)/2 + F1_macro)/2 = {metrics['overall']:.4f}")


def _serialisable(metrics: dict) -> dict:
    return {
        key: (list(map(float, value)) if hasattr(value, "__iter__") else float(value))
        for key, value in metrics.items()
    }


if __name__ == "__main__":
    raise SystemExit(main())
