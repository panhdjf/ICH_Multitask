"""Điểm vào huấn luyện cho mọi engine.

    python scripts/train.py --config configs/model_base.yaml
    python scripts/train.py --config configs/phase2_meanteacher_from_base.yaml
    python scripts/train.py --config configs/phase2_slice_labels_from_seg_focus.yaml
    python scripts/train.py --config configs/base.yaml --set optim.lr=1e-4 train.epochs=50

``--set`` nhận nhiều cặp ``khóa.lồng.nhau=giá_trị``, tiện để quét siêu tham số mà
không phải tạo file YAML mới.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ihc.config import load_config  # noqa: E402
from ihc.engine.runner import run  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="đường dẫn tới file YAML")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KHÓA=GIÁ_TRỊ",
        help="ghi đè cấu hình, ví dụ optim.lr=1e-4 data.windows=[brain]",
    )
    parser.add_argument("--device", default=None, help="cuda | cpu | mps (mặc định: tự dò)")
    parser.add_argument("--print-config", action="store_true",
                        help="in cấu hình đã hợp nhất rồi thoát")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.set)

    if args.print_config:
        import yaml

        print(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))
        return 0

    metrics = run(cfg, device=args.device)
    print(
        f"\nKết quả cuối — Dice: {metrics.get('dice', 0):.4f} | "
        f"IoU: {metrics.get('iou', 0):.4f} | "
        f"F1: {metrics.get('f1_macro', 0):.4f} | "
        f"Overall: {metrics.get('overall', 0):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
