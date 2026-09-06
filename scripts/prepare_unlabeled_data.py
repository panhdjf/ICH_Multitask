"""Chuyển volume CT 3D (NIfTI) thành các lát 2D ``.npy`` — bước tiền xử lý.

    python scripts/prepare_unlabeled_data.py \\
        --input-dir /đường/dẫn/anybleed_3d \\
        --output-dir /đường/dẫn/BHSD/anybleed/ct_2d

**Lát được lưu ở giá trị HU thô, chưa áp cửa sổ.** Việc chọn cửa sổ nằm ở
``data.windows`` trong config và được áp lúc nạp dữ liệu, nên đổi cấu hình cửa sổ
không phải sinh lại toàn bộ dữ liệu. Đây cũng là cách dữ liệu có nhãn được lưu.

Port từ ``code_ssl/prepare_unlabeled_data.py``, với **một thay đổi có chủ đích**:
bản gốc dùng ``nibabel``, bản này dùng ``SimpleITK`` để cùng hướng ảnh với dữ
liệu có nhãn. Xem docstring của :func:`convert` và ``ihc/data/preprocessing.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ihc.data.preprocessing import format_clip_report, hu_to_int16  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True, help="thư mục chứa .nii / .nii.gz")
    parser.add_argument("--output-dir", required=True, help="thư mục ghi các lát .npy")
    parser.add_argument(
        "--min-nonzero-ratio", type=float, default=0.0,
        help="bỏ lát có tỉ lệ điểm ảnh khác 0 thấp hơn ngưỡng (0 = giữ tất cả)",
    )
    parser.add_argument("--verify", type=int, default=3,
                        help="số lát in ra để kiểm tra sau khi chuyển")
    return parser.parse_args(argv)


def convert(input_dir: str, output_dir: str, min_nonzero_ratio: float = 0.0) -> int:
    """Cắt các volume trong ``input_dir`` thành lát 2D ``.npy``.

    **Dùng SimpleITK, không phải nibabel** — dù bản gốc
    ``code_ssl/prepare_unlabeled_data.py`` dùng nibabel. Lý do đã kiểm chứng
    bằng thực nghiệm trên volume thật::

        SimpleITK: GetArrayFromImage(...)     -> (z, y, x), lát = arr[k]
        nibabel  : get_fdata()                -> (x, y, z), lát = arr[:, :, k]

    Cả hai cắt cùng trục z, giá trị giống hệt nhau, nhưng **lát của nibabel là
    transpose của lát SimpleITK** (hai trục trong mặt phẳng hoán đổi).

    Dữ liệu *có nhãn* đi qua ``prepare_labeled_data.py`` dùng SimpleITK. Nếu để
    script này dùng nibabel, ảnh không nhãn của Pha 2 sẽ lệch hướng giải phẫu so
    với ảnh có nhãn, và Mean Teacher học ràng buộc nhất quán trên đúng chỗ lệch
    đó — sai âm thầm, không có gì báo lỗi. Xem docs/ENVIRONMENT.md.
    """
    import SimpleITK as sitk

    os.makedirs(output_dir, exist_ok=True)
    path = Path(input_dir)
    volumes = sorted([*path.glob("*.nii.gz"), *path.glob("*.nii")])
    if not volumes:
        raise SystemExit(f"Không tìm thấy tệp NIfTI nào trong {input_dir}")

    print(f"Tìm thấy {len(volumes)} volume 3D")
    total, skipped = 0, 0
    clipped: Counter = Counter()

    for volume_path in tqdm(volumes, desc="Chuyển đổi"):
        try:
            volume = sitk.GetArrayFromImage(sitk.ReadImage(str(volume_path)))
        except Exception as exc:  # pragma: no cover - phụ thuộc dữ liệu thật
            print(f"  Bỏ qua {volume_path.name}: {exc}")
            continue

        name = volume_path.name.removesuffix(".gz").removesuffix(".nii")
        for index in range(volume.shape[0]):
            slice_2d = volume[index]
            if min_nonzero_ratio > 0:
                ratio = np.count_nonzero(slice_2d) / slice_2d.size
                if ratio < min_nonzero_ratio:
                    skipped += 1
                    continue
            np.save(
                os.path.join(output_dir, f"{name}_slice{index:03d}.npy"),
                hu_to_int16(slice_2d, f"{volume_path.name}[{index}]", clipped),
            )
            total += 1

    print(f"\nĐã ghi {total} lát vào {output_dir}" + (f" (bỏ {skipped} lát)" if skipped else ""))
    report = format_clip_report(clipped)
    if report:
        print(report)
    return total


def verify(output_dir: str, n_samples: int) -> None:
    files = sorted(f for f in os.listdir(output_dir) if f.endswith(".npy"))
    if not files:
        print("Không có tệp .npy nào để kiểm tra")
        return

    print(f"\nKiểm tra {min(n_samples, len(files))}/{len(files)} lát:")
    for name in files[:n_samples]:
        arr = np.load(os.path.join(output_dir, name))
        print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}, "
              f"HU [{arr.min():.0f}, {arr.max():.0f}]")

    print(
        "\nGiá trị HU nên trải rộng (khoảng -1000 tới 3000). Nếu chúng nằm trong "
        "[0,1] thì dữ liệu đã bị áp cửa sổ trước — như vậy `data.windows` sẽ áp "
        "cửa sổ lần thứ hai và làm sai đầu vào."
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    convert(args.input_dir, args.output_dir, args.min_nonzero_ratio)
    if args.verify:
        verify(args.output_dir, args.verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
