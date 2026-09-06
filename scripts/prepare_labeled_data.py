"""Chuyển BHSD có nhãn từ volume 3D (NIfTI, bố cục nnU-Net) thành lát 2D ``.npy``.

    python scripts/prepare_labeled_data.py \\
        --input-dir /mnt/mydisk/anhntp/IHC/label_192 \\
        --output-dir /mnt/mydisk/anhntp/IHC/BHSD

Sinh ra đúng cây thư mục mà ``ihc/data/bhsd.py`` mong đợi::

    BHSD/
      train2D/ct_2d/BHSD_<volume>_<idx:03d>.npy        mask_2d/..._<idx:03d>_seg.npy
      test2D/ct_2d/BHSD_<volume>_<idx:03d>.npy         mask_2d/..._<idx:03d>_seg.npy

Port từ ``preprocess.py`` (nằm ngoài repo, hard-code đường dẫn server cũ, phần
``np.save`` bị comment, phải sửa tay 4 dòng để đổi giữa train/test). Quy ước đặt
tên giữ **nguyên xác** bản cũ, kể cả hậu tố ``_seg`` và ``zfill(3)``.

Ba điều dễ làm sai, xem docstring của từng hàm:

* **Ghép cặp ảnh–mask.** ``BHSDLabeledDataset`` đọc hai thư mục *độc lập* bằng
  ``sorted(os.listdir())`` rồi ghép theo chỉ số. Đổi cách đặt tên mà vẫn giữ số
  lượng file thì hai danh sách lệch nhau **không báo lỗi** — mô hình học ảnh này
  với mask của lát khác. ``verify_pairing`` kiểm tra bất biến này.
* **Không lọc lát nền.** ``only_foreground: true`` + ``bg_keep_ratio: 0.5`` trong
  config *cần* lát nền có mặt để tự chọn 1.114 lát dương + 557 lát nền = 1.671
  lát. Lọc sẵn ở đây thì con số đó không tái lập được. Xem docs/HANDOVER.md §4.5.
* **Split lấy từ ``dataset.json``**, không từ tên thư mục: cả 96 volume train lẫn
  96 volume test đều nằm chung trong ``imagesTr/``.

Cần ``SimpleITK`` (không phải ``nibabel`` — xem docs/ENVIRONMENT.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ihc.data.preprocessing import (  # noqa: E402
    format_clip_report,
    hu_to_int16,
    widest_window_range,
)

# Giá trị mask của BHSD: 0 = nền, 1..5 = 5 phân nhóm ICH theo dataset.json.
# Thứ tự này quyết định vị trí bit trong nhãn phân loại đa nhãn, phải khớp
# docs/HANDOVER.md §1.
SUBTYPES = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
MAX_LABEL = len(SUBTYPES)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="thư mục chứa dataset.json, imagesTr/, labelsTr/ (ví dụ label_192)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="gốc BHSD sẽ sinh ra; trỏ data.root trong config vào đây",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["training", "test"],
        choices=["training", "test"],
        help="khoá trong dataset.json cần xử lý (mặc định: cả hai)",
    )
    parser.add_argument(
        "--lesion-only",
        action="store_true",
        help="CHỈ lưu lát có tổn thương. Mặc định tắt — xem docstring, bật cờ này "
        "làm con số 1.671 lát của bài báo không tái lập được.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="ghi lại kể cả khi thư mục đích đã có file .npy",
    )
    return parser.parse_args(argv)


def read_split(input_dir: Path, split: str) -> list[str]:
    """Tên file volume của một split, đọc từ ``dataset.json``.

    Hai khoá có định dạng khác nhau — đây là bẫy của bộ dữ liệu, không phải lựa
    chọn thiết kế::

        "training": [{"image": "./imagesTr/X.nii.gz", "label": "./labelsTr/X.nii.gz"}, ...]
        "test":     ["./imagesTs/Y.nii.gz", ...]

    Tiền tố ``imagesTs/`` ở khoá ``test`` **không tương ứng thư mục nào có thật**:
    cả 192 volume đều nằm trong ``imagesTr/``. Chỉ lấy phần basename.
    """
    with open(input_dir / "dataset.json", encoding="utf-8") as fh:
        meta = json.load(fh)

    if split not in meta:
        raise SystemExit(f"dataset.json không có khoá {split!r}; có: {sorted(meta)}")

    entries = meta[split]
    names = [os.path.basename(e["image"] if isinstance(e, dict) else e) for e in entries]

    duplicates = [n for n, c in Counter(names).items() if c > 1]
    if duplicates:
        raise SystemExit(f"dataset.json liệt kê trùng volume trong {split!r}: {duplicates}")
    return sorted(names)


def slice_names(volume_filename: str, index: int) -> tuple[str, str]:
    """``ID_x_ID_y.nii.gz``, 17 -> ``BHSD_ID_x_ID_y_017.npy``, ``..._017_seg.npy``.

    Giữ nguyên ``preprocess.py``: ``split('.')[0]`` (không phải ``Path.stem``, vốn
    chỉ bỏ được một đuôi của ``.nii.gz``) và ``zfill(3)``.

    ``zfill(3)`` là lý do việc ghép cặp bằng ``sorted()`` chạy đúng: đệm số 0 cho
    thứ tự chuỗi trùng thứ tự số, nên lát 9 đứng trước lát 10. Volume nào có hơn
    1000 lát sẽ phá bất biến này — ``convert_volume`` báo lỗi nếu gặp.
    """
    stem = volume_filename.split(".")[0]
    base = f"BHSD_{stem}_{str(index).zfill(3)}"
    return f"{base}.npy", f"{base}_seg.npy"


def _as_uint8(mask: np.ndarray, context: str) -> np.ndarray:
    """Mask sang ``uint8``; báo lỗi nếu có giá trị ngoài 0..5."""
    values = np.unique(mask)
    unexpected = [int(v) for v in values if v < 0 or v > MAX_LABEL]
    if unexpected:
        raise SystemExit(
            f"{context}: mask có giá trị {unexpected} ngoài 0..{MAX_LABEL}. "
            f"Nhãn phân loại suy ra từ giá trị mask nên đây là lỗi dữ liệu, không bỏ qua được."
        )
    return mask.astype(np.uint8)


def convert_volume(
    scan_path: Path,
    mask_path: Path,
    ct_dir: Path,
    mask_dir: Path,
    lesion_only: bool,
    clipped: Counter | None = None,
) -> tuple[int, int, Counter]:
    """Một volume -> các lát ``.npy``. Trả về (số lát ghi, số lát có tổn thương, đếm theo phân nhóm)."""
    clipped = Counter() if clipped is None else clipped
    import SimpleITK as sitk

    scan = sitk.GetArrayFromImage(sitk.ReadImage(str(scan_path)))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))

    if scan.shape != mask.shape:
        raise SystemExit(f"{scan_path.name}: ảnh {scan.shape} khác mask {mask.shape}")
    if scan.shape[0] > 999:
        raise SystemExit(
            f"{scan_path.name}: {scan.shape[0]} lát, vượt quá zfill(3). "
            f"Ghép cặp bằng sorted() sẽ lệch — xem docstring slice_names."
        )

    written = lesions = 0
    per_class: Counter = Counter()

    for i in range(scan.shape[0]):
        mask_slice = mask[i]
        has_lesion = bool(mask_slice.any())
        if lesion_only and not has_lesion:
            continue

        ct_name, seg_name = slice_names(scan_path.name, i)
        np.save(ct_dir / ct_name, hu_to_int16(scan[i], f"{scan_path.name}[{i}]", clipped))
        np.save(mask_dir / seg_name, _as_uint8(mask_slice, f"{mask_path.name}[{i}]"))

        written += 1
        if has_lesion:
            lesions += 1
            for value in np.unique(mask_slice):
                if value > 0:
                    per_class[SUBTYPES[int(value) - 1]] += 1

    return written, lesions, per_class


def verify_pairing(ct_dir: Path, mask_dir: Path) -> None:
    """Kiểm tra bất biến mà ``BHSDLabeledDataset`` dựa vào nhưng không tự kiểm.

    Loader đọc hai thư mục độc lập bằng ``sorted(os.listdir())`` rồi ghép theo chỉ
    số; nó chỉ so **số lượng**. Nếu thứ tự lệch, ảnh của lát này đi với mask của
    lát khác và không có gì báo lỗi. Ở đây kiểm tra từng cặp một, khớp tên thật.
    """
    cts = sorted(f for f in os.listdir(ct_dir) if f.endswith(".npy"))
    masks = sorted(f for f in os.listdir(mask_dir) if f.endswith(".npy"))

    if len(cts) != len(masks):
        raise SystemExit(f"{len(cts)} ảnh nhưng {len(masks)} mask trong {ct_dir.parent}")

    for ct_name, mask_name in zip(cts, masks):
        if mask_name != f"{ct_name[:-len('.npy')]}_seg.npy":
            raise SystemExit(
                f"ghép cặp lệch trong {ct_dir.parent}: {ct_name!r} <-> {mask_name!r}"
            )


def prepare_split(
    input_dir: Path, output_root: Path, split: str, lesion_only: bool, overwrite: bool
) -> None:
    # `training` -> train2D, `test` -> test2D: tên thư mục mà configs/base.yaml trỏ tới.
    out_dir = output_root / ("train2D" if split == "training" else "test2D")
    ct_dir, mask_dir = out_dir / "ct_2d", out_dir / "mask_2d"

    existing = [d for d in (ct_dir, mask_dir) if d.is_dir() and any(d.glob("*.npy"))]
    if existing and not overwrite:
        raise SystemExit(
            f"{out_dir} đã có file .npy. Dùng --overwrite để ghi lại, "
            f"nhưng hãy xoá thư mục trước — ghi đè lên bản cũ có cấu hình khác "
            f"sẽ để lại file mồ côi và làm lệch ghép cặp ảnh–mask."
        )

    ct_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    volumes = read_split(input_dir, split)
    print(f"\n[{split}] {len(volumes)} volume -> {out_dir}")

    total = total_lesions = 0
    per_class: Counter = Counter()
    clipped: Counter = Counter()

    for name in tqdm(volumes, unit="vol"):
        scan_path = input_dir / "imagesTr" / name
        mask_path = input_dir / "labelsTr" / name
        for path in (scan_path, mask_path):
            if not path.is_file():
                raise SystemExit(f"thiếu file: {path}")

        written, lesions, counts = convert_volume(
            scan_path, mask_path, ct_dir, mask_dir, lesion_only, clipped
        )
        total += written
        total_lesions += lesions
        per_class.update(counts)

    verify_pairing(ct_dir, mask_dir)

    print(f"  đã ghi        : {total} lát")
    print(f"  có tổn thương : {total_lesions}")
    print(f"  nền           : {total - total_lesions}")
    for subtype in SUBTYPES:
        print(f"    {subtype:<18}: {per_class[subtype]}")

    report = format_clip_report(clipped)
    if report:
        print(report)

    if split == "training" and not lesion_only:
        # docs/HANDOVER.md §4.6: hằng số BHSD_POS_COUNT/BHSD_NEG_COUNT cộng lại
        # bằng 1.114 cho mọi lớp, tức thống kê chỉ tính trên lát dương. Con số
        # dưới đây là mốc để biết dữ liệu và split có đúng bản đã sinh ra
        # DSC 0.7470 hay không.
        expected = 1114
        status = "khớp" if total_lesions == expected else "LỆCH"
        print(
            f"\n  Đối chiếu bài báo: {total_lesions} lát dương so với {expected} kỳ vọng -> {status}"
        )
        if total_lesions != expected:
            print(
                "  Lệch không tự động là sai, nhưng phải giải thích được trước khi\n"
                "  đem số liệu so với bài báo. Đặt loss.pos_weight_from_data: true\n"
                "  để đếm lại trọng số lớp thay vì dùng hằng số cũ."
            )


def main(argv=None) -> int:
    args = parse_args(argv)
    input_dir = Path(args.input_dir).resolve()
    output_root = Path(args.output_dir).resolve()

    if not (input_dir / "dataset.json").is_file():
        raise SystemExit(f"không thấy {input_dir / 'dataset.json'}")

    for split in args.splits:
        prepare_split(input_dir, output_root, split, args.lesion_only, args.overwrite)

    print(f"\nXong. Đặt data.root: {output_root} trong config.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
