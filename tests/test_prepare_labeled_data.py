"""Test cho ``scripts/prepare_labeled_data.py``.

Trọng tâm là bất biến **ghép cặp ảnh–mask**. ``BHSDLabeledDataset`` đọc hai thư
mục độc lập bằng ``sorted(os.listdir())`` rồi ghép theo chỉ số, và chỉ so số
lượng file. Nếu quy ước đặt tên làm hai danh sách lệch thứ tự, mô hình học ảnh
của lát này với mask của lát khác mà **không có gì báo lỗi** — bug tệ nhất có
thể xảy ra ở tầng dữ liệu.

``conftest.fake_bhsd`` không phủ được rủi ro này: nó đặt tên ảnh và mask **giống
hệt nhau** (``slice_0000.npy`` ở cả hai thư mục), nên hậu tố ``_seg`` của dữ liệu
thật chưa từng được kiểm.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ihc.data.bhsd import BHSDLabeledDataset  # noqa: E402


def _load_script():
    """Nạp script theo đường dẫn — ``scripts/`` không phải package cài được."""
    path = REPO / "scripts" / "prepare_labeled_data.py"
    spec = importlib.util.spec_from_file_location("prepare_labeled_data", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare_labeled_data"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return _load_script()


def _write_volume(path: Path, hu: np.ndarray, dtype) -> None:
    import SimpleITK as sitk

    sitk.WriteImage(sitk.GetImageFromArray(hu.astype(dtype)), str(path))


@pytest.fixture
def fake_nnunet(tmp_path):
    """Bộ dữ liệu giả theo bố cục nnU-Net của BHSD.

    Bốn volume, **cả train lẫn test đều nằm trong ``imagesTr/``** — đúng như
    ``label_192/`` thật, và là lý do split phải đọc từ ``dataset.json``.

    Volume ``train_a`` cố tình có **12 lát** để chạm vào bẫy thứ tự chuỗi: nếu
    thiếu ``zfill(3)`` thì ``sorted()`` xếp lát 10 trước lát 9.
    """
    root = tmp_path / "label_fake"
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir(parents=True)

    rng = np.random.default_rng(0)
    # (tên, số lát, số lát có tổn thương)
    layout = [("train_a", 12, 5), ("train_b", 4, 2), ("test_a", 6, 3), ("test_b", 3, 0)]

    for name, depth, n_lesion in layout:
        hu = rng.integers(-1000, 2000, size=(depth, 16, 16))
        mask = np.zeros((depth, 16, 16), dtype=np.int64)
        for z in range(n_lesion):
            mask[z, 2:6, 2:6] = (z % 5) + 1  # phân nhóm 1..5
        _write_volume(root / "imagesTr" / f"{name}.nii.gz", hu, np.int16)
        _write_volume(root / "labelsTr" / f"{name}.nii.gz", mask, np.uint8)

    meta = {
        "labels": {"0": "background"},
        "numTraining": 2,
        "numTest": 2,
        # `training` là list dict, `test` là list chuỗi với tiền tố `imagesTs/`
        # không tồn tại — sao lại đúng định dạng thật của BHSD.
        "training": [
            {"image": "./imagesTr/train_a.nii.gz", "label": "./labelsTr/train_a.nii.gz"},
            {"image": "./imagesTr/train_b.nii.gz", "label": "./labelsTr/train_b.nii.gz"},
        ],
        "test": ["./imagesTs/test_a.nii.gz", "./imagesTs/test_b.nii.gz"],
    }
    (root / "dataset.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture
def prepared(script, fake_nnunet, tmp_path):
    out = tmp_path / "BHSD"
    assert script.main(["--input-dir", str(fake_nnunet), "--output-dir", str(out)]) == 0
    return out


# ── Split đọc từ dataset.json ─────────────────────────────────────────────
def test_split_read_from_dataset_json_not_from_directory(script, fake_nnunet):
    """Cả 4 volume nằm chung trong imagesTr/; split phải phân biệt được."""
    assert script.read_split(fake_nnunet, "training") == ["train_a.nii.gz", "train_b.nii.gz"]
    assert script.read_split(fake_nnunet, "test") == ["test_a.nii.gz", "test_b.nii.gz"]


def test_test_split_strips_nonexistent_imagesTs_prefix(script, fake_nnunet):
    """Tiền tố `./imagesTs/` không ứng với thư mục nào có thật — phải bị bỏ."""
    assert all("/" not in name for name in script.read_split(fake_nnunet, "test"))


# ── Quy ước đặt tên, giữ nguyên preprocess.py ─────────────────────────────
def test_slice_names_match_old_preprocess_convention(script):
    ct, seg = script.slice_names("ID_05331dc6_ID_47213b7e2e.nii.gz", 17)
    assert ct == "BHSD_ID_05331dc6_ID_47213b7e2e_017.npy"
    assert seg == "BHSD_ID_05331dc6_ID_47213b7e2e_017_seg.npy"


def test_double_extension_not_truncated_by_stem(script):
    """`.nii.gz` có hai đuôi: `Path.stem` chỉ bỏ một, để lại `.nii` trong tên."""
    ct, _ = script.slice_names("vol.nii.gz", 0)
    assert ".nii" not in ct


# ── Bất biến ghép cặp ─────────────────────────────────────────────────────
def test_sorted_listing_pairs_image_with_its_own_mask(prepared):
    """Bất biến chính: `sorted()` hai thư mục ra hai danh sách khớp từng cặp."""
    for split in ("train2D", "test2D"):
        cts = sorted(p.name for p in (prepared / split / "ct_2d").glob("*.npy"))
        masks = sorted(p.name for p in (prepared / split / "mask_2d").glob("*.npy"))
        assert len(cts) == len(masks)
        for ct, mask in zip(cts, masks):
            assert mask == ct.replace(".npy", "_seg.npy")


def test_zfill_keeps_slice_10_after_slice_9(prepared):
    """Volume 12 lát: thiếu zfill(3) thì `sorted()` xếp `_10` trước `_9`."""
    names = sorted(
        p.name for p in (prepared / "train2D" / "ct_2d").glob("BHSD_train_a_*.npy")
    )
    indices = [int(n.rsplit("_", 1)[1].removesuffix(".npy")) for n in names]
    assert indices == sorted(indices) == list(range(12))


def test_volume_id_of_image_survives_rsplit(prepared):
    """`BHSDLabeledDataset._subsample_volumes` cắt volume id bằng `rsplit('_', 1)`."""
    from ihc.data.bhsd import _volume_id

    ids = {_volume_id(p.name) for p in (prepared / "train2D" / "ct_2d").glob("*.npy")}
    assert ids == {"BHSD_train_a", "BHSD_train_b"}


# ── Giữ lát nền ───────────────────────────────────────────────────────────
def test_background_slices_are_kept_by_default(prepared):
    """`only_foreground` + `bg_keep_ratio` cần lát nền có mặt để tự chọn."""
    masks = sorted((prepared / "train2D" / "mask_2d").glob("*.npy"))
    sums = [int(np.load(m).sum()) for m in masks]
    assert len(masks) == 12 + 4          # toàn bộ lát của train_a và train_b
    assert sum(s > 0 for s in sums) == 7  # 5 + 2 lát có tổn thương
    assert sum(s == 0 for s in sums) == 9


def test_lesion_only_flag_drops_background(script, fake_nnunet, tmp_path):
    out = tmp_path / "BHSD_pos"
    script.main(
        ["--input-dir", str(fake_nnunet), "--output-dir", str(out),
         "--splits", "training", "--lesion-only"]
    )
    masks = list((out / "train2D" / "mask_2d").glob("*.npy"))
    assert len(masks) == 7
    assert all(np.load(m).sum() > 0 for m in masks)


# ── Kiểu dữ liệu ──────────────────────────────────────────────────────────
def test_dtypes_are_compact_and_lossless(prepared, fake_nnunet):
    ct = sorted((prepared / "train2D" / "ct_2d").glob("*.npy"))[0]
    mask = sorted((prepared / "train2D" / "mask_2d").glob("*.npy"))[0]
    assert np.load(ct).dtype == np.int16
    assert np.load(mask).dtype == np.uint8


def test_hu_values_survive_roundtrip_exactly(prepared, fake_nnunet):
    """int16 phải là biến đổi không mất mát, không chỉ là kiểu nhỏ hơn."""
    import SimpleITK as sitk

    original = sitk.GetArrayFromImage(
        sitk.ReadImage(str(fake_nnunet / "imagesTr" / "train_b.nii.gz"))
    )
    for z in range(original.shape[0]):
        saved = np.load(prepared / "train2D" / "ct_2d" / f"BHSD_train_b_{z:03d}.npy")
        assert np.array_equal(saved.astype(np.int64), original[z].astype(np.int64))


def test_widest_window_range_is_derived_from_the_presets(script):
    """Biên an toàn phải suy ra từ WINDOW_PRESETS, không phải hằng số chép tay."""
    from ihc.data.windowing import WINDOW_PRESETS

    lo, hi = script.widest_window_range()
    for width, level in WINDOW_PRESETS.values():
        assert lo <= level - width / 2.0
        assert hi >= level + width / 2.0

    # Biên int16 phải nằm ngoài dải đó — đây là điều làm cho clip vô hại.
    assert lo > np.iinfo(np.int16).min and hi < np.iinfo(np.int16).max


def test_extreme_outlier_hu_is_clipped_not_rejected(script, fake_nnunet, tmp_path):
    """BHSD thật có 6 voxel |HU| > 32767; clip chúng thay vì bỏ cả volume."""
    import SimpleITK as sitk

    hu = np.zeros((2, 16, 16), dtype=np.float32)
    hu[0, 0, 0] = -33504.0  # giá trị thật từ ID_e714812a_ID_11a3b1afdc
    hu[0, 0, 1] = 31701.0   # cũng là giá trị thật, nhưng CÒN trong dải int16
    hu[0, 0, 2] = 40000.0   # vượt biên trên, để kiểm cả hai phía
    sitk.WriteImage(sitk.GetImageFromArray(hu), str(fake_nnunet / "imagesTr" / "train_b.nii.gz"))
    sitk.WriteImage(
        sitk.GetImageFromArray(np.zeros((2, 16, 16), dtype=np.uint8)),
        str(fake_nnunet / "labelsTr" / "train_b.nii.gz"),
    )

    out = tmp_path / "clipped"
    assert script.main(
        ["--input-dir", str(fake_nnunet), "--output-dir", str(out), "--splits", "training"]
    ) == 0

    saved = np.load(out / "train2D" / "ct_2d" / "BHSD_train_b_000.npy")
    assert saved.dtype == np.int16
    assert saved[0, 0] == np.iinfo(np.int16).min
    assert saved[0, 1] == 31701          # trong dải -> giữ nguyên, không clip
    assert saved[0, 2] == np.iinfo(np.int16).max


def test_clipping_does_not_change_what_the_model_sees(script):
    """Sau khi áp cửa sổ, giá trị bị clip và giá trị gốc cho cùng kết quả."""
    from ihc.data.windowing import stack_windows

    original = np.array([[-33504.0, 31701.0, 40.0]], dtype=np.float32)
    clipped = np.clip(original, np.iinfo(np.int16).min, np.iinfo(np.int16).max)

    for names in (["brain", "subdural"], ["bone"], sorted(__import__(
        "ihc.data.windowing", fromlist=["WINDOW_PRESETS"]).WINDOW_PRESETS)):
        assert np.array_equal(stack_windows(original, names), stack_windows(clipped, names))


def test_mask_value_out_of_range_is_rejected_loudly(script, fake_nnunet, tmp_path):
    """Nhãn phân loại suy ra từ giá trị mask, nên giá trị lạ là lỗi dữ liệu."""
    import SimpleITK as sitk

    bad = np.zeros((2, 16, 16), dtype=np.uint8)
    bad[0, 0, 0] = 9  # ngoài 0..5
    sitk.WriteImage(sitk.GetImageFromArray(bad), str(fake_nnunet / "labelsTr" / "train_b.nii.gz"))
    sitk.WriteImage(
        sitk.GetImageFromArray(np.zeros((2, 16, 16), dtype=np.int16)),
        str(fake_nnunet / "imagesTr" / "train_b.nii.gz"),
    )

    with pytest.raises(SystemExit, match="ngoài 0"):
        script.main(
            ["--input-dir", str(fake_nnunet), "--output-dir", str(tmp_path / "o"),
             "--splits", "training"]
        )


# ── Phát hiện lệch cặp ────────────────────────────────────────────────────
def test_verify_pairing_catches_a_missing_mask(script, prepared):
    """Xoá một mask -> lệch cặp; hàm kiểm tra phải bắt được."""
    ct_dir = prepared / "train2D" / "ct_2d"
    mask_dir = prepared / "train2D" / "mask_2d"
    sorted(mask_dir.glob("*.npy"))[3].unlink()

    with pytest.raises(SystemExit):
        script.verify_pairing(ct_dir, mask_dir)


def test_verify_pairing_catches_reordering_with_equal_counts(script, prepared):
    """Trường hợp nguy hiểm: số lượng vẫn khớp nhưng thứ tự lệch."""
    mask_dir = prepared / "train2D" / "mask_2d"
    victim = sorted(mask_dir.glob("*.npy"))[3]
    victim.rename(mask_dir / "zzz_seg.npy")  # đẩy xuống cuối danh sách sorted()

    with pytest.raises(SystemExit, match="lệch"):
        script.verify_pairing(prepared / "train2D" / "ct_2d", mask_dir)


# ── Hai script phải cùng hướng ảnh ────────────────────────────────────────
def test_labeled_and_unlabeled_scripts_agree_on_orientation(fake_nnunet, tmp_path):
    """Pha 2 ghép dữ liệu có nhãn với không nhãn; lệch hướng là sai âm thầm.

    ``nibabel.get_fdata()`` trả ``(x,y,z)`` còn ``SimpleITK`` trả ``(z,y,x)``, nên
    lát của nibabel **là transpose** của lát SimpleITK. Bản gốc
    ``code_ssl/prepare_unlabeled_data.py`` dùng nibabel còn ``preprocess.py``
    (dữ liệu có nhãn) dùng SimpleITK — hai nhánh lệch nhau.
    """
    from scripts.prepare_unlabeled_data import convert

    labeled = _load_script()
    out_labeled = tmp_path / "L"
    labeled.main(
        ["--input-dir", str(fake_nnunet), "--output-dir", str(out_labeled), "--splits", "training"]
    )

    unlabeled_src = tmp_path / "src"
    unlabeled_src.mkdir()
    (unlabeled_src / "train_a.nii.gz").write_bytes(
        (fake_nnunet / "imagesTr" / "train_a.nii.gz").read_bytes()
    )
    out_unlabeled = tmp_path / "U"
    convert(str(unlabeled_src), str(out_unlabeled))

    for z in (0, 3, 11):
        from_labeled = np.load(out_labeled / "train2D" / "ct_2d" / f"BHSD_train_a_{z:03d}.npy")
        from_unlabeled = np.load(out_unlabeled / f"train_a_slice{z:03d}.npy")
        assert np.array_equal(from_labeled, from_unlabeled), f"lát {z} lệch hướng"


# ── Không ghi đè âm thầm ──────────────────────────────────────────────────
def test_refuses_to_write_into_populated_dir_without_overwrite(script, fake_nnunet, prepared):
    with pytest.raises(SystemExit, match="overwrite"):
        script.main(
            ["--input-dir", str(fake_nnunet), "--output-dir", str(prepared),
             "--splits", "training"]
        )


# ── Đầu-cuối: loader thật đọc được ────────────────────────────────────────
def test_output_is_consumable_by_the_real_dataset(prepared):
    ds = BHSDLabeledDataset(
        image_dir=str(prepared / "train2D" / "ct_2d"),
        mask_dir=str(prepared / "train2D" / "mask_2d"),
        windows=["brain", "subdural"],
        img_size=16,
        only_foreground=False,
    )
    assert len(ds) == 16
    sample = ds[0]
    assert sample["image"].shape == (2, 16, 16)
    assert sample["mask"].shape == (1, 16, 16)
    assert sample["label_classification"].shape == (5,)


def test_classification_label_recovers_the_subtype_written_into_the_mask(prepared):
    """Lát z của train_a có phân nhóm (z%5)+1 -> đúng bit đó phải bật."""
    ds = BHSDLabeledDataset(
        image_dir=str(prepared / "train2D" / "ct_2d"),
        mask_dir=str(prepared / "train2D" / "mask_2d"),
        windows=["brain"],
        img_size=16,
        only_foreground=False,
    )
    by_name = {name: i for i, name in enumerate(ds.image_list)}
    for z in range(5):
        sample = ds[by_name[f"BHSD_train_a_{z:03d}.npy"]]
        expected = np.zeros(5, dtype=np.float32)
        expected[z % 5] = 1.0
        assert np.array_equal(sample["label_classification"].numpy(), expected)


def test_foreground_undersampling_reaches_the_documented_ratio(prepared):
    """`only_foreground` + `bg_keep_ratio=0.5`: 7 lát dương -> 7 + 3 lát nền."""
    ds = BHSDLabeledDataset(
        image_dir=str(prepared / "train2D" / "ct_2d"),
        mask_dir=str(prepared / "train2D" / "mask_2d"),
        windows=["brain"],
        img_size=16,
        only_foreground=True,
        bg_keep_ratio=0.5,
    )
    assert len(ds) == 7 + int(7 * 0.5)
