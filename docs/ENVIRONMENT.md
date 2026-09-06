# Môi trường và dữ liệu

Cách dựng lại môi trường chạy được và sinh dữ liệu 2D từ volume 3D. Đọc trước
khi chạy thí nghiệm đầu tiên trên một máy mới.

---

## 1. Dựng môi trường

```bash
cd IHC_implement
uv sync --group dev
```

Xong. `uv` tự tải Python 3.12 nếu máy chưa có, và `uv.lock` ghim toàn bộ cây phụ
thuộc theo hash nên hai máy sẽ ra đúng cùng một môi trường.

Chạy bằng `.venv/bin/python`, hoặc `uv run python ...`:

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python scripts/train.py --config configs/model_base.yaml
```

### Vì sao là `uv` chứ không phải `requirements.txt`

`requirements.txt` (vẫn giữ lại để tham khảo) chỉ ghim các gói *trực tiếp*, không
ghim phụ thuộc bắc cầu, và không nói gì về CUDA. Cài lại từ nó trên một máy khác
gần như chắc chắn ra môi trường khác. `uv.lock` ghim tất cả — đây là điều kiện
cần để so sánh số liệu giữa các lần chạy.

### Nếu đĩa `/home` chật

`uv` mặc định cache về `~/.cache/uv`, và riêng torch đã ~3.5GB nén. Đổi chỗ bằng:

```bash
export UV_CACHE_DIR=/đường/dẫn/ổ/rộng/.uv-cache
```

---

## 2. Bản CUDA — vì sao là `cu130`

`pyproject.toml` lấy `torch`/`torchvision` từ index `download.pytorch.org/whl/cu130`,
**không** lấy wheel mặc định trên PyPI.

Lý do: GPU trên server là RTX 5090 — kiến trúc Blackwell, compute capability
**sm_120**. Wheel không có mã biên dịch cho sm_120 vẫn `import` được và
`torch.cuda.is_available()` vẫn trả `True`, nhưng **lỗi lúc chạy kernel**. Đây là
kiểu lỗi tốn nửa ngày mới tìm ra, nên kiểm tra bằng cách chạy thật:

```bash
.venv/bin/python -c "
import torch
print(torch.cuda.get_arch_list())              # phải có 'sm_120'
a = torch.randn(512, 512, device='cuda')
print('max|err| =', (a @ a - (a.cpu() @ a.cpu()).cuda()).abs().max().item())
"
```

Chọn `cu130` chứ không phải `cu128` vì index `cu128` chỉ có tới `torch 2.11`,
trong khi phiên bản đã ghim là `torch 2.13.0`. Driver trên máy báo CUDA 13.1 nên
`cu130` khớp; `cu129` cũng chạy được.

**Trên GPU khác** (Ampere, Ada — sm_80/sm_86/sm_89): đổi `cu130` thành bản CUDA
phù hợp với driver ở cả `[tool.uv.sources]` lẫn `[[tool.uv.index]]` trong
`pyproject.toml`, rồi `uv sync` lại.

### Ghim `segmentation-models-pytorch==0.5.0` — đừng nới

Ở 0.5.0 chữ ký là `UnetPlusPlusDecoder.forward(self, features: List[Tensor])`;
bản ≤ 0.4 dùng `forward(self, *features)`. Cả code cũ lẫn code này đều gọi
`decoder(features)` với một danh sách, nên bản cũ báo `TypeError`. Tên khoá trong
`decoder.blocks` (`x_0_1`, `x_0_2`, ...) cũng phụ thuộc phiên bản và được dùng
cho deep supervision.

---

## 3. Sinh dữ liệu 2D

Code đọc lát 2D `.npy`, còn dữ liệu gốc là volume 3D NIfTI. Hai script chuyển đổi:

```bash
# Dữ liệu CÓ NHÃN — bố cục nnU-Net (dataset.json + imagesTr/ + labelsTr/)
.venv/bin/python scripts/prepare_labeled_data.py \
    --input-dir  /mnt/mydisk/anhntp/IHC/label_192 \
    --output-dir /mnt/mydisk/anhntp/IHC/BHSD

# Dữ liệu KHÔNG NHÃN — cho Pha 2
.venv/bin/python scripts/prepare_unlabeled_data.py \
    --input-dir  /mnt/mydisk/anhntp/IHC/unlabel_2000/anybleed \
    --output-dir /mnt/mydisk/anhntp/IHC/BHSD/anybleed/ct_2d
```

Rồi trỏ `data.root` trong `configs/base.yaml` vào thư mục đầu ra. Đó là trường
**duy nhất** phụ thuộc máy.

### Cây thư mục sinh ra

```
BHSD/
  train2D/ct_2d/BHSD_<volume>_<idx:03d>.npy    mask_2d/BHSD_<volume>_<idx:03d>_seg.npy
  test2D/ct_2d/...                             mask_2d/...
  anybleed/ct_2d/<volume>_slice<idx:03d>.npy
```

### Ba bất biến, phá là sai âm thầm

**1. Ghép cặp ảnh–mask theo `sorted()`.** `BHSDLabeledDataset` đọc `ct_2d/` và
`mask_2d/` *độc lập* bằng `sorted(os.listdir())` rồi ghép theo chỉ số, và chỉ so
số lượng file. Nếu thứ tự hai danh sách lệch, mô hình học ảnh của lát này với mask
của lát khác mà **không có gì báo lỗi**. Hai chi tiết giữ cho nó đúng:

* hậu tố `_seg` gắn *sau* chỉ số lát, nên nó không chen vào giữa khi sắp xếp;
* `zfill(3)` cho chỉ số lát, để thứ tự chuỗi trùng thứ tự số (không có thì lát
  `_10` đứng trước lát `_9`).

`prepare_labeled_data.py::verify_pairing` kiểm tra bất biến này sau mỗi lần chạy.

**2. Một thư viện NIfTI: SimpleITK.** Hai thư viện trả trục khác nhau:

| | mảng trả về | lát thứ `k` |
|---|---|---|
| `SimpleITK.GetArrayFromImage` | `(z, y, x)` | `arr[k]` |
| `nibabel.get_fdata` | `(x, y, z)` | `arr[:, :, k]` |

Giá trị giống hệt nhau, nhưng **lát của nibabel là transpose của lát SimpleITK**.
Bản gốc `code_ssl/prepare_unlabeled_data.py` dùng nibabel còn `preprocess.py`
(dữ liệu có nhãn) dùng SimpleITK. Trộn hai nhánh thì ảnh không nhãn của Pha 2
lệch hướng giải phẫu so với ảnh có nhãn, và Mean Teacher học ràng buộc nhất quán
trên đúng chỗ lệch đó. Nay cả hai script dùng SimpleITK; `nibabel` đã gỡ khỏi
phụ thuộc để không ai vô tình dùng lại.

Test: `test_labeled_and_unlabeled_scripts_agree_on_orientation`.

**3. Không lọc lát nền.** `only_foreground: true` + `bg_keep_ratio: 0.5` *cần* lát
nền có mặt để tự chọn ra 1.114 lát dương + 557 lát nền = 1.671 lát. Lọc sẵn lúc
tiền xử lý thì con số đó không tái lập được. Cờ `--lesion-only` có sẵn nhưng mặc
định tắt, và bật nó là đi khỏi cấu hình của bài báo.

### Lưu `int16`, không phải `float32`

HU vốn là số nguyên và cả hai dataset đều `astype(np.float32)` sau khi load, nên
`int16` là trong suốt với mô hình mà chỉ tốn nửa dung lượng (~4.8GB thay vì
~9.6GB cho phần có nhãn).

Ngoại lệ đã đo: BHSD có **6 voxel trên 1,68 tỉ** (5 volume) với `|HU| > 32767` —
outlier lẻ, không phải HU vật lý. Chúng bị clip về biên `int16`, và điều đó không
đổi đầu vào mô hình vì cửa sổ HU rộng nhất (`bone`, kể cả jitter) đã cắt ở khoảng
`[-900, 1900]`. `hu_to_int16` **kiểm tra thật** bất biến đó — nếu ai thêm một
preset cửa sổ rộng tới mức chạm biên `int16`, hàm báo lỗi thay vì lặng lẽ làm
sai. Số voxel bị clip được in ra cuối mỗi lần chạy.

---

## 4. Kết quả xác minh trên server này

Chạy ngày 03-04/09/2026, Ubuntu, 3× RTX 5090 32GB, driver 590.48 (CUDA 13.1).

| Hạng mục | Kết quả |
|---|---|
| `torch` | `2.13.0+cu130`, `arch_list` có `sm_120`, kernel chạy thật |
| `torchvision` | `0.28.0+cu130` |
| Bộ test | **236 passed**, ~1,6 phút (gồm cả test tương đương bit-for-bit với code cũ) |
| Lát train sinh ra | 3.177 (1.114 có tổn thương / 2.063 nền) từ 96 volume |
| Lát test sinh ra | 3.227 (1.254 có tổn thương / 1.973 nền) từ 96 volume |
| Lát không nhãn sinh ra | **18.969** từ 562 volume `anybleed` (9,4 GB) |
| Bộ nhớ GPU, `batch_size: 8` | 7,86 GB đỉnh (AMP bật) — không cần hạ batch |
| Tốc độ, 1 run một mình | ~32 s/epoch train + ~30 s val |
| Tốc độ, 2 run song song | ~68 s/epoch train (tranh chấp CPU ở dataloader) |

### Xác nhận dữ liệu khớp bài báo

Số lát có tổn thương theo phân nhóm khớp **chính xác** hằng số `BHSD_POS_COUNT`
trong `ihc/losses/classification.py`, vốn được chép từ code cũ:

| | epidural | intraparenchymal | intraventricular | subarachnoid | subdural |
|---|---|---|---|---|---|
| `BHSD_POS_COUNT` | 63 | 441 | 355 | 488 | 344 |
| Tiền xử lý sinh ra | 63 | 441 | 355 | 488 | 344 |

Và `BHSD_NEG_COUNT` bằng đúng `1114 − pos` cho cả 5 lớp. Đây là xác nhận độc lập
5 chiều rằng bộ dữ liệu sinh ra từ `label_192/` **chính là bộ đã tạo ra
DSC 0.7470** — không phải một biến thể khác của BHSD.

Phía không nhãn cũng khớp: 562 volume trong `unlabel_2000/anybleed/` cho đúng
**18.969 lát**, bằng con số bài báo ghi cho Pha 2. Thư mục `unlabel_2000/nobleed/`
rỗng và tệp `unlabel_1980.zip` chưa giải nén — **không cần tới chúng**.

Nếu con số này lệch trên máy khác, dừng lại và tìm nguyên nhân trước khi đem kết
quả so với bài báo.

---

## 5. Sổ tay sự cố

| Triệu chứng | Nguyên nhân thường gặp |
|---|---|
| `TypeError` trong `UnetPlusPlusDecoder.forward` | `segmentation-models-pytorch` < 0.5.0 |
| Lỗi kernel CUDA dù `is_available()` là `True` | wheel không có mã cho sm_120 — xem §2 |
| `Số ảnh (N) khác số mask (M)` | tiền xử lý dừng giữa chừng; xoá thư mục đích và chạy lại, đừng dùng `--overwrite` chồng lên |
| Dice cao bất thường ngay epoch đầu | tập validation bị lọc còn lát dương; `only_foreground` chỉ áp cho train |
| Số lát dương ≠ 1.114 | sai bộ dữ liệu hoặc sai split — xem §4 |
| Pha 2 tệ hơn Pha 1 rõ rệt | kiểm tra hướng ảnh của dữ liệu không nhãn (§3 bất biến 2) |
