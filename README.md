# Phân đoạn và phân loại xuất huyết nội sọ trên CT

Học đa nhiệm (phân đoạn + phân loại 5 phân nhóm) kết hợp bán giám sát Mean
Teacher trên bộ dữ liệu BHSD. Hai kiến trúc đầu phân loại, đặt tên rõ ràng:

* **`model_base`** — đầu `smp_aux` 
* **`model_lesion_guided`** 
  segmentation dự đoán làm bản đồ chú ý dẫn hướng phân loại

```bash
pip install -r requirements.txt        # hoặc: uv sync --group dev — xem docs/ENVIRONMENT.md

# Pha 1 — model_base 
python scripts/train.py --config configs/model_base.yaml

# Pha 1 — model_lesion_guided 
python scripts/train.py --config configs/model_lesion_guided_seg_focus.yaml
python scripts/train.py --config configs/model_lesion_guided_cls_focus.yaml

# Pha 2 — bán giám sát, khởi động từ model tương ứng; sửa
# data.unlabeled_images và kiểm tra model.warm_start trước khi chạy
python scripts/train.py --config configs/phase2_meanteacher_from_base.yaml
python scripts/train.py --config configs/phase2_meanteacher_from_lesion_guided.yaml

# Đánh giá một checkpoint
python scripts/evaluate.py --config configs/model_base.yaml \
    --checkpoint runs/model_base/best_model_overall.pth

# Kiểm thử — ~1 phút trên CPU, không cần dữ liệu thật
python -m pytest tests/ -q
```

Thêm thí nghiệm mới bằng một tệp YAML kế thừa `configs/base.yaml` (hoặc kế
thừa `model_base.yaml`/`model_lesion_guided_seg_focus.yaml`/
`model_lesion_guided_cls_focus.yaml` để giữ nguyên head), không
sao chép tệp Python. Ghi đè nhanh không cần sửa YAML:
`--set optim.lr=1e-4 data.windows=[brain]`.

## Chọn số kênh đầu vào

Số kênh suy ra từ `data.windows` (3 cửa sổ HU: `brain`, `subdural`, `bone`).
Có sẵn cấu hình cho cả 7 tổ hợp, cho cả 2 model — đổi `model_base` thành
`model_lesion_guided` trong tên file để dùng kiến trúc kia (2 kênh brain +
subdural: `model_lesion_guided_seg_focus.yaml`, `model_lesion_guided_cls_focus.yaml`):

| Số kênh | Tổ hợp | File (model_base) |
|---|---|---|
| 1 | brain | `model_base_1ch_brain.yaml` |
| 1 | subdural | `model_base_1ch_subdural.yaml` |
| 1 | bone | `model_base_1ch_bone.yaml` |
| 2 | brain + subdural | `model_base.yaml` (mặc định — cấu hình thắng của bài báo) |
| 2 | subdural + bone | `model_base_2ch_subdural_bone.yaml` |
| 2 | bone + brain | `model_base_2ch_bone_brain.yaml` |
| 3 | brain + subdural + bone | `model_base_3ch_all.yaml` |


Chọn `model_base` nếu ưu tiên định vị đúng vùng tổn thương (segmentation).
Chọn `model_lesion_guided` nếu ưu tiên phát hiện đúng loại tổn thương (5 lớp
phân loại ICH).

## Tài liệu

| Tệp | Nội dung |
|---|---|
| [docs/HANDOVER.md](docs/HANDOVER.md) | **Đọc trước tiên.** Kiến trúc, cách chạy|
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | Dựng môi trường, sinh dữ liệu 2D, sổ tay sự cố |
| [ihc/config.py](ihc/config.py) | Toàn bộ trường cấu hình và giá trị hợp lệ |
| [ihc/models/heads.py](ihc/models/heads.py) | Chi tiết `LesionGuidedClsHead` và 3 cờ sửa đổi |
