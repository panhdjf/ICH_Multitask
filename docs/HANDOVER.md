# Tài liệu bàn giao

Dành cho người tiếp quản dự án. Đọc hết một lượt trước khi chạy thí nghiệm đầu
tiên — có vài quy ước không đoán được từ code.

Tài liệu đi kèm:
* [ENVIRONMENT.md](ENVIRONMENT.md) — dựng env, sinh dữ liệu 2D, và **ba bất biến phá là sai âm thầm**

---

## 1. Bài toán

Phân đoạn và phân loại xuất huyết nội sọ (ICH) trên lát cắt CT 2D, hai nhiệm vụ
cùng lúc trên một bộ mã hoá dùng chung:

* **Segmentation** — mask nhị phân (có/không xuất huyết), UNet++ decoder
* **Classification** — 5 phân nhóm, **đa nhãn** (một lát có thể có nhiều phân
  nhóm cùng lúc), thứ tự: Epidural, Intraparenchymal, Intraventricular,
  Subarachnoid, Subdural

Dữ liệu: BHSD. Đầu vào 512×512, 2 kênh (cửa sổ brain + subdural).

Hai pha huấn luyện:

```
Pha 1 (có giám sát)          Pha 2 (bán giám sát, nhãn loại máu mức lát)
1.671 lát có nhãn      →     + 18.969 lát không có mask
UNet++ + Wide-ResNet50-2     khởi động từ toàn bộ trọng số Pha 1
                             segmentation: mask giả do mô hình Pha 1 sinh
                             phân loại: nhãn loại máu mức lát
```

## 2. Cấu trúc

```
ihc/
  config.py       lược đồ cấu hình; mọi trường và giá trị hợp lệ ở đây
  metrics.py      Dice, IoU, AUROC, F1, overall_score
  data/           windowing → transforms → bhsd/pseudo/slice_labels → builders
  models/         heads → multitask → builders (nạp checkpoint, warm-start)
  losses/         segmentation, classification, weighting, consistency, builders
  engine/         context → supervised / meanteacher / self_training /
                  slice_labels; ema, averaging, views, evaluator,
                  checkpoint, runner
  utils/          seeding, logging, scheduler
configs/          một tệp YAML cho mỗi thí nghiệm — xem mục 2b
scripts/          train, evaluate, generate_pseudo_labels, prepare_unlabeled_data
tests/            378 test, chạy được trên CPU không cần dữ liệu thật
```

Luồng: `scripts/train.py` → `load_config` → `engine/runner.run` →
`build_context` (dựng loader, model, loss, optimizer) → vòng lặp tương ứng.

## 2b. 20 config có sẵn

**Pha 1 — model_base** (đầu `smp_aux`):
`model_base.yaml` (canonical, 2 kênh brain+subdural) + 6 biến thể kênh
`model_base_{1ch_brain,1ch_subdural,1ch_bone,2ch_subdural_bone,2ch_bone_brain,3ch_all}.yaml`.

**Pha 1 — model_lesion_guided** (đầu `LesionGuidedClsHead`), 2 kênh
brain+subdural. Cấu hình chính là `model_lesion_guided_uncertainty.yaml`:

| File | Seed | Loss segmentation : phân loại | Học suất encoder |
|---|---|---|---|
| `model_lesion_guided_uncertainty.yaml` (chính) | 1 | tự học (uncertainty) | × 1 |
| `model_lesion_guided_seg_focus.yaml` | 1 | 0,65 : 0,35 | × 1 |
| `model_lesion_guided_cls_focus.yaml` | 0 | 0,65 : 1,05 | × 0,2 |

Với `uncertainty`, trọng số hai loss là tham số học được
(`UncertaintyWeighting` trong `ihc/losses/weighting.py`):

```
L = 1/(2·e^ŝ1)·L_seg + ŝ1 + 1/(2·e^ŝ2)·L_cls + ŝ2
```

ŝ1, ŝ2 khởi tạo bằng 0. Loss tổng có thể âm. `loss.weighting.alpha` không được
dùng.

Kế thừa `model_lesion_guided_seg_focus.yaml`: `model_lesion_guided_uncertainty.yaml`,
`model_lesion_guided_cls_focus.yaml` và 6 biến thể kênh
`model_lesion_guided_{1ch_brain,...,3ch_all}.yaml`. Các biến thể kênh dùng trọng
số cố định 0,65 : 0,35.

**Pha 2 — nhãn loại máu mức lát** (engine `slice_labels`):
`phase2_slice_labels_from_uncertainty.yaml` (chính),
`phase2_slice_labels_from_base.yaml`,
`phase2_slice_labels_from_seg_focus.yaml` và
`phase2_slice_labels_from_cls_focus.yaml`. Lát không có mask dùng mask giả do
checkpoint Pha 1 sinh ra và nhãn loại máu trong `data/bhsd_labels.csv`. Mô hình
cuối là `averaged.pth`, trung bình trọng số 5 epoch cuối.

Mỗi config khởi động từ checkpoint của cấu hình Pha 1 cùng tên và giữ loss,
augmentation của cấu hình đó. Trước khi chạy, sửa `data.unlabeled_images` và xác
nhận `model.warm_start` trỏ đúng checkpoint. Với `uncertainty`, ŝ1 và ŝ2 bắt đầu
lại từ 0 ở Pha 2.

Đổi số kênh cho bất kỳ config Pha 1 nào không cần file riêng — ghi đè thẳng
`--set data.windows=[...]` (xem mục 3).

## 3. Chạy

```bash
uv sync --group dev        # xem ENVIRONMENT.md nếu máy chưa có dữ liệu 2D

# Pha 1 — model_base hoặc model_lesion_guided (cấu hình chính: uncertainty)
python scripts/train.py --config configs/model_base.yaml
python scripts/train.py --config configs/model_lesion_guided_uncertainty.yaml

# Pha 2 — nhãn loại máu mức lát: sinh mask giả, huấn luyện, chấm; sửa
# data.unlabeled_images và kiểm tra model.warm_start trước khi chạy
python scripts/generate_pseudo_labels.py \
    --config configs/phase2_slice_labels_from_uncertainty.yaml \
    --checkpoint runs/model_lesion_guided_uncertainty/best_model_overall.pth
python scripts/train.py --config configs/phase2_slice_labels_from_uncertainty.yaml
python scripts/evaluate.py --config configs/phase2_slice_labels_from_uncertainty.yaml \
    --checkpoint runs/phase2_slice_labels_from_uncertainty/averaged.pth

# Đánh giá
python scripts/evaluate.py --config configs/model_lesion_guided_uncertainty.yaml \
    --checkpoint runs/model_lesion_guided_uncertainty/best_model_overall.pth
```

Thử nhanh không cần sửa YAML:

```bash
python scripts/train.py --config configs/model_base.yaml \
    --set optim.lr=1e-4 train.epochs=30 data.windows=[brain]

# xem cấu hình đã hợp nhất mà không chạy
python scripts/train.py --config configs/model_lesion_guided_uncertainty.yaml --print-config
```

**Thêm thí nghiệm mới = thêm một tệp YAML kế thừa `base.yaml`.** Không sao chép
tệp Python. Nếu thấy mình sắp copy một tệp `.py`, gần như chắc chắn thứ bạn cần
là một trường config mới.

## 4. Kiểm thử

```bash
python -m pytest tests/ -q          # ~1 phút trên CPU, không cần dữ liệu thật
```

Hai tầng:

1. **Unit test** — windowing, transform, head, loss, metric, EMA, checkpoint.
2. **Smoke test** (`test_engine.py`) — chạy thật vòng lặp huấn luyện trên dữ liệu
   giả 64×64: loss giảm, checkpoint ghi/đọc lại được, EMA đúng nhịp.

`tests/conftest.py` sinh bộ BHSD giả trong thư mục tạm; không cần dữ liệu thật.