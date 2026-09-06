# Tài liệu bàn giao

Dành cho người tiếp quản dự án. Đọc hết một lượt trước khi chạy thí nghiệm đầu
tiên — có vài quy ước không đoán được từ code.

Ba tài liệu đi kèm:
* [ENVIRONMENT.md](ENVIRONMENT.md) — dựng env, sinh dữ liệu 2D, và **ba bất biến phá là sai âm thầm**
* [PAPER_MAPPING.md](PAPER_MAPPING.md) — bài báo ↔ code, và **các điểm không khớp**
* [MIGRATION.md](MIGRATION.md) — code cũ nằm ở đâu trong cấu trúc mới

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
Pha 1 (có giám sát)          Pha 2 (bán giám sát, Mean Teacher)
1.671 lát có nhãn      →     + 18.969 lát không nhãn
UNet++ + Wide-ResNet50-2     student ← warm-start từ Pha 1
                             teacher = EMA(student), decay 0.999
                             consistency CHỈ cho nhánh segmentation
```

## 2. Cấu trúc

```
ihc/
  config.py       lược đồ cấu hình; mọi trường và giá trị hợp lệ ở đây
  metrics.py      Dice, IoU, AUROC, F1, overall_score
  data/           windowing → transforms → bhsd/pseudo → builders
  models/         heads → multitask → builders (nạp checkpoint, warm-start)
  losses/         segmentation, classification, weighting, consistency, builders
  engine/         context → supervised / meanteacher / self_training; ema,
                  evaluator, checkpoint, runner
  utils/          seeding, logging, scheduler
configs/          một tệp YAML cho mỗi thí nghiệm — xem mục 2b
scripts/          train, evaluate, generate_pseudo_labels, prepare_unlabeled_data
tests/            264 test, chạy được trên CPU không cần dữ liệu thật
```

Luồng: `scripts/train.py` → `load_config` → `engine/runner.run` →
`build_context` (dựng loader, model, loss, optimizer) → vòng lặp tương ứng.

## 2b. 17 config có sẵn — 2 model × (1 canonical + 1 biến thể loss + 6 kênh) + 2 Pha 2

**Pha 1 — model_base** (đầu `smp_aux`):
`model_base.yaml` (canonical, 2 kênh brain+subdural) + 6 biến thể kênh
`model_base_{1ch_brain,1ch_subdural,1ch_bone,2ch_subdural_bone,2ch_bone_brain,3ch_all}.yaml`.

**Pha 1 — model_lesion_guided** (đầu `LesionGuidedClsHead`): cùng khuôn
mẫu, `model_lesion_guided.yaml` + 6 biến thể kênh
`model_lesion_guided_{1ch_brain,...,3ch_all}.yaml`, cộng
`model_lesion_guided_bcedice_fixed.yaml` (biến thể loss thay thế, Dice nhỉnh
hơn một chút — xem README.md mục "Kết quả đã biết").

**Pha 2 — Mean Teacher**: `phase2_meanteacher_from_base.yaml` và
`phase2_meanteacher_from_lesion_guided.yaml`, mỗi file `_base_` trỏ đúng model
Pha 1 tương ứng nên tự kế thừa `cls_head`/loss/weighting — chỉ cần sửa
`data.unlabeled_images` và xác nhận `model.warm_start` trỏ đúng checkpoint.

Đổi số kênh cho bất kỳ config Pha 1 nào không cần file riêng — ghi đè thẳng
`--set data.windows=[...]` (xem mục 3).

## 3. Chạy

```bash
uv sync --group dev        # xem ENVIRONMENT.md nếu máy chưa có dữ liệu 2D

# Pha 1 — model_base hoặc model_lesion_guided 
python scripts/train.py --config configs/model_base.yaml
python scripts/train.py --config configs/model_lesion_guided.yaml

# Pha 2 — sửa data.unlabeled_images, xác nhận model.warm_start trước khi chạy
python scripts/train.py --config configs/phase2_meanteacher_from_base.yaml

# Đánh giá
python scripts/evaluate.py --config configs/model_base.yaml \
    --checkpoint runs/model_base/best_model_overall.pth

# Chấm mô hình teacher của checkpoint SSL
python scripts/evaluate.py --config configs/phase2_meanteacher_from_base.yaml \
    --checkpoint runs/phase2_meanteacher_from_base/best_model_overall.pth --teacher
```

Thử nhanh không cần sửa YAML:

```bash
python scripts/train.py --config configs/model_base.yaml \
    --set optim.lr=1e-4 train.epochs=30 data.windows=[brain]

# xem cấu hình đã hợp nhất mà không chạy
python scripts/train.py --config configs/model_lesion_guided.yaml --print-config
```

**Thêm thí nghiệm mới = thêm một tệp YAML kế thừa `base.yaml`.** Không sao chép
tệp Python. Nếu thấy mình sắp copy một tệp `.py`, gần như chắc chắn thứ bạn cần
là một trường config mới.

## 4. Sáu quy ước cần biết

### 4.1 Số kênh suy ra từ `data.windows`

`windows: [brain, subdural]` → 2 kênh. Không khai báo `in_channels` ở đâu cả.
Chính vì hai nơi khai báo độc lập mà code cũ để Pha 1 chạy 2 kênh còn Pha 2 cố
định 3 kênh, khiến warm-start không bao giờ chạy được.

### 4.2 Dice/IoU bỏ qua lát nền đoán đúng

Lát mà **cả** dự đoán lẫn nhãn đều rỗng không được tính vào trung bình. Với
`smooth = 1e-6`, lát như vậy cho giá trị do hằng số làm trơn quyết định chứ không
phải 1,0. Xem [PAPER_MAPPING.md §6](PAPER_MAPPING.md). **Đừng đổi** — mọi số liệu
cũ sẽ không còn so sánh được.

### 4.3 Chọn mô hình theo `overall`, không theo Dice

```
overall = ((dice + iou) / 2 + f1_macro) / 2
```

Hai mốc được lưu riêng: `best_model_dice.pth` và `best_model_overall.pth`. Bộ
đếm dừng sớm bám theo **overall**. Bài báo báo cáo Dice, nên khi đối chiếu số
liệu hãy dùng `best_model_dice.pth`.

### 4.4 Batch hiệu dụng 32 qua tích luỹ gradient

`batch_size: 8` + `mini_batch: 32` → cập nhật sau mỗi 4 lượt. Đổi `batch_size`
cho vừa bộ nhớ GPU **không** làm đổi động lực học, miễn giữ `mini_batch: 32`.

Hệ quả với Mean Teacher: **EMA chỉ cập nhật sau bước optimizer thật**, không phải
mỗi vòng lặp. Cập nhật mỗi vòng lặp sẽ làm teacher chạy nhanh gấp `accum_steps`
lần so với thiết kế.

### 4.5 Lát nền được lấy mẫu bớt khi train, giữ nguyên khi đánh giá

`only_foreground: true` giữ toàn bộ lát có tổn thương + `bg_keep_ratio` (0,5) lần
số đó lát nền → 1.114 + 557 = 1.671 lát. Tập validation **luôn** dùng toàn bộ,
phản ánh phân bố thật lúc triển khai.

### 4.6 Trọng số lớp tính trên lát dương

`BHSD_POS_COUNT`/`BHSD_NEG_COUNT` cộng lại bằng 1.114 cho mọi lớp — tức thống kê
chỉ tính trên các lát **có tổn thương**, bỏ 557 lát nền cũng nằm trong tập train.
Đây là hằng số chép từ code cũ. Đổi `labeled_ratio` hoặc dùng bộ dữ liệu khác thì
phải đặt `loss.pos_weight_from_data: true` để đếm lại.

## 5. Kiểm thử

```bash
python -m pytest tests/ -q          # ~1 phút trên CPU, không cần dữ liệu thật
```

Ba tầng:

1. **Unit test** — windowing, transform, head, loss, metric, EMA, checkpoint.
2. **Test tương đương** (`test_equivalence_*.py`) — nạp module cũ theo đường dẫn,
   chạy song song với bản mới trên cùng dữ liệu và cùng trạng thái RNG, so từng
   tensor bit-for-bit. Đây là bằng chứng chính rằng refactor không làm lệch kết
   quả, và chỉ làm được vì code cũ còn nguyên.
3. **Smoke test** (`test_engine.py`) — chạy thật vòng lặp huấn luyện trên dữ liệu
   giả 64×64: loss giảm, checkpoint ghi/đọc lại được, EMA đúng nhịp.

`tests/conftest.py` sinh bộ BHSD giả trong thư mục tạm; không cần dữ liệu thật.