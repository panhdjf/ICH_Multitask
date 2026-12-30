# Lỗi nhãn loại máu trong `train2D`

Ghi ngày 30/12/2026. **Trạng thái: chưa sửa**, dữ liệu vẫn nguyên như bản gốc.

## Lỗi

Ba volume của BHSD có mask vẽ đúng chỗ nhưng gán sai loại máu. Lỗi có sẵn trong file gốc (`raw/label_192/ground truths`), không phải do tiền xử lý.

| Volume | Lát bị sai (đếm từ 000) | Mask đang ghi | Loại đúng | Đổi giá trị mask |
|---|---|---|---|---|
| `BHSD_ID_596dfbc1_ID_fe7dab2602` | 015–024 (10 lát) | EDH | IVH | 1 → 3 |
| `BHSD_ID_a9fe41fd_ID_ba000cea10` | 020–022 (3 lát) | EDH | IVH | 1 → 3 |
| `BHSD_ID_9cc1c1a0_ID_8fb44d82d0` | 015–021 (7 lát) | SAH | IPH | 4 → 2 |

Giá trị mask: 1 EDH, 2 IPH, 3 IVH, 4 SAH, 5 SDH. Volume thứ ba còn có IVH thật ở lát 017–020 (giá trị 3), giữ nguyên phần này.

## Căn cứ

- **Nhãn RSNA 2019** ghi "loại đúng" ở trên cho đúng từng lát trong bảng, và không ghi loại mà mask đang có ở bất kỳ lát nào của ba volume. Xem `data/rsna_labels.csv` (không nằm trong git).
- **Vị trí máu trên ảnh** khớp với RSNA. Hai volume đầu có máu trong não thất, cách xương 51 và 32 pixel, trong khi 8 volume EDH còn lại đều cách xương không quá 5 pixel. Volume thứ ba là khối máu sâu trong nhu mô.
- **Đã quét cả 192 volume có mask** bằng nhãn RSNA: không có volume nào khác bị nhầm kiểu này, kể cả trong `test2D`.

Chưa có bác sĩ xác nhận.

## Ảnh hưởng

- 13 trong 63 lát EDH để train là sai (21 %).
- Chỉ nhãn loại máu bị sai. Vùng máu vẫn đúng, nên Dice không bị ảnh hưởng trực tiếp.
- Mọi mô hình train đến ngày 30/12/2026 đều đã học nhãn sai này, gồm `model_lesion_guided_seg_focus`, `model_lesion_guided_cls_focus` và các lượt Pha 2 khởi động từ chúng.

| Số lát có loại này | EDH | IPH | IVH | SAH | SDH |
|---|---|---|---|---|---|
| Hiện tại | 63 | 441 | 355 | 488 | 344 |
| Sau khi sửa | 50 | 448 | 368 | 481 | 344 |

## Việc cần làm khi sửa

1. Nhờ bác sĩ xem lại ba volume.
2. Đổi giá trị mask theo bảng đầu tiên lúc đọc hoặc lúc tiền xử lý. Không ghi đè file gốc.
3. Cập nhật số đếm trong `ihc/losses/classification.py` và Bảng 1 của bài báo:
   - `BHSD_POS_COUNT = (50, 448, 368, 481, 344)`
   - `BHSD_NEG_COUNT = (1064, 666, 746, 633, 770)`
   - Trong `tests/test_losses.py`, đổi `1051 / 63` thành `1064 / 50`, nếu không test này sẽ báo lỗi.
4. Train lại từ Pha 1, và chỉ so sánh các cấu hình train trên cùng bộ nhãn đã sửa.
5. Ghi trong bài báo rằng nhãn của ba volume đã được sửa và căn cứ để sửa.

## Chưa kết luận

Ở volume `BHSD_ID_9cc1c1a0_ID_8fb44d82d0`, RSNA còn ghi SDH ở lát 009 và 010 mà mask không có. Nên hỏi bác sĩ cùng lúc.
