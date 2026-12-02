# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603191
Link fork GitHub: https://github.com/NBK1612/K5-L2-DAY18-NguyenBaoKhanh-2A202603191-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập                 | Giữ nguyên | Chỉnh | Thêm | Xóa | Sau khi rà (car / person) |
| ------------------- | ---------: | ----: | ---: | --: | ------------------------- |
| test_real (24 ảnh)  |        135 |     5 |    0 |   3 | 108 / 32                  |
| real_train (30 ảnh) |        141 |     1 |    2 |  35 | 132 / 12                  |

Lỗi gặp nhiều nhất của YOLO26x là gán nắp capo của chính xe quay (dải sáng ở đáy ảnh, khoảng y = 268–300, rộng 200–270 px) thành `car`. Trong 35 box xóa ở tập train có 28 box thuộc loại này, ví dụ r047, r050, r053 và r064 mỗi ảnh có hai box như vậy. Ở tập test cũng có hai box tương tự trong r019 và r030, tôi đã xóa. Lỗi thứ hai là box người bị cắt mất đầu: ở r024, r025 và r026 tôi kéo cạnh trên của box `person` lên 5–24 px cho sát phần nhìn thấy. Ảnh r058 có hai box `car` gần như trùng nhau trên cùng một xe ở xa (25×12 và 17×9 px) nên tôi gộp thành một; ảnh này cũng có một người đi bộ bị sót, tôi thêm box `person` 17×32 px và nới box người còn lại từ 20 lên 40 px chiều cao.

Trường hợp khó quyết định là xe bị cắt ở mép ảnh. Trong r064 có hai xe ở mép phải (36×18 và 30×11 px), xe sau chỉ thấy một phần và chiều cao dưới 12 px; r024 có một xe 15×26 px chỉ lộ một dải ở mép phải. Tôi xóa các box này vì phần nhìn thấy quá ít để nhận ra là xe, và box 30×11 nhỏ hơn ngưỡng khoảng 12 px của quy tắc. Đổi lại, tập train mất vài ví dụ xe ở xa. Sau khi rà, tập train vẫn chỉ có 12 `person` so với 132 `car`, nên tôi dự đoán lớp `person` sẽ là điểm yếu khi chỉ train bằng ảnh thật.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.5

| Baseline   | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
| ---------- | --------: | ------------------: | ---------------------: | ---------: |
| real_only  |      56.8 |                62.9 |                   50.6 |       91.7 |
| synth_only |      34.0 |                38.4 |                   29.6 |       95.5 |

`synth_only` đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ 34.0 trên ảnh thật, gap là 61.5 điểm. Model này còn kém `real_only` 22.8 điểm dù được train trên 448 ảnh, gấp gần 15 lần 30 ảnh thật. Recall trên ảnh thật chỉ 25.0% (35 trên 140 vật) trong khi precision vẫn ở mức 83.3%: model ít báo nhầm nhưng bỏ sót phần lớn vật.

Trong `results/synth_only_misses.jpg`, ảnh r028 bị sót cả 17 vật, kể cả chiếc xe bán tải trắng 131×121 px ở ngay sát mép phải, ba người đứng giữa ảnh (cao 41–47 px) và cả hàng xe đỗ bên trái. Ảnh r015 bị sót 9 trên 10 vật, trong đó có hai xe trắng đỗ sát mép phải (151×116 và 82×157 px). Model có dự đoán một box vàng quanh hai xe này, nhưng box quá rộng nên IoU dưới 0.5. Ảnh r020 bị sót 10 trên 13 xe, hầu hết là xe đỗ ven đường rộng 13–28 px. Tôi chia box chuẩn theo chiều cao. Với vật thấp hơn 30 px, `synth_only` bỏ sót 73 trên 88, `real_only` sót 50. Với vật cao từ 30 px trở lên, `synth_only` sót 32 trên 52, `real_only` sót 18. Gap có ở mọi cỡ vật nhưng nặng nhất ở vật nhỏ, ở xa.

Khác biệt rõ nhất giữa hai nguồn là cách vật xuất hiện trong khung hình. Theo `data/synth.csv`, mỗi ảnh mô phỏng trung bình chỉ có 1.0 người và 0.6 xe, thường đứng trọn vẹn giữa đường (xem `results/thu3_batch.jpg`). Ảnh thật có 4.8–5.8 vật mỗi ảnh, phần lớn là xe đỗ san sát, xe nhỏ ở cuối đường, và xe ở gần bị cắt ở mép ảnh như trong r028 và r015. Ngoài ra, một nửa ảnh mô phỏng là cảnh đêm và một nửa có mưa, trong khi ảnh thật đều là ban ngày, nắng gắt, có nắp capo và vệt phản chiếu kính chắn gió ở đáy ảnh.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng cùng bộ nhãn đã rà, seed 0, 400 bước, `imgsz` 480, `freeze` 10. Tôi không lọc ảnh mô phỏng (không dùng `synth.exclude` hay các khóa `night`, `rain`, `fog`); lab chọn ngẫu nhiên theo seed 200 hoặc 100 trong 448 ảnh. Mỗi lượt chỉ đổi một yếu tố so với lượt làm gốc.

| Lượt | Gốc       | Thay đổi                                     |   AP50 thật |  car | person | Recall | Precision |
| ---- | --------- | -------------------------------------------- | ----------: | ---: | -----: | -----: | --------: |
| thu1 | real_only | + 200 ảnh synth                              | 57.9 (+1.1) | 62.5 |   53.3 |   50.7 |      82.6 |
| thu2 | thu1      | 200 → 100 ảnh synth                          | 56.0 (−1.9) | 64.8 |   47.3 |   52.1 |      80.2 |
| thu3 | thu1      | + `fliplr: 0.5`                              | 62.0 (+4.1) | 65.2 |   58.9 |   52.1 |      81.1 |
| thu4 | thu3      | + `offline` dán 4 người vào bản sao ảnh thật | 64.5 (+2.5) | 65.3 |   63.8 |   56.4 |      79.0 |
| thu5 | thu4      | + dán 4 xe                                   | 62.2 (−2.3) | 64.6 |   59.9 |   53.6 |      79.8 |

**thu1, thêm 200 ảnh mô phỏng.** Giả thuyết là ảnh mô phỏng bù cho việc tập thật quá ít người. AP50 chỉ tăng 1.1 điểm so với `real_only`. Lớp `person` tăng 2.7 (50.6 → 53.3), lớp `car` giảm nhẹ 0.4, recall và precision giữ nguyên. Mức tăng này nằm trong dao động do lấy mẫu, nên riêng việc trộn synth chưa đủ để kết luận là có ích. Bước tiếp theo, tôi thử đổi số lượng synth.

**thu2, giảm còn 100 ảnh mô phỏng.** Giả thuyết là ít ảnh synth hơn sẽ giữ được AP50 vì ảnh synth khác xa ảnh thật. Lớp `car` tăng lên 64.8 nhưng `person` giảm xuống 47.3, thấp hơn cả `real_only`, nên AP50 chung giảm 1.9 điểm so với thu1. Tức là ảnh synth chủ yếu giúp lớp `person`. Tôi giữ mức 200 ảnh cho các lượt sau.

**thu3, augmentation đơn giản `fliplr`.** Giả thuyết là lật ngang hợp lý với cảnh đường (xe và người có thể ở cả hai bên) và sẽ giúp model khái quát hơn từ 30 ảnh thật. AP50 tăng 4.1 điểm so với thu1, cả hai lớp đều tăng (`car` +2.7, `person` +5.6), recall tăng từ 50.7 lên 52.1. Đây là thay đổi có ích nên tôi giữ `fliplr` cho các lượt sau. Trong `results/thu3_batch.jpg`, box vẫn bám đúng người và xe sau khi lật; xe buýt trong ảnh CARLA không có box, đúng quy tắc bỏ xe buýt.

**thu4, augmentation nâng cao: dán người.** Từ phân tích ở mục 2, model thiếu ví dụ người nhỏ trong bối cảnh ảnh thật. Tôi tạo một bản sao của 30 ảnh thật (`copies: 1`, `apply_to: "real"`) và dán tối đa 4 người cắt từ simulator vào mỗi ảnh. AP50 tăng lên 64.5 (+2.5 so với thu3), `person` tăng 4.9 điểm (58.9 → 63.8), recall đạt mức cao nhất 56.4 (`person` tìm được 17 trên 32, so với 11 của `real_only`). Đổi lại, precision giảm từ 81.1 xuống 79.0, vì số dự đoán `person` sai tăng lên 7. Trong `results/thu4_augmented.jpg`, ảnh đầu có hai người được dán đứng trên mặt đường với cỡ hợp lý, nhưng một người mặc đồ đỏ cam sặc sỡ, sắc nét hơn người thật và không có bóng đổ. Ảnh thứ hai gần như không thấy người dán, ảnh thứ ba chỉ có một người rất nhỏ cạnh vỉa hè. Như vậy số người thực sự xuất hiện có thể ít hơn 4, và một số người dán nhỏ đến mức khó nhận ra.

**thu5, thêm dán xe.** Giả thuyết là dán xe nhỏ sẽ tăng AP50 `car` như dán người đã tăng `person`. Kết quả ngược lại: `car` giảm 0.7 điểm (65.3 → 64.6), `person` cũng giảm 3.9 điểm (63.8 → 59.9), AP50 chung giảm 2.3. Trong `results/thu5_augmented.jpg` (ảnh thứ ba), xe dán vào có màu và độ tương phản khác hẳn xe thật đỗ trên đường. Ảnh thật vốn đã có nhiều xe, nên xe dán thêm có thể dạy model một kiểu xe "giả" thay vì giúp nhận xe nhỏ thật, đồng thời làm ảnh rối hơn quanh những người được dán. Trong `results/thu5_batch.jpg`, bản `r062_c1.jpg` vừa được lật ngang vừa có xe dán, và các box vẫn theo đúng vị trí mới. Batch này cũng cho thấy 6 trên 8 ảnh là ảnh synth, vì 200 ảnh synth áp đảo 60 ảnh thật (30 gốc và 30 bản sao). Tôi quyết định bỏ `paste_car` và giữ thu4.

Nếu còn thời gian, tôi sẽ thử giữ thu4 nhưng tăng `real` lên 2–3 để cân lại tỉ lệ thật/synth, và thử `style: "fda"` để kéo màu ảnh synth gần với ảnh thật.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật |  car | person | Recall | Precision | AP50 synth |
| ---------- | -------------- | ---: | ----: | -----: | --------: | ---: | -----: | -----: | --------: | ---------: |
| real_only  | 30+0+0         |  400 |   480 |     10 |      56.8 | 62.9 |   50.6 |   50.7 |      82.6 |       91.7 |
| synth_only | 0+448+0        |  400 |   480 |     10 |      34.0 | 38.4 |   29.6 |   25.0 |      83.3 |       95.5 |
| thu4       | 30+200+30      |  400 |   480 |     10 |      64.5 | 65.3 |   63.8 |   56.4 |      79.0 |      100.0 |
| thu5       | 30+200+30      |  400 |   480 |     10 |      62.2 | 64.6 |   59.9 |   53.6 |      79.8 |       99.8 |
| thu3       | 30+200+0       |  400 |   480 |     10 |      62.0 | 65.2 |   58.9 |   52.1 |      81.1 |       99.8 |
| thu1       | 30+200+0       |  400 |   480 |     10 |      57.9 | 62.5 |   53.3 |   50.7 |      82.6 |       99.8 |
| thu2       | 30+100+0       |  400 |   480 |     10 |      56.0 | 64.8 |   47.3 |   52.1 |      80.2 |      100.0 |

Cấu hình đã chọn: thu4

Tôi chọn `thu4` vì có AP50 cao nhất trên 24 ảnh thật: 64.5, hơn `real_only` (56.8) 7.7 điểm. Cấu hình gồm 30 ảnh thật, 200 ảnh mô phỏng, lật ngang, và 30 bản sao ảnh thật có dán người từ simulator. Mức cải thiện lớn nhất nằm ở lớp `person`: 50.6 → 63.8 (+13.2), còn `car` chỉ tăng 2.4 (62.9 → 65.3). Recall chung tăng từ 50.7 lên 56.4, precision giảm từ 82.6 xuống 79.0. Theo chuỗi thử nghiệm, phần đóng góp rõ nhất đến từ lật ngang (+4.1) và dán người (+2.5), còn trộn 200 ảnh synth riêng lẻ chỉ thêm 1.1 điểm.

Giới hạn quan trọng nhất: tôi chọn cấu hình sau năm lượt so trên cùng 24 ảnh `test_real`, nên con số 64.5 có thể lạc quan hơn kết quả thật trên ảnh mới. Tập này chỉ có 32 người, mỗi người tìm thêm hay sót đổi recall lớp `person` khoảng 3 điểm. Mỗi cấu hình cũng chỉ chạy một seed, nên các chênh lệch dưới khoảng 2–3 điểm, như `thu4` với `thu5` (2.3) hay `thu1` với `real_only` (1.1), chưa đủ để kết luận. Với bản lab trước khi cập nhật, cùng cấu hình `thu5` từng đạt 70.1 và đứng đầu. Như vậy thứ hạng các cấu hình thay đổi theo quy trình train, và kết luận ở đây chỉ đúng với bản lab hiện tại. Ngoài ra, mọi lượt có ảnh synth đều đạt 99.8–100.0 AP50 trên `test_synth`, nên chỉ số này đã bão hòa và không dùng để phân biệt các cấu hình được. Muốn kết luận chắc hơn, cần chạy lại `thu3`, `thu4` và `thu5` với vài seed và đánh giá trên một tập ảnh thật riêng chưa dùng để chọn cấu hình.
