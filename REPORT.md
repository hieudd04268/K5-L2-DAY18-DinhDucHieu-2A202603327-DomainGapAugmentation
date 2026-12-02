# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603327
Link fork GitHub: https://github.com/hieudd04268/K5-L2-DAY18-DinhDucHieu-2A202603327-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (local), GPU NVIDIA GeForce RTX 3050 Ti Laptop 4 GB, Ultralytics 8.4.220, torch 2.10.0+cu128

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 96 | 22 | 116 | 1 | 1 | 26 |
| real_train (30 ảnh) | 136 | 14 | 140 | 3 | 7 | 34 |

Phần lớn box gán sẵn của YOLO26x là đúng (giữ nguyên 116/144 box ở test và 140/184 box ở train), nhưng số box phải xóa khá lớn. Lỗi phổ biến nhất là model gán nắp capô xe mình ở mép dưới ảnh (dải box rộng khoảng 260×30 pixel, y từ 268 đến 300) thành `car`. Tôi xóa khoảng 28 box loại này ở tập train, ví dụ `r047.jpg`, `r050.jpg`, `r058.jpg`, `r062.jpg`, và 2 box ở tập test (`r019.jpg`, `r030.jpg`). Nếu giữ các box này, model sẽ học rằng phần đầu xe luôn là một chiếc ô tô và cho ra dự đoán sai ở mọi ảnh.

Các lỗi khác: model gán người đang đạp xe thành `person` (`r031.jpg`, hai người cạnh xe đạp ở `r011.jpg`), gán tấm biển xanh bên đường thành `car` (`r031.jpg`), bỏ sót người đi bộ nhỏ hoặc đứng khuất ở góc ảnh (`r058.jpg` phải thêm 2 người, `r021.jpg` thêm 1 người) và vẽ box xe lệch khi các xe che nhau (`r075.jpg` phải nới box xe ở giữa và thêm một xe bị che). Tôi cũng xóa các box xe ở rất xa nhỏ hơn ngưỡng, ví dụ box 19×9 pixel ở `r019.jpg`.

Trường hợp khó quyết định là chiếc xe ở xa trong `r034.jpg` với box 19×9 pixel: chiều ngang vượt 12 pixel nhưng chiều cao thì không, nên không rõ có thuộc nhóm "nhỏ hơn khoảng 12×12" hay không. Tôi chọn xóa vì ở độ phân giải 480×300 vật này gần như chỉ là vài điểm ảnh, khó nhận ra kể cả bằng mắt. Dãy xe đậu sát và che nhau ở `r028.jpg` cũng khó vẽ box sát phần nhìn thấy của từng xe.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.5 | 65.0 | 30.1 | 91.8 |
| synth_only | 33.0 | 43.0 | 22.9 | 95.7 |

Model chỉ học từ 448 ảnh mô phỏng đạt AP50 95.7 trên 24 ảnh mô phỏng nhưng chỉ 33.0 trên 24 ảnh thật, tức domain gap là 62.7 điểm. Kết quả này thấp hơn `real_only` 14.5 điểm, dù `real_only` chỉ dùng 30 ảnh thật. Recall của `synth_only` trên ảnh thật chỉ 28.8 trong khi precision vẫn 77.3: khi model phát hiện thì thường đúng, nhưng bỏ sót rất nhiều vật thể.

Trong `results/synth_only_misses.jpg`, ở `r028.jpg` model bỏ sót cả dãy xe đậu sát nhau bên trái và chiếc bán tải trắng lớn ở gần camera. Ở `r020.jpg` model bỏ sót hầu hết các xe nhỏ ở xa hai bên đường và chỉ tìm được hai xe ở giữa. Khác biệt chính giữa hai nguồn ảnh là mật độ và kích thước vật thể: ảnh thật có rất nhiều xe nhỏ, đậu san sát và che nhau, còn mỗi ảnh mô phỏng chỉ có 0–4 xe và gần như luôn có đúng 1 người, thường đứng rõ ở giữa khung hình. Ngoài ra, một nửa ảnh mô phỏng là cảnh đêm và một nửa có mưa, trong khi 24 ảnh thật đều là ảnh ban ngày trời khô, với màu sắc, bóng đổ và độ nhiễu của camera thật khác hẳn ảnh render từ CARLA.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

| Lượt | Đổi so với lượt trước | Synth (lọc) | Augmentation | AP50 thật | car | person |
|---|---|---|---|---:|---:|---:|
| thu1 | real_only + 200 synth | 200 (không lọc) | — | 50.4 | 71.0 | 29.7 |
| thu2 | thu1, synth 200 → 100 | 100 (không lọc) | — | 55.3 | 71.8 | 38.8 |
| thu3 | thu2 + lật ngang | 100 (không lọc) | `fliplr: 0.5` (đơn giản) | 55.6 | 73.0 | 38.3 |
| thu4 | thu2, chỉ lấy synth ban ngày | 100 (`night: 0`) | — | 50.4 | 73.5 | 27.2 |
| thu5 | thu3 + dán vật thể | 100 (không lọc) | `fliplr` + offline `copies: 2`, `apply_to: real`, `paste_car: 4`, `paste_person: 2` (nâng cao) | 55.2 | 70.7 | 39.7 |
| thu6 | thu3 + mosaic | 100 (không lọc) | `fliplr: 0.5`, `mosaic: 1.0` (nâng cao) | 63.0 | 73.3 | 52.7 |
| thu7 | thu6, iterations 400 → 800 | 100 (không lọc) | `fliplr`, `mosaic` | 61.9 | 75.8 | 48.0 |
| thu8 | thu6, synth 100 → 200 | 200 (không lọc) | `fliplr`, `mosaic` | 54.6 | 70.1 | 39.1 |
| real_only_s1 | real_only, seed 1 | 0 | — | 49.9 | 68.4 | 31.4 |
| thu6_s1 | thu6, seed 1 | 100 (không lọc) | `fliplr`, `mosaic` | 56.4 | 71.7 | 41.1 |

Ảnh để soát: `results/thu5_augmented.jpg`, `results/thu6_batch.jpg`, `results/<tên>_misses.jpg`.

Tất cả các lượt dùng seed 0, `imgsz` 480, `freeze` 10 và giữ 30 ảnh thật đã rà với `real: 1`. Ảnh mô phỏng được lấy ngẫu nhiên theo seed, chỉ có `thu4` là lọc theo điều kiện. Mỗi lượt chỉ đổi một yếu tố so với lượt trước.

**thu1 (thật + 200 synth).** Giả thuyết: thêm ảnh mô phỏng giúp model gặp nhiều xe và người hơn nên AP50 thật tăng. Kết quả 50.4, chỉ hơn `real_only` 2.9 điểm: AP50 car tăng từ 65.0 lên 71.0 nhưng person giảm nhẹ (29.7). Tôi đoán 200 ảnh mô phỏng lấn át 30 ảnh thật, nên lượt sau giảm số ảnh mô phỏng.

**thu2 (thật + 100 synth).** Giả thuyết: giảm synth xuống 100 để ảnh thật chiếm tỉ lệ lớn hơn. Kết quả 55.3, cao hơn `thu1` 4.9 điểm, chủ yếu nhờ person tăng từ 29.7 lên 38.8. Vì vậy tôi giữ 100 ảnh mô phỏng làm nền cho các lượt sau.

**thu3 (thu2 + `fliplr: 0.5`, augmentation đơn giản).** Giả thuyết: lật ngang nhân đôi góc nhìn của ảnh thật mà không làm sai box. Kết quả 55.6, gần như không đổi so với `thu2` (+0.3, nằm trong mức dao động). Trong `results/thu3_batch.jpg` thấy rõ ảnh đã bị lật (chữ "CARLA" trên xe buýt bị ngược ở `s-04-0029`, `s-01-0056`) mà box người và xe vẫn ôm đúng vật. Tôi vẫn giữ `fliplr` vì nó không gây hại và hợp lý về mặt dữ liệu: đường thật có xe ở cả hai bên.

**thu4 (thu2, lọc `night: 0`).** Giả thuyết: ảnh test thật đều là ban ngày, nên chỉ lấy synth ban ngày sẽ giảm domain gap. Kết quả ngược lại: 50.4, thấp hơn `thu2` 4.9 điểm. AP50 car tăng nhẹ lên 73.5 nhưng person giảm mạnh xuống 27.2. Có thể ảnh đêm và mưa vẫn đóng vai trò biến đổi màu và độ sáng có ích cho lớp person. Tôi bỏ cách lọc này.

**thu5 (thu3 + dán vật thể, augmentation nâng cao).** Giả thuyết: model bỏ sót vật nhỏ, nên dán thêm xe và người nhỏ cắt từ simulator vào ảnh thật train (`copies: 2`, `apply_to: real`, `paste_car: 4`, `paste_person: 2`, thêm 60 ảnh) sẽ tăng recall. Kết quả 55.2, không hơn `thu3`. Trong `results/thu5_augmented.jpg` các vật dán vào nằm đúng vị trí và có box, nhưng màu và ánh sáng lệch hẳn so với nền (người màu cam sáng, xe tối và sắc nét hơn cảnh xung quanh). Model có thể học dấu hiệu "vật dán" thay vì hình dạng thật, nên tôi không giữ cách này.

**thu6 (thu3 + `mosaic: 1.0`, augmentation nâng cao).** Giả thuyết: mosaic ghép 4 ảnh làm vật thể xuất hiện ở nhiều tỉ lệ và vị trí, nhất là nhỏ hơn, gần với ảnh thật. Kết quả 63.0, cao nhất, hơn `thu3` 7.4 điểm và chủ yếu nhờ person tăng từ 38.3 lên 52.7. Trong `results/thu6_batch.jpg` box vẫn đúng sau khi ghép, mảnh ảnh thật và mô phỏng nằm chung một khung, vật thể bị thu nhỏ và cắt ở mép. Ảnh này cũng cho thấy nhiều ảnh mô phỏng gần như trùng nhau (cùng một cảnh xe buýt ở nhiều góc), nên lọc trùng là hướng nên thử tiếp.

**thu7 (thu6, `iterations` 800).** Giả thuyết: mosaic làm dữ liệu khó hơn nên cần train lâu hơn. Kết quả 61.9, ngang `thu6`: car tăng lên 75.8 nhưng person giảm còn 48.0. Train lâu gấp đôi không đáng, nên tôi giữ 400 bước.

**thu8 (thu6, synth 200).** Giả thuyết: khi đã có mosaic, nhiều ảnh mô phỏng hơn có thể có ích. Kết quả 54.6, thấp hơn `thu6` 8.4 điểm. Điều này lặp lại kết luận của `thu1`/`thu2`: với 30 ảnh thật, 100 ảnh mô phỏng tốt hơn 200.

**Kiểm tra seed.** Tôi chạy lại `real_only` và `thu6` với `--seed 1` dưới tên mới. `real_only_s1` đạt 49.9 (+2.4 so với seed 0) và `thu6_s1` đạt 56.4 (−6.6). `thu6` vẫn hơn baseline ở cả hai seed, nhưng mức chênh dao động từ +6.5 đến +15.5 điểm.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.5 | 65.0 | 30.1 | 55.1 | 68.4 | 91.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.0 | 43.0 | 22.9 | 28.8 | 77.3 | 95.7 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 63.0 | 73.3 | 52.7 | 63.6 | 68.2 | 99.8 |
| thu7 | 30+100+0 | 800 | 480 | 10 | 61.9 | 75.8 | 48.0 | 66.9 | 73.1 | 99.8 |
| thu6_s1 | 30+100+0 | 400 | 480 | 10 | 56.4 | 71.7 | 41.1 | 61.9 | 62.4 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.6 | 73.0 | 38.3 | 62.7 | 75.5 | 99.6 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.3 | 71.8 | 38.8 | 59.3 | 71.4 | 99.7 |
| thu5 | 30+100+60 | 400 | 480 | 10 | 55.2 | 70.7 | 39.7 | 58.5 | 67.0 | 99.8 |
| thu8 | 30+200+0 | 400 | 480 | 10 | 54.6 | 70.1 | 39.1 | 56.8 | 72.0 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.4 | 71.0 | 29.7 | 56.8 | 77.0 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 50.4 | 73.5 | 27.2 | 55.9 | 68.8 | 98.1 |
| real_only_s1 | 30+0+0 | 400 | 480 | 10 | 49.9 | 68.4 | 31.4 | 55.9 | 72.5 | 72.0 |

Cấu hình đã chọn: `thu6` · chênh lệch AP50 so với `real_only`: +15.5 (seed 0: 63.0 − 47.5); +6.5 khi chạy lại seed 1 (56.4 − 49.9).

Tôi chọn `thu6`: 30 ảnh thật cộng 100 ảnh mô phỏng ngẫu nhiên, `fliplr: 0.5`, `mosaic: 1.0`, 400 bước, `imgsz` 480, `freeze` 10. Cấu hình này đạt AP50 63.0 trên 24 ảnh thật, cao hơn `real_only` 15.5 điểm, với AP50 person tăng từ 30.1 lên 52.7 và car từ 65.0 lên 73.3. Hai yếu tố có ích nhất là dùng lượng ảnh mô phỏng vừa phải (100 tốt hơn 200 ở cả lượt có và không có mosaic) và augmentation ghép ảnh mosaic. Lật ngang, lọc ảnh ban ngày, dán vật thể và train lâu hơn không cải thiện rõ ràng, thậm chí lọc ban ngày còn làm giảm AP50 person.

Giới hạn lớn nhất của bằng chứng là tôi dùng cùng 24 ảnh thật để so sánh và chọn trong hơn 10 lượt. Tập này nhỏ (96 car, 22 person), nên chỉ một vài người được phát hiện hay bỏ sót đã làm AP50 person đổi nhiều điểm. Khi chạy lại `thu6` với seed 1, AP50 giảm từ 63.0 xuống 56.4 và mức chênh so với `real_only` chỉ còn +6.5. Như vậy con số +15.5 có phần may mắn, và việc chọn lượt cao nhất trên cùng tập để so sánh dễ đánh giá quá cao kết quả trên tập chấm riêng. Các chênh lệch dưới khoảng 5 điểm (ví dụ `thu2`, `thu3`, `thu5`) nên coi là ngang nhau. Để kết luận chắc hơn cần chạy nhiều seed cho mỗi cấu hình và có một tập ảnh thật riêng chưa từng dùng để chọn cấu hình.
