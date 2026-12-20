# Phụ lục · Phân tầng và độ nhạy khi lọc thiếu

## Từ tỷ lệ thô đến so sánh cùng cơ cấu

Trong 308.077 dòng train, 24.388 dòng thiếu tình trạng hút thuốc. Có 283.689 dòng cho kiểm định bốn mức và 279.045 dòng có thêm tuổi và giới cho phân tích chuẩn hóa. Hai mức đang hút được gộp riêng cho câu hỏi đang hút so với đã bỏ. Phân tích này được xem trước, nên các phép thử trên cùng train có vai trò khám phá.

| Nhóm | Số dương / n | Từ 65 tuổi | Thô | Chuẩn hóa |
|---|---:|---:|---:|---:|
| Đang hút | 3.960 / 34.166 | 24,38% | 11,59% | 13,16% |
| Đã bỏ | 10.519 / 77.525 | 49,05% | 13,57% | 10,69% |
| Chưa từng hút | 11.053 / 167.354 | 33,20% | 6,60% | 7,30% |

Nhóm đã bỏ thuốc có tỷ trọng từ 65 tuổi gần gấp đôi nhóm đang hút. Để so sánh cùng cơ cấu, chia thành 26 tầng tuổi × giới và lấy tổng tỷ lệ trong từng tầng nhân với tỷ trọng chung của tầng. Chẳng hạn, nữ 18–24 tuổi có 8/367 ca ở nhóm đang hút và 5/417 ở nhóm đã bỏ. Cả hai tỷ lệ đều được nhân với 7.519/279.045. Ô nhỏ nhất có 316 người.

![So sánh theo tuổi](../../outputs/analysis/smoking.png)

Chênh lệch đang hút trừ đã bỏ chuyển từ −1,98 thành +2,47 điểm phần trăm (CI 95% từ +2,01 đến +2,93). Khoảng Wald dùng trọng số cố định, cộng phương sai nhị thức từng tầng nhân bình phương trọng số. Trong 12/13 nhóm tuổi, tỷ lệ đang hút cao hơn đã bỏ. Ở nhóm 80+, hai tỷ lệ lần lượt là 205/795 và 2.490/9.146. Đây là ví dụ đảo chiều khi gộp nhóm, có ngoại lệ theo tuổi. Người chưa từng hút có tỷ lệ thấp nhất trong cả hai phép tính.

Việc bỏ thuốc có thể diễn ra sau biến cố. Dữ liệu không xác định trình tự này, cường độ tích lũy hay thời gian từ khi bỏ thuốc. Vì thế, kết quả trên không ước lượng hiệu quả của việc cai thuốc.

## Độ nhạy khi chỉ giữ phản hồi đầy đủ

Trên train có tuổi, giới và tình trạng hút thuốc, yêu cầu đủ cả 40 trường làm mẫu giảm từ 279.045 xuống 172.045. Tỷ lệ bị loại ở nhóm đang hút là 38,86%, đã bỏ 38,30%, chưa hút 38,26%. Tỷ trọng từ 65 tuổi ở nhóm đã bỏ giảm từ 49,05% xuống 48,61%. Cùng trọng số chuẩn của mẫu rộng, chênh lệch đang hút trừ đã bỏ vẫn dương.

| Mẫu | Số dương | OR theo tuổi và giới (CI 95%) | Chênh chuẩn hóa, điểm % (CI 95%) |
|---|---:|---:|---:|
| Đủ biến cần xét | 25.532 | 1,405 (1,347–1,465) | +2,47 (+2,01 đến +2,93) |
| Đủ 40 trường | 15.115 | 1,393 (1,319–1,471) | +2,17 (+1,60 đến +2,75) |

Hai phân tích có mẫu lồng nhau. Hướng liên hệ bền với cách lọc này, nhưng chưa loại trừ sai lệch chọn mẫu. Độ nhạy của mô hình trên validation được trình bày riêng ở phần học máy.

