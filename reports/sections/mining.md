# Tổ hợp đặc điểm và nhóm hồ sơ

## Luật nào cho biết nhiều hơn một điều kiện riêng?

Mỗi phản hồi train là một giao dịch. Tuổi được chia 18–44, 45–64, ≥65, BMI theo bốn khoảng ở phần thống kê. Giữ bốn mức hút, hai mức vận động và bốn mức đái tháo đường. Bỏ mục bị thiếu, giữ giao dịch trong mẫu số. Chỉ dòng dương mới mang mục đích heart_history=1. Hai câu hỏi thành phần không tham gia. Mỗi luật báo cáo có một hoặc hai điều kiện và một kết luận là tiền sử dương.

Với N giao dịch, a thỏa điều kiện, y dương và b thỏa cả hai, support = b/N, confidence = b/a và lift = confidence/(y/N). Support tối thiểu 0,5% đòi hỏi ít nhất 1.541 ca cùng thỏa trên train. Apriori mở rộng tập ứng viên theo độ dài, FP-Growth nén các tiền tố và khai phá cây điều kiện. Cùng ma trận Boolean và tối đa ba mục, cả hai trả về 354 tập phổ biến có số đếm trùng khớp và 39 luật có lift > 1.

Chuẩn bị giao dịch mất 3,02 giây. Một lượt đo với mlxtend 0.23.4 cho Apriori 1,15 giây và FP-Growth 351,56 giây. Trong phiên bản này, bước tổng hợp support của FP-Growth duyệt các dòng để xử lý dữ liệu khuyết kể cả khi ma trận đã mã hóa. Thời gian gồm chi phí cài đặt thư viện, chỉ có một lần đo, không đủ để kết luận thuật toán nào luôn nhanh hơn.

## Kiểm tra luật trên 66.017 dòng validation

Chọn năm luật đôi có mức tăng Δ lớn nhất trên train so với điều kiện đơn mạnh hơn. Nếu hòa, ưu tiên nhiều ca, sau đó theo tên. Thêm luật đơn có confidence cao nhất làm mốc. Không đổi danh sách sau khi đếm lại.

| Điều kiện | Train | Ca / thỏa trên validation | Validation | Lift | Δ điểm % |
|---|---:|---:|---:|---:|---:|
| Không vận động + đã bỏ hút | 19,62% | 875 / 4.379 | 19,98% | 2,21 | +5,53 |
| ≥65 + đái tháo đường | 27,18% | 1.387 / 5.123 | 27,07% | 3,00 | +5,08 |
| ≥65 + không vận động | 22,46% | 1.554 / 6.769 | 22,96% | 2,54 | +5,51 |
| Đái tháo đường + đã bỏ hút | 27,00% | 822 / 2.956 | 27,81% | 3,08 | +5,81 |
| ≥65 + đã bỏ hút | 21,00% | 1.775 / 8.218 | 21,60% | 2,39 | +4,15 |
| Đái tháo đường | 21,81% | 2.001 / 9.096 | 22,00% | 2,44 | — |

Hai cột phần trăm train và validation là confidence. Ví dụ, luật ≥65 và đái tháo đường có support 1.387/66.017 = 2,10%, confidence 27,07% (Wilson 95% 25,87–28,31%) và lift 27,07% / 9,03% ≈ 3. So với riêng tuổi ≥65 (17,45%), mức tăng là 9,62 điểm phần trăm. So với riêng đái tháo đường, mức tăng còn 5,08 điểm.

Cả năm luật đôi giữ Δ dương. Luật đái tháo đường và đã bỏ hút có confidence cao nhất trong năm luật trên validation, nhưng chỉ bao phủ 822 ca. Luật ≥65 và đã bỏ hút bao phủ 1.775 ca dù confidence thấp hơn. Các nhóm có thể chồng lấn, không cộng số ca giữa luật. Đây là đồng xuất hiện trong mẫu, chưa chứng minh tương tác sinh học. Bảng rules.csv chứa CI, số đếm và chỉ số cả hai tập.

![Mức tăng của năm luật](../../outputs/mining/rules.png)

## Chọn số cụm trước khi nhìn nhãn

MiniBatchKMeans dùng BMI, giờ ngủ, thứ bậc tuổi 0–12, tình trạng hút và vận động. Điền trung vị train và chuẩn hóa ba biến số, mã hóa one-hot hai biến còn lại với mức thiếu riêng. Khoảng cách giữa hai mức tuổi liên tiếp được coi bằng nhau dù nhóm biên có độ rộng khác. Trên 5.000 cặp ngẫu nhiên, tỷ trọng khoảng cách bình phương của BMI, ngủ, tuổi, hút, vận động là 24,3%, 25,9%, 25,3%, 15,4% và 9,2%. Ba biến số chiếm phần lớn khoảng cách.

Chạy với batch 2.048, 10 lần khởi tạo, seed 21, 42, 84. Silhouette đo độ tách trên cùng 3.000 dòng. ARI trung bình ba cặp seed đo mức nhất quán sau khi loại ảnh hưởng trùng ngẫu nhiên, không cần đồng nhất tên cụm.

| k | Silhouette TB | ARI TB | Cụm nhỏ nhất qua các seed |
|---|---:|---:|---:|
| 2 | 0,197 | 0,704 | 42,00% |
| 3 | 0,191 | 0,506 | 15,94% |
| 4 | 0,187 | 0,556 | 13,53% |
| 5 | 0,184 | 0,644 | 11,23% |
| 6 | 0,172 | 0,449 | 9,20% |

Chỉ k = 2 đạt đồng thời tỷ trọng tối thiểu 3% và ARI ≥0,70. Khóa tâm seed 42 trước khi ghép nhãn, dùng lại tâm này cho validation. Silhouette thấp và ARI sát ngưỡng cho thấy cách chia chỉ phù hợp mô tả, chưa đủ để coi là hai kiểu bệnh tách biệt.

## Đảo thứ tự khi xét trong cùng khoảng tuổi

| Đặc điểm train | Cụm 1 · trẻ hơn, ngủ ngắn | Cụm 2 · lớn tuổi, ngủ dài hơn |
|---|---:|---:|
| Số phản hồi | 144.289 | 163.788 |
| Tuổi thường gặp | 35–39 | 65–69 |
| BMI trung vị | 28,37 | 26,63 |
| Giờ ngủ trung vị | 6 | 8 |
| Đang hút / có thông tin | 14,62% | 10,03% |
| Có tiền sử | 6.785 (4,70%) | 21.041 (12,85%) |
| Có tiền sử trong nhóm ≥65 | 1.655 / 7.642 (21,66%) | 17.242 / 102.063 (16,89%) |

![Chân dung cụm](../../outputs/mining/clusters.png)

Trên validation, tỷ lệ chung là 4,72% và 12,87%. Trong nhóm từ 65 tuổi, cụm 1 lại cao hơn với 382/1.615 (23,65%) so với 3.686/21.698 (16,99%). Cụm 1 có rất ít người cao tuổi nên tỷ lệ gộp thấp. Khoảng tuổi rộng còn khác biệt bên trong, và tuổi đã tham gia tạo cụm. Không dùng kết quả này để gán mức nguy hiểm cho từng cá nhân. Các mẫu số đặc điểm bằng n cụm trừ số thiếu từng cột trong clusters.csv.

## Vì sao thứ tự thay đổi?

Trong train, tỷ trọng người từ 65 tuổi tính trên toàn cụm là 7.642/144.289 (5,30%) ở cụm 1 và 102.063/163.788 (62,31%) ở cụm 2. Như vậy khi so tỷ lệ chung, nhóm tuổi có tỷ lệ tiền sử cao nhận trọng số lớn hơn nhiều ở cụm 2. Khi chỉ xét nhóm từ 65 tuổi, khác biệt về cơ cấu này giảm, làm lộ ra thứ tự khác giữa hai cụm.

Hai bước kiểm tra bổ sung cho nhau. Đối chiếu trên validation cho biết thứ tự đảo chiều có lặp lại hay không. Đổi thuật toán ở phần tiếp theo cho biết các hồ sơ có còn được xếp gần nhau khi thay cách phân nhóm hay không. Phần mở rộng còn thay đổi bộ biến và mẫu, do đó chỉ so sánh thuật toán trong cùng thiết kế.
