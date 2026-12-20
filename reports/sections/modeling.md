# Sáu thông tin bổ sung giúp phân loại đến đâu?

## Thiết kế đối chứng

Tám đầu vào gồm nhóm tuổi, giới, BMI, hút thuốc, vận động, giờ ngủ, đái tháo đường và uống rượu bia. Chọn trước để có thể nhập ngắn gọn. Loại ID, cờ đầy đủ, tập chia, nhãn và hai cột tạo nhãn. Trung vị cho hai biến số, chuẩn hóa, mức thiếu riêng và one-hot cho danh mục được fit trong từng fold. Cấu hình có trọng số balanced tăng trọng số lớp ít gặp trong lúc học. Không thay tỷ lệ lớp khi đánh giá.

Trên mẫu phân tầng 60.000 dòng train, dùng chung ba fold xáo trộn seed 42. Logistic thử C bằng 0,1 và 1. Rừng 200 cây thử độ sâu 8 và 16, lá tối thiểu 5 và 30. Mỗi cấu hình thử với và không có trọng số. Chọn AP trung bình cao nhất từng họ và loại trọng số, hòa thì ưu tiên C nhỏ, rừng nông và lá lớn. Fit lại trên 308.077 dòng. AP là tổng precision theo phần tăng recall khi quét ngưỡng, có mốc điểm hằng bằng tỷ lệ dương.

| Mô hình | AP validation | ROC-AUC | Recall tại 0,5 |
|---|---:|---:|---:|
| Điểm hằng theo train | 0,0903 | 0,5000 | 0% |
| Logistic tuổi và giới | 0,2140 | 0,7613 | 0% |
| Logistic 8 biến, C = 1 | 0,2657 | 0,7982 | 1,74% |
| Logistic 8 biến, C = 0,1 | 0,2657 | 0,7982 | 1,74% |
| Logistic cân bằng | 0,2651 | 0,7984 | 77,14% |
| Rừng mặc định trọng số | 0,2675 | 0,8000 | 0% |
| Rừng cân bằng | 0,2669 | 0,8002 | 76,66% |

Cùng Logistic và C = 1, thêm sáu biến làm AP tăng 0,0517. Đổi từ Logistic đã chọn sang rừng chỉ tăng 0,0018. Với rừng không trọng số, AP CV trung bình 0,2606, độ lệch chuẩn 0,0099. Cấu hình thắng validation có độ sâu 16 và lá tối thiểu 30. Chênh lệch nhỏ chưa chứng minh ưu thế ổn định của rừng. Trọng số làm thay đổi mạnh số dự đoán dương tại 0,5 dù AP thay đổi ít.

## Tách bài toán xếp hạng và quyết định

Tại 0,5, rừng được chọn không dự đoán dương trên validation, vì vậy precision không xác định. Chọn ngưỡng tối đa F2 = 5TP / (5TP + 4FN + FP) trên validation, ưu tiên recall rồi ngưỡng cao hơn nếu hòa. Với điểm ≥0,08949624743313683, mô hình nhận diện 4.764 ca, bỏ sót 1.199 và báo dương sai 20.171. Recall 79,89%, precision 19,11%, F2 0,4882. Ngưỡng thấp phản ánh ưu tiên giảm bỏ sót trong thí nghiệm.

Cùng pipeline và ngưỡng trên 37.108 dòng validation đủ 40 trường (3.248 dương), AP đạt 0,2651 thay vì 0,2675, tỷ lệ nền 8,75% thay vì 9,03%. Recall tăng lên 81,22% trong khi precision giảm còn 18,56%. Hai mẫu lồng nhau và có thành phần khác nhau. Không thể kết luận việc loại thiếu làm mô hình tốt hơn.

## Đánh giá test một lần sau khóa

Trên 66.017 dòng test, AP là 0,2681, ROC-AUC 0,7981, F1 0,3051 và F2 0,4841. Trong 25.121 dự đoán dương có 4.741 ca đúng, precision 18,87%. Trong 5.962 ca dương, mô hình nhận diện 79,52%. Có 39.675 âm đúng, 20.380 dương sai và 1.221 âm sai. Mỗi ca nhận diện đúng đi kèm khoảng 4,3 báo dương sai.

![Đường PR và ma trận nhầm lẫn](../../outputs/modeling/test.png)

| Phân nhóm | n | Ca dương | Nhận diện | Bỏ sót | Dương sai | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 18–44 | 19.848 | 292 | 53 | 239 | 607 | 18,15% |
| 45–64 | 21.051 | 1.450 | 854 | 596 | 4.862 | 58,90% |
| ≥65 | 23.768 | 4.124 | 3.796 | 328 | 14.695 | 92,05% |
| Thiếu tuổi | 1.350 | 96 | 38 | 58 | 216 | 39,58% |
| Nữ | 35.035 | 2.484 | 1.768 | 716 | 9.355 | 71,18% |
| Nam | 30.982 | 3.478 | 2.973 | 505 | 11.025 | 85,48% |

Người từ 65 tuổi chiếm 69,2% ca dương nên kết quả chung phản ánh nhiều nhất nhóm này. Ở người trẻ, 239/292 ca bị bỏ sót. Ngược lại, nhóm ≥65 có 14.695 dương sai trên 19.644 người âm. Chênh lệch cho thấy hạn chế khi áp dụng một ngưỡng cho mọi hồ sơ. Giữ nguyên ngưỡng đã khóa. Nghiên cứu tiếp theo cần kiểm định trên mẫu khác và đánh giá hiệu chỉnh điểm trước khi cân nhắc ứng dụng.

![Recall theo tuổi](../../outputs/modeling/recall.png)


## Đối chứng sau khám phá · thông tin nào bổ sung cho tám đầu vào?

![So sánh nhóm biến](../../outputs/analysis/blocks.png)

Giữ Logistic với C = 1 và ba fold phân tầng giống nhau trên toàn bộ train. Mỗi dòng được chấm bởi mô hình không học trên dòng đó. Tính AP trên 308.077 điểm ngoài fold ghép lại. Bộ tám biến đạt 0,2622. Thêm riêng mất răng đạt 0,2697, sáu hạn chế chức năng đạt 0,2890, sức khỏe tự đánh giá đạt 0,3156. Bảy bệnh khác ngoài đái tháo đường đạt 0,3335. Ghép cả bốn nhóm thành 23 biến đạt 0,3601.

Mất răng có liên hệ thô khá cao nhưng chỉ tăng AP khoảng 0,0075 khi đã có tám biến. Một phần thông tin có thể trùng với tuổi hoặc các biến khác. Bảy bệnh đi kèm tăng AP 0,0714, song số trường thêm khác nhau nên không coi đây là so sánh hiệu quả trên từng câu hỏi.

Các nhóm biến được chọn sau khi xem train. Điểm ngoài fold vẫn có thể lạc quan do bước chọn nhóm, và một số thông tin phản ánh tình trạng sau biến cố. Đây là thí nghiệm khám phá khả năng nhận diện tiền sử. Không dùng các điểm này để thay đổi mô hình đã khóa hoặc so trực tiếp với điểm test. Cần dữ liệu độc lập để kiểm tra khả năng khái quát.
