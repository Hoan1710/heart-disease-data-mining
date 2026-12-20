# Kết quả có giữ khi dùng toàn bộ train?

## Lặp lại đối chứng trên 308.077 phản hồi

Nhóm giữ ba fold phân tầng, cùng quy tắc chia khoảng và cùng C của bước chọn L1. Mỗi dòng chỉ nhận điểm từ mô hình không học trên dòng đó. Cột AP gộp được tính trên toàn bộ dự đoán ngoài fold. Mẫu 60.000 ở trên nằm trong tập này nên hai lần chạy có chung quan sát.

| Đầu vào Logistic | AP fold 1 | AP fold 2 | AP fold 3 | AP gộp | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Chỉ cờ thiếu | 0,1154 | 0,1156 | 0,1132 | 0,1167 | 0,5646 |
| E2 · Tám biến | 0,2713 | 0,2632 | 0,2637 | 0,2659 | 0,7986 |
| E3 · Đủ 38 biến | 0,3760 | 0,3726 | 0,3689 | 0,3724 | 0,8498 |
| E6 · L1 chọn 28–29 biến | 0,3752 | 0,3717 | 0,3694 | 0,3720 | 0,8497 |
| E3 · Điền mức phổ biến | 0,3726 | 0,3687 | 0,3654 | 0,3688 | 0,8477 |

Khi mở rộng từ 8 lên 38 biến, AP tăng trong cả ba fold. Chênh lệch gộp là 0,1065, tương đương khoảng 40% so với mốc tám biến. Đây là mức tăng tương đối của AP, không phải phần trăm người được phân loại đúng.

Ở mẫu nhỏ hơn, L1 dẫn trước bộ đầy đủ 0,0029 AP. Trên toàn train, bộ đầy đủ nhỉnh hơn 0,0004 và L1 vẫn cao hơn ở fold thứ ba. L1 giữ 28, 29 và 28 biến, so với 18–23 biến trước đó. Cùng tham số phạt không bảo đảm cùng độ thưa khi số quan sát thay đổi. Dữ liệu hiện tại chưa đủ để khẳng định một trong hai phương án vượt trội.

## Câu bỏ trống cũng mang thông tin

Trong 708 người thiếu câu trả lời về đột quỵ, có 205 người báo tiền sử bệnh tim (28,95%). Trong 307.369 người có trả lời, có 27.621 ca (8,99%). Chênh lệch gần 20 điểm phần trăm rất lớn nhưng nhóm thiếu chỉ chiếm 0,23% train. Không thể suy ra rằng những người bỏ trống đều từng bị đột quỵ.

Khi toàn bộ đầu vào chỉ còn các cờ thiếu, AP đạt 0,1167, cao hơn mốc tỷ lệ dương khoảng 0,0903. Trên bộ 38 biến, việc thay mức thiếu bằng mức phổ biến nhất học trong mỗi fold làm AP giảm khoảng 0,0036. Một phần tín hiệu có thể đến từ cách tổ chức khảo sát, khả năng trả lời hoặc cách chọn những dòng xác định được nhãn. Chưa đủ thông tin để xác định cơ chế thiếu.

## Phạm vi sử dụng

Mô hình mở rộng có thể tận dụng câu trả lời về bệnh đi kèm, chụp CT hoặc tình trạng sức khỏe sau biến cố. Nhóm giữ mô hình tám biến cho ứng dụng và giữ nguyên đánh giá test trước đó. Không so trực tiếp AP ngoài fold 0,3724 với AP test 0,2681 để kết luận mô hình mới đã thắng trên dữ liệu chưa thấy.

Nguồn gồm [đối chứng toàn train](../../outputs/research/scale/metrics.csv), [các biến được chọn](../../outputs/research/scale/selected.csv) và [mẫu thiếu](../../outputs/research/search/missing.csv).
