# Đổi thuật toán hay bổ sung thông tin?

## Bảy thuật toán dùng cùng 38 biến

Trên cùng 60.000 dòng và ba fold, nhóm so sánh năng lực xếp hạng cùng sai số Brier. Brier là trung bình bình phương chênh lệch giữa điểm lớp dương và nhãn 0 hoặc 1. Giá trị thấp hơn cho thấy sai số bình phương nhỏ hơn. AP đánh giá thứ tự xếp hạng và có thể cao ngay cả khi điểm chưa được hiệu chỉnh tốt.

| Thuật toán | AP | ROC-AUC | Brier |
|---|---:|---:|---:|
| Logistic Regression | 0,3668 | 0,8468 | 0,0679 |
| HistGradientBoosting | 0,3635 | 0,8464 | 0,0679 |
| Random Forest | 0,3580 | 0,8387 | 0,0690 |
| Extra Trees | 0,3572 | 0,8394 | 0,0689 |
| AdaBoost | 0,3367 | 0,8317 | 0,1325 |
| Bernoulli Naive Bayes | 0,3315 | 0,8297 | 0,1592 |
| Decision Tree | 0,3068 | 0,8066 | 0,0717 |

Logistic và HistGradientBoosting cách nhau 0,0033 AP. Trong khi đó, cùng Logistic, chuyển từ tám lên 38 biến tăng 0,0988 AP. So sánh này áp dụng cho các cấu hình đã chạy. Chưa có bằng chứng rằng Logistic sẽ luôn dẫn đầu sau khi tối ưu từng thuật toán.

## E10 · Bỏ từng nhóm khỏi mô hình đầy đủ

![Mức giảm AP khi bỏ từng nhóm thông tin](../../outputs/research/charts/ablation.png)

Bỏ tám bệnh đi kèm làm AP giảm từ 0,3668 xuống 0,3276. Bỏ nhóm nhân khẩu học làm AP còn 0,3438. Ngược lại, khi đã có đủ những thông tin khác, bỏ riêng thể trạng, hành vi hoặc chức năng làm AP tăng dưới 0,001. Các chênh lệch nhỏ này có thể dao động theo mẫu.

Điều này giải thích vì sao thêm hạn chế chức năng vào tám câu hỏi ban đầu có ích, nhưng bỏ nhóm này khỏi 38 biến lại ít ảnh hưởng. Khả năng đi lại và sức khỏe tự đánh giá đã có liên hệ với nhau (Cramér’s V = 0,457 trên phần tìm kiếm). Giá trị bổ sung của một nhóm phụ thuộc vào những thông tin đã có. Xem [bảng liên hệ giữa các biến](../../outputs/research/search/redundancy.csv).
