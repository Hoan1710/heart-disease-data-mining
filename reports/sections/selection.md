# Có cần dùng cả 38 thuộc tính?

## So sánh trên 60.000 dòng train

Nhóm dùng 60.000 phản hồi, trong đó 5.419 người có tiền sử, chia ba phần phân tầng với seed 42. Mỗi lần mô hình học trên hai phần và chấm điểm phần còn lại. Ghép các điểm ngoài fold (OOF) rồi tính AP và ROC-AUC. Các cấu hình dùng cùng dòng và cùng cách chia. Toàn bộ bước chọn biến học trong phần huấn luyện của từng fold.

Để so sánh các bộ biến trên cùng thang đo, nhóm chia biến số theo các khoảng cố định rồi mã hóa one-hot, giữ mức riêng cho thiếu. Cách này khác thí nghiệm 23 biến ở chương trước vốn giữ BMI và giờ ngủ dạng số. Do đó, mốc tám biến cũng thay đổi. E1 đến E10 đều dùng hồi quy Logistic sau bước chọn biến.

| Mã | Cấu hình | Số đầu vào | AP | ROC-AUC |
|---|---|---:|---:|---:|
| E0 | Điểm hằng theo phần học | 0 | 0,0903 | 0,4999 |
| E1 | Tuổi và giới | 2 | 0,2120 | 0,7570 |
| E2 | Tám câu hỏi của ứng dụng | 8 | 0,2680 | 0,7994 |
| E3 | Toàn bộ biến ngoài hai cột tạo nhãn | 38 | 0,3668 | 0,8468 |
| E4 | Nhân khẩu học, hành vi và BMI | 11 | 0,2527 | 0,7893 |
| E5 | Thông tin tương hỗ (MI) | 15 | 0,3559 | 0,8406 |
| E6 | Chọn bằng L1 rồi khớp lại | 18–23 | 0,3697 | 0,8479 |
| E7 | Loại biến đệ quy có kiểm chứng chéo | 22–30 | 0,3667 | 0,8466 |
| E8 | Chọn theo SHAP tuyến tính | 15 | 0,3332 | 0,8387 |
| E9 | Đủ 38 và bốn tổ hợp bổ sung | 42 | 0,3655 | 0,8465 |

## Vì sao ít biến hơn vẫn có thể xếp hạng tốt?

L1 với C = 0,01 loại một biến khi mọi hệ số của biến đó đều bằng 0. Ba lần chọn giữ 18, 23 và 21 biến. E7 lần lượt xét 38, 30, 22, 14 và 8 biến. Mỗi vòng loại nhóm có tổng trị tuyệt đối hệ số nhỏ, dùng ba fold bên trong để chọn số biến. E5 xếp hạng theo thông tin riêng của từng biến với nhãn. E8 cộng mức đóng góp tuyệt đối trung bình của các cột mã hóa thuộc cùng một biến.

Cùng giữ 15 biến, E5 hơn E8 khoảng 0,0227 AP. Biến giúp giải thích mô hình đã học có thể trùng thông tin với biến khác. Khi giới hạn số câu hỏi, thứ hạng giải thích tự nó chưa đủ để xác định tập đầu vào tốt nhất.

E9 bổ sung tuổi × giới, tuổi × đái tháo đường, ngày thể chất × tinh thần kém và đi lại × vận động. AP giảm 0,0013 so với E3. Một liên hệ đáng chú ý trong phân tích mô tả có thể cung cấp rất ít thông tin mới khi mô hình đã có nhiều biến tương quan.

Nguồn gồm [kết quả từng fold](../../outputs/research/models/metrics.csv), [tập biến](../../outputs/research/models/selected.csv) và [vòng chọn bên trong](../../outputs/research/models/rfecv.csv).
