# Câu hỏi nghiên cứu và cách đọc kết quả

## Tóm tắt

Trên 440.111 phản hồi có nhãn trong khảo sát BRFSS 2022, 9,03% tự báo cáo tiền sử bệnh tim. Nhóm khảo sát 38 thuộc tính ngoài hai câu tạo nhãn trên tập train. Sức khỏe tự đánh giá và tuổi có liên hệ thô nổi bật nhất. Trong từng nhóm tuổi, tỷ lệ tiền sử tăng theo số bệnh đi kèm và số hạn chế chức năng. Mất răng vẫn liên hệ với tiền sử sau khi xét thêm tuổi, giới, hút thuốc và đái tháo đường. Cơ cấu tuổi và giới còn làm thay đổi cách đọc mối liên hệ giữa số ngày sức khỏe tinh thần kém và tiền sử bệnh tim.

Khai phá luật cho thấy 27,07% người từ 65 tuổi có đái tháo đường trên validation báo cáo tiền sử, so với 22,00% khi chỉ xét đái tháo đường. Trên test, Random Forest tám biến đạt AP 0,2681. Recall chung là 79,52% nhưng chỉ 18,15% ở người 18–44 tuổi. Các kết quả mô tả tiền sử tự báo cáo và khả năng phân loại trong mẫu khảo sát.

Trong 9.139 bộ biến được sàng lọc, nhóm đối chiếu 40 tổ hợp giá trị trên một phần riêng của train. Có 37 tổ hợp có tỷ lệ cao hơn nhóm so sánh với q < 0,05. Khi mở rộng Logistic từ 8 lên 38 biến trên toàn train, AP ngoài fold tăng từ 0,2659 lên 0,3724. Các thí nghiệm mở rộng có tính khám phá và chưa được đánh giá trên test.

## Ba câu hỏi

1. Những đặc điểm nào liên hệ rõ nhất với tiền sử bệnh tim? Khi xét tuổi, giới và các bệnh đi kèm, liên hệ nào còn giữ, yếu đi hoặc đổi chiều?

2. Luật kết hợp có cho thêm thông tin so với từng điều kiện? Sau khi bỏ nhãn khỏi quá trình phân cụm, khác biệt giữa hai cụm có còn cùng chiều trong từng nhóm tuổi không?

3. Từ tuổi và giới đến tám rồi 38 biến, phần thông tin tăng thêm đến từ đâu? Ở ngưỡng đã chọn, mô hình dễ bỏ sót những hồ sơ nào?

## Đối chiếu nghiên cứu liên quan

Imani và cộng sự [7, Hình 1 và mục 2.2–2.3] cũng xét tiền sử bệnh mạch vành hoặc nhồi máu cơ tim trên BRFSS 2022. Quy trình chọn mẫu khác biệt đáng kể.

| Tiêu chí | Imani và cộng sự [7] | Thực nghiệm nhóm |
|---|---|---|
| Mẫu phân tích | 221.643, loại hồ sơ thiếu theo tiêu chí bài | 440.111 có nhãn, xử lý thiếu theo từng phần |
| Biến dự báo | 13 | 8 biến cho ứng dụng, tối đa 38 trường gốc khi khám phá |
| Tỷ lệ dương | 5,80% | 9,03% |
| Chia tập | 80/20 | 70/15/15 |
| Mất cân bằng | SMOTE trên tập học | So trọng số với mặc định |
| Đánh giá | Có ROC-AUC, F1, độ nhạy | Chọn bằng AP, chọn ngưỡng bằng F2 |

Vì khác mẫu số, bộ biến và quy tắc đánh giá, không thể quy chênh lệch kết quả cho thuật toán. Nhóm ưu tiên đối chứng trên cùng dòng và cùng pipeline.

Từ phần tóm tắt và thông tin phương pháp trong danh mục, [1] và [2] gợi ý kiểm tra vai trò khoảng cách khi phân cụm dữ liệu hỗn hợp, [4] gợi ý tách tạo cụm khỏi đối chiếu kết cục. Dữ liệu ECG khác phản hồi khảo sát. Nhóm đo đóng góp vào khoảng cách Euclid và kiểm tra nhiều seed. Không tái lập Gower có trọng số hoặc K-means lai.

Các nghiên cứu [3] và [6] đặt vấn đề chọn đặc trưng. Nhóm so sánh các thuật toán trên cùng tập đầu vào và thực hiện lựa chọn biến trong từng fold của train. [5] minh họa giải thích mô hình trên khảo sát sức khỏe với đích viêm khớp. Nhóm giới hạn SHAP ở giải thích điểm phân loại. Với [1]–[6], phạm vi tham khảo là tóm tắt hoặc mô tả phương pháp trong danh mục, không dùng kết quả định lượng làm mốc.
