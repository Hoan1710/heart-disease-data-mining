# Phân cụm có ổn định khi lấy lại mẫu?

Để kiểm tra mức phụ thuộc vào thuật toán, nhóm mở rộng từ hồ sơ ban đầu sang 24 trường gồm nhân khẩu học, thể trạng, hành vi, sức khỏe tự đánh giá, bệnh kèm và hạn chế chức năng. Biến số được chia khoảng cố định, danh mục được mã hóa one-hot và giá trị thiếu có mức riêng. Nhãn cùng hai trường cấu thành nhãn đều bị loại khỏi quá trình tạo cụm.

Từ 20.000 hồ sơ train, mỗi lần lấy 3.000 dòng với một trong ba seed 42, 21 và 84. Cả ba phương pháp thử từ 2 đến 5 cụm. Độ ổn định được đo bằng trung bình Adjusted Rand Index (ARI) giữa các cách gán trên cùng 4.000 hồ sơ khác. Silhouette được tính trên 1.500 hồ sơ đầu của phần đối chiếu. Với Ward, nhóm dùng tâm gần nhất để gán hồ sơ mới. Đây là bước xấp xỉ sau phân cụm phân cấp.

![Mức phân tách và độ ổn định của 12 cấu hình](../../outputs/research/charts/clusters.png)

| Phương pháp với hai cụm | Silhouette | ARI | Tỷ trọng nhỏ nhất qua ba lần |
|---|---:|---:|---:|
| Ward | 0,2093 | 0,5170 | 5,05% |
| Gaussian Mixture, ma trận hiệp phương sai đường chéo | 0,1541 | 0,8973 | 23,30% |
| MiniBatch K-Means | 0,1284 | 0,7873 | 31,93% |

Trong các cấu hình có ARI ít nhất 0,5 và mọi cụm chiếm ít nhất 5%, Ward hai cụm có silhouette cao nhất. Tuy nhiên, tỷ trọng nhỏ nhất chỉ vượt ngưỡng 0,05 điểm phần trăm. Nếu ưu tiên khả năng lặp lại khi đổi mẫu, Gaussian Mixture hai cụm đáng chú ý hơn.

Sau khi chọn cấu hình, nhóm mới ghép nhãn. Với Ward ở seed 42, cụm thứ nhất có 146/801 ca (18,23%), cụm thứ hai có 201/3.199 ca (6,28%). Tỷ lệ khó đi lại trong số trả lời hợp lệ là 77,46% và 4,14%. Tỷ lệ ô thiếu cũng khác rõ, 9,72% và 0,90%. Một phần cấu trúc cụm có thể phản ánh cách trả lời khảo sát. Không đồng nhất số hiệu cụm với những cụm ở thí nghiệm trước.

Nguồn gồm [36 lần chạy](../../outputs/research/clusters/runs.csv) và [hồ sơ sau phân cụm](../../outputs/research/clusters/profile.csv).
