# Lê Đức Anh — Luật kết hợp và phân cụm

## Đợt mở rộng 1.2 · ưu tiên hiện hành

Đức Anh · C6 — khai phá nhóm con, so sánh ba thuật toán phân cụm trên cùng mẫu, kiểm độ ổn định, mô tả nhãn sau khi fit. Xem [quy trình](ke-hoach-du-an.md) và thư mục outputs/research. Tiếp tục báo cáo theo kế hoạch 1.2.1. Tạm dừng slide và ZIP.

**Trước mỗi phiên**, đọc kỹ toàn bộ [kế hoạch dự án](ke-hoach-du-an.md), kiểm tra nhật ký mục 12 rồi thực hiện phần C theo mục 6.

Đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”**.

**Đức Anh bàn giao hai bảng.** Bảng thứ nhất cho thấy các tổ hợp đặc điểm đi cùng tiền sử bệnh tim. Bảng thứ hai mô tả các hồ sơ sức khỏe thường gặp. Dùng train và validation của Hoan với tỷ lệ lớp tự nhiên. Phụ trách `src/mining/`, `outputs/mining/` và `reports/sections/mining.md`. [Quy ước chung](../AGENTS.md)

| Tuần | Công việc theo thứ tự | Đầu ra và người nhận | Tự nghiệm thu |
|---|---|---|---|
| **1** | Chọn một nhóm nhỏ biến dễ diễn giải cho từng bài toán. Định nghĩa giao dịch là một dòng khảo sát và mỗi mục là một cặp thuộc tính–giá trị. Chốt cách chia khoảng và cách biểu diễn biến hỗn hợp cho cụm. | Gửi Hoan và Đức danh sách biến, bảng khoảng, mẫu một luật và một chân dung cụm minh họa. | Khoảng rời rạc không chồng nhau, có quy ước biên. Mỗi thuộc tính chỉ tạo tối đa một mục trong một giao dịch. |
| **2** | Tạo giao dịch trên train và chạy Apriori, FP-Growth cùng cấu hình. Dựng phân cụm đầu tiên với số cụm k từ 2 đến 6. Ghi số lượng, tâm và chỉ số silhouette trên mẫu cố định. | Hai bảng luật thô, bảng đối chiếu thuật toán, bảng so sánh k. Chuyển sớm định dạng CSV thật cho Đức. | Dùng cùng dòng, khoảng và ngưỡng cho hai thuật toán. Cụm fit được khi bỏ toàn bộ nhãn và hai cột cấu thành nhãn. |
| **3** | Lọc luật trùng/lồng nhau, đếm lại các luật tiêu biểu trên validation với các khoảng đã khóa. Lặp phân cụm theo nhiều seed, chọn k bằng chất lượng, ổn định, kích thước và khả năng diễn giải. | `outputs/mining/rules.csv` và `outputs/mining/clusters.csv` cho Đức. Giao Hoan bảng thời gian chạy, độ ổn định và giới hạn. | Kiểm tra tính tay một luật từ số đếm, mô tả từng cụm bằng ít nhất hai đặc trưng. Chỉ nối lại nhãn sau khi đã chọn k và khóa cụm. |
| **4** | Viết phần phương pháp và kết quả, ghi cấu hình để có thể chạy lại. Kiểm tra một luật, một cụm và bộ lọc tương ứng trên app với Đức. | `reports/sections/mining.md`, một bảng so sánh thuật toán và một hình chân dung cụm cho slide. | Trả lời được vì sao chọn luật này, k này và vì sao liên hệ quan sát được chưa xác định quan hệ nhân quả. |

### Cách vận hành hai thí nghiệm

**Luật kết hợp.** Có thể bắt đầu với nhóm tuổi, mức hút thuốc, hoạt động thể chất, nhóm BMI và trạng thái đái tháo đường. Chốt khoảng tuổi/BMI trước hoặc học biên trên train. Mục `heart_history=1` chỉ xuất hiện ở vế phải của các luật báo cáo. Loại `HadAngina` và `HadHeartAttack` khỏi tập mục. Thử support tối thiểu 0,5%, tối đa hai mục vế trái và lọc lift > 1 như cấu hình thăm dò. Ghi lại mọi thay đổi ngưỡng trên train. Giữ nhóm thiếu tường minh hoặc bỏ mục thiếu của thuộc tính đó và ghi rõ mẫu số.

Với luật A ⇒ Y, `support = n(A,Y)/N`, `confidence = n(A,Y)/n(A)`, `lift = confidence/[n(Y)/N]`. Xuất N, n(A), n(A,Y) và n(Y) trên từng tập để kiểm lại được. Ưu tiên luật đủ số ca và còn giữ chiều liên hệ trên validation. Nếu hai thuật toán cho tập luật khác nhau, chuẩn hóa thứ tự mục, kiểm tra biên làm tròn và điều kiện lọc trước khi kết luận. Nếu giới hạn RAM, so sánh trên cùng một mẫu ngẫu nhiên train có seed, ghi kích thước mẫu và đếm lại luật chọn được trên toàn train và validation.

**Phân cụm.** Phương án gọn cho laptop là MiniBatchKMeans với năm biến gồm BMI, giờ ngủ, nhóm tuổi có thứ tự, mức hút thuốc và hoạt động thể chất. Chuẩn hóa biến số và thang tuổi có ghi rõ thứ tự, one-hot biến danh mục. Khai báo cách điền thiếu và xem đóng góp từng nhóm biến vào khoảng cách. BMI đã mang thông tin cân nặng và chiều cao. So sánh nhiều seed, ví dụ 21, 42, 84, bằng Adjusted Rand Index (ARI) trên cùng tập hồ sơ được gán cụm. Tính silhouette trên mẫu vài nghìn dòng để kiểm soát bộ nhớ. Chọn tên như “tuổi cao hơn, ít vận động” dựa vào số liệu từng cụm. Khi tóm tắt cụm ở validation, dùng bộ biến đổi và tâm cụm đã fit ở train.
