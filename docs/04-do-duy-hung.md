# Đỗ Duy Hưng — Huấn luyện và đánh giá mô hình

## Đợt mở rộng 1.2 · ưu tiên hiện hành

Hưng · D6 — chạy E0–E10, so sánh bảy thuật toán trên cùng fold, chọn biến trong fold và đo tổn thất khi bỏ nhóm. Xem [quy trình](ke-hoach-du-an.md) và thư mục outputs/research. Tiếp tục báo cáo theo kế hoạch 1.2.1. Tạm dừng slide và ZIP.

**Trước mỗi phiên**, đọc kỹ toàn bộ [kế hoạch dự án](ke-hoach-du-an.md), kiểm tra nhật ký mục 12 rồi thực hiện phần D theo mục 7.

Đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”**.

**Kết quả cần giao** là một pipeline nhận tám trường khảo sát thô và trả về điểm cho lớp có tiền sử bệnh tim. Nhận tập chia cùng hợp đồng dữ liệu từ Hoan. Phụ trách `src/modeling/`, `outputs/modeling/` và `reports/sections/modeling.md`. [Quy ước chung và tám đầu vào](../AGENTS.md)

| Tuần | Công việc theo thứ tự | Đầu ra và người nhận | Tự nghiệm thu |
|---|---|---|---|
| **1** | Nối ID của train/validation. Kiểm tra danh sách đặc trưng, kiểu, mức danh mục và nhãn dương. Dựng pipeline tiền xử lý và DummyClassifier với chiến lược prior. | Gửi Đức một hồ sơ mẫu theo đúng schema, tên phương thức lấy điểm lớp 1 và định dạng kết quả. | Không có cột đích hoặc cột tạo nhãn trong đầu vào. AP của mô hình điểm hằng bằng tỷ lệ dương của tập đánh giá. |
| **2** | Huấn luyện Logistic Regression và Random Forest bằng cùng tám biến. Với mỗi mô hình, so sánh mặc định và trọng số lớp cân bằng. Ghi thời gian fit, AP, precision và recall. | Bảng validation đầu tiên và một pipeline Logistic chạy được cho Đức kết nối app. | Pipeline nhận một dòng thô, kể cả khi có dữ liệu thiếu. Kiểm tra một mức danh mục mới và một nhóm tuổi hợp lệ có ký tự khoảng trắng. |
| **3** | Dò ít tham số bằng 3-fold CV phân tầng trong train. Chọn cấu hình theo AP trong CV. So sánh các mô hình trên validation rồi chọn ngưỡng tối đa F2 cho mô hình thắng. Ghi cách xử lý trường hợp hòa. | `outputs/modeling/pipeline.joblib`, `model_meta.json` và `metrics.csv` cùng thư mục cho Đức, Hoan. Bàn giao cách đọc lớp, kiểu điểm và ví dụ đối chiếu. | Có bảng so sánh cùng biến, cùng split. Đóng băng pipeline, ngưỡng và cấu hình trước khi mở test. Dùng lại đúng pipeline đã bàn giao cho SHAP. |
| **4** | Chạy một lượt đánh giá cuối trên test với ngưỡng đã chốt. Phân tích FP/FN, tóm tắt recall theo tuổi hoặc giới kèm số ca. Cùng Đức so điểm của cùng hồ sơ từ script và app. | `metrics.csv` bản cuối, đường precision–recall, ma trận nhầm lẫn và `reports/sections/modeling.md`. | TP + FP + TN + FN bằng n test. Tái tính được precision/recall từ số đếm. Nhãn ở app đổi đúng khi hai điểm nằm hai phía của ngưỡng. |

### Thiết kế thực nghiệm vừa sức bốn tuần

| Thử nghiệm | So sánh | Câu hỏi cần trả lời |
|---|---|---|
| Mốc tham chiếu | Điểm hằng theo tỷ lệ dương ở train | Với dữ liệu lệch lớp, số AP nào tương ứng với việc chưa phân biệt được hồ sơ? |
| Dạng mô hình | Logistic Regression so với Random Forest | Quan hệ phi tuyến có cải thiện AP đủ để đánh đổi thời gian chạy và độ dễ giải thích? |
| Mất cân bằng | `class_weight=None` và `balanced` | Mô hình xếp hạng thay đổi bao nhiêu? Precision và recall thay đổi thế nào ở ngưỡng đã chọn? |
| Ngưỡng quyết định | Mốc 0,5 để tham khảo và ngưỡng tối đa F2 ở validation | Với 100 dự đoán dương, có bao nhiêu trường hợp đúng? Trong 100 ca có tiền sử, tìm lại được bao nhiêu? |

Giới hạn lưới ban đầu ở hai giá trị `C` cho Logistic, hai độ sâu và hai giá trị `min_samples_leaf` cho rừng. Dùng cùng fold cho mọi cấu hình. Nếu chạy lâu, thăm dò trên mẫu cố định lấy từ train rồi fit cấu hình được chọn trên train đầy đủ. Trọng số lớp có thể làm thay đổi thang điểm. Dashboard hiển thị điểm mô hình, ngưỡng và nhãn suy ra. Muốn diễn giải điểm theo xác suất cần kiểm tra thêm độ hiệu chỉnh trước trên dữ liệu phát triển.

**Hồ sơ bàn giao cho Đức.** Metadata cần có tên mô hình, phiên bản thư viện, tám biến với thứ tự và kiểu, ánh xạ lớp 1 trong `classes_`, ngưỡng, seed và mã phiên bản dữ liệu. Kèm một đầu vào và điểm kỳ vọng để Đức kiểm app. Tên biến sau mã hóa cần truy ngược được về biến gốc khi tính SHAP.
