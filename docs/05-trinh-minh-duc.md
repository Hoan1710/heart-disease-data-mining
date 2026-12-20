# Trịnh Minh Đức — SHAP và dashboard

## Đợt mở rộng 1.2 · ưu tiên hiện hành

Minh Đức · E6 — đối chiếu SHAP, hoán vị và hệ số, tích hợp các bảng và hình mới lên dashboard, kiểm thử bộ lọc. Xem [quy trình](ke-hoach-du-an.md) và thư mục outputs/research. Tiếp tục báo cáo theo kế hoạch 1.2.1. Tạm dừng slide và ZIP.

**Trước mỗi phiên**, đọc kỹ toàn bộ [kế hoạch dự án](ke-hoach-du-an.md), kiểm tra nhật ký mục 12 rồi thực hiện phần E theo mục 8.

Đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”**.

**Kết quả cần giao** là dashboard tiếng Việt chạy cục bộ, cho phép người xem lần theo một kết quả từ bảng khảo sát đến luật/cụm, rồi thử giải thích điểm của một hồ sơ. Phụ trách `src/explain/`, `outputs/explain/`, `app/` và `reports/sections/dashboard.md`. [Danh sách tệp đầu vào và người phụ trách](../AGENTS.md)

| Tuần | Công việc theo thứ tự | Đầu ra và người nhận | Tự nghiệm thu |
|---|---|---|---|
| **1** | Phác thảo ba trang. Nhận định nghĩa mẫu và nhãn từ Hoan, chốt cột cho từng bảng với Hưởng/Đức Anh, chốt tám trường form và quy ước điểm với Hưng. | Sơ đồ ba trang và bản chạy khung. Phân biệt rõ dữ liệu minh họa trong giai đoạn chờ. | Điều hướng được giữa ba trang. Mỗi con số hiển thị đã có người cung cấp và tên tệp nguồn. |
| **2** | Dùng Streamlit đọc CSV tổng hợp và pipeline Logistic đầu tiên. Tạo form có đơn vị, danh sách mức, cách nhập thiếu và kiểm tra miền giá trị. Viết phép đối chiếu điểm app–script. | `app/streamlit_app.py` chạy được từ gốc repo, một hồ sơ có điểm khớp với Hưng. | Nhãn dương và ngưỡng lấy từ metadata. Với đầu vào số trống, app chuyển đúng mã thiếu mà pipeline hiểu. |
| **3** | Nối bảng EDA, luật, cụm thật. Nhận pipeline đã khóa. Tính SHAP toàn cục trên mẫu validation cố định và SHAP cục bộ cho ít nhất hai hồ sơ tương phản. | `outputs/explain/global.csv`, `outputs/explain/examples.json`, hình SHAP và ba trang có kết quả thực. | Tổng điểm nền và đóng góp của từng hồ sơ khớp đầu ra mô hình trên đúng thang đo, trong sai số số học. Ghi cỡ mẫu và phương pháp giải thích. |
| **4** | Cập nhật kết quả test đã khóa. Đối chiếu số liệu với ba người phụ trách, chạy demo trên máy thứ hai. Viết hướng dẫn, chuẩn bị kịch bản ba phút và ảnh kết quả cho slide. | Dashboard, `reports/sections/dashboard.md` và kịch bản trong `reports/slides/` cho Hoan. | Người khác khởi động được với lệnh trong README, xử lý được bộ lọc rỗng, giá trị thiếu và một hồ sơ hợp lệ. |

### Ba trang phải trả lời được gì?

| Trang | Trải nghiệm của người xem | Kiểm tra đối chiếu |
|---|---|---|
| **Khảo sát 2022** | Xem luồng chọn mẫu và tỷ lệ tự báo cáo theo nhóm tuổi hoặc hút thuốc. Hiện số dương và mẫu số ngay cạnh tỷ lệ. | Phân biệt tỷ lệ trên toàn bộ hồ sơ có nhãn với hình tính riêng trên train. Bộ lọc chỉ xuất hiện khi bảng tổng hợp hỗ trợ tổ hợp được chọn. |
| **Luật và hồ sơ sức khỏe** | Chọn một luật, xem số người thỏa điều kiện, confidence, lift và độ ổn định qua hai tập. Chọn một cụm và xem đặc điểm so với mẫu. | Hiển thị được luật ít người thỏa và lý do lift cao vẫn cần xem số ca. Tên cụm dùng ngôn ngữ mô tả. |
| **Minh họa mô hình** | Nhập tám trường, nhận điểm phân loại tiền sử, ngưỡng, nhãn suy ra và xem các yếu tố ảnh hưởng đến điểm. Xem AP, recall, precision cùng tập đánh giá. | Giải thích SHAP cho hồ sơ nhập phải dùng chính pipeline và giá trị vừa nhập. Khi chỉ có SHAP tính sẵn, đặt ở khung “Hồ sơ ví dụ” riêng và ghi rõ dữ liệu của ví dụ. |

### SHAP khớp với mô hình cuối

- Với Logistic, dùng LinearExplainer ở đầu vào đã biến đổi của mô hình, ghi thang log-odds nếu đó là đầu ra được giải thích. Với Random Forest, dùng TreeExplainer và xác định đầu ra thật của cấu hình bằng phép cộng kiểm tra. Lấy đúng lớp dương và dùng mẫu nền từ train khi phương pháp cần mẫu nền.
- Bắt đầu với mẫu vài trăm dòng validation có seed cố định. Gộp các cột one-hot theo biến gốc bằng cách **cộng đóng góp có dấu trên từng hồ sơ**. Sau đó lấy trung bình trị tuyệt đối của các tổng để xếp hạng toàn cục. Giữ dấu khi vẽ từng hồ sơ.
- Dùng thanh ngang cho mức độ ảnh hưởng toàn cục và waterfall hoặc bảng đóng góp cho ví dụ cục bộ. Luôn ghi điểm nền, điểm đầu ra và đơn vị. Cách diễn đạt phù hợp là “giá trị này làm điểm mô hình tăng/giảm so với điểm nền”. Hình SHAP chỉ giải thích hành vi của mô hình.
