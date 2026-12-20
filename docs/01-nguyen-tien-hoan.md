# Nguyễn Tiến Hoan — Dữ liệu và tích hợp

## Đợt mở rộng 1.2 · ưu tiên hiện hành

Hoan · A6 — kiểm tra 38 biến, liên hệ giữa thiếu dữ liệu và nhãn, đối chiếu mẫu số, hash, kiểm thử tích hợp. Xem [quy trình](ke-hoach-du-an.md) và thư mục outputs/research. Tiếp tục báo cáo theo kế hoạch 1.2.1. Tạm dừng slide và ZIP.

**Trước mỗi phiên**, đọc kỹ toàn bộ [kế hoạch dự án](ke-hoach-du-an.md), kiểm tra nhật ký mục 12 rồi thực hiện phần A theo mục 4.

Đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”**.

**Hoan bàn giao dữ liệu và cách tái tạo kết quả** để cả nhóm truy được từ mỗi bảng kết quả về đúng phản hồi khảo sát và cách tạo nhãn. Phụ trách `src/data/`, `data/`, `configs/`, phần hướng dẫn chạy và bản báo cáo tổng hợp. [Quy ước chung](../AGENTS.md) · [Từ điển 40 cột](tu-dien-du-lieu.md)

Đã triển khai phần chuẩn bị dữ liệu tuần 1 và kiểm kê mô tả tuần 2 bằng `src/data/prepare.py`. Xem [kết quả bàn giao](../reports/sections/data.md) và [hướng dẫn tái tạo](../README.md). Đã tổng hợp đối chiếu thống kê và mô hình trong [báo cáo](../reports/report.md).

| Tuần | Công việc theo thứ tự | Đầu ra và người nhận | Tự nghiệm thu |
|---|---|---|---|
| **1** | Đọc hai CSV trong `data/raw/`, ghi hash và đối chiếu header. Đếm thiếu, số mức và giá trị ngoài miền từng cột. Gắn ID vào tệp chính, tạo nhãn và cờ đủ 40 trường. Chia tập và ghi schema tám đầu vào. | Giao sớm `configs/data_contract.json`, `data/processed/survey.parquet`, `data/splits/split.csv` cho cả bốn bạn. Chốt phiên bản tài liệu từ điển. | 445.132 ID duy nhất, 440.111 ID có nhãn xuất hiện đúng một lần trong bảng chia. Tổng từng lớp khớp AGENTS, tỷ lệ lớp giữa ba tập xấp xỉ nhau. |
| **2** | Thảo luận miền hợp lệ, kiểu và mã thiếu với Hưởng/Hưng. Đối chiếu tuổi, giới, tỷ lệ nhãn và mức thiếu giữa người có đủ và thiếu ít nhất một trường. Kiểm tra các bản ghi giống nhau, giải thích quyết định giữ/loại. | Giao bảng luồng chọn mẫu và `data/processed/quality_summary.csv` cho Hưởng, Đức. Ghi một ví dụ đầu vào hợp lệ để Hưng và Đức kiểm tra chung. | Phân biệt tổng số khảo sát, số có nhãn và số phân tích từng bước. Không dùng chỉ số dòng của tệp sạch để nối trực tiếp với tệp chính. |
| **3** | Với Hưởng lặp lại một ước lượng đã chọn trên phần đủ 40 trường thuộc cùng train. Với Hưng đối chiếu mô hình đã khóa trên toàn validation và phần đủ 40 trường của validation, ghi n và tỷ lệ dương mỗi tập con. Rà việc loại hai cột nguồn nhãn. | Bảng độ nhạy và diễn giải về thành phần mẫu cho `reports/sections/data.md`. Xác nhận phiên bản dữ liệu với Đức trước khi chốt dashboard. | Ghi riêng thay đổi của ước lượng thống kê và thay đổi của chỉ số mô hình khi thu hẹp mẫu. Không dùng bản sạch như tập kiểm tra độc lập. |
| **4** | Chạy lại các lệnh của từng người từ gốc repo, lập hướng dẫn cài/chạy và ghép các phần vào báo cáo. Đối chiếu số liệu giữa báo cáo, slide và app. Điều phối tổng duyệt. | README có lệnh thực, danh sách phiên bản và thứ tự chạy. Báo cáo trong `reports/`, slide trong `reports/slides/`. | Một bạn khác tái tạo được kết quả chính từ CSV. Tiêu đề, nhãn trên biểu đồ và câu nói khi demo đều thống nhất với định nghĩa tiền sử. |

### Ba phép kiểm cần làm ngay tuần 1

- **Nhãn có một ô thiếu.** Dòng `Yes/thiếu` và `thiếu/Yes` đều bằng 1. Dòng `No/thiếu` chưa có nhãn. Kiểm đủ ba trường hợp trước khi lọc thiếu.
- **Bản sạch.** Lọc đúng 40 trường từ nguồn chính trước mọi phép biến đổi. Phải thu được 246.022 phản hồi và 21.616 ca dương. Mang `row_id` từ nguồn chính xuyên suốt thử nghiệm độ nhạy.
- **Ngoại lai.** Kiểm `PhysicalHealthDays` và `MentalHealthDays` trong 0–30, `SleepHours` trong 1–24 theo đơn vị trong nguồn. Với chiều cao, cân nặng và BMI, kiểm tra đơn vị, làm tròn và quan hệ giữa ba cột. Chỉ sửa hoặc chuyển thiếu khi có lý do ghi được. Giữ giá trị cực đoan hợp lệ.

**Hoan mở phần trình bày bằng** sơ đồ chọn mẫu 445.132 → 440.111, giải thích vì sao giữ hai CSV riêng và vì sao gọi kết quả là phân loại tiền sử.
