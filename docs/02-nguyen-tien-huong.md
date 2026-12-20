# Nguyễn Tiến Hưởng — EDA và kiểm định thống kê

## Đợt mở rộng 1.2 · ưu tiên hiện hành

Hưởng · B6 — sàng lọc 703 cặp và 8.436 bộ ba, xếp hạng theo chênh lệch so với tập con, BH, CI, phân tầng, tương tác và biểu đồ. Xem [quy trình](ke-hoach-du-an.md) và thư mục outputs/research. Tiếp tục báo cáo theo kế hoạch 1.2.1. Tạm dừng slide và ZIP.

**Trước mỗi phiên**, đọc kỹ toàn bộ [kế hoạch dự án](ke-hoach-du-an.md), kiểm tra nhật ký mục 12 rồi thực hiện phần B theo mục 5.

Đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”**.

**Phần thống kê trả lời hai câu hỏi** “chênh lệch lớn bao nhiêu” và “sau khi xét tuổi, giới thì liên hệ còn như thế nào”. Nhận bảng khảo sát và tập chia từ Hoan. Phụ trách `src/analysis/`, `outputs/analysis/` và `reports/sections/statistics.md`. [Quy ước chung](../AGENTS.md)

| Tuần | Công việc theo thứ tự | Đầu ra và người nhận | Tự nghiệm thu |
|---|---|---|---|
| **1** | Đọc từ điển, xác định biến số, thứ bậc và danh mục. Chốt trước ba giả thuyết, nhóm tham chiếu, phép thử và bảng dự kiến. Thống nhất với Hoan quy tắc mẫu số và dữ liệu thiếu. | Dàn ý EDA và danh sách giả thuyết trong phần báo cáo. Gửi Đức mẫu bảng tỷ lệ để dựng giao diện. | Viết được H0, biến giải thích, biến kết quả và tập phân tích cho từng câu hỏi trước khi nhìn kết quả. |
| **2** | Trên train tự nhiên, vẽ mức thiếu và phân bố một biến. Quét 38 biến, báo V và q BH. Phân tầng theo tuổi, so sánh bệnh đi kèm, mất răng, vận động và sức khỏe thể chất × tinh thần. Xem [bản đồ phát hiện](phat-hien-du-lieu.md). Chạy kiểm định thô và mô tả độ lớn liên hệ. | `outputs/analysis/group_rates.csv`, hình EDA và bản thô `outputs/analysis/effects.csv` cho Đức, Hoan. | Mỗi nhóm có n, số dương, tỷ lệ, số bị thiếu. Các nhóm loại trừ nhau cộng đúng tổng tương ứng. Trục tuổi có thứ tự thật. |
| **3** | Fit hồi quy Logistic cho suy luận, tách khỏi mô hình dự đoán của Hưng. Ước lượng OR hiệu chỉnh theo nhóm tuổi và giới, kiểm tra ô ít quan sát và hiện tượng mô hình không hội tụ. Cùng Hoan đối chiếu một OR trên mẫu đủ cả 40 trường. | Bảng OR thô/hiệu chỉnh có CI 95%, n, tham chiếu và tập dùng. Chọn một so sánh để vẽ forest plot và một tương quan thô thay đổi sau hiệu chỉnh nếu có. | So sánh OR thô và hiệu chỉnh trên cùng tập dòng cho từng câu hỏi. Phân biệt odds với xác suất. Ghi rõ kết quả nhạy với lựa chọn mẫu nếu quan sát thấy. |
| **4** | Viết kết quả theo câu hỏi, mỗi kết luận đi với một bảng hoặc hình. Kiểm lại hai bộ lọc dashboard cùng Đức, chuẩn bị giải thích một kết quả quan trọng và một giới hạn. | `reports/sections/statistics.md` và các hình đã chọn cho Hoan. | Có ít nhất một kết luận kèm cỡ hiệu ứng, CI, mẫu số và ý nghĩa thực tế trong mẫu. |

### Ba câu hỏi và phương pháp đã đề xuất

| Câu hỏi | H0 và cách kiểm tra | Số liệu cần trình bày |
|---|---|---|
| Tỷ lệ tiền sử có khác giữa các mức hút thuốc? | H0 giả định nhãn độc lập với `SmokerStatus`. Dùng bảng chéo và χ². Hồi quy dùng “Never smoked” làm mốc. | Bảng tần số, tỷ lệ theo mức, Cramér’s V và OR của từng mức so với mốc. |
| Người có và không có hoạt động thể chất có khác nhau? | H0 giả định tỷ lệ dương bằng nhau ở hai nhóm `PhysicalActivities`. Dùng χ², tham chiếu nhóm No. | Chênh lệch điểm phần trăm và OR thô/hiệu chỉnh với CI 95%. |
| Phân bố BMI ở hai nhóm nhãn có khác nhau? | H0 giả định hai nhóm có cùng phân bố BMI. Báo trung vị, IQR và dùng Mann–Whitney U. Với OR, kiểm tra hình dạng quan hệ trước khi mô hình hóa BMI liên tục. | Biểu đồ phân bố và cỡ hiệu ứng hạng. Nếu quan hệ phù hợp, báo OR trên mỗi 5 kg/m². Nếu cần chia khoảng, khai báo biên và nhóm mốc. |

Áp dụng Benjamini–Hochberg cho họ ba kiểm định chính và ghi cả p thô lẫn p hiệu chỉnh. Với mỗi phân tích, ưu tiên những dòng đủ các trường thực sự dùng, công bố số bị loại. Kiểm tra tần số kỳ vọng trước χ². Với bảng 2×2 thưa có thể dùng Fisher. CI và p là ước lượng xấp xỉ theo mẫu phân tích, chưa hiệu chỉnh thiết kế khảo sát. Ở cỡ mẫu lớn, mức chênh và độ bất định đáng được trình bày cùng ý nghĩa thống kê.
