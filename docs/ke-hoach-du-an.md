# Kế hoạch thực hiện BTL trong 4 tuần

## Đợt mở rộng 1.2 · ưu tiên so với lịch và tiêu chí cũ

Giữ nguyên tên đề tài. Theo cập nhật 1.2.1, tiếp tục báo cáo PDF và Markdown với kết quả 1.2. Vẫn tạm dừng slide và ZIP. Tám biến chỉ ràng buộc demo và mô hình đã khóa. Khám phá đủ 38 trường ngoài hai cột tạo nhãn. Không mở lại test. Lưu riêng kết quả trong `outputs/research/`. Không chọn phát hiện theo kỳ vọng hoặc ép đủ số kết quả có ý nghĩa.

- Hoan · A6 — kiểm tra 38 biến, liên hệ giữa thiếu dữ liệu và nhãn, đối chiếu mẫu số, hash, kiểm thử tích hợp.
- Hưởng · B6 — sàng lọc 703 cặp và 8.436 bộ ba, xếp hạng theo chênh lệch so với tập con, BH, CI, phân tầng, tương tác và biểu đồ.
- Đức Anh · C6 — khai phá nhóm con, so sánh ba thuật toán phân cụm trên cùng mẫu, kiểm độ ổn định, mô tả nhãn sau khi fit.
- Hưng · D6 — chạy E0–E10, so sánh bảy thuật toán trên cùng fold, chọn biến trong fold và đo tổn thất khi bỏ nhóm.
- Minh Đức · E6 — đối chiếu SHAP, hoán vị và hệ số, tích hợp các bảng và hình mới lên dashboard, kiểm thử bộ lọc.

Dùng toàn train cho sàng lọc mô tả. Chia nội bộ để đối chiếu nhóm con, ghi rõ train từng được xem. Dùng mẫu phân tầng 60.000 dòng train seed 42 cho ML, ba fold ngoài giống nhau. E0 prior, E1 tuổi và giới, E2 tám biến, E3 đủ 38, E4 hạn chế biến có thể phản ánh chăm sóc sau chẩn đoán, E5 MI, E6 L1, E7 loại đệ quy CV, E8 SHAP, E9 tương tác, E10 bỏ từng nhóm. Dùng AP ngoài fold làm chính, ROC-AUC và Brier bổ sung. So sánh cả mô hình yếu hơn. Kết quả mới chỉ dùng nghiên cứu trong mẫu.

**Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022**

Môn Khai phá và phân tích dữ liệu · Bản 1.2.1 · 5 thành viên · 20 ngày làm việc. N01 là ngày nhóm bắt đầu kế hoạch. Nếu đã có sản phẩm, kiểm tra theo tiêu chí bên dưới rồi chuyển tiếp, tránh làm lại chỉ để khớp lịch.

## 0. Quy trình bắt buộc cho mọi phiên làm việc

1. Đọc toàn văn phiên bản hiện tại của [AGENTS.md](../AGENTS.md) và **toàn bộ tệp này** trước khi phân tích, lập kế hoạch tiếp, viết mã, chạy lệnh thí nghiệm, sửa tài liệu, kiểm tra hay bàn giao. Áp dụng cả khi tiếp tục sau gián đoạn hoặc đổi nhánh. Đọc lại nếu kế hoạch thay đổi. Không dựa vào bản tóm tắt cũ.
2. Đọc phiếu của người phụ trách và của người nhận đầu ra liên quan ở mục 1. Xem trạng thái Git, phiên bản dữ liệu và nhật ký mục 12. Xác định mã việc, đầu vào, tập được dùng, đầu ra dự kiến và điều kiện nghiệm thu. Khi chỉ giải đáp, đối chiếu tài liệu rồi trả lời, không cần sửa repo.
3. Nếu thiếu đầu vào, làm phần độc lập và đánh dấu phần chờ. Dữ liệu giả chỉ dùng cho thử giao diện hoặc kiểm thử, có nhãn minh họa. Nếu kế hoạch bị mất, tìm lại bản đúng trong Git trước khi làm việc phụ thuộc vào nó.
4. Giữ nguyên thay đổi đang có của người khác. Với việc làm thay đổi kết quả, lưu lệnh, môi trường, cấu hình, mã nguồn, bằng chứng kiểm tra và cập nhật mục 12. Khi đổi định nghĩa chung, sửa đồng thời hướng dẫn liên quan và liệt kê kết quả cũ cần chạy lại. Không tự động mở lại test.
5. Kết phiên, nêu điều đã xác minh, điều chưa chạy, rủi ro, tệp bàn giao và người có thể làm tiếp. Phân biệt “đã viết”, “đã chạy” và “người khác đã tái tạo”. Không tự xác nhận thay thành viên khác.

**Cách dùng nhanh** · [Phân công](#1-phan-cong) · [Lịch](#2-lich) · [Dữ liệu](#4-hoan) · [Thống kê](#5-huong) · [Khai phá](#6-anh) · [ML](#7-hung) · [SHAP và app](#8-duc) · [Nghiệm thu](#11-nghiem-thu) · [Nhật ký](#12-nhat-ky)

<a id="1-phan-cong"></a>
## 1. Trách nhiệm và điểm bàn giao

| Chủ trì | Phạm vi và mã việc | Nhận từ ai | Người đối chiếu và sản phẩm cần nhận |
|---|---|---|---|
| [Nguyễn Tiến Hoan](01-nguyen-tien-hoan.md) | A1–A5 · nguồn, nhãn, tập chia, độ nhạy, tổng hợp | Hai CSV, sau đó B3 và D3 | Hưởng đếm lại nhãn, Hưng kiểm đầu vào, cả nhóm dùng chung ID |
| [Nguyễn Tiến Hưởng](02-nguyen-tien-huong.md) | B1–B5 · EDA, kiểm định, phân tầng, hồi quy | A1–A3 | Hoan đối chiếu số đếm, Đức kiểm bộ lọc và biểu đồ |
| [Lê Đức Anh](03-le-duc-anh.md) | C1–C5 · luật, cụm, kiểm tra độ ổn định | A1–A3 | Hưởng tính lại một luật, Đức kiểm tên và mô tả cụm |
| [Đỗ Duy Hưng](04-do-duy-hung.md) | D1–D5 · mô hình, đối chứng, khóa và đánh giá | A1–A3 | Hoan đối chiếu mẫu số, Đức kiểm điểm và phiên bản mô hình |
| [Trịnh Minh Đức](05-trinh-minh-duc.md) | E1–E5 · SHAP, Streamlit, kịch bản demo | A3 để dựng form, B/C để nối bảng, D3 để giải thích | Hưng kiểm điểm và tổng SHAP, Hoan thử toàn luồng |

**Các nhánh chạy song song.** Sau A3, Hưởng, Đức Anh và Hưng chạy độc lập. Đức có thể dựng giao diện bằng schema ngay, không chờ mô hình thắng. Hoan viết phần nguồn, kiểm tra tái tạo và lập bảng tổng hợp phát hiện. Chỉ A4 cần B3 và D3. Chỉ phần giải thích cuối của Đức cần pipeline khóa. Hưng không cần dùng kết quả khám phá của Hưởng để chọn tám biến.

<a id="2-lich"></a>
## 2. Lịch điều phối từng ngày

Mỗi ô là kết quả cần có cuối ngày. Hết mỗi tuần, người nhận tự mở sản phẩm và thực hiện ít nhất một phép đối chiếu. Ghi lỗi bằng ví dụ tái tạo được.

| Ngày | Hoan | Hưởng | Đức Anh | Hưng | Minh Đức |
|---|---|---|---|---|---|
| N01 | Xác nhận hash, 40 cột | Đọc từ điển, ghi câu hỏi | Chọn biến giao dịch | Kiểm tám biến | Phác thảo ba trang |
| N02 | Kiểm 9 tổ hợp nhãn | Định nghĩa mẫu số | Chốt biên tuổi, BMI | Kiểm rò rỉ nhãn | Soạn tên tiếng Việt, đơn vị |
| N03 | Kiểm ID, tách tập | Chốt H0, nhóm mốc | Thử 10 giao dịch | Dựng bộ biến đổi | Form và ví dụ đầu vào |
| N04 | Đối chiếu bản đủ trường | Thống kê thiếu | Tính thử support tay | Chạy Dummy | Đọc bảng luồng mẫu |
| N05 | Bàn giao A3 | Đối chiếu n train | Khóa cấu hình luật | Chốt fold và thước đo | Thử dữ liệu thiếu |
| N06 | Kiểm nhóm trùng | Phân bố, biểu đồ tuổi | Chạy Apriori | Logistic mặc định | Nối bảng EDA |
| N07 | Kiểm ngoại lai | Tách bốn mức hút | Chạy FP-Growth | Logistic cân bằng | Thử lọc tuổi và hút |
| N08 | Đối chiếu mẫu theo biến | Bảng tuổi × bệnh kèm | So sánh hai thuật toán | RF hai trọng số | Thử pipeline tạm |
| N09 | Bảng đủ/thiếu | Ba kiểm định, BH | Cụm k từ 2 đến 6 | Chạy CV | Giao diện luật/cụm |
| N10 | Kiểm đầu ra tuần 2 | OR thô và hình | Tâm cụm, silhouette | Bảng CV và thời gian | Demo thử ba trang |
| N11 | Chuẩn bị A4 | OR hiệu chỉnh | ARI ba seed | Fit lại trên train | Chuẩn bị mẫu SHAP |
| N12 | Đối chiếu B3 | Chuẩn hóa trực tiếp | Khóa k, mô tả cụm | So 2 với 8 biến | Kiểm tên sau mã hóa |
| N13 | Chạy độ nhạy train | Phân tích bổ sung | Đếm luật validation | Khóa mô hình và ngưỡng | Nhận pipeline, kiểm điểm |
| N14 | Độ nhạy validation | Kiểm CI và ô thưa | Hồ sơ validation | Giao metadata | SHAP toàn cục, cục bộ |
| N15 | Rà phát hiện, kiểm khóa | Chốt bảng hiệu ứng | Chốt luật và cụm | Đối chiếu trước test | Kiểm tổng SHAP, form |
| N16 | Xác nhận biên bản khóa | Viết thống kê | Viết khai phá | Đánh giá test một lần | Nối chỉ số test đã lưu |
| N17 | Ghép báo cáo | Rà diễn giải | Kiểm hình cụm | Phân tích lỗi đã định | Kiểm phiên bản, lỗi nhập |
| N18 | Tạo slide, rà nguồn | Tính lại một luật | Kiểm bảng tỷ lệ | Kiểm app với Đức | Chạy thử trên máy khác |
| N19 | Điều phối tổng duyệt | Bảo vệ phát hiện | Bảo vệ lựa chọn k | Bảo vệ ngưỡng | Demo ba phút |
| N20 | Chốt bản nộp và nhật ký | Rà mẫu số | Rà cấu hình | Rà kết quả đã lưu | Kiểm gói demo |

**Nếu chậm tiến độ**, giữ đủ chín bước, giảm số câu hỏi phụ, bỏ thử nghiệm mở rộng trước. N16 chỉ thực hiện khi D3 và kiểm tra N15 đạt. Không lấy kết quả test để bù cho phần khám phá còn thiếu.

## 3. Thiết kế nghiên cứu và quy tắc bằng chứng

### 3.1. Ba câu hỏi xuyên suốt

1. Kết luận nào thay đổi khi thay mẫu số, tách nhóm tuổi hoặc hiệu chỉnh tuổi và giới? Dùng EDA, kiểm định, chuẩn hóa và phân tích độ nhạy.
2. Tổ hợp nào cung cấp thêm thông tin so với từng đặc điểm riêng lẻ? Các cụm có khác biệt về hành vi ngoài tuổi không? Dùng luật kết hợp, đối chiếu luật con và phân cụm không có nhãn.
3. Sáu biến ngoài tuổi và giới cải thiện khả năng xếp hạng bao nhiêu? Mô hình bỏ sót nhóm nào và SHAP cho thấy mô hình dựa vào đâu? Dùng đối chứng, phân tích lỗi và giải thích.

Chọn **3–5 phát hiện** để trình bày. Với mỗi phát hiện, nêu một câu hỏi, dự đoán ban đầu, mẫu số, mức chênh, giải thích cạnh tranh, phép kiểm tra, kết quả trái chiều nếu có và giới hạn. Ưu tiên kết quả có ảnh hưởng thực tế hoặc làm thay đổi cách hiểu dữ liệu. Kết quả không cải thiện cũng có giá trị. Ghi cả hướng đã thử mà chưa đủ bằng chứng.

### 3.2. Quyền sử dụng dữ liệu

| Tập | Tổng | Dương | Âm | Mục đích |
|---|---:|---:|---:|---|
| Train | 308.077 | 27.826 | 280.251 | Khám phá theo nhãn, kiểm định, fit biến đổi, CV, tìm luật và chọn cụm |
| Validation | 66.017 | 5.963 | 60.054 | Kiểm tra luật, gán cụm đã khóa, chọn mô hình và ngưỡng, độ nhạy, SHAP |
| Test | 66.017 | 5.962 | 60.055 | Đánh giá ML cuối sau khóa, gồm phân tích lỗi đã chỉ định |

Kiểm kê nguồn và kiểm tra tổng từng tập được phép trước khóa. Không khám phá quan hệ theo nhãn trên test. Mọi bảng dùng phân bố tự nhiên. Quy tắc trọng số lớp chỉ áp dụng trong huấn luyện. Validation đã phục vụ chọn mô hình nên cần ghi rõ vai trò khi diễn giải.

### 3.3. Quy cách lưu bằng chứng

- Dùng đường dẫn tương đối từ gốc repo, UTF-8, tỷ lệ trong CSV nằm trong [0,1]. Chỉ nhân 100 khi hiển thị. Chênh lệch hai tỷ lệ nhân 100 có đơn vị điểm phần trăm. Tránh làm tròn trước khi tính.
- Mỗi lần chạy lưu trong thư mục đầu ra tương ứng một `run.json` hoặc metadata tương đương gồm lệnh, phiên bản mã, hash nguồn, seed, phiên bản thư viện, tập, n, bộ lọc, thời gian, danh sách tệp. Ghi rõ nếu Git còn thay đổi chưa commit. Tránh đưa dữ liệu từng dòng lên Git.
- Mỗi hình có tiêu đề dạng câu hỏi, trục và đơn vị, chú thích tập, số quan sát, số bị loại hoặc đường dẫn đến bảng mẫu theo nhóm, một câu kết luận có thể kiểm tra. Dùng cùng màu cho cùng nhóm giữa báo cáo và app.
- Dữ liệu là phản hồi khảo sát cắt ngang, không có trọng số, tầng và cụm chọn mẫu trong bản Kaggle. Không suy rộng thành tỷ lệ dân số Mỹ, quan hệ nhân quả, chẩn đoán hay nguy cơ mắc mới. “Dương” ở đây là có tiền sử tự báo cáo theo định nghĩa A2.

<a id="4-hoan"></a>
## 4. Nguyễn Tiến Hoan · 01 Hiểu dữ liệu, 02 Tiền xử lý và tích hợp

### A1. Xác minh nguồn và từ điển

1. Dùng [từ điển dữ liệu](tu-dien-du-lieu.md) và [hợp đồng dữ liệu](../configs/data_contract.json). Kiểm thứ tự 40 cột, kiểu dữ liệu, mức hợp lệ, mã thiếu, thời điểm câu hỏi và đơn vị. Ghi riêng biến có thể phản ánh tình trạng sau chẩn đoán.
2. Đọc `data/raw/heart_2022_with_nans.csv` làm nguồn chính. Gắn `row_id` từ 1 theo thứ tự bản ghi, liên kết với SHA-256. Tạo `is_complete_case` trên đúng 40 cột gốc trước khi biến đổi.
3. Lọc cờ đầy đủ, so sánh toàn bộ giá trị và thứ tự với `heart_2022_no_nans.csv`. Phải có 246.022 dòng, 21.616 dương. Không nối hai CSV. Nếu lệch hash hoặc thứ tự, dừng nối theo ID, tìm phiên bản nguồn, ghi sai khác trước khi tái tạo tập chia.
4. Xuất bảng thiếu, số mức, tần số, min, tứ phân vị, max. So sánh số dòng trùng hoàn toàn và số dư. Hiện có 145 nhóm trùng, 302 dòng, 157 bản dư. Giữ lại vì thiếu ID người trả lời. Nêu khả năng các phản hồi giống nhau rơi vào các tập khác nhau.

### A2. Tạo nhãn và kiểm số học

| `HadHeartAttack` theo hàng, `HadAngina` theo cột | Yes | No | Thiếu |
|---|---:|---:|---:|
| Yes | 1 | 1 | 1 |
| No | 1 | 0 | NA |
| Thiếu | 1 | NA | NA |

Thử đủ chín tổ hợp và một giá trị ngoài danh mục phải báo lỗi. Trong 445.132 dòng có 39.751 dương, 400.360 âm, 5.021 chưa biết. Kiểm tổng 440.111 có nhãn. Không điền 0 cho nhãn thiếu. Tạo hình luồng chọn mẫu với nhánh 246.022 đủ và 199.110 thiếu ít nhất một trường. Hai nhánh này thuộc nguồn ban đầu.

### A3. Kiểm miền và công bố tập chia

- Kiểm ngày sức khỏe thể chất và tinh thần trong 0–30, giờ ngủ nguyên 1–24, chiều cao mét, cân nặng kg, BMI dương hữu hạn. Đối chiếu `WeightInKilograms / HeightInMeters²` với BMI, ghi mức chênh do làm tròn. Gắn cờ ngoài [Q1 − 1,5 IQR, Q3 + 1,5 IQR] để kiểm tra, giữ cực trị hợp lệ. Không dùng ngưỡng học trên toàn bộ nguồn để cắt dữ liệu cho ML.
- Phân tầng theo nhãn, seed 42, tách 70/30 rồi chia đôi 30% còn lại. Kiểm giao từng cặp ID rỗng, hợp bằng đúng tập có nhãn, nối một-một và khớp mục 3.2. Đọc lại Parquet và đối chiếu kiểu, NA cùng số dòng.
- Bàn giao `data/processed/survey.parquet` (445.132 × 43), `data/splits/split.csv`, `configs/data_contract.json`, `configs/example_input.json`. Trong `data/processed/` kiểm đủ `quality_summary.csv`, `category_counts.csv`, `numeric_checks.csv`, `complete_case_comparison.csv`, `sample_flow.csv`, `split_summary.csv`.
- Người nhận kiểm một ID bằng cả bảng gốc và bảng chia. Nếu lỗi ghi đĩa, kiểm dung lượng, chạy lại lệnh chuẩn bị và xác nhận cả bộ đầu ra cùng phiên bản trước khi tiếp tục.

### A4. Thí nghiệm độ nhạy với dữ liệu thiếu

1. Trên train, so sánh mẫu B3 đủ biến cần xét với phần giao của mẫu ấy và cờ đủ 40 trường. Ghi n, số dương, tỷ lệ bị loại theo tình trạng hút, tỷ trọng tuổi ≥65 và giới. Báo mức thay đổi thành phần trước khi so kết quả.
2. Fit lại cùng công thức OR đang hút so với đã bỏ có điều chỉnh tuổi, giới trên hai mẫu. Chuẩn hóa thêm theo cùng phân bố tuổi × giới của mẫu rộng ở B4. Nếu ô thiếu, báo tầng không thể so sánh và tỷ trọng bị mất, không ngầm thay trọng số. Đối chiếu hướng và độ lớn, không kết luận hai ước lượng độc lập vì mẫu lồng nhau.
3. Sau D3, dùng cùng pipeline và ngưỡng trên toàn validation và các dòng validation đủ 40 trường. Xuất n, số dương, tỷ lệ nền, AP, precision, recall, F2 và bốn ô nhầm lẫn. Không fit lại. AP phụ thuộc tỷ lệ nền, nên so kèm AP của điểm hằng trên mỗi mẫu.
4. Lưu `outputs/analysis/sensitivity.csv` với phạm vi, mẫu, đại lượng, giá trị, CI nếu có, n và số dương. Viết phần này vào `reports/sections/data.md`. Không suy diễn rằng loại dòng thiếu luôn tốt hoặc xấu.

### A5. Tích hợp

Kiểm từng phát hiện với người phụ trách bằng bảng nguồn. Chốt `reports/report.md`, slide trong `reports/slides/` và hướng dẫn chạy từ môi trường sạch. Lập bảng ánh xạ phát hiện – bảng – hình – slide – bộ lọc app. Rà xem thay đổi schema có làm hỏng kết quả cũ không. Thực hiện mục 10–12.

<a id="5-huong"></a>
## 5. Nguyễn Tiến Hưởng · 03 EDA và 04 Phân tích thống kê

### B1. Xác định mẫu phân tích

- Tạo bảng train qua ID. Với từng biến ghi số hợp lệ, thiếu, số dương và tỷ lệ dương trong phần thiếu. Phân biệt “No”, “chưa từng”, “không áp dụng” và thiếu nếu dữ liệu cho phép. Không suy đoán lý do thiếu.
- Mô tả 40 trường bằng kiểm kê A1. Quét đủ 38 biến ngoài hai trường tạo nhãn. Lưu screen.csv, levels.csv, V và q BH. Chỉ giới hạn tám biến ở mô hình chính D1. Với số dùng histogram, boxplot, trung vị và IQR. Với danh mục dùng số đếm và tỷ lệ. Sắp tuổi theo 13 mức thật, loại bỏ thứ tự chữ cái sai. Hai cột tạo nhãn chỉ phục vụ kiểm kê.
- Lưu `outputs/analysis/group_rates.csv` với `split,variable,level,n,positive,rate,missing_n`. Lưu riêng `age_smoking.csv` theo tuổi × bốn mức hút với n, số dương, tỷ lệ, CI Wilson 95%. Không suy ra bảng chéo bằng cách cộng các bảng biên.

### B2. Ba kiểm định chính theo phiếu đã có

| Câu hỏi và H0 | Phép kiểm | Độ lớn và nhóm mốc |
|---|---|---|
| Tỷ lệ tiền sử giống nhau ở bốn mức hút | χ² bảng 4 × 2 | Cramér’s V, OR từng mức so với Never smoked |
| Tỷ lệ tiền sử giống nhau ở hai mức vận động | χ² bảng 2 × 2 | Chênh điểm phần trăm, OR Yes so với No |
| Phân bố BMI giống nhau ở hai nhóm nhãn | Mann–Whitney U hai phía | Trung vị, IQR, tương quan hạng hai nhóm lấy nhóm dương trước |

1. Ghi rõ khi nào từng câu hỏi được đề xuất, dữ liệu nào đã xem. Phân tích hút thuốc đã được xem trước, không gọi kết quả đó là kiểm định xác nhận độc lập.
2. Dùng dòng đủ biến cho từng phép thử. Kiểm tần số kỳ vọng, nếu bảng 2 × 2 thưa dùng Fisher. Với bảng lớn thưa, báo vấn đề và dùng mô phỏng hoán vị có seed nếu cần. Mann–Whitney không tự chứng minh khác biệt trung vị khi hình dạng phân bố khác nhau.
3. Lưu p thô và p hiệu chỉnh Benjamini–Hochberg trong họ ba kiểm định, mức FDR 0,05. Tách riêng so sánh hậu nghiệm. Với n lớn, diễn giải chênh lệch và CI trước p. Ghi cách xử lý giá trị bằng nhau và p cực nhỏ.

### B3. Định lượng liên hệ và kiểm tra mô hình suy luận

- Với từng X, tạo một mẫu có đủ X, tuổi, giới và nhãn. Trên **cùng các dòng đó**, fit hai mô hình `logit P(Y=1) ~ X` và `logit P(Y=1) ~ X + C(AgeCategory) + C(Sex)` có hệ số chặn. Ghi mốc giới, tuổi, mức X. Không dùng trọng số cân bằng lớp hoặc pipeline dự đoán của Hưng để tính CI.
- Báo OR = exp(β), CI Wald 95% = exp(β ± 1,96 SE). Kiểm hội tụ, ô ít ca, phân tách hoàn hảo, khoảng quá rộng. Nếu ước lượng không ổn định, ghi không ước lượng được và trình bày số đếm thay vì công bố OR vô hạn. OR đo tỷ số odds, không diễn giải như tỷ số xác suất.
- Với BMI, vẽ tỷ lệ trên các khoảng trước. Nếu quan hệ trên log-odds gần tuyến tính, báo OR mỗi 5 kg/m². Nếu phi tuyến, dùng khoảng ở C1 và ghi mốc [18,5;25), hoặc spline có nút ghi rõ. Ghi quyết định dựa vào hình là khám phá.
- `outputs/analysis/effects.csv` gồm `question,split,sample,method,contrast,reference,n,positive,estimate,unit,ci_low,ci_high,p_raw,p_adj`. Không gán p của kiểm định tổng cho từng hệ số. Forest plot có trục OR log và đường mốc 1.

### B4. Ví dụ phụ về chuẩn hóa trong phụ lục

Đọc [bản đồ phát hiện](phat-hien-du-lieu.md) và chạy `python src/analysis/smoking.py`. Trong 308.077 dòng train còn 279.045 đủ tuổi, giới, tình trạng hút. Giữ bốn mức trong B2. Riêng đối chiếu này gộp hai mức đang hút. Không gộp người đã bỏ với người chưa từng hút.

| Nhóm | Số dương / n | Thô | Cùng cơ cấu tuổi và giới |
|---|---:|---:|---:|
| Chưa từng hút | 11.053 / 167.354 | 6,60% | 7,30% |
| Đã bỏ | 10.519 / 77.525 | 13,57% | 10,69% |
| Đang hút | 3.960 / 34.166 | 11,59% | 13,16% |

Tính tỷ lệ từng nhóm g trong tầng s = tuổi × giới. Lấy `w_s = n_s / 279045` chung, kiểm tổng bằng 1, rồi tính `R_g = Σ w_s × p_gs`. Sai số xấp xỉ dùng trọng số cố định, phương sai từng tỷ lệ chuẩn hóa là `Σ w_s² p_gs(1−p_gs)/n_gs`. Kiểm tra ô trống, báo n nhỏ nhất. Đối chiếu một tầng bằng tay.

Chênh đang hút trừ đã bỏ chuyển từ −1,98 sang +2,47 điểm phần trăm. Tỷ trọng ≥65 tuổi tương ứng 24,38% và 49,05%. Đang hút cao hơn ở 12/13 nhóm tuổi, ngoại lệ 80+. Vẽ hai đồ thị cạnh nhau và đánh dấu ngoại lệ. Không khẳng định đảo chiều ở mọi tầng hay bỏ thuốc gây bệnh. Thứ tự thời gian có thể ngược và khảo sát không giải quyết được. Phân tích tách hai mức đang hút và A4 là bước tiếp theo.

### B5. Khám phá bổ sung có giới hạn

| Câu hỏi | So sánh dự kiến | Kiểm tra giải thích khác |
|---|---|---|
| Giấc ngủ có dạng chữ U? | ≤5, 6, 7–8, 9, ≥10 giờ, mốc 7–8 | Xem từng đầu so với mốc sau hiệu chỉnh, số người ở hai đuôi và độ nhạy khi đổi biên |
| Uống rượu có liên hệ thô bất ngờ? | Yes với No, trình bày thiếu riêng | Phân tầng tuổi, giới, hút thuốc. Không suy diễn lượng uống hoặc phân biệt đã bỏ với chưa từng nếu biến không hỗ trợ |
| Liên hệ giữa vận động và tiền sử có thay đổi theo tuổi? | Chênh tỷ lệ trong từng nhóm, CI và số ca | So Logistic có và không có tương tác tuổi × vận động bằng kiểm định tỷ số hợp lý trên cùng mẫu, ghi thang đo |

Ghi cả kết quả yếu, không chọn biên để tạo hình mong muốn. Báo riêng họ phép thử khám phá. Viết `reports/sections/statistics.md` với một bảng hiệu ứng và một hình cho từng kết luận chính.

<a id="6-anh"></a>
## 6. Lê Đức Anh · 05 Luật kết hợp và 06 Phân cụm

### C1. Thiết kế giao dịch

1. Mỗi phản hồi train có nhãn là một giao dịch. Dùng tuổi 18–44, 45–64, ≥65 dựa trên nhóm gốc. BMI dùng <18,5, [18,5;25), [25;30), ≥30. Kiểm ba giá trị đúng biên. Giữ bốn mức hút, hoạt động thể chất và bốn trạng thái đái tháo đường. Ghi khoảng là lựa chọn phân tích.
2. Mỗi mục có dạng `biến=mức`. Tối đa một mục mỗi biến. Nếu thiếu thì bỏ riêng mục thuộc tính đó, giữ giao dịch trong N. Thêm mục `heart_history=1` chỉ cho dòng dương. Loại hai cột cấu thành nhãn, ID, cờ đầy đủ, tập chia. Xác nhận số giao dịch 308.077, số chứa đích 27.826.
3. Trước khi chạy toàn bộ, chọn 10 giao dịch đã ẩn ID để đếm bằng tay. Thử giao dịch âm không có mục đích, thiếu BMI và có tiền đái tháo đường. Khóa bảng khoảng và thứ tự mục cho cả hai thuật toán.

### C2. Đối chiếu Apriori và FP-Growth

- Cùng đầu vào Boolean, support tối thiểu 0,005, tối đa ba mục trong tập phổ biến, vế trái có một hoặc hai mục, vế phải duy nhất Y=1, lift > 1 trên train. Ngưỡng tương đương ít nhất 1.541 giao dịch chứa cả điều kiện và đích. Đo thời gian chuẩn bị riêng với thời gian khai phá trên cùng máy, ghi số lần chạy.
- Với tập có N phản hồi, a thỏa A, y dương và b vừa thỏa A vừa dương, tính `support=b/N`, `confidence=b/a`, `lift=(b/a)/(y/N)`. Kiểm `0 ≤ b ≤ min(a,y)`. Nếu a=0, confidence và lift không xác định. Không điền 0. Dùng số đếm nguyên để loại khác biệt do làm tròn.
- Xuất `apriori.csv`, `fpgrowth.csv` và `algorithm_comparison.csv` trong `outputs/mining/`. Sắp vế trái theo tên mục và so hiệu hai tập luật, số tập phổ biến, thời gian, sai số chỉ số. Nếu khác, kiểm mã hóa, support biên và độ dài trước khi giải thích. Nếu thiếu RAM, lấy cùng mẫu train cố định seed 42, công bố cỡ mẫu và đếm lại ứng viên trên toàn train. Không so thời gian khi đầu vào khác nhau.

### C3. Chọn luật có giá trị bổ sung và kiểm tra lại

1. Loại luật trùng. Với A∧B, tính `Δ = conf(A∧B) − max(conf(A),conf(B))`, kể cả khi luật đơn không qua ngưỡng lọc. Nếu Δ ≤ 0, lưu vào bảng đầy đủ và ưu tiên luật đơn khi trình bày. Nếu A là tuổi, ghi riêng chênh so với chỉ biết tuổi.
2. Trước khi đọc validation, lưu danh sách ứng viên train và lý do chọn. Đề xuất chọn tối đa năm luật có Δ dương cao nhất, hòa thì ưu tiên b lớn hơn rồi thứ tự tên. Giữ một luật đơn làm mốc. Nếu không đủ luật đạt, báo số thực tế.
3. Đếm lại trên toàn validation bằng đúng biên, kể cả khi support giảm. Báo confidence với CI Wilson 95%, lift và Δ từng tập, n thỏa, số ca. Ghi luật đổi chiều hoặc yếu đi. Không quay lại đổi ngưỡng sau khi xem validation. Lift cao không cho biết độ bao phủ.
4. `rules.csv` có `rule_id,antecedent,consequent,split,N,n_A,n_Y,n_AY,support,confidence,lift,delta,selected`. Người nhận phải tái tính được ba chỉ số từ bốn số đếm.

### C4. Chọn cụm độc lập với nhãn

- Tạo ma trận riêng chỉ gồm BMI, giờ ngủ, thứ bậc 13 mức tuổi từ 0 đến 12, mức hút, hoạt động thể chất. Thứ bậc tuổi không phải số tuổi thật. Fit trung vị và chuẩn hóa ba cột số trên train. One-hot hai biến danh mục có mức thiếu, xử lý mức chưa biết. Không đưa cả cân nặng, chiều cao cùng BMI vào khoảng cách.
- Với khoảng cách Euclid, kiểm đóng góp bình phương khoảng cách của từng khối trên 5.000 cặp hồ sơ train ngẫu nhiên seed 42. Ghi nếu một biến chi phối. Đối chứng tùy thời gian bằng chia từng khối one-hot cho √2 để chênh giữa hai mức có bình phương khoảng cách 1. Ghi cấu hình chính trước khi so.
- Chạy MiniBatchKMeans, k = 2…6, seed 21, 42, 84, `n_init=10`, `batch_size=2048`. Đánh giá silhouette trên cùng 3.000 dòng lấy không hoàn lại seed 42. Tính ba ARI từng cặp seed trên cùng các dòng train đã gán. Không so ID cụm trực tiếp giữa hai lần fit.
- Lưu `cluster_search.csv` gồm k, seed, inertia, silhouette, tỷ trọng cụm nhỏ nhất, ARI trung bình và thời gian. Quy tắc đề xuất chốt trước khi chạy là xét k có mọi cụm ≥3% train và ARI trung bình ≥0,70, chọn silhouette trung bình cao nhất. Nếu chênh ≤0,02 ưu tiên k nhỏ hơn. Nếu không đạt, báo cấu trúc chưa ổn định và chỉ minh họa ứng viên ARI tốt nhất. Không chọn theo độ chênh nhãn.
- Lưu bộ biến đổi và tâm cụm của seed 42 cho k đã chọn, cấu hình, hash và lý do chọn trong `cluster_meta.json`. Chỉ sau đó mới nối nhãn. Nếu thử Gower theo tài liệu [1], dùng mẫu nhỏ và báo chi phí ma trận n², tránh tính toàn bộ cặp trên 308.077 dòng.

### C5. Chân dung và đối chiếu

Dùng bộ biến đổi và tâm train để gán validation. Theo từng cụm ghi n, tỷ trọng, tuổi phổ biến, BMI và ngủ trung vị, tỷ lệ đang hút, ít vận động, thiếu từng biến. Ghi mẫu số riêng khi dùng giá trị quan sát. Chọn tên từ ít nhất hai đặc điểm lệch rõ so với toàn tập. Thêm số dương, tỷ lệ và so trong cùng nhóm tuổi nếu đủ ca. Không đặt tên mang nghĩa chẩn đoán. Lưu `clusters.csv` gồm `cluster_id,split,description,n,positive,rate` cùng các thống kê trên, hình hồ sơ và `reports/sections/mining.md`. Tổng n các cụm phải bằng n mỗi tập.

<a id="7-hung"></a>
## 7. Đỗ Duy Hưng · 07 Học máy

### D1. Dựng pipeline và kiểm rò rỉ

- Dùng đúng thứ tự `AgeCategory, Sex, BMI, SmokerStatus, PhysicalActivities, SleepHours, HadDiabetes, AlcoholDrinkers`. Loại `HadHeartAttack, HadAngina, heart_history, row_id, is_complete_case, split`. Không tự thêm luật dùng nhãn hoặc đặc trưng chọn sau khi xem test.
- Chuẩn hóa cách biểu diễn NA tại đầu vào. BMI, SleepHours điền trung vị, chuẩn hóa cho Logistic. Sáu biến còn lại điền mức thiếu riêng và one-hot bỏ qua mức mới. Giữ riêng tiền đái tháo đường và thai kỳ. Fit mọi bước có học trong từng fold bằng Pipeline và ColumnTransformer. Lưu ánh xạ cột mã hóa về biến gốc.
- Thử hồ sơ chuẩn, số thiếu, danh mục thiếu, mức lạ và tuổi có khoảng trắng. Kiểm `classes_` để lấy đúng cột lớp 1. Đối chiếu một dòng khi chạy lẻ và theo lô. Không cho app tự điền trung vị khác với pipeline.

### D2. Thí nghiệm và lựa chọn

| ID | Biến | Cấu hình dự kiến | Câu hỏi |
|---|---|---|---|
| M0 | 8 | DummyClassifier prior | AP có bằng tỷ lệ dương trên tập đánh giá? |
| M1 | Tuổi, giới | Logistic, C=1, mặc định | Mốc thông tin nhân khẩu học |
| M2 | 8 | Logistic, `C ∈ {0.1, 1.0}`, class_weight mặc định hoặc balanced | Sáu biến bổ sung và trọng số giúp gì? |
| M3 | 8 | Random Forest 200 cây, max_depth ∈ {8,16}, min_samples_leaf ∈ {5,30}, class_weight mặc định hoặc balanced | Quan hệ phi tuyến có cải thiện xếp hạng? |

1. Chốt `StratifiedKFold(3, shuffle=True, random_state=42)` và dùng cùng fold. Giá trị C trong mã là `[0.1, 1.0]`. Ghi AP từng fold, trung bình, độ lệch chuẩn, thời gian fit, tham số và cảnh báo hội tụ. Nếu máy hạn chế, thăm dò trên cùng mẫu phân tầng 60.000 dòng train seed 42 đã ghi trước, rồi fit lại cấu hình chọn trên toàn train.
2. Chọn siêu tham số theo AP trung bình CV cho từng cặp họ mô hình và trọng số. Nếu bằng nhau ưu tiên C nhỏ hơn, rừng nông hơn rồi lá lớn hơn. So sánh trên validation với ngưỡng 0,5 tham khảo. Để đo riêng giá trị sáu biến, so M1 với chính M2 C=1 mặc định trên cùng dòng, không thay đổi đồng thời thuật toán và số biến.
3. Chọn ứng viên tám biến M2/M3 theo AP validation. Khi AP bằng nhau đến sáu chữ số thập phân ưu tiên Logistic rồi mặc định. Nếu mô hình không vượt mốc, công bố thẳng kết quả. Lưu `outputs/modeling/cv.csv`, các hàng validation trong `metrics.csv` và bảng đối chứng. Không dùng accuracy làm mục tiêu chính.

### D3. Chốt ngưỡng và đóng băng

- Xét các điểm duy nhất trên validation, dự đoán dương khi `score >= threshold`. Tối đa `F2 = 5TP / (5TP + 4FN + FP)`. Nếu hòa ưu tiên recall cao, sau đó ngưỡng cao hơn. Bỏ điểm cuối đường PR không có ngưỡng tương ứng. So với 0,5 bằng số FP tăng và FN giảm hoặc ngược lại.
- Lưu `pipeline.joblib` cục bộ, `model_meta.json` gồm hash pipeline và nguồn, phiên bản, seed, tham số, thứ tự, kiểu, miền, ánh xạ mã hóa, lớp dương, thang điểm, ngưỡng chính xác, quy tắc hòa, hồ sơ ví dụ và điểm kỳ vọng. Mở lại pipeline từ đĩa và kiểm sai số điểm ≤10⁻⁸ cùng môi trường. Chỉ nạp mô hình do nhóm tạo và xác minh.
- Giao Đức bản đã khóa và Hoan kết quả A4. Ghi thời điểm khóa, phiên bản mã, các chỉ số và phân nhóm lỗi sẽ tính ở D4. Không fit thêm trên train + validation vì sẽ thay đổi điểm và ngưỡng.

### D4. Đánh giá cuối

Sau khi khóa, chạy một lượt trên test cho pipeline thắng. Lưu PR, ma trận nhầm lẫn với hàng là nhãn thật, cột là dự đoán, AP, ROC-AUC, precision, recall, F1, F2, ngưỡng, n, số dương, TP/FP/TN/FN. Kiểm tổng 66.017, TP + FN = 5.962, TN + FP = 60.055. Tính lại precision và recall từ bảng, trường hợp mẫu số 0 ghi NA. Phân tích FP/FN và recall theo ba nhóm tuổi C1 và giới, luôn kèm số ca. Không dùng test để điều chỉnh mô hình. Tạo lại slide từ kết quả đã lưu. Nếu phát hiện lỗi đánh giá, ghi rõ bản bị ảnh hưởng và giới hạn của lần chạy lại.

### D5. Bàn luận

Trong `reports/sections/modeling.md` giải thích chênh AP giữa M1 và M2, giữa Logistic và RF, ảnh hưởng trọng số, đánh đổi FP/FN, sai khác validation với test. Phân biệt khả năng xếp hạng, hiệu năng ở ngưỡng và độ hiệu chỉnh. Điểm dự đoán chỉ dùng minh họa phân loại tiền sử. Không gọi điểm là xác suất mắc bệnh tương lai.

<a id="8-duc"></a>
## 8. Trịnh Minh Đức · 08 SHAP và 09 Dashboard

### E1. Nối đúng phiên bản

Đọc `configs/data_contract.json` và `outputs/modeling/model_meta.json`. So hash, thứ tự cột, miền, lớp dương, ngưỡng và điểm hồ sơ mẫu với D3. Nếu khác phiên bản, ngừng phần dự đoán và hiển thị tệp nào cần tạo lại. Các trang có bảng hợp lệ vẫn xem được. Không huấn luyện khi người dùng mở app.

### E2. SHAP toàn cục

1. Lấy mẫu ngẫu nhiên 500 dòng validation seed 42, không cân bằng lại. Ghi số dương và tỷ lệ thiếu trong mẫu. Nếu cần nền, lấy 100 dòng train seed 42. Dùng bước biến đổi đã fit trong pipeline, không fit lại encoder.
2. Logistic dùng LinearExplainer trên biến đã biến đổi, giải thích decision_function theo log-odds. Kiểm sigmoid của tổng với điểm lớp 1. RF dùng TreeExplainer, ghi cấu hình, chiều mảng và lớp đã lấy. Xác định thang bằng so với đầu ra thật trước khi gắn nhãn cho biểu đồ.
3. Với mỗi dòng, cộng **có dấu** đóng góp của mọi cột mã hóa cùng biến gốc. Kiểm tổng trước và sau gộp. Xếp hạng tám biến bằng trung bình trị tuyệt đối của tổng theo từng dòng. Lưu `outputs/explain/global.csv` gồm `feature,mean_abs_shap,rank,n,split,unit,model_hash` và biểu đồ thanh ngang.
4. Kiểm `base + Σ SHAP` khớp đầu ra cùng thang trên mọi dòng. Mục tiêu sai số tuyệt đối ≤10⁻⁵. Nếu lệch, kiểm thứ tự cột, lớp, đơn vị, nền, phiên bản. Không tự cộng phần dư vào một biến. Lưu sai số tối đa và số dòng không đạt.

### E3. Hai ví dụ cục bộ và một đối chiếu

Lấy hai hồ sơ ở hai phía ngưỡng trong mẫu, ưu tiên gần phân vị 25 và 75 của điểm nếu phù hợp. Nếu mẫu chỉ có một phía, tìm thêm trên validation và ghi cách chọn. Lưu `examples.json` gồm tám giá trị, điểm nền, tám đóng góp có dấu, đơn vị, tổng, điểm lớp 1, ngưỡng, nhãn suy ra và mã phiên bản. Không lưu ID người trả lời trên app. Vẽ waterfall hoặc bảng tăng/giảm. Đối chiếu đóng góp hút thuốc theo tuổi với B4. Nếu khác chiều, kiểm nhóm tham chiếu, nền SHAP, tương quan giữa biến và số dòng. SHAP mô tả mô hình, không đo tác động can thiệp.

### E4. Thiết kế ba trang Streamlit

| Trang | Thành phần | Phép kiểm bắt buộc |
|---|---|---|
| Khảo sát 2022 | Luồng chọn mẫu, cỡ mẫu, lọc tuổi và hút, chế độ tỷ lệ thô/chuẩn hóa | Đối chiếu số dương và n với B1, B4. Tách tỷ lệ 9,03% toàn mẫu có nhãn khỏi biểu đồ train. Nếu thiếu bảng chéo thì ẩn lọc kết hợp |
| Luật và hồ sơ sức khỏe | Chọn luật, so train với validation, hiển thị support, confidence, lift, số ca. Chọn cụm xem đặc trưng so với toàn tập | Tính tay một luật từ bốn số đếm, kiểm một cụm với C5. Nếu ít quan sát, hiển thị số n và lưu ý độ bất định |
| Minh họa mô hình | Form tám trường, điểm lớp 1, ngưỡng, nhãn, thước đo test đã lưu, SHAP | So điểm với D3. SHAP tính sẵn nằm trong khu vực “Hồ sơ ví dụ”. Chỉ gắn giải thích với dữ liệu vừa nhập khi tính thật trên đúng hồ sơ |

Tuổi dùng danh sách có thứ tự. Mức danh mục lấy từ schema và ánh xạ tiếng Việt hai chiều, giữ nguyên chuỗi gốc cho pipeline. BMI có đơn vị kg/m², hữu hạn và >0. Ngủ nguyên 1–24 giờ. Cho phép để trống, chuyển sang mã thiếu đúng pipeline. Không dùng 0 thay NA. Nếu không nhập trường nào, hướng dẫn nhập hoặc dùng ví dụ. Tắt kết quả cũ khi form đổi. Bộ lọc rỗng hiển thị “Không có quan sát”. Không lưu lịch sử hồ sơ nhập.

### E5. Kiểm thử và demo

- Kiểm hồ sơ chuẩn, thiếu số, thiếu danh mục, số ngoài miền, lọc không còn dòng, hai phía ngưỡng và điểm bằng ngưỡng bằng kiểm thử hàm. Thay thử metadata trong môi trường kiểm thử để xác nhận app phát hiện sai phiên bản. Không sửa mô hình gốc.
- Viết `app/streamlit_app.py`, `reports/sections/dashboard.md` và `reports/slides/demo.md`. Chạy từ thư mục gốc bằng `python -m streamlit run app/streamlit_app.py` khi app đã có. Ghi kết quả chạy máy thứ hai, không tự đánh dấu nếu chưa có người thử.
- Kịch bản 180 giây gồm 0–45 giây giới thiệu mẫu và so sánh bệnh kèm, 45–95 giây xem luật và cụm, 95–150 giây nhập hồ sơ và so điểm với ngưỡng, 150–180 giây giải thích SHAP và giới hạn. Chuẩn bị ảnh tĩnh dự phòng đúng phiên bản.

## 9. Công cụ, lệnh chạy và khả năng tái tạo

### Lệnh đã có trong dự án

Chạy PowerShell tại thư mục gốc. Chỉ tạo môi trường nếu chưa có. Chỉ chạy lại chuẩn bị dữ liệu khi cần tái tạo hoặc kiểm tra đầu vào. Kiểm dung lượng trước khi ghi.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/data/prepare.py
.venv\Scripts\python.exe src/analysis/smoking.py
```

### Các lệnh dự kiến cần triển khai

Đây là **giao diện đề xuất**, chưa xác nhận có thể chạy. Khi hoàn thành từng phần, ghi lệnh thực vào README và thay trạng thái trong nhật ký. Dùng `python` trong môi trường ảo hoặc thay bằng `.venv\Scripts\python.exe`.

| Thứ tự | Lệnh đề xuất | Điều kiện và kết quả |
|---|---|---|
| 1 | `python -m src.analysis.statistics` | A3 → B1–B5, nhóm tỷ lệ và hiệu ứng |
| 2a | `python -m src.mining.rules` | A3 → C1–C3, hai thuật toán, luật đã đối chiếu |
| 2b | `python -m src.mining.clusters` | A3 → C4–C5, lựa chọn k và bảng hồ sơ |
| 2c | `python -m src.modeling.train` | A3 → D1–D3, CV, lựa chọn, pipeline và metadata. Không đọc test để đánh giá |
| 3a | `python -m src.analysis.sensitivity` | B3, B4 và D3 → A4 |
| 3b | `python -m src.explain.explain` | D3 → E1–E3 |
| 4 | `python -m src.modeling.evaluate` | Chỉ sau biên bản khóa, lưu đánh giá cuối. Tách khỏi chạy mặc định và kiểm thử |
| 5 | `python -m streamlit run app/streamlit_app.py` | E4–E5, đọc kết quả đã lưu |

Môi trường gốc đã có pandas, NumPy, scikit-learn, PyArrow trong requirements. Khi triển khai, thử tương thích SciPy, statsmodels, mlxtend, matplotlib, joblib, SHAP, Streamlit và công cụ kiểm thử. Chỉ ghim phiên bản đã cài và chạy thành công. Đối chiếu cài đặt bằng `python -m pip check`. Không tự động đưa `data.zip`, CSV gốc, dữ liệu từng dòng, mô hình nhị phân hoặc môi trường ảo vào commit.

## 10. Báo cáo, bài báo đối chiếu và slide

### 10.1. Tổ chức báo cáo theo phát hiện

1. Hoan viết câu hỏi, phạm vi, nguồn, nhãn, luồng mẫu, chất lượng, giới hạn và quy tắc đánh giá. Đưa bảng 40 biến đầy đủ vào phụ lục.
2. Hưởng mở bằng xếp hạng 38 biến, đi từ số đếm theo tuổi đến bệnh kèm, mất răng, vận động và sức khỏe tinh thần. Hoan kiểm tra thay đổi theo mẫu số và độ nhạy.
3. Đức Anh đi từ một luật đơn đến luật hai điều kiện, kiểm lại validation, sau đó trình bày nhóm không dùng nhãn và giới hạn ổn định.
4. Hưng trình bày phần thông tin tăng thêm từ sáu biến, so phương pháp và chi phí đánh đổi ở ngưỡng. Minh Đức đối chiếu với SHAP và demo. Hoan kết luận theo ba câu hỏi mục 3.1, nêu phát hiện yếu và điều chưa thể suy ra.
5. Gắn từng con số với tệp nguồn và phiên bản. Mẫu một dòng trong `reports/findings.csv` gồm `id,question,owner,split,filter,n,positive,estimate,uncertainty,alternative,check,limitation,source,figure,slide,status`. Không đưa số liệu minh họa vào bảng kết quả thật.

### 10.2. Dùng [bảy bài tham khảo](tai-lieu-tham-khao.md)

| Người đọc | Bài theo thứ tự trong danh mục | Điều phải đối chiếu trước khi trích |
|---|---|---|
| Hoan và Hưng | [7] XGBoost, BRFSS 2022 | Định nghĩa đích, mẫu thiếu, biến, cách chia, cân bằng, metric. Chỉ so số trực tiếp nếu tương thích |
| Đức Anh | [1], [2], [4] | Khoảng cách dữ liệu hỗn hợp, cách đánh giá cụm và cách liên hệ nhãn sau phân cụm. Nêu khác biệt giữa ECG và khảo sát |
| Hưởng và Minh Đức | [5] | Cách trình bày biến sức khỏe và SHAP, phân biệt bệnh đích và năm khảo sát |
| Hưng | [3], [6] | Chọn biến và ensemble, vị trí chọn biến trong CV, khả năng so sánh với tám biến cố định |

Ghi trang, bảng hoặc mục phương pháp đã đọc, điểm áp dụng và điểm không tương thích. Nếu chỉ tiếp cận tóm tắt, nêu rõ giới hạn đó. Đối chiếu định nghĩa khảo sát bằng nguồn CDC trong danh mục. Không ghi đã tái lập thuật toán chỉ vì có trích bài.

### 10.3. Khung 20 slide

| Slide | Người trình bày | Minh chứng cần có |
|---|---|---|
| 1–3 | Hoan | Câu hỏi, định nghĩa nhãn, luồng mẫu, phần bị loại nếu xóa thiếu |
| 4–6 | Hưởng và Hoan | 38 biến, tuổi × giới, sức khỏe tự đánh giá |
| 7–11 | Hưởng | Bệnh đi kèm, mất răng, đi lại, thể chất × tinh thần, ngủ |
| 12–14 | Đức Anh | Hai thuật toán, luật trên validation và cụm |
| 15–17 | Hưng | So sánh mô hình, đối chứng nhóm biến trên train, lỗi theo tuổi |
| 18–19 | Minh Đức | SHAP toàn cục và cục bộ |
| 20 | Hoan | Kết luận và giới hạn |

<a id="11-nghiem-thu"></a>
## 11. Kiểm tra trước khi nộp

- [ ] **Cuối tuần 1.** Cả nhóm khớp hash, số dòng, n từng lớp, mẫu số và schema. Chạy được ví dụ đọc train. Mọi giả thuyết có trạng thái đã xem hay chưa xem dữ liệu.
- [ ] **Cuối tuần 2.** Có biểu đồ và bảng thật, hai thuật toán dùng cùng giao dịch, ba mô hình có mốc so sánh, app thử không lẫn dữ liệu giả.
- [ ] **Cuối tuần 3.** Có kiểm tra độ nhạy, bảng hiệu ứng và CI, danh sách luật khóa, ARI và silhouette, pipeline và ngưỡng khóa, đối chiếu SHAP. Có người kiểm lại trước khi mở test.
- [ ] **Cuối tuần 4.** Một lần đánh giá cuối đã lưu, số đếm khớp, từng kết luận truy được đến tệp, dashboard chạy trên máy thứ hai, slide và báo cáo dùng cùng phiên bản.
- [ ] **Bàn giao Git.** Xem `git status --short`, `git diff --check` và danh sách file sẽ commit. Kiểm cả file mới chưa được theo dõi. Người khác chạy từ README và số liệu lưu, tránh vô tình chạy lại test.

| Sự cố | Xử lý trước khi tiếp tục |
|---|---|
| Hash, nhãn, số dòng thay đổi | Hoan kiểm nguồn và thứ tự, xác định đầu ra mất hiệu lực. Không ghép kết quả hai phiên bản |
| Bảng có số dương lớn hơn n, tổng sai | Kiểm nối nhiều-nhiều, bộ lọc, cờ thiếu, đơn vị phần trăm. Tạm ẩn hình liên quan |
| OR không hội tụ hoặc cụm không ổn định | Báo giới hạn và số đếm. Không đổi ngưỡng để lấy kết quả đẹp |
| Chênh điểm app hoặc tổng SHAP | Kiểm hash, cột lớp 1, NA, encoder và thang điểm. Chỉ mở lại khi khớp |
| Validation yếu hoặc test giảm | Ghi kết quả, phân tích giới hạn. Không chọn lại mô hình dựa trên test |
| Thiếu thời gian | Giữ A1–A5, B1–B4, C1–C5, D1–D5, E1–E5. Rút B5 và đối chứng tùy chọn, ghi việc còn thiếu |

<a id="12-nhat-ky"></a>
## 12. Nhật ký tiếp nối

**Mốc lập kế hoạch.** Trạng thái dưới đây phản ánh các bằng chứng đã có, không phải xác nhận hoàn thành toàn bộ công việc của từng thành viên.

| Mã | Trạng thái | Bằng chứng và việc tiếp |
|---|---|---|
| A1–A3 | Đã có dữ liệu và chương trình chuẩn bị | `src/data/prepare.py`, CSV tổng hợp, Parquet, tập chia và schema. Đối chiếu lại khi đổi nguồn hoặc máy |
| B4 | Đã chạy phân tích mẫu trên train | `src/analysis/smoking.py`, [kết quả](phat-hien-du-lieu.md). Cần lưu bảng, hình và kiểm nhạy |
| Dùng chung | Bản nháp | `src/common.py` chưa nghiệm thu. Rà cách đọc tập và biểu diễn NA trước khi dùng cho thống kê và ML |
| A4–A5, B1–B3, B5, C, D, E | Chưa nghiệm thu | Làm song song từ A3, theo lịch và phụ thuộc. Chưa có bằng chứng khóa mô hình hoặc kết quả test trong các đầu ra hiện tại |

**Mẫu ghi thêm sau mỗi phiên thay đổi dự án**

| Ngày, người, mã việc | Đầu vào, phiên bản, tập | Việc đã làm và lệnh | Đầu ra và phép kiểm | Vấn đề còn mở, người nhận, bước tiếp |
|---|---|---|---|---|
| … | … | … | … | … |

**Mẫu biên bản D3 trước đánh giá cuối** · Ngày giờ … · người chạy … · người kiểm … · Git … · hash nguồn … · hash pipeline … · AP validation … · ngưỡng đầy đủ … · hướng so sánh … · lớp dương … · nhóm lỗi định trước … · tình trạng test … · tệp kết quả dự kiến …

Khi thay đổi kế hoạch, tăng phiên bản đầu tệp, ghi quyết định cũ, quyết định mới, lý do và đầu ra cần chạy lại. Giữ lịch sử những thí nghiệm không thành công để nhóm có thể giải thích quá trình ra quyết định.

### Bàn giao ngày 20/12/2026 · Kết quả thực hiện A1–E5

Bản ghi này cập nhật trạng thái mục 12, giữ nguyên thiết kế thí nghiệm phía trên. Các lệnh đã thực hiện và cách dùng bản nộp nằm ở [README](../README.md). Người thực hiện các lần chạy là Codex theo yêu cầu của Hoan. Tên thành viên dưới đây chỉ phạm vi phụ trách. Chưa có xác nhận tái lập độc lập của thành viên khác.

| Phần | Bằng chứng kiểm tra | Trạng thái |
|---|---|---|
| Hoan · A1–A5 | Đối chiếu hai CSV, 9 tổ hợp nhãn và lỗi ngoài miền. Môi trường Python 3.13.9 thứ hai trên cùng máy tái tạo đúng SHA-256 của Parquet, tập chia, hợp đồng. Đã có sensitivity.csv, báo cáo và slide. | Đã kiểm tự động |
| Hưởng · B1–B5 | Ba kiểm định BH, OR, chuẩn hóa và độ nhạy, phân tích giấc ngủ, rượu bia và tương tác vận động. Kết quả hút thuốc là khám phá. | Đã chạy trên train |
| Đức Anh · C1–C5 | 354 tập mục và 39 luật trùng số đếm. Năm luật đôi còn Δ dương trên validation. Hai cụm được chọn trước khi nối nhãn, silhouette 0,197. | Đã chạy |
| Hưng · D1–D5 | CV phân tầng 60.000 dòng, fit 308.077 dòng. Random Forest 200 cây, độ sâu 16, lá 30, không trọng số. Kiểm mẫu và khóa trước khi chấm. | Đã đánh giá test một lần, không mở lại |
| Minh Đức · E1–E5 | TreeSHAP 500 hồ sơ, sai số cộng tối đa 2,22 × 10⁻¹⁵. AppTest ba trang, form thiếu/sai, bộ lọc rỗng, điểm mẫu, hash sai và kiểm ngưỡng. Giải nén gói không có CSV gốc, Streamlit trả HTTP 200 trong hai môi trường cùng máy. | Đạt kiểm thử tại máy thực hiện |

**Biên bản khóa D3.** Mốc kiểm tự động 01:06:46 ngày 20/12/2026 giờ Hà Nội, đánh giá cuối 01:07:14. Git cơ sở 834b0fa có thay đổi cục bộ. SHA-256 nguồn chính 9c5be2d641c60b63d395cb374581e4a691dbfe3cf0258dc437535b79e7a30a79. SHA-256 pipeline de8e54956d9365d0584badde8d8f478a06f7587cc1b38043d26e0ea38aff10ad. AP validation 0,2674688209. Lớp dương 1 khi điểm ≥ 0,08949624743313683. Dự kiến tính AP, ROC-AUC, PR, precision, recall, F1, F2, ma trận nhầm lẫn và lỗi theo tuổi, giới. [Kiểm trước test](../outputs/modeling/preflight.json) · [Kết quả cuối](../outputs/modeling/evaluation.json). Kiểm trước test được tự động hóa, chưa có người thứ hai ký xác nhận.

**Tái tạo và kiểm tra chất lượng ở bản 1.0 (lịch sử).** Phiên bản và tham số ghi ở JSON từng phần. Sau khi chạy, mã thí nghiệm được định dạng lại và kiểm tra tương đương cây cú pháp, xem [mã kiểm tra trước và sau](../reports/source_format.json). Biểu đồ, báo cáo 19 trang và slide 14 trang lấy từ cùng bộ kết quả. Kiểm tra liên kết, cấu trúc CSV và nội dung PDF đã qua. ZIP có danh sách SHA-256 và pipeline cho demo, không kèm dữ liệu gốc. Hai ví dụ SHAP tính sẵn độc lập với hồ sơ nhập. [Bảng phát hiện](../reports/findings.csv) · [Kịch bản](../reports/slides/demo.md).

**Còn dành cho nhóm.** Một thành viên khác giải nén và thử theo README trên máy thứ hai, đối chiếu một tỷ lệ, một luật, một cụm và điểm mẫu. Cả nhóm tổng duyệt, xác nhận danh tính và định dạng nộp theo yêu cầu giảng viên. Không chạy lại test để tổng duyệt. Chưa đẩy GitHub hay gửi bài.

### 20/12/2026 · Bản 1.1 · Mở rộng khám phá trên train

- Hoan và Hưởng, B1–B5. Bản 1.0 ưu tiên tám biến và một ví dụ hút thuốc. Theo yêu cầu mở rộng phạm vi đề tài, bản 1.1 quét 38 trường ngoài hai cột tạo nhãn trên 308.077 dòng train, giữ ví dụ cũ trong phụ lục. Không thay nguồn, cách chia hoặc nhãn.
- Sau statistics, chạy lần lượt các mô-đun src.analysis.discover, robustness, atlas, blocks và check_exploration theo README. Kiểm tổng theo biến, bảng chéo, chuẩn hóa, hồi quy, đối chứng mẫu và 12 hình. Hưng so nhóm biến bằng Logistic ngoài fold trên train sau khám phá. Giữ nguyên mô hình chính và kết quả test đã khóa.
- Đức Anh giữ luật và cụm trên validation. Minh Đức cập nhật 12 chủ đề trên dashboard. Hoan đồng bộ báo cáo 27 trang, 20 slide, bảng truy nguồn và kịch bản. Kiểm bằng src.check_app, dựng lại bằng src.publish và src.package. Nhóm còn cần tổng duyệt trên máy trình chiếu.

### 20/12/2026 · 1.2 · A6–E6

Theo yêu cầu mở rộng, thay giới hạn 8 biến và 3–5 phát hiện bằng quét 38 trường, đối chứng chọn biến, nhóm con và nhiều thuật toán. Lịch bốn tuần giữ theo vai trò A–E. Tạo các đầu ra mới riêng, giữ nguyên các tệp cũ. Mục 10 và nghiệm thu phần trình bày hoãn đến khi có yêu cầu.

#### Nhật ký chạy A6–E6 · 20/12/2026

Git cơ sở 834b0fa, có sửa cục bộ. Giữ hash dữ liệu và pipeline ở biên bản D3. Xem [lệnh chạy](../README.md), metadata run.json trong từng thư mục và [hash kiểm tra](../outputs/research/integrity.json). Đầu ra chỉ dùng cho khám phá. Không thay đổi thí nghiệm đã khóa.

- A6, B6. Fisher và BH theo từng họ cho cờ thiếu và cho 40 nhóm. Quét trên 215.653 dòng, kiểm tra nội bộ trên 92.424 dòng. Chia phân tầng, seed 42. Dùng các mức rời rạc cố định trong src/research/models.py. Mức thiếu không tạo điều kiện. Mỗi bộ biến giữ ô từ 800 người tối đa hóa tỷ lệ trừ tỷ lệ nhóm cha mạnh nhất. Cha là tập bỏ một điều kiện và có thể gồm dòng thiếu điều kiện đó. Khi đối chiếu, loại dòng thiếu và so trực tiếp với các mức khác. Mỗi cỡ chọn 20 nhóm cha khác nhau, một biến có mặt tối đa sáu lần. Giữ ba kết quả q ≥ 0,05. Đây là đối chiếu nội bộ vì toàn train từng dùng cho EDA.
- B6. Với 20 cặp, ô 11 thỏa cả hai điều kiện, ô 00 không thỏa điều kiện nào. Tính R11 − R10 − R01 + R00 kèm CI Wald 95%. Chuẩn hóa theo tuổi và giới, bỏ biến đã có trong cặp, giữ tầng đủ 20 quan sát từng ô và dùng tỷ trọng gộp. BH riêng từng họ 20 phép. Thay đổi mẫu có thể ảnh hưởng chênh lệch. Không suy luận can thiệp.
- C6. One-hot 24 trường, mức thiếu riêng. So ba thuật toán, k từ 2 đến 5, ba lần lấy mẫu. Ward k=2 thắng theo silhouette với điều kiện ARI ≥ 0,5 và tỷ trọng tối thiểu 5%. ARI 0,517 và tỷ trọng nhỏ nhất 5,05% sát ngưỡng. Kiểm cả Gaussian mixture k=2 có ARI 0,897. Không gán ý nghĩa bệnh học cho cụm.
- D6. Mẫu 60.000 dùng ba fold ngoài, tất cả biến số được phân khoảng cố định nên E2 không trùng tiền xử lý mô hình gốc. L1 dùng C=0,01 rồi khớp lại Logistic. E7 loại theo tổng trị tuyệt đối hệ số nhóm one-hot, kiểm 38, 30, 22, 14, 8 biến với ba fold trong. E8 chọn theo tổng trung bình trị tuyệt đối SHAP của từng cột mã hóa trong fold học. E9 thêm tuổi × giới, tuổi × đái tháo đường, thể chất × tinh thần và đi lại × hoạt động. E10 bỏ riêng từng nhóm. So thêm năm cấu hình toàn train, gồm hai đối chứng về thiếu. Mẫu 60.000 nằm trong toàn train nên không xem hai lần chạy là xác nhận độc lập.
- E6. Tính SHAP tuyến tính theo log-odds với nền là trung bình fold học, kiểm tổng trên fold ngoài. Khi giải thích, cộng đóng góp trong cùng biến trước khi lấy trị tuyệt đối. Hoán vị đồng thời các cột một biến năm lần. Đã chạy src.research.verify và src.check_app, gồm trang mở rộng, 38 biến, bộ lọc nhóm. Không cập nhật slide, ZIP hoặc báo cáo. Khi tiếp tục ưu tiên độ nhạy theo cách phân khoảng và xác thực ngoài BRFSS 2022 nếu có dữ liệu tương thích.

### 20/12/2026 · 1.2.1 · Hoan và nhóm · Báo cáo

Theo yêu cầu mới, tiếp tục báo cáo sau giai đoạn tạm dừng ở bản 1.2. Chỉ dựng lại reports/report.md và reports/report.pdf bằng python -m src.publish từ các bảng có sẵn sau kiểm tra src.research.verify. Bổ sung nhóm con, tương tác, phân cụm, chọn biến, so thuật toán, độ nhạy toàn train và SHAP tuyến tính. Giữ nguyên D3, không chạy lại test. Slide và ZIP không thuộc đợt cập nhật này.

#### 20/12/2026 · B6 · Heatmap liên hệ

Chạy `python -m src.analysis.heatmaps` trên 308.077 dòng train, chia khoảng theo discover, bỏ thiếu riêng từng cặp. [Ma trận đầy đủ](../outputs/analysis/heatmaps/all38.png) sắp theo phân cụm phân cấp dựa trên 1 − V. [Mười biến nổi bật](../outputs/analysis/heatmaps/top10.png) xếp theo V với nhãn. [Bảng nguồn](../outputs/analysis/heatmaps/pairs.csv) chứa 703 cặp đặc trưng và 38 cặp với nhãn. Đối chiếu 38 giá trị với variable_index.csv. Hai hình có giới hạn thang màu riêng. Không đổi mô hình hay tập chia.

#### 20/12/2026 · B6 và E6 · Biểu đồ theo câu hỏi

Chạy `python -m src.analysis.stories` từ các bảng tổng hợp đã lưu. [Biểu đồ và bảng nguồn](../outputs/analysis/stories) gồm số ca so với tỷ lệ ở tuổi 18–44, tuổi theo số bệnh kèm, so sánh sức khỏe tinh thần trước và sau chuẩn hóa, tỷ lệ bỏ sót và báo nhầm. Ba hình đầu dùng train. Hình cuối chỉ đọc các số đếm đã khóa trong errors.csv, không chấm lại test. Trang Khảo sát mở bằng so sánh hai mẫu số. Kiểm tra bằng `python -m src.check_app`.
