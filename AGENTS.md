# Hướng dẫn dự án phân tích bệnh tim

## Đợt mở rộng 1.2 · ưu tiên so với lịch và tiêu chí cũ

Giữ nguyên tên đề tài. Theo cập nhật 1.2.1, tiếp tục báo cáo PDF và Markdown với kết quả 1.2. Vẫn tạm dừng slide và ZIP. Tám biến chỉ ràng buộc demo và mô hình đã khóa. Khám phá đủ 38 trường ngoài hai cột tạo nhãn. Không mở lại test. Lưu riêng kết quả trong `outputs/research/`. Không chọn phát hiện theo kỳ vọng hoặc ép đủ số kết quả có ý nghĩa.

- Hoan · A6 — kiểm tra 38 biến, liên hệ giữa thiếu dữ liệu và nhãn, đối chiếu mẫu số, hash, kiểm thử tích hợp.
- Hưởng · B6 — sàng lọc 703 cặp và 8.436 bộ ba, xếp hạng theo chênh lệch so với tập con, BH, CI, phân tầng, tương tác và biểu đồ.
- Đức Anh · C6 — khai phá nhóm con, so sánh ba thuật toán phân cụm trên cùng mẫu, kiểm độ ổn định, mô tả nhãn sau khi fit.
- Hưng · D6 — chạy E0–E10, so sánh bảy thuật toán trên cùng fold, chọn biến trong fold và đo tổn thất khi bỏ nhóm.
- Minh Đức · E6 — đối chiếu SHAP, hoán vị và hệ số, tích hợp các bảng và hình mới lên dashboard, kiểm thử bộ lọc.

Dùng toàn train cho sàng lọc mô tả. Chia nội bộ để đối chiếu nhóm con, ghi rõ train từng được xem. Dùng mẫu phân tầng 60.000 dòng train seed 42 cho ML, ba fold ngoài giống nhau. E0 prior, E1 tuổi và giới, E2 tám biến, E3 đủ 38, E4 hạn chế biến có thể phản ánh chăm sóc sau chẩn đoán, E5 MI, E6 L1, E7 loại đệ quy CV, E8 SHAP, E9 tương tác, E10 bỏ từng nhóm. Dùng AP ngoài fold làm chính, ROC-AUC và Brier bổ sung. So sánh cả mô hình yếu hơn. Kết quả mới chỉ dùng nghiên cứu trong mẫu.

## Bắt buộc trước mọi công việc trong repo

Đọc kỹ toàn bộ [kế hoạch dự án](docs/ke-hoach-du-an.md) bản hiện tại trước khi làm bất kỳ việc nào, kể cả tiếp tục phiên cũ, sửa tài liệu, chạy thử, review và bàn giao. Đọc lại sau khi đổi nhánh hoặc kế hoạch thay đổi. Không dùng bản tóm tắt thay cho tệp gốc. Làm theo mục 0, đối chiếu nhật ký mục 12 và phiếu thành viên liên quan. Nếu thiếu tệp, tìm lại đúng bản trong Git trước khi triển khai công việc phụ thuộc. Khi thay đổi dự án, cập nhật bằng chứng và phần còn lại trong nhật ký.

Nhóm thực hiện đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”** cho môn Khai phá và phân tích dữ liệu.

Nhóm dùng BRFSS 2022 để trả lời ba câu hỏi. Những đặc điểm nào liên quan đến tiền sử bệnh tim trong mẫu khảo sát? Những tổ hợp đặc điểm và nhóm hồ sơ nào xuất hiện trong dữ liệu? Từ tám thông tin dễ cung cấp, mô hình phân biệt người tự báo cáo có tiền sử bệnh tim tốt đến đâu?

## 1. Thống nhất đầu vào và nhãn trước khi phân tích

Mỗi dòng là một phản hồi khảo sát. Hai CSV nguồn nằm trong `data/raw/` và có cùng 40 cột. Đối chiếu từng giá trị theo thứ tự dòng cho thấy bản `no_nans` trùng với phần đủ cả 40 trường của bản `with_nans`. Nối hai tệp sẽ đếm lặp 246.022 phản hồi. Chỉ lấy bản đầy đủ sẽ bỏ 44,73% số phản hồi ban đầu. [Bộ dữ liệu Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data) · [Thiết kế khảo sát, codebook và tài liệu CDC 2022](https://www.cdc.gov/brfss/annual_data/annual_2022.html)

| Tệp | Phản hồi | Nhãn 1 | Nhãn 0 | Nhãn chưa xác định | Vai trò |
|---|---:|---:|---:|---:|---|
| `data/raw/heart_2022_with_nans.csv` | 445.132 | 39.751 | 400.360 | 5.021 | Nguồn chính cho cả nhóm |
| `data/raw/heart_2022_no_nans.csv` | 246.022 | 21.616 | 224.406 | 0 | Đối chiếu độ nhạy khi chỉ giữ phản hồi đầy đủ |

Nhóm dùng **`heart_history`** làm nhãn. Hai câu hỏi thành phần là đã từng được thông báo bị nhồi máu cơ tim (`HadHeartAttack`) và đau thắt ngực hoặc bệnh mạch vành (`HadAngina`). Áp dụng quy tắc của biến dẫn xuất `_MICHD` trong BRFSS. [CDC, mục Chronic Health Conditions](https://www.cdc.gov/brfss/annual_data/2022/pdf/2022-calculated-variables-version4-508.pdf)

| HadHeartAttack và HadAngina | heart_history | Cách dùng |
|---|---:|---|
| Ít nhất một câu là Yes, kể cả khi câu kia thiếu | 1 | Giữ cho phân tích theo nhãn |
| Cả hai là No | 0 | Giữ cho phân tích theo nhãn |
| Một No và một ô thiếu, hoặc cả hai thiếu | NA | Giữ trong kiểm kê chất lượng, loại khi cần nhãn |

Mẫu có nhãn gồm **440.111 phản hồi, 9,03% dương tính**. Tỷ lệ này dùng mẫu số là số phản hồi xác định được nhãn. Hai CSV không có trọng số, tầng và cụm chọn mẫu của BRFSS. Các tỷ lệ, ước lượng và khoảng tin cậy trong BTL mô tả mẫu Kaggle. Khảo sát ghi nhận tiền sử tự báo cáo tại một thời điểm. Toàn bộ báo cáo và dashboard phải gọi đầu ra là **điểm phân loại tiền sử bệnh tim**. Dữ liệu này không xác định được nguy cơ mắc mới trong 5–10 năm hay chiều nhân quả. [Tài liệu khảo sát BRFSS 2022](https://www.cdc.gov/brfss/annual_data/annual_2022.html)

## 2. Một người phụ trách từng phần

| Thành viên | Trách nhiệm, thư mục sở hữu | Người nhận bàn giao | Kế hoạch cá nhân |
|---|---|---|---|
| Nguyễn Tiến Hoan | Dữ liệu, nhãn, tập chia, điều phối báo cáo. `src/data/`, `data/`, `configs/` | Cả nhóm nhận dữ liệu và quy ước | [Hoan](docs/01-nguyen-tien-hoan.md) |
| Nguyễn Tiến Hưởng | EDA và thống kê. `src/analysis/`, `outputs/analysis/` | Đức nhận bảng biểu, Hoan nhận diễn giải | [Hưởng](docs/02-nguyen-tien-huong.md) |
| Lê Đức Anh | Apriori, FP-Growth và phân cụm. `src/mining/`, `outputs/mining/` | Đức nhận luật và chân dung cụm | [Đức Anh](docs/03-le-duc-anh.md) |
| Đỗ Duy Hưng | Mô hình, ngưỡng quyết định, đánh giá. `src/modeling/`, `outputs/modeling/` | Đức nhận pipeline, schema và số liệu | [Hưng](docs/04-do-duy-hung.md) |
| Trịnh Minh Đức | SHAP, dashboard và demo. `src/explain/`, `outputs/explain/`, `app/` | Cả nhóm nhận ứng dụng chạy cục bộ | [Đức](docs/05-trinh-minh-duc.md) |

## 3. Chín bước và tiêu chí hoàn thành

**Trọng tâm là phát hiện từ dữ liệu.** Chọn 3–5 câu hỏi xuyên suốt báo cáo và dashboard. Mỗi phát hiện cần có số liệu ban đầu, cách kiểm tra giải thích khác, độ lớn chênh lệch, giới hạn và lệnh tái tạo. Xem [bản đồ phát hiện và các đối chứng](docs/phat-hien-du-lieu.md). Giữ cả kết quả trái kỳ vọng và phân biệt phân tích khám phá với giả thuyết đã chốt trước.

| Bước | Việc cần làm | Dấu hiệu hoàn thành |
|---|---|---|
| 01 · Hiểu dữ liệu | Kiểm tra đơn vị quan sát, nguồn, 40 cột, đơn vị đo, thời điểm câu hỏi, giá trị thiếu và phân bố nhãn. | [Từ điển 40 thuộc tính](docs/tu-dien-du-lieu.md) đi cùng bảng kiểm kê từng cột và đối chiếu số dòng ở mục 1. |
| 02 · Tiền xử lý | Gắn ID theo dòng nguồn, tạo nhãn, lập danh sách biến, chia tập. Tách cách xử lý thiếu cho EDA, khai phá và ML. | Tái tạo được tập chia. Biết bao nhiêu dòng bị loại và vì sao. Các phép học từ dữ liệu chỉ được fit bằng phần train tương ứng. |
| 03 · EDA | Xem phân bố và mức thiếu của từng biến. Khảo sát 38 biến ngoài hai cột tạo nhãn. Tách tuổi và giới, so sánh bệnh đi kèm, sức khỏe tự đánh giá, hạn chế chức năng và những liên hệ thay đổi sau chuẩn hóa. | Mỗi hình có câu hỏi, đơn vị, mẫu số và một nhận xét bằng lời. |
| 04 · Thống kê | Đăng ký trước giả thuyết, kiểm định liên hệ, đo độ lớn và ước lượng odds ratio (OR) thô/hiệu chỉnh. | Có nhóm tham chiếu, CI 95%, cách xử lý nhiều phép thử, số dòng thực tế và hạn chế khảo sát. |
| 05 · Luật kết hợp | Chạy Apriori và FP-Growth trên cùng tập giao dịch và ngưỡng. Tìm luật có vế phải là `heart_history=1`. | So sánh kết quả và thời gian. Luật được chọn có số người thỏa vế trái, số ca, support, confidence, lift và kết quả kiểm tra lại. |
| 06 · Phân cụm | Tìm các nhóm dựa trên tuổi, hành vi và sức khỏe. Khóa cấu hình trước khi đối chiếu nhãn. | Có kích thước, đặc trưng nổi bật, độ ổn định và tỷ lệ tiền sử tính sau khi tạo cụm. |
| 07 · Học máy | So sánh mô hình đoán theo tỷ lệ lớp, Logistic Regression và Random Forest trên cùng biến và tập chia. | Có bảng validation/test, đường precision–recall, ma trận nhầm lẫn, ngưỡng và pipeline chạy được với một hồ sơ thô. |
| 08 · SHAP | Giải thích mô hình được chọn ở mức toàn cục và từng hồ sơ. | Một biểu đồ toàn cục, hai giải thích cục bộ, ghi lớp dương, đơn vị đầu ra và kiểm tra tổng đóng góp. |
| 09 · Dashboard | Streamlit đọc bảng tổng hợp và pipeline đã lưu. Ba trang gồm khảo sát, luật/cụm và demo mô hình. | Dùng một lệnh khởi động, đối chiếu được số liệu với bảng nguồn, một hồ sơ cho cùng điểm ở app và script. |

## 4. Kế hoạch bốn tuần

Tuần 1 bắt đầu từ buổi khởi động của nhóm. Các mốc dưới đây là điểm bàn giao để nhóm có thể làm song song.

| Tuần | Đầu tuần | Giữa tuần | Cuối tuần và điều kiện chuyển bước |
|---|---|---|---|
| **1 · Chốt bài toán** | Hoan công bố nhãn, sơ đồ thư mục và kiểm kê. Hưởng chốt câu hỏi. Đức Anh chọn biến khai phá. | Hoan giao tập chia và danh sách tám biến. Hưng dựng baseline. Đức dựng khung ba trang với dữ liệu minh họa có ghi chú. | Cả nhóm mở được dữ liệu và hiểu cùng một nhãn. Số dòng từng lớp khớp mục 1, ba tập rời nhau, có mẫu bảng và đầu vào demo. |
| **2 · Có kết quả đầu tiên** | Hưởng làm EDA và kiểm định thô. Đức Anh tạo giao dịch và thử hai thuật toán luật. | Hưng chạy Logistic và Random Forest. Đức nối thử app với pipeline Logistic. Hoan kiểm tra bộ lọc và phản hồi đầy đủ. | Có biểu đồ thật, bảng OR sơ bộ, bảng luật, phân cụm thử và điểm validation đầu tiên. Demo chạy xuyên suốt được với một hồ sơ. |
| **3 · Kiểm chứng** | Hưởng hiệu chỉnh theo tuổi và giới. Đức Anh kiểm tra luật trên validation và độ ổn định cụm. | Hưng so sánh mô hình, thí nghiệm mất cân bằng, khóa mô hình/ngưỡng. Hoan và Hưởng đối chiếu bản đủ dữ liệu. | Chốt các bảng cho báo cáo, pipeline, schema và ngưỡng. Đức bàn giao SHAP cùng ba trang đọc kết quả thực. Hoan rà ngôn ngữ diễn giải. |
| **4 · Đánh giá và bảo vệ** | Hưng mở test một lượt cho đánh giá đã chốt. Đức cập nhật kết quả. Mỗi người viết mục báo cáo của mình. | Hoan chạy lại từ hai CSV ở môi trường mới, rà số liệu giữa báo cáo–slide–app. Cả nhóm sửa lỗi và ghi lại phiên bản. | Bàn giao báo cáo, slide, cách chạy, dashboard cục bộ và nguồn tái tạo kết quả. Tổng duyệt, mỗi người giải thích được một quyết định và một giới hạn. |

## 5. Quy ước dữ liệu, đánh giá và bàn giao

1. **Tạo tập chia một lần.** Từ tệp chính, lấy số thứ tự bản ghi dữ liệu từ 1 làm `row_id`. Ghi SHA-256 của tệp nguồn để phát hiện đổi thứ tự. Tạo cờ `is_complete_case` trên đúng 40 trường trước khi điền thiếu. Chia các hàng có nhãn theo tỷ lệ 70/15/15, phân tầng theo `heart_history`, seed 42. Chỉ `row_id` của tệp chính có ý nghĩa khi nối bảng. Các phản hồi y hệt chưa đủ căn cứ để kết luận trùng người vì CSV thiếu mã người trả lời. Báo cáo số trùng trước khi quyết định xử lý.
2. **Giữ vai trò các tập.** Có thể kiểm kê chất lượng trên toàn nguồn. EDA theo nhãn, thống kê, khám phá luật, chọn cấu hình cụm và phát triển mô hình dùng train. Kiểm tra luật và chọn mô hình/ngưỡng dùng validation. Test dành cho đánh giá ML sau khi khóa. Mỗi bảng ghi tập, mẫu số và phiên bản. Hai cột nguồn chỉ dùng để kiểm kê và tạo nhãn. Dùng `heart_history` làm kết quả cho thống kê, vế phải của luật, biến mô tả cụm sau khi fit hoặc đích học có giám sát. Loại cả ba cột này cùng `row_id`, `is_complete_case` và `split` khỏi đầu vào mô hình.
3. **Mô hình và form demo dùng tám biến** gồm `AgeCategory`, `Sex`, `BMI`, `SmokerStatus`, `PhysicalActivities`, `SleepHours`, `HadDiabetes`, `AlcoholDrinkers`. Giữ nguyên các mức tiền đái tháo đường và tiểu đường thai kỳ. EDA được dùng rộng hơn. Một số thông tin như sức khỏe tự đánh giá hoặc lần chụp ngực có thể phản ánh diễn biến sau chẩn đoán. Danh sách ngắn giúp người dùng nhập được và làm rõ giới hạn thời điểm của dữ liệu.
4. **Tiền xử lý theo mục đích.** EDA công bố số thiếu theo từng biến. Thống kê ghi mẫu phân tích cho từng ước lượng. ML dùng pipeline điền trung vị cho số và mức “thiếu” riêng cho biến phân loại, one-hot có xử lý mức mới, chuẩn hóa số cho Logistic. Mọi phép fit diễn ra trong train, bên trong từng fold khi dò tham số. So sánh trọng số lớp với mặc định. Giữ phân bố tự nhiên khi tính thống kê, luật, cụm, validation và test.
5. **Chọn mô hình và ngưỡng riêng.** Dùng Average Precision (AP) cho lớp 1 để so sánh khả năng xếp hạng. Đường cơ sở của AP là tỷ lệ dương trên đúng tập đang xét. Dùng F2 trên validation để chọn ngưỡng vì nhóm muốn ưu tiên phát hiện ca dương. Báo thêm precision, recall, F1, ROC-AUC và số TP/FP/TN/FN. Khi dùng điểm mô hình để minh họa, ghi rõ loại điểm và ngưỡng đã khóa.

### Giao diện giữa các phần

Đây là các tệp **cần tạo trong quá trình triển khai**. Tên và cột dùng thống nhất để người làm dashboard không phải mở notebook của từng bạn.

| Nơi giao kết quả | Người giao → người dùng | Nội dung tối thiểu |
|---|---|---|
| `data/processed/survey.parquet`, `data/splits/split.csv`, `configs/data_contract.json` | Hoan → cả nhóm | Bảng gốc có thêm ID, cờ đầy đủ, nhãn. Bảng ID–split chỉ gồm dòng xác định nhãn. JSON ghi nguồn, hash, seed, tám biến, kiểu và mức giá trị hợp lệ. |
| `outputs/analysis/group_rates.csv`, `outputs/analysis/effects.csv` | Hưởng → Đức, Hoan | Bảng tỷ lệ có tên biến, mức, n, số dương, tỷ lệ, tập. Bảng hiệu ứng có phép so sánh, tham chiếu, OR, CI, p và n. |
| `outputs/mining/rules.csv`, `outputs/mining/clusters.csv` | Đức Anh → Đức, Hoan | Mỗi luật có điều kiện, kết luận, tập, số đếm và ba chỉ số. Mỗi cụm có ID, n, mô tả, tỷ lệ dương và tập. |
| `outputs/modeling/pipeline.joblib`, `outputs/modeling/model_meta.json`, `outputs/modeling/metrics.csv` | Hưng → Đức, Hoan | Pipeline nhận tám trường thô. Metadata ghi thứ tự/kiểu biến, lớp dương, ngưỡng và phiên bản. Metrics ghi mô hình, tập, ngưỡng, n, chỉ số và số đếm. |
| `outputs/explain/global.csv`, `outputs/explain/examples.json`, `app/streamlit_app.py` | Đức → cả nhóm | Mức đóng góp theo biến gốc, hai ví dụ có điểm nền và đơn vị SHAP, ứng dụng đọc đúng phiên bản pipeline. |

## 6. Khung thư mục

Các bài báo và nguồn dữ liệu dùng để trích dẫn trong báo cáo, slide được tập hợp tại [Tài liệu tham khảo](docs/tai-lieu-tham-khao.md).

```text
heart-disease-data-mining/
├── AGENTS.md
├── README.md                       # Hoan cập nhật cách chạy khi có mã thực nghiệm
├── docs/                           # Kế hoạch cá nhân, từ điển dữ liệu, tài liệu tham khảo
├── configs/                        # Quy ước dữ liệu và tập biến chung
├── data/
│   ├── raw/                        # Hai CSV nguồn Kaggle
│   │   ├── heart_2022_with_nans.csv # Nguồn chính
│   │   └── heart_2022_no_nans.csv   # Đối chiếu
│   ├── processed/                  # Bảng khảo sát có ID và nhãn, trước khi fit
│   └── splits/                     # Ánh xạ row_id sang train, validation, test
├── src/
│   ├── data/                       # Đọc nguồn, kiểm tra và tạo tập chia
│   ├── analysis/                   # EDA, thống kê
│   ├── mining/                     # Luật kết hợp và phân cụm
│   ├── modeling/                   # Train, chọn ngưỡng, đánh giá
│   └── explain/                    # SHAP
├── app/                            # Dashboard Streamlit
├── outputs/
│   ├── analysis/                    # Bảng số liệu, biểu đồ và ước lượng
│   ├── mining/                      # Luật, cụm, đối chiếu thuật toán
│   ├── modeling/                    # Pipeline, metadata, bảng điểm
│   └── explain/                     # Đóng góp SHAP và ví dụ
└── reports/
    ├── sections/                    # Mỗi người tự viết một mục
    └── slides/                      # Slide bảo vệ và kịch bản demo
```

## 7. Cách làm việc và tiêu chí nộp

- Mỗi người làm trên nhánh theo phần phụ trách. Khi đổi tên cột, đường dẫn hoặc ý nghĩa chỉ số, thống nhất với người đọc đầu ra và sửa bảng bàn giao ở cùng lần thay đổi. Hoan phụ trách file chung. Mỗi người sở hữu một file riêng trong `reports/sections/`.
- Mỗi kết quả nộp kèm lệnh tái tạo từ gốc repo, phiên bản dữ liệu, seed, tập phân tích và phiên bản thư viện. Thống nhất Python, pandas, scikit-learn, SciPy/statsmodels, mlxtend, SHAP, Streamlit và thư viện đọc Parquet. Khóa phiên bản đã chạy được khi bàn giao. Giữ hai CSV nguồn và mô hình nhị phân ở máy cục bộ. Bảng kết quả nhỏ, hình chọn lọc và hướng dẫn chạy có thể đưa vào Git.
- Trong **buổi chạy thử cuối**, một thành viên khác làm theo README, tạo được bảng kết quả và chạy `streamlit run app/streamlit_app.py`. Đối chiếu một tỷ lệ, một luật, một cụm và một điểm dự đoán giữa dashboard với đầu ra tương ứng. Mỗi kết luận trên slide phải truy được tới một bảng hoặc hình.
- **Nếu chậm**, nhóm ưu tiên đủ chín bước với số thí nghiệm vừa phải. Giữ hai thuật toán luật dùng chung đầu vào, một phương pháp cụm có kiểm tra ổn định, baseline và hai mô hình học, SHAP cho mô hình thắng và ba trang app. Việc thêm boosting, thuật toán cụm thứ hai hoặc triển khai web công khai chỉ xem xét sau buổi chạy thử.
