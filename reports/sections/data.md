# Dữ liệu và kiểm tra chất lượng

Nguyễn Tiến Hoan phụ trách chuẩn bị dữ liệu cho đề tài “Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”.

## Nguồn và đơn vị quan sát

Mỗi dòng là một phản hồi khảo sát. Nguồn chính là `data/raw/heart_2022_with_nans.csv`, gồm 445.132 dòng và 40 thuộc tính. Đã đối chiếu toàn bộ 246.022 dòng của `heart_2022_no_nans.csv` với các dòng đủ 40 trường trong nguồn chính. Giá trị và thứ tự khớp hoàn toàn. Dùng `row_id` của nguồn chính khi đối chiếu mẫu đầy đủ. [Bộ dữ liệu Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data)

## Nhãn và luồng chọn mẫu

Nhãn `heart_history` bằng 1 khi ít nhất một trong hai trường `HadHeartAttack`, `HadAngina` có giá trị Yes. Nhãn bằng 0 khi cả hai là No. Các trường hợp còn lại được giữ dưới dạng thiếu nhãn. [Quy ước chung](../../AGENTS.md)

| Nhóm phản hồi | Số dòng |
|---|---:|
| Nguồn chính | 445.132 |
| Nhãn 1 | 39.751 |
| Nhãn 0 | 400.360 |
| Chưa xác định nhãn | 5.021 |
| Có nhãn và được chia tập | 440.111 |
| Đủ cả 40 trường | 246.022 |
| Thiếu ít nhất một trong 40 trường | 199.110 |

Hai hàng cuối phân loại lại toàn bộ nguồn theo mức đầy đủ. Các dòng chưa có nhãn vẫn nằm trong `survey.parquet` để kiểm kê. Tỷ lệ dương trên mẫu có nhãn là 9,0320%.

## Tập chia dùng chung

Phân tầng theo nhãn, seed 42. Chia 70% train và 30% giữ lại, sau đó chia đôi phần giữ lại thành validation và test. Làm tròn kích thước theo `train_test_split` của scikit-learn 1.8.0.

| Tập | Số dòng | Nhãn 1 | Nhãn 0 | Tỷ lệ dương |
|---|---:|---:|---:|---:|
| Train | 308.077 | 27.826 | 280.251 | 9,0322% |
| Validation | 66.017 | 5.963 | 60.054 | 9,0325% |
| Test | 66.017 | 5.962 | 60.055 | 9,0310% |

Mỗi ID có nhãn xuất hiện đúng một lần trong `split.csv`. Bước này kiểm đếm số ca phục vụ xác nhận phân tầng. Việc đánh giá mô hình trên test thực hiện sau khi nhóm khóa mô hình và ngưỡng.

## Thiếu dữ liệu và thành phần mẫu

Trường thiếu nhiều nhất là `TetanusLast10Tdap` với 82.516 dòng, tương đương 18,54%. BMI thiếu 48.806 dòng, tương đương 10,96%. Chỉ giữ người đủ 40 trường làm giảm 44,73% số phản hồi. Bảng `quality_summary.csv` ghi kết quả cho cả 40 cột.

| Trạng thái đủ 40 trường | Tổng phản hồi | Có nhãn | Nhãn 1 | Tỷ lệ dương trong phần có nhãn |
|---|---:|---:|---:|---:|
| Đủ | 246.022 | 246.022 | 21.616 | 8,7862% |
| Thiếu ít nhất một trường | 199.110 | 194.089 | 18.135 | 9,3437% |

Hai nhóm khác nhau khoảng 0,5575 điểm phần trăm về tỷ lệ dương. Đã xuất thêm tần số theo tuổi và giới vào `complete_case_comparison.csv`. Tỷ lệ trong tệp CSV này dùng toàn bộ phản hồi của từng nhóm làm mẫu số và có hàng riêng cho thiếu nhãn. Bảng trên tính riêng tỷ lệ dương trong số có nhãn. Cần phân biệt hai mẫu số khi dùng biểu đồ.

## Giá trị số và phản hồi giống nhau

Các giá trị quan sát được đều vượt qua kiểm tra số ngày thể chất/tinh thần là số nguyên trong 0–30, giờ ngủ là số nguyên trong 1–24, chiều cao/cân nặng/BMI hữu hạn và lớn hơn 0. Kiểm tra dương tính cho ba trường cuối chỉ kiểm tra tính hợp lệ cơ bản. Các giá trị cực đoan vẫn cần xem xét theo đơn vị và bối cảnh trước khi mô hình hóa.

| Biến | Số giá trị nằm ngoài hàng rào IQR 1,5 |
|---|---:|
| PhysicalHealthDays | 72.269 |
| MentalHealthDays | 60.389 |
| SleepHours | 7.260 |
| HeightInMeters | 1.556 |
| WeightInKilograms | 9.643 |
| BMI | 12.339 |

Các cờ IQR dùng phân bố toàn nguồn để kiểm kê. Giá trị nguồn được giữ khi xuất bảng. Với 396.326 dòng có đủ chiều cao, cân nặng và BMI, trung vị sai lệch tuyệt đối giữa BMI lưu sẵn và BMI tính lại là 0,0791 kg/m², lớn nhất 0,9492 kg/m². Làm tròn chiều cao/cân nặng là yếu tố cần xét khi diễn giải chênh lệch.

Có 302 phản hồi thuộc 145 nhóm giống hệt nhau trên cả 40 trường, tương đương 157 dòng dư nếu chỉ giữ một dòng mỗi nhóm. Giữ các dòng theo quy ước dự án vì nguồn thiếu mã người trả lời. Tập chia đảm bảo các ID rời nhau. Các hồ sơ có cùng giá trị có thể thuộc nhiều tập, vì vậy sự độc lập theo người trả lời chưa thể xác nhận từ CSV này.

![Mức thiếu](../../outputs/analysis/missing.png)

## Tái tạo

Chạy `python src/data/prepare.py` từ gốc dự án với các phiên bản trong `requirements.txt`. SHA-256 hai tệp nguồn, quy tắc nhãn, cách tạo ID và danh sách tám đặc trưng được ghi trong `configs/data_contract.json`. Script xác nhận bản đầy đủ và đọc lại Parquet trước khi công bố đầu ra. Các tệp CSV tổng hợp nhỏ có thể đưa vào Git, còn hai CSV nguồn, Parquet và bảng ID–split được tái tạo cục bộ.

Các bảng đối chiếu nằm tại `outputs/analysis/sensitivity.csv` và `outputs/analysis/smoking.csv`.

![Hai cách phân loại phản hồi](../../outputs/analysis/flow.png)

## Các mẫu dùng trong báo cáo

| Phân tích | Phản hồi | Cách sử dụng |
|---|---:|---|
| Khảo sát nguồn | 445.132 | Kiểm tra thiếu và tính nhãn |
| Tìm kiếm tổ hợp | 215.653 | Chọn mức kết hợp trên một phần train |
| Đối chiếu nội bộ | 92.424 | Kiểm tra nhóm đã chọn trên phần train còn lại |
| So sánh bảy thuật toán | 60.000 | Mẫu phân tầng lấy từ train |
| Đối chứng quy mô lớn | 308.077 | Dự đoán ngoài fold trên toàn train |
| Validation | 66.017 | Chọn mô hình tám biến, ngưỡng và kiểm tra luật |
| Test | 66.017 | Đánh giá đã khóa của mô hình tám biến |

Các dòng trong bảng mô tả mục đích sử dụng, có phần chồng lấn nên không cộng thành tổng khảo sát. Với từng phép phân tích mô tả, mẫu số còn phụ thuộc vào việc người tham gia có trả lời đủ các câu hỏi liên quan hay không. Tất cả tỷ lệ dưới đây là tỷ lệ trong mẫu.
