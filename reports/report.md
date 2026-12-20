# Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022

Nguyễn Tiến Hoan · Nguyễn Tiến Hưởng · Lê Đức Anh · Đỗ Duy Hưng · Trịnh Minh Đức

## Câu hỏi nghiên cứu và cách đọc kết quả

### Tóm tắt

Trên 440.111 phản hồi có nhãn trong khảo sát BRFSS 2022, 9,03% tự báo cáo tiền sử bệnh tim. Nhóm khảo sát 38 thuộc tính ngoài hai câu tạo nhãn trên tập train. Sức khỏe tự đánh giá và tuổi có liên hệ thô nổi bật nhất. Trong từng nhóm tuổi, tỷ lệ tiền sử tăng theo số bệnh đi kèm và số hạn chế chức năng. Mất răng vẫn liên hệ với tiền sử sau khi xét thêm tuổi, giới, hút thuốc và đái tháo đường. Cơ cấu tuổi và giới còn làm thay đổi cách đọc mối liên hệ giữa số ngày sức khỏe tinh thần kém và tiền sử bệnh tim.

Khai phá luật cho thấy 27,07% người từ 65 tuổi có đái tháo đường trên validation báo cáo tiền sử, so với 22,00% khi chỉ xét đái tháo đường. Trên test, Random Forest tám biến đạt AP 0,2681. Recall chung là 79,52% nhưng chỉ 18,15% ở người 18–44 tuổi. Các kết quả mô tả tiền sử tự báo cáo và khả năng phân loại trong mẫu khảo sát.

Trong 9.139 bộ biến được sàng lọc, nhóm đối chiếu 40 tổ hợp giá trị trên một phần riêng của train. Có 37 tổ hợp có tỷ lệ cao hơn nhóm so sánh với q < 0,05. Khi mở rộng Logistic từ 8 lên 38 biến trên toàn train, AP ngoài fold tăng từ 0,2659 lên 0,3724. Các thí nghiệm mở rộng có tính khám phá và chưa được đánh giá trên test.

### Ba câu hỏi

1. Những đặc điểm nào liên hệ rõ nhất với tiền sử bệnh tim? Khi xét tuổi, giới và các bệnh đi kèm, liên hệ nào còn giữ, yếu đi hoặc đổi chiều?

2. Luật kết hợp có cho thêm thông tin so với từng điều kiện? Sau khi bỏ nhãn khỏi quá trình phân cụm, khác biệt giữa hai cụm có còn cùng chiều trong từng nhóm tuổi không?

3. Từ tuổi và giới đến tám rồi 38 biến, phần thông tin tăng thêm đến từ đâu? Ở ngưỡng đã chọn, mô hình dễ bỏ sót những hồ sơ nào?

### Đối chiếu nghiên cứu liên quan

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

## Dữ liệu và kiểm tra chất lượng

Nguyễn Tiến Hoan phụ trách chuẩn bị dữ liệu cho đề tài “Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”.

### Nguồn và đơn vị quan sát

Mỗi dòng là một phản hồi khảo sát. Nguồn chính là `data/raw/heart_2022_with_nans.csv`, gồm 445.132 dòng và 40 thuộc tính. Đã đối chiếu toàn bộ 246.022 dòng của `heart_2022_no_nans.csv` với các dòng đủ 40 trường trong nguồn chính. Giá trị và thứ tự khớp hoàn toàn. Dùng `row_id` của nguồn chính khi đối chiếu mẫu đầy đủ. [Bộ dữ liệu Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data)

### Nhãn và luồng chọn mẫu

Nhãn `heart_history` bằng 1 khi ít nhất một trong hai trường `HadHeartAttack`, `HadAngina` có giá trị Yes. Nhãn bằng 0 khi cả hai là No. Các trường hợp còn lại được giữ dưới dạng thiếu nhãn. [Quy ước chung](../AGENTS.md)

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

### Tập chia dùng chung

Phân tầng theo nhãn, seed 42. Chia 70% train và 30% giữ lại, sau đó chia đôi phần giữ lại thành validation và test. Làm tròn kích thước theo `train_test_split` của scikit-learn 1.8.0.

| Tập | Số dòng | Nhãn 1 | Nhãn 0 | Tỷ lệ dương |
|---|---:|---:|---:|---:|
| Train | 308.077 | 27.826 | 280.251 | 9,0322% |
| Validation | 66.017 | 5.963 | 60.054 | 9,0325% |
| Test | 66.017 | 5.962 | 60.055 | 9,0310% |

Mỗi ID có nhãn xuất hiện đúng một lần trong `split.csv`. Bước này kiểm đếm số ca phục vụ xác nhận phân tầng. Việc đánh giá mô hình trên test thực hiện sau khi nhóm khóa mô hình và ngưỡng.

### Thiếu dữ liệu và thành phần mẫu

Trường thiếu nhiều nhất là `TetanusLast10Tdap` với 82.516 dòng, tương đương 18,54%. BMI thiếu 48.806 dòng, tương đương 10,96%. Chỉ giữ người đủ 40 trường làm giảm 44,73% số phản hồi. Bảng `quality_summary.csv` ghi kết quả cho cả 40 cột.

| Trạng thái đủ 40 trường | Tổng phản hồi | Có nhãn | Nhãn 1 | Tỷ lệ dương trong phần có nhãn |
|---|---:|---:|---:|---:|
| Đủ | 246.022 | 246.022 | 21.616 | 8,7862% |
| Thiếu ít nhất một trường | 199.110 | 194.089 | 18.135 | 9,3437% |

Hai nhóm khác nhau khoảng 0,5575 điểm phần trăm về tỷ lệ dương. Đã xuất thêm tần số theo tuổi và giới vào `complete_case_comparison.csv`. Tỷ lệ trong tệp CSV này dùng toàn bộ phản hồi của từng nhóm làm mẫu số và có hàng riêng cho thiếu nhãn. Bảng trên tính riêng tỷ lệ dương trong số có nhãn. Cần phân biệt hai mẫu số khi dùng biểu đồ.

### Giá trị số và phản hồi giống nhau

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

![Mức thiếu](../outputs/analysis/missing.png)

### Tái tạo

Chạy `python src/data/prepare.py` từ gốc dự án với các phiên bản trong `requirements.txt`. SHA-256 hai tệp nguồn, quy tắc nhãn, cách tạo ID và danh sách tám đặc trưng được ghi trong `configs/data_contract.json`. Script xác nhận bản đầy đủ và đọc lại Parquet trước khi công bố đầu ra. Các tệp CSV tổng hợp nhỏ có thể đưa vào Git, còn hai CSV nguồn, Parquet và bảng ID–split được tái tạo cục bộ.

Các bảng đối chiếu nằm tại `outputs/analysis/sensitivity.csv` và `outputs/analysis/smoking.csv`.

![Hai cách phân loại phản hồi](../outputs/analysis/flow.png)

### Các mẫu dùng trong báo cáo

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

## Bản đồ liên hệ của 38 thuộc tính

### Từ 40 trường khảo sát đến 38 phép so sánh

Hai câu hỏi nhồi máu cơ tim và đau thắt ngực hoặc bệnh mạch vành tạo nên nhãn. Đưa lại hai câu vào phân tích sẽ cho một liên hệ hiển nhiên. Với từng trường còn lại, nhóm lập bảng chéo trên các dòng train có thông tin và tính Cramér’s V = √(χ²/n) vì nhãn có hai mức. V đo mức liên hệ tổng thể, không cho biết chiều hoặc tác động riêng của biến.

![So sánh 38 biến](../outputs/analysis/all38.png)

Tuổi và sức khỏe tự đánh giá gần như ngang nhau (0,249 và 0,250). Trạng thái chụp CT ngực, khó đi lại và mất răng cũng nằm trong năm biến đầu. Từng chụp CT có thể phản ánh lịch sử khám chữa bệnh. Theo cùng cơ cấu tuổi và giới, tỷ lệ có tiền sử ở người từng chụp là 13,45%, so với 4,69% ở người chưa chụp. Không thể từ đó kết luận chụp CT dẫn đến bệnh tim.

Với biến số, chia BMI ở 18,5, 25, 30 và giấc ngủ ở 5, 6, 8, 9 giờ. Số ngày sức khỏe kém chia 0, 1–7, 8–13, 14–29, 30. Chiều cao và cân nặng chia theo ngũ phân vị quan sát. Giữ các mức danh mục gốc. Mẫu số và số mức khác nhau giữa các biến nên thứ tự chỉ định hướng khám phá. Tần số kỳ vọng nhỏ nhất vượt 5. Cả 38 kiểm định đều có p hiệu chỉnh BH dưới 0,001 dù V dao động từ 0,027 đến 0,250. Chỉ lọc theo p sẽ không giúp chọn câu hỏi.

Các phân tích tiếp theo được lựa chọn sau khi xem dữ liệu. Khoảng tin cậy mô tả độ bất định trong mẫu, chưa tính đến lựa chọn hậu nghiệm hay thiết kế khảo sát. Mỗi phép chuẩn hóa trực tiếp dùng tỷ trọng của 26 tầng tuổi × giới trên các dòng đủ biến cho chính phép so sánh đó.

### Tuổi và giới cùng phân tách hồ sơ

![Tuổi và giới](../outputs/analysis/agesex.png)

Ở nhóm 18–24, tỷ lệ ở nam là 93/10.517 (0,88%) và nữ 58/8.151 (0,71%). Đến 80+, hai con số là 3.005/9.783 (30,72%) và 2.785/14.938 (18,64%). Chênh lệch tuyệt đối tăng từ khoảng 0,17 lên 12,08 điểm phần trăm. Đây là so sánh các nhóm người tại cùng kỳ khảo sát, không theo dõi một người qua thời gian.

![Sức khỏe chung](../outputs/analysis/health.png)

Trong nhóm 45–64 tuổi, tỷ lệ tăng từ 295/16.165 (1,82%) ở mức xuất sắc lên 1.469/5.105 (28,78%) ở mức kém. Khi đưa cả năm mức về cùng cơ cấu tuổi và giới trên 301.333 dòng, hai đầu vẫn cách xa nhau, 2,97% và 27,15%. Người biết mình có bệnh có thể đánh giá sức khỏe thấp hơn. Đây là lý do tách biến mô tả này khỏi mô hình chính.

## Gánh nặng bệnh đi kèm và khả năng sinh hoạt

### Có nhóm trẻ nào có tỷ lệ cao hơn một nhóm lớn tuổi?

Đếm câu trả lời Có ở tám trường ngoài nhãn tim gồm đột quỵ, COPD, hen, bệnh thận, viêm khớp, rối loạn trầm cảm, đái tháo đường và ung thư da. Chỉ tính mức Yes ở đái tháo đường, giữ riêng mức tiền đái tháo đường và thai kỳ trong dữ liệu. Yêu cầu có tuổi và đủ tám câu trả lời. Mức 0 nghĩa là không có mức Yes trong tám mục đã chọn, không hàm ý hoàn toàn khỏe mạnh. Mỗi mục có trọng số bằng nhau và từ bốn mục trở lên được gộp do số quan sát giảm.

![Số bệnh khác theo tuổi](../outputs/analysis/burden.png)

Trong cùng độ tuổi, tỷ lệ tăng qua cả năm mức đếm. Ở nhóm 18–44, tỷ lệ đi từ 326/52.368 (0,62%) lên 169/892 (18,95%). Đáng chú ý, mức cuối vượt cả nhóm từ 65 tuổi không ghi nhận mục nào (2.259/24.843, 9,09%). So sánh hai nhóm chọn lọc không đại diện cho toàn bộ người trẻ và người cao tuổi.

| Cách chọn mẫu | 18–44, ít nhất 4 mục | Từ 65, không mục nào |
|---|---:|---:|
| Đủ tuổi và tám trường | 18,95% (16,51–21,65%) | 9,09% (8,74–9,46%) |
| Đủ cả 40 trường | 87/492 (17,68%) | 1.355/14.942 (9,07%) |
| Chỉ người không từng đột quỵ và không báo bệnh thận | 56/502 (11,16%) | 2.259/24.843 (9,09%) |

Khi loại hai bệnh có liên hệ mạnh, khoảng cách giảm từ 9,85 xuống 2,06 điểm phần trăm. CI Wilson của tỷ lệ nhóm trẻ lúc đó là 8,69–14,21%. Độ lớn chênh lệch phụ thuộc nhiều vào loại bệnh được đếm. Hàng cuối thu hẹp mẫu, không phải hiệu chỉnh được mọi khác biệt. Không dùng tổng này làm thang điểm lâm sàng.

### Các bệnh đi kèm không đóng góp giống nhau

![Bệnh đi kèm](../outputs/analysis/conditions.png)

Sau chuẩn hóa tuổi và giới, tỷ lệ ở nhóm từng đột quỵ là 31,96%, so với 8,04% ở nhóm chưa từng. Với bệnh thận, hai mức là 23,08% và 8,28%. Trong 1.248 người từ 65 tuổi báo cả hai tình trạng, 700 người có tiền sử bệnh tim (56,09%). Cùng nhóm tuổi, tỷ lệ tương ứng là 36,19% nếu chỉ báo đột quỵ, 29,72% nếu chỉ báo bệnh thận và 14,14% nếu không báo cả hai. “Chỉ” ở đây xét riêng hai trường. Không suy ra thứ tự phát bệnh.

![Giới hạn chức năng](../outputs/analysis/limits.png)

Một phép đếm độc lập gồm khó nghe, khó nhìn, khó đi lại, khó tập trung, khó mặc đồ hoặc tắm và khó làm việc bên ngoài. Trong 281.305 phản hồi đủ tuổi và sáu mục, ở nhóm 45–64 tỷ lệ tăng từ 2.834/67.085 (4,22%) khi không có hạn chế lên 758/2.849 (26,61%) khi có ít nhất bốn. Các hạn chế có thể xuất hiện sau biến cố tim.

## Những liên hệ dễ bị bỏ qua khi xem từng biến riêng lẻ

### Sức khỏe răng miệng còn liên hệ sau khi xét tuổi?

![Số răng bị nhổ](../outputs/analysis/teeth.png)

Trong nhóm 45–64, tỷ lệ tăng từ 4,30% khi chưa mất răng lên 7,48%, 14,42% và 20,47% theo số răng bị nhổ do sâu hoặc bệnh nướu. Khi chuẩn hóa tuổi và giới trên 294.946 dòng, bốn tỷ lệ lần lượt là 6,44%, 8,79%, 14,32% và 18,95%.

Để tách thay đổi do điều chỉnh khỏi thay đổi do loại dòng, nhóm fit ba hồi quy Logistic trên cùng 272.386 dòng đủ thông tin. Mốc là chưa bị nhổ răng theo câu hỏi khảo sát.

| Mức mất răng | OR thô | Thêm tuổi và giới | Thêm cả hút thuốc và đái tháo đường (CI 95%) |
|---|---:|---:|---:|
| 1–5 | 2,25 | 1,49 | 1,36 (1,31–1,41) |
| ≥6 nhưng còn răng | 4,67 | 2,50 | 1,98 (1,90–2,07) |
| Toàn bộ | 6,51 | 3,20 | 2,39 (2,28–2,51) |

OR giảm rõ nhưng trật tự vẫn giữ. Thay đổi OR không đo trực tiếp phần trăm liên hệ được giải thích. Khả năng tiếp cận chăm sóc, điều kiện kinh tế và thứ tự xảy ra các vấn đề sức khỏe chưa được kiểm soát. Đây là liên hệ trong mẫu, chưa phải bằng chứng mất răng gây bệnh tim.

### Vận động và khả năng đi lại là hai câu hỏi khác nhau

![Đi lại và vận động](../outputs/analysis/walking.png)

Ở nhóm 45–64, người có vận động nhưng rất khó đi bộ hoặc leo cầu thang vẫn có tỷ lệ 16,76% (1.205/7.191). Con số ở người không vận động nhưng không khó đi lại là 7,02% (1.027/14.634). Tuy nhiên trong cả hai mức khả năng đi lại, nhóm có vận động đều có tỷ lệ thấp hơn. Biến vận động trong tháng qua không đo đầy đủ giới hạn chức năng.

![BMI và đái tháo đường](../outputs/analysis/bmi_diabetes.png)

Ở nhóm 45–64 không báo đái tháo đường, ba mức BMI tương ứng với 4,51%, 5,16% và 6,50%. Với người báo đái tháo đường, ba tỷ lệ gần nhau hơn (16,88%, 17,63%, 17,19%). Hình chỉ so sánh từ BMI 18,5 vì nhóm dưới 18,5 có đái tháo đường chỉ có 31 người tuổi 18–44 và 70 người tuổi 45–64. Bảng gốc giữ toàn bộ mức. Không kết luận có tương tác từ hình mô tả này.

### Sức khỏe tinh thần có bị che khuất bởi cơ cấu tuổi và giới?

![Hai thước đo ngày sức khỏe kém](../outputs/analysis/mind.png)

Cả hai ma trận dùng cùng 290.936 người trả lời đủ hai câu về 30 ngày gần nhất, tuổi và giới. Ở hàng không có ngày thể chất kém, tỷ lệ thô của nhóm có 14–30 ngày tinh thần kém là 5,31%, thấp hơn nhóm 0 ngày (7,20%). Khi áp cùng tỷ trọng tuổi và giới, hai tỷ lệ lần lượt là 8,83% và 6,10%.

Sau chuẩn hóa, ở cả ba hàng, tỷ lệ tăng từ trái sang phải. Ở cả ba cột, tỷ lệ cũng tăng từ trên xuống dưới. Ô cao nhất đạt 20,94% khi cả hai loại ngày sức khỏe kém đều từ 14 ngày trở lên. Mốc 14 ngày chỉ để chia nhóm mô tả. Các câu hỏi không cho biết ngày thể chất và tinh thần kém có trùng nhau hay không.

Nguồn kiểm tra gồm screen.csv, levels.csv, standardized.csv, burden_checks.csv, teeth_or.csv và các bảng age_*.csv trong outputs/analysis. Tỷ lệ thô dùng người trả lời hợp lệ cho từng câu hỏi. Khi so trước và sau chuẩn hóa, mẫu số được giữ cố định trong từng cặp.

## Kiểm định và phân tích các yếu tố hành vi

Phần này kiểm tra ba câu hỏi đã đề xuất trước vòng quét 38 biến. Các đối chiếu dùng cùng dữ liệu train nên không phải xác nhận độc lập.

### Ba câu hỏi thống kê chính

H0 lần lượt giả định nhãn độc lập với bốn mức hút, hai nhóm vận động có cùng tỷ lệ và hai nhóm nhãn có cùng phân bố BMI. Tần số kỳ vọng nhỏ nhất của hai bảng chéo là 877 và 6.599. Dùng kiểm định chi bình phương Pearson và Mann–Whitney hai phía xấp xỉ chuẩn có điều chỉnh hạng bằng nhau. Hiệu chỉnh Benjamini–Hochberg trên ba phép thử với FDR 5%.

| Biến | n | Thống kê | Độ lớn liên hệ | p hiệu chỉnh |
|---|---:|---:|---|---:|
| Hút thuốc | 283.689 | χ²(3) = 3.480,11 | V = 0,111 | <0,001 |
| Vận động | 307.407 | χ²(1) = 3.101,46 | Có trừ không −6,76 điểm % | <0,001 |
| BMI | 274.666 | U = 3.511.126.051,5 | Hệ số hạng 0,103 | <0,001 |

Các kết quả đều bác bỏ H0 ở mức đã chọn. Giá trị p cực nhỏ dưới giới hạn số thực có thể lưu thành 0 trong CSV. Với mẫu lớn, mức chênh đáng chú ý hơn số chữ số của p. BMI trung vị nhóm có tiền sử là 28,34 (IQR 25,02–32,78), nhóm còn lại 27,37 (24,03–31,58). Hệ số hạng tính bằng 2U/(n₁n₀) − 1, nhóm dương đứng trước. Phép thử xét phân bố, không chỉ xét trung vị.

![Phân bố theo nhãn](../outputs/analysis/box.png)

### Mối liên hệ sau hiệu chỉnh

Mỗi biến có hai hồi quy Logistic không trọng số trên cùng dòng đủ biến, gồm mô hình thô và mô hình thêm 13 mức tuổi, hai mức giới, với mốc 18–24 và nữ. Dữ liệu được gộp theo tổ hợp đồng biến và nhãn, dùng tần số từng ô làm số lần xuất hiện. OR = exp(β), CI 95% = exp(β ± 1,96 SE). Đây là tỷ số odds. Không đọc OR 2 như xác suất cao gấp đôi. Các mô hình hội tụ, một số ô ít ca nên tránh suy luận sâu đến từng tổ hợp.

| So sánh | n | OR thô | OR hiệu chỉnh (CI 95%) |
|---|---:|---:|---:|
| Hằng ngày / chưa hút | 279.045 | 1,98 | 2,29 (2,18–2,39) |
| Một số ngày / chưa hút | 279.045 | 1,53 | 1,99 (1,85–2,14) |
| Đã bỏ / chưa hút | 279.045 | 2,22 | 1,57 (1,53–1,62) |
| Vận động / không | 301.412 | 0,48 | 0,55 (0,54–0,57) |
| BMI <18,5 / 18,5–<25 | 271.532 | 1,21 | 1,34 (1,20–1,49) |
| BMI 25–<30 / 18,5–<25 | 271.532 | 1,33 | 1,20 (1,16–1,24) |
| BMI ≥30 / 18,5–<25 | 271.532 | 1,57 | 1,73 (1,67–1,80) |

Tỷ lệ thô theo bốn khoảng BMI tăng dần về giá trị BMI lần lượt là 8,68%, 7,26%, 9,48% và 10,96%. Mức thấp nhất nằm ở khoảng thứ hai. Vì vậy dùng khoảng đã định thay cho giả thiết một mức tăng đều theo BMI. Nhóm dưới 18,5 chỉ có 4.687 người và khoảng ước lượng rộng hơn.

![Khoảng tin cậy của OR](../outputs/analysis/forest.png)

### Hai nhóm ngủ trung bình gần như nhau nhưng khác ở hai đuôi

Trong 304.550 phản hồi có giờ ngủ, nhóm có tiền sử ngủ trung bình 7,06 giờ và nhóm còn lại 7,02 giờ. Trung vị đều là 7. Khi chia khoảng, tỷ lệ tự báo cáo thấp nhất ở 7–8 giờ. Có 3.527 dòng thiếu giờ ngủ.

![Khoảng ngủ](../outputs/analysis/sleep.png)

| Số giờ | Dương / có thông tin | Tỷ lệ | OR theo tuổi và giới (CI 95%) |
|---|---:|---:|---:|
| 1–5 | 4.178 / 33.443 | 12,49% | 2,26 (2,17–2,35) |
| 6 | 5.670 / 66.316 | 8,55% | 1,38 (1,33–1,42) |
| 7–8 | 13.987 / 179.361 | 7,80% | 1 (mốc) |
| 9 | 1.634 / 14.707 | 11,11% | 1,18 (1,11–1,25) |
| 10–24 | 1.842 / 10.723 | 17,18% | 1,95 (1,84–2,06) |

Hồi quy dùng 298.750 dòng có thêm tuổi và giới. Khi đổi biên thành ≤6 và ≥9 giờ, OR vẫn trên 1, lần lượt 1,65 và 1,49. Mức ngủ dài có tỷ lệ thô cao nhất nhưng mức ngủ ngắn có OR hiệu chỉnh lớn hơn. Đây là mô tả dạng chữ U theo khoảng. Không suy ra ngưỡng ngủ tối ưu hay quan hệ nhân quả.

### Vận động và rượu bia

Có vận động ngoài công việc trong tháng qua đi kèm tỷ lệ 7,41% (17.364/234.251), so với 14,17% (10.366/73.156) ở nhóm không vận động. Chênh lệch ở 18–24 tuổi là −0,34 điểm phần trăm (CI 95% −0,74 đến +0,06), ở 80+ là −5,18 (−6,30 đến −4,06). Mô hình thêm tương tác vận động × tuổi cho kiểm định tỷ số hợp lý χ²(12) = 174,40, p hiệu chỉnh <0,001. Liên hệ trên thang log-odds thay đổi theo tuổi. Tình trạng sức khỏe cũng có thể hạn chế khả năng vận động.

Trong số có câu trả lời về rượu bia, nhóm có uống trong 30 ngày qua có 9.870/146.412 ca (6,74%), nhóm không uống có 15.281/129.592 (11,79%). Có 32.073 phản hồi thiếu thông tin này. Trên cùng 269.954 dòng đủ biến, OR thô 0,54 và OR theo tuổi, giới, hút thuốc 0,60 (0,58–0,62). Biến nhị phân không phân biệt người đã ngừng uống với người chưa từng uống, cũng không đo lượng. Không thể kết luận uống rượu bia có tác dụng bảo vệ.

Các so sánh hệ số hậu nghiệm và phép thử khám phá được hiệu chỉnh BH theo hai họ riêng trong effects.csv. Các CI mô tả từng ước lượng riêng, chưa hiệu chỉnh thiết kế khảo sát. Bảng age_smoking.csv, activity.csv, alcohol.csv và strata_available.csv ghi chi tiết mẫu số.

![Vận động và tuổi](../outputs/analysis/activity.png)

### Vận động và khả năng đi lại đo hai khía cạnh khác nhau

Câu hỏi vận động ghi nhận hành vi trong tháng vừa qua. Câu hỏi đi bộ hoặc leo cầu thang phản ánh khả năng thực hiện một hoạt động cụ thể. Một người có thể trả lời có vận động và vẫn gặp khó khăn khi đi lại. Trong nhóm 45–64 tuổi, tỷ lệ tiền sử ở những người vừa vận động vừa gặp khó khăn là 16,76%, cao hơn mức 7,02% ở những người không vận động nhưng không gặp khó khăn. Đó là lý do cần giữ rõ điều kiện so sánh khi đọc tỷ lệ chung.

## Từ 9.139 tổ hợp đến 40 nhóm cần kiểm tra

### Một điều kiện bổ sung có làm thay đổi tỷ lệ?

Nhóm chia 308.077 dòng train thành 215.653 dòng tìm kiếm và 92.424 dòng đối chiếu, phân tầng theo nhãn với seed 42. Tập đối chiếu này nằm trong dữ liệu từng dùng để khám phá. Các phép kiểm dưới đây vì thế chỉ là kiểm tra nội bộ. Tập validation của luật Apriori và FP-Growth được dùng riêng ở phần sau.

Với 38 trường, có 703 cách chọn hai trường và 8.436 cách chọn ba trường. Mỗi cách chọn lại có nhiều tổ hợp giá trị. Nhóm bỏ các mức thiếu, yêu cầu mỗi ô có ít nhất 800 người và giữ ô có mức tăng lớn nhất so với nhóm cha có tỷ lệ cao nhất. Nhóm cha được tạo bằng cách bỏ một điều kiện. Có 11 bộ biến không có ô đủ lớn.

Ví dụ, trong 1.297 người cùng báo đột quỵ và bệnh thận ở phần tìm kiếm, có 721 người báo tiền sử bệnh tim (55,59%). Trong hai điều kiện riêng, đột quỵ có tỷ lệ cao hơn (35,94%). Mức tăng 19,65 điểm phần trăm giúp tổ hợp này đứng đầu danh sách. Vì nhóm cha bao gồm cả nhóm con, bước đối chiếu cần tách hai nhóm để tránh đếm trùng.

### Kiểm tra trên những dòng còn lại

Ở mỗi cỡ tổ hợp, chọn 20 nhóm có mức tăng dương theo thứ tự giảm dần, tránh lặp nhóm cha và giới hạn mỗi biến xuất hiện sáu lần trong cả danh sách. Giữ cố định các điều kiện của nhóm cha, rồi so những người thỏa điều kiện thêm với những người có câu trả lời hợp lệ khác. Các hàng dưới lấy từ phần đối chiếu.

| Điều kiện giữ cố định | Điều kiện thêm | Có điều kiện | Nhóm còn lại | Chênh (điểm %) |
|---|---|---:|---:|---:|
| Đã đột quỵ | Bệnh thận | 284/542 | 1.100/3.295 | +19,01 |
| Ngủ 10–24 giờ | Viêm khớp | 371/1.445 | 211/1.804 | +13,98 |
| Nam, đã đột quỵ | Từng được chẩn đoán trầm cảm | 206/410 | 549/1.374 | +10,29 |
| COPD và đái tháo đường | Khó nghe | 202/422 | 504/1.382 | +11,40 |
| Viêm khớp và khó nhìn | Hen | 196/701 | 430/1.768 | +3,64 |

COPD là bệnh phổi tắc nghẽn mạn tính. Nhóm dùng kiểm định Fisher hai phía và hiệu chỉnh Benjamini–Hochberg (BH) cho 40 so sánh. Có 37 nhóm đồng thời có chênh lệch dương và q < 0,05. Số này phụ thuộc vào cách chọn ứng viên, không phải 37 kết luận độc lập.

Ở hàng cuối, khoảng tin cậy Newcombe 95% của chênh lệch là −0,16 đến +7,59 điểm phần trăm, q = 0,068. Cả hai nhóm đều có tỷ lệ cao nhưng bằng chứng về thông tin tăng thêm từ tiền sử hen còn yếu. Hai trường hợp còn lại chưa vượt ngưỡng liên quan đến khó nghe ở nhóm không vận động từng bị ung thư da và chiều cao trên 1,85 m ở nhóm không vận động có viêm khớp.

Nguồn đối chiếu trong [bảng tìm kiếm](../outputs/research/search/screen.csv) và [40 nhóm đã chọn](../outputs/research/search/check.csv).

## Tỷ lệ cao có đồng nghĩa với tương tác mạnh?

### Đột quỵ và bệnh thận

Một nhóm có thể có tỷ lệ tiền sử cao chỉ vì mỗi điều kiện riêng đã gắn với tỷ lệ cao. Để kiểm tra phần vượt mức cộng, gọi R₁₁ là tỷ lệ ở người thỏa cả hai điều kiện, R₁₀ và R₀₁ là tỷ lệ khi chỉ thỏa từng điều kiện, R₀₀ là tỷ lệ khi không thỏa điều kiện nào. Tương tác trên thang cộng được đo bằng R₁₁ − R₁₀ − R₀₁ + R₀₀.

| Đột quỵ | Bệnh thận | Số ca | Số trả lời hợp lệ | Tỷ lệ |
|---|---|---:|---:|---:|
| Không | Không | 5.918 | 84.386 | 7,01% |
| Không | Có | 926 | 3.671 | 25,22% |
| Có | Không | 1.100 | 3.295 | 33,38% |
| Có | Có | 284 | 542 | 52,40% |

Trong nhóm đã đột quỵ, chênh lệch theo bệnh thận là 19,01 điểm phần trăm. Trong nhóm chưa đột quỵ, chênh lệch tương ứng là 18,21 điểm. Hiệu hai chênh lệch chỉ còn 0,80 điểm (CI 95% từ −3,92 đến 5,52, q = 0,924). Tỷ lệ 52,40% vì vậy có thể cùng tồn tại với bằng chứng yếu về tương tác.

### Những cặp nào còn đáng chú ý sau khi xét cơ cấu tuổi và giới?

| Cặp điều kiện | Thô (điểm %) | Chuẩn hóa (điểm %) | CI 95% sau chuẩn hóa | q sau chuẩn hóa | n còn lại |
|---|---:|---:|---:|---:|---:|
| Đột quỵ và bệnh thận | +0,80 | +2,83 | −2,74 đến 8,39 | 0,491 | 45.446 |
| COPD và đái tháo đường | +3,32 | +4,88 | 2,07 đến 7,68 | 0,003 | 65.368 |
| Ngủ 10–24 giờ và viêm khớp | +4,07 | +4,19 | 0,91 đến 7,46 | 0,035 | 62.069 |
| Từ 80 tuổi và nặng trên 100 kg | +11,09 | +8,75 | 2,93 đến 14,56 | 0,011 | 82.932 |

Ở người không báo viêm khớp, tỷ lệ khi ngủ 10–24 giờ và khi ngủ dưới 10 giờ lần lượt là 11,70% và 5,33%. Ở người báo viêm khớp, hai mức là 25,67% và 15,24%. Chênh lệch theo thời lượng ngủ lớn hơn ở nhóm thứ hai. Khoảng 10–24 giờ khá rộng và có thể bao gồm những câu trả lời bất thường.

Nhóm chỉ giữ các tầng tuổi × giới có ít nhất 20 người trong từng ô, rồi dùng tỷ trọng gộp của mỗi tầng để chuẩn hóa. Nếu tuổi đã là điều kiện thì chỉ chuẩn hóa theo giới. Khoảng tin cậy Wald coi các ô là độc lập và giữ cố định trọng số. BH được áp dụng riêng cho 20 phép thử thô và 20 phép thử chuẩn hóa. Có 6 cặp đạt q < 0,05 ở phân tích thô và 8 cặp sau chuẩn hóa.

Cách lọc làm thay đổi cả thành phần mẫu và trọng số. Cặp tuổi và cân nặng đặc biệt nhạy với cách đặt mốc, giới và chiều cao. Các kết quả này gợi ý câu hỏi tiếp theo về cấu trúc dữ liệu, chưa xác định cơ chế sinh học. Xem [số đếm từng ô và các khoảng tin cậy](../outputs/research/interactions/contrasts.csv).

## Tổ hợp đặc điểm và nhóm hồ sơ

### Luật nào cho biết nhiều hơn một điều kiện riêng?

Mỗi phản hồi train là một giao dịch. Tuổi được chia 18–44, 45–64, ≥65, BMI theo bốn khoảng ở phần thống kê. Giữ bốn mức hút, hai mức vận động và bốn mức đái tháo đường. Bỏ mục bị thiếu, giữ giao dịch trong mẫu số. Chỉ dòng dương mới mang mục đích heart_history=1. Hai câu hỏi thành phần không tham gia. Mỗi luật báo cáo có một hoặc hai điều kiện và một kết luận là tiền sử dương.

Với N giao dịch, a thỏa điều kiện, y dương và b thỏa cả hai, support = b/N, confidence = b/a và lift = confidence/(y/N). Support tối thiểu 0,5% đòi hỏi ít nhất 1.541 ca cùng thỏa trên train. Apriori mở rộng tập ứng viên theo độ dài, FP-Growth nén các tiền tố và khai phá cây điều kiện. Cùng ma trận Boolean và tối đa ba mục, cả hai trả về 354 tập phổ biến có số đếm trùng khớp và 39 luật có lift > 1.

Chuẩn bị giao dịch mất 3,02 giây. Một lượt đo với mlxtend 0.23.4 cho Apriori 1,15 giây và FP-Growth 351,56 giây. Trong phiên bản này, bước tổng hợp support của FP-Growth duyệt các dòng để xử lý dữ liệu khuyết kể cả khi ma trận đã mã hóa. Thời gian gồm chi phí cài đặt thư viện, chỉ có một lần đo, không đủ để kết luận thuật toán nào luôn nhanh hơn.

### Kiểm tra luật trên 66.017 dòng validation

Chọn năm luật đôi có mức tăng Δ lớn nhất trên train so với điều kiện đơn mạnh hơn. Nếu hòa, ưu tiên nhiều ca, sau đó theo tên. Thêm luật đơn có confidence cao nhất làm mốc. Không đổi danh sách sau khi đếm lại.

| Điều kiện | Train | Ca / thỏa trên validation | Validation | Lift | Δ điểm % |
|---|---:|---:|---:|---:|---:|
| Không vận động + đã bỏ hút | 19,62% | 875 / 4.379 | 19,98% | 2,21 | +5,53 |
| ≥65 + đái tháo đường | 27,18% | 1.387 / 5.123 | 27,07% | 3,00 | +5,08 |
| ≥65 + không vận động | 22,46% | 1.554 / 6.769 | 22,96% | 2,54 | +5,51 |
| Đái tháo đường + đã bỏ hút | 27,00% | 822 / 2.956 | 27,81% | 3,08 | +5,81 |
| ≥65 + đã bỏ hút | 21,00% | 1.775 / 8.218 | 21,60% | 2,39 | +4,15 |
| Đái tháo đường | 21,81% | 2.001 / 9.096 | 22,00% | 2,44 | — |

Hai cột phần trăm train và validation là confidence. Ví dụ, luật ≥65 và đái tháo đường có support 1.387/66.017 = 2,10%, confidence 27,07% (Wilson 95% 25,87–28,31%) và lift 27,07% / 9,03% ≈ 3. So với riêng tuổi ≥65 (17,45%), mức tăng là 9,62 điểm phần trăm. So với riêng đái tháo đường, mức tăng còn 5,08 điểm.

Cả năm luật đôi giữ Δ dương. Luật đái tháo đường và đã bỏ hút có confidence cao nhất trong năm luật trên validation, nhưng chỉ bao phủ 822 ca. Luật ≥65 và đã bỏ hút bao phủ 1.775 ca dù confidence thấp hơn. Các nhóm có thể chồng lấn, không cộng số ca giữa luật. Đây là đồng xuất hiện trong mẫu, chưa chứng minh tương tác sinh học. Bảng rules.csv chứa CI, số đếm và chỉ số cả hai tập.

![Mức tăng của năm luật](../outputs/mining/rules.png)

### Chọn số cụm trước khi nhìn nhãn

MiniBatchKMeans dùng BMI, giờ ngủ, thứ bậc tuổi 0–12, tình trạng hút và vận động. Điền trung vị train và chuẩn hóa ba biến số, mã hóa one-hot hai biến còn lại với mức thiếu riêng. Khoảng cách giữa hai mức tuổi liên tiếp được coi bằng nhau dù nhóm biên có độ rộng khác. Trên 5.000 cặp ngẫu nhiên, tỷ trọng khoảng cách bình phương của BMI, ngủ, tuổi, hút, vận động là 24,3%, 25,9%, 25,3%, 15,4% và 9,2%. Ba biến số chiếm phần lớn khoảng cách.

Chạy với batch 2.048, 10 lần khởi tạo, seed 21, 42, 84. Silhouette đo độ tách trên cùng 3.000 dòng. ARI trung bình ba cặp seed đo mức nhất quán sau khi loại ảnh hưởng trùng ngẫu nhiên, không cần đồng nhất tên cụm.

| k | Silhouette TB | ARI TB | Cụm nhỏ nhất qua các seed |
|---|---:|---:|---:|
| 2 | 0,197 | 0,704 | 42,00% |
| 3 | 0,191 | 0,506 | 15,94% |
| 4 | 0,187 | 0,556 | 13,53% |
| 5 | 0,184 | 0,644 | 11,23% |
| 6 | 0,172 | 0,449 | 9,20% |

Chỉ k = 2 đạt đồng thời tỷ trọng tối thiểu 3% và ARI ≥0,70. Khóa tâm seed 42 trước khi ghép nhãn, dùng lại tâm này cho validation. Silhouette thấp và ARI sát ngưỡng cho thấy cách chia chỉ phù hợp mô tả, chưa đủ để coi là hai kiểu bệnh tách biệt.

### Đảo thứ tự khi xét trong cùng khoảng tuổi

| Đặc điểm train | Cụm 1 · trẻ hơn, ngủ ngắn | Cụm 2 · lớn tuổi, ngủ dài hơn |
|---|---:|---:|
| Số phản hồi | 144.289 | 163.788 |
| Tuổi thường gặp | 35–39 | 65–69 |
| BMI trung vị | 28,37 | 26,63 |
| Giờ ngủ trung vị | 6 | 8 |
| Đang hút / có thông tin | 14,62% | 10,03% |
| Có tiền sử | 6.785 (4,70%) | 21.041 (12,85%) |
| Có tiền sử trong nhóm ≥65 | 1.655 / 7.642 (21,66%) | 17.242 / 102.063 (16,89%) |

![Chân dung cụm](../outputs/mining/clusters.png)

Trên validation, tỷ lệ chung là 4,72% và 12,87%. Trong nhóm từ 65 tuổi, cụm 1 lại cao hơn với 382/1.615 (23,65%) so với 3.686/21.698 (16,99%). Cụm 1 có rất ít người cao tuổi nên tỷ lệ gộp thấp. Khoảng tuổi rộng còn khác biệt bên trong, và tuổi đã tham gia tạo cụm. Không dùng kết quả này để gán mức nguy hiểm cho từng cá nhân. Các mẫu số đặc điểm bằng n cụm trừ số thiếu từng cột trong clusters.csv.

### Vì sao thứ tự thay đổi?

Trong train, tỷ trọng người từ 65 tuổi tính trên toàn cụm là 7.642/144.289 (5,30%) ở cụm 1 và 102.063/163.788 (62,31%) ở cụm 2. Như vậy khi so tỷ lệ chung, nhóm tuổi có tỷ lệ tiền sử cao nhận trọng số lớn hơn nhiều ở cụm 2. Khi chỉ xét nhóm từ 65 tuổi, khác biệt về cơ cấu này giảm, làm lộ ra thứ tự khác giữa hai cụm.

Hai bước kiểm tra bổ sung cho nhau. Đối chiếu trên validation cho biết thứ tự đảo chiều có lặp lại hay không. Đổi thuật toán ở phần tiếp theo cho biết các hồ sơ có còn được xếp gần nhau khi thay cách phân nhóm hay không. Phần mở rộng còn thay đổi bộ biến và mẫu, do đó chỉ so sánh thuật toán trong cùng thiết kế.

## Phân cụm có ổn định khi lấy lại mẫu?

Để kiểm tra mức phụ thuộc vào thuật toán, nhóm mở rộng từ hồ sơ ban đầu sang 24 trường gồm nhân khẩu học, thể trạng, hành vi, sức khỏe tự đánh giá, bệnh kèm và hạn chế chức năng. Biến số được chia khoảng cố định, danh mục được mã hóa one-hot và giá trị thiếu có mức riêng. Nhãn cùng hai trường cấu thành nhãn đều bị loại khỏi quá trình tạo cụm.

Từ 20.000 hồ sơ train, mỗi lần lấy 3.000 dòng với một trong ba seed 42, 21 và 84. Cả ba phương pháp thử từ 2 đến 5 cụm. Độ ổn định được đo bằng trung bình Adjusted Rand Index (ARI) giữa các cách gán trên cùng 4.000 hồ sơ khác. Silhouette được tính trên 1.500 hồ sơ đầu của phần đối chiếu. Với Ward, nhóm dùng tâm gần nhất để gán hồ sơ mới. Đây là bước xấp xỉ sau phân cụm phân cấp.

![Mức phân tách và độ ổn định của 12 cấu hình](../outputs/research/charts/clusters.png)

| Phương pháp với hai cụm | Silhouette | ARI | Tỷ trọng nhỏ nhất qua ba lần |
|---|---:|---:|---:|
| Ward | 0,2093 | 0,5170 | 5,05% |
| Gaussian Mixture, ma trận hiệp phương sai đường chéo | 0,1541 | 0,8973 | 23,30% |
| MiniBatch K-Means | 0,1284 | 0,7873 | 31,93% |

Trong các cấu hình có ARI ít nhất 0,5 và mọi cụm chiếm ít nhất 5%, Ward hai cụm có silhouette cao nhất. Tuy nhiên, tỷ trọng nhỏ nhất chỉ vượt ngưỡng 0,05 điểm phần trăm. Nếu ưu tiên khả năng lặp lại khi đổi mẫu, Gaussian Mixture hai cụm đáng chú ý hơn.

Sau khi chọn cấu hình, nhóm mới ghép nhãn. Với Ward ở seed 42, cụm thứ nhất có 146/801 ca (18,23%), cụm thứ hai có 201/3.199 ca (6,28%). Tỷ lệ khó đi lại trong số trả lời hợp lệ là 77,46% và 4,14%. Tỷ lệ ô thiếu cũng khác rõ, 9,72% và 0,90%. Một phần cấu trúc cụm có thể phản ánh cách trả lời khảo sát. Không đồng nhất số hiệu cụm với những cụm ở thí nghiệm trước.

Nguồn gồm [36 lần chạy](../outputs/research/clusters/runs.csv) và [hồ sơ sau phân cụm](../outputs/research/clusters/profile.csv).

## Sáu thông tin bổ sung giúp phân loại đến đâu?

### Thiết kế đối chứng

Tám đầu vào gồm nhóm tuổi, giới, BMI, hút thuốc, vận động, giờ ngủ, đái tháo đường và uống rượu bia. Chọn trước để có thể nhập ngắn gọn. Loại ID, cờ đầy đủ, tập chia, nhãn và hai cột tạo nhãn. Trung vị cho hai biến số, chuẩn hóa, mức thiếu riêng và one-hot cho danh mục được fit trong từng fold. Cấu hình có trọng số balanced tăng trọng số lớp ít gặp trong lúc học. Không thay tỷ lệ lớp khi đánh giá.

Trên mẫu phân tầng 60.000 dòng train, dùng chung ba fold xáo trộn seed 42. Logistic thử C bằng 0,1 và 1. Rừng 200 cây thử độ sâu 8 và 16, lá tối thiểu 5 và 30. Mỗi cấu hình thử với và không có trọng số. Chọn AP trung bình cao nhất từng họ và loại trọng số, hòa thì ưu tiên C nhỏ, rừng nông và lá lớn. Fit lại trên 308.077 dòng. AP là tổng precision theo phần tăng recall khi quét ngưỡng, có mốc điểm hằng bằng tỷ lệ dương.

| Mô hình | AP validation | ROC-AUC | Recall tại 0,5 |
|---|---:|---:|---:|
| Điểm hằng theo train | 0,0903 | 0,5000 | 0% |
| Logistic tuổi và giới | 0,2140 | 0,7613 | 0% |
| Logistic 8 biến, C = 1 | 0,2657 | 0,7982 | 1,74% |
| Logistic 8 biến, C = 0,1 | 0,2657 | 0,7982 | 1,74% |
| Logistic cân bằng | 0,2651 | 0,7984 | 77,14% |
| Rừng mặc định trọng số | 0,2675 | 0,8000 | 0% |
| Rừng cân bằng | 0,2669 | 0,8002 | 76,66% |

Cùng Logistic và C = 1, thêm sáu biến làm AP tăng 0,0517. Đổi từ Logistic đã chọn sang rừng chỉ tăng 0,0018. Với rừng không trọng số, AP CV trung bình 0,2606, độ lệch chuẩn 0,0099. Cấu hình thắng validation có độ sâu 16 và lá tối thiểu 30. Chênh lệch nhỏ chưa chứng minh ưu thế ổn định của rừng. Trọng số làm thay đổi mạnh số dự đoán dương tại 0,5 dù AP thay đổi ít.

### Tách bài toán xếp hạng và quyết định

Tại 0,5, rừng được chọn không dự đoán dương trên validation, vì vậy precision không xác định. Chọn ngưỡng tối đa F2 = 5TP / (5TP + 4FN + FP) trên validation, ưu tiên recall rồi ngưỡng cao hơn nếu hòa. Với điểm ≥0,08949624743313683, mô hình nhận diện 4.764 ca, bỏ sót 1.199 và báo dương sai 20.171. Recall 79,89%, precision 19,11%, F2 0,4882. Ngưỡng thấp phản ánh ưu tiên giảm bỏ sót trong thí nghiệm.

Cùng pipeline và ngưỡng trên 37.108 dòng validation đủ 40 trường (3.248 dương), AP đạt 0,2651 thay vì 0,2675, tỷ lệ nền 8,75% thay vì 9,03%. Recall tăng lên 81,22% trong khi precision giảm còn 18,56%. Hai mẫu lồng nhau và có thành phần khác nhau. Không thể kết luận việc loại thiếu làm mô hình tốt hơn.

### Đánh giá test một lần sau khóa

Trên 66.017 dòng test, AP là 0,2681, ROC-AUC 0,7981, F1 0,3051 và F2 0,4841. Trong 25.121 dự đoán dương có 4.741 ca đúng, precision 18,87%. Trong 5.962 ca dương, mô hình nhận diện 79,52%. Có 39.675 âm đúng, 20.380 dương sai và 1.221 âm sai. Mỗi ca nhận diện đúng đi kèm khoảng 4,3 báo dương sai.

![Đường PR và ma trận nhầm lẫn](../outputs/modeling/test.png)

| Phân nhóm | n | Ca dương | Nhận diện | Bỏ sót | Dương sai | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 18–44 | 19.848 | 292 | 53 | 239 | 607 | 18,15% |
| 45–64 | 21.051 | 1.450 | 854 | 596 | 4.862 | 58,90% |
| ≥65 | 23.768 | 4.124 | 3.796 | 328 | 14.695 | 92,05% |
| Thiếu tuổi | 1.350 | 96 | 38 | 58 | 216 | 39,58% |
| Nữ | 35.035 | 2.484 | 1.768 | 716 | 9.355 | 71,18% |
| Nam | 30.982 | 3.478 | 2.973 | 505 | 11.025 | 85,48% |

Người từ 65 tuổi chiếm 69,2% ca dương nên kết quả chung phản ánh nhiều nhất nhóm này. Ở người trẻ, 239/292 ca bị bỏ sót. Ngược lại, nhóm ≥65 có 14.695 dương sai trên 19.644 người âm. Chênh lệch cho thấy hạn chế khi áp dụng một ngưỡng cho mọi hồ sơ. Giữ nguyên ngưỡng đã khóa. Nghiên cứu tiếp theo cần kiểm định trên mẫu khác và đánh giá hiệu chỉnh điểm trước khi cân nhắc ứng dụng.

![Recall theo tuổi](../outputs/modeling/recall.png)


### Đối chứng sau khám phá · thông tin nào bổ sung cho tám đầu vào?

![So sánh nhóm biến](../outputs/analysis/blocks.png)

Giữ Logistic với C = 1 và ba fold phân tầng giống nhau trên toàn bộ train. Mỗi dòng được chấm bởi mô hình không học trên dòng đó. Tính AP trên 308.077 điểm ngoài fold ghép lại. Bộ tám biến đạt 0,2622. Thêm riêng mất răng đạt 0,2697, sáu hạn chế chức năng đạt 0,2890, sức khỏe tự đánh giá đạt 0,3156. Bảy bệnh khác ngoài đái tháo đường đạt 0,3335. Ghép cả bốn nhóm thành 23 biến đạt 0,3601.

Mất răng có liên hệ thô khá cao nhưng chỉ tăng AP khoảng 0,0075 khi đã có tám biến. Một phần thông tin có thể trùng với tuổi hoặc các biến khác. Bảy bệnh đi kèm tăng AP 0,0714, song số trường thêm khác nhau nên không coi đây là so sánh hiệu quả trên từng câu hỏi.

Các nhóm biến được chọn sau khi xem train. Điểm ngoài fold vẫn có thể lạc quan do bước chọn nhóm, và một số thông tin phản ánh tình trạng sau biến cố. Đây là thí nghiệm khám phá khả năng nhận diện tiền sử. Không dùng các điểm này để thay đổi mô hình đã khóa hoặc so trực tiếp với điểm test. Cần dữ liệu độc lập để kiểm tra khả năng khái quát.

## Có cần dùng cả 38 thuộc tính?

### So sánh trên 60.000 dòng train

Nhóm dùng 60.000 phản hồi, trong đó 5.419 người có tiền sử, chia ba phần phân tầng với seed 42. Mỗi lần mô hình học trên hai phần và chấm điểm phần còn lại. Ghép các điểm ngoài fold (OOF) rồi tính AP và ROC-AUC. Các cấu hình dùng cùng dòng và cùng cách chia. Toàn bộ bước chọn biến học trong phần huấn luyện của từng fold.

Để so sánh các bộ biến trên cùng thang đo, nhóm chia biến số theo các khoảng cố định rồi mã hóa one-hot, giữ mức riêng cho thiếu. Cách này khác thí nghiệm 23 biến ở chương trước vốn giữ BMI và giờ ngủ dạng số. Do đó, mốc tám biến cũng thay đổi. E1 đến E10 đều dùng hồi quy Logistic sau bước chọn biến.

| Mã | Cấu hình | Số đầu vào | AP | ROC-AUC |
|---|---|---:|---:|---:|
| E0 | Điểm hằng theo phần học | 0 | 0,0903 | 0,4999 |
| E1 | Tuổi và giới | 2 | 0,2120 | 0,7570 |
| E2 | Tám câu hỏi của ứng dụng | 8 | 0,2680 | 0,7994 |
| E3 | Toàn bộ biến ngoài hai cột tạo nhãn | 38 | 0,3668 | 0,8468 |
| E4 | Nhân khẩu học, hành vi và BMI | 11 | 0,2527 | 0,7893 |
| E5 | Thông tin tương hỗ (MI) | 15 | 0,3559 | 0,8406 |
| E6 | Chọn bằng L1 rồi khớp lại | 18–23 | 0,3697 | 0,8479 |
| E7 | Loại biến đệ quy có kiểm chứng chéo | 22–30 | 0,3667 | 0,8466 |
| E8 | Chọn theo SHAP tuyến tính | 15 | 0,3332 | 0,8387 |
| E9 | Đủ 38 và bốn tổ hợp bổ sung | 42 | 0,3655 | 0,8465 |

### Vì sao ít biến hơn vẫn có thể xếp hạng tốt?

L1 với C = 0,01 loại một biến khi mọi hệ số của biến đó đều bằng 0. Ba lần chọn giữ 18, 23 và 21 biến. E7 lần lượt xét 38, 30, 22, 14 và 8 biến. Mỗi vòng loại nhóm có tổng trị tuyệt đối hệ số nhỏ, dùng ba fold bên trong để chọn số biến. E5 xếp hạng theo thông tin riêng của từng biến với nhãn. E8 cộng mức đóng góp tuyệt đối trung bình của các cột mã hóa thuộc cùng một biến.

Cùng giữ 15 biến, E5 hơn E8 khoảng 0,0227 AP. Biến giúp giải thích mô hình đã học có thể trùng thông tin với biến khác. Khi giới hạn số câu hỏi, thứ hạng giải thích tự nó chưa đủ để xác định tập đầu vào tốt nhất.

E9 bổ sung tuổi × giới, tuổi × đái tháo đường, ngày thể chất × tinh thần kém và đi lại × vận động. AP giảm 0,0013 so với E3. Một liên hệ đáng chú ý trong phân tích mô tả có thể cung cấp rất ít thông tin mới khi mô hình đã có nhiều biến tương quan.

Nguồn gồm [kết quả từng fold](../outputs/research/models/metrics.csv), [tập biến](../outputs/research/models/selected.csv) và [vòng chọn bên trong](../outputs/research/models/rfecv.csv).

## Đổi thuật toán hay bổ sung thông tin?

### Bảy thuật toán dùng cùng 38 biến

Trên cùng 60.000 dòng và ba fold, nhóm so sánh năng lực xếp hạng cùng sai số Brier. Brier là trung bình bình phương chênh lệch giữa điểm lớp dương và nhãn 0 hoặc 1. Giá trị thấp hơn cho thấy sai số bình phương nhỏ hơn. AP đánh giá thứ tự xếp hạng và có thể cao ngay cả khi điểm chưa được hiệu chỉnh tốt.

| Thuật toán | AP | ROC-AUC | Brier |
|---|---:|---:|---:|
| Logistic Regression | 0,3668 | 0,8468 | 0,0679 |
| HistGradientBoosting | 0,3635 | 0,8464 | 0,0679 |
| Random Forest | 0,3580 | 0,8387 | 0,0690 |
| Extra Trees | 0,3572 | 0,8394 | 0,0689 |
| AdaBoost | 0,3367 | 0,8317 | 0,1325 |
| Bernoulli Naive Bayes | 0,3315 | 0,8297 | 0,1592 |
| Decision Tree | 0,3068 | 0,8066 | 0,0717 |

Logistic và HistGradientBoosting cách nhau 0,0033 AP. Trong khi đó, cùng Logistic, chuyển từ tám lên 38 biến tăng 0,0988 AP. So sánh này áp dụng cho các cấu hình đã chạy. Chưa có bằng chứng rằng Logistic sẽ luôn dẫn đầu sau khi tối ưu từng thuật toán.

### E10 · Bỏ từng nhóm khỏi mô hình đầy đủ

![Mức giảm AP khi bỏ từng nhóm thông tin](../outputs/research/charts/ablation.png)

Bỏ tám bệnh đi kèm làm AP giảm từ 0,3668 xuống 0,3276. Bỏ nhóm nhân khẩu học làm AP còn 0,3438. Ngược lại, khi đã có đủ những thông tin khác, bỏ riêng thể trạng, hành vi hoặc chức năng làm AP tăng dưới 0,001. Các chênh lệch nhỏ này có thể dao động theo mẫu.

Điều này giải thích vì sao thêm hạn chế chức năng vào tám câu hỏi ban đầu có ích, nhưng bỏ nhóm này khỏi 38 biến lại ít ảnh hưởng. Khả năng đi lại và sức khỏe tự đánh giá đã có liên hệ với nhau (Cramér’s V = 0,457 trên phần tìm kiếm). Giá trị bổ sung của một nhóm phụ thuộc vào những thông tin đã có. Xem [bảng liên hệ giữa các biến](../outputs/research/search/redundancy.csv).

## Kết quả có giữ khi dùng toàn bộ train?

### Lặp lại đối chứng trên 308.077 phản hồi

Nhóm giữ ba fold phân tầng, cùng quy tắc chia khoảng và cùng C của bước chọn L1. Mỗi dòng chỉ nhận điểm từ mô hình không học trên dòng đó. Cột AP gộp được tính trên toàn bộ dự đoán ngoài fold. Mẫu 60.000 ở trên nằm trong tập này nên hai lần chạy có chung quan sát.

| Đầu vào Logistic | AP fold 1 | AP fold 2 | AP fold 3 | AP gộp | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Chỉ cờ thiếu | 0,1154 | 0,1156 | 0,1132 | 0,1167 | 0,5646 |
| E2 · Tám biến | 0,2713 | 0,2632 | 0,2637 | 0,2659 | 0,7986 |
| E3 · Đủ 38 biến | 0,3760 | 0,3726 | 0,3689 | 0,3724 | 0,8498 |
| E6 · L1 chọn 28–29 biến | 0,3752 | 0,3717 | 0,3694 | 0,3720 | 0,8497 |
| E3 · Điền mức phổ biến | 0,3726 | 0,3687 | 0,3654 | 0,3688 | 0,8477 |

Khi mở rộng từ 8 lên 38 biến, AP tăng trong cả ba fold. Chênh lệch gộp là 0,1065, tương đương khoảng 40% so với mốc tám biến. Đây là mức tăng tương đối của AP, không phải phần trăm người được phân loại đúng.

Ở mẫu nhỏ hơn, L1 dẫn trước bộ đầy đủ 0,0029 AP. Trên toàn train, bộ đầy đủ nhỉnh hơn 0,0004 và L1 vẫn cao hơn ở fold thứ ba. L1 giữ 28, 29 và 28 biến, so với 18–23 biến trước đó. Cùng tham số phạt không bảo đảm cùng độ thưa khi số quan sát thay đổi. Dữ liệu hiện tại chưa đủ để khẳng định một trong hai phương án vượt trội.

### Câu bỏ trống cũng mang thông tin

Trong 708 người thiếu câu trả lời về đột quỵ, có 205 người báo tiền sử bệnh tim (28,95%). Trong 307.369 người có trả lời, có 27.621 ca (8,99%). Chênh lệch gần 20 điểm phần trăm rất lớn nhưng nhóm thiếu chỉ chiếm 0,23% train. Không thể suy ra rằng những người bỏ trống đều từng bị đột quỵ.

Khi toàn bộ đầu vào chỉ còn các cờ thiếu, AP đạt 0,1167, cao hơn mốc tỷ lệ dương khoảng 0,0903. Trên bộ 38 biến, việc thay mức thiếu bằng mức phổ biến nhất học trong mỗi fold làm AP giảm khoảng 0,0036. Một phần tín hiệu có thể đến từ cách tổ chức khảo sát, khả năng trả lời hoặc cách chọn những dòng xác định được nhãn. Chưa đủ thông tin để xác định cơ chế thiếu.

### Phạm vi sử dụng

Mô hình mở rộng có thể tận dụng câu trả lời về bệnh đi kèm, chụp CT hoặc tình trạng sức khỏe sau biến cố. Nhóm giữ mô hình tám biến cho ứng dụng và giữ nguyên đánh giá test trước đó. Không so trực tiếp AP ngoài fold 0,3724 với AP test 0,2681 để kết luận mô hình mới đã thắng trên dữ liệu chưa thấy.

Nguồn gồm [đối chứng toàn train](../outputs/research/scale/metrics.csv), [các biến được chọn](../outputs/research/scale/selected.csv) và [mẫu thiếu](../outputs/research/search/missing.csv).

## Khi các cách giải thích mô hình khác nhau

### Giải thích Logistic 38 biến trên mẫu 60.000

Với Logistic, điểm trước phép biến đổi sigmoid là log-odds. Đóng góp SHAP tuyến tính của một cột mã hóa bằng hệ số nhân với sai lệch giữa giá trị của hồ sơ và trung bình trong fold học. Nhóm cộng các đóng góp có dấu của cùng một biến trước khi lấy trung bình trị tuyệt đối trên phần ngoài fold. Tổng đóng góp cộng giá trị nền khớp với log-odds của từng hồ sơ.

Hai cách đối chiếu trả lời những câu hỏi khác nhau. Hoán vị đồng thời các cột thuộc một biến năm lần đo mức giảm AP khi làm mất liên hệ giữa biến đó với từng hồ sơ. Biên độ hệ số là chênh lệch giữa hệ số lớn nhất và nhỏ nhất của các mức. Một mức hiếm có thể làm biên độ lớn dù chỉ ít hồ sơ nhận đóng góp đó.

![Đối chiếu thứ hạng của ba phương pháp](../outputs/research/charts/importance.png)

Tuổi và sức khỏe tự đánh giá đứng đầu theo cả ba thước đo. Đột quỵ đứng thứ 12 theo SHAP trung bình nhưng thứ ba khi đo mức giảm AP do hoán vị. Một tín hiệu mạnh ở một số ít hồ sơ có thể giúp đưa ca dương lên đầu danh sách, dù đóng góp tuyệt đối trung bình trên mọi người không lớn.

Khi hai biến tương quan, hoán vị một biến có thể tạo những hồ sơ hiếm gặp. Vì thế nhóm đọc đồng thời thứ hạng, kết quả bỏ nhóm và tỷ lệ quan sát. Các thứ hạng này thuộc Logistic 38 biến trên train. SHAP của Random Forest tám biến ở phần tiếp theo sử dụng mô hình, mẫu và thang điểm khác.

Xem [ba thước đo theo từng fold](../outputs/research/models/importance.csv).

## Mô hình dựa vào thông tin nào?

### Giải thích 500 hồ sơ validation

TreeExplainer sử dụng phân bố đường đi trong các cây của đúng Random Forest đã khóa. Mẫu ngẫu nhiên seed 42 có 44/500 ca dương. Lấy đầu ra lớp 1 và cộng có dấu các cột one-hot của từng biến trong mỗi hồ sơ, rồi tính trung bình trị tuyệt đối. Điểm nền là 0,09034. Trên 500 dòng, sai số tuyệt đối lớn nhất giữa nền cộng đóng góp và điểm pipeline là 2,22 × 10⁻¹⁵, dưới giới hạn 10⁻⁵.

![SHAP toàn cục](../outputs/explain/global.png)

Tuổi (0,03972), đái tháo đường (0,02734) và giới (0,02032) có đóng góp tuyệt đối trung bình cao nhất. Giờ ngủ chỉ đạt 0,00424 dù phân tích theo khoảng cho thấy hai đuôi khác rõ. Thống kê xét một liên hệ theo nhóm, còn SHAP cho biết mức thay đổi điểm của mô hình đã dùng cả tám biến. Phần đông mẫu ở gần khoảng ngủ giữa cũng làm đóng góp trung bình của hai đuôi nhỏ đi.

Ở nhóm 75–79 trong mẫu SHAP, đóng góp trung bình của tình trạng hút là +0,0268 cho 10 người đã bỏ và −0,0195 cho 17 người chưa hút. Chỉ có hai người hút hằng ngày ở tầng này. Không dùng các ô nhỏ để khẳng định lại thứ tự giữa người đang hút và đã bỏ trên train.

### Hai hồ sơ ở hai phía ngưỡng

Chọn hồ sơ đủ tám trường gần phân vị 25 và 75 của điểm trong mẫu giải thích, mỗi phía một ví dụ. Ở ví dụ thứ nhất, nhóm tuổi 25–29 đóng góp −0,06545, lớn hơn phần tăng do từng hút +0,02043. Điểm cuối 0,02509 dưới ngưỡng. Ví dụ thứ hai có đóng góp của đái tháo đường +0,09293 và tuổi −0,04551, cho điểm 0,13211 trên ngưỡng. Các biến có thể tương quan. Không diễn giải một thanh SHAP như kết quả thay đổi hành vi.

![Hai ví dụ cục bộ](../outputs/explain/local.png)

### Bốn trang liên kết với kết quả

Trang Khảo sát tách mẫu có nhãn và mẫu train, cho phép xem 38 thuộc tính và các biểu đồ đa biến. Trang Luật và hồ sơ so hai tập từ bảng tổng hợp. Trang Minh họa nhận tám trường, xác minh phiên bản và điểm mẫu trước khi chấm. Hai giải thích tính sẵn được đặt riêng với form. Trang Khám phá mở rộng cho phép lọc tổ hợp, xem bảng bốn ô của từng cặp, so sánh mô hình theo fold và kiểm tra độ ổn định cụm. Không lưu lịch sử nhập. Ứng dụng phục vụ minh họa học thuật, không chẩn đoán hay đưa khuyến nghị điều trị.

## Kết luận và giới hạn

Tuổi và tự đánh giá sức khỏe là hai thuộc tính có liên hệ thô cao nhất trong vòng khảo sát. Trong cùng độ tuổi, việc báo cáo nhiều bệnh đi kèm hoặc nhiều hạn chế chức năng phân tách các nhóm có tỷ lệ tiền sử rất khác nhau. Phân tích mất răng cho thấy cần báo cả liên hệ thô và hiệu chỉnh. Khi xét sức khỏe tinh thần, việc đưa các nhóm về cùng cơ cấu tuổi và giới có thể đảo chiều so sánh.

Trong 40 nhóm đối chiếu nội bộ, 37 nhóm đạt q < 0,05 với chênh lệch dương. Cặp đột quỵ và bệnh thận cho thấy tỷ lệ cao ở nhóm cùng có hai đặc điểm chưa đủ để suy ra tương tác trên thang cộng. Trong phân cụm mở rộng, Ward tách nhóm rõ hơn còn Gaussian Mixture ổn định hơn khi thay đổi mẫu.

Năm luật đôi từ Apriori và FP-Growth có tỷ lệ cao hơn từng điều kiện riêng trên validation. Khi xét tuổi trong từng cụm, thứ tự có thể đảo ngược. Kết quả nhấn mạnh vai trò của mẫu số, nhóm tham chiếu và biến gây nhiễu. Luật và cụm mô tả cấu trúc mẫu, không xác định nguyên nhân.

Thêm sáu biến vào mô hình tuổi và giới cải thiện AP nhiều hơn đổi thuật toán trên tám biến. Dù vậy, phần lớn dự đoán dương là dương sai và nhiều ca trẻ bị bỏ sót. Tuổi đồng thời là biến có mức đóng góp SHAP lớn nhất. Cần đánh giá theo phân nhóm khi báo cáo kết quả chung.

Mở rộng từ tám lên 38 biến làm AP ngoài fold tăng 0,1065 trên 308.077 dòng train. Bỏ nhóm bệnh kèm gây tổn thất AP lớn nhất trên mẫu 60.000 dòng. L1 giữ khoảng ba phần tư số biến trên toàn train và đạt AP gần bằng mô hình đầy đủ. Chưa thể coi chênh lệch rất nhỏ giữa hai mô hình là ưu thế ổn định.

Dữ liệu cắt ngang, tự báo cáo, thiếu trọng số và thông tin thiết kế chọn mẫu. Các khoảng tin cậy giả định quan sát độc lập và chỉ mô tả mẫu phân tích. Khác biệt có thể liên quan đến yếu tố chưa đo hoặc hành vi đã thay đổi sau chẩn đoán. Validation còn phục vụ lựa chọn mô hình. Đây là bài toán phân loại tiền sử, không ước lượng xác suất mắc mới.

Bước nghiên cứu tiếp theo có thể dùng bản BRFSS có biến thiết kế khảo sát, kiểm tra ngoài năm 2022 và đăng ký trước phân tích theo nhóm tuổi. Cần một mẫu mới độc lập để đánh giá thay đổi ngưỡng hoặc mô hình sau phân tích lỗi.

## Phụ lục · Phân tầng và độ nhạy khi lọc thiếu

### Từ tỷ lệ thô đến so sánh cùng cơ cấu

Trong 308.077 dòng train, 24.388 dòng thiếu tình trạng hút thuốc. Có 283.689 dòng cho kiểm định bốn mức và 279.045 dòng có thêm tuổi và giới cho phân tích chuẩn hóa. Hai mức đang hút được gộp riêng cho câu hỏi đang hút so với đã bỏ. Phân tích này được xem trước, nên các phép thử trên cùng train có vai trò khám phá.

| Nhóm | Số dương / n | Từ 65 tuổi | Thô | Chuẩn hóa |
|---|---:|---:|---:|---:|
| Đang hút | 3.960 / 34.166 | 24,38% | 11,59% | 13,16% |
| Đã bỏ | 10.519 / 77.525 | 49,05% | 13,57% | 10,69% |
| Chưa từng hút | 11.053 / 167.354 | 33,20% | 6,60% | 7,30% |

Nhóm đã bỏ thuốc có tỷ trọng từ 65 tuổi gần gấp đôi nhóm đang hút. Để so sánh cùng cơ cấu, chia thành 26 tầng tuổi × giới và lấy tổng tỷ lệ trong từng tầng nhân với tỷ trọng chung của tầng. Chẳng hạn, nữ 18–24 tuổi có 8/367 ca ở nhóm đang hút và 5/417 ở nhóm đã bỏ. Cả hai tỷ lệ đều được nhân với 7.519/279.045. Ô nhỏ nhất có 316 người.

![So sánh theo tuổi](../outputs/analysis/smoking.png)

Chênh lệch đang hút trừ đã bỏ chuyển từ −1,98 thành +2,47 điểm phần trăm (CI 95% từ +2,01 đến +2,93). Khoảng Wald dùng trọng số cố định, cộng phương sai nhị thức từng tầng nhân bình phương trọng số. Trong 12/13 nhóm tuổi, tỷ lệ đang hút cao hơn đã bỏ. Ở nhóm 80+, hai tỷ lệ lần lượt là 205/795 và 2.490/9.146. Đây là ví dụ đảo chiều khi gộp nhóm, có ngoại lệ theo tuổi. Người chưa từng hút có tỷ lệ thấp nhất trong cả hai phép tính.

Việc bỏ thuốc có thể diễn ra sau biến cố. Dữ liệu không xác định trình tự này, cường độ tích lũy hay thời gian từ khi bỏ thuốc. Vì thế, kết quả trên không ước lượng hiệu quả của việc cai thuốc.

### Độ nhạy khi chỉ giữ phản hồi đầy đủ

Trên train có tuổi, giới và tình trạng hút thuốc, yêu cầu đủ cả 40 trường làm mẫu giảm từ 279.045 xuống 172.045. Tỷ lệ bị loại ở nhóm đang hút là 38,86%, đã bỏ 38,30%, chưa hút 38,26%. Tỷ trọng từ 65 tuổi ở nhóm đã bỏ giảm từ 49,05% xuống 48,61%. Cùng trọng số chuẩn của mẫu rộng, chênh lệch đang hút trừ đã bỏ vẫn dương.

| Mẫu | Số dương | OR theo tuổi và giới (CI 95%) | Chênh chuẩn hóa, điểm % (CI 95%) |
|---|---:|---:|---:|
| Đủ biến cần xét | 25.532 | 1,405 (1,347–1,465) | +2,47 (+2,01 đến +2,93) |
| Đủ 40 trường | 15.115 | 1,393 (1,319–1,471) | +2,17 (+1,60 đến +2,75) |

Hai phân tích có mẫu lồng nhau. Hướng liên hệ bền với cách lọc này, nhưng chưa loại trừ sai lệch chọn mẫu. Độ nhạy của mô hình trên validation được trình bày riêng ở phần học máy.

## Tài liệu tham khảo

**[1]** P. Liu, H. Yuan, Y. Ning, B. Chakraborty, N. Liu, and M. A. Peres, “A modified and weighted Gower distance-based clustering analysis for mixed type data: a simulation and empirical analyses,” *BMC Medical Research Methodology*, vol. 24, article 305, 2024. DOI 10.1186/s12874-024-02427-8. PMID 39696017. [Bài báo và DOI](https://doi.org/10.1186/s12874-024-02427-8)

**[2]** H. A. A. Al-Khamees, M. M. Al-Slivani, M. S. Kadhim, A. D. Radhi, N. S. Sani, R. M. Al-Amri, F. Wahit, and M. A. A. Sani, “Enhancing classification accuracy in medical datasets using a hybrid distance and cluster refinement-based K-means clustering method,” *Scientific Reports*, vol. 16, article 3490, 2026. DOI 10.1038/s41598-025-30176-1. PMID 41582138. PMCID PMC12847962. [Bài báo và DOI](https://doi.org/10.1038/s41598-025-30176-1)

**[3]** I. Gupta, A. Bajaj, M. Malhotra, V. Sharma, and A. Abraham, “Heart Disease Prediction Using a Hybrid Feature Selection and Ensemble Learning Approach,” *IEEE Access*, vol. 13, pp. 111926–111937, 2025. DOI 10.1109/ACCESS.2025.3583757. [Bài báo và DOI](https://doi.org/10.1109/ACCESS.2025.3583757)

**[4]** J. Madrid, W. J. Young, S. van Duijvenboden, M. Orini, P. B. Munroe, J. Ramírez, and A. Mincholé, “Unsupervised clustering of single-lead electrocardiograms associates with prevalent and incident heart failure in coronary artery disease,” *European Heart Journal – Digital Health*, vol. 6, no. 3, pp. 435–446, 2025. DOI 10.1093/ehjdh/ztaf013. PMID 40395410. PMCID PMC12088720. [Bài báo và DOI](https://doi.org/10.1093/ehjdh/ztaf013) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/40395410/)

**[5]** M. A. Shams, S. Fatema, D. M. H. Islam, A. Datta, D. Eisenberg, D. T. Mridula, J. Mawa, A. Sultana, N. Ahmed, M. Islam, and T. S. Pias, “Explainable machine learning revealing the impact of mental and physical health on arthritis,” *BMJ Health & Care Informatics*, vol. 33, no. 1, article e101955, 2026. DOI 10.1136/bmjhci-2025-101955. PMID 42419862. PMCID PMC13347896. [Bài báo và DOI](https://doi.org/10.1136/bmjhci-2025-101955) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/42419862/)

**[6]** M. A. Khan, T. Mazhar, M. M. Yaqoob, M. B. Khan, A. K. J. Saudagar, Y. Y. Ghadi, U. F. Khattak, and M. Shahid, “Optimal feature selection for heart disease prediction using modified Artificial Bee colony (M-ABC) and K-nearest neighbors (KNN),” *Scientific Reports*, vol. 14, article 26241, 2024. DOI 10.1038/s41598-024-78021-1. [Bài báo và DOI](https://doi.org/10.1038/s41598-024-78021-1)

**[7]** M. Imani, A. Maroosi, S. Shojaei, K. Heidari, S. M. Hoseinzadeh, N. Daneshi, Z. Saber, N. Sajadi, and M. Mohammadzadeh, “Predicting cardiovascular diseases using imbalanced data: An XGBoost-based analysis of the 2022 BRFSS dataset,” *American Heart Journal Plus: Cardiology Research and Practice*, vol. 63, article 100719, 2026. DOI 10.1016/j.ahjo.2026.100719. PMID 41631000. PMCID PMC12860618. [Bài báo và DOI](https://doi.org/10.1016/j.ahjo.2026.100719) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/41631000/)

- K. Pytlak, *Indicators of Heart Disease (2022 UPDATE)*, Kaggle. Nguồn hai tệp CSV của dự án. [Trang bộ dữ liệu](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data)

- Centers for Disease Control and Prevention, *2022 BRFSS Survey Data and Documentation*. Nguồn codebook và tài liệu thiết kế khảo sát. [Tài liệu CDC](https://www.cdc.gov/brfss/annual_data/annual_2022.html)

- Centers for Disease Control and Prevention, *Calculated Variables in the 2022 Data File of the Behavioral Risk Factor Surveillance System*. Nguồn quy tắc biến `_MICHD` dùng để xây dựng `heart_history`. [Biến dẫn xuất BRFSS 2022](https://www.cdc.gov/brfss/annual_data/2022/pdf/2022-calculated-variables-version4-508.pdf)

## Phụ lục · 40 thuộc tính và số thiếu trên 445.132 phản hồi

| STT | Tên cột | Kiểu phân tích | Ý nghĩa và lưu ý | Số thiếu |
|---:|---|---|---|---:|
| 1 | `State` | Danh mục | Bang hoặc vùng khảo sát. Có 54 giá trị địa lý. | 0 |
| 2 | `Sex` | Danh mục | Giới tính được ghi trong CSV, gồm Female và Male. | 0 |
| 3 | `GeneralHealth` | Thứ bậc | Tự đánh giá sức khỏe chung theo năm mức từ Poor đến Excellent. | 1.198 |
| 4 | `PhysicalHealthDays` | Số ngày | Số ngày sức khỏe thể chất không tốt trong 30 ngày qua. Giá trị 0 là có nghĩa. | 10.927 |
| 5 | `MentalHealthDays` | Số ngày | Số ngày sức khỏe tinh thần không tốt trong 30 ngày qua. Miền từ 0 đến 30. | 9.067 |
| 6 | `LastCheckupTime` | Thứ bậc | Khoảng thời gian kể từ lần khám sức khỏe định kỳ gần nhất. | 8.308 |
| 7 | `PhysicalActivities` | Có/không | Có vận động, tập luyện ngoài công việc thường ngày trong tháng qua. | 1.093 |
| 8 | `SleepHours` | Số giờ | Số giờ ngủ trung bình trong 24 giờ. | 5.453 |
| 9 | `RemovedTeeth` | Thứ bậc | Số răng vĩnh viễn bị nhổ vì sâu răng hoặc bệnh nướu, chia bốn mức từ không mất chiếc nào đến mất toàn bộ. | 11.360 |
| 10 | `HadHeartAttack` | Có/không | Từng được nhân viên y tế thông báo bị nhồi máu cơ tim. Cột tạo nhãn. | 3.065 |
| 11 | `HadAngina` | Có/không | Từng được thông báo bị đau thắt ngực hoặc bệnh mạch vành. Cột tạo nhãn. | 4.405 |
| 12 | `HadStroke` | Có/không | Từng được thông báo bị đột quỵ. Phân tích như một tiền sử riêng. | 1.557 |
| 13 | `HadAsthma` | Có/không | Từng được thông báo mắc hen suyễn. | 1.773 |
| 14 | `HadSkinCancer` | Có/không | Từng được thông báo mắc ung thư da ngoài melanoma. | 3.143 |
| 15 | `HadCOPD` | Có/không | Tiền sử bệnh phổi tắc nghẽn mạn tính, khí phế thũng hoặc viêm phế quản mạn. | 2.219 |
| 16 | `HadDepressiveDisorder` | Có/không | Từng được thông báo mắc rối loạn trầm cảm. | 2.812 |
| 17 | `HadKidneyDisease` | Có/không | Tiền sử bệnh thận theo bảng hỏi, loại trừ các trường hợp như sỏi thận. | 1.926 |
| 18 | `HadArthritis` | Có/không | Tiền sử viêm khớp hoặc bệnh liên quan trong nhóm câu hỏi về khớp. | 2.633 |
| 19 | `HadDiabetes` | Danh mục | Bốn mức gồm có, không, tiền đái tháo đường/giáp ranh và chỉ mắc khi mang thai. | 1.087 |
| 20 | `DeafOrHardOfHearing` | Có/không | Điếc hoặc gặp khó khăn nghiêm trọng về thính giác. | 20.647 |
| 21 | `BlindOrVisionDifficulty` | Có/không | Mù hoặc rất khó nhìn kể cả khi đeo kính. | 21.564 |
| 22 | `DifficultyConcentrating` | Có/không | Rất khó tập trung, ghi nhớ hoặc ra quyết định do tình trạng sức khỏe. | 24.240 |
| 23 | `DifficultyWalking` | Có/không | Rất khó đi bộ hoặc leo cầu thang. | 24.012 |
| 24 | `DifficultyDressingBathing` | Có/không | Gặp khó khăn khi tự mặc quần áo hoặc tắm. | 23.915 |
| 25 | `DifficultyErrands` | Có/không | Khó tự làm việc thường ngày bên ngoài như đi mua sắm hoặc đi khám. | 25.656 |
| 26 | `SmokerStatus` | Danh mục | Chưa từng hút, đã bỏ, hiện hút một số ngày hoặc hằng ngày. | 35.462 |
| 27 | `ECigaretteUsage` | Danh mục | Tình trạng dùng thuốc lá điện tử, phân biệt chưa bao giờ dùng, hiện đã ngừng và các mức đang dùng. | 35.660 |
| 28 | `ChestScan` | Có/không | Từng chụp CT vùng ngực. Giá trị Yes không cho biết kết quả chụp. | 56.046 |
| 29 | `RaceEthnicityCategory` | Danh mục | Nhóm chủng tộc và sắc tộc theo cách tổng hợp của khảo sát Hoa Kỳ, gồm năm mức. | 14.057 |
| 30 | `AgeCategory` | Thứ bậc | 13 nhóm tuổi từ 18–24 đến 80+. Nhóm cuối có đầu trên mở. | 9.079 |
| 31 | `HeightInMeters` | Số, m | Chiều cao quy đổi sang mét. | 28.652 |
| 32 | `WeightInKilograms` | Số, kg | Cân nặng quy đổi sang kilôgam. | 42.078 |
| 33 | `BMI` | Số, kg/m² | Chỉ số khối cơ thể tính từ cân nặng và chiều cao. Lưu ý sai số làm tròn khi đối chiếu. | 48.806 |
| 34 | `AlcoholDrinkers` | Có/không | Có uống ít nhất một đồ uống có cồn trong 30 ngày qua. Cột chỉ ghi nhận có sử dụng. | 46.574 |
| 35 | `HIVTesting` | Có/không | Đã từng xét nghiệm HIV. Dữ liệu chỉ ghi việc thực hiện xét nghiệm. | 66.127 |
| 36 | `FluVaxLast12` | Có/không | Đã dùng vắc-xin cúm trong 12 tháng qua. | 47.121 |
| 37 | `PneumoVaxEver` | Có/không | Đã từng tiêm vắc-xin phế cầu. | 77.040 |
| 38 | `TetanusLast10Tdap` | Danh mục | Tiêm uốn ván trong 10 năm qua và loại vắc-xin. Giữ riêng mức đã tiêm nhưng chưa rõ loại. | 82.516 |
| 39 | `HighRiskLastYear` | Có/không | Có ít nhất một tình huống được hỏi trong phần nguy cơ HIV của năm vừa qua. | 50.623 |
| 40 | `CovidPos` | Danh mục | Từng báo cáo mắc COVID-19. CSV giữ riêng trường hợp dương tính qua tự xét nghiệm tại nhà. | 50.764 |
