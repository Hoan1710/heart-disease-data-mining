# Từ điển 40 thuộc tính BRFSS 2022

Đề tài **“Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022”**.

Tên cột và thứ tự dưới đây khớp với hai CSV trong dự án. Cột **Số thiếu** đếm ô trống trên toàn bộ 445.132 phản hồi của `data/raw/heart_2022_with_nans.csv`, trước khi lọc theo nhãn. Bản `no_nans` có 246.022 dòng đầy đủ. Đơn vị và mốc thời gian giúp chọn đúng cách nhóm dữ liệu và viết câu hỏi trên dashboard. [Bộ dữ liệu Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data) · [Bảng hỏi CDC 2022](https://www.cdc.gov/brfss/questionnaires/pdf-ques/2022-brfss-questionnaire-508.pdf) · [Tài liệu biến dẫn xuất CDC](https://www.cdc.gov/brfss/annual_data/2022/pdf/2022-calculated-variables-version4-508.pdf)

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

Các trường `row_id`, `heart_history`, `is_complete_case` và `split` do nhóm tạo. Định nghĩa, phạm vi sử dụng và cách liên kết các trường này nằm trong [hướng dẫn chung](../AGENTS.md).
