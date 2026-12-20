# Bản đồ liên hệ của 38 thuộc tính

## Từ 40 trường khảo sát đến 38 phép so sánh

Hai câu hỏi nhồi máu cơ tim và đau thắt ngực hoặc bệnh mạch vành tạo nên nhãn. Đưa lại hai câu vào phân tích sẽ cho một liên hệ hiển nhiên. Với từng trường còn lại, nhóm lập bảng chéo trên các dòng train có thông tin và tính Cramér’s V = √(χ²/n) vì nhãn có hai mức. V đo mức liên hệ tổng thể, không cho biết chiều hoặc tác động riêng của biến.

![So sánh 38 biến](../../outputs/analysis/all38.png)

Tuổi và sức khỏe tự đánh giá gần như ngang nhau (0,249 và 0,250). Trạng thái chụp CT ngực, khó đi lại và mất răng cũng nằm trong năm biến đầu. Từng chụp CT có thể phản ánh lịch sử khám chữa bệnh. Theo cùng cơ cấu tuổi và giới, tỷ lệ có tiền sử ở người từng chụp là 13,45%, so với 4,69% ở người chưa chụp. Không thể từ đó kết luận chụp CT dẫn đến bệnh tim.

Với biến số, chia BMI ở 18,5, 25, 30 và giấc ngủ ở 5, 6, 8, 9 giờ. Số ngày sức khỏe kém chia 0, 1–7, 8–13, 14–29, 30. Chiều cao và cân nặng chia theo ngũ phân vị quan sát. Giữ các mức danh mục gốc. Mẫu số và số mức khác nhau giữa các biến nên thứ tự chỉ định hướng khám phá. Tần số kỳ vọng nhỏ nhất vượt 5. Cả 38 kiểm định đều có p hiệu chỉnh BH dưới 0,001 dù V dao động từ 0,027 đến 0,250. Chỉ lọc theo p sẽ không giúp chọn câu hỏi.

Các phân tích tiếp theo được lựa chọn sau khi xem dữ liệu. Khoảng tin cậy mô tả độ bất định trong mẫu, chưa tính đến lựa chọn hậu nghiệm hay thiết kế khảo sát. Mỗi phép chuẩn hóa trực tiếp dùng tỷ trọng của 26 tầng tuổi × giới trên các dòng đủ biến cho chính phép so sánh đó.

## Tuổi và giới cùng phân tách hồ sơ

![Tuổi và giới](../../outputs/analysis/agesex.png)

Ở nhóm 18–24, tỷ lệ ở nam là 93/10.517 (0,88%) và nữ 58/8.151 (0,71%). Đến 80+, hai con số là 3.005/9.783 (30,72%) và 2.785/14.938 (18,64%). Chênh lệch tuyệt đối tăng từ khoảng 0,17 lên 12,08 điểm phần trăm. Đây là so sánh các nhóm người tại cùng kỳ khảo sát, không theo dõi một người qua thời gian.

![Sức khỏe chung](../../outputs/analysis/health.png)

Trong nhóm 45–64 tuổi, tỷ lệ tăng từ 295/16.165 (1,82%) ở mức xuất sắc lên 1.469/5.105 (28,78%) ở mức kém. Khi đưa cả năm mức về cùng cơ cấu tuổi và giới trên 301.333 dòng, hai đầu vẫn cách xa nhau, 2,97% và 27,15%. Người biết mình có bệnh có thể đánh giá sức khỏe thấp hơn. Đây là lý do tách biến mô tả này khỏi mô hình chính.

# Gánh nặng bệnh đi kèm và khả năng sinh hoạt

## Có nhóm trẻ nào có tỷ lệ cao hơn một nhóm lớn tuổi?

Đếm câu trả lời Có ở tám trường ngoài nhãn tim gồm đột quỵ, COPD, hen, bệnh thận, viêm khớp, rối loạn trầm cảm, đái tháo đường và ung thư da. Chỉ tính mức Yes ở đái tháo đường, giữ riêng mức tiền đái tháo đường và thai kỳ trong dữ liệu. Yêu cầu có tuổi và đủ tám câu trả lời. Mức 0 nghĩa là không có mức Yes trong tám mục đã chọn, không hàm ý hoàn toàn khỏe mạnh. Mỗi mục có trọng số bằng nhau và từ bốn mục trở lên được gộp do số quan sát giảm.

![Số bệnh khác theo tuổi](../../outputs/analysis/burden.png)

Trong cùng độ tuổi, tỷ lệ tăng qua cả năm mức đếm. Ở nhóm 18–44, tỷ lệ đi từ 326/52.368 (0,62%) lên 169/892 (18,95%). Đáng chú ý, mức cuối vượt cả nhóm từ 65 tuổi không ghi nhận mục nào (2.259/24.843, 9,09%). So sánh hai nhóm chọn lọc không đại diện cho toàn bộ người trẻ và người cao tuổi.

| Cách chọn mẫu | 18–44, ít nhất 4 mục | Từ 65, không mục nào |
|---|---:|---:|
| Đủ tuổi và tám trường | 18,95% (16,51–21,65%) | 9,09% (8,74–9,46%) |
| Đủ cả 40 trường | 87/492 (17,68%) | 1.355/14.942 (9,07%) |
| Chỉ người không từng đột quỵ và không báo bệnh thận | 56/502 (11,16%) | 2.259/24.843 (9,09%) |

Khi loại hai bệnh có liên hệ mạnh, khoảng cách giảm từ 9,85 xuống 2,06 điểm phần trăm. CI Wilson của tỷ lệ nhóm trẻ lúc đó là 8,69–14,21%. Độ lớn chênh lệch phụ thuộc nhiều vào loại bệnh được đếm. Hàng cuối thu hẹp mẫu, không phải hiệu chỉnh được mọi khác biệt. Không dùng tổng này làm thang điểm lâm sàng.

## Các bệnh đi kèm không đóng góp giống nhau

![Bệnh đi kèm](../../outputs/analysis/conditions.png)

Sau chuẩn hóa tuổi và giới, tỷ lệ ở nhóm từng đột quỵ là 31,96%, so với 8,04% ở nhóm chưa từng. Với bệnh thận, hai mức là 23,08% và 8,28%. Trong 1.248 người từ 65 tuổi báo cả hai tình trạng, 700 người có tiền sử bệnh tim (56,09%). Cùng nhóm tuổi, tỷ lệ tương ứng là 36,19% nếu chỉ báo đột quỵ, 29,72% nếu chỉ báo bệnh thận và 14,14% nếu không báo cả hai. “Chỉ” ở đây xét riêng hai trường. Không suy ra thứ tự phát bệnh.

![Giới hạn chức năng](../../outputs/analysis/limits.png)

Một phép đếm độc lập gồm khó nghe, khó nhìn, khó đi lại, khó tập trung, khó mặc đồ hoặc tắm và khó làm việc bên ngoài. Trong 281.305 phản hồi đủ tuổi và sáu mục, ở nhóm 45–64 tỷ lệ tăng từ 2.834/67.085 (4,22%) khi không có hạn chế lên 758/2.849 (26,61%) khi có ít nhất bốn. Các hạn chế có thể xuất hiện sau biến cố tim.

# Những liên hệ dễ bị bỏ qua khi xem từng biến riêng lẻ

## Sức khỏe răng miệng còn liên hệ sau khi xét tuổi?

![Số răng bị nhổ](../../outputs/analysis/teeth.png)

Trong nhóm 45–64, tỷ lệ tăng từ 4,30% khi chưa mất răng lên 7,48%, 14,42% và 20,47% theo số răng bị nhổ do sâu hoặc bệnh nướu. Khi chuẩn hóa tuổi và giới trên 294.946 dòng, bốn tỷ lệ lần lượt là 6,44%, 8,79%, 14,32% và 18,95%.

Để tách thay đổi do điều chỉnh khỏi thay đổi do loại dòng, nhóm fit ba hồi quy Logistic trên cùng 272.386 dòng đủ thông tin. Mốc là chưa bị nhổ răng theo câu hỏi khảo sát.

| Mức mất răng | OR thô | Thêm tuổi và giới | Thêm cả hút thuốc và đái tháo đường (CI 95%) |
|---|---:|---:|---:|
| 1–5 | 2,25 | 1,49 | 1,36 (1,31–1,41) |
| ≥6 nhưng còn răng | 4,67 | 2,50 | 1,98 (1,90–2,07) |
| Toàn bộ | 6,51 | 3,20 | 2,39 (2,28–2,51) |

OR giảm rõ nhưng trật tự vẫn giữ. Thay đổi OR không đo trực tiếp phần trăm liên hệ được giải thích. Khả năng tiếp cận chăm sóc, điều kiện kinh tế và thứ tự xảy ra các vấn đề sức khỏe chưa được kiểm soát. Đây là liên hệ trong mẫu, chưa phải bằng chứng mất răng gây bệnh tim.

## Vận động và khả năng đi lại là hai câu hỏi khác nhau

![Đi lại và vận động](../../outputs/analysis/walking.png)

Ở nhóm 45–64, người có vận động nhưng rất khó đi bộ hoặc leo cầu thang vẫn có tỷ lệ 16,76% (1.205/7.191). Con số ở người không vận động nhưng không khó đi lại là 7,02% (1.027/14.634). Tuy nhiên trong cả hai mức khả năng đi lại, nhóm có vận động đều có tỷ lệ thấp hơn. Biến vận động trong tháng qua không đo đầy đủ giới hạn chức năng.

![BMI và đái tháo đường](../../outputs/analysis/bmi_diabetes.png)

Ở nhóm 45–64 không báo đái tháo đường, ba mức BMI tương ứng với 4,51%, 5,16% và 6,50%. Với người báo đái tháo đường, ba tỷ lệ gần nhau hơn (16,88%, 17,63%, 17,19%). Hình chỉ so sánh từ BMI 18,5 vì nhóm dưới 18,5 có đái tháo đường chỉ có 31 người tuổi 18–44 và 70 người tuổi 45–64. Bảng gốc giữ toàn bộ mức. Không kết luận có tương tác từ hình mô tả này.

## Sức khỏe tinh thần có bị che khuất bởi cơ cấu tuổi và giới?

![Hai thước đo ngày sức khỏe kém](../../outputs/analysis/mind.png)

Cả hai ma trận dùng cùng 290.936 người trả lời đủ hai câu về 30 ngày gần nhất, tuổi và giới. Ở hàng không có ngày thể chất kém, tỷ lệ thô của nhóm có 14–30 ngày tinh thần kém là 5,31%, thấp hơn nhóm 0 ngày (7,20%). Khi áp cùng tỷ trọng tuổi và giới, hai tỷ lệ lần lượt là 8,83% và 6,10%.

Sau chuẩn hóa, ở cả ba hàng, tỷ lệ tăng từ trái sang phải. Ở cả ba cột, tỷ lệ cũng tăng từ trên xuống dưới. Ô cao nhất đạt 20,94% khi cả hai loại ngày sức khỏe kém đều từ 14 ngày trở lên. Mốc 14 ngày chỉ để chia nhóm mô tả. Các câu hỏi không cho biết ngày thể chất và tinh thần kém có trùng nhau hay không.

Nguồn kiểm tra gồm screen.csv, levels.csv, standardized.csv, burden_checks.csv, teeth_or.csv và các bảng age_*.csv trong outputs/analysis. Tỷ lệ thô dùng người trả lời hợp lệ cho từng câu hỏi. Khi so trước và sau chuẩn hóa, mẫu số được giữ cố định trong từng cặp.
