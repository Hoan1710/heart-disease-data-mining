# Kiểm định và phân tích các yếu tố hành vi

Phần này kiểm tra ba câu hỏi đã đề xuất trước vòng quét 38 biến. Các đối chiếu dùng cùng dữ liệu train nên không phải xác nhận độc lập.

## Ba câu hỏi thống kê chính

H0 lần lượt giả định nhãn độc lập với bốn mức hút, hai nhóm vận động có cùng tỷ lệ và hai nhóm nhãn có cùng phân bố BMI. Tần số kỳ vọng nhỏ nhất của hai bảng chéo là 877 và 6.599. Dùng kiểm định chi bình phương Pearson và Mann–Whitney hai phía xấp xỉ chuẩn có điều chỉnh hạng bằng nhau. Hiệu chỉnh Benjamini–Hochberg trên ba phép thử với FDR 5%.

| Biến | n | Thống kê | Độ lớn liên hệ | p hiệu chỉnh |
|---|---:|---:|---|---:|
| Hút thuốc | 283.689 | χ²(3) = 3.480,11 | V = 0,111 | <0,001 |
| Vận động | 307.407 | χ²(1) = 3.101,46 | Có trừ không −6,76 điểm % | <0,001 |
| BMI | 274.666 | U = 3.511.126.051,5 | Hệ số hạng 0,103 | <0,001 |

Các kết quả đều bác bỏ H0 ở mức đã chọn. Giá trị p cực nhỏ dưới giới hạn số thực có thể lưu thành 0 trong CSV. Với mẫu lớn, mức chênh đáng chú ý hơn số chữ số của p. BMI trung vị nhóm có tiền sử là 28,34 (IQR 25,02–32,78), nhóm còn lại 27,37 (24,03–31,58). Hệ số hạng tính bằng 2U/(n₁n₀) − 1, nhóm dương đứng trước. Phép thử xét phân bố, không chỉ xét trung vị.

![Phân bố theo nhãn](../../outputs/analysis/box.png)

## Mối liên hệ sau hiệu chỉnh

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

![Khoảng tin cậy của OR](../../outputs/analysis/forest.png)

## Hai nhóm ngủ trung bình gần như nhau nhưng khác ở hai đuôi

Trong 304.550 phản hồi có giờ ngủ, nhóm có tiền sử ngủ trung bình 7,06 giờ và nhóm còn lại 7,02 giờ. Trung vị đều là 7. Khi chia khoảng, tỷ lệ tự báo cáo thấp nhất ở 7–8 giờ. Có 3.527 dòng thiếu giờ ngủ.

![Khoảng ngủ](../../outputs/analysis/sleep.png)

| Số giờ | Dương / có thông tin | Tỷ lệ | OR theo tuổi và giới (CI 95%) |
|---|---:|---:|---:|
| 1–5 | 4.178 / 33.443 | 12,49% | 2,26 (2,17–2,35) |
| 6 | 5.670 / 66.316 | 8,55% | 1,38 (1,33–1,42) |
| 7–8 | 13.987 / 179.361 | 7,80% | 1 (mốc) |
| 9 | 1.634 / 14.707 | 11,11% | 1,18 (1,11–1,25) |
| 10–24 | 1.842 / 10.723 | 17,18% | 1,95 (1,84–2,06) |

Hồi quy dùng 298.750 dòng có thêm tuổi và giới. Khi đổi biên thành ≤6 và ≥9 giờ, OR vẫn trên 1, lần lượt 1,65 và 1,49. Mức ngủ dài có tỷ lệ thô cao nhất nhưng mức ngủ ngắn có OR hiệu chỉnh lớn hơn. Đây là mô tả dạng chữ U theo khoảng. Không suy ra ngưỡng ngủ tối ưu hay quan hệ nhân quả.

## Vận động và rượu bia

Có vận động ngoài công việc trong tháng qua đi kèm tỷ lệ 7,41% (17.364/234.251), so với 14,17% (10.366/73.156) ở nhóm không vận động. Chênh lệch ở 18–24 tuổi là −0,34 điểm phần trăm (CI 95% −0,74 đến +0,06), ở 80+ là −5,18 (−6,30 đến −4,06). Mô hình thêm tương tác vận động × tuổi cho kiểm định tỷ số hợp lý χ²(12) = 174,40, p hiệu chỉnh <0,001. Liên hệ trên thang log-odds thay đổi theo tuổi. Tình trạng sức khỏe cũng có thể hạn chế khả năng vận động.

Trong số có câu trả lời về rượu bia, nhóm có uống trong 30 ngày qua có 9.870/146.412 ca (6,74%), nhóm không uống có 15.281/129.592 (11,79%). Có 32.073 phản hồi thiếu thông tin này. Trên cùng 269.954 dòng đủ biến, OR thô 0,54 và OR theo tuổi, giới, hút thuốc 0,60 (0,58–0,62). Biến nhị phân không phân biệt người đã ngừng uống với người chưa từng uống, cũng không đo lượng. Không thể kết luận uống rượu bia có tác dụng bảo vệ.

Các so sánh hệ số hậu nghiệm và phép thử khám phá được hiệu chỉnh BH theo hai họ riêng trong effects.csv. Các CI mô tả từng ước lượng riêng, chưa hiệu chỉnh thiết kế khảo sát. Bảng age_smoking.csv, activity.csv, alcohol.csv và strata_available.csv ghi chi tiết mẫu số.

![Vận động và tuổi](../../outputs/analysis/activity.png)

## Vận động và khả năng đi lại đo hai khía cạnh khác nhau

Câu hỏi vận động ghi nhận hành vi trong tháng vừa qua. Câu hỏi đi bộ hoặc leo cầu thang phản ánh khả năng thực hiện một hoạt động cụ thể. Một người có thể trả lời có vận động và vẫn gặp khó khăn khi đi lại. Trong nhóm 45–64 tuổi, tỷ lệ tiền sử ở những người vừa vận động vừa gặp khó khăn là 16,76%, cao hơn mức 7,02% ở những người không vận động nhưng không gặp khó khăn. Đó là lý do cần giữ rõ điều kiện so sánh khi đọc tỷ lệ chung.
