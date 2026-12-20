# Khám phá BRFSS 2022 từ 38 biến

Trong 308.077 phản hồi train có 27.826 người tự báo có tiền sử bệnh tim. Hai trường HadHeartAttack và HadAngina tạo nhãn. Với 38 trường còn lại, xem [xếp hạng liên hệ thô](../outputs/analysis/all38.png), [mẫu số và mức thiếu](../outputs/analysis/screen.csv) và [số ca theo từng mức](../outputs/analysis/levels.csv). So sánh Cramér’s V sau phân nhóm biến số, đọc kèm q theo Benjamini–Hochberg. Biên phân nhóm, số mức và tỷ lệ thiếu có thể ảnh hưởng thứ hạng.

## Từ một liên hệ đến câu hỏi tiếp theo

| Câu hỏi | Kết quả trong mẫu | Cách kiểm tra |
|---|---|---|
| Tuổi có giải thích hết khác biệt về sức khỏe tự đánh giá? | Ở tuổi 45–64, tỷ lệ là 1,82% khi tự đánh giá xuất sắc và 28,78% khi đánh giá kém. | [Năm mức theo tuổi](../outputs/analysis/health.png), sau đó đưa về cùng cơ cấu tuổi và giới. |
| Tuổi trẻ có luôn đi cùng tỷ lệ thấp? | 169/892 người 18–44 tuổi báo từ bốn bệnh kèm có tiền sử, so với 2.259/24.843 người 65+ không báo bệnh nào trong tám bệnh. | [Tách theo gánh nặng bệnh](../outputs/analysis/burden.png). Khi giới hạn ở người không báo đột quỵ hay bệnh thận, chênh lệch giảm từ 9,85 xuống 2,06 điểm %. |
| Có yếu tố ít trực quan hơn tuổi? | OR mất toàn bộ răng so với chưa mất là 6,51. Sau điều chỉnh tuổi, giới, hút thuốc và đái tháo đường, OR còn 2,39. | [Ba hồi quy](../outputs/analysis/teeth_or.csv) cùng 272.386 dòng. OR là tỷ số odds. Chưa biết thứ tự biến cố. |
| So sánh thô có thể đổi chiều ở đâu? | Trong nhóm không có ngày thể chất kém, tỷ lệ ở người có 14–30 ngày tinh thần kém so với 0 ngày là 5,31% so với 7,20%. Sau chuẩn hóa là 8,83% so với 6,10%. | [Ma trận 3 × 3](../outputs/analysis/mind.png) trên cùng mẫu đủ thông tin, chuẩn hóa theo tuổi và giới. |
| Thêm dữ liệu sức khỏe giúp nhận diện đến đâu? | AP ngoài fold của Logistic tăng từ 0,2622 lên 0,3601 khi mở rộng từ 8 lên 23 biến. | [Sáu cấu hình](../outputs/analysis/blocks.csv) dùng chung ba fold train. Các biến chọn sau EDA có thể phản ánh hệ quả của chẩn đoán. |

Đây là các phân tích khám phá cắt ngang, chưa tính trọng số khảo sát. Không suy ra quan hệ nhân quả hoặc dự báo biến cố tương lai. Xem thêm [vận động và khả năng đi lại](../outputs/analysis/walking.png), [BMI và đái tháo đường](../outputs/analysis/bmi_diabetes.png), [hạn chế chức năng](../outputs/analysis/limits.png) và [đột quỵ cùng bệnh thận](../outputs/analysis/conditions.png).

Ví dụ hút thuốc được giữ ở phụ lục [báo cáo](../reports/report.md). Tra [bảng phát hiện](../reports/findings.csv) để nối kết quả với slide, tập dữ liệu và tệp nguồn. Chạy lại theo [README](../README.md).
