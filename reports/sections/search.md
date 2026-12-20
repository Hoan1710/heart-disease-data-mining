# Từ 9.139 tổ hợp đến 40 nhóm cần kiểm tra

## Một điều kiện bổ sung có làm thay đổi tỷ lệ?

Nhóm chia 308.077 dòng train thành 215.653 dòng tìm kiếm và 92.424 dòng đối chiếu, phân tầng theo nhãn với seed 42. Tập đối chiếu này nằm trong dữ liệu từng dùng để khám phá. Các phép kiểm dưới đây vì thế chỉ là kiểm tra nội bộ. Tập validation của luật Apriori và FP-Growth được dùng riêng ở phần sau.

Với 38 trường, có 703 cách chọn hai trường và 8.436 cách chọn ba trường. Mỗi cách chọn lại có nhiều tổ hợp giá trị. Nhóm bỏ các mức thiếu, yêu cầu mỗi ô có ít nhất 800 người và giữ ô có mức tăng lớn nhất so với nhóm cha có tỷ lệ cao nhất. Nhóm cha được tạo bằng cách bỏ một điều kiện. Có 11 bộ biến không có ô đủ lớn.

Ví dụ, trong 1.297 người cùng báo đột quỵ và bệnh thận ở phần tìm kiếm, có 721 người báo tiền sử bệnh tim (55,59%). Trong hai điều kiện riêng, đột quỵ có tỷ lệ cao hơn (35,94%). Mức tăng 19,65 điểm phần trăm giúp tổ hợp này đứng đầu danh sách. Vì nhóm cha bao gồm cả nhóm con, bước đối chiếu cần tách hai nhóm để tránh đếm trùng.

## Kiểm tra trên những dòng còn lại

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

Nguồn đối chiếu trong [bảng tìm kiếm](../../outputs/research/search/screen.csv) và [40 nhóm đã chọn](../../outputs/research/search/check.csv).
