# Mô hình dựa vào thông tin nào?

## Giải thích 500 hồ sơ validation

TreeExplainer sử dụng phân bố đường đi trong các cây của đúng Random Forest đã khóa. Mẫu ngẫu nhiên seed 42 có 44/500 ca dương. Lấy đầu ra lớp 1 và cộng có dấu các cột one-hot của từng biến trong mỗi hồ sơ, rồi tính trung bình trị tuyệt đối. Điểm nền là 0,09034. Trên 500 dòng, sai số tuyệt đối lớn nhất giữa nền cộng đóng góp và điểm pipeline là 2,22 × 10⁻¹⁵, dưới giới hạn 10⁻⁵.

![SHAP toàn cục](../../outputs/explain/global.png)

Tuổi (0,03972), đái tháo đường (0,02734) và giới (0,02032) có đóng góp tuyệt đối trung bình cao nhất. Giờ ngủ chỉ đạt 0,00424 dù phân tích theo khoảng cho thấy hai đuôi khác rõ. Thống kê xét một liên hệ theo nhóm, còn SHAP cho biết mức thay đổi điểm của mô hình đã dùng cả tám biến. Phần đông mẫu ở gần khoảng ngủ giữa cũng làm đóng góp trung bình của hai đuôi nhỏ đi.

Ở nhóm 75–79 trong mẫu SHAP, đóng góp trung bình của tình trạng hút là +0,0268 cho 10 người đã bỏ và −0,0195 cho 17 người chưa hút. Chỉ có hai người hút hằng ngày ở tầng này. Không dùng các ô nhỏ để khẳng định lại thứ tự giữa người đang hút và đã bỏ trên train.

## Hai hồ sơ ở hai phía ngưỡng

Chọn hồ sơ đủ tám trường gần phân vị 25 và 75 của điểm trong mẫu giải thích, mỗi phía một ví dụ. Ở ví dụ thứ nhất, nhóm tuổi 25–29 đóng góp −0,06545, lớn hơn phần tăng do từng hút +0,02043. Điểm cuối 0,02509 dưới ngưỡng. Ví dụ thứ hai có đóng góp của đái tháo đường +0,09293 và tuổi −0,04551, cho điểm 0,13211 trên ngưỡng. Các biến có thể tương quan. Không diễn giải một thanh SHAP như kết quả thay đổi hành vi.

![Hai ví dụ cục bộ](../../outputs/explain/local.png)

## Bốn trang liên kết với kết quả

Trang Khảo sát tách mẫu có nhãn và mẫu train, cho phép xem 38 thuộc tính và các biểu đồ đa biến. Trang Luật và hồ sơ so hai tập từ bảng tổng hợp. Trang Minh họa nhận tám trường, xác minh phiên bản và điểm mẫu trước khi chấm. Hai giải thích tính sẵn được đặt riêng với form. Trang Khám phá mở rộng cho phép lọc tổ hợp, xem bảng bốn ô của từng cặp, so sánh mô hình theo fold và kiểm tra độ ổn định cụm. Không lưu lịch sử nhập. Ứng dụng phục vụ minh họa học thuật, không chẩn đoán hay đưa khuyến nghị điều trị.
