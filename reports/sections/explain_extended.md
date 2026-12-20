# Khi các cách giải thích mô hình khác nhau

## Giải thích Logistic 38 biến trên mẫu 60.000

Với Logistic, điểm trước phép biến đổi sigmoid là log-odds. Đóng góp SHAP tuyến tính của một cột mã hóa bằng hệ số nhân với sai lệch giữa giá trị của hồ sơ và trung bình trong fold học. Nhóm cộng các đóng góp có dấu của cùng một biến trước khi lấy trung bình trị tuyệt đối trên phần ngoài fold. Tổng đóng góp cộng giá trị nền khớp với log-odds của từng hồ sơ.

Hai cách đối chiếu trả lời những câu hỏi khác nhau. Hoán vị đồng thời các cột thuộc một biến năm lần đo mức giảm AP khi làm mất liên hệ giữa biến đó với từng hồ sơ. Biên độ hệ số là chênh lệch giữa hệ số lớn nhất và nhỏ nhất của các mức. Một mức hiếm có thể làm biên độ lớn dù chỉ ít hồ sơ nhận đóng góp đó.

![Đối chiếu thứ hạng của ba phương pháp](../../outputs/research/charts/importance.png)

Tuổi và sức khỏe tự đánh giá đứng đầu theo cả ba thước đo. Đột quỵ đứng thứ 12 theo SHAP trung bình nhưng thứ ba khi đo mức giảm AP do hoán vị. Một tín hiệu mạnh ở một số ít hồ sơ có thể giúp đưa ca dương lên đầu danh sách, dù đóng góp tuyệt đối trung bình trên mọi người không lớn.

Khi hai biến tương quan, hoán vị một biến có thể tạo những hồ sơ hiếm gặp. Vì thế nhóm đọc đồng thời thứ hạng, kết quả bỏ nhóm và tỷ lệ quan sát. Các thứ hạng này thuộc Logistic 38 biến trên train. SHAP của Random Forest tám biến ở phần tiếp theo sử dụng mô hình, mẫu và thang điểm khác.

Xem [ba thước đo theo từng fold](../../outputs/research/models/importance.csv).
