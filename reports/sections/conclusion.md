# Kết luận và giới hạn

Tuổi và tự đánh giá sức khỏe là hai thuộc tính có liên hệ thô cao nhất trong vòng khảo sát. Trong cùng độ tuổi, việc báo cáo nhiều bệnh đi kèm hoặc nhiều hạn chế chức năng phân tách các nhóm có tỷ lệ tiền sử rất khác nhau. Phân tích mất răng cho thấy cần báo cả liên hệ thô và hiệu chỉnh. Khi xét sức khỏe tinh thần, việc đưa các nhóm về cùng cơ cấu tuổi và giới có thể đảo chiều so sánh.

Trong 40 nhóm đối chiếu nội bộ, 37 nhóm đạt q < 0,05 với chênh lệch dương. Cặp đột quỵ và bệnh thận cho thấy tỷ lệ cao ở nhóm cùng có hai đặc điểm chưa đủ để suy ra tương tác trên thang cộng. Trong phân cụm mở rộng, Ward tách nhóm rõ hơn còn Gaussian Mixture ổn định hơn khi thay đổi mẫu.

Năm luật đôi từ Apriori và FP-Growth có tỷ lệ cao hơn từng điều kiện riêng trên validation. Khi xét tuổi trong từng cụm, thứ tự có thể đảo ngược. Kết quả nhấn mạnh vai trò của mẫu số, nhóm tham chiếu và biến gây nhiễu. Luật và cụm mô tả cấu trúc mẫu, không xác định nguyên nhân.

Thêm sáu biến vào mô hình tuổi và giới cải thiện AP nhiều hơn đổi thuật toán trên tám biến. Dù vậy, phần lớn dự đoán dương là dương sai và nhiều ca trẻ bị bỏ sót. Tuổi đồng thời là biến có mức đóng góp SHAP lớn nhất. Cần đánh giá theo phân nhóm khi báo cáo kết quả chung.

Mở rộng từ tám lên 38 biến làm AP ngoài fold tăng 0,1065 trên 308.077 dòng train. Bỏ nhóm bệnh kèm gây tổn thất AP lớn nhất trên mẫu 60.000 dòng. L1 giữ khoảng ba phần tư số biến trên toàn train và đạt AP gần bằng mô hình đầy đủ. Chưa thể coi chênh lệch rất nhỏ giữa hai mô hình là ưu thế ổn định.

Dữ liệu cắt ngang, tự báo cáo, thiếu trọng số và thông tin thiết kế chọn mẫu. Các khoảng tin cậy giả định quan sát độc lập và chỉ mô tả mẫu phân tích. Khác biệt có thể liên quan đến yếu tố chưa đo hoặc hành vi đã thay đổi sau chẩn đoán. Validation còn phục vụ lựa chọn mô hình. Đây là bài toán phân loại tiền sử, không ước lượng xác suất mắc mới.

Bước nghiên cứu tiếp theo có thể dùng bản BRFSS có biến thiết kế khảo sát, kiểm tra ngoài năm 2022 và đăng ký trước phân tích theo nhóm tuổi. Cần một mẫu mới độc lập để đánh giá thay đổi ngưỡng hoặc mô hình sau phân tích lỗi.
