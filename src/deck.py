"""Presentation content reviewed against reports/findings.csv."""

slides = [
    (
        "Khai phá và phân tích dữ liệu",
        "Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022",
        [
            (
                "445.132",
                "Phản hồi",
                "Khảo sát BRFSS tại Hoa Kỳ năm 2022. Mỗi dòng là một phản hồi.",
            ),
            ("40", "Thuộc tính", "Từ đặc điểm nhân khẩu tới hành vi và sức khỏe tự báo cáo."),
            (
                "03",
                "Câu hỏi",
                "Điều gì bị che khuất khi gộp nhóm? Tổ hợp nào nổi bật? Mô hình bỏ sót ai?",
            ),
        ],
        "Nguyễn Tiến Hoan · Nguyễn Tiến Hưởng · Lê Đức Anh · Đỗ Duy Hưng · Trịnh Minh Đức",
    ),
    (
        "Hoan   /   Mẫu nghiên cứu",
        "Trong 445.132 phản hồi, ai có tiền sử bệnh tim?",
        [
            (
                "39.751",
                "Có tiền sử",
                "Ít nhất một câu trả lời Có về nhồi máu cơ tim hoặc đau thắt ngực / bệnh mạch vành.",
            ),
            (
                "400.360",
                "Không có tiền sử",
                "Cả hai câu trả lời đều là Không. Tỷ lệ dương trên mẫu có nhãn là 9,03%.",
            ),
            (
                "5.021",
                "Chưa rõ",
                "Không có câu Có và thiếu ít nhất một câu. Giữ để kiểm kê, loại khi cần nhãn.",
            ),
        ],
        "Nguồn Kaggle BRFSS 2022 · Quy tắc nhãn theo CDC _MICHD. Khảo sát cắt ngang không xác định thời điểm mắc mới.",
    ),
    (
        "Hoan   /   Dữ liệu thiếu",
        "Nếu xóa mọi dòng thiếu, mẫu thay đổi ra sao?",
        [
            (
                "44,73%",
                "Phản hồi bị loại",
                "Bản đủ 40 trường có 246.022 dòng, đã nằm trong nguồn chính.",
            ),
            ("8,79%", "Đủ 40 trường", "21.616 / 246.022 phản hồi có tiền sử."),
            (
                "9,34%",
                "Thiếu ít nhất một trường",
                "18.135 / 194.089 phản hồi có nhãn. Giữ từng dòng nếu đủ biến cho câu hỏi.",
            ),
        ],
        "Chia 440.111 dòng có nhãn thành train 308.077, validation 66.017 và test 66.017. Phân tầng theo nhãn, seed 42.",
    ),
    (
        "Hưởng / Khảo sát 38 thuộc tính",
        "Những đặc điểm nào nổi bật trong toàn bộ dữ liệu?",
        "analysis/top10.png",
        "So sánh 38 biến bằng Cramér’s V trên train. Sức khỏe tự đánh giá và tuổi gần ngang nhau. Loại hai câu tạo nhãn.",
    ),
    (
        "Hưởng / Nhân khẩu học",
        "Khoảng cách giữa nam và nữ rộng dần ở các nhóm lớn tuổi",
        "analysis/agesex.png",
        "18–24 tuổi chênh khoảng 0,17 điểm phần trăm. Ở tuổi 80+, tỷ lệ là 30,72% ở nam và 18,64% ở nữ. Đây là các nhóm người khác nhau.",
    ),
    (
        "Hưởng / Sức khỏe tự đánh giá",
        "Trong cùng nhóm tuổi, đánh giá sức khỏe vẫn phân tách rõ",
        "analysis/health.png",
        "Trong nhóm 45–64 tuổi, tỷ lệ từ 1,82% đến 28,78%. Người từng có biến cố tim có thể đánh giá sức khỏe thấp hơn.",
    ),
    (
        "Hoan / Bệnh đi kèm",
        "Tuổi trẻ không đồng nghĩa với tỷ lệ tiền sử luôn thấp",
        "analysis/burden.png",
        "18–44 tuổi có ≥4 mục đạt 169/892 (18,95%). Nếu loại người báo đột quỵ hoặc bệnh thận, còn 56/502 (11,16%).",
    ),
    (
        "Hưởng / Hồi quy",
        "Liên hệ với mất răng yếu đi nhưng vẫn còn sau hiệu chỉnh",
        "analysis/teeth.png",
        "Mất toàn bộ so với chưa mất răng. Trên cùng 272.386 dòng, OR từ 6,51 xuống 2,39 khi xét tuổi, giới, hút thuốc và đái tháo đường.",
    ),
    (
        "Hưởng / Khả năng sinh hoạt",
        "Có vận động vẫn có thể gặp khó khăn khi đi lại",
        "analysis/walking.png",
        "Ở tuổi 45–64, nhóm vận động nhưng khó đi lại có tỷ lệ 16,76%. Nhóm không vận động nhưng đi lại dễ dàng có tỷ lệ 7,02%.",
    ),
    (
        "Hoan / Chuẩn hóa",
        "Cơ cấu tuổi và giới che khuất liên hệ với sức khỏe tinh thần",
        "analysis/mind.png",
        "Ở hàng đầu, so cột cuối với cột đầu. Tỷ lệ thô 5,31% so với 7,20% chuyển thành 8,83% so với 6,10% sau chuẩn hóa.",
    ),
    (
        "Hưởng   /   Khám phá",
        "Trung bình gần bằng nhau, hai đuôi lại khác biệt",
        "analysis/sleep.png",
        "Trung bình 7,06 và 7,02 giờ. Sau hiệu chỉnh tuổi và giới, OR ở hai đuôi là 2,26 và 1,95 so với nhóm 7–8 giờ.",
    ),
    (
        "Đức Anh   /   Khai phá luật",
        "Hai thuật toán có tìm ra cùng quy luật?",
        [
            (
                "308.077",
                "Giao dịch train",
                "Tuổi, BMI, hút thuốc, vận động, đái tháo đường. Mỗi vế trái có tối đa hai mục.",
            ),
            (
                "354",
                "Tập phổ biến",
                "Apriori và FP-Growth trùng toàn bộ số đếm ở support tối thiểu 0,5%.",
            ),
            (
                "39",
                "Luật có lift > 1",
                "Vế phải là tiền sử dương. Chọn năm luật đôi theo mức tăng so với điều kiện đơn mạnh hơn.",
            ),
        ],
        "Một lượt chạy mlxtend 0.23.4 mất 1,15 và 351,56 giây. Kết quả thời gian phụ thuộc cách cài đặt và dữ liệu.",
    ),
    (
        "Đức Anh   /   Kiểm tra validation",
        "Biết thêm đái tháo đường bổ sung gì ngoài tuổi?",
        [
            ("17,45%", "Từ 65 tuổi", "Tỷ lệ tiền sử trong nhóm tuổi này cao hơn mức chung 9,03%."),
            (
                "22,00%",
                "Đái tháo đường",
                "2.001 trong 9.096 người có đái tháo đường báo cáo tiền sử.",
            ),
            (
                "27,07%",
                "Đồng thời cả hai",
                "1.387 / 5.123 phản hồi. Support 2,10%, lift 3,00. CI 95% từ 25,87% tới 28,31%.",
            ),
        ],
        "Validation · Thêm 5,08 điểm phần trăm so với điều kiện đơn mạnh hơn. Cả năm luật đôi đều giữ mức tăng dương.",
    ),
    (
        "Đức Anh   /   MiniBatchKMeans",
        "Khác biệt giữa hai cụm phụ thuộc cơ cấu tuổi",
        "mining/clusters.png",
        "k = 2 trong 5 phương án. ARI 0,704 qua ba seed, silhouette 0,197. Hai cụm còn chồng lấn. Chỉ ghép nhãn sau khi khóa.",
    ),
    (
        "Hưng   /   Đối chứng",
        "Thêm thông tin hay đổi thuật toán?",
        [
            (
                "0,2140",
                "Tuổi và giới",
                "AP validation của Logistic với hai biến. Điểm hằng có AP 0,0903.",
            ),
            ("0,2657", "Logistic tám biến", "Cùng C = 1, thêm sáu biến nâng AP thêm 0,0517."),
            (
                "0,2675",
                "Random Forest",
                "AP nhỉnh hơn Logistic đã tối ưu khoảng 0,0018. Chọn 200 cây, sâu 16, ít nhất 30 dòng mỗi lá.",
            ),
        ],
        "CV phân tầng 3 fold trên 60.000 dòng train. Fit lại trên toàn train. Chọn theo AP validation, khóa ngưỡng tối đa F2.",
    ),
    (
        "Hưng / Thử nghiệm bổ sung",
        "Bệnh đi kèm bổ sung bao nhiêu thông tin cho mô hình?",
        "analysis/blocks.png",
        "Logistic, cùng ba fold chỉ trên train. Các biến có thể phản ánh thông tin sau chẩn đoán. Không dùng thí nghiệm này để thay mô hình đã khóa.",
    ),
    (
        "Hưng   /   Đánh giá cuối",
        "Nhận diện 79,52% ca dương, precision chỉ 18,87%",
        "modeling/test.png",
        "Test · Ngưỡng 0,089496. Recall ở 18–44 tuổi là 53/292 (18,15%), ở nhóm 65+ là 3.796/4.124 (92,05%).",
    ),
    (
        "Minh Đức   /   TreeSHAP",
        "Tuổi đóng góp nhiều nhất vào điểm mô hình",
        "explain/global.png",
        "Cộng có dấu theo biến gốc trước khi lấy trung bình trị tuyệt đối. Sai số cộng lớn nhất 2,22 × 10⁻¹⁵ trên 500 dòng.",
    ),
    (
        "Minh Đức   /   Dashboard",
        "Từ điểm nền 0,09034 đến hai phía ngưỡng",
        "explain/local.png",
        "Demo ba trang · Khám phá 38 biến, kiểm tra một luật, chấm hồ sơ mẫu. Hai hình giải thích thuộc hồ sơ tính sẵn.",
    ),
    (
        "Hoan   /   Kết luận",
        "Ba điều cần xem trước khi tin một tỷ lệ chung",
        [
            (
                "01",
                "Cơ cấu mẫu",
                "Cùng tuổi, tỷ lệ vẫn khác theo bệnh đi kèm và hạn chế chức năng. Chuẩn hóa có thể đảo chiều so sánh.",
            ),
            (
                "02",
                "Mốc so sánh",
                "Luật đôi còn giá trị khi so với từng điều kiện. Cụm có tỷ lệ thấp hơn toàn mẫu có thể cao hơn ở người lớn tuổi.",
            ),
            (
                "03",
                "Sai số phân nhóm",
                "Sáu biến giúp tăng AP, nhưng mô hình bỏ sót nhiều người trẻ. Chưa phù hợp để chẩn đoán.",
            ),
        ],
        "Kaggle BRFSS 2022 · CDC _MICHD · Imani và cộng sự (2026), DOI 10.1016/j.ahjo.2026.100719. Nguồn và cách tái tạo trong README.md và reports/report.pdf.",
    ),
]
