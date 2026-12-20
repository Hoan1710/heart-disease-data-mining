# Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022

Bài tập lớn môn Khai phá và phân tích dữ liệu.

**Bắt đầu tại đây.** Mỗi phiên làm việc cần đọc kỹ toàn bộ [kế hoạch 4 tuần của 5 thành viên](docs/ke-hoach-du-an.md) và [quy ước dự án](AGENTS.md). Mục 12 của kế hoạch ghi trạng thái bàn giao và các việc chưa nghiệm thu.

[Tài liệu tham khảo](docs/tai-lieu-tham-khao.md) gồm bảy bài báo liên quan đến phân cụm, lựa chọn đặc trưng, học máy và giải thích mô hình, cùng các nguồn dữ liệu BRFSS.

## Đang triển khai · phiên bản 1.2

Mở trang **Khám phá mở rộng** trên dashboard tại repo để xem thí nghiệm mới. [Báo cáo PDF](reports/report.pdf) và [bản Markdown](reports/report.md) đã cập nhật theo thí nghiệm 1.2. Slide và ZIP vẫn ở bản 1.1.

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m streamlit run app/streamlit_app.py
```

### Tái tạo phần mở rộng

Dùng môi trường đã cài requirements, survey.parquet, split.csv và các bảng EDA từ bước discover, atlas. Các lệnh dưới đây chỉ dùng train và các kết quả tổng hợp đã lưu. Không chạy lại bước đánh giá test.

```powershell
$py = ".venv\Scripts\python.exe"
foreach ($step in "search","interactions","clusters","models","scale","charts","verify") {
    & $py -m "src.research.$step"
    if ($LASTEXITCODE -ne 0) { throw "Dừng ở $step" }
}
& $py -m src.check_app
```

| Thao tác | Đầu ra và cách đọc |
|---|---|
| Sàng lọc | [screen.csv](outputs/research/search/screen.csv) giữ một tổ hợp mức cho mỗi bộ biến. 11 dòng n bằng 0 đánh dấu không có ô hợp lệ đạt 800 người. |
| Kiểm tra nội bộ | [check.csv](outputs/research/search/check.csv) so điều kiện thêm với phần còn lại của nhóm cha. [contrasts.csv](outputs/research/interactions/contrasts.csv) đo tương tác trên thang cộng, tách riêng hai họ kiểm định thô và chuẩn hóa. |
| Phân cụm | [summary.csv](outputs/research/clusters/summary.csv) so 12 cấu hình. Đọc cả ARI và tỷ trọng cụm nhỏ nhất. |
| Học máy | [60.000 dòng](outputs/research/models/metrics.csv) và [toàn train](outputs/research/scale/metrics.csv) là hai quy mô khác nhau. Lọc fold = OOF để xem dự đoán gộp ngoài fold. |
| Giải thích | [importance.csv](outputs/research/models/importance.csv) gồm SHAP tuyến tính, hoán vị theo nhóm và biên độ hệ số của Logistic. [Biểu đồ](outputs/research/charts) và [kiểm tra](outputs/research/integrity.json). |

## Tài liệu cũ và cài đặt môi trường

- [Báo cáo PDF](reports/report.pdf) · [Markdown](reports/report.md) · [20 slide PDF](reports/slides/BRFSS-2022.pdf) · [Kịch bản demo](reports/slides/demo.md) · [Bảng truy nguồn phát hiện](reports/findings.csv).
- Mở trực tiếp hai PDF nếu chỉ cần đọc và trình bày. Để dùng app, giải nén toàn bộ gói BRFSS-2022-BTL.zip vào một thư mục riêng. Bản ZIP có pipeline đã khóa và bảng tổng hợp, không cần tải lại CSV để demo. Git bỏ qua các tệp joblib. Chỉ nạp bản do nhóm tạo từ nguồn tin cậy.
- Đã dùng Python 3.13.9 64-bit, PowerShell trên Windows. Thực hiện tại thư mục chứa README. Nếu đã có môi trường đúng phiên bản, bỏ qua lệnh tạo môi trường.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m src.check_app
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Mở địa chỉ localhost mà Streamlit in ra. Kiểm hồ sơ mẫu đạt điểm 0,195713. Dừng bằng Ctrl+C. Trên macOS hoặc Linux dùng .venv/bin/python thay đường dẫn Python Windows.

## Tái tạo thí nghiệm trong thư mục mới

Bảo toàn bản nộp. Tạo thư mục làm việc mới và sao chép riêng src, configs, requirements.txt cùng app, không sao chép outputs cũ. Cài môi trường như trên. Tải hai CSV 2022 từ [Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data), đặt vào data/raw với tên heart_2022_with_nans.csv và heart_2022_no_nans.csv. Kiểm tra hash với configs/data_contract.json trước khi tái tạo. Không cộng hai tệp. Chạy lần lượt và dừng nếu có lỗi.

```powershell
New-Item -ItemType Directory -Force -Path data/processed,data/splits,outputs/analysis,outputs/mining,outputs/modeling,outputs/explain
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$py = ".venv\Scripts\python.exe"
& $py src/data/prepare.py
& $py src/analysis/smoking.py
& $py -m src.analysis.statistics
& $py -m src.analysis.discover
& $py -m src.analysis.robustness
& $py -m src.analysis.atlas
& $py -m src.analysis.blocks
& $py -m src.analysis.check_exploration
& $py -m src.mining.rules
& $py -m src.mining.clusters
& $py -m src.modeling.train
& $py -m src.analysis.sensitivity
& $py -m src.explain.explain
& $py -m src.figures
& $py -m src.check --preflight
```

Thí nghiệm blocks dùng ba fold trên toàn train để đánh giá các nhóm biến sau khám phá. Mô hình chính vẫn dùng tám biến. Các lệnh chọn mô hình bên dưới dành cho tái tạo từ đầu trong thư mục mới.

FP-Growth có thể mất vài phút. Cố định seed 42, thử thêm 21 và 84 cho cụm. Kiểm chứng chéo 3 fold trên 60.000 dòng train phân tầng, sau đó fit lại trên toàn train. Các tệp JSON trong outputs ghi phiên bản, thời gian và mã nhận diện. Khi dùng bản giải nén không có Git, cài Git nếu cần ghi phiên bản mã nguồn.

**Bản phát hành đã đánh giá test.** Không chạy đánh giá khi demo hoặc tổng duyệt. Lệnh cuối đã dùng trong lần chạy chính là `python -m src.modeling.evaluate --final`. Lệnh yêu cầu biên bản preflight và từ chối khi đã có kết quả test. Chỉ dùng cho lần tái lập độc lập đã khóa cấu hình. Không sử dụng kết quả test để chọn lại ngưỡng. Khi có kết quả cuối, dùng `python -m src.figures` và `python -m src.extra_figures` để dựng hình từ kết quả lưu và train. Trong repo đầy đủ, `python -m src.publish` chỉ dựng báo cáo PDF và Markdown. Tùy chọn `--slides` mới dựng thêm slide. Lệnh `python -m src.package` đóng gói và kiểm tra ZIP. Văn bản, chú thích và slide gắn với lần chạy đã rà soát, cần so lại số liệu nếu thay nguồn hay cấu hình.

## Kết quả cần đối chiếu

| Phần | Đầu ra | Kiểm tra |
|---|---|---|
| Nguồn | data/processed, data/splits | 440.111 ID có nhãn, 39.751 ca dương |
| EDA | outputs/analysis | [38 biến, 12 hình mới](docs/phat-hien-du-lieu.md) · V và BH trong screen.csv · số ca theo mức trong levels.csv · bệnh kèm, mất răng, chức năng và sức khỏe tinh thần |
| Khai phá | outputs/mining | 354 tập mục, 39 luật sau lọc, 2 cụm |
| ML | outputs/modeling | Random Forest, AP test 0,2681, recall 79,52%, precision 18,87% |
| SHAP | outputs/explain | 500 phản hồi validation, 8 biến, hai ví dụ ở hai phía ngưỡng |

Các điểm dự đoán minh họa khả năng phân loại tiền sử tự báo cáo. Dữ liệu không cho phép suy luận nhân quả hoặc dự báo nguy cơ bệnh tim tương lai.
