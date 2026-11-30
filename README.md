# Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022

Bài tập lớn môn Khai phá và phân tích dữ liệu.

Xem [hướng dẫn chung](AGENTS.md) để theo dõi kế hoạch 4 tuần, phân công và cấu trúc dự án. Kế hoạch từng thành viên cùng từ điển dữ liệu nằm trong [docs/](docs/).

Hai CSV nguồn được đặt trong `data/raw/`. Dùng `heart_2022_with_nans.csv` cho phân tích chính và `heart_2022_no_nans.csv` để đối chiếu trên các phản hồi đầy đủ. Các đường dẫn trong tài liệu được tính từ gốc dự án.

## Chuẩn bị dữ liệu

Đã kiểm tra bước này với Python 3.13.7. Chạy từ thư mục gốc của dự án sau khi đặt hai CSV vào `data/raw/`.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/data/prepare.py
```

Nếu môi trường hiện tại đã cài đủ các phiên bản trong `requirements.txt`, có thể chạy `python src/data/prepare.py`. Chạy lại cùng nguồn và phiên bản thư viện sẽ tái tạo cùng ID và tập chia. Nguồn được nhận diện bằng SHA-256 trong `configs/data_contract.json`.

| Tệp bàn giao | Nội dung |
|---|---|
| `data/processed/survey.parquet` | 445.132 dòng gốc cùng `row_id`, `is_complete_case` và nhãn nullable `heart_history` |
| `data/splits/split.csv` | 440.111 dòng xác định nhãn, mỗi `row_id` thuộc đúng một tập |
| `configs/data_contract.json` | Nguồn, hash, seed, quy tắc nhãn, tám biến đầu vào, kiểu dữ liệu và các mức danh mục |
| `configs/example_input.json` | Một hồ sơ đầy đủ lấy từ train theo đúng tám biến để kiểm tra giao diện |
| `data/processed/quality_summary.csv` | Số thiếu, số mức và thống kê mô tả của 40 cột |
| `data/processed/category_counts.csv` | Tần số từng mức và giá trị thiếu của biến phân loại |
| `data/processed/numeric_checks.csv` | Kiểm tra miền số và cờ ngoại lai IQR |
| `data/processed/complete_case_comparison.csv` | Đối chiếu thành phần tuổi, giới, nhãn theo trạng thái đủ 40 trường |
| `data/processed/sample_flow.csv`, `data/processed/split_summary.csv` | Luồng chọn mẫu và số ca theo tập chia |

Ví dụ lấy train để bắt đầu EDA hoặc huấn luyện.

```python
import json
from pathlib import Path
import pandas as pd

survey = pd.read_parquet("data/processed/survey.parquet")
splits = pd.read_csv("data/splits/split.csv")
contract = json.loads(Path("configs/data_contract.json").read_text(encoding="utf-8"))
train_ids = splits.loc[splits["split"].eq("train"), ["row_id"]]
train = train_ids.merge(survey, on="row_id", validate="one_to_one")
X_train = train[contract["features"]]
y_train = train["heart_history"].astype(int)
```

Các trường nguồn được giữ nguyên giá trị. Phần điền thiếu, mã hóa và chuẩn hóa sẽ được fit trong train của từng pipeline. Số thiếu và thống kê toàn nguồn phục vụ kiểm kê chất lượng. Khi thực hiện EDA theo nhãn, kiểm định hoặc khám phá luật, chọn đúng train bằng `split.csv`.

Xem [kết quả phần dữ liệu của Hoan](reports/sections/data.md) để biết số liệu đã kiểm tra và các mốc bàn giao còn phụ thuộc phần mô hình, thống kê của nhóm.
