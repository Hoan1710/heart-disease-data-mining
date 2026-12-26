# Báo cáo cải tiến và tinh gọn pipeline khai phá dữ liệu BRFSS 2022

**Đề tài:** Phân tích các yếu tố liên quan và nhận diện tiền sử bệnh tim tự báo cáo bằng khai phá dữ liệu và học máy trên bộ dữ liệu BRFSS 2022
**Người thực hiện:** Lê Đức Anh
**Nhánh Git bàn giao:** `duc_anh` · **Commit:** `ace127e` (`Add refined pipeline scripts and outputs`, gốc từ `f6b64f2`)
**Ngày lập báo cáo:** 22/12/2026
**Phạm vi dữ liệu:** Chỉ sử dụng tập **`train`** (`308.077` phản hồi, `27.826` ca dương `heart_history = 1`, tỷ lệ `9,03%`). Tập **`test`** (`66.017` dòng đã khóa cho mô hình Random Forest 8 biến) **tuyệt đối không được mở lại**.

> **Lưu ý diễn giải bắt buộc:** Bộ dữ liệu BRFSS 2022 (bản Kaggle) là khảo sát **cắt ngang, tự báo cáo**, không có trọng số, tầng và cụm chọn mẫu. Mọi tỷ lệ, Odds Ratio (OR) và khoảng tin cậy chỉ mô tả mẫu nghiên cứu; đầu ra mô hình phải gọi là **điểm phân loại tiền sử bệnh tim**, không suy diễn quan hệ nhân quả hay nguy cơ mắc mới trong tương lai.

---

## 1. Tóm tắt điều hành

Trước khi đẩy nhánh `duc_anh` lên GitHub, tôi đã rà soát lại các kết quả khám phá, luật kết hợp, phân cụm, học máy và giải thích mô hình hiện có của dự án, đối chiếu với tài liệu tham khảo và kiến thức môn Khai phá dữ liệu (khung **CRISP-DM**). Từ đó, tôi xây dựng và đóng gói **5 module tinh gọn, tái lập được** trong `src/research/` (`refined_eda.py`, `refined_rules.py`, `refined_clusters.py`, `refined_eval.py`, `refined_geo.py`) cùng runner `src/research/refined_all.py`.

Toàn bộ pipeline (4 module đầu chạy `180,5s`; bổ sung `refined_geo.py` hỗ trợ cờ `--geo-only`), xuất **`17` bảng CSV**, **`7` biểu đồ PNG**, `pipeline_manifest.json` và `run.json` vào `outputs/research/refined/`. Mọi bước đều tuân thủ nguyên tắc **tối giản có chủ đích (Occam's Razor)**: giữ lại những phát hiện và phương pháp chuẩn xác, nhanh và giải thích được nhất; mạnh tay loại bỏ các thử nghiệm cồng kềnh, thừa thãi hoặc không vượt được phương pháp chuẩn giáo trình.

---

## 2. Những vấn đề tồn đọng trước khi cải tiến

Qua kiểm toán mã nguồn, bảng kết quả các đợt 1.0–1.2 và đối chiếu với các bài báo tham khảo, tôi phát hiện **7 vấn đề tồn đọng** cần xử lý:

1. **Bẫy "cụm ô thiếu" và ảo giác chỉ số ổn định (`ARI`) trong phân cụm C6:** Không gian one-hot 24 trường giữ mức thiếu riêng (`"?"`) làm cả `Ward` gốc lẫn `GMM` gốc lệch tỷ lệ ô thiếu giữa hai cụm (`8,82 pp` và `7,84 pp`). Đặc biệt, sau khi lọc biến đa cộng tuyến, `Ward` vẫn gom mạnh các dòng bỏ trống câu trả lời vào một cụm nhỏ (`32,23 pp` chênh ô thiếu), tạo ảo giác `ARI = 1,000` dù không có ý nghĩa tách biệt tiền sử bệnh tim (`OR_adj = 0,94`, `p = 0,85`). Ngoài ra, chưa có kiểm định xu hướng phân cụm (`Hopkins`) hay thử nghiệm bỏ khối biến (`ablation`) để xác định khối nào đang chi phối ranh giới cụm.
2. **Hạn chế của `MiniBatchKMeans` và cân bằng trọng số ở C4/C5:** Phép gán cụm `MiniBatchKMeans` trên 308.077 dòng (`5` biến) chỉ đạt `ARI = 0,704` (sát ngưỡng chấp nhận `0,70`) do dao động theo seed; chưa đối chứng với K-Means toàn phần. Đồng thời, ghi chú cũ về việc chia cột one-hot cho `√2` thực chất lại làm tăng lệch tỷ trọng khối biến số (`75,5% → 86,0%`), không đạt mục tiêu cân bằng.
3. **Thiếu kiểm chứng hậu phân cụm điều chỉnh tuổi × giới (dễ dính nghịch lý Simpson):** Tỷ lệ tiền sử thô giữa hai cụm ở C5/C4 bị tuổi tác chi phối nặng (cụm trẻ hơn có tỷ lệ thô thấp hơn hẳn cụm lớn tuổi hơn). Nếu chỉ báo tỷ lệ gộp mà không hồi quy Logistic hiệu chỉnh `AgeCategory(13 mức) + Sex`, người đọc dễ rút ra kết luận ngược bản chất.
4. **Chưa có chẩn đoán điểm xa tâm (ngoại lệ đa bệnh lý):** Các hồ sơ nằm xa tâm cụm thường bị coi là nhiễu cần xóa bỏ hoặc gán lại cứng. Chưa có kiểm định xem nhóm xa tâm ở BRFSS là lỗi nhập liệu hay là nhóm người đa bệnh lý nặng mang thông tin hữu ích.
5. **Xếp hạng luật kết hợp còn thiếu góc nhìn bao phủ và dư thừa luật đôi:** Apriori C3 sinh `39` luật có `lift > 1`, nhưng nhiều luật đôi không cải thiện confidence so với luật đơn mạnh hơn. Ở B6 (`40` tổ hợp 38 biến), chỉ dùng `rate`/`delta`/`lift` chưa cho thấy rõ đánh đổi giữa *nhóm hiếm tỷ lệ cao* và *nhóm phổ biến đóng góp nhiều ca vượt nền*.
6. **Chưa kiểm toán độ biến dạng phân phối của điền trung vị và biến nhiễu ở `BMI`:** Dự án mặc định dùng `SimpleImputer(median)` mà chưa đo thống kê `K-S` hay mức nén `SD`/`IQR` cũng như tổn thất nếu loại bỏ dòng thiếu. Với `BMI`, việc chỉ so nhị phân hoặc chưa kiểm soát đa biến bệnh nền dễ làm hiểu sai tín hiệu nhóm gầy (`BMI < 18,5`) trong khảo sát cắt ngang.
7. **Thiếu bằng chứng bảo vệ cỡ mẫu `60.000`, giữ nền tự nhiên `9,03%` và cảnh báo sai sót ở người trẻ `18–44`:** Chưa có đường học (`Learning Curve`) chứng minh mẫu phân tầng `60k` đủ đại diện cho toàn `train` `308k`; chưa có thực nghiệm đối chứng để bác bỏ đề xuất tái lấy mẫu quá mức (`ROS`) trước khi chia fold (cách làm dễ gây thổi phồng điểm giả tạo trong một số bài báo); và chưa giải mã bằng `Subgroup SHAP` nguyên nhân mô hình 8 biến bỏ sót phần lớn ca dương ở nhóm tuổi `18–44`.

---

## 3. Phương pháp cải tiến và dẫn chứng tài liệu tham khảo

Mỗi cải tiến đều xuất phát trực tiếp từ kiến thức học phần Khai phá dữ liệu hoặc các bài báo trong [`docs/tai-lieu-tham-khao.md`](tai-lieu-tham-khao.md), đồng thời được chọn lọc chặt chẽ theo nguyên tắc *Occam's Razor*:

| Nhóm vấn đề | Phương pháp cải tiến đã áp dụng | Dẫn chứng tham khảo | Vai trò trong pipeline mới |
|---|---|---|---|
| Hiểu dữ liệu & biến nhiễu `BMI` | Phân tầng `BMI < 25` vs `≥ 25` (kiểm định χ², hiệu chỉnh BH, CI Wilson) và **3 mô hình Logistic lũy tiến trên 4 bậc WHO + `Missing`** (`M1` thô → `M2` `+ Tuổi(13) & Giới` → `M3` `+ Đa biến lâm sàng`). | `[7]` Imani et al. (2026), *Am. Heart J. Plus* 63:100719 (DOI `10.1016/j.ahjo.2026.100719`) | `src/research/refined_eda.py` |
| Kiểm toán điền thiếu số | Đo **thống kê K-S 2 mẫu** và mức nén `SD`/`IQR` ngoài fold của `SimpleImputer(median)` so với `Mean`; đối chứng lượng mẫu mất và độ lệch nền khi loại bỏ dòng thiếu (`Drop_CompleteCase`). | `[5]` Shams et al. (2026), *BMJ Health Care Inform.* 33:e101955 (DOI `10.1136/bmjhci-2025-101955`) | `src/research/refined_eda.py` |
| Khai phá luật kết hợp & sàng lọc tổ hợp | Bổ sung **`Leverage` (kèm `Excess_Cases`)**, **`Jaccard`**, kiểm chứng lọc dư thừa **`δ > 0`** trên Apriori C3 và dựng **đường biên Pareto (`Lift` vs `Leverage`)** cho 40 tổ hợp B6. | Giáo trình Khai phá dữ liệu, **Chương 4.4** (độ đo luật kết hợp và lọc dư thừa) | `src/research/refined_rules.py` |
| Tiền xử lý & hậu kiểm phân cụm | Kiểm định **`Hopkins`** xác nhận xu hướng phân cụm; lọc đa cộng tuyến mù nhãn bằng **`Cramér's V ≤ 0,35`**; thử nghiệm **`Ablation` 4 khối biến + `No_Missing_Level`**; hồi quy Logistic hậu phân cụm điều chỉnh **`AgeCategory(13) + Sex`** kèm biểu đồ **Coordinate Profile Min-Max `[0, 1]`** và **Forest Plot OR**. | `[4]` Madrid et al. (2025), *Eur. Heart J. – Digital Health* 6(3):435–446 (DOI `10.1093/ehjdh/ztaf013`) | `src/research/refined_clusters.py` |
| Đối chứng họ phân cụm dữ liệu hỗn hợp | Bổ sung **`Gower_Classic + PAM`** (FastPAM1) trên mẫu C6 `3k fit / 4k check` để đối chiếu 3 họ thuật toán: Phân phối (`GMM`), Medoid (`Gower + PAM`), và Phân vùng (`K-Means`). | `[1]` Liu et al. (2024), *BMC Med. Res. Methodol.* 24:305 (DOI `10.1186/s12874-024-02427-8`) | `src/research/refined_clusters.py` |
| Không gian độ đo & chẩn đoán ngoại lệ | Triển khai **`C6_Mixed_Zscore`** (`Euclidean`, `Cosine`), nâng cấp C4 `308.077` dòng lên **Full-batch `K-Means`** (`Euclidean`, `Cosine`, chunking `50.000` dòng), và xây dựng module **chẩn đoán điểm xa tâm chỉ gắn cờ (`DistZ > 2` và hàng rào `IQR`)**, tuyệt đối không gán lại cứng. | `[2]` Al-Khamees et al. (2026), *Scientific Reports* 16:3490 (DOI `10.1038/s41598-025-30176-1`) | `src/research/refined_clusters.py` |
| Cỡ mẫu & kiểm chứng rò rỉ cân bằng lớp | Dựng **`Learning Curve` (`5k → 308.077`, 3-fold CV)** cho `E2_Logistic` và `E3_Logistic`; thực nghiệm đối chứng có kiểm soát **`No_Resampling` vs `ROS_Inside_Fold` vs `ROS_Before_CV_Leak`** trên `E3_Logistic` (`60k`). | `[7]` Imani et al. (2026), *Am. Heart J. Plus* 63:100719 (mục tái lấy mẫu mất cân bằng lớp trên BRFSS 2022) | `src/research/refined_eval.py` |
| Diễn giải phân nhóm & cảnh báo có trách nhiệm | Tính **`Subgroup SHAP` (`Sex × Age3`)** chính xác (linear SHAP cho `E2/E3 Logistic` trên `60k` OOF; `TreeExplainer` của `shap 0.54.1` cho `E2_RF` fold 1) và phân tích **`TP vs FN` nhóm trẻ `18–44`**, đo tỷ lệ ca `FN` được mô hình 38 biến cứu lại. | `[5]` Shams et al. (2026), *BMJ Health Care Inform.* 33:e101955 (trình bày SHAP theo phân nhóm trên khảo sát BRFSS/NHIS) | `src/research/refined_eval.py` |

*Ghi chú tinh gọn phương pháp:* Các biến thể phức tạp hơn đã được khảo sát nhưng **không đưa vào pipeline chuẩn** vì nặng, kém ổn định hoặc không vượt được giải pháp đơn giản hơn. Ngoài ra, hai chi tiết toán học ngắn cần lưu ý: (i) khi cố định vế phải `heart_history = 1`, `Conviction = (1 − P(Y)) / (1 − conf)` đồng biến hoàn toàn với `Lift` (`Spearman ρ = 1,0000`) nên được lược bỏ khỏi bảng xếp hạng chính; (ii) ở C4, việc chia cột one-hot cho `√2` làm tăng lệch tỷ trọng khối biến số từ `75,5%` lên `86,0%` nên không được sử dụng. Các bài `[3]` và `[6]` liên quan đến chọn lọc đặc trưng cổ điển trên tập UCI/KNN nên không áp dụng trực tiếp vào đợt tinh gọn này.

---

## 4. Kết quả định lượng chi tiết

Toàn bộ số liệu dưới đây được trích trực tiếp từ lần chạy `python -m src.research.refined_all` đã push lên nhánh `duc_anh` (`ace127e`, tổng thời gian **`180,5s`**, xem `outputs/research/refined/run.json` và `pipeline_manifest.json`).

### 4.1. Module 01 — `refined_eda.py` (`25,0s`): Phân tầng `BMI` và kiểm toán điền trung vị

- **Phân tầng nhị phân `BMI < 25` vs `BMI ≥ 25`:** Trên toàn `train`, tỷ lệ tự báo cáo tiền sử bệnh tim là **`7,34%`** so với **`10,20%`** (`Δ = +2,86 pp`, `q_bh = 5,48 × 10⁻¹²⁵`). Trên phần đủ cả 40 trường (`is_complete_case`), mẫu hình giữ nguyên (`6,75%` vs `9,67%`, `Δ = +2,91 pp`).
- **Hồi quy 4 bậc WHO + `Missing` (`n = 308.077`, nhóm tham chiếu `18,5–24,9` với `n = 81.173`, `7,26%`):**

| Nhóm BMI | `n` | Tỷ lệ | `M1` thô (CI 95%) | `M2` `+ Tuổi(13) & Giới` (CI 95%) | `M3` `+ Đa biến lâm sàng` (CI 95%) |
|---|---:|---:|---:|---:|---:|
| `<18,5` (Gầy) | `4.687` | `8,68%` | `1,214 [1,093; 1,349]` | `1,338 [1,199; 1,493]` | **`0,904 [0,805; 1,016]` (`p = 0,089`)** |
| `25,0–29,9` | `97.028` | `9,48%` | `1,337 [1,292; 1,383]` | `1,200 [1,158; 1,243]` | `1,142 [1,100; 1,186]` |
| `≥30,0` | `91.778` | `10,96%` | `1,572 [1,520; 1,626]` | `1,730 [1,669; 1,793]` | `1,203 [1,157; 1,250]` |
| `Missing` | `33.411` | `6,78%` | `0,928 [0,883; 0,976]` | `1,209 [1,147; 1,275]` | `1,038 [0,978; 1,102]` (`p = 0,224`) |

- **Kiểm toán `SimpleImputer(median)` (`60.000` `train`, 3-fold OOF):**
  - Loại bỏ dòng thiếu trên 6 biến số liên tục làm mất **`8.760/60.000` dòng (`14,60%`)** và lệch tỷ lệ nền (`9,12%` ở dòng đủ vs `8,53%` ở dòng bị loại).
  - Điền trung vị giữ `D_KS ≤ 0,054` (`BMI 0,054`, `Weight 0,047`, `Height 0,030`, `PhysDays 0,009`, `MentDays 0,007`, `SleepHours 0,004`), nhưng nén phân tán ở `BMI` (`IQR −13,2%`, `SD −5,4%`) và `MentalHealthDays` (`IQR −20,0%`).
  - So với điền trung bình (`Mean`), chênh lệch AP ngoài fold chỉ là **`−0,00001`** ở cả `E2_Logistic` (`AP = 0,2645`) lẫn `E3_Logistic` (`AP = 0,3687`).

- **Đầu ra:** `bmi_stratified.csv`, `bmi_who_4band_or.csv`, `missing_median_audit.csv`, [`fig01_bmi_and_missing_audit.png`](../outputs/research/refined/fig01_bmi_and_missing_audit.png).

### 4.2. Module 02 — `refined_rules.py` (`1,6s`): Đánh giá luật kết hợp Chương 4.4

- **Apriori C3 (`39` luật trên `train`, `N = 308.077`, `n_Y = 27.826`):** `7` luật đơn + `13` luật đôi có `δ > 0` + **`19/32` (`59,4%`) luật đôi dư thừa (`δ ≤ 0`)** dù đều có `lift > 1`.
- **Sàng lọc B6 (`40` tổ hợp 38 biến trên đối chiếu nội bộ `N = 92.424`, `n_Y = 8.348`, nền `9,03%`):** `37/40` tổ hợp dương có ý nghĩa (`q < 0,05` và `δ > 0`); **`7` tổ hợp nằm trên đường biên Pareto `(Lift, Leverage)`**.
  - Tương quan thứ hạng thấp (`ρ(Lift, Leverage) = 0,156`; `ρ(Lift, Jaccard) = −0,007`) khẳng định cần đọc song song nhiều thước đo:

| Tổ hợp B6 tiêu biểu | `n` | Dương | Tỷ lệ | `Lift` | Ca vượt nền | `Jaccard` | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| `HadStroke=Yes & HadKidneyDisease=Yes` | `542` | `284` | `52,40%` | **`5,80`** | `+235` | `0,033` | Có |
| `HadCOPD=Yes & HadDiabetes=Yes` | `1.895` | `742` | `39,16%` | `4,34` | `+571` | `0,078` | Có |
| `HadDiabetes=Yes & DifficultyWalking=Yes` | `4.304` | `1.388` | `32,25%` | `3,57` | `+999` | `0,123` | Có |
| `PhysicalActivities=No & ChestScan=Yes` | `9.786` | `2.114` | `21,60%` | `2,39` | **`+1.230`** | **`0,132`** | Có |

- **Đầu ra:** `rules_c3_ch44.csv`, `combos_b6_ch44.csv`, [`fig02_rules_pareto_ch44.png`](../outputs/research/refined/fig02_rules_pareto_ch44.png).

### 4.3. Module 03 — `refined_clusters.py` (`64,5s`): Phân cụm sạch bẫy ô thiếu & chẩn đoán ngoại lệ

- **Xu hướng phân cụm & lọc đa cộng tuyến mù nhãn:** `Hopkins (m = 150)` đạt **`0,6919 ± 0,0042`** (`base_24`) và **`0,7072 ± 0,0050`** (`filt_035`). Lọc `Cramér's V ≤ 0,35` loại 4 biến dư thừa (`DifficultyWalking`, `DifficultyErrands`, `MentalHealthDays`, `HadArthritis`), còn `20` biến.
- **Ablation trên C6 gốc:** Bỏ khối `Function` làm `ARI_vs_base24` sụt mạnh xuống `0,180` (`Ward`) và `0,405` (`GMM`), chứng tỏ khối hạn chế chức năng chi phối ranh giới cụm gốc khi giữ đủ 24 biến.
- **Đối chứng 3 họ thuật toán sạch trên C6 (`k = 2`, 3 seed `42, 21, 84`, `3k fit / 4k check`) + C4 toàn `train` (`308.077` dòng, 3 seed `21, 42, 84`):**

| Mô hình (`k = 2`) | Họ | `ARI` | `min_share` | `miss_gap` | Tỷ lệ C1 vs C2 | `OR_adj` (Tuổi 13 + Giới) | Thời gian |
|---|---|---:|---:|---:|---:|---:|---:|
| `C6 Ward gốc (base_24)` *(bẫy)* | Phân cấp | `0,517` | `5,05%` | `8,82 pp` | `18,2% vs 6,3%` | `2,95 [2,30; 3,78]` | `0,39s` |
| **`C6 Ward lọc V≤0,35` *(bẫy ô thiếu)*** | Phân cấp | **`1,000`** | `4,73%` | **`32,23 pp`** | `6,9% vs 8,8%` | **`0,94 [0,52; 1,72]` (`p=0,85`)** | `0,35s` |
| `C6 GMM gốc (base_24)` | Phân phối | `0,897` | `23,30%` | `7,84 pp` | `18,6% vs 5,5%` | `3,05 [2,39; 3,88]` | `0,06s` |
| `C6 GMM lọc V≤0,35` | Phân phối | `0,954` | `26,13%` | `6,89 pp` | `19,1% vs 4,8%` | `3,41 [2,68; 4,34]` | `0,06s` |
| **`C6 GMM No_Missing_Level`** | Phân phối | **`0,957`** | `28,88%` | **`0,44 pp`** | `19,8% vs 4,1%` | **`3,81 [2,96; 4,90]`** | `0,05s` |
| `C6 Gower_Classic + PAM` | Medoid | `0,940` | `32,95%` | **`0,22 pp`** | `17,4% vs 4,1%` | `2,42 [1,85; 3,18]` | `0,87s` |
| **`C6 Mixed_Z · Euclidean`** | K-Means | **`0,956`** | `18,58%` | `0,90 pp` | `23,4% vs 5,3%` | **`3,89 [3,03; 4,99]`** | `0,06s` |
| **`C6 Mixed_Z · Cosine`** | K-Means | `0,910` | **`36,00%`** | `0,45 pp` | `17,3% vs 3,5%` | `3,60 [2,75; 4,73]` | `0,06s` |
| `C4 308k · Euclidean` | Full K-Means | `0,996` | `45,37%` | `0,18 pp` | `3,3% vs 13,8%` | `1,58 [1,49; 1,67]` *(thô `0,21`)* | `3,37s` |
| **`C4 308k · Cosine`** | Full K-Means | **`0,999`** | `47,79%` | `0,15 pp` | `3,7% vs 13,9%` | **`1,68 [1,59; 1,77]`** *(thô `0,23`)* | `3,32s` |

  *Ghi chú mẫu số hồi quy OR:* `C6` tính trên `n = 3.923` (`338` ca dương đủ tuổi và giới trong `4.000` dòng check); `C5/C4` tính trên `n = 302.046` (`27.448` ca dương đủ tuổi và giới trong `308.077` dòng train).
- **Nghịch lý Simpson ở C5 (`MBKM`, 5 biến):** `OR` thô **`0,60 [0,58; 0,61]`** đảo chiều hoàn toàn sau khi điều chỉnh `AgeCategory(13) + Sex` thành **`1,67 [1,62; 1,72]`** (riêng trong tầng `65+`, `n = 109.705`: **`OR = 1,35 [1,30; 1,41]`**).
- **Chẩn đoán điểm xa tâm (chỉ gắn cờ, KHÔNG gán lại cứng):** Nhóm xa tâm giàu đa bệnh lý và hạn chế chức năng hơn hẳn lõi cụm:

| Mô hình (tiêu chí gắn cờ) | Số điểm xa | Tỷ lệ | Bệnh nền (xa vs lõi) | Tiền sử (xa vs lõi) | `OR_adj` (Tuổi × Giới + Cụm) |
|---|---:|---:|---:|---:|---:|
| `C6 Ward base_24 (DistZ > 2)` | `51` | `1,28%` | `3,73 vs 1,03` | `37,3% vs 8,3%` | **`3,51 [1,76; 6,98]`** |
| `C6 GMM base_24 (DistZ > 2)` | `116` | `2,90%` | `3,03 vs 1,00` | `23,3% vs 8,2%` | `3,09 [1,86; 5,13]` |
| `C6 GMM NoMissing (DistZ > 2)` | `122` | `3,05%` | `2,92 vs 1,00` | `23,0% vs 8,2%` | **`3,35 [2,02; 5,55]`** |
| `C6 Mixed_Z Euclid (DistZ > 2)` | `146` | `3,65%` | `2,16 vs 1,02` | `19,2% vs 8,3%` | `2,53 [1,58; 4,06]` |
| `C4 Euclid 308k (DistZ > 2)` | `12.021` | `3,90%` | `1,87 vs 1,04` | `16,3% vs 8,7%` | **`2,08 [1,97; 2,19]`** |
| `C4 Euclid 308k (IQR fence)` | `15.341` | `4,98%` | `1,88 vs 1,03` | `17,0% vs 8,6%` | **`2,10 [2,00; 2,21]`** |

- **Đầu ra:** `clustering_c6_comparison.csv`, `clustering_ablation.csv`, `clustering_posthoc_or.csv`, `clustering_outlier_diagnostics.csv`, [`fig03_clustering_profiles_and_or.png`](../outputs/research/refined/fig03_clustering_profiles_and_or.png), [`fig04_outlier_diagnostics.png`](../outputs/research/refined/fig04_outlier_diagnostics.png).

### 4.4. Module 04 — `refined_eval.py` (`89,3s`): Đường học, bẫy rò rỉ `ROS` và `Subgroup SHAP`

- **`Learning Curve` Logistic (`5k → 308.077`, 3-fold CV):**
  - `E2_Logistic` (8 biến): `0,238 @5k → 0,269 @60k → 0,266 @308k` (`gap = 0,0003`).
  - `E3_Logistic` (38 biến): `0,352 @5k → 0,368 @60k → 0,372 @308k` (`gap = 0,0036`) → mốc `60.000` dòng đã đạt **`98,7%` trần thông tin** của toàn `train`.
- **Đối chứng bẫy rò rỉ cân bằng lớp `ROS` (`E3_Logistic`, `60k`, 3-fold):**

| Thiết lập | `n_eval` | Tỷ lệ nền | `OOF AP` | `OOF ROC-AUC` | `Precision@0,5` | `Recall@0,5` |
|---|---:|---:|---:|---:|---:|---:|
| `No_Resampling` (giữ tự nhiên) | `60.000` | `9,03%` | **`0,367`** | `0,847` | `0,535` | `0,134` |
| `ROS_Inside_Fold` (sạch) | `60.000` | `9,03%` | `0,366` | `0,846` | `0,242` | `0,781` |
| `ROS_Before_CV_Leak` *(rò rỉ)* | `109.162` | `50,00%` | **`0,833`** | `0,853` | **`0,765`** | `0,792` |

- **`Subgroup SHAP` (`Sex × Age3`) và giải mã bỏ sót nhóm trẻ `18–44` (`n = 18.179`, `278` ca dương, nền `1,53%`):**
  - Trên `E3_Logistic` (`60k` OOF), `AgeCategory` chi phối `18–44` (`0,989`) và `65+` (`0,802`), nhưng tụt xuống hạng **`#4`** ở `45–64` (`0,199`, sau `GeneralHealth 0,363`, `Sex 0,341`, `ChestScan 0,340`).
  - Ở ngưỡng `F2` nội bộ `train OOF`: `E2_Logistic` đạt `AP 0,051`, `Recall 3,6%`, `Precision 13,7%` (`10 TP / 268 FN`); `E2_RF` đạt `AP 0,062`, `Recall 22,3%`, `Precision 8,5%` (`62 TP / 216 FN`); **`E3_Logistic`** đạt `AP 0,136`, `Recall 21,9%`, **`Precision 21,4%`** (`61 TP / 217 FN`) và **cứu được `53/268 (19,8%)` ca `FN` của `E2_Logistic`** (cũng như `27/216 = 12,5%` ca `FN` của `E2_RF`).
  - Trong `E2_RF` (`TreeExplainer`), `HadDiabetes` gần như là yếu tố duy nhất phân tách `TP` và `FN` ở tuổi `18–44` (`+0,0905` vs `−0,0155`, `Δ = +0,106`); trong `E3_Logistic`, các biến kéo điểm `TP` lên mạnh nhất là `GeneralHealth (Δ = +0,55)`, `HadStroke (+0,28)`, `ChestScan (+0,26)`, `HadKidneyDisease (+0,16)`, `HadDiabetes (+0,13)`, `HadCOPD (+0,13)`, `RemovedTeeth (+0,12)`.

- **Đầu ra:** `learning_curve_logistic.csv`, `ros_leakage_logistic.csv`, `subgroup_metrics_oof.csv`, `subgroup_shap_and_young_fn.csv`, [`fig05_learning_curve_and_ros.png`](../outputs/research/refined/fig05_learning_curve_and_ros.png), [`fig06_subgroup_shap_young_fn.png`](../outputs/research/refined/fig06_subgroup_shap_young_fn.png).

### 4.5. Module 05 — `refined_geo.py`: Phân cấp khái niệm địa lý (`54 bang → 5 vùng`) & Lấy mẫu cụm

- **Giải mã ảo giác `#6 SHAP` của `State` (`train_60k`, 3-fold `StratifiedKFold`):** Khi hoán vị ngẫu nhiên hoàn toàn cột `State` (`E3_ShuffledState`), 54 cột dummy vẫn nhận `mean |SHAP| = 0,1116` (`#7/38`), gần sát `State` thật (`0,1165`, `#6/38`). Khi khái quát hóa theo US Census (`54 bang → 5 vùng`, Ch. 2.4–2.5), số cột OHE giảm `49` cột (`211 → 162`), `Train−CV gap` giảm `24%` (`0,0177 → 0,0134`), `OOF AP` trên `60k` tăng nhẹ (`0,3668 → 0,3681`), và trên `308k` giữ nguyên `AP = 0,3723` (`AUC 0,8498`).
- **Chênh lệch địa lý thật sau chuẩn hóa `26 tầng Tuổi × Giới` (`308k`):** `West (8,01%) < Northeast (8,60%) < Territories (9,30%) ≈ Midwest (9,33%) < South (10,07%)`; cấp bang từ `Virgin Islands (6,25%)` đến `West Virginia (12,96%)`. Sau hiệu chỉnh đa biến lâm sàng (`M3`), `OR` của `South vs West` thu hẹp từ `1,305 → 1,158`, còn `Territories` mất ý nghĩa (`1,257 → 1,038, p = 0,462`).
- **Kiểm định lấy mẫu cụm `Leave-One-Region-Out` (Ch. 2.6, `308k`):** Bốn vùng đất liền giữ độ bền cao (`E3`: `AUC 0,845–0,853`, `AP 0,354–0,390`), nhưng **`Territories` (`n = 6.487`, `2,1%` mẫu)** sụt mạnh `5–6` điểm `AUC` (`E2`: `AUC 0,743 / AP 0,206`; `E3`: `AUC 0,795 / AP 0,290`) — điểm mù mà chia phân tầng ngẫu nhiên che khuất.
- **Đầu ra:** `state_rates_standardized.csv`, `region_rollup_and_or.csv`, `state_ablation_shap.csv`, `geographic_cv_comparison.csv`, [`fig07_state_hierarchy_and_geo_cv.png`](../outputs/research/refined/fig07_state_hierarchy_and_geo_cv.png).

---

## 5. Tại sao các cải tiến này hiệu quả và nên áp dụng cho dự án?

1. **Giải quyết tận gốc "ảo giác chỉ số đẹp" trong học không giám sát:** Trước đây, nếu chọn mô hình chỉ bằng `ARI` hay `silhouette`, nhóm dễ chọn nhầm `Ward lọc V≤0,35` (`ARI = 1,000` nhưng `OR_adj = 0,94`). Việc kết hợp `No_Missing_Level`, lọc `Cramér's V`, đối chứng 3 họ thuật toán và hậu kiểm `OR` biến bước phân cụm từ "chạy cho ra số" thành một quy trình kiểm chứng chặt chẽ, vừa cực nhanh (`0,05–0,06s` trên C6, `3,32s` trên toàn bộ `308.077` dòng C4) vừa đạt ý nghĩa tách biệt cao (`OR_adj = 2,42–3,89`).
2. **Bảo toàn thông tin đa bệnh lý thay vì xóa nhiễu máy móc:** Cách gắn cờ `DistZ > 2` và `IQR fence` (không gán lại cứng) chỉ tốn vài mili-giây nhưng phát hiện đúng một phân khúc có tỷ lệ tiền sử gấp `2–4,5×` phần lõi cụm (`OR_adj = 2,08–3,51`). Đây là tư duy xử lý ngoại lệ mẫu mực trong Khai phá dữ liệu.
3. **Nâng chất lượng phân tích luật kết hợp theo đúng lý thuyết học phần:** Việc ghép `Leverage`/`Excess_Cases` và `Jaccard` bên cạnh `Lift` giúp hội đồng nhìn thấy ngay sự khác biệt giữa quy luật của nhóm hiếm (`+235` ca) và quy luật có tác động quy mô lớn (`+1.230` ca), đồng thời minh chứng việc lọc `δ > 0` loại bỏ gần `60%` luật đôi dư thừa của Apriori.
4. **Củng cố tính trung thực khoa học và bác bỏ các ngộ nhận nhân quả/rò rỉ:** Hai đối chứng `BMI 4 bậc WHO` (`<18,5`: `1,338 → 0,904`) và `Simpson` ở C5/C4 (`0,60 → 1,67`; `0,23 → 1,68`) chứng minh bằng số liệu tại sao không được diễn giải tỷ lệ thô cắt ngang như nhân quả. Đồng thời, `ROS` trước vs trong fold (`AP 0,367 → 0,833`) bảo vệ tuyệt đối quyết định giữ nền tự nhiên `9,03%` của cả nhóm trước các câu hỏi so sánh với bài báo dùng oversampling.
5. **Tối ưu chi phí tính toán mà vẫn đảm bảo độ tin cậy:** `Learning Curve` chứng minh `60.000` dòng đạt `98,7%` trần thông tin của `308.077` dòng và kiểm toán `K-S` xác nhận `SimpleImputer(median)` chỉ lệch `0,00001 AP` so với `Mean` (tránh mất `14,6%` mẫu), giúp cả nhóm tự tin giữ pipeline gọn nhẹ, chạy lại toàn trình chỉ trong 3 phút.
6. **Tăng tính nhân văn và trách nhiệm khi demo sản phẩm:** `Subgroup SHAP` chỉ rõ rủi ro bỏ sót người trẻ `18–44` không mắc đái tháo đường ở form 8 biến (`E2_Logistic Recall = 3,6%`; `E2_RF` gần như chỉ phân tách bằng `HadDiabetes`). Điều này cung cấp khuyến cáo bắt buộc khi trình bày ứng dụng demo: điểm phân loại thấp ở người trẻ không đồng nghĩa với "an toàn".

---

## 6. Trạng thái bàn giao trên Git & hướng dẫn tái tạo

### Trạng thái bàn giao trên nhánh `duc_anh`
- **Đã push ở `ace127e` (26 tệp mới, không gồm `.md`):** `src/research/refined_{all,eda,rules,clusters,eval}.py` và `outputs/research/refined/` (`13` CSV, `6` PNG, `pipeline_manifest.json`, `run.json`).
- **Đã push ở `4e5b9f3`:** `docs/bao-cao-cai-tien-tinh-gon.md`.
- **Cập nhật đợt `1.2.3` (chuẩn bị push sau khi chạy `--geo-only` và `src.publish`):**
  - Mã mới & cập nhật: `src/research/refined_geo.py`, `src/research/refined_all.py`.
  - Đầu ra mới (`outputs/research/refined/`): `state_rates_standardized.csv`, `region_rollup_and_or.csv`, `state_ablation_shap.csv`, `geographic_cv_comparison.csv`, `fig07_state_hierarchy_and_geo_cv.png` (tổng `17` CSV, `7` PNG), cập nhật `pipeline_manifest.json` & `run.json`.
  - Báo cáo cục bộ: `README.md`, `docs/ke-hoach-du-an.md` (`1.2.2–1.2.3`), `docs/bao-cao-cai-tien-tinh-gon.md`, các mục trong `reports/sections/`, `reports/findings.csv` (`F9–F13`), `reports/report.md` và `reports/report.pdf`.
- **Không push:** `duc_anh_git_ignore/` và `temp/`.

### Lệnh tái tạo (từ thư mục gốc repo, Windows PowerShell)

```powershell
$env:PYTHONPATH="."; $env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.venv\Scripts\python.exe -m src.research.refined_all
```

---

## 7. Giới hạn và việc còn lại cho nhóm

- **Giới hạn dữ liệu:** BRFSS 2022 bản Kaggle thiếu trọng số khảo sát, thứ tự thời gian giữa hành vi/bệnh nền và biến cố tim mạch, nên mọi phát hiện chỉ dùng để mô tả mẫu và phân loại tiền sử tự báo cáo. Các phân tích trong `refined_all` chỉ dùng tập `train` đã từng được xem khi EDA, chưa đánh giá trên `test` hoặc nguồn dữ liệu ngoài năm 2022.
- **Việc còn lại (để nhóm phối hợp tích hợp):**
  - Chạy lại `python -m src.research.verify` trên máy có sẵn `outputs/modeling/pipeline.joblib` (bị `.gitignore` nên chưa có sẵn trên máy này; riêng `run.json`, SHA-256 mã/nguồn, `train`-only và 6 ảnh PNG của `outputs/research/refined/` đã đạt kiểm tra).
  - Rà soát và merge phần tài liệu báo cáo (`reports/sections/`, `reports/findings.csv`, `reports/report.md`, `reports/report.pdf`, `README.md`, `docs/ke-hoach-du-an.md`) khi nhóm chốt bản 1.2.2.
  - Khi nhóm mở lại phần trình bày (tạm dừng theo đợt 1.2.1): tích hợp bảng/hình từ `outputs/research/refined/` lên trang **Khám phá mở rộng** của dashboard Streamlit (`app/streamlit_app.py`), cập nhật Slide (`src/deck.py`) và đóng gói ZIP (`src/package.py`).
