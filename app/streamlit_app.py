"""Local dashboard. All inputs except the transient form are saved aggregates."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, OUT, MODEL, CONTRACT, FEATURES, NUM, locked, digest
from src.decision import classify
from app.research import research

st.set_page_config(page_title="BRFSS · 2022", layout="wide")
st.markdown(
    """<style>.block-container{max-width:1150px;padding-top:3rem}
[data-testid="stMetric"]{background:#12665c12;padding:15px;border-radius:14px}
h1,h2,h3{letter-spacing:-.025em}</style>""",
    unsafe_allow_html=True,
)
st.sidebar.markdown("### BRFSS  /  2022")
page = st.sidebar.radio(
    "Nội dung", ["Khảo sát", "Luật và hồ sơ", "Minh họa mô hình", "Khám phá mở rộng"]
)
st.sidebar.caption("Khai phá và phân tích dữ liệu · UET")
st.sidebar.info(
    "Điểm phân loại tiền sử tự báo cáo. Không dùng cho chẩn đoán hoặc dự báo bệnh tương lai."
)
labels = dict(
    zip(
        FEATURES,
        [
            "Nhóm tuổi",
            "Giới tính",
            "BMI (kg/m²)",
            "Hút thuốc",
            "Có vận động",
            "Giờ ngủ mỗi ngày",
            "Đái tháo đường",
            "Có uống rượu bia",
        ],
    )
)
vi = {
    "Excellent": "Xuất sắc",
    "Very good": "Rất tốt",
    "Good": "Tốt",
    "Fair": "Trung bình",
    "Poor": "Kém",
    "All": "Toàn bộ",
    "None of them": "Không mất răng",
    "6 or more, but not all": "Từ 6 răng, còn răng",
    "Yes": "Có",
    "No": "Không",
    "Male": "Nam",
    "Female": "Nữ",
    "Never smoked": "Chưa từng hút",
    "Former smoker": "Đã bỏ",
    "Current smoker - now smokes every day": "Hút hằng ngày",
    "Current smoker - now smokes some days": "Hút một số ngày",
    "Yes, but only during pregnancy (female)": "Chỉ trong thai kỳ",
    "No, pre-diabetes or borderline diabetes": "Tiền đái tháo đường",
    "Current": "Đang hút",
}


def translate(x):
    return vi.get(
        x, str(x).replace("Age ", "").replace(" to ", "–").replace(" or older", "+")
    )


def condition(x):
    return " + ".join(
        labels.get(k, "Tuổi") + " · " + translate(v)
        for k, v in (s.split("=", 1) for s in x.split(" & "))
    )


def metrics(items):
    for col, (title, value) in zip(st.columns(len(items)), items):
        col.metric(title, value)


def survey():
    st.title("Yếu tố nào liên hệ với tiền sử bệnh tim?")
    metrics(
        [
            ("Phản hồi", "445.132"),
            ("Có nhãn", "440.111"),
            ("Có tiền sử", "39.751"),
            ("Tỷ lệ trong mẫu có nhãn", "9,03%"),
        ]
    )
    st.caption(
        "Loại 5.021 phản hồi chưa rõ nhãn. Phân tích bên dưới dùng 308.077 phản hồi train và loại thiếu riêng cho từng câu hỏi."
    )
    folder = OUT / "analysis"
    gallery = {
        "Tỷ lệ cao nhất hay nhiều ca nhất?": (
            "stories/counts",
            "Đọc ngang từng dòng. Với 4 bệnh kèm trở lên, 169 trong 892 người báo tiền sử. Với 1 bệnh kèm, chỉ 1,31% báo tiền sử nhưng nhóm này có tới 25.662 người, nên số ca gần gấp đôi.",
        ),
        "Tuổi và số bệnh đi kèm": (
            "stories/burden",
            "Tám mục gồm đột quỵ, COPD, hen, bệnh thận, viêm khớp, rối loạn trầm cảm, đái tháo đường và ung thư da. Chỉ đếm câu trả lời Có. Tỷ lệ làm tròn giống nhau chưa đủ để khẳng định hai nhóm tương đương.",
        ),
        "Khi chênh lệch đổi chiều": (
            "stories/reversal",
            "Mỗi đường nối hai cách tính tỷ lệ của cùng một nhóm. Bên phải, cả hai nhóm được đưa về cùng cơ cấu tuổi và giới. Hai đường giao nhau cho thấy thứ tự đảo chiều, không thể suy ra diễn biến theo thời gian.",
        ),
        "Tổng quan 38 biến": (
            "top10",
            "Cramér’s V đo liên hệ thô. Tuổi và tự đánh giá sức khỏe gần ngang nhau. Bảng chi tiết phía dưới cho phép chọn cả 38 biến.",
        ),
        "Tuổi và giới": (
            "agesex",
            "Tỷ lệ nam và nữ chênh 12,08 điểm phần trăm ở nhóm từ 80 tuổi.",
        ),
        "Tự đánh giá sức khỏe": (
            "health",
            "Ở độ tuổi 45–64, từ 1,82% ở mức xuất sắc đến 28,78% ở mức kém.",
        ),
        "Bệnh đi kèm": (
            "burden",
            "Có 169/892 người 18–44 tuổi báo từ bốn bệnh khác có tiền sử. Nếu giới hạn ở người không từng đột quỵ và không bệnh thận, tỷ lệ còn 56/502.",
        ),
        "So sánh từng bệnh": (
            "conditions",
            "Mỗi cặp dùng cơ cấu tuổi × giới của người trả lời đủ thông tin cho cặp đó.",
        ),
        "Mất răng": (
            "teeth",
            "Trên cùng 272.386 dòng, OR mất toàn bộ so với không mất giảm từ 6,51 còn 2,39 sau hiệu chỉnh tuổi, giới, hút thuốc và đái tháo đường.",
        ),
        "Khả năng sinh hoạt": (
            "limits",
            "Đếm sáu hạn chế về nghe, nhìn, đi lại, tập trung, mặc đồ hoặc tắm và làm việc bên ngoài.",
        ),
        "Đi lại và vận động": (
            "walking",
            "Trong mỗi nhóm tuổi, tình trạng rất khó đi lại vẫn phân biệt tỷ lệ ở cả hai mức vận động.",
        ),
        "Sức khỏe thể chất và tinh thần": (
            "mind",
            "Đọc theo hàng ngang, so sánh hai đầu mỗi hàng trước và sau khi đưa về cùng phân bố tuổi và giới.",
        ),
        "BMI và đái tháo đường": (
            "bmi_diabetes",
            "Giới hạn ở BMI từ 18,5 và hai mức Có, Không của đái tháo đường.",
        ),
        "Giờ ngủ": (
            "sleep",
            "Trung bình xấp xỉ 7 giờ ở cả hai nhóm nhưng tỷ lệ tiền sử cao hơn ở hai đuôi.",
        ),
        "Bổ sung thông tin cho mô hình": (
            "blocks",
            "Đối chứng khám phá trên train. Không so trực tiếp AP ngoài fold với AP test của mô hình chính.",
        ),
    }
    chosen = st.selectbox("Chủ đề phân tích", list(gallery))
    key, note = gallery[chosen]
    st.image(str(folder / (key + ".png")))
    st.info(note)
    sources = {
        **{key: key for key, _ in gallery.values() if key.startswith("stories/")},
        "burden": "burden_checks",
        "health": "age_GeneralHealth",
        "agesex": "AgeCategory_Sex",
        "conditions": "standardized",
        "teeth": "age_RemovedTeeth",
        "limits": "age_limits",
        "walking": "age_DifficultyWalking_PhysicalActivities",
        "mind": "standardized",
        "bmi_diabetes": "age_body_HadDiabetes",
        "blocks": "blocks",
        "top10": "variable_index",
        "sleep": "levels",
    }
    with st.expander("Xem số liệu của biểu đồ"):
        detail = pd.read_csv(folder / (sources[key] + ".csv"))
        if key == "mind":
            detail = detail[detail.variable == "bodymind"]
        if key == "sleep":
            detail = detail[detail.variable == "SleepHours"]
        st.dataframe(detail, hide_index=True)
        st.caption(
            "Tỷ lệ trong bảng ở thang 0–1. Mức 4 trong hai bảng đếm gồm từ bốn mục trở lên."
        )
    st.subheader("Tra cứu từng thuộc tính")
    index = pd.read_csv(folder / "variable_index.csv").set_index("variable")
    options = index.label.to_dict()
    field = st.selectbox("Thuộc tính", list(options), format_func=options.get)
    item = index.loc[field]
    metrics(
        [
            ("Có thông tin", f"{int(item.n):,}"),
            ("Thiếu", f"{int(item.missing):,}"),
            ("Cramér’s V", f"{item.V:.3f}"),
        ]
    )
    levels = pd.read_csv(folder / "levels.csv")
    tab = levels[levels.variable == field].copy()
    if field == "GeneralHealth":
        tab = (
            tab.set_index("level")
            .loc[["Excellent", "Very good", "Good", "Fair", "Poor"]]
            .reset_index()
        )
    tab["level"] = tab.level.map(translate)
    st.dataframe(
        tab[["level", "n", "positive", "rate", "low", "high"]]
        .rename(
            columns={
                "level": "Mức",
                "n": "Mẫu số",
                "positive": "Số dương",
                "rate": "Tỷ lệ",
                "low": "CI dưới",
                "high": "CI trên",
            }
        )
        .style.format({k: "{:.2%}" for k in ["Tỷ lệ", "CI dưới", "CI trên"]}),
        hide_index=True,
    )
    st.caption(
        "Khoảng Wilson 95%. Mỗi bảng có mẫu số riêng. Dữ liệu cắt ngang không cho biết nguyên nhân."
    )
    with st.expander("Ví dụ bổ sung về chuẩn hóa · tình trạng hút thuốc"):
        smoking_example(folder)


def smoking_example(folder):
    r = pd.read_csv(folder / "smoking.csv")
    r = r[r["sample"] == "available"].set_index("group").rename(index=translate)
    st.subheader("Đang hút và đã bỏ thuốc")
    mode = st.radio(
        "So sánh", ["Tỷ lệ thô", "Cùng cơ cấu tuổi và giới"], horizontal=True
    )
    key = "rate" if mode == "Tỷ lệ thô" else "standardized"
    st.bar_chart(
        (100 * r[key]).rename("Tỷ lệ (%)"), horizontal=True, color="#118579", height=205
    )
    st.caption(
        "279.045 phản hồi đủ tuổi, giới và tình trạng hút. Khi chuẩn hóa, chênh lệch đang hút trừ đã bỏ đổi từ −1,98 sang +2,47 điểm phần trăm."
    )
    st.dataframe(
        r[["positive", "n", "rate", "standardized"]]
        .rename(
            columns={
                "positive": "Số dương",
                "n": "Tổng",
                "rate": "Thô",
                "standardized": "Chuẩn hóa",
            }
        )
        .style.format({"Thô": "{:.2%}", "Chuẩn hóa": "{:.2%}"})
    )
    st.subheader("Xem từng nhóm tuổi và mức hút")
    a = pd.read_csv(folder / "age_smoking.csv")
    for name in ["AgeCategory", "SmokerStatus"]:
        levels = CONTRACT["columns"][name]["observed_categories"]
        chosen = st.multiselect(
            labels[name], levels, default=levels, format_func=translate
        )
        a = a[a[name].isin(chosen)]
    if a.empty:
        st.info("Không có quan sát")
        return
    st.write(
        f"{a.positive.sum():,} / {a.n.sum():,} phản hồi có tiền sử · {a.positive.sum()/a.n.sum():.2%}"
    )
    st.caption(
        "Bảng chi tiết dùng phản hồi có tuổi và tình trạng hút. Không yêu cầu giới tính."
    )
    a["AgeCategory"] = a.AgeCategory.map(translate)
    a["SmokerStatus"] = a.SmokerStatus.map(translate)
    st.dataframe(
        a.iloc[:, :7]
        .rename(
            columns=dict(
                labels,
                n="Tổng",
                positive="Số dương",
                rate="Tỷ lệ",
                low="CI dưới",
                high="CI trên",
            )
        )
        .style.format({k: "{:.2%}" for k in ["Tỷ lệ", "CI dưới", "CI trên"]}),
        hide_index=True,
    )


def mining():
    st.title("Tổ hợp nào cung cấp thêm thông tin?")
    folder = OUT / "mining"
    a = pd.read_csv(folder / "rules.csv")
    s = st.selectbox(
        "Điều kiện của luật", list(a.antecedent.unique()), format_func=condition
    )
    for row in a[a.antecedent == s].itertuples():
        st.markdown("#### " + row.split.capitalize())
        metrics(
            [
                ("Số dương / thỏa luật", f"{row.n_AY:,} / {row.n_A:,}"),
                ("Support", f"{row.support:.2%}"),
                ("Confidence", f"{row.confidence:.2%}"),
                ("Lift", f"{row.lift:.2f}×"),
            ]
        )
        st.caption(
            f"CI 95% của confidence từ {row.low:.2%} đến {row.high:.2%} · Toàn tập {row.n_Y:,} / {row.N:,} dương."
            + (
                f" So với điều kiện đơn mạnh nhất, chênh {row.delta*100:+.2f} điểm %."
                if pd.notna(row.delta)
                else " Đây là luật đơn."
            )
        )
    st.info(
        "Lift so tỷ lệ trong nhóm với toàn tập. Hãy xem cả số ca và khoảng tin cậy khi nhóm nhỏ."
    )
    st.subheader("Hai nhóm hồ sơ từ MiniBatchKMeans")
    c = pd.read_csv(folder / "clusters.csv")
    cid = st.selectbox("Cụm", list(c.cluster_id.unique()))
    for row in c[c.cluster_id == cid].itertuples():
        st.write(
            f"**{row.split.capitalize()}** · {row.description} · BMI trung vị {row.BMI} · ngủ {row.hours:g} giờ"
        )
        st.write(
            f'{row.positive:,}/{row.n:,} có tiền sử ({row.rate:.2%}) so với {a.loc[a.split==row.split,"n_Y"].iloc[0]/a.loc[a.split==row.split,"N"].iloc[0]:.2%} toàn tập.'
        )
    st.image(str(folder / "clusters.png"))
    st.caption(
        "Đã chọn cụm trước khi đối chiếu nhãn. Silhouette trung bình 0,197 cho thấy hai cụm còn chồng lấn."
    )
    with st.expander("So sánh cụm theo tuổi trên validation"):
        by_age = pd.read_csv(folder / "cluster_age.csv")
        sub = by_age[by_age.split.eq("validation")].copy()
        sub["band"] = sub.band.fillna("Thiếu tuổi")
        st.dataframe(
            sub[["cluster_id", "band", "n", "positive", "rate"]]
            .rename(
                columns={
                    "cluster_id": "Cụm",
                    "band": "Tuổi",
                    "n": "Số phản hồi",
                    "positive": "Số dương",
                    "rate": "Tỷ lệ",
                }
            )
            .style.format({"Tỷ lệ": "{:.2%}"}),
            hide_index=True,
        )
        st.caption("Ở nhóm 65+, cụm 1 có tỷ lệ cao hơn cụm 2 dù tỷ lệ chung thấp hơn.")


@st.cache_resource
def get_model(model_hash, meta_hash):
    return locked()


def predict():
    st.title("Minh họa phân loại tiền sử")
    pipe, m = get_model(
        digest(MODEL / "pipeline.joblib"), digest(MODEL / "model_meta.json")
    )
    result = json.loads((MODEL / "evaluation.json").read_text("utf8"))
    examples = json.loads((OUT / "explain/examples.json").read_text("utf8"))
    if any(e["model_hash"] != m["hash"] for e in [result, *examples]):
        raise ValueError("Phiên bản mô hình và kết quả khác nhau")
    z = result["metrics"]
    metrics(
        [
            ("AP · test", f"{z['AP']:.3f}"),
            ("Precision", f"{z['precision']:.2%}"),
            ("Recall", f"{z['recall']:.2%}"),
            ("Dương sai", f"{z['FP']:,}"),
        ]
    )
    with st.expander("Nhóm nào dễ bị bỏ sót?"):
        st.image(str(OUT / "analysis/stories/errors.png"))
        st.caption(
            "Ngưỡng chung nhận diện 53/292 ca dương ở nhóm 18–44. Không dùng kết quả âm để loại trừ bệnh."
        )
    st.caption(
        "Chỉ dùng dữ liệu minh họa. Khi thay đổi thông tin, bấm lại nút tính. Không lưu lịch sử nhập."
    )
    use = st.checkbox("Điền hồ sơ mẫu", value=True)
    inp = {}
    cols = st.columns(2)
    for i, k in enumerate(FEATURES):
        col = cols[i % 2]
        value = m["example"][k] if use else None
        if k in NUM:
            inp[k] = col.number_input(
                labels[k],
                value=value,
                key=k + str(use),
                step=1.0 if k == "SleepHours" else 0.1,
            )
        else:
            opts = m["schema"][k]["observed_categories"]
            inp[k] = col.selectbox(
                labels[k],
                opts,
                index=opts.index(value) if use else None,
                format_func=translate,
                placeholder="Chưa biết",
                key=k + str(use),
            )
    if st.button("Tính điểm", type="primary"):
        b, h = inp["BMI"], inp["SleepHours"]
        if all(v is None for v in inp.values()):
            st.warning("Hãy nhập ít nhất một trường hoặc dùng hồ sơ mẫu.")
        elif b is not None and (not np.isfinite(b) or b <= 0):
            st.error("BMI phải là số hữu hạn lớn hơn 0.")
        elif h is not None and (not 1 <= h <= 24 or not float(h).is_integer()):
            st.error("Giờ ngủ phải là số nguyên từ 1 đến 24.")
        else:
            frame = pd.DataFrame(
                [{k: np.nan if v is None else v for k, v in inp.items()}]
            )
            p = pipe.predict_proba(frame)[0, 1]
            metrics(
                [
                    ("Điểm lớp 1", f"{p:.6f}"),
                    ("Ngưỡng", f"{m['threshold']:.6f}"),
                    (
                        "Nhãn mô hình",
                        (
                            "Có tiền sử"
                            if classify(p, m["threshold"])
                            else "Không có tiền sử"
                        ),
                    ),
                ]
            )
            st.caption(
                "Điểm chưa hiệu chỉnh xác suất. Số thiếu dùng trung vị train, danh mục thiếu có mức riêng."
            )
    st.subheader("SHAP · Hồ sơ ví dụ tính sẵn")
    st.caption(
        "Các ví dụ sau độc lập với thông tin vừa nhập. Giá trị dương làm tăng điểm so với nền."
    )
    st.image(str(OUT / "explain/global.png"))
    ex = examples[
        st.radio(
            "Ví dụ",
            [0, 1],
            format_func=lambda i: ["Dưới ngưỡng", "Trên ngưỡng"][i],
            horizontal=True,
        )
    ]
    st.write(
        f"Nền {ex['base']:.5f} + tổng đóng góp {sum(ex['values'].values()):+.5f} = {ex['total']:.5f} ({ex['unit']})"
    )
    st.table(
        pd.DataFrame(
            [
                {
                    "Biến": labels[k],
                    "Giá trị": translate(v),
                    "SHAP": f"{ex['values'][k]:+.5f}",
                }
                for k, v in ex["features"].items()
            ]
        )
    )


try:
    {
        "Khảo sát": survey,
        "Luật và hồ sơ": mining,
        "Minh họa mô hình": predict,
        "Khám phá mở rộng": research,
    }[page]()
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(f"Kiểm tra dữ liệu và phiên bản trước khi sử dụng · {exc}")
