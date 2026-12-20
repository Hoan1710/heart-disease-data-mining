"""Interactive drill-down into saved research aggregates. No participant records."""

import pandas as pd
import streamlit as st
from src.common import OUT

R = OUT / "research"


def table(name):
    return pd.read_csv(R / (name + ".csv"))


def show(key):
    st.image(str(R / "charts" / (key + ".png")))


def research():
    st.title("Khám phá 38 thuộc tính")
    st.caption(
        "BRFSS 2022 · Phân tích khám phá trong train. Kết quả chưa tính trọng số khảo sát, không suy ra nguyên nhân hoặc nguy cơ tương lai."
    )
    topic = st.selectbox(
        "Góc nhìn",
        [
            "Phân bố và tỷ lệ",
            "Nhóm đáng chú ý",
            "Tương tác hai yếu tố",
            "Thiếu dữ liệu và trùng thông tin",
            "So sánh mô hình",
            "Đóng góp của từng biến",
            "Phân cụm",
        ],
    )
    if topic == "Phân bố và tỷ lệ":
        idx = (
            pd.read_csv(OUT / "analysis/variable_index.csv").set_index("variable").label
        )
        k = st.selectbox(
            "Thuộc tính", idx.index, format_func=lambda v: idx[v] + " · " + v
        )
        show(k)
        t = pd.read_csv(OUT / "analysis/levels.csv")
        st.dataframe(
            t.loc[t.variable == k, ["level", "n", "positive", "rate", "low", "high"]],
            hide_index=True,
        )
        st.caption(
            "Tỷ lệ và khoảng tin cậy trong bảng dùng thang 0–1. Chiều cao và cân nặng chia theo ngũ phân vị ở trang này. Phần tìm tổ hợp và học máy dùng mốc cố định."
        )
    elif topic == "Nhóm đáng chú ý":
        t = table("search/check")
        st.write(
            "Quét 703 cặp và 8.436 bộ ba trên 215.653 phản hồi. Đối chiếu 40 nhóm trên 92.424 phản hồi khác trong train. Những dòng này từng được dùng trong EDA."
        )
        size = st.radio("Số điều kiện", [2, 3], horizontal=True)
        t = t[t["size"] == size]
        only = st.checkbox("Chỉ xem q < 0,05")
        if only:
            t = t[t.q < 0.05]
        name = st.selectbox("Tổ hợp", t.rule)
        r = t[t.rule == name].iloc[0]
        st.caption(
            f"Giữ các điều kiện còn lại. Nhóm so sánh có câu trả lời hợp lệ khác ở {r.added}."
        )
        a, b, c = st.columns(3)
        a.metric(
            "Đủ điều kiện",
            f"{r.rate:.2%}",
            f"{r.positive:,} / {r.n:,}",
            delta_color="off",
        )
        b.metric(
            "Nhóm so sánh",
            f"{r.other_positive/r.other_n:.2%}",
            f"{r.other_positive:,} / {r.other_n:,}",
            delta_color="off",
        )
        c.metric("Chênh lệch", f"{100*r.delta:+.2f} điểm %")
        st.write(
            f"CI 95% của chênh lệch từ {100*r.delta_low:.2f} đến {100*r.delta_high:.2f} điểm %. Fisher, BH trên 40 phép so sánh, q = {r.q:.3g}."
        )
        if r.common_strata:
            st.write(
                f"Sau chuẩn hóa trên {r.common_strata} tầng tuổi × giới có ít nhất 5 người ở mỗi bên, chênh {100*r.adjusted_delta:+.2f} điểm %. Còn {r.included_A:,} và {r.included_B:,} người."
            )
        else:
            st.info("Không có tầng chung đủ quan sát để chuẩn hóa.")
        st.dataframe(
            t[["rule", "n", "positive", "rate", "delta", "q"]], hide_index=True
        )
        st.download_button(
            "Tải bảng đang lọc",
            t.to_csv(index=False).encode("utf-8-sig"),
            "nhom.csv",
            "text/csv",
        )
    elif topic == "Tương tác hai yếu tố":
        t = table("interactions/contrasts")
        st.write(
            "Tỷ lệ cao khi cùng có hai đặc điểm chưa đủ để kết luận có tương tác. So sánh mức chênh khi có và khi thiếu đặc điểm thứ hai trên thang cộng."
        )
        r = t.loc[t.rule == st.selectbox("Cặp điều kiện", t.rule)].iloc[0]
        st.table(
            pd.DataFrame(
                [
                    {
                        "Điều kiện thỏa": v,
                        "Số ca": int(r["positive_" + k]),
                        "Tổng": int(r["n_" + k]),
                        "Tỷ lệ": f"{r['rate_'+k]:.2%}",
                    }
                    for k, v in zip(
                        ["00", "10", "01", "11"],
                        [
                            "Không điều kiện nào",
                            "Chỉ thứ nhất",
                            "Chỉ thứ hai",
                            "Cả hai",
                        ],
                    )
                ]
            )
        )
        st.write(
            f"R11 − R10 − R01 + R00 = {100*r.interaction:+.2f} điểm % (q = {r.q:.3g})."
        )
        if r.shared:
            st.write(
                f"Sau chuẩn hóa theo {r.strata} trên {r.included:,} dòng còn {100*r.standardized:+.2f} điểm % (q = {r.adj_q:.3g}). Mỗi tầng cần ít nhất 20 dòng ở cả bốn ô. Hai phép tính có thể khác mẫu."
            )
        else:
            st.info("Chưa đủ tầng để chuẩn hóa.")
        show("interactions")
    elif topic == "Thiếu dữ liệu và trùng thông tin":
        show("missing")
        st.dataframe(table("search/missing"), hide_index=True)
        st.subheader("Các biến có liên hệ mạnh với nhau")
        st.caption(
            "Cramér’s V trên phần khám phá trong train. Liên hệ mạnh chưa đủ để loại biến. Mức kỳ vọng thấp có thể làm xấp xỉ χ² kém chính xác."
        )
        st.dataframe(table("search/redundancy"), hide_index=True)
    elif topic == "So sánh mô hình":
        st.subheader("Đối chứng trên 308.077 dòng train")
        st.caption(
            "AP và ROC-AUC ngoài fold. E2 dùng tám biến, E3 dùng 38, E6 chọn bằng L1 trong từng fold. Mode điền mức phổ biến nhất, Missing only chỉ dùng cờ thiếu."
        )
        st.dataframe(table("scale/metrics").query("fold=='OOF'"), hide_index=True)
        st.subheader("Thí nghiệm trên cùng 60.000 dòng train")
        choice = st.radio(
            "Đối chiếu", ["Tập biến", "Thuật toán", "Bỏ từng nhóm"], horizontal=True
        )
        show(
            {
                "Tập biến": "features",
                "Thuật toán": "classifiers",
                "Bỏ từng nhóm": "ablation",
            }[choice]
        )
        t = table("models/metrics")
        st.dataframe(
            t.query("fold=='OOF'").sort_values("AP", ascending=False), hide_index=True
        )
        st.caption(
            "E1–E10 dùng Logistic. E9 thêm bốn tổ hợp. Mô hình 38 biến có thể sử dụng thông tin xuất hiện sau chẩn đoán. Mô hình minh họa tám biến vẫn giữ nguyên."
        )
        m = st.selectbox("Xem cấu hình theo fold", t.model.unique(), index=6)
        st.dataframe(t[t.model == m], hide_index=True)
        for row in table("models/selected").query("model==@m").itertuples():
            st.write(
                f"Fold {row.fold} · {row.count} biến",
                str(row.variables).replace("|", ", ") if row.count else "Điểm hằng",
            )
    elif topic == "Đóng góp của từng biến":
        show("importance")
        st.caption(
            "SHAP tuyến tính theo log-odds, gộp các cột one-hot trước khi lấy trị tuyệt đối. Hoán vị đồng thời các cột của một biến, đo mức giảm AP qua năm lần. Hệ số lấy biên độ lớn nhất trừ nhỏ nhất."
        )
        st.dataframe(
            table("models/importance")
            .groupby("variable")[["SHAP", "permutation", "coef_range"]]
            .mean()
            .sort_values("SHAP", ascending=False)
        )
    else:
        show("clusters")
        st.caption(
            "24 thuộc tính, ba seed. Chỉ xét cấu hình có ARI ≥ 0,5 và cụm nhỏ nhất ≥ 5% ở mọi lần. Chọn silhouette trung bình cao nhất. ARI của Ward khá thấp, cần thận trọng khi đặt tên cụm."
        )
        st.dataframe(table("clusters/summary"), hide_index=True)
        st.write(
            "Hai cụm Ward trên 4.000 dòng đối chiếu, seed 42. Gán bằng tâm gần nhất. Cột missing là tỷ lệ ô thiếu. Các cột bệnh và chức năng là tỷ lệ Yes trong số câu trả lời hợp lệ."
        )
        st.dataframe(table("clusters/profile"), hide_index=True)
