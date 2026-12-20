"""Aggregate-only visualization. Keep the original age, dose and severity ordering."""

import textwrap
import numpy as np
import pandas as pd
from src.figures import OUT, canvas, save, blue, teal, orange, ink
from src.common import stamp

R = OUT / "research"
F = R / "charts"
A = OUT / "analysis"
labels = pd.read_csv(A / "variable_index.csv").set_index("variable").label.to_dict()


def read(name):
    return pd.read_csv(R / (name + ".csv"))


def draw_levels():
    levels = pd.read_csv(A / "levels.csv")
    order = {
        "BMI": [3, 0, 1, 2],
        "GeneralHealth": [0, 4, 2, 1, 3],
        "RemovedTeeth": [3, 0, 1, 2],
        "LastCheckupTime": [3, 1, 2, 0],
        "SmokerStatus": [3, 2, 1, 0],
        "ECigaretteUsage": [0, 1, 3, 2],
        "HadDiabetes": [0, 1, 3, 2],
    }
    tr = {
        "Yes": "Có",
        "No": "Không",
        "Excellent": "Xuất sắc",
        "Very good": "Rất tốt",
        "Fair": "Trung bình",
        "Poor": "Kém",
        "Good": "Tốt",
        "Male": "Nam",
        "Female": "Nữ",
        "None of them": "Không mất",
        "1 to 5": "1–5 răng",
        "6 or more, but not all": "Từ 6, chưa mất hết",
        "All": "Toàn bộ",
        "Never smoked": "Chưa từng",
        "Former smoker": "Đã bỏ",
        "Current smoker - now smokes some days": "Đang hút vài ngày",
        "Current smoker - now smokes every day": "Đang hút hàng ngày",
    }
    for k, label in labels.items():
        t = levels[levels.variable == k].copy()
        if k in order:
            t = t.iloc[order[k]]
        if k == "State":
            t = t.sort_values("rate")
        n = t.n.sum()
        fig, axs = canvas(
            label + " · Tỷ lệ tiền sử khác nhau thế nào giữa các nhóm?",
            2,
            h=max(4.1, 2.4 + len(t) * (0.39 if k == "State" else 0.63)),
        )
        fig.set_figwidth(12)
        ax, b = axs
        yy = np.arange(len(t))
        names = [textwrap.fill(tr.get(v, v).replace("Age ", ""), 31) for v in t.level]
        ax.barh(yy, 100 * t.n / n, height=0.48, color=blue)
        for j, r in enumerate(t.itertuples()):
            ax.text(100 * r.n / n + 0.6, j, f"{r.n:,}", va="center", fontsize=9)
        ax.set(
            yticks=yy,
            yticklabels=names,
            xlim=(0, 1.32 * max(t.n / n * 100)),
            xlabel="Tỷ trọng trong số trả lời hợp lệ (%)",
            title="Phân bố và số người",
        )
        ax.tick_params(labelsize=9)
        b.errorbar(
            t.rate * 100,
            yy,
            xerr=[100 * (t.rate - t.low), 100 * (t.high - t.rate)],
            fmt="o",
            color=teal,
            capsize=4,
        )
        ref = 100 * t.positive.sum() / n
        b.axvline(ref, color=orange, ls="--", lw=1.4)
        for j, r in enumerate(t.itertuples()):
            b.text(
                r.high * 100 + max(t.high) * 2,
                j,
                f"{100*r.rate:.2f}%",
                va="center",
                fontsize=9,
            )
        b.set(
            yticks=[],
            xlabel="Tỷ lệ tiền sử (%) và CI Wilson 95%",
            title=f"Đường đứt · mức chung {ref:.2f}%",
            xlim=(0, max(t.high) * 130),
        )
        for a in axs:
            a.set_ylim(len(t) - 0.45, -0.55)
            a.grid(axis="x", alpha=0.13)
        save(
            fig,
            F / (k + ".png"),
            f"Train · n = {n:,} · Thiếu {308077-n:,} · Chênh cao nhất và thấp nhất {100*(t.rate.max()-t.rate.min()):.2f} điểm % · Chưa điều chỉnh tuổi, giới.",
        )


def bar(name, t, title, xlabel, note, fmt=".3f"):
    t = t.sort_values()
    fig, ax = canvas(title, h=max(4.8, 2 + 0.42 * len(t)))
    fig.set_figwidth(12)
    bars = ax.barh(t.index, t.values, color=[orange if x < 0 else teal for x in t])
    ax.bar_label(bars, labels=[format(v, fmt) for v in t], padding=5, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.margins(x=0.17)
    ax.axvline(0, color=ink, lw=0.8)
    save(fig, F / (name + ".png"), note)


def compare():
    m = read("models/metrics").query("fold=='OOF'").set_index("model").AP
    base = m["E3 Đủ 38"]
    bar(
        "features",
        m[m.index.str.match("E[0-9] ")],
        "Tập đặc trưng nào giúp Logistic xếp hạng tốt hơn?",
        "Average Precision ngoài fold",
        "Train · 60.000 dòng · Ba fold · E0 dùng tỷ lệ dương. E6 chọn bằng L1 rồi khớp lại Logistic.",
        ".4f",
    )
    bar(
        "classifiers",
        m[~m.index.str.match("E[0-9]") | (m.index == "E3 Đủ 38")].rename(
            index={"E3 Đủ 38": "Logistic"}
        ),
        "Cùng 38 biến, thuật toán nào đạt AP cao nhất?",
        "Average Precision ngoài fold",
        "Train · 60.000 dòng · Ba fold giống nhau. Chỉ so sánh cấu hình đã chạy, chưa tối ưu riêng từng họ.",
        ".4f",
    )
    t = base - m[m.index.str.startswith("E10")]
    t.index = t.index.str[7:]
    bar(
        "ablation",
        t,
        "Khi bỏ từng nhóm, AP giảm bao nhiêu?",
        "AP đủ 38 trừ AP khi bỏ nhóm",
        "Train · 60.000 dòng · Mức giảm lớn nhất khi bỏ bệnh kèm. Giá trị âm nghĩa là AP tăng khi bỏ nhóm.",
        ".4f",
    )
    t = read("search/missing").set_index("variable").delta.dropna().rename(index=labels)
    bar(
        "missing",
        100 * t,
        "Thiếu câu trả lời có đi cùng tỷ lệ tiền sử khác biệt?",
        "Tỷ lệ nhóm thiếu trừ nhóm có trả lời (điểm %)",
        "Train · 308.077 dòng · Hai trường đủ dữ liệu được bỏ qua. Chênh lệch thô có thể do cách chọn mẫu.",
        ".2f",
    )
    imp = (
        read("models/importance")
        .groupby("variable")[["SHAP", "permutation", "coef_range"]]
        .mean()
    )
    ranks = imp.rank(ascending=False).sort_values("SHAP").head(15)
    fig, ax = canvas("Ba cách đo tầm quan trọng có cùng thứ hạng?", h=7)
    for j, c in enumerate(ranks):
        ax.scatter(
            ranks[c],
            np.arange(15),
            color=[teal, orange, blue][j],
            label=["SHAP", "Hoán vị", "Biên độ hệ số"][j],
            s=60,
            marker=["o", "x", "+"][j],
        )
    ax.set(
        yticks=np.arange(15),
        yticklabels=[labels[k] for k in ranks.index],
        xlabel="Thứ hạng trong 38 biến · 1 là cao nhất",
    )
    ax.invert_yaxis()
    ax.legend()
    ax.grid(alpha=0.15)
    save(
        fig,
        F / "importance.png",
        "Train · 60.000 dòng · Logistic đủ 38 biến. Biên độ hệ số nhạy với mức hiếm.",
    )
    fig, ax = canvas("Phân cụm có ổn định khi lấy lại mẫu?")
    t = read("clusters/summary")
    for k, g in t.groupby("method"):
        ax.plot(g.ARI, g.silhouette, "o", label=k)
        for a in g.itertuples():
            ax.annotate(
                str(a.k),
                (a.ARI, a.silhouette),
                xytext=(5, 2),
                textcoords="offset points",
            )
    ax.set(xlabel="ARI trung bình giữa ba lần lấy mẫu", ylabel="Silhouette trung bình")
    ax.legend()
    save(
        fig,
        F / "clusters.png",
        "Train · 3.000 dòng/lần fit, 4.000 dòng so ARI, 1.500 tính silhouette. Số cạnh điểm là k.",
    )
    t = read("interactions/contrasts").sort_values("interaction")
    fig, ax = canvas("Các cặp có chênh lệch vượt mức cộng đơn giản?", h=10)
    fig.set_figwidth(14)
    for j, r in enumerate(t.itertuples()):
        ax.plot([100 * r.low, 100 * r.high], [j, j], color=blue)
        ax.scatter(100 * r.interaction, j, color=teal if r.q < 0.05 else blue)
    ax.axvline(0, color=orange, ls="--")
    ax.set(
        yticks=range(len(t)),
        yticklabels=t.rule,
        xlabel="R11 − R10 − R01 + R00 (điểm %) · CI 95%",
    )
    ax.tick_params(labelsize=9)
    save(
        fig,
        F / "interactions.png",
        "Train · Phần kiểm tra nội bộ 92.424 dòng, mẫu hợp lệ theo cặp. Xanh lục đánh dấu q < 0,05. Chưa hiệu chỉnh yếu tố nhiễu.",
    )


if __name__ == "__main__":
    F.mkdir(exist_ok=True, parents=True)
    compare()
    draw_levels()
    stamp(
        F,
        "run",
        dict(train=308077),
        design="Aggregate plots. Levels from analysis/levels.csv, contrasts and models from research.",
    )
