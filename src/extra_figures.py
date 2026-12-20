"""Supplementary figures sourced solely from saved aggregates."""

import pandas as pd
import numpy as np
from src.figures import A, C, MODEL, canvas, save, teal, orange, blue, ink


def main():
    fig, ax = canvas("Vận động đi kèm mức chênh bao nhiêu theo tuổi?")
    d = pd.read_csv(A / "activity.csv").drop_duplicates("AgeCategory")
    x = np.arange(len(d))
    ax.axhline(0, color=blue, ls="--")
    ax.fill_between(x, d.diff_low * 100, d.diff_high * 100, color=teal, alpha=0.15)
    ax.plot(x, d["diff"] * 100, "o-", color=teal)
    ax.set(
        xticks=x,
        xticklabels=d.AgeCategory.str[4:6],
        ylabel="Có trừ không vận động (điểm %)",
        xlabel="Tuổi đầu khoảng (nhóm cuối từ 80 tuổi)",
    )
    save(
        fig,
        A / "activity.png",
        "Train · 301.412 dòng. Khoảng 95% ở nhóm trẻ nhất chứa 0. Chi tiết n trong activity.csv.",
    )
    fig, ax = canvas("Điều kiện thứ hai có bổ sung thông tin trên validation?")
    rules = pd.read_csv(C / "rules.csv")
    rows = rules[rules.split == "validation"].iloc[:5]
    y = np.arange(5)
    ax.hlines(y, rows.baseline * 100, rows.confidence * 100, lw=3, color="#aaccc7")
    ax.scatter(rows.baseline * 100, y, c=blue, label="Điều kiện đơn mạnh hơn", s=58)
    ax.scatter(rows.confidence * 100, y, c=orange, label="Cả hai điều kiện", s=58)
    ax.set(
        yticks=y,
        yticklabels=[
            "Không vận động + đã bỏ hút",
            "65+ và đái tháo đường",
            "65+ và không vận động",
            "Đái tháo đường + đã bỏ hút",
            "65+ và đã bỏ hút",
        ],
        xlabel="Tỷ lệ tiền sử (%)",
        ylim=(-0.5, 5.3),
    )
    ax.legend(ncol=2, loc="upper right", frameon=False)
    save(
        fig,
        C / "rules.png",
        "Validation · 66.017 dòng. Mức tăng từ 4,15 đến 5,81 điểm %. Mẫu số từng luật trong rules.csv.",
    )
    fig, ax = canvas("Chia mẫu theo nhãn và theo độ đầy đủ khác nhau thế nào?", h=4)
    ax.axis("off")
    for x, y, t, col in [
        (0.5, 0.9, "445.132 phản hồi", ink),
        (0.22, 0.59, "440.111 có nhãn", teal),
        (0.77, 0.59, "5.021 chưa rõ nhãn", orange),
        (0.08, 0.29, "Train · 308.077", teal),
        (0.31, 0.29, "Validation · 66.017", teal),
        (0.56, 0.29, "Test · 66.017", teal),
    ]:
        ax.text(
            x,
            y,
            t,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            bbox=dict(facecolor=col, edgecolor="none", boxstyle="round,pad=.6"),
        )
    for p, q in [((0.5, 0.9), (0.22, 0.59)), ((0.5, 0.9), (0.77, 0.59))] + [
        ((0.22, 0.59), (x, 0.29)) for x in [0.08, 0.31, 0.56]
    ]:
        ax.plot([p[0], q[0]], [p[1], q[1]], c=blue, zorder=0)
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.1, 1.1))
    ax.text(
        0.5,
        0.01,
        "Theo độ đầy đủ    •    246.022 đủ 40 trường    +    199.110 thiếu ít nhất một trường",
        ha="center",
        color=ink,
    )
    save(
        fig,
        A / "flow.png",
        "Nguồn BRFSS 2022 · Bản đủ 40 trường là một phần của cùng nguồn, không được cộng thêm.",
    )
    fig, ax = canvas("Ngưỡng chung bỏ sót ca dương ở đâu?", h=4.2)
    d = pd.read_csv(MODEL / "errors.csv")
    d = d[d.variable == "age"].set_index("level").loc[["18-44", "45-64", "65+", "Missing"]]
    ax.barh(range(4), d.recall * 100, color=teal)
    ax.barh(range(4), (1 - d.recall) * 100, left=d.recall * 100, color="#e1ecef")
    for i, r in enumerate(d.itertuples()):
        ax.text(2, i, f"{r.recall:.1%}", color="white", weight="bold", va="center")
        ax.text(102, i, f"{r.TP:,} / {r.positive:,}", va="center")
    ax.set(
        yticks=range(4),
        yticklabels=["18–44", "45–64", "65+", "Thiếu tuổi"],
        xlim=(0, 125),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Tỷ lệ nhận diện trong số ca dương (%)",
    )
    ax.invert_yaxis()
    save(
        fig, MODEL / "recall.png", "Test · 5.962 ca dương. Ở nhóm trẻ nhất có 239/292 ca bị bỏ sót."
    )


if __name__ == "__main__":
    main()
