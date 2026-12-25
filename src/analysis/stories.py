"""Question-led charts from saved counts only. No access to individual test records."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from src.common import OUT, stamp, digest

A = OUT / "analysis"
P = A / "stories"
navy = "#112E45"
teal = "#00796F"
rust = "#BD4827"
blue = "#476B9E"
light = "#DAE5EA"
muted = "#476174"
ages = ["18-44", "45-64", "65+"]
source = [A / "age_burden.csv", A / "standardized.csv", OUT / "modeling/errors.csv"]


def num(x):
    return f"{x:,}".replace(",", ".")


def pct(x):
    return f"{x:.2%}".replace(".", ",")


def frame(k, topic, title, sub, foot, note):
    f = plt.figure(figsize=(12, 7), facecolor="white")

    def line(x, y, s, z=12, c=navy, b=False, **kw):
        f.text(x, y, s, fontsize=z, color=c, weight="bold" if b else "normal", **kw)

    line(0.055, 0.93, f"BRFSS 2022    /    {k:02}     •     " + topic, 11, teal, True)
    line(0.053, 0.84, title, 21, navy, True)
    line(0.055, 0.783, sub, 12, muted)
    f.add_artist(
        plt.Line2D([0.055, 0.945], [0.16, 0.16], transform=f.transFigure, color=light)
    )
    line(0.055, 0.103, foot, 12, navy, True)
    line(0.055, 0.05, note, 10, muted)
    return f, line


def save(f, key, df):
    f.savefig(P / (key + ".png"), dpi=165)
    df.to_csv(P / (key + ".csv"), index=False)
    plt.close(f)


def axes(f, rect):
    ax = f.add_axes(rect)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelcolor=muted, pad=8, labelsize=11)
    ax.set_axisbelow(True)
    return ax


def concentration(d):
    t = d[d.age == "18-44"].copy()
    t["share"] = t.positive / t.positive.sum()
    assert t.positive.sum() == 1252 and t.n.sum() == 90488
    f, line = frame(
        1,
        "TỶ LỆ VÀ SỐ CA",
        "Nhóm có tỷ lệ cao nhất có nhiều ca nhất không?",
        "Người 18–44 tuổi   /   90.488 phản hồi đủ thông tin   /   1.252 người tự báo có tiền sử bệnh tim",
        "Nhóm có 0–1 bệnh kèm chiếm 662/1.252 ca (52,9%), dù tỷ lệ trong mỗi nhóm đều dưới 1,5%.",
        "Train  •  Đếm 8 bệnh đi kèm. Hai biểu đồ dùng cùng 5 nhóm người. Số ca là số người tự báo có tiền sử.",
    )
    line(0.055, 0.68, "Số bệnh kèm", 11, muted, True)
    line(0.21, 0.68, "Tỷ lệ trong từng nhóm", 13, teal, True)
    line(0.61, 0.68, "Số người có tiền sử", 13, rust, True)
    for j, (left, v, c) in enumerate([(0.21, t.rate, teal), (0.61, t.positive, rust)]):
        ax = axes(f, [left, 0.22, 0.33, 0.42])
        ax.axis("off")
        ax.set(xlim=(0, 1.32 * max(v)), ylim=(4.5, -0.5))
        for i, val in enumerate(v):
            best = val == max(v)
            ax.barh(
                i,
                val,
                height=0.46,
                color=c if best else ("#92C9BD" if j == 0 else "#F1B8A4"),
            )
            ax.text(
                val + max(v) * 0.035,
                i,
                pct(val) if j == 0 else num(val),
                va="center",
                color=c if best else navy,
                fontsize=12,
                weight="bold",
            )
            if j == 0:
                ax.text(
                    -0.46 * max(v),
                    i,
                    str(i) if i < 4 else "4+",
                    va="center",
                    weight="bold",
                    fontsize=13,
                    color=navy,
                )
                ax.text(
                    -0.33 * max(v),
                    i,
                    "n = " + num(t.iloc[i].n),
                    va="center",
                    fontsize=10,
                    color=muted,
                )
    save(f, "counts", t)


def burden(d):
    f, line = frame(
        2,
        "TUỔI VÀ BỆNH ĐI KÈM",
        "Khi nào hai nhóm tuổi có tỷ lệ gần bằng nhau?",
        "Tỷ lệ tự báo tiền sử bệnh tim trong từng nhóm tuổi, theo số bệnh kèm được ghi nhận.",
        "18–44 tuổi, từ 4 bệnh kèm trở lên đạt 18,95% (169/892). Nhóm 65+ có 2 bệnh kèm cũng đạt 18,95%.",
        "Train  •  293.721 người đủ tuổi và 8 mục bệnh. Các đoạn đứng là khoảng tin cậy Wilson 95%. Tỷ lệ chưa hiệu chỉnh.",
    )
    ax = axes(f, [0.11, 0.274, 0.83, 0.423])
    ax.set(
        xlim=(-0.17, 5.4),
        ylim=(-0.01, 0.45),
        yticks=np.arange(0, 0.41, 0.10),
        xticks=range(5),
        xticklabels=["0", "1", "2", "3", "4+"],
    )
    ax.set_xlabel("Số bệnh đi kèm", fontsize=11, color=muted, labelpad=6)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=light)
    ax.plot([2, 4], [0.18950, 0.18950], ls=":", lw=2, color=muted)
    for k, c in zip(ages, [rust, blue, teal]):
        t = d[d.age == k]
        v = t.rate.to_numpy()
        ax.errorbar(
            range(5),
            v,
            yerr=[v - t.low, t.high - v],
            color=c,
            lw=2.8,
            elinewidth=1.6,
            capsize=4,
            marker="o",
            ms=7,
        )
        ax.text(
            4.15,
            v[-1],
            k.replace("-", "–") + "   " + pct(v[-1]),
            color=c,
            va="center",
            weight="bold",
            fontsize=12,
        )
        if k == "65+":
            ax.text(
                2, 0.223, pct(v[2]), ha="center", weight="bold", fontsize=11, color=teal
            )
            ax.text(0.04, 0.115, pct(v[0]), fontsize=10, color=teal)
    save(f, "burden", d)


def reversal():
    d = pd.read_csv(source[1])
    t = d[(d.variable == "bodymind") & d.level.isin(["0 / 0", "0 / 14-30"])].copy()
    assert len(t) == 2 and t.n.sum() == 142228
    f, line = frame(
        3,
        "SO SÁNH TRƯỚC VÀ SAU CHUẨN HÓA",
        "Xét cùng tuổi và giới, nhóm nào có tỷ lệ cao hơn?",
        "Xét người có 0 ngày thể chất kém trong 30 ngày qua, phân nhóm theo số ngày tinh thần kém.",
        "Chênh lệch giữa nhóm 14–30 ngày và nhóm 0 ngày đổi từ −1,89 sang +2,73 điểm phần trăm.",
        "Train  •  Chuẩn hóa theo 26 tầng tuổi × giới của 290.936 người đủ dữ liệu. Hai cột là hai cách tính cùng một mẫu.",
    )
    ax = axes(f, [0.045, 0.278, 0.9, 0.415])
    ax.set(xlim=(-0.83, 1.83), ylim=(0.043, 0.099))
    ax.axis("off")
    for x in [0, 1]:
        ax.axvline(x, color=light, lw=2)
    for r, c, name in zip(t.itertuples(), [blue, rust], ["0 ngày", "14–30 ngày"]):
        ax.plot([0, 1], [r.rate, r.standardized], lw=4, color=c, marker="o", ms=11)
        ax.text(
            -0.07,
            r.rate,
            pct(r.rate),
            ha="right",
            va="center",
            fontsize=15,
            weight="bold",
            color=c,
        )
        ax.text(-0.76, r.rate, name, fontsize=14, weight="bold", va="center", color=c)
        ax.text(
            -0.76,
            r.rate - 0.005,
            num(r.positive) + " / " + num(r.n),
            fontsize=11,
            va="center",
            color=muted,
        )
        ax.text(
            1.07,
            r.standardized,
            pct(r.standardized) + "   ·   " + name,
            fontsize=14,
            weight="bold",
            va="center",
            color=c,
        )
    for x, s in [(0, "Tỷ lệ quan sát"), (1, "Cùng cơ cấu tuổi và giới")]:
        ax.text(x, 0.037, s, ha="center", fontsize=13, weight="bold", color=navy)
    save(f, "reversal", t)


def errors():
    d = pd.read_csv(source[2])
    t = d[d.variable == "age"].set_index("level").loc[ages].reset_index()
    assert (
        (t["split"] == "test").all()
        and (t.TP + t.FN == t.positive).all()
        and (t.FP + t.TN + t.positive == t.n).all()
    )
    t["miss_rate"] = t.FN / t.positive
    t["false_alarm"] = t.FP / (t.FP + t.TN)
    f, line = frame(
        4,
        "SAI SỐ MÔ HÌNH",
        "Cùng một ngưỡng, mô hình sai ở đâu?",
        "Random Forest 8 biến   /   Nhận diện tiền sử tự báo cáo   /   Ngưỡng đã khóa 0,0895.",
        "Ở tuổi 18–44, mô hình bỏ sót 239/292 ca. Ở tuổi 65+, mô hình báo nhầm gần 3/4 người không có tiền sử.",
        "Test  •  64.667 người có tuổi, loại 1.350 người thiếu tuổi. Tính từ bảng kết quả đã lưu. Mỗi phía dùng một mẫu số riêng.",
    )
    ax = axes(f, [0.055, 0.226, 0.89, 0.41])
    ax.set(xlim=(-1.18, 1.18), ylim=(2.5, -0.5))
    ax.axis("off")
    for x, s, c in [
        (-0.6, "Bỏ sót trong số người có tiền sử", rust),
        (0.6, "Báo nhầm trong số người không có tiền sử", teal),
    ]:
        ax.text(x, -0.72, s, ha="center", fontsize=12, weight="bold", color=c)
    for i, r in enumerate(t.itertuples()):
        ax.text(
            0,
            i,
            r.level.replace("-", "–"),
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color=navy,
        )
        for side, v, ca, n, c in [
            (-1, r.miss_rate, r.FN, r.positive, rust),
            (1, r.false_alarm, r.FP, r.n - r.positive, teal),
        ]:
            ax.barh(i, side, left=0.12 * side, height=0.36, color="#EFF3F5")
            ax.barh(i, v * side, left=0.12 * side, height=0.36, color=c)
            ax.text(
                side * 0.62,
                i + 0.37,
                pct(v) + "    ·    " + num(ca) + " / " + num(n),
                ha="center",
                va="center",
                fontsize=11,
                color=c,
                weight="bold",
            )
    save(f, "errors", t)


def main():
    P.mkdir(exist_ok=True)
    d = pd.read_csv(source[0]).sort_values(["age", "burden"])
    assert d.n.sum() == 293721 and np.allclose(d.rate, d.positive / d.n)
    concentration(d)
    burden(d)
    reversal()
    errors()
    stamp(
        P,
        "run",
        dict(train=308077, test_aggregates_only=66017),
        inputs={p.name: digest(p) for p in source},
        design="Saved group counts only. No model or split changes.",
    )


if __name__ == "__main__":
    main()
