"""Regenerate presentation graphics using aggregates and train only."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common import OUT, MODEL, load, Y

A = OUT / "analysis"
C = OUT / "mining"
E = OUT / "explain"
ink = "#132F48"
teal = "#00796F"
orange = "#BF501B"
blue = "#5077A8"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#C9D9DF",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
    }
)


def canvas(title, n=1, h=4.7):
    fig, ax = plt.subplots(1, n, figsize=(10, h))
    fig.suptitle(title, x=0.04, y=0.965, ha="left", fontsize=16, weight="bold")
    return fig, ax


def save(fig, path, note):
    fig.text(0.04, 0.034, note, fontsize=10, color="#415D71")
    fig.tight_layout(rect=[0.02, 0.09, 0.98, 0.94])
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def bar(ax, names, values, colors, fmt="{:.1f}"):
    bars = ax.bar(names, values, color=colors, width=0.64)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4, fontsize=10)
    ax.set_ylim(0, max(values) * 1.26)


def explore():
    d = load("train")
    fig, axes = canvas("BMI và giờ ngủ phân bố thế nào trong mẫu?", 2)
    for ax, k, unit in zip(axes, ["BMI", "SleepHours"], ["BMI (kg/m²)", "Giờ ngủ"]):
        ax.hist(d[k].dropna(), bins=55 if k == "BMI" else np.arange(0.5, 25), color=teal)
        ax.set(xlabel=unit, ylabel="Phản hồi", title=f"n = {d[k].count():,}")
    save(
        fig, A / "hist.png", "Train · Giữ cả hai đuôi phân bố. Số giờ ngủ tập trung quanh 7–8 giờ."
    )
    fig, axes = canvas("Trung vị có cho thấy toàn bộ khác biệt?", 2)
    for ax, k, unit in zip(axes, ["BMI", "SleepHours"], ["BMI (kg/m²)", "Giờ ngủ"]):
        ax.boxplot(
            [d.loc[d[Y] == i, k].dropna() for i in [0, 1]],
            tick_labels=["Không", "Có"],
            patch_artist=True,
            boxprops={"facecolor": "#86CFC3"},
            flierprops={"markersize": 1, "alpha": 0.13},
        )
        ax.set(ylabel=unit, xlabel="Tiền sử tự báo cáo", title=f"n = {d[k].count():,}")
    save(
        fig,
        A / "box.png",
        "Train · Cả hai nhóm có trung vị ngủ 7 giờ. Xem numeric.csv để đối chiếu từng mẫu số.",
    )
    fig, ax = canvas("Trường nào thiếu nhiều nhất trong tám đầu vào?")
    missing = d.drop(columns=[Y, "is_complete_case"]).isna().mean().sort_values() * 100
    ax.barh(missing.index, missing, color=teal)
    ax.set_xlabel("Tỷ lệ thiếu (%)")
    save(fig, A / "missing.png", "Train · 308.077 dòng. BMI thiếu nhiều nhất trong tám đầu vào.")
    fig, axes = canvas("Vì sao thứ tự giữa người đang hút và đã bỏ thay đổi?", 2, 5)
    s = pd.read_csv(A / "smoking.csv").iloc[:3]
    for i, (name, col) in enumerate(zip(["Đang hút", "Đã bỏ", "Chưa hút"], [orange, teal, blue])):
        r = s.iloc[i]
        axes[0].plot(
            [0, 1], [100 * r.rate, 100 * r.standardized], "o-", lw=2.7, color=col, label=name
        )
        for j, v in enumerate([r.rate, r.standardized]):
            axes[0].text(j + 0.025, 100 * v + 0.28, f"{v:.2%}", color=col)
        a = pd.read_csv(A / "age_three.csv")
        a = a[a.group == r.group]
        axes[1].plot(range(13), a.rate * 100, "o-", color=col, label=name, ms=4)
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Thô", "Chuẩn hóa"],
        xlim=(-0.12, 1.45),
        ylim=(5, 15),
        ylabel="Có tiền sử (%)",
    )
    axes[1].set(
        xticks=range(0, 13, 2),
        xticklabels=["18", "30", "40", "50", "60", "70", "80+"],
        xlabel="Tuổi đầu khoảng",
        ylabel="Có tiền sử (%)",
    )
    axes[1].legend(frameon=False)
    save(
        fig,
        A / "smoking.png",
        "Train · 279.045 phản hồi. Đang hút cao hơn đã bỏ ở 12/13 nhóm tuổi, ngoại lệ từ 80 tuổi.",
    )
    rates = pd.read_csv(A / "group_rates.csv")
    fig, ax = canvas("Tỷ lệ tiền sử thấp nhất ở khoảng ngủ nào?")
    sleep = (
        rates[rates.variable == "Sleep"].set_index("level").loc[["1-5", "6", "7-8", "9", "10-24"]]
    )
    bar(
        ax,
        ["≤5", "6", "7–8", "9", "≥10"],
        sleep.rate * 100,
        [orange, blue, teal, blue, orange],
        "{:.2f}%",
    )
    ax.set(xlabel="Giờ ngủ mỗi ngày", ylabel="Có tiền sử (%)")
    save(
        fig,
        A / "sleep.png",
        "Train · 304.550 phản hồi có giờ ngủ. Tỷ lệ cao hơn ở cả hai đầu so với 7–8 giờ.",
    )
    fig, ax = canvas("Liên hệ còn lại sau khi xét tuổi và giới là bao nhiêu?", h=5.4)
    e = pd.read_csv(A / "effects.csv")
    e = e[(e.method == "AgeCategory+Sex") & (e.family == "posthoc")]
    ax.axvline(1, ls="--", c=blue)
    ax.errorbar(
        e.estimate,
        range(len(e)),
        xerr=[e.estimate - e.ci_low, e.ci_high - e.estimate],
        fmt="o",
        capsize=4,
        color=teal,
    )
    ax.set(
        yticks=range(len(e)),
        yticklabels=[
            "Hút hằng ngày",
            "Hút một số ngày",
            "Đã bỏ",
            "Có vận động",
            "BMI 25–<30",
            "BMI ≥30",
            "BMI <18,5",
        ],
        xlabel="OR hiệu chỉnh và CI 95% · thang log",
        xscale="log",
    )
    ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 2.5], ["0,5", "0,75", "1", "1,5", "2", "2,5"])
    ax.invert_yaxis()
    save(
        fig,
        A / "forest.png",
        "Train · n hút 279.045, vận động 301.412, BMI 271.532. Mốc là chưa hút, không vận động và BMI 18,5–<25.",
    )
    fig, axes = canvas("Hai cụm còn khác nhau khi xét cùng độ tuổi?", 2)
    c = pd.read_csv(C / "clusters.csv").iloc[:2]
    b = pd.read_csv(C / "cluster_age.csv").iloc[:8]
    for i, color in enumerate([teal, orange]):
        axes[0].bar(
            np.arange(3) + i * 0.36,
            c.iloc[i][["older", "smoking", "inactive"]].astype(float) * 100,
            0.36,
            color=color,
            label=f"Cụm {i+1}",
        )
        axes[1].bar(
            np.arange(4) + i * 0.36,
            [100 * c.iloc[i].rate, *list(b[b.cluster_id == i + 1].rate.iloc[:3] * 100)],
            0.36,
            color=color,
        )
    axes[0].set(
        xticks=np.arange(3) + 0.18,
        xticklabels=["≥65 tuổi", "Đang hút", "Ít vận động"],
        ylabel="Tỷ trọng (%)",
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        xticks=np.arange(4) + 0.18,
        xticklabels=["Chung", "18–44", "45–64", "65+"],
        ylabel="Có tiền sử (%)",
    )
    save(
        fig,
        C / "clusters.png",
        "Train · Cụm 1 có 144.289 dòng, cụm 2 có 163.788. Thứ tự đổi ở hai nhóm tuổi lớn hơn.",
    )
    names = [
        "Tuổi",
        "Đái tháo đường",
        "Giới",
        "Hút thuốc",
        "Vận động",
        "Rượu bia",
        "Giờ ngủ",
        "BMI",
    ]
    g = pd.read_csv(E / "global.csv")
    mapping = dict(
        zip(
            [
                "AgeCategory",
                "HadDiabetes",
                "Sex",
                "SmokerStatus",
                "PhysicalActivities",
                "AlcoholDrinkers",
                "SleepHours",
                "BMI",
            ],
            names,
        )
    )
    fig, ax = canvas("Biến nào làm điểm mô hình thay đổi nhiều nhất?")
    ax.barh(g.feature.map(mapping), g.mean_abs_shap, color=[teal] + [blue] * 7)
    ax.invert_yaxis()
    ax.set_xlabel("Trung bình |SHAP| theo biến gốc · đơn vị điểm lớp 1")
    save(
        fig,
        E / "global.png",
        "Validation · 500 hồ sơ. Tuổi đứng đầu, tiếp theo là tình trạng đái tháo đường.",
    )
    fig, axes = canvas("Hai hồ sơ khác nhau ở những đóng góp nào?", 2, 5)
    for ax, e in zip(axes, json.loads((E / "examples.json").read_text("utf8"))):
        v = pd.Series(e["values"]).sort_values()
        ax.barh(v.index.map(mapping), v, color=[orange if x > 0 else teal for x in v])
        ax.set_title(f"Điểm {e['score']:.4f}")
        ax.set_xlabel("Đóng góp vào điểm")
    save(
        fig,
        E / "local.png",
        "Validation · Hai ví dụ có cùng nền 0,09034. Đóng góp dương làm tăng điểm.",
    )


def final():
    z = json.loads((MODEL / "evaluation.json").read_text("utf8"))["metrics"]
    pr = pd.read_csv(MODEL / "pr.csv")
    fig, axes = canvas("Ở ngưỡng đã khóa, mô hình nhận diện được bao nhiêu ca?", 2, 5)
    ax = axes[0]
    ax.plot(pr.recall, pr.precision, c=teal)
    ax.axhline(z["prior"], ls="--", c=blue)
    ax.scatter(z["recall"], z["precision"], color=orange, zorder=4, s=60)
    ax.set(xlabel="Recall", ylabel="Precision", title=f"AP = {z['AP']:.4f}")
    mat = np.array([[z["TN"], z["FP"]], [z["FN"], z["TP"]]])
    ax = axes[1]
    ax.imshow(mat, cmap="GnBu")
    for (i, j), n in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            f"{n:,}",
            ha="center",
            va="center",
            fontsize=16,
            color="white" if n > mat.max() * 0.75 else ink,
        )
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
    save(
        fig,
        MODEL / "test.png",
        "Test · 66.017 phản hồi. Điểm cam là ngưỡng khóa trên validation. Dương sai nhiều hơn dương đúng.",
    )


if __name__ == "__main__":
    explore()
    if (MODEL / "evaluation.json").exists():
        final()
