"""Visual exploration of the 38 eligible BRFSS variables."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from src.figures import A, canvas, save, teal, orange, blue, ink

AGES = ["18-44", "45-64", "65+"]
TEETH = ["None of them", "1 to 5", "6 or more, but not all", "All"]
HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]
labels = [
    "Sức khỏe tự đánh giá",
    "Tuổi",
    "Đã chụp CT ngực",
    "Khó đi lại",
    "Mất răng",
    "Đột quỵ",
    "COPD",
    "Đái tháo đường",
    "Ngày thể chất kém",
    "Viêm khớp",
    "Vắc-xin phế cầu",
    "Bệnh thận",
    "Khó nghe",
    "Khó làm việc bên ngoài",
    "Khó mặc đồ / tắm",
    "Tình trạng hút thuốc",
    "Vận động",
    "Khó nhìn",
    "Lần khám gần nhất",
    "Uống rượu bia",
    "Ung thư da",
    "Tiêm phòng cúm",
    "Giờ ngủ",
    "Giới",
    "Khó tập trung",
    "Bang / vùng",
    "Ngày tinh thần kém",
    "Cân nặng",
    "BMI",
    "Chủng tộc / sắc tộc",
    "Tiêm uốn ván",
    "Hen",
    "Rối loạn trầm cảm",
    "COVID-19",
    "Thuốc lá điện tử",
    "Chiều cao",
    "Hành vi nguy cơ",
    "Xét nghiệm HIV",
]
keys = "GeneralHealth AgeCategory ChestScan DifficultyWalking RemovedTeeth HadStroke HadCOPD HadDiabetes PhysicalHealthDays HadArthritis PneumoVaxEver HadKidneyDisease DeafOrHardOfHearing DifficultyErrands DifficultyDressingBathing SmokerStatus PhysicalActivities BlindOrVisionDifficulty LastCheckupTime AlcoholDrinkers HadSkinCancer FluVaxLast12 SleepHours Sex DifficultyConcentrating State MentalHealthDays WeightInKilograms BMI RaceEthnicityCategory TetanusLast10Tdap HadAsthma HadDepressiveDisorder CovidPos ECigaretteUsage HeightInMeters HighRiskLastYear HIVTesting".split()
NAMES = dict(zip(keys, labels, strict=True))
palette = LinearSegmentedColormap.from_list("sea", ["#f1f7f7", "#9edacb", "#228577", "#0e3551"])


def read(name):
    return pd.read_csv(A / (name + ".csv"))


def heat(ax, z, x, y, vmax=None):
    vals = z.to_numpy(dtype=float) * 100
    lim = vmax or np.nanmax(vals)
    ax.imshow(vals, cmap=palette, aspect="auto", vmin=0, vmax=lim)
    for (i, j), value in np.ndenumerate(vals):
        ax.text(
            j,
            i,
            f"{value:.2f}%",
            ha="center",
            va="center",
            weight="bold",
            color="white" if value > lim * 0.57 else ink,
        )
    ax.set(xticks=range(len(x)), xticklabels=x, yticks=range(len(y)), yticklabels=y)
    ax.tick_params(length=0, pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)


def matrix(key, cols, display, title, name, note):
    d = read("age_" + key)
    fig, ax = canvas(title, h=4.25)
    heat(ax, d.pivot(index="age", columns=key, values="rate").loc[AGES, cols], display, AGES)
    ax.set_ylabel("Nhóm tuổi")
    save(fig, A / (name + ".png"), f"Train · n = {d.n.sum():,} · {note}")


def main():
    d = read("screen")
    d["label"] = d.variable.map(NAMES)
    assert d.label.notna().all()
    d.to_csv(A / "variable_index.csv", index=False)
    for n, name in [(19, "all38"), (10, "top10")]:
        fig, axes = canvas(
            "Đặc điểm nào liên hệ rõ nhất với tiền sử bệnh tim?",
            2 if n == 19 else 1,
            8.6 if n == 19 else 5,
        )
        for i, ax in enumerate(np.atleast_1d(axes)):
            part = d.iloc[i * n : i * n + n]
            y = np.arange(n)
            ax.barh(y, part.V, color=[teal if j < 5 else blue for j in part.index], height=0.64)
            ax.set(yticks=y, yticklabels=part.label, xlim=(0, 0.30), xlabel="Cramér’s V")
            ax.invert_yaxis()
            for j, v in enumerate(part.V):
                ax.text(v + 0.005, j, f"{v:.3f}", va="center", fontsize=9)
        save(
            fig,
            A / (name + ".png"),
            "Train · Tối đa 308.077 dòng mỗi biến. Hai cột tạo nhãn được loại. Mẫu số trong screen.csv.",
        )
    fig, ax = canvas("Khoảng cách giữa nam và nữ thay đổi thế nào theo tuổi?")
    z = read("AgeCategory_Sex")
    for sex, color, name in [("Male", teal, "Nam"), ("Female", orange, "Nữ")]:
        g = z[z.Sex == sex]
        x = np.arange(13)
        ax.plot(x, g.rate * 100, "o-", c=color, label=name, lw=2.5)
        ax.fill_between(x, 100 * g.low, 100 * g.high, color=color, alpha=0.15)
    ax.legend(frameon=False)
    ax.set(
        xticks=x,
        xticklabels=[str(a)[4:6] for a in g.AgeCategory],
        xlabel="Tuổi đầu khoảng · nhóm cuối từ 80 tuổi",
        ylabel="Có tiền sử (%)",
    )
    save(
        fig,
        A / "agesex.png",
        "Train · n = 302.046 · Vùng mờ là CI Wilson 95%. Khoảng cách tuyệt đối lớn nhất ở nhóm 80+.",
    )
    matrix(
        "GeneralHealth",
        HEALTH,
        ["Xuất sắc", "Rất tốt", "Tốt", "Trung bình", "Kém"],
        "Tự đánh giá sức khỏe phân biệt được bao nhiêu trong từng độ tuổi?",
        "health",
        "Tỷ lệ tăng từ trái sang phải ở cả ba hàng.",
    )
    matrix(
        "RemovedTeeth",
        TEETH,
        ["Không mất", "1–5 răng", "≥6, còn răng", "Toàn bộ"],
        "Liên hệ với mất răng còn thấy trong cùng nhóm tuổi?",
        "teeth",
        "Số răng bị nhổ vì sâu hoặc bệnh nướu. Không biết trình tự thời gian.",
    )
    matrix(
        "burden",
        list(range(5)),
        ["0", "1", "2", "3", "≥4"],
        "Tỷ lệ tiền sử thay đổi thế nào theo số bệnh khác được báo cáo?",
        "burden",
        "Đếm số câu trả lời Có trong tám bệnh khác. Mỗi ô là tỷ lệ có tiền sử tim.",
    )
    matrix(
        "limits",
        list(range(5)),
        ["0", "1", "2", "3", "≥4"],
        "Có bao nhiêu hạn chế chức năng cùng xuất hiện?",
        "limits",
        "Đếm sáu hạn chế. Càng nhiều hạn chế, tỷ lệ trong mẫu càng cao.",
    )
    m = read("standardized")
    both = m[m.variable == "bodymind"].set_index("level")
    fig, axes = canvas("Ngày sức khỏe kém trong tháng qua liên hệ thế nào với tiền sử?", 2, 4.65)
    days = ["0", "1-13", "14-30"]
    for ax, k, label in zip(
        axes, ["rate", "standardized"], ["Tỷ lệ thô", "Cùng cơ cấu tuổi và giới"]
    ):
        z = pd.DataFrame([[both.loc[a + " / " + b, k] for b in days] for a in days])
        heat(ax, z, days, days, 24)
        ax.set(xlabel="Số ngày tinh thần kém", ylabel="Số ngày thể chất kém", title=label)
    save(
        fig,
        A / "mind.png",
        f"Train · n = {both.n.sum():,} · Cùng mẫu cho hai hình. Mỗi hàng giữ cố định mức sức khỏe thể chất.",
    )
    fig, ax = canvas("Từng có bệnh khác đi kèm mức chênh bao nhiêu?")
    fields = ["HadStroke", "HadKidneyDisease", "HadCOPD", "HadDiabetes", "HadDepressiveDisorder"]
    p = m.pivot(index="variable", columns="level", values="standardized").loc[fields]
    x = np.arange(len(fields))
    ax.hlines(x, 100 * p.No, 100 * p.Yes, lw=4, color="#c5ddd9")
    for col, color, key in [("No", blue, "Không"), ("Yes", orange, "Có")]:
        ax.scatter(100 * p[col], x, color=color, s=72, label=key)
        for j, v in enumerate(p[col]):
            ax.text(v * 100 + 0.7, j, f"{v:.1%}", va="center", fontsize=10)
    ax.set(
        yticks=x,
        yticklabels=[NAMES[k] for k in fields],
        xlabel="Tiền sử tim sau chuẩn hóa tuổi và giới (%)",
        xlim=(0, 100 * p.Yes.max() + 6),
        ylim=(-0.55, 5),
    )
    ax.legend(ncol=2, frameon=False)
    save(
        fig,
        A / "conditions.png",
        "Train · Mỗi cặp dùng cơ cấu riêng. Đái tháo đường chỉ xét Có/Không. Xem standardized.csv.",
    )
    fig, axes = canvas("Có vận động và có thể đi lại dễ dàng khác nhau thế nào?", 3, 4.15)
    w = read("age_DifficultyWalking_PhysicalActivities")
    for ax, age in zip(axes, AGES):
        z = w[w.age == age].pivot(
            index="DifficultyWalking", columns="PhysicalActivities", values="rate"
        )
        heat(ax, z, ["Không", "Có"], ["Không", "Có"], 30)
        ax.set(title=age, xlabel="Vận động")
    axes[0].set_ylabel("Khó đi lại")
    save(
        fig,
        A / "walking.png",
        "Train · n = 286.009 · Trong cả ba nhóm tuổi, khó đi lại đi kèm tỷ lệ cao hơn ở cả hai mức vận động.",
    )
    fig, axes = canvas("BMI có phân biệt các hồ sơ giống nhau về đái tháo đường?", 3, 4.5)
    data = read("age_body_HadDiabetes")
    for ax, age in zip(axes, AGES):
        tab = (
            data[data.age == age]
            .pivot(index="body", columns="HadDiabetes", values="rate")
            .loc[["18.5-<25", "25-<30", "30+"], ["No", "Yes"]]
        )
        heat(ax, tab, ["Không", "Có"], ["18,5–<25", "25–<30", "≥30"], 30)
        ax.set(title=age, xlabel="Đái tháo đường")
    axes[0].set_ylabel("BMI (kg/m²)")
    n = data.query("HadDiabetes in ['Yes','No'] and body!='<18.5'").n.sum()
    save(
        fig,
        A / "bmi_diabetes.png",
        f"Train · n = {n:,} · So ba khoảng BMI từ 18,5. Tiền đái tháo đường và thai kỳ không gộp vào nhóm Không.",
    )


if __name__ == "__main__":
    main()
