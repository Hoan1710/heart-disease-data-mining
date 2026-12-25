"""Pairwise complete-case Cramér's V on train, using the existing EDA bins."""

from itertools import combinations
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from src.analysis.discover import F, Y, bucket, get_data
from src.common import stamp

OUT = F / "heatmaps"
INK = "#102f46"
TEAL = "#00796e"
palette = LinearSegmentedColormap.from_list(
    "sea", ["#f1f7f7", "#a7dfd1", "#42b39f", "#087c7b", "#164966", "#102743"]
)
palette.set_bad("#f7f7f4")


def draw(V, labels, fields, small):
    keys = [Y] + fields
    a = V.loc[keys, keys].to_numpy(copy=True)
    np.fill_diagonal(a, np.nan)
    n = len(keys)
    w = 11 if small else 19
    fig = plt.figure(figsize=(w, w + 1), facecolor="white")
    left = 0.25 if small else 0.19
    size = 0.71 if small else 0.78
    y = 0.824 if small else 0.868
    ax = fig.add_axes([left, y - size * w / (w + 1), size, size * w / (w + 1)])
    norm = Normalize(0, 0.50 if small else 0.8)
    im = ax.imshow(a, cmap=palette, norm=norm)
    names = [labels[k] for k in keys]
    fs = 11 if small else 10
    ax.set_xticks(range(n), names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), names)
    ax.tick_params(length=0, pad=8, labelsize=fs, colors=INK)
    for t in [ax.get_xticklabels()[0], ax.get_yticklabels()[0]]:
        t.set_color("#ae441d")
        t.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    for i in range(n):
        for j in range(n):
            v = a[i, j]
            if i == j:
                continue
            if small or i == 0 or v >= 0.3:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}".replace(".", ","),
                    ha="center",
                    va="center",
                    fontsize=10 if small else 7.7,
                    weight="bold" if i * j == 0 else "normal",
                    color="white" if norm(v) > 0.54 else INK,
                )
    ax.add_patch(
        Rectangle(
            (-0.5, -0.5),
            n,
            1,
            fill=False,
            edgecolor="#cc5a2e",
            linewidth=1.7,
            clip_on=False,
        )
    )
    fig.text(
        0.04,
        0.963,
        "BRFSS 2022     /     KHAI PHÁ DỮ LIỆU     •     TRAIN     /     308.077 PHẢN HỒI",
        size=fs + 1,
        weight="bold",
        color=TEAL,
    )
    fig.text(
        0.04,
        0.921 if small else 0.936,
        (
            "Yếu tố nào liên hệ với tiền sử bệnh tim?"
            if small
            else "Mối liên hệ giữa 38 thuộc tính và tiền sử bệnh tim"
        ),
        size=21 if small else 28,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.889 if small else 0.915,
        (
            "10 biến có V cao nhất với nhãn  ·  Hàng viền cam so sánh trực tiếp với tiền sử."
            if small
            else "Các biến tương đồng được đặt gần nhau. Ngoài hàng đầu, chỉ hiện số khi V ≥ 0,30."
        ),
        size=fs + 1,
        color=INK,
    )
    fig.text(0.04, y + 0.024, "Cramér’s V", weight="bold", size=fs, color=TEAL)
    cb = fig.colorbar(
        im, cax=fig.add_axes([left, y + 0.026, size, 0.012]), orientation="horizontal"
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=fs - 1, colors=INK)
    fig.text(
        0.04,
        0.041,
        "Sức khỏe tự đánh giá và tuổi gần như ngang nhau khi xét riêng với tiền sử bệnh tim.",
        size=fs,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.019,
        "Mỗi cặp dùng các dòng đủ cả hai biến. Màu đậm biểu thị liên hệ mạnh hơn. V không cho biết chiều liên hệ.",
        size=fs - 1,
        color="#456273",
    )
    fig.savefig(OUT / ("top10.png" if small else "all38.png"), dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d, cols = get_data()
    index = (
        pd.read_csv(F / "variable_index.csv")
        .set_index("variable")
        .sort_values("V", ascending=False)
    )
    keys = [Y] + cols
    labels = index.label.to_dict()
    labels.update(
        {
            Y: "Tiền sử bệnh tim",
            "GeneralHealth": "Sức khỏe tự đánh giá",
            "PhysicalHealthDays": "Ngày thể chất kém",
        }
    )
    x = {k: pd.factorize(bucket(d, k))[0].astype(np.int32) + 1 for k in keys}
    V = pd.DataFrame(np.eye(len(keys)), index=keys, columns=keys)
    rows = []
    for a, b in combinations(keys, 2):
        m = x[b].max() + 1
        t = np.bincount(x[a] * m + x[b], minlength=(x[a].max() + 1) * m).reshape(-1, m)[
            1:, 1:
        ]
        t = t[t.sum(1) > 0][:, t.sum(0) > 0]
        chi, _, _, exp = chi2_contingency(t, correction=False)
        v = np.sqrt(chi / (t.sum() * (min(t.shape) - 1)))
        V.loc[a, b] = V.loc[b, a] = v
        rows.append(
            dict(
                first=a, second=b, n=t.sum(), V=v, min_expected=exp.min(), split="train"
            )
        )
    np.testing.assert_allclose(V.loc[Y, index.index], index.V)
    assert len(rows) == 741 and V.max().max() <= 1
    pairs = pd.DataFrame(rows).sort_values("V", ascending=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    order = leaves_list(
        linkage(
            squareform(1 - V.loc[cols, cols].values),
            method="average",
            optimal_ordering=True,
        )
    )
    draw(V, labels, index.index[:10].tolist(), True)
    draw(V, labels, [cols[i] for i in order], False)
    print(pairs.head(6).to_string(index=False))
    stamp(
        OUT,
        "run",
        dict(train=len(d)),
        method="Pairwise available rows, discovery bins, Cramer V, no continuity correction, average linkage on 1-V.",
    )


if __name__ == "__main__":
    main()

