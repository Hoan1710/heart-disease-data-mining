"""Module 02 — Khai phá mẫu kết hợp theo Chương 4.4 (Lift, Leverage, Jaccard, δ > 0, Pareto).

Chỉ đọc bảng kết quả TRAIN có sẵn:
  - outputs/mining/apriori.csv, outputs/mining/selection.csv (N = 308.077, n_Y = 27.826)
  - outputs/research/search/check.csv (đối chiếu nội bộ N = 92.424, n_Y = 8.348)
Không mở validation/test. Không xuất cột thừa trùng hạng vào CSV xếp hạng chính.

Đầu ra (thư mục outputs/research/refined/):
  - rules_c3_ch44.csv
  - combos_b6_ch44.csv
  - fig02_rules_pareto_ch44.png
"""

from __future__ import annotations

from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from src.analysis.discover import get_data
from src.common import OUT, ROOT, Y

OUT_DIR = OUT / "research" / "refined"


def compute_ch44_core(n_a: np.ndarray, n_ay: np.ndarray, N: int, n_Y: int) -> tuple[pd.DataFrame, float]:
    """Tính Support, Confidence, Lift, Leverage, Excess_Cases, Jaccard.

    Trả kèm kiểm tra nội bộ hệ số Spearman giữa Lift và đại lượng đơn điệu nghịch
    của (1 - conf) khi cố định vế phải (không đưa cột trùng hạng vào CSV).
    """
    p_a = n_a / N
    p_y = n_Y / N
    p_ay = n_ay / N
    conf = np.where(n_a > 0, n_ay / n_a, np.nan)
    lift = conf / p_y
    leverage = p_ay - p_a * p_y
    excess_cases = leverage * N
    denom_j = n_a + n_Y - n_ay
    jaccard = np.where(denom_j > 0, n_ay / denom_j, np.nan)

    # Kiểm tra toán học nội bộ (không ghi cột vào CSV chính)
    conv_check = np.where(conf < 1.0, (1.0 - p_y) / (1.0 - conf), np.inf)
    rho_check = float(spearmanr(lift, conv_check).statistic)

    df = pd.DataFrame(
        {
            "p_A": p_a,
            "p_Y": p_y,
            "support_check": p_ay,
            "confidence_check": conf,
            "lift_check": lift,
            "leverage": leverage,
            "leverage_x1000": leverage * 1000.0,
            "excess_cases": excess_cases,
            "jaccard": jaccard,
        }
    )
    return df, rho_check


def pareto_front_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = len(x)
    is_pf = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and (x[j] >= x[i] and y[j] >= y[i]) and (x[j] > x[i] or y[j] > y[i]):
                is_pf[i] = False
                break
    return is_pf


def build_c3_table() -> tuple[pd.DataFrame, dict]:
    ap = pd.read_csv(ROOT / "outputs/mining/apriori.csv")
    sel = pd.read_csv(ROOT / "outputs/mining/selection.csv")
    sel_set = set(sel["antecedent"].tolist())

    N = int(ap["N"].iloc[0])
    n_Y = int(ap["n_Y"].iloc[0])
    assert N == 308077 and n_Y == 27826 and len(ap) == 39

    ch, rho_lift_conv = compute_ch44_core(
        ap["n_A"].to_numpy(dtype=np.float64),
        ap["n_AY"].to_numpy(dtype=np.float64),
        N, n_Y,
    )
    out = pd.concat([ap.reset_index(drop=True), ch], axis=1)
    assert np.allclose(out["support"], out["support_check"], atol=1e-10)
    assert np.allclose(out["confidence"], out["confidence_check"], atol=1e-10)
    assert np.allclose(out["lift"], out["lift_check"], atol=1e-10)
    out = out.drop(columns=["support_check", "confidence_check", "lift_check"])

    out["is_singleton"] = out["delta"].isna()
    out["is_non_redundant"] = out["delta"].fillna(-999) > 0
    out["is_redundant_pair"] = (~out["is_singleton"]) & (out["delta"] <= 0)
    out["selected_c3"] = out["antecedent"].isin(sel_set)
    out["is_pareto"] = pareto_front_mask(out["lift"].to_numpy(), out["leverage"].to_numpy())
    out["rank_lift"] = out["lift"].rank(ascending=False, method="min").astype(int)
    out["rank_leverage"] = out["leverage"].rank(ascending=False, method="min").astype(int)
    out["rank_jaccard"] = out["jaccard"].rank(ascending=False, method="min").astype(int)
    out = out.sort_values(["leverage", "lift"], ascending=[False, False]).reset_index(drop=True)

    stats = {
        "n_rules": int(len(out)),
        "n_singleton": int(out["is_singleton"].sum()),
        "n_pair_total": int((~out["is_singleton"]).sum()),
        "n_pair_non_redundant_delta_gt0": int(out["is_non_redundant"].sum()),
        "n_pair_redundant_delta_le0": int(out["is_redundant_pair"].sum()),
        "pct_redundant_among_pairs": float(out["is_redundant_pair"].sum() / (~out["is_singleton"]).sum() * 100.0),
        "n_selected_c3": int(out["selected_c3"].sum()),
        "n_pareto": int(out["is_pareto"].sum()),
        "rho_lift_monotonic_check": rho_lift_conv,
    }
    return out, stats


def build_b6_table() -> tuple[pd.DataFrame, dict]:
    d, _ = get_data()
    y = d[Y].to_numpy(dtype=np.int32)
    _, va = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    N_va = int(len(va))
    n_Y_va = int(y[va].sum())
    assert N_va == 92424 and n_Y_va == 8348

    chk = pd.read_csv(ROOT / "outputs/research/search/check.csv")
    assert len(chk) == 40

    ch, rho_lift_conv = compute_ch44_core(
        chk["n"].to_numpy(dtype=np.float64),
        chk["positive"].to_numpy(dtype=np.float64),
        N_va, n_Y_va,
    )
    out = pd.concat([chk.reset_index(drop=True), ch], axis=1)
    assert np.allclose(out["rate"], out["confidence_check"], atol=1e-10)
    out = out.rename(columns={"support_check": "support", "confidence_check": "confidence", "lift_check": "lift"})
    out["sig_pos"] = (out["q"] < 0.05) & (out["delta"] > 0)
    out["is_pareto"] = pareto_front_mask(out["lift"].to_numpy(), out["leverage"].to_numpy())
    out["rank_lift"] = out["lift"].rank(ascending=False, method="min").astype(int)
    out["rank_leverage"] = out["leverage"].rank(ascending=False, method="min").astype(int)
    out["rank_jaccard"] = out["jaccard"].rank(ascending=False, method="min").astype(int)
    out = out.sort_values(["leverage", "lift"], ascending=[False, False]).reset_index(drop=True)

    rho_lift_lev = float(spearmanr(out["lift"], out["leverage"]).statistic)
    rho_lift_jac = float(spearmanr(out["lift"], out["jaccard"]).statistic)

    stats = {
        "N_internal_check": N_va,
        "n_Y_internal_check": n_Y_va,
        "prior_internal_check_pct": float(n_Y_va / N_va * 100.0),
        "n_combos": int(len(out)),
        "n_sig_pos": int(out["sig_pos"].sum()),
        "n_pareto": int(out["is_pareto"].sum()),
        "rho_lift_monotonic_check": rho_lift_conv,
        "rho_lift_leverage": rho_lift_lev,
        "rho_lift_jaccard": rho_lift_jac,
        "top_lift_rule": str(out.sort_values("lift", ascending=False).iloc[0]["rule"]),
        "top_lift_val": float(out["lift"].max()),
        "top_leverage_rule": str(out.iloc[0]["rule"]),
        "top_leverage_excess_cases": float(out.iloc[0]["excess_cases"]),
    }
    return out, stats


def make_chart(c3_df: pd.DataFrame, b6_df: pd.DataFrame, c3_stats: dict, b6_stats: dict) -> None:
    plt.rcParams.update({"axes.unicode_minus": False, "font.family": "DejaVu Sans", "figure.dpi": 130})
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.2), constrained_layout=True)

    # Panel A: C3 — 39 luật Apriori (lọc dư thừa δ <= 0)
    c_groups = [
        ("Luật đơn (singleton)", c3_df["is_singleton"], "#64748B", "s"),
        ("Đôi dư thừa (δ ≤ 0)", c3_df["is_redundant_pair"], "#CBD5E1", "o"),
        ("Đôi δ > 0 khác", c3_df["is_non_redundant"] & (~c3_df["selected_c3"]), "#E9A03B", "o"),
        ("6 luật C3 đã chọn", c3_df["selected_c3"], "#C0392B", "D"),
    ]
    for lbl, mask, col, mk in c_groups:
        sub = c3_df[mask]
        axes[0].scatter(
            sub["lift"], sub["leverage_x1000"],
            s=np.maximum(sub["jaccard"] * 2200, 35),
            color=col, edgecolor="#1F2937", linewidth=0.7, alpha=0.88, marker=mk, label=lbl, zorder=4,
        )
    c3_labels = {
        "Age=65+": ("Age=65+ (đơn)", (14, -4)),
        "Age=65+ & HadDiabetes=Yes": ("65+ & ĐTĐ (#2)", (-84, 16)),
        "Age=65+ & PhysicalActivities=No": ("65+ & Ít VĐ (#3)", (-34, -30)),
        "Age=65+ & SmokerStatus=Former smoker": ("65+ & Bỏ hút (#5)", (-112, -10)),
        "HadDiabetes=Yes & SmokerStatus=Former smoker": ("ĐTĐ & Bỏ hút (#4)", (-114, -22)),
        "PhysicalActivities=No & SmokerStatus=Former smoker": ("Ít VĐ & Bỏ hút (#1)", (-55, -26)),
        "HadDiabetes=Yes": ("ĐTĐ (đơn, #6)", (12, 4)),
        "Age=65+ & Never smoked": ("65+ & Chưa hút\n(δ = −3,1pp!)", (-58, -32)),
    }
    for ant, (txt, offset) in c3_labels.items():
        m = c3_df[c3_df["antecedent"] == ant]
        if len(m) == 1:
            r = m.iloc[0]
            axes[0].annotate(
                txt, (r["lift"], r["leverage_x1000"]),
                xytext=offset, textcoords="offset points",
                fontsize=7.0, color="#111827",
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", pad=1.2, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#475569", lw=0.7), zorder=6,
            )
    axes[0].set_xlim(0.92, 3.22)
    axes[0].set_ylim(0.0, 32.0)
    axes[0].set_xlabel("Lift  (tỷ số so với tỷ lệ nền 9,03%)")
    axes[0].set_ylabel("Leverage × 1.000  (ca dương vượt nền / 1.000 người)")
    axes[0].set_title(
        f"(A) C3 — 39 luật Apriori (train, N = 308.077)\n"
        f"Cỡ chấm = Jaccard · {c3_stats['n_pair_redundant_delta_le0']}/{c3_stats['n_pair_total']} "
        f"({c3_stats['pct_redundant_among_pairs']:.1f}%) luật đôi dư thừa (δ ≤ 0)",
        fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="upper left", fontsize=7.7, frameon=True)
    axes[0].grid(True, linestyle=":", alpha=0.45)

    # Panel B: B6 — 40 tổ hợp & Đường biên Pareto (Lift vs Leverage)
    for sz, col, lbl, mk in [(2, "#2A6F97", "Cặp (size=2, 20 tổ hợp)", "o"), (3, "#E07A5F", "Bộ ba (size=3, 20 tổ hợp)", "^")]:
        sub = b6_df[b6_df["size"] == sz]
        axes[1].scatter(
            sub["lift"], sub["leverage_x1000"],
            s=np.maximum(sub["jaccard"] * 4200, 38),
            color=col, edgecolor="#1F2937", linewidth=0.7, alpha=0.88, marker=mk, label=lbl, zorder=4,
        )
    pf = b6_df[b6_df["is_pareto"]].sort_values("lift")
    axes[1].plot(pf["lift"], pf["leverage_x1000"], color="#111827", linestyle="--", lw=1.4,
                 label=f"Đường biên Pareto ({b6_stats['n_pareto']} tổ hợp)", zorder=3)

    b6_labels = {
        "HadStroke=Yes & HadKidneyDisease=Yes": ("Đột quỵ & Thận\n(Lift 5,80; +235 ca)", (-88, 22)),
        "HadCOPD=Yes & HadDiabetes=Yes": ("COPD & ĐTĐ\n(39,2%, n=1.895)", (10, -4)),
        "HadDiabetes=Yes & DifficultyWalking=Yes": ("ĐTĐ & Khó đi\n(Lift 3,57; +999 ca)", (-14, 14)),
        "PhysicalActivities=No & ChestScan=Yes": ("Ít VĐ & ChestScan\n(+1.230 ca, Jac 0,132)", (10, -6)),
        "PhysicalActivities=No & PneumoVaxEver=Yes": ("Ít VĐ & PneumoVax\n(21,3%, n=8.522)", (10, -28)),
        "Sex=Male & HadStroke=Yes & HadDepressiveDisorder=Yes": ("Nam & Đột quỵ &\nTrầm cảm (50,2%)", (-128, 38)),
        "HadCOPD=Yes & HadDiabetes=Yes & DeafOrHardOfHearing=Yes": ("COPD & ĐTĐ & Nghe kém\n(47,9%, n=422)", (-130, -32)),
    }
    for rule, (txt, offset) in b6_labels.items():
        m = b6_df[b6_df["rule"] == rule]
        if len(m) == 1:
            r = m.iloc[0]
            axes[1].annotate(
                txt, (r["lift"], r["leverage_x1000"]),
                xytext=offset, textcoords="offset points",
                fontsize=6.9, color="#111827",
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", pad=1.2, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#475569", lw=0.7), zorder=6,
            )
    axes[1].set_xlim(2.0, 6.25)
    axes[1].set_ylim(0.0, 15.2)
    axes[1].set_xlabel("Lift  (tỷ số so với tỷ lệ nền 9,03%)")
    axes[1].set_ylabel("Leverage × 1.000  (ca dương vượt nền / 1.000 người)")
    axes[1].set_title(
        f"(B) B6 — 40 tổ hợp 38 biến (train_internal_check, N = 92.424)\n"
        f"Cỡ chấm = Jaccard · ρ(Lift, Leverage) = {b6_stats['rho_lift_leverage']:.3f} | "
        f"ρ(Lift, Jaccard) = {b6_stats['rho_lift_jaccard']:.3f}",
        fontweight="bold", fontsize=9.8,
    )
    axes[1].legend(loc="upper right", fontsize=7.6, frameon=True)
    axes[1].grid(True, linestyle=":", alpha=0.45)

    fig.suptitle(
        "Hình 02 — Đánh giá luật kết hợp Chương 4.4: Lọc dư thừa (δ > 0) & Đường biên Pareto (Lift vs Leverage)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig02_rules_pareto_ch44.png", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[02] Kiểm toán 39 luật Apriori C3 (train, N=308.077)...", flush=True)
    c3_df, c3_stats = build_c3_table()
    c3_df.to_csv(OUT_DIR / "rules_c3_ch44.csv", index=False)

    print("[02] Kiểm toán 40 tổ hợp B6 (train_internal_check, N=92.424)...", flush=True)
    b6_df, b6_stats = build_b6_table()
    b6_df.to_csv(OUT_DIR / "combos_b6_ch44.csv", index=False)

    print("[02] Xuất fig02_rules_pareto_ch44.png...", flush=True)
    make_chart(c3_df, b6_df, c3_stats, b6_stats)

    elapsed = perf_counter() - t0
    print(f"[02] DONE in {elapsed:.1f}s", flush=True)
    return {
        "module": "refined_rules",
        "elapsed_seconds": round(elapsed, 2),
        "c3_stats": c3_stats,
        "b6_stats": b6_stats,
        "outputs": [
            "rules_c3_ch44.csv",
            "combos_b6_ch44.csv",
            "fig02_rules_pareto_ch44.png",
        ],
    }


if __name__ == "__main__":
    run()
