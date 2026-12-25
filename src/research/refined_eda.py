"""Module 01 — Hiểu dữ liệu, biến nhiễu BMI & kiểm toán điền thiếu trung vị.

Chỉ sử dụng tập TRAIN (308.077 dòng, 27.826 ca dương = 9,03%).
Không đọc validation/test. Không chỉnh sửa tệp tracked của repo.

Đầu ra (thư mục outputs/research/refined/):
  - bmi_stratified.csv          : Phân tầng BMI < 25 vs >= 25 (Wilson 95% CI, chi2, BH)
  - bmi_who_4band_or.csv        : Hồi quy Logistic 4 bậc WHO + Missing (M1 -> M2 -> M3)
  - missing_median_audit.csv    : Kiểm toán gọn SimpleImputer(median) vs Mean (60k, 3-fold OOF)
  - fig01_bmi_and_missing_audit.png
"""

from __future__ import annotations

import warnings
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency, false_discovery_control, ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.proportion import proportion_confint
from threadpoolctl import threadpool_limits

from src.analysis.discover import get_data
from src.common import AGES, FEATURES, OUT, ROOT, Y

OUT_DIR = OUT / "research" / "refined"
NUM_6 = [
    "BMI",
    "SleepHours",
    "PhysicalHealthDays",
    "MentalHealthDays",
    "HeightInMeters",
    "WeightInKilograms",
]
NUM_2 = ["BMI", "SleepHours"]


def _wilson_pct(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return k / n * 100.0, float(lo) * 100.0, float(hi) * 100.0


def _age6(series: pd.Series) -> pd.Series:
    mapping = {
        "Age 18 to 24": "18-24",
        "Age 25 to 29": "25-34",
        "Age 30 to 34": "25-34",
        "Age 35 to 39": "35-44",
        "Age 40 to 44": "35-44",
        "Age 45 to 49": "45-54",
        "Age 50 to 54": "45-54",
        "Age 55 to 59": "55-64",
        "Age 60 to 64": "55-64",
        "Age 65 to 69": "65+",
        "Age 70 to 74": "65+",
        "Age 75 to 79": "65+",
        "Age 80 or older": "65+",
    }
    return series.map(mapping)


def _bmi_band(series: pd.Series) -> pd.Series:
    out = pd.Series("Missing", index=series.index, dtype="object")
    v = series.to_numpy(dtype=np.float64)
    out.iloc[np.where(v < 18.5)[0]] = "<18.5"
    out.iloc[np.where((v >= 18.5) & (v < 25.0))[0]] = "18.5-24.9"
    out.iloc[np.where((v >= 25.0) & (v < 30.0))[0]] = "25.0-29.9"
    out.iloc[np.where(v >= 30.0)[0]] = ">=30.0"
    return out


def run_bmi_analysis(d: pd.DataFrame, is_cc: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = d.copy()
    df["bmi_ge25"] = np.where(df["BMI"].isna(), np.nan, (df["BMI"] >= 25.0).astype(float))
    df["age6"] = _age6(df["AgeCategory"])
    df["bmi_band"] = _bmi_band(df["BMI"])
    df["is_cc"] = is_cc.to_numpy(dtype=bool)

    smoke_grp = df["SmokerStatus"].map(
        {
            "Current smoker - now smokes every day": "Current smoker",
            "Current smoker - now smokes some days": "Current smoker",
            "Former smoker": "Former smoker",
            "Never smoked": "Never smoked",
        }
    )
    diab_grp = df["HadDiabetes"].map(
        {
            "No": "No",
            "No, pre-diabetes or borderline diabetes": "Pre-diabetes",
            "Yes": "Yes",
            "Yes, but only during pregnancy (female)": "Gestational",
        }
    )
    gen_grp = df["GeneralHealth"].map(
        {
            "Excellent": "Good+",
            "Very good": "Good+",
            "Good": "Good+",
            "Fair": "Fair/Poor",
            "Poor": "Fair/Poor",
        }
    )

    strata_defs = [
        ("Overall", "Overall_AllTrain", np.ones(len(df), dtype=bool)),
        ("Overall", "Overall_CompleteCase", df["is_cc"].to_numpy()),
    ]
    for ag in ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]:
        strata_defs.append(("Age", ag, (df["age6"] == ag).to_numpy()))
    for smk in ["Never smoked", "Former smoker", "Current smoker"]:
        strata_defs.append(("Smoking", smk, (smoke_grp == smk).to_numpy()))
    for db in ["No", "Pre-diabetes", "Yes", "Gestational"]:
        strata_defs.append(("Diabetes", db, (diab_grp == db).to_numpy()))
    for kd in ["No", "Yes"]:
        strata_defs.append(("KidneyDisease", kd, (df["HadKidneyDisease"] == kd).to_numpy()))
    for cp in ["No", "Yes"]:
        strata_defs.append(("COPD", cp, (df["HadCOPD"] == cp).to_numpy()))
    for gh in ["Good+", "Fair/Poor"]:
        strata_defs.append(("GeneralHealth", gh, (gen_grp == gh).to_numpy()))

    rows = []
    for grp_name, lvl, m_raw in strata_defs:
        sub = df.loc[m_raw & df["bmi_ge25"].notna()]
        lo_df = sub[sub["bmi_ge25"] == 0]
        hi_df = sub[sub["bmi_ge25"] == 1]
        n0, k0 = len(lo_df), int(lo_df[Y].sum())
        n1, k1 = len(hi_df), int(hi_df[Y].sum())
        r0, l0, h0 = _wilson_pct(k0, n0)
        r1, l1, h1 = _wilson_pct(k1, n1)
        _, pval, _, _ = chi2_contingency([[k0, n0 - k0], [k1, n1 - k1]], correction=False)
        rows.append(
            {
                "group": grp_name,
                "stratum": lvl,
                "n_lt25": n0,
                "pos_lt25": k0,
                "rate_lt25_pct": r0,
                "ci_low_lt25": l0,
                "ci_high_lt25": h0,
                "n_ge25": n1,
                "pos_ge25": k1,
                "rate_ge25_pct": r1,
                "ci_low_ge25": l1,
                "ci_high_ge25": h1,
                "diff_ge25_minus_lt25_pp": r1 - r0,
                "p_raw": float(pval),
            }
        )
    strat_df = pd.DataFrame(rows)
    strat_df["q_bh"] = false_discovery_control(strat_df["p_raw"].to_numpy())

    # Hồi quy Logistic 4 bậc WHO + Missing (nhóm tham chiếu: 18.5-24.9)
    bands = ["18.5-24.9", "<18.5", "25.0-29.9", ">=30.0", "Missing"]
    band_rates = {}
    for b in bands:
        g = df[df["bmi_band"] == b]
        r, _, _ = _wilson_pct(int(g[Y].sum()), len(g))
        band_rates[b] = (len(g), int(g[Y].sum()), r)

    def _fit_bmi_model(tag: str, cov_cols: list[str]) -> list[dict]:
        b_dum = pd.get_dummies(
            pd.Categorical(df["bmi_band"], categories=bands), prefix="bmi", drop_first=True, dtype=float
        )
        parts = [b_dum.reset_index(drop=True)]
        for c in cov_cols:
            s = df[c].astype("string").fillna("Missing")
            if c == "AgeCategory":
                cats = [a for a in AGES if a in set(s)] + (["Missing"] if "Missing" in set(s) else [])
                s_cat = pd.Categorical(s, categories=cats)
            elif c == "Sex":
                cats = ["Female", "Male"] + (["Missing"] if "Missing" in set(s) else [])
                s_cat = pd.Categorical(s, categories=cats)
            else:
                s_cat = pd.Categorical(s)
            parts.append(pd.get_dummies(s_cat, prefix=c, drop_first=True, dtype=float).reset_index(drop=True))
        X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
        yv = df[Y].reset_index(drop=True).astype(int)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = sm.Logit(yv, X).fit(disp=False, maxiter=200)
        converged = bool(res.mle_retvals.get("converged", True))
        out = [
            {
                "model": tag,
                "bmi_band": "18.5-24.9",
                "n": band_rates["18.5-24.9"][0],
                "positive": band_rates["18.5-24.9"][1],
                "rate_pct": band_rates["18.5-24.9"][2],
                "OR": 1.0,
                "ci_low": 1.0,
                "ci_high": 1.0,
                "p_value": np.nan,
                "is_ref": True,
                "converged": converged,
            }
        ]
        for b in bands[1:]:
            cname = f"bmi_{b}"
            beta = float(res.params[cname])
            se = float(res.bse[cname])
            out.append(
                {
                    "model": tag,
                    "bmi_band": b,
                    "n": band_rates[b][0],
                    "positive": band_rates[b][1],
                    "rate_pct": band_rates[b][2],
                    "OR": float(np.exp(beta)),
                    "ci_low": float(np.exp(beta - 1.96 * se)),
                    "ci_high": float(np.exp(beta + 1.96 * se)),
                    "p_value": float(res.pvalues[cname]),
                    "is_ref": False,
                    "converged": converged,
                }
            )
        return out

    or_df = pd.DataFrame(
        _fit_bmi_model("M1: Thô (chỉ BMI)", [])
        + _fit_bmi_model("M2: + Tuổi(13) & Giới", ["AgeCategory", "Sex"])
        + _fit_bmi_model(
            "M3: + Đa biến lâm sàng",
            ["AgeCategory", "Sex", "SmokerStatus", "HadDiabetes", "HadKidneyDisease", "HadCOPD", "GeneralHealth"],
        )
    )
    return strat_df, or_df


def run_median_audit(d_all: pd.DataFrame, all_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Kiểm toán gọn SimpleImputer(median) vs Mean (60k stratified train, 3-fold OOF)."""
    idx60, _ = train_test_split(np.arange(len(d_all)), train_size=60000, stratify=d_all[Y], random_state=42)
    d60 = d_all.iloc[idx60].copy().reset_index(drop=True)
    y60 = d60[Y].to_numpy(dtype=int)

    cc_mask = d60[NUM_6].notna().all(axis=1).to_numpy()
    drop_info = {
        "n_total": int(len(d60)),
        "n_complete_num6": int(cc_mask.sum()),
        "n_dropped": int((~cc_mask).sum()),
        "pct_dropped": float((~cc_mask).mean() * 100.0),
        "prior_complete_pct": float(y60[cc_mask].mean() * 100.0),
        "prior_dropped_pct": float(y60[~cc_mask].mean() * 100.0),
    }

    cat_e2 = [c for c in FEATURES if c not in NUM_2]
    cat_e3 = [c for c in all_cols if c not in NUM_6]
    skf = StratifiedKFold(3, shuffle=True, random_state=42)

    oof_num6 = {"median": np.empty((len(d60), len(NUM_6))), "mean": np.empty((len(d60), len(NUM_6)))}
    oof_ap_scores: dict[tuple[str, str], np.ndarray] = {}

    for tr_i, va_i in skf.split(d60, y60):
        df_tr, df_va = d60.iloc[tr_i], d60.iloc[va_i]
        yt = y60[tr_i]

        enc2 = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        ce2_tr = enc2.fit_transform(df_tr[cat_e2].astype("string").fillna("Missing"))
        ce2_va = enc2.transform(df_va[cat_e2].astype("string").fillna("Missing"))

        enc3 = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        ce3_tr = enc3.fit_transform(df_tr[cat_e3].astype("string").fillna("Missing"))
        ce3_va = enc3.transform(df_va[cat_e3].astype("string").fillna("Missing"))

        x6_tr_raw = df_tr[NUM_6].to_numpy(dtype=np.float64)
        x6_va_raw = df_va[NUM_6].to_numpy(dtype=np.float64)
        x2_tr_raw = df_tr[NUM_2].to_numpy(dtype=np.float64)
        x2_va_raw = df_va[NUM_2].to_numpy(dtype=np.float64)

        for strat in ("median", "mean"):
            imp6 = SimpleImputer(strategy=strat)
            n6_tr = imp6.fit_transform(x6_tr_raw)
            n6_va = imp6.transform(x6_va_raw)
            oof_num6[strat][va_i] = n6_va
            sc6 = StandardScaler()
            clf3 = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(
                np.hstack([sc6.fit_transform(n6_tr), ce3_tr]), yt
            )
            oof_ap_scores.setdefault(("E3_Logistic", strat), np.empty(len(d60)))[va_i] = clf3.predict_proba(
                np.hstack([sc6.transform(n6_va), ce3_va])
            )[:, 1]

            imp2 = SimpleImputer(strategy=strat)
            n2_tr = imp2.fit_transform(x2_tr_raw)
            n2_va = imp2.transform(x2_va_raw)
            sc2 = StandardScaler()
            clf2 = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(
                np.hstack([sc2.fit_transform(n2_tr), ce2_tr]), yt
            )
            oof_ap_scores.setdefault(("E2_Logistic", strat), np.empty(len(d60)))[va_i] = clf2.predict_proba(
                np.hstack([sc2.transform(n2_va), ce2_va])
            )[:, 1]

    e2_med_ap = float(average_precision_score(y60, oof_ap_scores[("E2_Logistic", "median")]))
    e2_mean_ap = float(average_precision_score(y60, oof_ap_scores[("E2_Logistic", "mean")]))
    e3_med_ap = float(average_precision_score(y60, oof_ap_scores[("E3_Logistic", "median")]))
    e3_mean_ap = float(average_precision_score(y60, oof_ap_scores[("E3_Logistic", "mean")]))

    rows = []
    for j, col in enumerate(NUM_6):
        obs = d60[col].dropna().to_numpy(dtype=np.float64)
        obs_sd = float(np.std(obs, ddof=1))
        obs_iqr = float(np.quantile(obs, 0.75) - np.quantile(obs, 0.25))
        miss_pct = float(d60[col].isna().mean() * 100.0)
        imp_med = oof_num6["median"][:, j]
        imp_mean = oof_num6["mean"][:, j]
        ks_med = ks_2samp(obs, imp_med)
        ks_mean = ks_2samp(obs, imp_mean)
        med_sd = float(np.std(imp_med, ddof=1))
        med_iqr = float(np.quantile(imp_med, 0.75) - np.quantile(imp_med, 0.25))
        rows.append(
            {
                "feature": col,
                "missing_pct": miss_pct,
                "n_observed": int(len(obs)),
                "ks_median": float(ks_med.statistic),
                "ks_median_p": float(ks_med.pvalue),
                "ks_mean": float(ks_mean.statistic),
                "obs_sd": obs_sd,
                "median_sd": med_sd,
                "sd_change_pct": (med_sd - obs_sd) / obs_sd * 100.0,
                "obs_iqr": obs_iqr,
                "median_iqr": med_iqr,
                "iqr_change_pct": (med_iqr - obs_iqr) / obs_iqr * 100.0 if obs_iqr > 0 else np.nan,
            }
        )
    # Gắn thông tin tổng hợp kiểm toán AP ở dòng meta-note JSON & cột phụ thống nhất
    audit_df = pd.DataFrame(rows)
    audit_df["e2_ap_median"] = e2_med_ap
    audit_df["e2_ap_mean_minus_median"] = e2_mean_ap - e2_med_ap
    audit_df["e3_ap_median"] = e3_med_ap
    audit_df["e3_ap_mean_minus_median"] = e3_mean_ap - e3_med_ap
    audit_df["complete_case_pct_dropped"] = drop_info["pct_dropped"]

    drop_info.update(
        {
            "e2_ap_median": e2_med_ap,
            "e2_ap_delta_mean_vs_median": e2_mean_ap - e2_med_ap,
            "e3_ap_median": e3_med_ap,
            "e3_ap_delta_mean_vs_median": e3_mean_ap - e3_med_ap,
        }
    )
    return audit_df, drop_info


def make_chart(or_df: pd.DataFrame, audit_df: pd.DataFrame, drop_info: dict) -> None:
    plt.rcParams.update({"axes.unicode_minus": False, "font.family": "DejaVu Sans", "figure.dpi": 130})
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.8), gridspec_kw={"width_ratios": [1.08, 1.0]}, constrained_layout=True)

    # Panel A: Đường cong chữ U/J theo 4 bậc WHO & Missing (M1 -> M3)
    bands_ord = ["<18.5", "18.5-24.9", "25.0-29.9", ">=30.0", "Missing"]
    xb = np.arange(len(bands_ord))
    m_styles = [
        ("M1: Thô (chỉ BMI)", "#C0392B", "-o", -0.14),
        ("M2: + Tuổi(13) & Giới", "#E9A03B", "--s", 0.0),
        ("M3: + Đa biến lâm sàng", "#2A6F97", "-^", 0.14),
    ]
    for m_name, col, fmt, off in m_styles:
        sub = or_df[or_df["model"] == m_name].set_index("bmi_band").reindex(bands_ord)
        ors = sub["OR"].to_numpy()
        yerr_lo = ors - sub["ci_low"].to_numpy()
        yerr_hi = sub["ci_high"].to_numpy() - ors
        axes[0].errorbar(
            xb + off, ors, yerr=[yerr_lo, yerr_hi], fmt=fmt, color=col,
            ecolor=col, elinewidth=1.8, capsize=3.4, markersize=6.4, lw=2.0, label=m_name,
        )
    # Ghi nhãn nổi bật cho nhóm gầy <18.5 để nhấn mạnh cú đảo chiều M2 -> M3
    m2_u = float(or_df.query("model=='M2: + Tuổi(13) & Giới' and bmi_band=='<18.5'")["OR"].iloc[0])
    m3_u = float(or_df.query("model=='M3: + Đa biến lâm sàng' and bmi_band=='<18.5'")["OR"].iloc[0])
    axes[0].annotate(
        f"M2: {m2_u:.2f}", (0.0, m2_u), xytext=(14, 18), textcoords="offset points",
        fontsize=7.3, fontweight="bold", color="#9A6700",
        bbox=dict(facecolor="white", edgecolor="#E9A03B", pad=1.2, alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#E9A03B", lw=0.8),
    )
    axes[0].annotate(
        f"M3: {m3_u:.2f}\n(hết ý nghĩa)", (0.14, m3_u), xytext=(14, -32), textcoords="offset points",
        fontsize=7.3, fontweight="bold", color="#1D4E89",
        bbox=dict(facecolor="white", edgecolor="#2A6F97", pad=1.2, alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#2A6F97", lw=0.8),
    )
    axes[0].axhline(1.0, color="#111827", linestyle="--", lw=1.1)
    axes[0].set_yscale("log")
    axes[0].set_xticks(xb)
    axes[0].set_xticklabels(
        ["Gầy\n(<18,5)", "Chuẩn\n(18,5–24,9)\n[Ref]", "Thừa cân\n(25–29,9)", "Béo phì\n(≥30,0)", "Thiếu BMI"],
        fontsize=8.3, fontweight="bold",
    )
    axes[0].set_ylim(0.60, 2.30)
    axes[0].set_ylabel("Odds Ratio (trục log, 95% CI Wald)")
    axes[0].set_title(
        "(A) Liên hệ BMI 4 bậc WHO với tiền sử bệnh tim (n = 308.077)\nHiệu chỉnh bệnh nền làm mất OR nhóm gầy (<18,5) & thu hẹp béo phì",
        fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="upper left", fontsize=7.9, frameon=True)
    axes[0].grid(axis="y", which="both", linestyle=":", alpha=0.45)

    # Panel B: Kiểm toán điền thiếu trung vị (D_KS và ΔIQR% trên 6 biến số)
    labels_short = {
        "BMI": "BMI",
        "WeightInKilograms": "Weight",
        "HeightInMeters": "Height",
        "PhysicalHealthDays": "PhysDays",
        "MentalHealthDays": "MentDays",
        "SleepHours": "SleepHours",
    }
    sub_b = audit_df.sort_values("ks_median", ascending=True).reset_index(drop=True)
    yb = np.arange(len(sub_b))
    bars = axes[1].barh(yb, sub_b["ks_median"], height=0.58, color="#2A6F97", label="D_KS (SimpleImputer median)")
    for b, row in zip(bars, sub_b.itertuples()):
        iqr_txt = f"ΔIQR {row.iqr_change_pct:+.1f}%" if pd.notna(row.iqr_change_pct) else "ΔIQR —"
        axes[1].text(
            row.ks_median + 0.0018, b.get_y() + b.get_height() / 2,
            f"{row.ks_median:.3f}  |  thiếu {row.missing_pct:.1f}%  |  {iqr_txt}",
            va="center", ha="left", fontsize=7.6, color="#111827",
        )
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([labels_short[f] for f in sub_b["feature"]], fontsize=8.6, fontweight="bold")
    axes[1].set_xlim(0, 0.118)
    axes[1].set_xlabel("Thống kê K-S 2 mẫu (quan sát vs đã điền trung vị OOF)")
    axes[1].set_title(
        f"(B) Kiểm toán điền trung vị (60k train, 3-fold OOF)\n"
        f"Loại dòng thiếu làm mất {drop_info['pct_dropped']:.2f}% (prior {drop_info['prior_complete_pct']:.2f}% vs {drop_info['prior_dropped_pct']:.2f}%)",
        fontweight="bold", fontsize=9.8,
    )
    axes[1].grid(axis="x", linestyle=":", alpha=0.45)

    # Hộp ghi chú ngắn gọn bảo vệ SimpleImputer(median)
    note = (
        f"Kiểm toán AP vs Mean:\n"
        f"• E2 Logistic: ΔAP = {drop_info['e2_ap_delta_mean_vs_median']:+.5f}\n"
        f"• E3 Logistic: ΔAP = {drop_info['e3_ap_delta_mean_vs_median']:+.5f}\n"
        f"→ Giữ SimpleImputer(median)"
    )
    axes[1].text(
        0.97, 0.10, note, transform=axes[1].transAxes,
        ha="right", va="bottom", fontsize=7.4, color="#1F2937",
        bbox=dict(facecolor="#F1F5F9", edgecolor="#94A3B8", pad=4.0, alpha=0.95),
    )

    fig.suptitle(
        "Hình 01 — Phân tầng BMI 4 bậc WHO & Kiểm toán điền thiếu trung vị (BRFSS 2022, train)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig01_bmi_and_missing_audit.png", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    d, cols = get_data()
    ids = pd.read_csv(ROOT / "data/splits/split.csv")
    tr_ids = ids.loc[ids["split"] == "train", "row_id"]
    cc_raw = pd.read_parquet(ROOT / "data/processed/survey.parquet", columns=["row_id", "is_complete_case"])
    assert cc_raw["row_id"].is_unique
    is_cc = cc_raw.set_index("row_id").loc[tr_ids, "is_complete_case"]
    assert len(is_cc) == len(d)

    print("[01] Phân tầng BMI & hồi quy 4 bậc WHO (308.077 train)...", flush=True)
    strat_df, or_df = run_bmi_analysis(d, is_cc)
    strat_df.to_csv(OUT_DIR / "bmi_stratified.csv", index=False)
    or_df.to_csv(OUT_DIR / "bmi_who_4band_or.csv", index=False)

    print("[01] Kiểm toán gọn SimpleImputer(median) vs Mean (60k train, 3-fold)...", flush=True)
    audit_df, drop_info = run_median_audit(d, cols)
    audit_df.to_csv(OUT_DIR / "missing_median_audit.csv", index=False)

    print("[01] Xuất fig01_bmi_and_missing_audit.png...", flush=True)
    make_chart(or_df, audit_df, drop_info)

    elapsed = perf_counter() - t0
    print(f"[01] DONE in {elapsed:.1f}s", flush=True)
    return {
        "module": "refined_eda",
        "elapsed_seconds": round(elapsed, 2),
        "drop_complete_case_num6": drop_info,
        "outputs": [
            "bmi_stratified.csv",
            "bmi_who_4band_or.csv",
            "missing_median_audit.csv",
            "fig01_bmi_and_missing_audit.png",
        ],
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
