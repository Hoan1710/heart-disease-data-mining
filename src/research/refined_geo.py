"""Module 05 — Phân cấp khái niệm địa lý (54 State -> 5 vùng US Census) & Lấy mẫu cụm
(GroupKFold theo State / Leave-One-Region-Out).

Chỉ sử dụng tập TRAIN (308.077 dòng, 27.826 ca dương = 9,03%).
Không đọc validation/test. Không chỉnh sửa đầu ra cũ của các đợt 1.0–1.2.

Đầu ra (thư mục outputs/research/refined/):
  - state_rates_standardized.csv        : Tỷ lệ thô & chuẩn hóa 26 tầng Tuổi(13) x Giới cho 54 bang
  - region_rollup_and_or.csv            : Roll-up 5 vùng kèm hồi quy Logistic M1 -> M2 -> M3
  - state_ablation_shap.csv             : Giải mã ảo giác SHAP của State (54 bang vs 5 vùng vs bỏ State vs hoán vị giả)
  - geographic_cv_comparison.csv        : StratifiedKFold(3) vs GroupKFold(3, State) vs Leave-One-Region-Out
  - fig07_state_hierarchy_and_geo_cv.png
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from statsmodels.stats.proportion import proportion_confint
from threadpoolctl import threadpool_limits

from src.analysis.discover import get_data
from src.common import AGES, FEATURES, OUT, Y
from src.research.models import design, encode

OUT_DIR = OUT / "research" / "refined"

STATE_TO_REGION: dict[str, str] = {
    # Northeast (9)
    "Connecticut": "Northeast",
    "Maine": "Northeast",
    "Massachusetts": "Northeast",
    "New Hampshire": "Northeast",
    "New Jersey": "Northeast",
    "New York": "Northeast",
    "Pennsylvania": "Northeast",
    "Rhode Island": "Northeast",
    "Vermont": "Northeast",
    # Midwest (12)
    "Illinois": "Midwest",
    "Indiana": "Midwest",
    "Iowa": "Midwest",
    "Kansas": "Midwest",
    "Michigan": "Midwest",
    "Minnesota": "Midwest",
    "Missouri": "Midwest",
    "Nebraska": "Midwest",
    "North Dakota": "Midwest",
    "Ohio": "Midwest",
    "South Dakota": "Midwest",
    "Wisconsin": "Midwest",
    # South (17)
    "Alabama": "South",
    "Arkansas": "South",
    "Delaware": "South",
    "District of Columbia": "South",
    "Florida": "South",
    "Georgia": "South",
    "Kentucky": "South",
    "Louisiana": "South",
    "Maryland": "South",
    "Mississippi": "South",
    "North Carolina": "South",
    "Oklahoma": "South",
    "South Carolina": "South",
    "Tennessee": "South",
    "Texas": "South",
    "Virginia": "South",
    "West Virginia": "South",
    # West (13)
    "Alaska": "West",
    "Arizona": "West",
    "California": "West",
    "Colorado": "West",
    "Hawaii": "West",
    "Idaho": "West",
    "Montana": "West",
    "Nevada": "West",
    "New Mexico": "West",
    "Oregon": "West",
    "Utah": "West",
    "Washington": "West",
    "Wyoming": "West",
    # Territories (3)
    "Guam": "Territories",
    "Puerto Rico": "Territories",
    "Virgin Islands": "Territories",
}

REGION_ORDER = ["West", "Northeast", "Midwest", "South", "Territories"]
REGION_VI = {
    "West": "West\n(Miền Tây)",
    "Northeast": "Northeast\n(Đông Bắc)",
    "Midwest": "Midwest\n(Trung Tây)",
    "South": "South\n(Miền Nam)",
    "Territories": "Territories\n(Lãnh thổ)",
}


def _wilson_pct(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return k / n * 100.0, float(lo) * 100.0, float(hi) * 100.0


def _bmi_band(series: pd.Series) -> pd.Series:
    out = pd.Series("Missing", index=series.index, dtype="object")
    v = series.to_numpy(dtype=np.float64)
    out.iloc[np.where(v < 18.5)[0]] = "<18.5"
    out.iloc[np.where((v >= 18.5) & (v < 25.0))[0]] = "18.5-24.9"
    out.iloc[np.where((v >= 25.0) & (v < 30.0))[0]] = "25.0-29.9"
    out.iloc[np.where(v >= 30.0)[0]] = ">=30.0"
    return out


def _direct_std_table(df_all: pd.DataFrame, group_col: str) -> pd.DataFrame:
    sub = df_all.dropna(subset=["AgeCategory", "Sex", group_col]).copy()
    sub["_stratum"] = sub["AgeCategory"].astype(str) + "|" + sub["Sex"].astype(str)
    w_all = sub["_stratum"].value_counts(normalize=True)
    assert abs(float(w_all.sum()) - 1.0) < 1e-10
    assert len(w_all) == 26, f"Expected 26 strata, got {len(w_all)}"

    rows = []
    for g_val, g_df in df_all.groupby(group_col, observed=True):
        n_tot = len(g_df)
        k_tot = int(g_df[Y].sum())
        r_crude, lo_c, hi_c = _wilson_pct(k_tot, n_tot)
        age65_pct = float(g_df["AgeCategory"].isin(AGES[9:]).mean() * 100.0) if g_df["AgeCategory"].notna().any() else np.nan

        g_sub = sub[sub[group_col] == g_val]
        grp_st = g_sub.groupby("_stratum")[Y].agg(["count", "mean"])
        common_st = grp_st.index.intersection(w_all.index)
        w_cov = float(w_all.loc[common_st].sum())
        n_missing_strata = int(26 - len(common_st))
        if w_cov > 0:
            w_norm = w_all.loc[common_st] / w_cov
            p_s = grp_st.loc[common_st, "mean"]
            n_s = grp_st.loc[common_st, "count"]
            r_std = float((w_norm * p_s).sum()) * 100.0
            var_std = float(((w_norm ** 2) * p_s * (1.0 - p_s) / n_s).sum())
            se_std = np.sqrt(var_std) * 100.0
            std_lo, std_hi = max(0.0, r_std - 1.96 * se_std), min(100.0, r_std + 1.96 * se_std)
            min_cell = int(n_s.min())
        else:
            r_std, std_lo, std_hi, min_cell = np.nan, np.nan, np.nan, 0

        rows.append(
            {
                group_col: str(g_val),
                "n_total": int(n_tot),
                "positive": int(k_tot),
                "crude_rate_pct": r_crude,
                "crude_ci_low": lo_c,
                "crude_ci_high": hi_c,
                "age65_pct": age65_pct,
                "n_age_sex_complete": int(len(g_sub)),
                "std_rate_pct": r_std,
                "std_ci_low": std_lo,
                "std_ci_high": std_hi,
                "diff_std_minus_crude_pp": r_std - r_crude,
                "n_missing_strata": n_missing_strata,
                "min_stratum_n": min_cell,
            }
        )
    out = pd.DataFrame(rows)
    if group_col == "State":
        out["Region"] = out["State"].map(STATE_TO_REGION)
    return out


def run_rollup(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    state_df = _direct_std_table(d, "State").sort_values("std_rate_pct", ascending=False).reset_index(drop=True)
    reg_base = _direct_std_table(d, "Region").set_index("Region")

    df = d.copy()
    df["bmi_band"] = _bmi_band(df["BMI"])

    def _fit_region_logit(tag: str, cov_cols: list[str]) -> pd.DataFrame:
        r_dum = pd.get_dummies(
            pd.Categorical(df["Region"], categories=REGION_ORDER),
            prefix="reg", drop_first=True, dtype=float,
        )
        parts = [r_dum.reset_index(drop=True)]
        for c in cov_cols:
            s = df[c].astype("string").fillna("Missing")
            if c == "AgeCategory":
                cats = [a for a in AGES if a in set(s)] + (["Missing"] if "Missing" in set(s) else [])
                s_cat = pd.Categorical(s, categories=cats)
            elif c == "Sex":
                cats = ["Female", "Male"] + (["Missing"] if "Missing" in set(s) else [])
                s_cat = pd.Categorical(s, categories=cats)
            elif c == "bmi_band":
                cats = ["18.5-24.9", "<18.5", "25.0-29.9", ">=30.0", "Missing"]
                s_cat = pd.Categorical(s, categories=cats)
            else:
                s_cat = pd.Categorical(s)
            parts.append(pd.get_dummies(s_cat, prefix=c, drop_first=True, dtype=float).reset_index(drop=True))
        X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
        yv = df[Y].reset_index(drop=True).astype(int)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = sm.Logit(yv, X).fit(disp=False, maxiter=200)
        conv = bool(res.mle_retvals.get("converged", True))
        assert conv, f"Region logit did not converge for {tag}"

        out_rows = []
        for reg in REGION_ORDER:
            br = reg_base.loc[reg]
            if reg == "West":
                or_v, lo_v, hi_v, p_v, is_ref = 1.0, 1.0, 1.0, np.nan, True
            else:
                cn = f"reg_{reg}"
                b = float(res.params[cn])
                se = float(res.bse[cn])
                or_v, lo_v, hi_v, p_v, is_ref = (
                    float(np.exp(b)),
                    float(np.exp(b - 1.96 * se)),
                    float(np.exp(b + 1.96 * se)),
                    float(res.pvalues[cn]),
                    False,
                )
            out_rows.append(
                {
                    "model": tag,
                    "Region": reg,
                    "n_total": int(br["n_total"]),
                    "positive": int(br["positive"]),
                    "age65_pct": float(br["age65_pct"]),
                    "crude_rate_pct": float(br["crude_rate_pct"]),
                    "std_rate_pct": float(br["std_rate_pct"]),
                    "std_ci_low": float(br["std_ci_low"]),
                    "std_ci_high": float(br["std_ci_high"]),
                    "OR": or_v,
                    "ci_low": lo_v,
                    "ci_high": hi_v,
                    "p_value": p_v,
                    "is_ref": is_ref,
                    "converged": conv,
                }
            )
        return pd.DataFrame(out_rows)

    reg_or = pd.concat(
        [
            _fit_region_logit("M1: Thô (chỉ Vùng)", []),
            _fit_region_logit("M2: + Tuổi(13) & Giới", ["AgeCategory", "Sex"]),
            _fit_region_logit(
                "M3: + Đa biến lâm sàng",
                ["AgeCategory", "Sex", "SmokerStatus", "HadDiabetes", "HadKidneyDisease", "HadCOPD", "GeneralHealth", "bmi_band"],
            ),
        ],
        ignore_index=True,
    )
    return state_df, reg_or


def _eval_logistic_with_geo_shap(
    x_enc: pd.DataFrame,
    y_vec: np.ndarray,
    feat_cols: list[str],
    geo_col: str | None,
    splitter,
    groups: np.ndarray | None = None,
) -> dict:
    oof_p = np.empty(len(y_vec), dtype=np.float64)
    tr_aps, cv_aps, cv_aucs, cv_briers, n_ohe_list = [], [], [], [], []
    geo_shap_oof = np.zeros(len(y_vec), dtype=np.float64) if geo_col else None
    all_shap_sum = np.zeros(len(feat_cols), dtype=np.float64) if geo_col else None

    split_iter = splitter.split(x_enc, y_vec, groups) if groups is not None else splitter.split(x_enc, y_vec)
    for tr_i, va_i in split_iter:
        ztr, zva, names = design(x_enc.iloc[tr_i], x_enc.iloc[va_i], feat_cols)
        n_ohe_list.append(int(ztr.shape[1]))
        yt, yv = y_vec[tr_i], y_vec[va_i]
        clf = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(ztr, yt)
        pt = clf.predict_proba(ztr)[:, 1]
        pv = clf.predict_proba(zva)[:, 1]
        oof_p[va_i] = pv
        tr_aps.append(float(average_precision_score(yt, pt)))
        cv_aps.append(float(average_precision_score(yv, pv)))
        cv_aucs.append(float(roc_auc_score(yv, pv)))
        cv_briers.append(float(brier_score_loss(yv, pv)))

        if geo_col:
            w = clf.coef_[0]
            mu = np.asarray(ztr.mean(axis=0)).ravel()
            for fi, fc in enumerate(feat_cols):
                ii = names == fc
                phi_f = np.asarray(zva[:, ii] @ w[ii]).ravel() - float(mu[ii] @ w[ii])
                all_shap_sum[fi] += float(np.abs(phi_f).sum())
                if fc == geo_col:
                    geo_shap_oof[va_i] = phi_f

    out = {
        "n_ohe_mean": float(np.mean(n_ohe_list)),
        "train_AP_mean": float(np.mean(tr_aps)),
        "cv_AP_mean": float(np.mean(cv_aps)),
        "cv_AP_sd": float(np.std(cv_aps, ddof=1)) if len(cv_aps) > 1 else 0.0,
        "oof_AP": float(average_precision_score(y_vec, oof_p)),
        "oof_AUC": float(roc_auc_score(y_vec, oof_p)),
        "oof_Brier": float(brier_score_loss(y_vec, oof_p)),
        "gap_AP": float(np.mean(tr_aps) - np.mean(cv_aps)),
    }
    if geo_col:
        mean_abs_all = all_shap_sum / len(y_vec)
        gi = feat_cols.index(geo_col)
        order = np.argsort(-mean_abs_all)
        out["geo_mean_abs_shap"] = float(mean_abs_all[gi])
        out["geo_shap_rank"] = int(np.flatnonzero(order == gi)[0] + 1)
        out["geo_shap_max_abs"] = float(np.abs(geo_shap_oof).max())
    else:
        out["geo_mean_abs_shap"] = np.nan
        out["geo_shap_rank"] = np.nan
        out["geo_shap_max_abs"] = np.nan
    return out


def run_state_ablation_shap(d: pd.DataFrame, all_cols: list[str]) -> pd.DataFrame:
    base_no_state = [c for c in all_cols if c != "State"]
    d_aug = d.copy()
    d_aug["ShuffledState"] = np.random.default_rng(42).permutation(d_aug["State"].to_numpy())
    x_all = encode(d_aug, all_cols + ["Region", "ShuffledState"])
    y_all = d_aug[Y].to_numpy(dtype=int)

    idx60, _ = train_test_split(np.arange(len(y_all)), train_size=60000, stratify=y_all, random_state=42)
    x60 = x_all.iloc[idx60].reset_index(drop=True)
    y60 = y_all[idx60]
    skf3 = StratifiedKFold(3, shuffle=True, random_state=42)

    configs = [
        ("E3_Full_54States", all_cols, "State"),
        ("E3_Rollup_5Regions", base_no_state + ["Region"], "Region"),
        ("E3_NoState", base_no_state, None),
        ("E3_ShuffledState", base_no_state + ["ShuffledState"], "ShuffledState"),
    ]
    rows = []
    for scale_tag, x_use, y_use in [("train_60k", x60, y60), ("train_308k", x_all, y_all)]:
        for cname, fcols, gcol in configs:
            ts = perf_counter()
            res = _eval_logistic_with_geo_shap(x_use, y_use, fcols, gcol, skf3)
            rows.append(
                {
                    "scale": scale_tag,
                    "config": cname,
                    "n_total": int(len(y_use)),
                    "n_features": int(len(fcols)),
                    "n_ohe_cols": float(res["n_ohe_mean"]),
                    "train_AP_mean": res["train_AP_mean"],
                    "cv_AP_mean": res["cv_AP_mean"],
                    "cv_AP_sd": res["cv_AP_sd"],
                    "oof_AP": res["oof_AP"],
                    "oof_AUC": res["oof_AUC"],
                    "oof_Brier": res["oof_Brier"],
                    "gap_AP": res["gap_AP"],
                    "geo_mean_abs_shap": res["geo_mean_abs_shap"],
                    "geo_shap_rank": res["geo_shap_rank"],
                    "geo_shap_max_abs": res["geo_shap_max_abs"],
                    "seconds": round(perf_counter() - ts, 2),
                }
            )
    return pd.DataFrame(rows)


def run_geo_cv(d: pd.DataFrame, all_cols: list[str]) -> pd.DataFrame:
    """So sánh StratifiedKFold(3) vs GroupKFold(3, State) vs Leave-One-Region-Out (308k)."""
    base_no_state = [c for c in all_cols if c != "State"]
    x_all = encode(d, all_cols + ["Region"])
    y_all = d[Y].to_numpy(dtype=int)
    states = d["State"].astype(str).to_numpy()
    regions = d["Region"].astype(str).to_numpy()

    model_defs = [
        ("E2_Logistic (8 biến)", FEATURES),
        ("E3_Rollup_5Regions", base_no_state + ["Region"]),
        ("E3_Full_54States", all_cols),
    ]
    skf3 = StratifiedKFold(3, shuffle=True, random_state=42)
    gkf3 = GroupKFold(n_splits=3)

    rows = []
    for mname, fcols in model_defs:
        r_skf = _eval_logistic_with_geo_shap(x_all, y_all, fcols, None, skf3)
        rows.append(
            {
                "model": mname,
                "cv_scheme": "StratifiedKFold_3",
                "heldout_region": "All_OOF",
                "n_eval": int(len(y_all)),
                "positive": int(y_all.sum()),
                "prior": float(y_all.mean()),
                "AP": r_skf["oof_AP"],
                "AUC": r_skf["oof_AUC"],
                "Brier": r_skf["oof_Brier"],
                "gap_AP": r_skf["gap_AP"],
            }
        )
        r_gkf = _eval_logistic_with_geo_shap(x_all, y_all, fcols, None, gkf3, groups=states)
        rows.append(
            {
                "model": mname,
                "cv_scheme": "GroupKFold_3_State",
                "heldout_region": "All_OOF",
                "n_eval": int(len(y_all)),
                "positive": int(y_all.sum()),
                "prior": float(y_all.mean()),
                "AP": r_gkf["oof_AP"],
                "AUC": r_gkf["oof_AUC"],
                "Brier": r_gkf["oof_Brier"],
                "gap_AP": r_gkf["gap_AP"],
            }
        )
        oof_loro = np.empty(len(y_all), dtype=np.float64)
        for rg in REGION_ORDER:
            va_m = regions == rg
            tr_i, va_i = np.flatnonzero(~va_m), np.flatnonzero(va_m)
            ztr, zva, _ = design(x_all.iloc[tr_i], x_all.iloc[va_i], fcols)
            clf = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(ztr, y_all[tr_i])
            pv = clf.predict_proba(zva)[:, 1]
            oof_loro[va_i] = pv
            rows.append(
                {
                    "model": mname,
                    "cv_scheme": "LeaveOneRegionOut",
                    "heldout_region": rg,
                    "n_eval": int(va_m.sum()),
                    "positive": int(y_all[va_m].sum()),
                    "prior": float(y_all[va_m].mean()),
                    "AP": float(average_precision_score(y_all[va_m], pv)),
                    "AUC": float(roc_auc_score(y_all[va_m], pv)),
                    "Brier": float(brier_score_loss(y_all[va_m], pv)),
                    "gap_AP": np.nan,
                }
            )
        rows.append(
            {
                "model": mname,
                "cv_scheme": "LeaveOneRegionOut",
                "heldout_region": "All_OOF",
                "n_eval": int(len(y_all)),
                "positive": int(y_all.sum()),
                "prior": float(y_all.mean()),
                "AP": float(average_precision_score(y_all, oof_loro)),
                "AUC": float(roc_auc_score(y_all, oof_loro)),
                "Brier": float(brier_score_loss(y_all, oof_loro)),
                "gap_AP": np.nan,
            }
        )
    return pd.DataFrame(rows)


def make_chart(abl_df: pd.DataFrame, cv_df: pd.DataFrame) -> None:
    plt.rcParams.update({"axes.unicode_minus": False, "font.family": "DejaVu Sans", "figure.dpi": 130})
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.9), gridspec_kw={"width_ratios": [1.02, 1.12]}, constrained_layout=True)

    # Panel A: Giải mã ảo giác State #6 SHAP
    sub_60 = abl_df[abl_df["scale"] == "train_60k"].set_index("config")
    sub_308 = abl_df[abl_df["scale"] == "train_308k"].set_index("config")
    cfgs = ["E3_Full_54States", "E3_Rollup_5Regions", "E3_ShuffledState", "E3_NoState"]
    c_lbls = ["54 bang\n(gốc)", "5 vùng\n(Roll-up)", "State giả\n(hoán vị)", "Bỏ hẳn\nState"]
    xc = np.arange(len(cfgs))
    wc = 0.34
    base60 = float(sub_60.loc["E3_NoState", "oof_AP"])
    base308 = float(sub_308.loc["E3_NoState", "oof_AP"])
    d60 = [(float(sub_60.loc[c, "oof_AP"]) - base60) * 1000.0 for c in cfgs]
    d308 = [(float(sub_308.loc[c, "oof_AP"]) - base308) * 1000.0 for c in cfgs]

    g1 = axes[0].bar(xc - wc / 2, d60, width=wc, color="#7FB3D5", label="ΔAP (×1.000) · 60k train")
    g2 = axes[0].bar(xc + wc / 2, d308, width=wc, color="#2A6F97", label="ΔAP (×1.000) · 308k train")
    for bg in (g1, g2):
        for bar in bg:
            v = bar.get_height()
            off = 0.14 if v >= 0 else -0.14
            va = "bottom" if v >= 0 else "top"
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.1f}",
                ha="center", va=va, fontsize=7.2, fontweight="bold", color="#111827",
            )
    for i, c in enumerate(cfgs[:3]):
        sh60 = float(sub_60.loc[c, "geo_mean_abs_shap"])
        rk60 = int(sub_60.loc[c, "geo_shap_rank"])
        axes[0].text(
            i, min(min(d60), min(d308)) - 1.15,
            f"SHAP 60k:\n{sh60:.3f} (#{rk60})",
            ha="center", va="top", fontsize=7.0, color="#1F2937",
            bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", pad=1.6),
        )
    axes[0].axhline(0.0, color="#111827", linestyle="--", lw=1.0)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(c_lbls, fontsize=8.6, fontweight="bold")
    axes[0].set_ylim(min(min(d60), min(d308)) - 3.6, max(max(d60), max(d308)) + 1.9)
    axes[0].set_ylabel("ΔAP (× 1.000) so với bỏ hẳn State (E3_NoState)")
    axes[0].set_title(
        "(A) Giải mã ảo giác SHAP của State (54 mức)\nState hoán vị ngẫu nhiên vẫn đạt SHAP 0,112 (#7)!",
        fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="upper right", fontsize=7.8, frameon=True)
    axes[0].grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Leave-One-Region-Out theo từng vùng (ROC-AUC & AP) — nổi bật điểm mù Territories
    loro = cv_df[(cv_df["cv_scheme"] == "LeaveOneRegionOut") & (cv_df["heldout_region"] != "All_OOF")].copy()
    e2_l = loro[loro["model"] == "E2_Logistic (8 biến)"].set_index("heldout_region").reindex(REGION_ORDER)
    e3_l = loro[loro["model"] == "E3_Rollup_5Regions"].set_index("heldout_region").reindex(REGION_ORDER)
    xr = np.arange(len(REGION_ORDER))
    wr = 0.20

    series_b = [
        (e2_l["AUC"].to_numpy(), "#7FB3D5", "E2 8 biến · ROC-AUC"),
        (e3_l["AUC"].to_numpy(), "#2A6F97", "E3 5 vùng · ROC-AUC"),
        (e2_l["AP"].to_numpy(), "#F4A261", "E2 8 biến · AP"),
        (e3_l["AP"].to_numpy(), "#C0392B", "E3 5 vùng · AP"),
    ]
    for idx_b, (vals, col, lbl) in enumerate(series_b):
        bars = axes[1].bar(xr + (idx_b - 1.5) * wr, vals, width=wr, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2, v + 0.014, f"{v:.3f}",
                ha="center", va="bottom", fontsize=6.4, rotation=90, color="#111827",
            )
    axes[1].axvspan(3.5, 4.5, color="#FEE2E2", alpha=0.45, zorder=0, label="Điểm mù địa lý (2,1% mẫu)")
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels([REGION_VI[r] for r in REGION_ORDER], fontsize=8.3, fontweight="bold")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_ylabel("Điểm số ngoài vùng (vùng đánh giá bị loại khỏi tập học)")
    axes[1].set_title(
        "(B) Cluster Sampling: Leave-One-Region-Out (308k train)\nBền trên 4 vùng đất liền, sụt 5–6 điểm AUC ở Territories",
        fontweight="bold", fontsize=9.8,
    )
    axes[1].legend(loc="lower left", fontsize=7.4, frameon=True, ncol=2)
    axes[1].grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Hình 07 — Phân cấp khái niệm 54 bang → 5 vùng & Kiểm định Cluster Sampling theo địa lý (train)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig07_state_hierarchy_and_geo_cv.png", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    d, all_cols = get_data()
    obs_states = set(d["State"].dropna().unique())
    assert obs_states == set(STATE_TO_REGION.keys()), "State mapping mismatch!"
    assert d["State"].isna().sum() == 0, "Unexpected missing State values!"
    d["Region"] = d["State"].map(STATE_TO_REGION)

    print("[05] Roll-up 54 bang -> 5 vùng US Census & hồi quy M1 -> M3...", flush=True)
    state_df, reg_or = run_rollup(d)
    state_df.to_csv(OUT_DIR / "state_rates_standardized.csv", index=False)
    reg_or.to_csv(OUT_DIR / "region_rollup_and_or.csv", index=False)

    print("[05] Kiểm định ảo giác SHAP của biến State (60k & 308k)...", flush=True)
    abl_df = run_state_ablation_shap(d, all_cols)
    abl_df.to_csv(OUT_DIR / "state_ablation_shap.csv", index=False)

    print("[05] So sánh StratifiedKFold(3) vs GroupKFold(3, State) vs Leave-One-Region-Out...", flush=True)
    cv_df = run_geo_cv(d, all_cols)
    cv_df.to_csv(OUT_DIR / "geographic_cv_comparison.csv", index=False)

    print("[05] Xuất fig07_state_hierarchy_and_geo_cv.png...", flush=True)
    make_chart(abl_df, cv_df)

    elapsed = perf_counter() - t0
    sub60 = abl_df[abl_df["scale"] == "train_60k"].set_index("config")
    print(f"[05] DONE in {elapsed:.1f}s", flush=True)
    return {
        "module": "refined_geo",
        "elapsed_seconds": round(elapsed, 2),
        "n_states": int(len(obs_states)),
        "n_regions": len(REGION_ORDER),
        "state_shap_60k_check": {
            "full_54states_shap": float(sub60.loc["E3_Full_54States", "geo_mean_abs_shap"]),
            "full_54states_rank": int(sub60.loc["E3_Full_54States", "geo_shap_rank"]),
            "shuffled_shap": float(sub60.loc["E3_ShuffledState", "geo_mean_abs_shap"]),
            "shuffled_rank": int(sub60.loc["E3_ShuffledState", "geo_shap_rank"]),
            "rollup_5regions_shap": float(sub60.loc["E3_Rollup_5Regions", "geo_mean_abs_shap"]),
            "rollup_5regions_rank": int(sub60.loc["E3_Rollup_5Regions", "geo_shap_rank"]),
        },
        "outputs": [
            "state_rates_standardized.csv",
            "region_rollup_and_or.csv",
            "state_ablation_shap.csv",
            "geographic_cv_comparison.csv",
            "fig07_state_hierarchy_and_geo_cv.png",
        ],
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
