"""Module 04 — Kiểm chứng trung thực (Learning Curve, bẫy rò rỉ ROS) & Diễn giải Subgroup SHAP.

Chỉ sử dụng tập TRAIN (308.077 dòng cho Learning Curve Logistic; 60.000 dòng phân tầng
cho ROS leakage & Subgroup SHAP, 3-fold StratifiedKFold seed 42).
Không mở validation/test. Không chỉnh sửa tệp tracked của repo.

Đầu ra (thư mục outputs/research/refined/):
  - learning_curve_logistic.csv     : E2_Logistic & E3_Logistic (5k -> 308.077)
  - ros_leakage_logistic.csv        : No_Resampling vs ROS_Inside_Fold vs ROS_Before_CV_Leak (E3_Logistic)
  - subgroup_metrics_oof.csv        : Hiệu năng phân nhóm Overall/Sex/Age3 (E2_Log, E2_RF, E3_Log)
  - subgroup_shap_and_young_fn.csv  : Subgroup SHAP (E2/E3 Log 60k + E2_RF TreeExplainer) & TP vs FN 18-44
  - fig05_learning_curve_and_ros.png
  - fig06_subgroup_shap_young_fn.png
"""

from __future__ import annotations

import gc
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src.analysis.discover import get_data
from src.common import FEATURES, OUT, Y, age3
from src.research.models import design, encode

OUT_DIR = OUT / "research" / "refined"
N_GRID = [5000, 15000, 30000, 60000, 150000, 308077]
NUM_2 = ["BMI", "SleepHours"]
RF_PARAMS = dict(n_estimators=200, max_depth=16, min_samples_leaf=30, random_state=42, n_jobs=2)


def _best_f2_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, scores)
    p, r = prec[:-1], rec[:-1]
    denom = 4.0 * p + r
    f2 = np.divide(5.0 * p * r, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)
    return float(thr[int(np.argmax(f2))])


def _ros_indices(yv: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos_i = np.flatnonzero(yv == 1)
    neg_i = np.flatnonzero(yv == 0)
    extra = rng.choice(pos_i, size=len(neg_i) - len(pos_i), replace=True)
    return np.concatenate([neg_i, pos_i, extra])


def _subgroup_metrics(meta: pd.DataFrame, y_true: np.ndarray, scores: np.ndarray, thr: float, model_name: str) -> list[dict]:
    rows = []
    masks = {
        "Overall": np.ones(len(meta), dtype=bool),
        "Female": (meta["Sex"] == "Female").to_numpy(),
        "Male": (meta["Sex"] == "Male").to_numpy(),
        "18-44": (meta["age3"] == "18-44").to_numpy(),
        "45-64": (meta["age3"] == "45-64").to_numpy(),
        "65+": (meta["age3"] == "65+").to_numpy(),
    }
    for sg, m in masks.items():
        yy, ss = y_true[m], scores[m]
        pred = (ss >= thr).astype(int)
        tp = int(((pred == 1) & (yy == 1)).sum())
        fp = int(((pred == 1) & (yy == 0)).sum())
        tn = int(((pred == 0) & (yy == 0)).sum())
        fn = int(((pred == 0) & (yy == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) > 0 else 0.0
        rows.append(
            {
                "model": model_name,
                "subgroup": sg,
                "threshold": thr,
                "n": int(len(yy)),
                "positive": int(yy.sum()),
                "prior": float(yy.mean()),
                "AP": float(average_precision_score(yy, ss)),
                "AUC": float(roc_auc_score(yy, ss)),
                "Brier": float(brier_score_loss(yy, ss)),
                "precision": float(prec),
                "recall": float(rec),
                "F2": float(f2),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
            }
        )
    return rows


def _subgroup_shap_rows(phi_df: pd.DataFrame, meta: pd.DataFrame, model_name: str, unit: str) -> list[dict]:
    rows = []
    masks = {
        "Overall": np.ones(len(meta), dtype=bool),
        "Female": (meta["Sex"] == "Female").to_numpy(),
        "Male": (meta["Sex"] == "Male").to_numpy(),
        "18-44": (meta["age3"] == "18-44").to_numpy(),
        "45-64": (meta["age3"] == "45-64").to_numpy(),
        "65+": (meta["age3"] == "65+").to_numpy(),
    }
    for sg, m in masks.items():
        sub = phi_df.loc[m]
        mean_abs = sub.abs().mean()
        mean_sig = sub.mean()
        for rk, feat in enumerate(mean_abs.sort_values(ascending=False).index.tolist(), 1):
            rows.append(
                {
                    "record_type": "subgroup_shap",
                    "model": model_name,
                    "subgroup": sg,
                    "feature": feat,
                    "unit": unit,
                    "n": int(m.sum()),
                    "rank": rk,
                    "mean_abs_shap": float(mean_abs[feat]),
                    "mean_signed_shap": float(mean_sig[feat]),
                    "n_TP": np.nan,
                    "n_FN": np.nan,
                    "n_TN": np.nan,
                    "mean_shap_TP": np.nan,
                    "mean_shap_FN": np.nan,
                    "mean_shap_TN": np.nan,
                    "diff_TP_minus_FN": np.nan,
                }
            )
    return rows


def run_learning_curve(x_enc_all: pd.DataFrame, y_all: np.ndarray, all_cols: list[str], skf: StratifiedKFold) -> pd.DataFrame:
    rows = []
    for n_sz in N_GRID:
        if n_sz < len(y_all):
            sub_idx, _ = train_test_split(np.arange(len(y_all)), train_size=n_sz, stratify=y_all, random_state=42)
        else:
            sub_idx = np.arange(len(y_all))
        xs = x_enc_all.iloc[sub_idx].reset_index(drop=True)
        ys = y_all[sub_idx]

        fold_metrics = {"E2_Logistic": [], "E3_Logistic": []}
        for tr_i, va_i in skf.split(xs, ys):
            a, b = xs.iloc[tr_i], xs.iloc[va_i]
            yt, yv = ys[tr_i], ys[va_i]
            for mname, feat_cols in (("E2_Logistic", FEATURES), ("E3_Logistic", all_cols)):
                ztr, zva, _ = design(a, b, feat_cols)
                ts = perf_counter()
                clf = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(ztr, yt)
                pt = clf.predict_proba(ztr)[:, 1]
                pv = clf.predict_proba(zva)[:, 1]
                fold_metrics[mname].append((
                    average_precision_score(yt, pt),
                    average_precision_score(yv, pv),
                    roc_auc_score(yt, pt),
                    roc_auc_score(yv, pv),
                    brier_score_loss(yv, pv),
                    perf_counter() - ts,
                ))
        for mname, vals in fold_metrics.items():
            arr = np.asarray(vals, dtype=np.float64)
            rows.append(
                {
                    "model": mname,
                    "n_total": int(n_sz),
                    "n_train_per_fold": int(round(n_sz * 2 / 3)),
                    "train_AP_mean": float(arr[:, 0].mean()),
                    "train_AP_sd": float(arr[:, 0].std(ddof=1)),
                    "cv_AP_mean": float(arr[:, 1].mean()),
                    "cv_AP_sd": float(arr[:, 1].std(ddof=1)),
                    "gap_AP": float(arr[:, 0].mean() - arr[:, 1].mean()),
                    "train_AUC_mean": float(arr[:, 2].mean()),
                    "cv_AUC_mean": float(arr[:, 3].mean()),
                    "gap_AUC": float(arr[:, 2].mean() - arr[:, 3].mean()),
                    "cv_Brier_mean": float(arr[:, 4].mean()),
                    "seconds_mean": float(arr[:, 5].mean()),
                }
            )
    gc.collect()
    return pd.DataFrame(rows)


def run_ros_leakage(x60: pd.DataFrame, y60: np.ndarray, all_cols: list[str], skf: StratifiedKFold) -> pd.DataFrame:
    oof_no = np.empty(len(y60))
    oof_in = np.empty(len(y60))
    for f_id, (tr_i, va_i) in enumerate(skf.split(x60, y60), 1):
        ztr, zva, _ = design(x60.iloc[tr_i], x60.iloc[va_i], all_cols)
        yt = y60[tr_i]
        m_no = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(ztr, yt)
        oof_no[va_i] = m_no.predict_proba(zva)[:, 1]

        r_loc = _ros_indices(yt, seed=42 + f_id)
        m_in = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(ztr[r_loc], yt[r_loc])
        oof_in[va_i] = m_in.predict_proba(zva)[:, 1]

    # Nhân bản TRƯỚC khi chia fold -> rò rỉ dữ liệu
    ros_all_idx = _ros_indices(y60, seed=42)
    x60_leak = x60.iloc[ros_all_idx].reset_index(drop=True)
    y60_leak = y60[ros_all_idx]
    oof_lk = np.empty(len(y60_leak))
    for tr_i, va_i in skf.split(x60_leak, y60_leak):
        ztr, zva, _ = design(x60_leak.iloc[tr_i], x60_leak.iloc[va_i], all_cols)
        m_lk = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(ztr, y60_leak[tr_i])
        oof_lk[va_i] = m_lk.predict_proba(zva)[:, 1]

    rows = []
    for setting, yy, pp in [
        ("No_Resampling", y60, oof_no),
        ("ROS_Inside_Fold", y60, oof_in),
        ("ROS_Before_CV_Leak", y60_leak, oof_lk),
    ]:
        pred = (pp >= 0.5).astype(int)
        rows.append(
            {
                "model": "E3_Logistic",
                "setting": setting,
                "n_eval": int(len(yy)),
                "prior": float(yy.mean()),
                "OOF_AP": float(average_precision_score(yy, pp)),
                "OOF_AUC": float(roc_auc_score(yy, pp)),
                "OOF_Brier": float(brier_score_loss(yy, pp)),
                "Precision_05": float(precision_score(yy, pred, zero_division=0)),
                "Recall_05": float(recall_score(yy, pred, zero_division=0)),
                "F1_05": float(f1_score(yy, pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def run_subgroup_shap(d60: pd.DataFrame, x60: pd.DataFrame, y60: np.ndarray, all_cols: list[str],
                      skf: StratifiedKFold) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    meta60 = pd.DataFrame({"Sex": d60["Sex"].to_numpy(), "age3": age3(d60).to_numpy()})
    cat_e2 = [c for c in FEATURES if c not in NUM_2]

    phi_e2 = pd.DataFrame(index=range(len(d60)), columns=FEATURES, dtype=np.float64)
    phi_e3 = pd.DataFrame(index=range(len(d60)), columns=all_cols, dtype=np.float64)
    p_e2 = np.empty(len(d60), dtype=np.float64)
    p_e3 = np.empty(len(d60), dtype=np.float64)
    p_rf = np.empty(len(d60), dtype=np.float64)
    rf_f1_cache = None

    for fold_id, (tr_i, va_i) in enumerate(skf.split(x60, y60), 1):
        # E2 Logistic — exact interventional linear SHAP
        z2, v2, n2 = design(x60.iloc[tr_i], x60.iloc[va_i], FEATURES)
        m2 = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(z2, y60[tr_i])
        w2, mu2 = m2.coef_[0], np.asarray(z2.mean(axis=0)).ravel()
        base2 = float(m2.intercept_[0] + mu2 @ w2)
        sum2 = np.full(len(va_i), base2)
        for feat in FEATURES:
            ii = n2 == feat
            pf = np.asarray(v2[:, ii] @ w2[ii]).ravel() - float(mu2[ii] @ w2[ii])
            phi_e2.iloc[va_i, phi_e2.columns.get_loc(feat)] = pf
            sum2 += pf
        assert float(np.abs(m2.decision_function(v2) - sum2).max()) <= 1e-6
        p_e2[va_i] = m2.predict_proba(v2)[:, 1]

        # E3 Logistic — exact interventional linear SHAP
        z3, v3, n3 = design(x60.iloc[tr_i], x60.iloc[va_i], all_cols)
        m3 = LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5).fit(z3, y60[tr_i])
        w3, mu3 = m3.coef_[0], np.asarray(z3.mean(axis=0)).ravel()
        base3 = float(m3.intercept_[0] + mu3 @ w3)
        sum3 = np.full(len(va_i), base3)
        for feat in all_cols:
            ii = n3 == feat
            pf = np.asarray(v3[:, ii] @ w3[ii]).ravel() - float(mu3[ii] @ w3[ii])
            phi_e3.iloc[va_i, phi_e3.columns.get_loc(feat)] = pf
            sum3 += pf
        assert float(np.abs(m3.decision_function(v3) - sum3).max()) <= 1e-6
        p_e3[va_i] = m3.predict_proba(v3)[:, 1]

        # E2 Random Forest (median imputer + OHE) cho bảng metrics phân nhóm & TreeExplainer fold 1
        df_tr, df_va = d60.iloc[tr_i], d60.iloc[va_i]
        imp = SimpleImputer(strategy="median")
        n_tr = imp.fit_transform(df_tr[NUM_2].to_numpy(dtype=np.float64))
        n_va = imp.transform(df_va[NUM_2].to_numpy(dtype=np.float64))
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        c_tr = enc.fit_transform(df_tr[cat_e2].astype("string").fillna("Missing"))
        c_va = enc.transform(df_va[cat_e2].astype("string").fillna("Missing"))
        xr_tr, xr_va = np.hstack([n_tr, c_tr]), np.hstack([n_va, c_va])
        rf = RandomForestClassifier(**RF_PARAMS).fit(xr_tr, y60[tr_i])
        pr = rf.predict_proba(xr_va)[:, 1]
        p_rf[va_i] = pr
        if fold_id == 1:
            rf_f1_cache = {
                "rf": rf,
                "va_idx": va_i.copy(),
                "xva": xr_va.copy(),
                "scores_va": pr.copy(),
                "mapping": list(NUM_2) + list(np.repeat(cat_e2, [len(c) for c in enc.categories_])),
            }

    thr_e2 = _best_f2_threshold(y60, p_e2)
    thr_e3 = _best_f2_threshold(y60, p_e3)
    thr_rf = _best_f2_threshold(y60, p_rf)

    sg_metrics = pd.DataFrame(
        _subgroup_metrics(meta60, y60, p_e2, thr_e2, "E2_Logistic (8 biến)")
        + _subgroup_metrics(meta60, y60, p_rf, thr_rf, "E2_RF (8 biến)")
        + _subgroup_metrics(meta60, y60, p_e3, thr_e3, "E3_Logistic (38 biến)")
    )

    # E2_RF TreeExplainer trên fold 1 (mẫu phân tầng 1.500 dòng, ưu tiên đủ ca dương 18-44)
    va_idx = rf_f1_cache["va_idx"]
    meta_f1 = meta60.iloc[va_idx].reset_index(drop=True)
    y_f1 = y60[va_idx]
    rng = np.random.default_rng(42)
    sel_local = []
    for band in ("18-44", "45-64", "65+"):
        b_idx = np.flatnonzero(meta_f1["age3"].to_numpy() == band)
        if band == "18-44":
            pos_b = b_idx[y_f1[b_idx] == 1]
            neg_b = b_idx[y_f1[b_idx] == 0]
            take_pos = pos_b if len(pos_b) <= 500 else rng.choice(pos_b, 500, replace=False)
            take_neg = rng.choice(neg_b, min(max(0, 500 - len(take_pos)), len(neg_b)), replace=False)
            sel_local.extend(np.concatenate([take_pos, take_neg]).tolist())
        else:
            sel_local.extend(rng.choice(b_idx, min(500, len(b_idx)), replace=False).tolist())
    sel_local = np.array(sorted(sel_local))

    explainer = shap.TreeExplainer(rf_f1_cache["rf"], feature_perturbation="tree_path_dependent")
    sv_raw = explainer.shap_values(rf_f1_cache["xva"][sel_local], check_additivity=True)
    if isinstance(sv_raw, list):
        sv, base_rf = sv_raw[1], float(explainer.expected_value[1])
    elif sv_raw.ndim == 3:
        sv, base_rf = sv_raw[:, :, 1], float(explainer.expected_value[1])
    else:
        sv, base_rf = sv_raw, float(np.atleast_1d(explainer.expected_value)[0])
    phi_rf = pd.DataFrame(sv, columns=rf_f1_cache["mapping"]).T.groupby(level=0).sum().T[FEATURES]
    assert float(np.abs(base_rf + phi_rf.sum(axis=1).to_numpy() - rf_f1_cache["scores_va"][sel_local]).max()) <= 1e-5

    meta_rf_sel = meta_f1.iloc[sel_local].reset_index(drop=True)
    y_rf_sel = y_f1[sel_local]
    sc_rf_sel = rf_f1_cache["scores_va"][sel_local]

    combined_rows = (
        _subgroup_shap_rows(phi_e2, meta60, "E2_Logistic", "log-odds")
        + _subgroup_shap_rows(phi_e3, meta60, "E3_Logistic", "log-odds")
        + _subgroup_shap_rows(phi_rf, meta_rf_sel, "E2_RF", "score")
    )

    # Giải mã TP vs FN nhóm trẻ 18-44 & tỷ lệ FN được E3 cứu
    m_yg = (meta60["age3"] == "18-44").to_numpy()
    y_yg = y60[m_yg]
    pos_yg = y_yg == 1
    e2_pred_yg = p_e2[m_yg] >= thr_e2
    e3_pred_yg = p_e3[m_yg] >= thr_e3
    rf_pred_yg = p_rf[m_yg] >= thr_rf
    fn_e2 = pos_yg & (~e2_pred_yg)
    fn_rf = pos_yg & (~rf_pred_yg)

    rescue_stats = {
        "n_young_total": int(m_yg.sum()),
        "n_young_pos": int(pos_yg.sum()),
        "e2_log_recall_pct": float((pos_yg & e2_pred_yg).sum() / pos_yg.sum() * 100.0),
        "e2_rf_recall_pct": float((pos_yg & rf_pred_yg).sum() / pos_yg.sum() * 100.0),
        "e3_log_recall_pct": float((pos_yg & e3_pred_yg).sum() / pos_yg.sum() * 100.0),
        "e2_log_fn": int(fn_e2.sum()),
        "e2_log_fn_rescued_by_e3": int((fn_e2 & e3_pred_yg).sum()),
        "e2_log_fn_rescue_pct": float((fn_e2 & e3_pred_yg).sum() / max(fn_e2.sum(), 1) * 100.0),
        "e2_rf_fn": int(fn_rf.sum()),
        "e2_rf_fn_rescued_by_e3": int((fn_rf & e3_pred_yg).sum()),
        "e2_rf_fn_rescue_pct": float((fn_rf & e3_pred_yg).sum() / max(fn_rf.sum(), 1) * 100.0),
    }

    for m_name, phi_mat, yy_vec, sc_vec, thr_val, unit_str in [
        ("E2_Logistic", phi_e2.loc[m_yg].reset_index(drop=True), y_yg, p_e2[m_yg], thr_e2, "log-odds"),
        ("E3_Logistic", phi_e3.loc[m_yg].reset_index(drop=True), y_yg, p_e3[m_yg], thr_e3, "log-odds"),
        (
            "E2_RF",
            phi_rf.loc[meta_rf_sel["age3"] == "18-44"].reset_index(drop=True),
            y_rf_sel[(meta_rf_sel["age3"] == "18-44").to_numpy()],
            sc_rf_sel[(meta_rf_sel["age3"] == "18-44").to_numpy()],
            thr_rf,
            "score",
        ),
    ]:
        pr = sc_vec >= thr_val
        tp_m, fn_m, tn_m = (yy_vec == 1) & pr, (yy_vec == 1) & (~pr), (yy_vec == 0) & (~pr)
        for feat in phi_mat.columns:
            m_tp = float(phi_mat.loc[tp_m, feat].mean()) if np.any(tp_m) else np.nan
            m_fn = float(phi_mat.loc[fn_m, feat].mean()) if np.any(fn_m) else np.nan
            m_tn = float(phi_mat.loc[tn_m, feat].mean()) if np.any(tn_m) else np.nan
            combined_rows.append(
                {
                    "record_type": "young_18_44_tp_fn",
                    "model": m_name,
                    "subgroup": "18-44",
                    "feature": feat,
                    "unit": unit_str,
                    "n": int(len(yy_vec)),
                    "rank": np.nan,
                    "mean_abs_shap": np.nan,
                    "mean_signed_shap": np.nan,
                    "n_TP": int(tp_m.sum()),
                    "n_FN": int(fn_m.sum()),
                    "n_TN": int(tn_m.sum()),
                    "mean_shap_TP": m_tp,
                    "mean_shap_FN": m_fn,
                    "mean_shap_TN": m_tn,
                    "diff_TP_minus_FN": m_tp - m_fn,
                }
            )

    return sg_metrics, pd.DataFrame(combined_rows), rescue_stats


def make_charts(lc_df: pd.DataFrame, leak_df: pd.DataFrame, comb_df: pd.DataFrame, rescue: dict) -> None:
    plt.rcParams.update({"axes.unicode_minus": False, "font.family": "DejaVu Sans", "figure.dpi": 130})

    # --- Hình 05: Learning Curve Logistic & Bẫy rò rỉ ROS ---
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.8), gridspec_kw={"width_ratios": [1.1, 1.0]}, constrained_layout=True)

    for mn, col, mk, lbl in [
        ("E3_Logistic", "#2A6F97", "s", "E3 Logistic (38 biến)"),
        ("E2_Logistic", "#54A24B", "^", "E2 Logistic (8 biến)"),
    ]:
        sub = lc_df[lc_df["model"] == mn].sort_values("n_total")
        axes[0].plot(sub["n_total"], sub["train_AP_mean"], linestyle="--", marker=mk, markersize=4.8,
                     color=col, alpha=0.60, lw=1.6, label=f"{lbl} · Train")
        axes[0].errorbar(sub["n_total"], sub["cv_AP_mean"], yerr=sub["cv_AP_sd"], linestyle="-", marker=mk,
                         markersize=6.2, color=col, lw=2.3, capsize=3.2, label=f"{lbl} · 3-fold CV")
    ap60 = float(lc_df.query("model=='E3_Logistic' and n_total==60000")["cv_AP_mean"].iloc[0])
    ap308 = float(lc_df.query("model=='E3_Logistic' and n_total==308077")["cv_AP_mean"].iloc[0])
    axes[0].axvline(60000, color="#334155", linestyle=":", lw=1.3, label=f"Mốc 60k ({ap60/ap308*100:.1f}% trần)")
    axes[0].set_xscale("log")
    axes[0].set_xticks(N_GRID)
    axes[0].set_xticklabels(["5k", "15k", "30k", "60k", "150k", "308k"], fontsize=8.8)
    axes[0].set_ylim(0.21, 0.54)
    axes[0].set_xlabel("Tổng kích thước mẫu (trục log; mỗi fold học 2/3 số dòng)")
    axes[0].set_ylabel("Average Precision (AP)")
    axes[0].set_title(
        "(A) Learning Curve Logistic (5k → 308k, 3-fold CV)\nMẫu 60.000 đã đạt ~99% trần thông tin của E3 Logistic",
        fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="upper right", fontsize=7.6, frameon=True)
    axes[0].grid(True, which="both", linestyle=":", alpha=0.45)

    # Panel B: ROS leakage trên E3_Logistic (60k, 3-fold)
    settings = [
        ("No_Resampling", "Tự nhiên\n(9,03%)"),
        ("ROS_Inside_Fold", "ROS trong fold\n(sạch, đánh giá 9,03%)"),
        ("ROS_Before_CV_Leak", "ROS trước CV*\n(rò rỉ, đánh giá 50%)"),
    ]
    lk_idx = leak_df.set_index("setting")
    xb = np.arange(len(settings))
    wb = 0.25
    for i_m, (col_k, lbl_m, cc) in enumerate([
        ("OOF_AUC", "ROC-AUC", "#2A6F97"),
        ("OOF_AP", "AP", "#E07A5F"),
        ("Precision_05", "Precision@0,5", "#54A24B"),
    ]):
        vals = [float(lk_idx.loc[st, col_k]) for st, _ in settings]
        bars = axes[1].bar(xb + (i_m - 1) * wb, vals, width=wb, color=cc, label=lbl_m)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1F2937")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([l for _, l in settings], fontsize=8.3, fontweight="bold")
    axes[1].set_ylim(0, 1.04)
    axes[1].set_ylabel("Điểm số đánh giá ngoài fold")
    axes[1].set_title(
        "(B) Bằng chứng bẫy rò rỉ cân bằng lớp (E3 Logistic, 60k)\n*ROS trước CV thổi phồng AP lên hơn gấp đôi vì trùng mẫu giữa train/val",
        fontweight="bold", fontsize=9.8,
    )
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)
    axes[1].grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Hình 05 — Biện minh cỡ mẫu 60.000 & Kiểm chứng bẫy rò rỉ ROS trước CV (BRFSS 2022, train)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig05_learning_curve_and_ros.png", bbox_inches="tight")
    plt.close(fig)

    # --- Hình 06: Subgroup SHAP (E3 Top 10) & Giải mã TP vs FN nhóm 18-44 ---
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.3), gridspec_kw={"width_ratios": [1.08, 1.05]}, constrained_layout=True)

    e3_sg = comb_df[(comb_df["record_type"] == "subgroup_shap") & (comb_df["model"] == "E3_Logistic")]
    top10 = e3_sg[e3_sg["subgroup"] == "Overall"].sort_values("mean_abs_shap", ascending=False).head(10)["feature"].tolist()[::-1]
    ya = np.arange(len(top10))
    for sg, col, off, lbl in [
        ("Female", "#E07A5F", -0.28, "Nữ"),
        ("Male", "#2A6F97", -0.14, "Nam"),
        ("18-44", "#54A24B", 0.00, "18–44"),
        ("45-64", "#E9A03B", 0.14, "45–64"),
        ("65+", "#7C3AED", 0.28, "65+"),
    ]:
        sub = e3_sg[e3_sg["subgroup"] == sg].set_index("feature").reindex(top10)
        axes[0].barh(ya + off, sub["mean_abs_shap"], height=0.135, color=col, label=lbl)
    axes[0].set_yticks(ya)
    axes[0].set_yticklabels(top10, fontsize=8.4)
    axes[0].set_xlabel("mean |SHAP| (đơn vị: log-odds, 60.000 dòng OOF)")
    axes[0].set_title(
        "(A) Subgroup SHAP (E3 Logistic 38 biến, Top 10 toàn mẫu)\nAgeCategory chi phối 18–44 & 65+, nhưng tụt xuống #4 ở 45–64",
        fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="lower right", fontsize=7.9, frameon=True, ncol=2)
    axes[0].grid(axis="x", linestyle=":", alpha=0.45)

    fn_e3 = comb_df[(comb_df["record_type"] == "young_18_44_tp_fn") & (comb_df["model"] == "E3_Logistic")].copy()
    fn_e3["abs_diff"] = fn_e3["diff_TP_minus_FN"].abs()
    pick_e3 = fn_e3.sort_values("abs_diff", ascending=False).head(8)["feature"].tolist()
    if "AgeCategory" not in pick_e3:
        pick_e3.append("AgeCategory")
    sub_b = fn_e3.set_index("feature").loc[pick_e3].sort_values("diff_TP_minus_FN", ascending=True)
    yb = np.arange(len(sub_b))
    h = 0.34
    axes[1].barh(yb + h / 2, sub_b["mean_shap_TP"], height=h, color="#C0392B", label="TP (bắt đúng ca dương)")
    axes[1].barh(yb - h / 2, sub_b["mean_shap_FN"], height=h, color="#64748B", label="FN (bỏ sót ca dương)")
    axes[1].axvline(0.0, color="#111827", linestyle="--", lw=1.0)
    for y_pos, row in zip(yb, sub_b.itertuples()):
        mx = max(row.mean_shap_TP, row.mean_shap_FN, 0.0)
        axes[1].text(
            mx + 0.04, y_pos, f"Δ={row.diff_TP_minus_FN:+.2f}", va="center", fontsize=7.0, color="#1F2937",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85),
        )
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels(sub_b.index, fontsize=8.3)
    axes[1].set_xlim(
        min(float(sub_b["mean_shap_TP"].min()), float(sub_b["mean_shap_FN"].min())) - 0.35,
        max(float(sub_b["mean_shap_TP"].max()), float(sub_b["mean_shap_FN"].max())) + 0.72,
    )
    axes[1].set_xlabel("SHAP có dấu trung bình (log-odds) trong nhóm 18–44 tuổi")
    axes[1].set_title(
        f"(B) Giải mã bỏ sót FN nhóm trẻ 18–44 (E3 Logistic)\n"
        f"Recall: E2_Log {rescue['e2_log_recall_pct']:.1f}% → E3_Log {rescue['e3_log_recall_pct']:.1f}% "
        f"(cứu {rescue['e2_log_fn_rescued_by_e3']}/{rescue['e2_log_fn']} FN)",
        fontweight="bold", fontsize=9.8,
    )
    axes[1].legend(loc="lower right", fontsize=7.9, frameon=True)
    axes[1].grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Hình 06 — Subgroup SHAP & Cảnh báo có trách nhiệm cho nhóm trẻ 18–44 (60k train OOF)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig06_subgroup_shap_young_fn.png", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    d_all, all_cols = get_data()
    x_enc_all = encode(d_all, all_cols)
    y_all = d_all[Y].to_numpy(dtype=int)
    skf = StratifiedKFold(3, shuffle=True, random_state=42)

    print("[04] Chạy Learning Curve Logistic (5k -> 308.077)...", flush=True)
    lc_df = run_learning_curve(x_enc_all, y_all, all_cols, skf)
    lc_df.to_csv(OUT_DIR / "learning_curve_logistic.csv", index=False)

    idx60, _ = train_test_split(np.arange(len(y_all)), train_size=60000, stratify=y_all, random_state=42)
    d60 = d_all.iloc[idx60].copy().reset_index(drop=True)
    x60 = x_enc_all.iloc[idx60].reset_index(drop=True)
    y60 = y_all[idx60]
    del d_all, x_enc_all
    gc.collect()

    print("[04] Chạy thí nghiệm bẫy rò rỉ ROS (E3_Logistic, 60k)...", flush=True)
    leak_df = run_ros_leakage(x60, y60, all_cols, skf)
    leak_df.to_csv(OUT_DIR / "ros_leakage_logistic.csv", index=False)

    print("[04] Tính Subgroup Metrics & Subgroup SHAP (E2/E3 Log + E2_RF TreeExplainer)...", flush=True)
    sg_metrics, comb_df, rescue_stats = run_subgroup_shap(d60, x60, y60, all_cols, skf)
    sg_metrics.to_csv(OUT_DIR / "subgroup_metrics_oof.csv", index=False)
    comb_df.to_csv(OUT_DIR / "subgroup_shap_and_young_fn.csv", index=False)

    print("[04] Xuất fig05_learning_curve_and_ros.png & fig06_subgroup_shap_young_fn.png...", flush=True)
    make_charts(lc_df, leak_df, comb_df, rescue_stats)

    elapsed = perf_counter() - t0
    print(f"[04] DONE in {elapsed:.1f}s", flush=True)
    return {
        "module": "refined_eval",
        "elapsed_seconds": round(elapsed, 2),
        "shap_version": shap.__version__,
        "young_18_44_rescue": rescue_stats,
        "outputs": [
            "learning_curve_logistic.csv",
            "ros_leakage_logistic.csv",
            "subgroup_metrics_oof.csv",
            "subgroup_shap_and_young_fn.csv",
            "fig05_learning_curve_and_ros.png",
            "fig06_subgroup_shap_young_fn.png",
        ],
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
