"""Module 03 — Phân cụm sạch bẫy ô thiếu, đối chứng 3 họ thuật toán & chẩn đoán ngoại lệ.

Chỉ sử dụng tập TRAIN (308.077 dòng), giữ nguyên seed & hoán vị rng(42):
  - C6: 20k pool / 3k fit / 4k check, seeds [42, 21, 84].
  - C4: toàn bộ 308.077 dòng train, seeds [21, 42, 84].
Không mở validation/test. Chỉ gắn cờ điểm xa tâm (KHÔNG gán lại cứng).

Đầu ra (thư mục outputs/research/refined/):
  - clustering_c6_comparison.csv       : Đối chứng 3 họ trên C6 + K-Means đầy đủ cho C4 308k
  - clustering_ablation.csv            : Ablation 4 khối biến + No_Missing_Level (Ward & GMM)
  - clustering_posthoc_or.csv          : Hồi quy OR thô & hiệu chỉnh AgeCategory(13) + Sex
  - clustering_outlier_diagnostics.csv : Chẩn đoán điểm xa tâm DistZ > 2 & IQR fence (flag-only)
  - fig03_clustering_profiles_and_or.png
  - fig04_outlier_diagnostics.png
"""

from __future__ import annotations

import warnings
from itertools import combinations
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.analysis.discover import COMORB, FUNCTION, get_data
from src.common import AGES, OUT, Y, age3, load
from src.research.models import encode

OUT_DIR = OUT / "research" / "refined"
SEEDS_C6 = [42, 21, 84]
SEEDS_C4 = [21, 42, 84]
AGE_MAP = dict(zip(AGES, range(len(AGES))))

BLOCKS = {
    "Demo_Behav": ["AgeCategory", "Sex", "BMI", "SleepHours", "SmokerStatus", "PhysicalActivities"],
    "Health_Teeth": ["GeneralHealth", "PhysicalHealthDays", "MentalHealthDays", "RemovedTeeth"],
    "Comorb": list(COMORB),
    "Function": list(FUNCTION),
}
ALL_FIELDS = (
    BLOCKS["Demo_Behav"]
    + BLOCKS["Health_Teeth"]
    + BLOCKS["Comorb"]
    + BLOCKS["Function"]
)
NUM_24 = ["Age_ord", "BMI", "SleepHours", "PhysicalHealthDays", "MentalHealthDays"]
CAT_24 = [
    c for c in ALL_FIELDS
    if c not in ["AgeCategory", "BMI", "SleepHours", "PhysicalHealthDays", "MentalHealthDays"]
]
NUM_C4 = ["BMI", "SleepHours", "Age_ord"]
CAT_C4 = ["SmokerStatus", "PhysicalActivities"]


def add_age_ord(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Age_ord"] = out["AgeCategory"].map(AGE_MAP).astype(float)
    return out


def orient_smaller_is_1(p: np.ndarray) -> np.ndarray:
    counts = np.bincount(p, minlength=2)
    return (1 - p) if counts[0] < counts[1] else p.copy()


def orient_younger_is_1(df: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    s0 = (age3(df.loc[p == 0]).dropna() == "65+").mean()
    s1 = (age3(df.loc[p == 1]).dropna() == "65+").mean()
    return (p == 0).astype(int) if s0 < s1 else (p == 1).astype(int)


# ---------------------------------------------------------------------------
# Hopkins statistic (1 con số xác nhận xu hướng phân cụm)
# ---------------------------------------------------------------------------
def hopkins_statistic(X: np.ndarray, m: int = 150, seeds=(42, 21, 84, 7, 99)) -> dict:
    X = np.asarray(X, dtype=np.float64)
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    keep = maxs > mins
    X = X[:, keep]
    mins, maxs = mins[keep], maxs[keep]
    n, d = X.shape
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X)
    vals = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        idx = rng.choice(n, size=min(m, n - 1), replace=False)
        U = rng.uniform(low=mins, high=maxs, size=(len(idx), d))
        u_dist, _ = nn.kneighbors(U, n_neighbors=1)
        w_dist, _ = nn.kneighbors(X[idx], n_neighbors=2)
        u_sum = float(u_dist[:, 0].sum())
        w_sum = float(w_dist[:, 1].sum())
        vals.append(u_sum / (u_sum + w_sum) if (u_sum + w_sum) > 0 else np.nan)
    return {
        "hopkins_mean": float(np.mean(vals)),
        "hopkins_std": float(np.std(vals, ddof=1)),
        "m": int(min(m, n - 1)),
        "n_dims": int(d),
    }


# ---------------------------------------------------------------------------
# Cramér's V mù nhãn (khử dư thừa V <= 0.35)
# ---------------------------------------------------------------------------
def cramers_v_matrix(df_enc: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = len(cols)
    v_mat = pd.DataFrame(np.eye(m), index=cols, columns=cols, dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            ci, cj = cols[i], cols[j]
            valid = pd.concat([df_enc[ci].replace("?", pd.NA), df_enc[cj].replace("?", pd.NA)], axis=1).dropna()
            if len(valid) == 0:
                val = 0.0
            else:
                ct = pd.crosstab(valid.iloc[:, 0], valid.iloc[:, 1])
                if min(ct.shape) <= 1:
                    val = 0.0
                else:
                    chi2, _, _, _ = chi2_contingency(ct, correction=False)
                    n = ct.to_numpy().sum()
                    val = float(np.sqrt(chi2 / n / (min(ct.shape) - 1)))
            v_mat.iat[i, j] = val
            v_mat.iat[j, i] = val
    return v_mat


def prune_redundant(v_mat: pd.DataFrame, threshold: float = 0.35) -> tuple[list[str], list[str]]:
    kept = list(v_mat.columns)
    dropped = []
    while True:
        arr = v_mat.loc[kept, kept].to_numpy(copy=True)
        np.fill_diagonal(arr, 0.0)
        sub = pd.DataFrame(arr, index=kept, columns=kept)
        deg = {c: int((sub.loc[c] > threshold).sum()) for c in kept}
        max_deg = max(deg.values())
        if max_deg == 0:
            break
        candidates = [c for c in kept if deg[c] == max_deg]
        candidates.sort(key=lambda c: (-float(sub.loc[c].sum()), c))
        drop_col = candidates[0]
        dropped.append(drop_col)
        kept.remove(drop_col)
    return kept, dropped


# ---------------------------------------------------------------------------
# Gower Classic (1971) + FastPAM1 (chuẩn sách giáo khoa cho dữ liệu hỗn hợp)
# ---------------------------------------------------------------------------
def fast_pam(D: np.ndarray, k: int = 2, seed: int = 42, max_iter: int = 15, chunk: int = 192) -> tuple[np.ndarray, np.ndarray]:
    n = D.shape[0]
    D = np.asarray(D, dtype=np.float32)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    D_ord = D[np.ix_(order, order)]

    medoids_o = [int(np.argmin(D_ord.sum(axis=1)))]
    d1 = D_ord[medoids_o[0]].copy()
    for _ in range(1, k):
        best_c, best_gain = -1, -1.0
        in_med = np.zeros(n, dtype=bool)
        in_med[medoids_o] = True
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            gains = np.maximum(0.0, d1[None, :] - D_ord[s:e]).sum(axis=1)
            gains[in_med[s:e]] = -1.0
            local_idx = int(np.argmax(gains))
            if gains[local_idx] > best_gain:
                best_gain = float(gains[local_idx])
                best_c = s + local_idx
        medoids_o.append(best_c)
        d1 = np.minimum(d1, D_ord[best_c])

    medoids = np.array(medoids_o, dtype=np.int64)
    med_mask = np.zeros(n, dtype=bool)
    med_mask[medoids] = True

    def nearest_two(m_idx: np.ndarray):
        dm = D_ord[m_idx]
        part = np.argpartition(dm, 1, axis=0)[:2]
        rows = np.arange(n)
        a_i, b_i = part[0], part[1]
        da, db = dm[a_i, rows], dm[b_i, rows]
        sw = db < da
        return np.where(sw, db, da), np.where(sw, da, db), np.where(sw, b_i, a_i)

    for _ in range(max_iter):
        d1, d2, best_r = nearest_two(medoids)
        idx_by_r = [np.flatnonzero(best_r == r) for r in range(k)]
        loss_by_r = [float((d2[ir] - d1[ir]).sum()) for ir in idx_by_r]
        best_delta, best_pair = -1e-7, None
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            Dc = D_ord[s:e]
            base_neg = np.minimum(0.0, Dc - d1[None, :]).sum(axis=1)
            invalid = med_mask[s:e]
            for r in range(k):
                ir = idx_by_r[r]
                if len(ir) > 0:
                    Dr = Dc[:, ir]
                    corr = (np.minimum(0.0, Dr - d2[ir][None, :]) - np.minimum(0.0, Dr - d1[ir][None, :])).sum(axis=1)
                    delta = base_neg + loss_by_r[r] + corr
                else:
                    delta = base_neg
                delta[invalid] = np.inf
                lc = int(np.argmin(delta))
                if delta[lc] < best_delta:
                    best_delta = float(delta[lc])
                    best_pair = (r, s + lc)
        if best_pair is None:
            break
        r_old, c_new = best_pair
        med_mask[medoids[r_old]] = False
        med_mask[c_new] = True
        medoids[r_old] = c_new

    _, _, labels_o = nearest_two(medoids)
    labels = np.empty(n, dtype=np.int64)
    labels[order] = labels_o
    return order[medoids], labels


def gower_classic_fit_predict(df_fit: pd.DataFrame, df_chk: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gower (1971) chuẩn (|x_i-x_j|/range cho số, 0/1 cho phân loại) + FastPAM1."""
    fit = df_fit[NUM_24 + CAT_24].copy().reset_index(drop=True)
    chk = df_chk[NUM_24 + CAT_24].copy().reset_index(drop=True)
    ranges = {}
    for c in NUM_24:
        med = float(fit[c].median())
        fit[c] = fit[c].fillna(med).astype(np.float64)
        chk[c] = chk[c].fillna(med).astype(np.float64)
        rng_val = float(fit[c].max() - fit[c].min())
        ranges[c] = rng_val if rng_val > 1e-12 else 1.0
    for c in CAT_24:
        fit[c] = fit[c].astype("string").fillna("Missing").astype(str)
        chk[c] = chk[c].astype("string").fillna("Missing").astype(str)

    n = len(fit)
    w = np.float32(1.0 / (len(NUM_24) + len(CAT_24)))
    D = np.zeros((n, n), dtype=np.float32)
    for c in NUM_24:
        arr = fit[c].to_numpy(dtype=np.float32)
        D += np.float32(w / ranges[c]) * np.abs(arr[:, None] - arr[None, :])
    for c in CAT_24:
        codes, _ = pd.factorize(fit[c], sort=True)
        codes = codes.astype(np.int32)
        D += w * (codes[:, None] != codes[None, :])
    np.fill_diagonal(D, 0.0)

    med_idx, fit_lab = fast_pam(D, k=2, seed=seed)

    # Gán out-of-sample tới 2 medoid
    d_chk = np.zeros((len(chk), 2), dtype=np.float32)
    med_df = fit.iloc[med_idx]
    for c in NUM_24:
        d_chk += np.float32(w / ranges[c]) * np.abs(
            chk[c].to_numpy(dtype=np.float32)[:, None] - med_df[c].to_numpy(dtype=np.float32)[None, :]
        )
    for c in CAT_24:
        d_chk += w * (
            chk[c].to_numpy(dtype=object)[:, None] != med_df[c].to_numpy(dtype=object)[None, :]
        )
    chk_lab = np.argmin(d_chk, axis=1)
    # Trả về D_chk[:1500] cho tính silhouette đúng metric (trên tập check con)
    return fit_lab, chk_lab, d_chk


def gower_submatrix(df_sub: pd.DataFrame, ranges: dict) -> np.ndarray:
    sub = df_sub[NUM_24 + CAT_24].copy().reset_index(drop=True)
    for c in NUM_24:
        sub[c] = sub[c].fillna(sub[c].median()).astype(np.float32)
    for c in CAT_24:
        sub[c] = sub[c].astype("string").fillna("Missing").astype(str)
    n = len(sub)
    w = np.float32(1.0 / (len(NUM_24) + len(CAT_24)))
    D = np.zeros((n, n), dtype=np.float32)
    for c in NUM_24:
        arr = sub[c].to_numpy(dtype=np.float32)
        D += np.float32(w / ranges[c]) * np.abs(arr[:, None] - arr[None, :])
    for c in CAT_24:
        codes, _ = pd.factorize(sub[c], sort=True)
        codes = codes.astype(np.int32)
        D += w * (codes[:, None] != codes[None, :])
    np.fill_diagonal(D, 0.0)
    return D


# ---------------------------------------------------------------------------
# Full-batch K-Means (chỉ hỗ trợ Euclidean và Cosine, có chunking cho 308k)
# ---------------------------------------------------------------------------
def _pairwise_dist(X: np.ndarray, C: np.ndarray, metric: str, chunk: int = 50000) -> np.ndarray:
    n, k = X.shape[0], C.shape[0]
    m_name = "euclidean" if metric == "Euclidean" else "cosine"
    if n <= chunk:
        d = cdist(X, C, metric=m_name)
        return np.nan_to_num(d, nan=1.0, posinf=2.0, neginf=0.0) if m_name == "cosine" else d
    out = np.empty((n, k), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        db = cdist(X[s:e], C, metric=m_name)
        if m_name == "cosine":
            db = np.nan_to_num(db, nan=1.0, posinf=2.0, neginf=0.0)
        out[s:e] = db.astype(np.float32)
    return out


class CleanKMeans:
    def __init__(self, k: int = 2, metric: str = "Euclidean", n_init: int = 5, max_iter: int = 60, seed: int = 42):
        assert metric in ("Euclidean", "Cosine")
        self.k = k
        self.metric = metric
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed
        self.centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CleanKMeans":
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        best_cost = np.inf
        best_state = None
        for _ in range(self.n_init):
            C = X[rng.choice(n, size=self.k, replace=False)].copy()
            prev = None
            for _it in range(self.max_iter):
                dists = _pairwise_dist(X, C, self.metric)
                lab = np.argmin(dists, axis=1)
                new_C = np.empty_like(C)
                min_d = dists[np.arange(n), lab]
                empty = False
                for c in range(self.k):
                    mask = lab == c
                    if np.any(mask):
                        new_C[c] = X[mask].mean(axis=0)
                    else:
                        fi = int(np.argmax(min_d))
                        new_C[c] = X[fi]
                        min_d[fi] = -1.0
                        empty = True
                shift = float(np.max(np.abs(new_C - C)))
                C = new_C
                if (not empty) and prev is not None and np.array_equal(lab, prev):
                    break
                if (not empty) and shift < 1e-5:
                    break
                prev = lab.copy()
            dists = _pairwise_dist(X, C, self.metric)
            lab = np.argmin(dists, axis=1)
            cost = float(dists[np.arange(n), lab].mean())
            if cost < best_cost:
                best_cost = cost
                best_state = (C.copy(), lab.copy())
        self.centers_, self.labels_ = best_state
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmin(_pairwise_dist(np.asarray(X, dtype=np.float32), self.centers_, self.metric), axis=1)


# ---------------------------------------------------------------------------
# Hồi quy Logistic hậu phân cụm (OR thô & hiệu chỉnh AgeCategory(13) + Sex)
# ---------------------------------------------------------------------------
def fit_logit_or(df: pd.DataFrame, x_col: str, age_col: str | None, extra_covs: list[str] | None,
                 comparison: str, model_tag: str) -> dict:
    covs = ([age_col, "Sex"] if age_col else []) + (extra_covs or [])
    sub = df.dropna(subset=[Y, x_col] + covs).copy()
    sub[Y] = sub[Y].astype(int)
    sub[x_col] = sub[x_col].astype(int)
    parts = [sub[[x_col]].reset_index(drop=True).astype(float)]
    adj_bits = []
    if extra_covs:
        for ec in extra_covs:
            parts.append(sub[[ec]].reset_index(drop=True).astype(float))
        adj_bits.extend(extra_covs)
    if age_col:
        age_cats = [a for a in AGES if a in set(sub[age_col])] if age_col == "AgeCategory" else ["18-44", "45-64", "65+"]
        age_dum = pd.get_dummies(pd.Categorical(sub[age_col], categories=age_cats), prefix="age", drop_first=True, dtype=float)
        sex_dum = pd.get_dummies(pd.Categorical(sub["Sex"], categories=["Female", "Male"]), prefix="sex", drop_first=True, dtype=float)
        parts.extend([age_dum.reset_index(drop=True), sex_dum.reset_index(drop=True)])
        adj_bits.append(f"{age_col}({len(age_cats)} mức) + Sex")
    adj_desc = " + ".join(adj_bits) if adj_bits else "Thô (chưa hiệu chỉnh)"
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    yv = sub[Y].reset_index(drop=True)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        res = sm.Logit(yv, X).fit(disp=False, maxiter=200)
    b = float(res.params[x_col])
    se = float(res.bse[x_col])
    return {
        "model": model_tag,
        "comparison": comparison,
        "adjustment": adj_desc,
        "n": int(len(sub)),
        "positive": int(yv.sum()),
        "OR": float(np.exp(b)),
        "ci_low": float(np.exp(b - 1.96 * se)),
        "ci_high": float(np.exp(b + 1.96 * se)),
        "p_value": float(res.pvalues[x_col]),
        "converged": bool(res.mle_retvals.get("converged", True)),
        "se": se,
    }


def calc_or_pair(df: pd.DataFrame, labels: np.ndarray, model_tag: str, orient: str = "smaller") -> list[dict]:
    tmp = df.copy()
    tmp["c_is_1"] = orient_smaller_is_1(labels) if orient == "smaller" else orient_younger_is_1(tmp, labels)
    tmp["age_grp3"] = age3(tmp)
    sub = tmp.dropna(subset=["AgeCategory", "Sex"]).copy()
    r_crude = fit_logit_or(sub, "c_is_1", None, None, "Cụm 1 vs Cụm 2", model_tag)
    r_adj = fit_logit_or(sub, "c_is_1", "AgeCategory", None, "Cụm 1 vs Cụm 2", model_tag)
    if (not r_adj["converged"]) or r_adj["se"] > 2.0 or np.isnan(r_adj["OR"]):
        r_adj = fit_logit_or(sub, "c_is_1", "age_grp3", None, "Cụm 1 vs Cụm 2", model_tag)
    return [r_crude, r_adj]


def build_ohe_pair(x_enc: pd.DataFrame, cols: list[str], fit_idx: np.ndarray, chk_idx: np.ndarray,
                   no_missing: bool = False) -> tuple[np.ndarray, np.ndarray]:
    pf = x_enc.iloc[fit_idx][cols].copy()
    pc = x_enc.iloc[chk_idx][cols].copy()
    if no_missing:
        for c in cols:
            mv = pf.loc[pf[c] != "?", c].mode().iloc[0]
            pf[c] = pf[c].replace("?", mv)
            pc[c] = pc[c].replace("?", mv)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    return enc.fit_transform(pf), enc.transform(pc)


def build_mixed_zscore_pair(d_all: pd.DataFrame, fit_idx: np.ndarray, chk_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df_f = add_age_ord(d_all.iloc[fit_idx])[NUM_24 + CAT_24].copy()
    df_c = add_age_ord(d_all.iloc[chk_idx])[NUM_24 + CAT_24].copy()
    for c in CAT_24:
        mv = str(df_f[c].dropna().mode().iloc[0])
        df_f[c] = df_f[c].astype("string").fillna(mv).astype(str)
        df_c[c] = df_c[c].astype("string").fillna(mv).astype(str)
    prep = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_24),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CAT_24),
        ]
    )
    sc_all = StandardScaler()
    xf = sc_all.fit_transform(prep.fit_transform(df_f)).astype(np.float32)
    xc = sc_all.transform(prep.transform(df_c)).astype(np.float32)
    return xf, xc


# ---------------------------------------------------------------------------
# Chẩn đoán điểm xa tâm (FLAG-ONLY, không bao giờ gán lại nhãn cụm)
# ---------------------------------------------------------------------------
def compute_distant_flags(xf: np.ndarray, fit_lab: np.ndarray, xc: np.ndarray, chk_lab: np.ndarray,
                          centers: np.ndarray) -> dict[str, np.ndarray]:
    d_fit = cdist(xf, centers, metric="euclidean")[np.arange(len(xf)), fit_lab]
    d_chk = cdist(xc, centers, metric="euclidean")[np.arange(len(xc)), chk_lab]
    flag_z2 = np.zeros(len(xc), dtype=bool)
    flag_iqr = np.zeros(len(xc), dtype=bool)
    for c in range(len(centers)):
        mf = fit_lab == c
        mc = chk_lab == c
        if not np.any(mf) or not np.any(mc):
            continue
        dc_f, dc_c = d_fit[mf], d_chk[mc]
        md, sd = float(dc_f.mean()), float(dc_f.std())
        if sd > 1e-12:
            flag_z2[mc] = (dc_c - md) / sd > 2.0
        q1, q3 = float(np.quantile(dc_f, 0.25)), float(np.quantile(dc_f, 0.75))
        flag_iqr[mc] = dc_c > (q3 + 1.5 * (q3 - q1))
    return {"DistZ_gt2": flag_z2, "Dist_IQR_Fence": flag_iqr}


def make_charts(
    df_check: pd.DataFrame,
    gmm_base_lab: np.ndarray,
    ward_base_lab: np.ndarray,
    mixed_euc_lab: np.ndarray,
    or_df: pd.DataFrame,
    diag_df: pd.DataFrame,
) -> None:
    plt.rcParams.update({"axes.unicode_minus": False, "font.family": "DejaVu Sans", "figure.dpi": 130})

    # --- Hình 03: Coordinate Profile Min-Max [0, 1] + Forest Plot OR hậu phân cụm ---
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.3), gridspec_kw={"width_ratios": [1.22, 1.05]}, constrained_layout=True)

    prof_defs = {
        "Tuổi ≥65": df_check["AgeCategory"].isin(AGES[9:]).astype(float).where(df_check["AgeCategory"].notna()),
        "BMI (tb)": df_check["BMI"],
        "SK kém/khá": df_check["GeneralHealth"].isin(["Fair", "Poor"]).astype(float).where(df_check["GeneralHealth"].notna()),
        "Khó đi lại": (df_check["DifficultyWalking"] == "Yes").astype(float).where(df_check["DifficultyWalking"].notna()),
        "Mất ≥6 răng": df_check["RemovedTeeth"].isin(["6 or more, but not all", "All"]).astype(float).where(df_check["RemovedTeeth"].notna()),
        "Viêm khớp": (df_check["HadArthritis"] == "Yes").astype(float).where(df_check["HadArthritis"].notna()),
        "ĐTĐ": (df_check["HadDiabetes"] == "Yes").astype(float).where(df_check["HadDiabetes"].notna()),
        "COPD": (df_check["HadCOPD"] == "Yes").astype(float).where(df_check["HadCOPD"].notna()),
        "Đột quỵ": (df_check["HadStroke"] == "Yes").astype(float).where(df_check["HadStroke"].notna()),
        "Ô thiếu": df_check[ALL_FIELDS].isna().mean(axis=1),
        "heart_history*": df_check[Y].astype(float),
    }
    p_cols = list(prof_defs.keys())
    p_mat = pd.DataFrame(prof_defs)
    raw_means = pd.DataFrame(
        {
            "GMM gốc C1": p_mat[gmm_base_lab == 1].mean(),
            "GMM gốc C2": p_mat[gmm_base_lab == 0].mean(),
            "Mixed_Z Euclid C1": p_mat[mixed_euc_lab == 1].mean(),
            "Mixed_Z Euclid C2": p_mat[mixed_euc_lab == 0].mean(),
            "Ward gốc C1": p_mat[ward_base_lab == 1].mean(),
        }
    )
    mm = raw_means.sub(raw_means.min(axis=1), axis=0).div(
        (raw_means.max(axis=1) - raw_means.min(axis=1)).replace(0, 1), axis=0
    )
    xp = np.arange(len(p_cols))
    for name, col, ls, mk in [
        ("GMM gốc C1", "#2A6F97", "-", "o"),
        ("GMM gốc C2", "#7FB3D5", "--", "s"),
        ("Mixed_Z Euclid C1", "#2E8B57", "-", "D"),
        ("Mixed_Z Euclid C2", "#90BE6D", "--", "v"),
        ("Ward gốc C1", "#C0392B", ":", "^"),
    ]:
        axes[0].plot(xp, mm[name].to_numpy(), color=col, linestyle=ls, marker=mk, markersize=5.8, lw=2.0, label=name)
    axes[0].axvline(len(p_cols) - 1.5, color="#666666", linestyle=":", lw=1.2)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(p_cols, rotation=32, ha="right", fontsize=8.4, fontweight="bold")
    axes[0].set_ylim(-0.08, 1.12)
    axes[0].set_ylabel("Mức chuẩn hóa Min-Max [0, 1] giữa các cụm")
    axes[0].set_title(
        "(A) Coordinate Profile Min-Max [0, 1] (C6, k = 2)\n*heart_history chỉ ghép sau khi khóa cụm",
        fontweight="bold", fontsize=10.0,
    )
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7.8, frameon=True)
    axes[0].grid(axis="x", linestyle=":", alpha=0.45)

    # Panel B: Forest Plot (log OR) — chỉ lấy các cặp cụm trọng tâm cho sạch, dễ đọc
    keep_models = [
        "C5 MBKM (5 biến)",
        "C4 308k · Cosine",
        "C6 Ward lọc V≤0,35 (bẫy)",
        "C6 GMM gốc (base_24)",
        "C6 GMM lọc V≤0,35",
        "C6 GMM No_Missing_Level",
        "C6 Gower_Classic + PAM",
        "C6 Mixed_Z · Euclidean",
        "C6 Mixed_Z · Cosine",
    ]
    sub_or = or_df[or_df["model"].isin(keep_models)].copy().reset_index(drop=True)
    yo = np.arange(len(sub_or))[::-1]
    for y_pos, row in zip(yo, sub_or.itertuples()):
        is_adj = row.adjustment != "Thô (chưa hiệu chỉnh)"
        color = "#2A6F97" if is_adj else "#E45756"
        mk = "s" if is_adj else "o"
        axes[1].errorbar(
            row.OR, y_pos, xerr=[[row.OR - row.ci_low], [row.ci_high - row.OR]],
            fmt=mk, color=color, ecolor=color, elinewidth=1.6, capsize=3.0, markersize=5.2,
        )
        axes[1].text(
            row.ci_high * 1.07, y_pos,
            f"{row.OR:.2f} [{row.ci_low:.2f}; {row.ci_high:.2f}]",
            va="center", fontsize=6.7, color="#1F2937",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9),
            zorder=5,
        )
    axes[1].axvline(1.0, color="#111827", linestyle="--", lw=1.1)
    axes[1].set_xscale("log")
    axes[1].set_yticks(yo)
    axes[1].set_yticklabels(
        [f"{r.model}" + (" (thô)" if r.adjustment == "Thô (chưa hiệu chỉnh)" else " (chỉnh)") for r in sub_or.itertuples()],
        fontsize=6.9,
    )
    axes[1].set_xlabel("Odds Ratio (trục log, 95% CI Wald) · Đỏ=Thô · Xanh=Hiệu chỉnh Tuổi×Giới")
    axes[1].set_xlim(max(0.14, float(sub_or["ci_low"].min()) * 0.78), float(sub_or["ci_high"].max()) * 2.85)
    axes[1].set_title(
        "(B) Forest Plot OR hậu phân cụm\nLộ rõ Simpson ở C5/C4 & bẫy ô thiếu Ward V≤0,35 (OR=0,94)",
        fontweight="bold", fontsize=10.0,
    )
    axes[1].grid(axis="x", which="both", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Hình 03 — Hồ sơ cụm sạch & Kiểm chứng Odds Ratio hậu phân cụm (BRFSS 2022, train)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig03_clustering_profiles_and_or.png", bbox_inches="tight")
    plt.close(fig)

    # --- Hình 04: Chẩn đoán điểm xa tâm (FLAG-ONLY, không gán lại) ---
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.8), gridspec_kw={"width_ratios": [1.1, 1.0]}, constrained_layout=True)

    d_z2 = diag_df[diag_df["rule"] == "DistZ_gt2"].copy().reset_index(drop=True)
    x = np.arange(len(d_z2))
    w = 0.21
    eps = 1e-3
    r_miss = (d_z2["miss_distant_pct"] + eps) / (d_z2["miss_core_pct"] + eps)
    r_com = (d_z2["comorb_distant"] + eps) / (d_z2["comorb_core"] + eps)
    r_fun = (d_z2["func_distant"] + eps) / (d_z2["func_core"] + eps)
    r_hh = (d_z2["rate_distant_pct"] + eps) / (d_z2["rate_core_pct"] + eps)

    for idx_b, (vals, col, lbl) in enumerate([
        (r_miss, "#7C3AED", "Tỷ lệ ô thiếu"),
        (r_com, "#2A6F97", "Số bệnh nền"),
        (r_fun, "#E07A5F", "Hạn chế CN"),
        (r_hh, "#C0392B", "Tỷ lệ heart_history*"),
    ]):
        v_plot = np.minimum(vals.to_numpy(), 12.0)
        bars_a = axes[0].bar(x + (idx_b - 1.5) * w, v_plot, width=w, color=col, label=lbl)
        for b, raw_v in zip(bars_a, vals.to_numpy()):
            txt = f"{raw_v:.1f}x" if raw_v < 100 else ">99x"
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, txt,
                         ha="center", va="bottom", fontsize=6.4, rotation=90, color="#1F2937",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88), zorder=5)
    axes[0].axhline(1.0, color="#111827", linestyle="--", lw=1.1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"{r.model}\n(n={r.n_distant:,}, {r.share_distant_pct:.1f}%)" for r in d_z2.itertuples()],
        rotation=16, ha="right", fontsize=7.6,
    )
    axes[0].set_ylim(0, 14.3)
    axes[0].set_ylabel("Tỷ số: Nhóm xa tâm / Nhóm lõi (cắt hiển thị tại 12x)")
    axes[0].set_title(
        "(A) Chân dung điểm xa tâm (DistZ > 2, chỉ gắn cờ)\nKhông phải nhiễu lỗi: nhóm xa tâm giàu bệnh nền & hạn chế CN",
        fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="upper right", fontsize=7.6, frameon=True)
    axes[0].grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Forest plot OR_adj của nhóm xa tâm vs lõi (cả DistZ > 2 và IQR fence)
    yo2 = np.arange(len(diag_df))[::-1]
    for y_pos, row in zip(yo2, diag_df.itertuples()):
        col = "#C0392B" if row.rule == "DistZ_gt2" else "#2A6F97"
        mk = "o" if row.rule == "DistZ_gt2" else "s"
        axes[1].errorbar(
            row.or_adj, y_pos,
            xerr=[[row.or_adj - row.or_adj_ci_low], [row.or_adj_ci_high - row.or_adj]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.7, capsize=3.2, markersize=5.8,
        )
        axes[1].text(
            row.or_adj_ci_high * 1.07, y_pos,
            f"{row.or_adj:.2f} [{row.or_adj_ci_low:.2f}; {row.or_adj_ci_high:.2f}] | {row.rate_distant_pct:.1f}% vs {row.rate_core_pct:.1f}%",
            va="center", fontsize=6.8, color="#1F2937",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9),
        )
    axes[1].axvline(1.0, color="#111827", linestyle="--", lw=1.1)
    axes[1].set_xscale("log")
    axes[1].set_yticks(yo2)
    axes[1].set_yticklabels(
        [f"{r.model} · {'Z>2' if r.rule == 'DistZ_gt2' else 'IQR'}" for r in diag_df.itertuples()],
        fontsize=7.3,
    )
    axes[1].set_xlabel("OR hiệu chỉnh (Tuổi × Giới + Cụm), trục log, 95% CI Wald")
    axes[1].set_xlim(0.85, float(diag_df["or_adj_ci_high"].max()) * 4.2)
    axes[1].set_title(
        "(B) OR hiệu chỉnh: Nhóm xa tâm vs Lõi cụm\n*Đỏ = DistZ > 2 | Xanh = IQR Fence (không gán lại cứng)",
        fontweight="bold", fontsize=9.8,
    )
    axes[1].grid(axis="x", which="both", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Hình 04 — Chẩn đoán điểm xa tâm (Flag-only): ngoại lệ chứa tri thức đa bệnh lý nặng (train)",
        fontsize=12.4, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig04_outlier_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_full = load("train")
    d_all, _ = get_data()
    assert len(train_full) == len(d_all) and np.array_equal(train_full[Y].to_numpy(), d_all[Y].to_numpy())
    x_enc = encode(d_all, ALL_FIELDS)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(d_all))
    pool, check = idx[:20000], idx[20000:24000]
    df_check = d_all.iloc[check].copy().reset_index(drop=True)
    y_chk = df_check[Y].to_numpy()
    fit_idx_by_seed = {
        sd: pool[np.random.default_rng(sd).choice(len(pool), 3000, replace=False)]
        for sd in SEEDS_C6
    }

    # 1. Cramér's V <= 0.35 mù nhãn
    print("[03] Tính Cramér's V mù nhãn & lọc đa cộng tuyến V <= 0.35...", flush=True)
    v_mat = cramers_v_matrix(x_enc.iloc[pool], ALL_FIELDS)
    kept_035, dropped_035 = prune_redundant(v_mat, 0.35)
    print(f"   Lọc bỏ {len(dropped_035)} biến: {dropped_035} -> giữ {len(kept_035)} biến", flush=True)

    # 2. Hopkins statistic (1 con số gọn cho base_24 và filt_035)
    _, xc_b42_tmp = build_ohe_pair(x_enc, ALL_FIELDS, fit_idx_by_seed[42], check)
    _, xc_f42_tmp = build_ohe_pair(x_enc, kept_035, fit_idx_by_seed[42], check)
    hop_base = hopkins_statistic(xc_b42_tmp[:1500], m=150)
    hop_f035 = hopkins_statistic(xc_f42_tmp[:1500], m=150)
    print(f"   Hopkins: base_24={hop_base['hopkins_mean']:.4f} ± {hop_base['hopkins_std']:.4f} | "
          f"filt_035={hop_f035['hopkins_mean']:.4f} ± {hop_f035['hopkins_std']:.4f}", flush=True)

    # 3. Đối chứng 3 họ thuật toán sạch trên C6 (k=2) + ví dụ bẫy Ward filt_035
    print("[03] Đối chứng 3 họ thuật toán trên C6 (k=2, 3 seed)...", flush=True)
    comp_rows = []
    or_rows = []
    saved = {}

    def _eval_ohe_model(label: str, family: str, space: str, cols: list[str], method: str, no_miss: bool = False):
        preds, sils, mins, times = [], [], [], []
        s42_pack = None
        for sd in SEEDS_C6:
            xf, xc = build_ohe_pair(x_enc, cols, fit_idx_by_seed[sd], check, no_missing=no_miss)
            ts = perf_counter()
            if method == "Ward":
                fl = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(xf)
                ctrs = np.stack([xf[fl == i].mean(axis=0) for i in range(2)])
                pl = pairwise_distances_argmin(xc, ctrs)
            else:
                gmm = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=0.02, n_init=2, random_state=sd).fit(xf)
                fl = gmm.predict(xf)
                pl = gmm.predict(xc)
                ctrs = gmm.means_
            times.append(perf_counter() - ts)
            sils.append(float(silhouette_score(xc[:1500], pl[:1500])) if len(np.unique(pl[:1500])) > 1 else -1.0)
            mins.append(float(np.bincount(pl, minlength=2).min() / len(pl)))
            preds.append(pl)
            if sd == 42:
                s42_pack = (xf, xc, fl, pl, ctrs)
        aris = [adjusted_rand_score(preds[i], preds[j]) for i, j in combinations(range(3), 2)]
        p42 = orient_smaller_is_1(preds[0])
        m1 = float(df_check.loc[p42 == 1, ALL_FIELDS].isna().mean().mean())
        m2 = float(df_check.loc[p42 == 0, ALL_FIELDS].isna().mean().mean())
        comp_rows.append(
            {
                "family": family,
                "space": space,
                "model": label,
                "n_fit": 3000,
                "n_eval": 4000,
                "ARI": float(np.mean(aris)),
                "silhouette": float(np.mean(sils)),
                "min_share": float(min(mins)),
                "seconds_mean": float(np.mean(times)),
                "c1_n": int((p42 == 1).sum()),
                "c1_rate": float(y_chk[p42 == 1].mean()),
                "c2_rate": float(y_chk[p42 == 0].mean()),
                "missing_gap_pp": abs(m1 - m2) * 100.0,
            }
        )
        or_rows.extend(calc_or_pair(df_check, preds[0], label, orient="smaller"))
        saved[label] = {
            "xf": s42_pack[0], "xc": s42_pack[1], "fit_lab": s42_pack[2],
            "chk_lab": s42_pack[3], "centers": s42_pack[4], "chk_df": df_check, "orient": "smaller",
        }
        return p42

    ward_base_lab = _eval_ohe_model("C6 Ward gốc (base_24)", "Phân cấp (bẫy đối chứng)", "C6_OHE_base24", ALL_FIELDS, "Ward", False)
    _eval_ohe_model("C6 Ward lọc V≤0,35 (bẫy)", "Phân cấp (bẫy đối chứng)", "C6_OHE_filt035", kept_035, "Ward", False)
    gmm_base_lab = _eval_ohe_model("C6 GMM gốc (base_24)", "Phân phối (GMM)", "C6_OHE_base24", ALL_FIELDS, "GMM", False)
    _eval_ohe_model("C6 GMM lọc V≤0,35", "Phân phối (GMM)", "C6_OHE_filt035", kept_035, "GMM", False)
    _eval_ohe_model("C6 GMM No_Missing_Level", "Phân phối (GMM)", "C6_OHE_NoMissing", ALL_FIELDS, "GMM", True)

    # Gower_Classic + FastPAM1 (chỉ biến thể chuẩn sách giáo khoa!)
    print("[03] Chạy Gower_Classic + FastPAM1 (C6, 3 seed)...", flush=True)
    df_chk_ao = add_age_ord(df_check)
    preds_gw, sils_gw, mins_gw, times_gw = [], [], [], []
    # Ma trận con 1.500 dòng check để tính silhouette đúng metric Gower
    ranges_ref = {}
    df_fit42_ao = add_age_ord(d_all.iloc[fit_idx_by_seed[42]])
    for c in NUM_24:
        r_v = float(df_fit42_ao[c].max() - df_fit42_ao[c].min())
        ranges_ref[c] = r_v if r_v > 1e-12 else 1.0
    D_sil_gw = gower_submatrix(df_chk_ao.iloc[:1500], ranges_ref)
    for sd in SEEDS_C6:
        df_fit_ao = add_age_ord(d_all.iloc[fit_idx_by_seed[sd]])
        ts = perf_counter()
        _, pl, _ = gower_classic_fit_predict(df_fit_ao, df_chk_ao, seed=sd)
        times_gw.append(perf_counter() - ts)
        sils_gw.append(float(silhouette_score(D_sil_gw, pl[:1500], metric="precomputed")) if len(np.unique(pl[:1500])) > 1 else -1.0)
        mins_gw.append(float(np.bincount(pl, minlength=2).min() / len(pl)))
        preds_gw.append(pl)
    aris_gw = [adjusted_rand_score(preds_gw[i], preds_gw[j]) for i, j in combinations(range(3), 2)]
    p42_gw = orient_smaller_is_1(preds_gw[0])
    m1_gw = float(df_check.loc[p42_gw == 1, ALL_FIELDS].isna().mean().mean())
    m2_gw = float(df_check.loc[p42_gw == 0, ALL_FIELDS].isna().mean().mean())
    comp_rows.append(
        {
            "family": "Medoid (Gower + PAM)",
            "space": "C6_Mixed_Gower",
            "model": "C6 Gower_Classic + PAM",
            "n_fit": 3000,
            "n_eval": 4000,
            "ARI": float(np.mean(aris_gw)),
            "silhouette": float(np.mean(sils_gw)),
            "min_share": float(min(mins_gw)),
            "seconds_mean": float(np.mean(times_gw)),
            "c1_n": int((p42_gw == 1).sum()),
            "c1_rate": float(y_chk[p42_gw == 1].mean()),
            "c2_rate": float(y_chk[p42_gw == 0].mean()),
            "missing_gap_pp": abs(m1_gw - m2_gw) * 100.0,
        }
    )
    or_rows.extend(calc_or_pair(df_check, preds_gw[0], "C6 Gower_Classic + PAM", orient="smaller"))

    # C6_Mixed_Zscore: Euclidean & Cosine
    print("[03] Chạy C6_Mixed_Zscore (Euclidean & Cosine, 3 seed)...", flush=True)
    mixed_cache = {sd: build_mixed_zscore_pair(d_all, fit_idx_by_seed[sd], check) for sd in SEEDS_C6}
    mixed_euc_lab = None
    for metric in ("Euclidean", "Cosine"):
        preds, sils, mins, times = [], [], [], []
        s42_pack = None
        for sd in SEEDS_C6:
            xf, xc = mixed_cache[sd]
            ts = perf_counter()
            km = CleanKMeans(k=2, metric=metric, n_init=5, max_iter=60, seed=sd).fit(xf)
            pl = km.predict(xc)
            times.append(perf_counter() - ts)
            if metric == "Euclidean":
                sils.append(float(silhouette_score(xc[:1500], pl[:1500])))
            else:
                dc = np.nan_to_num(cdist(xc[:1500], xc[:1500], metric="cosine"), nan=1.0, posinf=2.0, neginf=0.0)
                np.fill_diagonal(dc, 0.0)
                sils.append(float(silhouette_score(dc, pl[:1500], metric="precomputed")))
            mins.append(float(np.bincount(pl, minlength=2).min() / len(pl)))
            preds.append(pl)
            if sd == 42:
                s42_pack = (xf, xc, km.labels_.copy(), pl.copy(), km.centers_.copy())
        aris = [adjusted_rand_score(preds[i], preds[j]) for i, j in combinations(range(3), 2)]
        p42 = orient_smaller_is_1(preds[0])
        if metric == "Euclidean":
            mixed_euc_lab = p42
        m1 = float(df_check.loc[p42 == 1, ALL_FIELDS].isna().mean().mean())
        m2 = float(df_check.loc[p42 == 0, ALL_FIELDS].isna().mean().mean())
        lbl = f"C6 Mixed_Z · {metric}"
        comp_rows.append(
            {
                "family": "Phân vùng (K-Means)",
                "space": "C6_Mixed_Zscore",
                "model": lbl,
                "n_fit": 3000,
                "n_eval": 4000,
                "ARI": float(np.mean(aris)),
                "silhouette": float(np.mean(sils)),
                "min_share": float(min(mins)),
                "seconds_mean": float(np.mean(times)),
                "c1_n": int((p42 == 1).sum()),
                "c1_rate": float(y_chk[p42 == 1].mean()),
                "c2_rate": float(y_chk[p42 == 0].mean()),
                "missing_gap_pp": abs(m1 - m2) * 100.0,
            }
        )
        or_rows.extend(calc_or_pair(df_check, preds[0], lbl, orient="smaller"))
        if metric == "Euclidean":
            saved[lbl] = {
                "xf": s42_pack[0], "xc": s42_pack[1], "fit_lab": s42_pack[2],
                "chk_lab": s42_pack[3], "centers": s42_pack[4], "chk_df": df_check, "orient": "smaller",
            }

    # 4. C5 MBKM (tái lập ngắn gọn để minh chứng Simpson's Paradox)
    print("[03] Tái lập C5 MBKM & Full-batch K-Means C4 (308.077 train)...", flush=True)
    feats_c4 = add_age_ord(train_full)[NUM_C4 + CAT_C4]
    prep_c4 = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_C4),
            ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"),
                                  OneHotEncoder(sparse_output=False, handle_unknown="ignore")), CAT_C4),
        ]
    )
    x_c4 = prep_c4.fit_transform(feats_c4).astype(np.float32)
    km_c5 = MiniBatchKMeans(n_clusters=2, n_init=10, batch_size=2048, random_state=42).fit(x_c4)
    c5_is_1 = orient_younger_is_1(train_full, km_c5.labels_)
    c5_tmp = train_full.copy()
    c5_tmp["c_is_1"] = c5_is_1
    c5_tmp["age_grp3"] = age3(c5_tmp)
    c5_sub = c5_tmp.dropna(subset=["AgeCategory", "Sex"]).copy()
    or_rows.append(fit_logit_or(c5_sub, "c_is_1", None, None, "Cụm 1 vs Cụm 2", "C5 MBKM (5 biến)"))
    or_rows.append(fit_logit_or(c5_sub, "c_is_1", "AgeCategory", None, "Cụm 1 vs Cụm 2", "C5 MBKM (5 biến)"))
    or_rows.append(fit_logit_or(c5_sub[c5_sub["age_grp3"] == "65+"], "c_is_1", None, None, "Cụm 1 vs 2 (riêng 65+)", "C5 MBKM (tầng 65+)"))

    # Full-batch K-Means C4 (Euclidean & Cosine, 308.077 train)
    sil_idx = np.random.default_rng(42).choice(len(x_c4), 3000, replace=False)
    orig_c4 = ["AgeCategory", "BMI", "SleepHours", "SmokerStatus", "PhysicalActivities"]
    y_tr = train_full[Y].to_numpy()
    for metric in ("Euclidean", "Cosine"):
        preds, sils, mins, times = [], [], [], []
        s42_km = None
        for sd in SEEDS_C4:
            ts = perf_counter()
            km = CleanKMeans(k=2, metric=metric, n_init=3, max_iter=30, seed=sd).fit(x_c4)
            times.append(perf_counter() - ts)
            preds.append(km.labels_)
            if metric == "Euclidean":
                sils.append(float(silhouette_score(x_c4[sil_idx], km.labels_[sil_idx])))
            else:
                dc = np.nan_to_num(cdist(x_c4[sil_idx], x_c4[sil_idx], metric="cosine"), nan=1.0, posinf=2.0, neginf=0.0)
                np.fill_diagonal(dc, 0.0)
                sils.append(float(silhouette_score(dc, km.labels_[sil_idx], metric="precomputed")))
            mins.append(float(np.bincount(km.labels_, minlength=2).min() / len(km.labels_)))
            if sd == 42:
                s42_km = km
        aris = [adjusted_rand_score(preds[i], preds[j]) for i, j in combinations(range(3), 2)]
        p42 = orient_younger_is_1(train_full, s42_km.labels_)
        m1 = float(train_full.loc[p42 == 1, orig_c4].isna().mean().mean())
        m2 = float(train_full.loc[p42 == 0, orig_c4].isna().mean().mean())
        lbl = f"C4 308k · {metric}"
        comp_rows.append(
            {
                "family": "Phân vùng (Full K-Means)",
                "space": "C4_Full_Zscore",
                "model": lbl,
                "n_fit": len(x_c4),
                "n_eval": len(x_c4),
                "ARI": float(np.mean(aris)),
                "silhouette": float(np.mean(sils)),
                "min_share": float(min(mins)),
                "seconds_mean": float(np.mean(times)),
                "c1_n": int((p42 == 1).sum()),
                "c1_rate": float(y_tr[p42 == 1].mean()),
                "c2_rate": float(y_tr[p42 == 0].mean()),
                "missing_gap_pp": abs(m1 - m2) * 100.0,
            }
        )
        or_rows.extend(calc_or_pair(train_full, s42_km.labels_, lbl, orient="younger"))
        if metric == "Euclidean":
            saved[lbl] = {
                "xf": x_c4, "xc": x_c4, "fit_lab": s42_km.labels_.copy(),
                "chk_lab": s42_km.labels_.copy(), "centers": s42_km.centers_.copy(),
                "chk_df": d_all, "orient": "younger",
            }

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "clustering_c6_comparison.csv", index=False)
    or_df = pd.DataFrame(or_rows)
    or_df.to_csv(OUT_DIR / "clustering_posthoc_or.csv", index=False)

    # 5. Ablation 4 khối biến + No_Missing_Level (Ward & GMM)
    print("[03] Chạy Ablation 4 khối biến + No_Missing_Level (k=2)...", flush=True)
    ablation_defs = {
        "Only_Demo_Behav": BLOCKS["Demo_Behav"],
        "Only_Health_Teeth": BLOCKS["Health_Teeth"],
        "Only_Comorb": BLOCKS["Comorb"],
        "Only_Function": BLOCKS["Function"],
        "Drop_Demo_Behav": [c for c in ALL_FIELDS if c not in BLOCKS["Demo_Behav"]],
        "Drop_Health_Teeth": [c for c in ALL_FIELDS if c not in BLOCKS["Health_Teeth"]],
        "Drop_Comorb": [c for c in ALL_FIELDS if c not in BLOCKS["Comorb"]],
        "Drop_Function": [c for c in ALL_FIELDS if c not in BLOCKS["Function"]],
        "No_Missing_Level": ALL_FIELDS,
    }
    ab_rows = []
    for var_name, cols in ablation_defs.items():
        no_m = var_name == "No_Missing_Level"
        for method in ("Ward", "Gaussian mixture"):
            preds, sils, mins = [], [], []
            for sd in SEEDS_C6:
                xf, xc = build_ohe_pair(x_enc, cols, fit_idx_by_seed[sd], check, no_missing=no_m)
                if method == "Ward":
                    fl = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(xf)
                    ctrs = np.stack([xf[fl == i].mean(axis=0) for i in range(2)])
                    pl = pairwise_distances_argmin(xc, ctrs)
                else:
                    gmm = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=0.02, n_init=2, random_state=sd).fit(xf)
                    pl = gmm.predict(xc)
                sils.append(float(silhouette_score(xc[:1500], pl[:1500])) if len(np.unique(pl[:1500])) > 1 else -1.0)
                mins.append(float(np.bincount(pl, minlength=2).min() / len(pl)))
                preds.append(pl)
            aris = [adjusted_rand_score(preds[i], preds[j]) for i, j in combinations(range(3), 2)]
            p42 = orient_smaller_is_1(preds[0])
            ref42 = ward_base_lab if method == "Ward" else gmm_base_lab
            ab_rows.append(
                {
                    "variant": var_name,
                    "n_fields": len(cols),
                    "method": method,
                    "ARI_stability": float(np.mean(aris)),
                    "silhouette": float(np.mean(sils)),
                    "min_share": float(min(mins)),
                    "ARI_vs_base24": float(adjusted_rand_score(p42, ref42)),
                    "c1_n": int((p42 == 1).sum()),
                    "c1_rate": float(y_chk[p42 == 1].mean()),
                    "c2_rate": float(y_chk[p42 == 0].mean()),
                    "c1_missing_avg_pct": float(df_check.loc[p42 == 1, ALL_FIELDS].isna().mean().mean() * 100.0),
                    "c2_missing_avg_pct": float(df_check.loc[p42 == 0, ALL_FIELDS].isna().mean().mean() * 100.0),
                }
            )
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(OUT_DIR / "clustering_ablation.csv", index=False)

    # 6. Chẩn đoán điểm xa tâm (FLAG-ONLY, không gán lại cứng)
    print("[03] Chẩn đoán điểm xa tâm (DistZ > 2 & IQR fence, flag-only)...", flush=True)
    diag_targets = [
        ("C6 Ward gốc (base_24)", "C6 Ward base_24"),
        ("C6 GMM gốc (base_24)", "C6 GMM base_24"),
        ("C6 GMM No_Missing_Level", "C6 GMM NoMissing"),
        ("C6 Mixed_Z · Euclidean", "C6 Mixed_Z Euclid"),
        ("C4 308k · Euclidean", "C4 Euclid 308k"),
    ]
    diag_rows = []
    for key_m, nice_name in diag_targets:
        m = saved[key_m]
        cdf = m["chk_df"].copy()
        f_miss = orig_c4 if nice_name.startswith("C4") else ALL_FIELDS
        cdf["_miss"] = cdf[f_miss].isna().mean(axis=1) * 100.0
        cdf["_comorb"] = cdf[COMORB].eq("Yes").sum(axis=1)
        cdf["_func"] = cdf[FUNCTION].eq("Yes").sum(axis=1)
        cdf["_age65"] = cdf["AgeCategory"].isin(AGES[9:]).astype(float).where(cdf["AgeCategory"].notna())
        cdf["_c1"] = orient_smaller_is_1(m["chk_lab"]) if m["orient"] == "smaller" else orient_younger_is_1(cdf, m["chk_lab"])
        cdf["age_grp3"] = age3(cdf)

        flags = compute_distant_flags(m["xf"], m["fit_lab"], m["xc"], m["chk_lab"], m["centers"])
        for rule_name, flg in flags.items():
            n_d, n_c = int(flg.sum()), int((~flg).sum())
            if n_d == 0 or n_c == 0:
                continue
            cdf["_dist"] = flg.astype(int)
            g1, g0 = cdf[flg], cdf[~flg]
            k1, k0 = int(g1[Y].sum()), int(g0[Y].sum())
            if len(cdf) > 10000:
                _, p_val, _, _ = chi2_contingency([[k1, n_d - k1], [k0, n_c - k0]])
            else:
                _, p_val = fisher_exact([[k1, n_d - k1], [k0, n_c - k0]])
            r_cr = fit_logit_or(cdf, "_dist", None, None, f"Xa tâm ({rule_name}) vs Lõi", nice_name)
            r_ad = fit_logit_or(cdf, "_dist", "AgeCategory", ["_c1"], f"Xa tâm ({rule_name}) vs Lõi", nice_name)
            if (not r_ad["converged"]) or r_ad["se"] > 2.0 or np.isnan(r_ad["OR"]):
                r_ad = fit_logit_or(cdf, "_dist", "age_grp3", ["_c1"], f"Xa tâm ({rule_name}) vs Lõi", nice_name)
            diag_rows.append(
                {
                    "model": nice_name,
                    "rule": rule_name,
                    "n_distant": n_d,
                    "share_distant_pct": n_d / len(cdf) * 100.0,
                    "miss_distant_pct": float(g1["_miss"].mean()),
                    "miss_core_pct": float(g0["_miss"].mean()),
                    "comorb_distant": float(g1["_comorb"].mean()),
                    "comorb_core": float(g0["_comorb"].mean()),
                    "func_distant": float(g1["_func"].mean()),
                    "func_core": float(g0["_func"].mean()),
                    "age65_distant_pct": float(g1["_age65"].mean() * 100.0),
                    "age65_core_pct": float(g0["_age65"].mean() * 100.0),
                    "rate_distant_pct": float(g1[Y].mean() * 100.0),
                    "rate_core_pct": float(g0[Y].mean() * 100.0),
                    "p_rate": float(p_val),
                    "or_crude": r_cr["OR"],
                    "or_adj": r_ad["OR"],
                    "or_adj_ci_low": r_ad["ci_low"],
                    "or_adj_ci_high": r_ad["ci_high"],
                    "or_adj_p": r_ad["p_value"],
                }
            )
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT_DIR / "clustering_outlier_diagnostics.csv", index=False)

    print("[03] Xuất fig03_clustering_profiles_and_or.png & fig04_outlier_diagnostics.png...", flush=True)
    make_charts(df_check, gmm_base_lab, ward_base_lab, mixed_euc_lab, or_df, diag_df)

    elapsed = perf_counter() - t0
    print(f"[03] DONE in {elapsed:.1f}s", flush=True)
    return {
        "module": "refined_clusters",
        "elapsed_seconds": round(elapsed, 2),
        "hopkins": {"base_24": hop_base, "filt_035": hop_f035},
        "cramers_v_035_dropped": dropped_035,
        "outputs": [
            "clustering_c6_comparison.csv",
            "clustering_ablation.csv",
            "clustering_posthoc_or.csv",
            "clustering_outlier_diagnostics.csv",
            "fig03_clustering_profiles_and_or.png",
            "fig04_outlier_diagnostics.png",
        ],
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
