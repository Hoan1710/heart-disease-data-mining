"""Paired exploratory experiments on train. Fold-specific selection by original variable."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    average_precision_score as ap,
    roc_auc_score,
    brier_score_loss,
    mutual_info_score,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.naive_bayes import BernoulliNB
from threadpoolctl import threadpool_limits
from src.analysis.discover import get_data, bucket, COMORB, FUNCTION
from src.common import FEATURES, Y, OUT, stamp

R = OUT / "research" / "models"
groups = {
    "Dân số": ["AgeCategory", "Sex", "State", "RaceEthnicityCategory"],
    "Bệnh kèm": COMORB,
    "Chức năng": FUNCTION,
    "Sức khỏe": [
        "GeneralHealth",
        "MentalHealthDays",
        "PhysicalHealthDays",
        "RemovedTeeth",
    ],
    "Hành vi": [
        "PhysicalActivities",
        "SleepHours",
        "SmokerStatus",
        "ECigaretteUsage",
        "AlcoholDrinkers",
        "HighRiskLastYear",
    ],
    "Thể trạng": ["BMI", "HeightInMeters", "WeightInKilograms"],
    "Chăm sóc và xét nghiệm": [
        "ChestScan",
        "LastCheckupTime",
        "HIVTesting",
        "CovidPos",
        "FluVaxLast12",
        "PneumoVaxEver",
        "TetanusLast10Tdap",
    ],
}


def lr():
    return LogisticRegression(solver="lbfgs", max_iter=400, tol=1e-5)


def encode(d, cols):
    # Fixed bins only, no full-sample quantiles or learnt cutpoints.
    x = {}
    for k in cols:
        if k == "HeightInMeters":
            v = pd.cut(d[k], [-np.inf, 1.55, 1.65, 1.75, 1.85, np.inf])
        elif k == "WeightInKilograms":
            v = pd.cut(d[k], [-np.inf, 55, 70, 85, 100, np.inf])
        else:
            v = bucket(d, k)
        x[k] = v.astype("string").fillna("?")
    return pd.DataFrame(x).reset_index(drop=True)


def design(a, b, keys):
    enc = OneHotEncoder(handle_unknown="ignore")
    z = enc.fit_transform(a[keys])
    return z, enc.transform(b[keys]), np.repeat(keys, [len(x) for x in enc.categories_])


def rank(names, score):
    return pd.Series(np.abs(score)).groupby(names).sum().sort_values(ascending=False)


def path(a, b, y, cols):
    z, v, names = design(a, b, cols)
    keys = cols
    for size in (38, 30, 22, 14, 8):
        keys = keys[:size]
        m = np.isin(names, keys)
        fit = lr().fit(z[:, m], y)
        yield keys, fit.predict_proba(v[:, m])[:, 1]
        keys = rank(names[m], fit.coef_[0]).index.tolist()


def recursive(a, y, cols, fold, log):
    scores = {}
    for i, (tr, va) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=42).split(a, y)
    ):
        for keys, p in path(a.iloc[tr], a.iloc[va], y[tr], cols):
            score = ap(y[va], p)
            scores.setdefault(len(keys), []).append(score)
            log.append(dict(fold=fold, inner=i + 1, size=len(keys), AP=score))
    size = max(scores, key=lambda k: np.mean(scores[k]))
    return next(keys for keys, _ in path(a, a.iloc[:2], y, cols) if len(keys) == size)


def main():
    R.mkdir(exist_ok=True, parents=True)
    d, cols = get_data()
    assert sorted(sum(groups.values(), [])) == sorted(cols)
    idx, _ = train_test_split(
        np.arange(len(d)), train_size=60000, stratify=d[Y], random_state=42
    )
    x = encode(d.iloc[idx], cols)
    y = d[Y].to_numpy()[idx]
    del d
    for i, (k, j) in enumerate(
        [
            ("AgeCategory", "Sex"),
            ("AgeCategory", "HadDiabetes"),
            ("PhysicalHealthDays", "MentalHealthDays"),
            ("DifficultyWalking", "PhysicalActivities"),
        ]
    ):
        x[k + "*" + j] = x[k] + "|" + x[j]
    oof = {}
    rows = []
    ex = []
    inner = []
    choices = []

    def measure(name, f, yy, p):
        rows.append(
            dict(
                model=name,
                fold=f,
                n=len(p),
                positive=int(yy.sum()),
                AP=ap(yy, p),
                AUC=roc_auc_score(yy, p),
                Brier=brier_score_loss(yy, p),
            )
        )

    for f, (tr, va) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=42).split(x, y), 1
    ):
        a, b = x.iloc[tr], x.iloc[va]
        t = y[tr]
        u = y[va]
        z, v, names = design(a, b, list(x))
        full = np.isin(names, cols)

        def record(name, p, keys):
            oof.setdefault(name, np.full(len(y), np.nan))[va] = p
            measure(name, f, u, p)
            choices.append(
                dict(model=name, fold=f, count=len(keys), variables="|".join(keys))
            )

        record("E0 Prior", np.full(len(u), t.mean()), [])
        fit = lr().fit(z[:, full], t)
        w = fit.coef_[0]
        ns = names[full]
        mu = np.asarray(z[:, full].mean(axis=0)).ravel()
        # Exact interventional linear SHAP in log-odds. Rank only using training frequencies.
        strength = rank(ns, 2 * mu * (1 - mu) * abs(w))
        lasso = LogisticRegression(
            solver="liblinear", l1_ratio=1, C=0.01, max_iter=300, random_state=42
        ).fit(z[:, full], t)
        l1 = rank(ns, lasso.coef_[0])
        print("Fold", f, "inner CV", flush=True)
        sets = {
            "E1 Tuổi và giới": ["AgeCategory", "Sex"],
            "E2 Tám biến": FEATURES,
            "E3 Đủ 38": cols,
            "E4 Hạn chế": groups["Dân số"] + groups["Hành vi"] + ["BMI"],
            "E5 MI 15": sorted(
                cols, key=lambda k: mutual_info_score(a[k], t), reverse=True
            )[:15],
            "E6 L1": list(l1[l1 > 0].index),
            "E7 RFECV": recursive(a, t, cols, f, inner),
            "E8 SHAP 15": strength.index[:15].tolist(),
            "E9 Tương tác": list(x),
        }
        sets.update(
            {
                "E10 Bỏ " + k: [s for s in cols if s not in fields]
                for k, fields in groups.items()
            }
        )
        for name, keys in sets.items():
            mask = np.isin(names, keys)
            m = fit if keys == cols else lr().fit(z[:, mask], t)
            record(name, m.predict_proba(v[:, mask])[:, 1], keys)
        # Attribute one-hot groups together, retaining cancellations within a variable.
        score = fit.decision_function(v[:, full])
        base = fit.intercept_[0] + mu @ w
        summed = np.full(len(u), base)
        rng = np.random.default_rng(42 + f)
        for k in cols:
            ii = ns == k
            term = v[:, full][:, ii] @ w[ii]
            phi = term - mu[ii] @ w[ii]
            summed += phi
            drop = [
                ap(u, score) - ap(u, score - term + rng.permutation(term))
                for _ in range(5)
            ]
            ex.append(
                dict(
                    fold=f,
                    variable=k,
                    SHAP=np.abs(phi).mean(),
                    permutation=np.mean(drop),
                    coef_range=np.ptp(w[ii]),
                )
            )
        np.testing.assert_allclose(score, summed, atol=1e-8)
        print("Fold", f, "classifiers", flush=True)
        models = {
            "Bernoulli NB": BernoulliNB(),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=60, random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=80,
                max_depth=16,
                min_samples_leaf=12,
                n_jobs=2,
                random_state=42,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=80,
                max_depth=16,
                min_samples_leaf=12,
                n_jobs=2,
                random_state=42,
            ),
            "AdaBoost": AdaBoostClassifier(n_estimators=45, random_state=42),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_iter=75, max_leaf_nodes=15, early_stopping=False, random_state=42
            ),
        }
        for name, m in models.items():
            dense = name.startswith(("Hist", "Random", "Extra"))
            aa, bb = z[:, full], v[:, full]
            if dense:
                aa, bb = aa.toarray().astype("float32"), bb.toarray().astype("float32")
            record(name, m.fit(aa, t).predict_proba(bb)[:, 1], cols)
        print("Done", f, flush=True)
    for key, p in oof.items():
        assert np.isfinite(p).all()
        measure(key, "OOF", y, p)
    for name, table in dict(
        metrics=rows, importance=ex, rfecv=inner, selected=choices
    ).items():
        pd.DataFrame(table).assign(split="train").to_csv(
            R / (name + ".csv"), index=False
        )
    stamp(
        R,
        "run",
        dict(train=len(y)),
        groups=groups,
        design="Fixed bins, missing level, 3 outer folds, grouped recursive elimination 3 inner folds, logistic refit. MI and linear SHAP top 15. Permutation 5 repeats.",
        estimators={k: str(m) for k, m in models.items()},
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
