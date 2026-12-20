"""Sensitivity to sample size and missingness. Same fixed bins on all train folds."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as ap, roc_auc_score
from threadpoolctl import threadpool_limits
from src.research.models import design, encode, lr, rank
from src.analysis.discover import get_data
from src.common import OUT, Y, FEATURES, stamp

R = OUT / "research" / "scale"


def main():
    R.mkdir(exist_ok=True, parents=True)
    d, cols = get_data()
    x = encode(d, cols)
    y = d[Y].to_numpy()
    del d
    pred = {}
    rows = []
    settings = []
    for f, (tr, va) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=42).split(x, y), 1
    ):
        a, b = x.iloc[tr], x.iloc[va]
        z, v, names = design(a, b, cols)

        def record(key, keys, train, check):
            print(f, key, len(keys), flush=True)
            p = lr().fit(train, y[tr]).predict_proba(check)[:, 1]
            pred.setdefault(key, np.full(len(y), np.nan))[va] = p
            rows.append(
                dict(
                    model=key,
                    fold=f,
                    n=len(p),
                    positive=y[va].sum(),
                    AP=ap(y[va], p),
                    AUC=roc_auc_score(y[va], p),
                )
            )
            settings.append(dict(model=key, fold=f, variables="|".join(keys)))

        record(
            "Missing only",
            cols,
            a.eq("?").to_numpy(dtype=float),
            b.eq("?").to_numpy(dtype=float),
        )
        mask = np.isin(names, FEATURES)
        record("E2", FEATURES, z[:, mask], v[:, mask])
        record("E3", cols, z, v)
        fit = LogisticRegression(
            solver="liblinear", l1_ratio=1, C=0.01, max_iter=300, random_state=42
        ).fit(z, y[tr])
        selected = rank(names, fit.coef_[0])
        keep = list(selected[selected > 0].index)
        mask = np.isin(names, keep)
        record("E6", keep, z[:, mask], v[:, mask])
        mode = {k: a[k][a[k] != "?"].value_counts().index[0] for k in cols}

        def fill(df):
            return pd.DataFrame({k: df[k].replace("?", mode[k]) for k in cols})

        zz, vv, _ = design(fill(a), fill(b), cols)
        record("E3 mode", cols, zz, vv)
    for k, p in pred.items():
        assert np.isfinite(p).all()
        rows.append(
            dict(
                model=k,
                fold="OOF",
                n=len(p),
                positive=y.sum(),
                AP=ap(y, p),
                AUC=roc_auc_score(y, p),
            )
        )
        print(rows[-1])
    pd.DataFrame(rows).to_csv(R / "metrics.csv", index=False)
    pd.DataFrame(settings).to_csv(R / "selected.csv", index=False)
    stamp(
        R,
        "run",
        dict(train=len(y)),
        design="Three stratified folds, missing-only controls, categorical mode learned per fold, original L1 C=0.01.",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
