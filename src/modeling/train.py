"""Validation-only selection. No test evaluation in this module."""

import itertools
import json
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from src.common import CAT, NUM, FEATURES, ROOT, MODEL, Y, CONTRACT, load, stamp, digest, locked


def pipeline(kind, weight=None, **params):
    blocks = [
        (
            "cat",
            make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            FEATURES[:2] if kind == "M1" else CAT,
        )
    ]
    if kind != "M1":
        blocks.append(
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM)
        )
    if kind == "M0":
        clf = DummyClassifier(strategy="prior")
    elif kind == "M3":
        clf = RandomForestClassifier(
            n_estimators=200, n_jobs=4, random_state=42, class_weight=weight, **params
        )
    else:
        clf = LogisticRegression(
            max_iter=500, solver="newton-cholesky", class_weight=weight, **params
        )
    return make_pipeline(ColumnTransformer(blocks), clf)


def metrics(y, p, t):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    return dict(
        n=len(y),
        positive=int(y.sum()),
        prior=float(y.mean()),
        threshold=float(t),
        AP=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        precision=tp / (tp + fp) if tp + fp else np.nan,
        recall=tp / (tp + fn) if tp + fn else np.nan,
        F1=2 * tp / (2 * tp + fp + fn),
        F2=5 * tp / (5 * tp + fp + 4 * fn),
        TP=tp,
        FP=fp,
        TN=tn,
        FN=fn,
    )


def main():
    if (MODEL / "evaluation.json").exists():
        raise RuntimeError("Existing test evaluation. Train in a separate clean copy.")
    tr = load("train")
    sample, _ = train_test_split(tr, train_size=60000, stratify=tr[Y], random_state=42)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(sample, sample[Y]))
    chosen = {
        "M0": ("M0", None, {}),
        "M1": ("M1", None, {}),
        "M2_control": ("M2", None, {"C": 1.0}),
    }
    cv = []
    grids = {
        "M2": [dict(C=c) for c in [0.1, 1.0]],
        "M3": [
            dict(max_depth=d, min_samples_leaf=l) for d, l in itertools.product([8, 16], [30, 5])
        ],
    }
    for kind, grid in grids.items():
        for weight in (None, "balanced"):
            label = kind + ("_balanced" if weight else "_default")
            means = []
            for params in grid:
                scores = []
                start = perf_counter()
                with warnings.catch_warnings(record=True) as ws:
                    for a, b in folds:
                        pipe = pipeline(kind, weight, **params)
                        pipe.fit(sample.iloc[a][FEATURES], sample.iloc[a][Y])
                        p = pipe.predict_proba(sample.iloc[b][FEATURES])[:, 1]
                        scores.append(average_precision_score(sample.iloc[b][Y], p))
                means.append(np.mean(scores))
                cv.append(
                    dict(
                        model=label,
                        params=json.dumps(params),
                        fold1=scores[0],
                        fold2=scores[1],
                        fold3=scores[2],
                        mean=means[-1],
                        sd=np.std(scores, ddof=1),
                        seconds=perf_counter() - start,
                        warnings=" | ".join(str(w.message) for w in ws),
                    )
                )
                print(label, params, means[-1])
                pd.DataFrame(cv).to_csv(MODEL / "cv.csv", index=False)
            chosen[label] = (kind, weight, grid[int(np.argmax(means))])
    val = load("validation")
    rows = []
    best = None
    for label, (kind, weight, params) in chosen.items():
        cols = FEATURES[:2] if kind == "M1" else FEATURES
        start = perf_counter()
        pipe = pipeline(kind, weight, **params).fit(tr[cols], tr[Y])
        elapsed = perf_counter() - start
        p = pipe.predict_proba(val[cols])[:, 1]
        row = dict(
            model=label,
            split="validation",
            mode="fixed",
            seconds=elapsed,
            params=json.dumps(params),
            **metrics(val[Y], p, 0.5)
        )
        rows.append(row)
        print(label, row["AP"])
        if kind == "M0":
            assert np.isclose(row["AP"], row["prior"])
        if label in ["M0", "M1", "M2_control"]:
            continue
        key = (round(row["AP"], 6), kind == "M2", weight is None)
        if best is None or key > best[0]:
            best = (key, pipe, p, row)
    _, pipe, p, row = best
    prec, rec, ts = precision_recall_curve(val[Y], p)
    f = 5 * prec[:-1] * rec[:-1] / np.maximum(4 * prec[:-1] + rec[:-1], 1e-30)
    t = float(ts[np.lexsort((ts, rec[:-1], f))[-1]])
    final = {**row, **metrics(val[Y], p, t), "mode": "locked"}
    rows.append(final)
    pd.DataFrame(rows).to_csv(MODEL / "metrics.csv", index=False)
    path = MODEL / "pipeline.joblib"
    joblib.dump(pipe, path, compress=3)
    example = json.loads((ROOT / "configs/example_input.json").read_text("utf8"))
    score = float(pipe.predict_proba(pd.DataFrame([example]))[0, 1])
    names = pipe[0].get_feature_names_out()
    mapping = [next(c for c in FEATURES if n.split("__")[1].split("_")[0] == c) for n in names]
    stamp(
        MODEL,
        "model_meta",
        {"train": len(tr), "cv": len(sample), "validation": len(val)},
        hash=digest(path),
        features=FEATURES,
        schema={k: CONTRACT["columns"][k] for k in FEATURES},
        encoded=names.tolist(),
        mapping=mapping,
        positive_class=1,
        classes=[0, 1],
        unit="predict_proba class 1",
        model=row["model"],
        params=pipe[-1].get_params(),
        threshold=t,
        validation=final,
        example=example,
        score=score,
        criterion="AP rounded 6, Logistic, default. Max F2 then recall then threshold. score >= threshold",
        test_plan="AP ROC-AUC PR precision recall F1 F2 confusion. Errors by age3 and sex.",
    )
    locked()
    print(final)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
