"""Fit clusters without outcomes, freeze before profiling."""

from time import perf_counter
from itertools import combinations
import joblib
import pandas as pd
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import silhouette_score, adjusted_rand_score
from threadpoolctl import threadpool_limits
from src.common import OUT, AGES, Y, load, age3, digest, stamp

DIR = OUT / "mining"
NUM = ["BMI", "SleepHours", "Age"]
CAT = ["SmokerStatus", "PhysicalActivities"]


def features(d):
    return d.assign(Age=d.AgeCategory.map(dict(zip(AGES, range(13)))))[NUM + CAT]


def main():
    prep = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="Missing"),
                    OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                ),
                CAT,
            ),
        ]
    )
    train = load("train", labels=False)
    x = prep.fit_transform(features(train))
    rng = np.random.default_rng(42)
    sample = rng.choice(len(x), 3000, replace=False)
    diff = np.square(x[rng.integers(len(x), size=5000)] - x[rng.integers(len(x), size=5000)]).mean(
        axis=0
    )
    names = prep.get_feature_names_out()
    dist = {
        col: float(
            sum(v for v, n in zip(diff, names) if n.split("__")[1].split("_")[0] == col)
            / diff.sum()
        )
        for col in NUM + CAT
    }
    results = []
    models = {}
    for k in range(2, 7):
        rows = []
        preds = []
        for seed in (21, 42, 84):
            start = perf_counter()
            km = MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=2048, random_state=seed).fit(x)
            preds.append(km.labels_)
            if seed == 42:
                models[k] = km
            rows.append(
                dict(
                    k=k,
                    seed=seed,
                    inertia=km.inertia_,
                    min_share=np.bincount(km.labels_).min() / len(x),
                    silhouette=silhouette_score(x[sample], km.labels_[sample]),
                    seconds=perf_counter() - start,
                )
            )
        ari = [adjusted_rand_score(a, b) for a, b in combinations(preds, 2)]
        results.extend(
            dict(**r, ari=np.mean(ari), ari_21_42=ari[0], ari_21_84=ari[1], ari_42_84=ari[2])
            for r in rows
        )
    grid = pd.DataFrame(results)
    grid.to_csv(DIR / "cluster_search.csv", index=False)
    summary = grid.groupby("k").agg({"silhouette": "mean", "ari": "mean", "min_share": "min"})
    valid = summary[(summary.ari >= 0.7) & (summary.min_share >= 0.03)]
    k = int(
        valid[valid.silhouette >= valid.silhouette.max() - 0.02].index.min()
        if len(valid)
        else summary.ari.idxmax()
    )
    print(summary, k)
    path = DIR / "centers.joblib"
    model = models[k]
    del model.labels_
    joblib.dump((prep, model), path)
    stamp(
        DIR,
        "cluster_meta",
        dict(train=len(x)),
        k=k,
        stable=bool(len(valid)),
        hash=digest(path),
        distance_share=dist,
        params=model.get_params(),
        criterion="min share .03, ARI .70, smallest k within .02 of top silhouette else best ARI",
    )
    profiles = []
    strata = []
    for split in ["train", "validation"]:
        d = load(split)
        d["cluster_id"] = model.predict(prep.transform(features(d))) + 1
        d["band"] = age3(d)
        for cid, g in d.groupby("cluster_id"):
            older = (g.band.dropna() == "65+").mean()
            inactive = (g.PhysicalActivities.dropna() == "No").mean()
            smoking = g.SmokerStatus.dropna().str.startswith("Current").mean()
            profiles.append(
                dict(
                    cluster_id=cid,
                    split=split,
                    n=len(g),
                    positive=g[Y].sum(),
                    rate=g[Y].mean(),
                    share=len(g) / len(d),
                    age_mode=g.AgeCategory.mode()[0],
                    older=older,
                    smoking=smoking,
                    inactive=inactive,
                    BMI=g.BMI.median(),
                    hours=g.SleepHours.median(),
                    description=f"≥65 tuổi {older:.1%} · không vận động {inactive:.1%}",
                    **{
                        "missing_" + v: g[v].isna().sum()
                        for v in CAT + ["BMI", "SleepHours", "AgeCategory"]
                    },
                )
            )
        strata.append(
            d.groupby(["cluster_id", "band"], dropna=False)[Y]
            .agg(n="size", positive="sum", rate="mean")
            .reset_index()
            .assign(split=split)
        )
    pd.DataFrame(profiles).to_csv(DIR / "clusters.csv", index=False)
    pd.concat(strata).to_csv(DIR / "cluster_age.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
