"""Compare health profiles without using labels for fitting or selection."""

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
    pairwise_distances_argmin,
)
from threadpoolctl import threadpool_limits
from src.common import OUT, Y, stamp
from src.analysis.discover import get_data, FUNCTION, COMORB
from src.research.models import encode

R = OUT / "research" / "clusters"


def main():
    R.mkdir(exist_ok=True, parents=True)
    d, _ = get_data()
    fields = (
        [
            "AgeCategory",
            "Sex",
            "BMI",
            "SleepHours",
            "SmokerStatus",
            "PhysicalActivities",
            "GeneralHealth",
            "PhysicalHealthDays",
            "MentalHealthDays",
            "RemovedTeeth",
        ]
        + COMORB
        + FUNCTION
    )
    x = encode(d, fields)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x))
    pool, check = idx[:20000], idx[20000:24000]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    z = enc.fit_transform(x.iloc[pool])
    v = enc.transform(x.iloc[check])
    runs = []
    models = {}
    summary = []
    for method in ["MiniBatchKMeans", "Ward", "Gaussian mixture"]:
        for k in range(2, 6):
            preds = []
            sil = []
            mins = []
            for seed in [42, 21, 84]:
                a = z[np.random.default_rng(seed).choice(len(z), 3000, replace=False)]
                if method == "Ward":
                    lab = AgglomerativeClustering(
                        n_clusters=k, linkage="ward"
                    ).fit_predict(a)
                    centers = np.stack([a[lab == i].mean(axis=0) for i in range(k)])

                    def assign(b):
                        return pairwise_distances_argmin(b, centers)

                elif method == "Gaussian mixture":
                    assign = (
                        GaussianMixture(
                            n_components=k,
                            covariance_type="diag",
                            reg_covar=0.02,
                            n_init=2,
                            random_state=seed,
                        )
                        .fit(a)
                        .predict
                    )
                else:
                    assign = (
                        MiniBatchKMeans(
                            n_clusters=k, n_init=5, random_state=seed, batch_size=512
                        )
                        .fit(a)
                        .predict
                    )
                p = assign(v)
                if seed == 42:
                    models[method, k] = p
                s = (
                    silhouette_score(v[:1500], p[:1500])
                    if len(np.unique(p[:1500])) > 1
                    else -1
                )
                m = np.bincount(p, minlength=k).min() / len(p)
                preds.append(p)
                sil.append(s)
                mins.append(m)
                runs.append(
                    dict(method=method, k=k, seed=seed, silhouette=s, min_share=m)
                )
            ari = [
                adjusted_rand_score(preds[i], preds[j])
                for i, j in [(0, 1), (0, 2), (1, 2)]
            ]
            summary.append(
                dict(
                    method=method,
                    k=k,
                    ARI=np.mean(ari),
                    silhouette=np.mean(sil),
                    min_share=min(mins),
                )
            )
        print(method, flush=True)
    table = pd.DataFrame(summary).sort_values(["silhouette", "ARI"], ascending=False)
    best = table.query("min_share>=0.05 and ARI>=0.5").iloc[0]
    p = models[best.method, int(best.k)]
    profile = []
    for i in range(int(best.k)):
        a = d.iloc[check[p == i]]
        profile.append(
            dict(
                cluster=i + 1,
                n=len(a),
                positive=a[Y].sum(),
                rate=a[Y].mean(),
                BMI=a.BMI.mean(),
                sleep=a.SleepHours.mean(),
                missing=a[fields].isna().mean().mean(),
                **{
                    j: a[j].eq("Yes").astype(float).where(a[j].notna()).mean()
                    for j in COMORB + FUNCTION + ["PhysicalActivities"]
                }
            )
        )
    for name, t in [
        ("runs", pd.DataFrame(runs)),
        ("summary", table),
        ("profile", pd.DataFrame(profile)),
    ]:
        t.to_csv(R / (name + ".csv"), index=False)
    stamp(
        R,
        "run",
        dict(train=len(d), pool=len(pool), fit=3000, check=len(v), silhouette=1500),
        fields=fields,
        seeds=[42, 21, 84],
        selection="Max mean silhouette then ARI, min share 5%, ARI>=.5. Ward assigned by nearest centroid. Profile seed 42, Yes among available.",
        best=best.to_dict(),
    )
    print(best)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
