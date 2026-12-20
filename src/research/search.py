"""Discover on 70% of train, re-count fixed candidates on remaining 30%."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, false_discovery_control, fisher_exact
from statsmodels.stats.proportion import proportion_confint, confint_proportions_2indep
from sklearn.model_selection import train_test_split
from src.common import OUT, Y, AGES, stamp
from src.analysis.discover import get_data
from src.research.models import encode

R = OUT / "research" / "search"


def audit(d, cols):
    out = []
    for k in cols:
        miss = d[k].isna()
        n = miss.sum()
        p = d.loc[miss, Y].sum()
        a = len(d) - n
        b = d[Y].sum() - p
        prob = fisher_exact([[p, n - p], [b, a - b]]).pvalue if n else 1.0
        out.append(
            dict(
                variable=k,
                missing=n,
                missing_pos=p,
                available=a,
                available_pos=b,
                delta=p / n - b / a if n else np.nan,
                p=prob,
            )
        )
    tab = pd.DataFrame(out)
    tab["q"] = false_discovery_control(tab.p)
    tab.sort_values("delta").to_csv(R / "missing.csv", index=False)


def main():
    R.mkdir(exist_ok=True, parents=True)
    d, cols = get_data()
    audit(d, cols)
    x = encode(d, cols)
    y = d[Y].to_numpy(dtype=np.int32)
    tr, va = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    labels = {}
    codes = {}
    sizes = {}
    for k in cols:
        v, names = pd.factorize(x[k].replace("?", pd.NA), sort=True)
        codes[k] = v.astype(np.int32) + 1
        labels[k] = ["?"] + names.tolist()
        sizes[k] = len(names) + 1
    t = {k: v[tr] for k, v in codes.items()}
    pos = y[tr].astype(bool)
    tp = {k: v[pos] for k, v in t.items()}
    count = {}
    rows = []
    redundancy = []
    for length in (1, 2, 3):
        for fields in combinations(cols, length):
            shape = tuple(sizes[k] for k in fields)

            def freq(arr):
                z = arr[fields[0]]
                for k in fields[1:]:
                    z = z * sizes[k] + arr[k]
                return np.bincount(z, minlength=int(np.prod(shape))).reshape(shape)

            n = freq(t)
            p = freq(tp)
            rate = p / np.maximum(n, 1)
            if length <= 2:
                count[fields] = rate
            if length == 1:
                continue
            if length == 2:
                m = n[1:, 1:]
                m = m[m.sum(1) > 0][:, m.sum(0) > 0]
                chi, prob, _, exp = chi2_contingency(m, correction=False)
                redundancy.append(
                    dict(
                        pair="|".join(fields),
                        n=m.sum(),
                        V=np.sqrt(chi / m.sum() / (min(m.shape) - 1)),
                        p=prob,
                        min_expected=exp.min(),
                    )
                )
            parents = np.stack(
                [
                    np.broadcast_to(
                        np.expand_dims(count[fields[:i] + fields[i + 1 :]], i), shape
                    )
                    for i in range(length)
                ]
            )
            gain = rate - parents.max(axis=0)
            gain[n < 800] = -np.inf
            for i in range(length):
                gain.swapaxes(0, i)[0] = -np.inf
            ix = np.unravel_index(gain.argmax(), shape)
            if not np.isfinite(gain[ix]):
                rows.append(dict(fields="|".join(fields), size=length, n=0))
                continue
            drop = int(parents[(slice(None),) + ix].argmax())
            rows.append(
                dict(
                    fields="|".join(fields),
                    size=length,
                    n=n[ix],
                    positive=p[ix],
                    rate=rate[ix],
                    gain=gain[ix],
                    parent_rate=rate[ix] - gain[ix],
                    added=fields[drop],
                    codes="|".join(map(str, ix)),
                    rule=" & ".join(k + "=" + labels[k][j] for k, j in zip(fields, ix)),
                )
            )
        print(length, len(rows), flush=True)
    table = pd.DataFrame(rows).sort_values("gain", ascending=False)
    table.to_csv(R / "screen.csv", index=False)
    pairs = pd.DataFrame(redundancy)
    pairs["q"] = false_discovery_control(pairs.p)
    pairs.sort_values("V", ascending=False).to_csv(R / "redundancy.csv", index=False)
    age = d.AgeCategory.map(dict(zip(AGES, range(13)))).astype(float).to_numpy()
    sex = d.Sex.map({"Female": 0, "Male": 1}).astype(float).to_numpy()
    strata = np.nan_to_num(age * 2 + sex, nan=26).astype(int)[va]
    chosen = []
    used = {}
    for size in (2, 3):
        seen = set()
        for r in table[table["size"] == size].itertuples():
            keys = r.fields.split("|")
            if not r.n or r.gain <= 0 or any(used.get(k, 0) >= 6 for k in keys):
                continue
            parent = tuple(k for k in keys if k != r.added)
            if parent in seen:
                continue
            seen.add(parent)
            for k in keys:
                used[k] = used.get(k, 0) + 1
            match = np.ones(len(va), bool)
            for k, j in zip(keys, map(int, r.codes.split("|"))):
                if k == r.added:
                    extra = codes[k][va] == j
                else:
                    match &= codes[k][va] == j
            A = match & extra
            B = match & ~extra & (codes[r.added][va] > 0)
            v = y[va]
            n = A.sum()
            p = v[A].sum()
            m = B.sum()
            b = v[B].sum()
            assert min(n, m) > 0
            lo, hi = proportion_confint(p, n, method="wilson")
            dl, du = confint_proportions_2indep(
                p, n, b, m, method="newcomb", compare="diff"
            )

            # Common strata with at least 5 responses on each side. Pooled weights.
            def cells(mask):
                return (
                    np.bincount(strata[mask], minlength=27)[:26],
                    np.bincount(strata[mask], weights=v[mask], minlength=27)[:26],
                )

            an, ap = cells(A)
            bn, bp = cells(B)
            ok = (an >= 5) & (bn >= 5)
            adj = (
                np.average(ap[ok] / an[ok] - bp[ok] / bn[ok], weights=(an + bn)[ok])
                if ok.any()
                else np.nan
            )
            chosen.append(
                dict(
                    size=size,
                    rule=r.rule,
                    added=r.added,
                    discovery_gain=r.gain,
                    n=n,
                    positive=p,
                    rate=p / n,
                    low=lo,
                    high=hi,
                    other_n=m,
                    other_positive=b,
                    delta=p / n - b / m,
                    delta_low=dl,
                    delta_high=du,
                    p=fisher_exact([[p, n - p], [b, m - b]]).pvalue,
                    common_strata=ok.sum(),
                    included_A=an[ok].sum(),
                    included_B=bn[ok].sum(),
                    adjusted_delta=adj,
                )
            )
            if len(seen) == 20:
                break
    tab = pd.DataFrame(chosen)
    tab["q"] = false_discovery_control(tab.p)
    tab["split"] = "train_internal_check"
    tab.to_csv(R / "check.csv", index=False)
    stamp(
        R,
        "run",
        dict(train=len(d), discovery=len(tr), internal_check=len(va)),
        method="Nonmissing cells n>=800. Max excess vs strongest proper parent per combination. First 20 per size, distinct parents per size, each variable <=6. Internal Fisher vs parent remainder excluding missing. BH per table. Age-sex cells min 5 per arm.",
        variables=cols,
    )
    print(len(tab), "selected", sum((tab.q < 0.05) & (tab.delta > 0)), "positive q<.05")


if __name__ == "__main__":
    main()
