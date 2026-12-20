"""Additive contrasts for the 20 selected pairs on the internal check subset."""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm
from sklearn.model_selection import train_test_split
from src.research.models import encode
from src.analysis.discover import get_data
from src.common import OUT, Y, stamp

R = OUT / "research" / "interactions"


def main():
    R.mkdir(exist_ok=True, parents=True)
    d, cols = get_data()
    tr, va = train_test_split(
        np.arange(len(d)), test_size=0.3, stratify=d[Y], random_state=42
    )
    x = encode(d.iloc[va], cols)
    y = d[Y].to_numpy()[va]
    cases = pd.read_csv(R.parent / "search/check.csv").query("size==2")
    rows = []
    for r in cases.itertuples():
        (a, i), (b, j) = [v.split("=", 1) for v in r.rule.split(" & ")]
        ok = ((x[a] != "?") & (x[b] != "?")).to_numpy(dtype=bool)
        ab = 2 * (x[a] == i).to_numpy(dtype=int) + (x[b] == j).to_numpy(dtype=int)
        n = np.bincount(ab[ok], minlength=4)
        p = np.bincount(ab[ok & (y == 1)], minlength=4)
        assert n[3] == r.n and p[3] == r.positive
        rates = p / n
        contrast = rates @ [1, -1, -1, 1]
        se = np.sqrt(np.sum(rates * (1 - rates) / n))
        row = dict(
            rule=r.rule,
            interaction=contrast,
            low=contrast - 1.96 * se,
            high=contrast + 1.96 * se,
            p=2 * norm.sf(abs(contrast / se)),
            min_cell=min(min(p), min(n - p)),
        )
        for k in range(4):
            side = format(k, "02b")
            row.update(
                {"n_" + side: n[k], "positive_" + side: p[k], "rate_" + side: rates[k]}
            )
        # Standardize all four rates to the same distribution of overlapping strata.
        keys = [k for k in ["AgeCategory", "Sex"] if k not in (a, b)]
        strata = pd.factorize(pd.MultiIndex.from_frame(x[keys]))[0]
        eligible = ok & (~x[keys].eq("?").any(axis=1)).to_numpy(bool)
        cells = strata * 4 + ab

        def totals(mask):
            return np.bincount(cells[mask], minlength=4 * (strata.max() + 1)).reshape(
                -1, 4
            )

        counts = totals(eligible)
        events = totals(eligible & (y == 1))
        keep = (counts >= 20).all(axis=1)
        row.update(
            strata="|".join(keys),
            shared=int(keep.sum()),
            included=int(counts[keep].sum()),
        )
        if keep.any():
            rates_by_stratum = events[keep] / counts[keep]
            weights = counts[keep].sum(axis=1) / counts[keep].sum()
            adj = weights @ rates_by_stratum @ [1, -1, -1, 1]
            err = np.sqrt(
                (weights**2)
                @ np.sum(
                    rates_by_stratum * (1 - rates_by_stratum) / counts[keep], axis=1
                )
            )
            row.update(
                standardized=adj,
                adj_low=adj - 1.96 * err,
                adj_high=adj + 1.96 * err,
                adj_p=2 * norm.sf(abs(adj / err)),
            )
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab["adj_q"] = false_discovery_control(tab.adj_p.fillna(1))
    tab["q"] = false_discovery_control(tab.p)
    tab.sort_values("interaction", ascending=False).to_csv(
        R / "contrasts.csv", index=False
    )
    stamp(
        R,
        "run",
        dict(internal_check=len(va)),
        design="R11-R10-R01+R00, raw additive scale, available levels, independent-cell Wald CI, BH on 20 exploratory contrasts.",
    )
    print(tab[["rule", "interaction", "q", "min_cell"]].to_string(index=False))


if __name__ == "__main__":
    main()
