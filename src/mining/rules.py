"""Frequent itemsets on train, frozen selection and validation recount."""

from time import perf_counter
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth
from statsmodels.stats.proportion import proportion_confint
from src.common import OUT, Y, load, age3, bmi, stamp

DIR = OUT / "mining"
GOAL = Y + "=1"


def transactions(d):
    fields = d[["SmokerStatus", "PhysicalActivities", "HadDiabetes"]].assign(
        Age=age3(d), BMI=bmi(d)
    )
    frame = pd.get_dummies(fields, prefix_sep="=", dtype=bool)
    frame[GOAL] = d[Y].eq(1)
    return frame.reset_index(drop=True)


def measure(x, items):
    y = x[GOAL].values
    mask = np.logical_and.reduce([x[i].values for i in items])
    n = int(mask.sum())
    hits = int(y[mask].sum())
    conf = hits / n if n else np.nan
    single = {i: y[x[i].values].mean() for i in items}
    lo, hi = proportion_confint(hits, n, method="wilson") if n else (np.nan, np.nan)
    return dict(
        antecedent=" & ".join(items),
        consequent=GOAL,
        N=len(y),
        n_A=n,
        n_Y=int(y.sum()),
        n_AY=hits,
        support=hits / len(y),
        confidence=conf,
        lift=conf / y.mean(),
        low=lo,
        high=hi,
        baseline=max(single.values()),
        delta=conf - max(single.values()) if len(items) > 1 else np.nan,
        delta_age=next((conf - v for k, v in single.items() if k.startswith("Age=")), np.nan),
    )


def main():
    start = perf_counter()
    x = transactions(load("train"))
    prep = perf_counter() - start
    assert x[GOAL].sum() == 27826
    comparison = []
    previous = None
    for fn in (apriori, fpgrowth):
        t = perf_counter()
        results = fn(x, min_support=0.005, max_len=3, use_colnames=True)
        seconds = perf_counter() - t
        counts = {
            tuple(sorted(s)): round(v * len(x))
            for v, s in results.itertuples(index=False, name=None)
        }
        if previous is not None:
            assert previous == counts
        previous = counts
        rules = []
        for items, b in sorted(counts.items()):
            if GOAL in items and len(items) > 1:
                r = measure(x, [s for s in items if s != GOAL])
                assert r["n_AY"] == b
                if r["lift"] > 1:
                    rules.append(r)
        table = pd.DataFrame(rules)
        table.to_csv(DIR / (fn.__name__ + ".csv"), index=False)
        comparison.append(
            dict(
                method=fn.__name__,
                prep_seconds=prep,
                seconds=seconds,
                itemsets=len(counts),
                rules=len(rules),
            )
        )
        print(comparison[-1])
    pd.DataFrame(comparison).to_csv(DIR / "algorithm_comparison.csv", index=False)
    pairs = (
        table[table.delta > 0]
        .sort_values(["delta", "n_AY", "antecedent"], ascending=[False, False, True])
        .head(5)
    )
    single = table[table.delta.isna()].nlargest(1, "confidence")
    chosen = pd.concat([pairs, single], ignore_index=True).assign(selected=True, split="train")
    chosen["rule_id"] = range(1, len(chosen) + 1)
    chosen.to_csv(DIR / "selection.csv", index=False)
    val = transactions(load("validation")).reindex(columns=x.columns, fill_value=False)
    checks = [
        dict(
            **measure(val, r.antecedent.split(" & ")),
            rule_id=r.rule_id,
            selected=True,
            split="validation"
        )
        for r in chosen.itertuples()
    ]
    pd.concat([chosen, pd.DataFrame(checks)]).to_csv(DIR / "rules.csv", index=False)
    stamp(
        DIR,
        "rules_run",
        dict(train=len(x), validation=len(val)),
        min_support=0.005,
        max_len=3,
        selection="top five positive delta, hits, name + strongest singleton",
        runs=1,
    )


if __name__ == "__main__":
    main()
