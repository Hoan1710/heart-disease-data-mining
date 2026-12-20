"""Post-screen checks on train only, independent of the locked classifier."""

import numpy as np
import pandas as pd
from src.analysis.discover import get_data, COMORB, F, AGE, SEX, Y
from src.analysis.statistics import fit, rates
from src.common import stamp, age3


def main():
    d, _ = get_data()
    d["age"] = age3(d)
    d["bodymind"] = (
        pd.cut(d.PhysicalHealthDays, [-1, 0, 13, 30], labels=["0", "1-13", "14-30"]).astype(
            "string"
        )
        + " / "
        + pd.cut(d.MentalHealthDays, [-1, 0, 13, 30], labels=["0", "1-13", "14-30"]).astype(
            "string"
        )
    )
    results = []
    for k in [
        "GeneralHealth",
        "RemovedTeeth",
        "DifficultyWalking",
        "HadStroke",
        "HadKidneyDisease",
        "HadCOPD",
        "ChestScan",
        "bodymind",
        "HadDepressiveDisorder",
        "HadDiabetes",
        "PhysicalActivities",
    ]:
        sub = d.dropna(subset=[AGE, SEX, k])
        if k == "HadDiabetes":
            # Pregnancy-only diabetes has no male comparison strata.
            sub = sub[sub[k].isin(["Yes", "No"])]
        g = sub.groupby([AGE, SEX, k], observed=True)[Y].agg(["size", "mean"])
        weights = sub.groupby([AGE, SEX]).size() / len(sub)
        for name, b in sub.groupby(k):
            z = g.xs(name, level=k).reindex(weights.index)
            assert not z.isna().any().any(), (k, name)
            p = z["mean"]
            se = np.sqrt((weights**2 * p * (1 - p) / z["size"]).sum())
            std = (weights * p).sum()
            results.append(
                dict(
                    variable=k,
                    level=name,
                    n=len(b),
                    positive=b[Y].sum(),
                    rate=b[Y].mean(),
                    standardized=std,
                    low=std - 1.96 * se,
                    high=std + 1.96 * se,
                    min_cell=z["size"].min(),
                    split="train",
                )
            )
    pd.DataFrame(results).to_csv(F / "standardized.csv", index=False)
    cov = [AGE, SEX, "SmokerStatus", "HadDiabetes"]
    teeth = d.dropna(subset=cov + ["RemovedTeeth"])
    rows = []
    for controls in [[], cov[:2], cov]:
        rows.extend(fit(teeth, "RemovedTeeth", "None of them", controls)[1])
    pd.DataFrame(rows).to_csv(F / "teeth_or.csv", index=False)
    # Restrict to respondents explicitly reporting no prior stroke or kidney disease.
    b = d.dropna(subset=COMORB + ["age"]).copy()
    b["burden"] = b[COMORB].eq("Yes").sum(axis=1).clip(upper=4)
    b["case"] = "all"
    no = b[(b.HadStroke == "No") & (b.HadKidneyDisease == "No")].copy()
    no["case"] = "no_stroke_or_kidney"
    cc = b[
        b.index.isin(
            pd.read_parquet(
                F.parents[1] / "data/processed/survey.parquet",
                columns=["row_id", "is_complete_case"],
            )
            .query("is_complete_case == True")
            .row_id
        )
    ].copy()
    cc["case"] = "complete"
    out = pd.concat([rates(z, ["case", "age", "burden"]) for z in (b, no, cc)])
    out.to_csv(F / "burden_checks.csv", index=False)
    print(out[out.burden.isin([0, 4])].round(4).to_string(index=False))
    stamp(
        F,
        "robustness",
        dict(train=len(d)),
        design="Post-screen sensitivity, standardize within each available sample, conditional on fixed age/sex weights",
    )


if __name__ == "__main__":
    main()
