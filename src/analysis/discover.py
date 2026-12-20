"""Exploratory audit of all non-label fields, train only. No change to prediction inputs."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, false_discovery_control
from statsmodels.stats.proportion import proportion_confint
from src.common import ROOT, OUT, CONTRACT, Y, age3, bmi, stamp
from src.analysis.statistics import rates

F = OUT / "analysis"
AGE = "AgeCategory"
SEX = "Sex"
COMORB = [
    "HadStroke",
    "HadCOPD",
    "HadAsthma",
    "HadKidneyDisease",
    "HadArthritis",
    "HadDepressiveDisorder",
    "HadDiabetes",
    "HadSkinCancer",
]
FUNCTION = [
    "DeafOrHardOfHearing",
    "BlindOrVisionDifficulty",
    "DifficultyWalking",
    "DifficultyDressingBathing",
    "DifficultyErrands",
    "DifficultyConcentrating",
]


def get_data():
    ids = pd.read_csv(ROOT / "data/splits/split.csv")
    cols = [x for x in CONTRACT["original_columns"] if x not in ["HadAngina", "HadHeartAttack"]]
    d = (
        pd.read_parquet(ROOT / "data/processed/survey.parquet", columns=["row_id", Y] + cols)
        .set_index("row_id", verify_integrity=True)
        .loc[ids.loc[ids.split == "train", "row_id"]]
    )
    assert len(cols) == 38 and len(d) == 308077 and d[Y].sum() == 27826
    d[Y] = d[Y].astype(int)
    return d, cols


def bucket(d, k):
    if k == "BMI":
        return bmi(d)
    if k == "SleepHours":
        return pd.cut(d[k], [0, 5, 6, 8, 9, 24], labels=["1-5", "6", "7-8", "9", "10-24"])
    if k.endswith("HealthDays"):
        return pd.cut(d[k], [-1, 0, 7, 13, 29, 30], labels=["0", "1-7", "8-13", "14-29", "30"])
    if k in ["HeightInMeters", "WeightInKilograms"]:
        return pd.qcut(d[k], 5, duplicates="drop").astype("string")
    return d[k]


def scan(d, cols):
    summary = []
    levels = []
    for k in cols:
        s = bucket(d, k)
        t = pd.crosstab(s, d[Y])
        chi, p, _, expected = chi2_contingency(t, correction=False)
        n = t.values.sum()
        summary.append(
            dict(
                variable=k,
                n=n,
                levels=len(t),
                missing=len(d) - n,
                positive=t[1].sum(),
                missing_positive=d.loc[s.isna(), Y].sum(),
                V=np.sqrt(chi / n),
                chi2=chi,
                p=p,
                min_expected=expected.min(),
            )
        )
        r = t.rename(columns={0: "negative", 1: "positive"}).reset_index()
        r.columns = ["level", "negative", "positive"]
        r["n"] = r.negative + r.positive
        r["rate"] = r.positive / r.n
        r["low"], r["high"] = proportion_confint(r.positive, r.n, method="wilson")
        levels.append(r.assign(variable=k, split="train"))
    result = pd.DataFrame(summary)
    result["q"] = false_discovery_control(result.p)
    result.sort_values("V", ascending=False, inplace=True)
    result.assign(split="train").to_csv(F / "screen.csv", index=False)
    pd.concat(levels).to_csv(F / "levels.csv", index=False)
    print(result[["variable", "n", "V", "min_expected"]].round(4).to_string(index=False))


def main():
    d, cols = get_data()
    scan(d, cols)
    d["age"] = age3(d)
    for name, fields in [("burden", COMORB), ("limits", FUNCTION)]:
        count = d[fields].eq("Yes").sum(axis=1, min_count=len(fields))
        d[name] = count.clip(upper=4).astype("Int64")
    for col in ["PhysicalHealthDays", "MentalHealthDays"]:
        d[col[:3]] = pd.cut(d[col], [-1, 0, 13, 30], labels=["0", "1-13", "14-30"])
    d["body"] = bmi(d)
    for fields in [
        [AGE, SEX],
        ["age", "burden"],
        ["age", "limits"],
        ["age", "GeneralHealth"],
        ["age", "RemovedTeeth"],
        ["age", "MentalHealthDays"],
        ["Phy", "Men"],
        ["age", "Phy", "Men"],
        ["age", "DifficultyWalking", "PhysicalActivities"],
        ["age", "body", "HadDiabetes"],
        ["age", "HadStroke", "HadKidneyDisease"],
        ["age", "ECigaretteUsage"],
        ["age", "HadDepressiveDisorder"],
    ]:
        rates(d.dropna(subset=fields), fields).to_csv(F / ("_".join(fields) + ".csv"), index=False)
    stamp(
        F,
        "exploration",
        dict(train=len(d)),
        fields=cols,
        conditions=COMORB,
        limitations=FUNCTION,
        definition="Yes only, complete fields per count, capped at four; 38 marginal tests BH, available rows",
    )


if __name__ == "__main__":
    main()
