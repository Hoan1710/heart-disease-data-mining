"""Descriptive BRFSS 2022 train contrasts, directly standardized by age and sex."""

from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[2]
    split = pd.read_csv(root / "data/splits/split.csv")
    cols = ["row_id", "SmokerStatus", "AgeCategory", "Sex", "heart_history"]
    survey = pd.read_parquet(root / "data/processed/survey.parquet", columns=cols)
    train = split.loc[split.split == "train", ["row_id"]].merge(
        survey, how="left", validate="one_to_one"
    )
    assert train.heart_history.notna().all()
    df = train.dropna().copy()
    print("Train:", len(train), "Excluded:", len(train) - len(df))
    df["group"] = df.SmokerStatus.mask(
        df.SmokerStatus.str.startswith("Current smoker"), "Current smoker"
    )
    print(df.groupby("SmokerStatus").heart_history.agg(["size", "sum", "mean"]))
    strata = ["AgeCategory", "Sex"]
    weights = df.groupby(strata).size() / len(df)
    counts = df.groupby(strata + ["group"]).heart_history.agg(["size", "mean"])
    rates = counts["mean"].unstack()
    sizes = counts["size"].unstack()
    if rates.isna().any().any():
        raise ValueError("Empty stratum, review common support before standardizing")
    summary = df.groupby("group").heart_history.agg(["size", "sum", "mean"])
    summary["standardized"] = rates.mul(weights, axis=0).sum()
    older = df.AgeCategory.str.extract(r"(\d+)", expand=False).astype(int) >= 65
    summary["share_65plus"] = older.groupby(df.group).mean()
    print(summary)
    print("Minimum cell size:", sizes.min().min())
    # Approximate Wald interval conditional on fixed standard weights.
    variance = (rates * (1 - rates) / sizes).mul(weights**2, axis=0).sum()
    a, b = "Current smoker", "Former smoker"
    diff = 100 * (summary.loc[a, "standardized"] - summary.loc[b, "standardized"])
    margin = 100 * 1.96 * (variance[a] + variance[b]) ** 0.5
    print("Current - former (pp), approximate 95% CI:", diff, diff - margin, diff + margin)
    print(df.groupby(["AgeCategory", "group"]).heart_history.mean().unstack())


if __name__ == "__main__":
    main()
