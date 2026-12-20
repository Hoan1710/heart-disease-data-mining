"""Locked validation model, nested complete-case subset."""

import pandas as pd
from src.common import OUT, FEATURES, Y, load, locked, stamp
from src.modeling.train import metrics

folder = OUT / "analysis"


def main():
    model, meta = locked()
    d = load("validation")
    scores = model.predict_proba(d[FEATURES])[:, 1]
    rows = []
    for name, mask in [("all", d[Y].notna()), ("complete", d.is_complete_case)]:
        m = metrics(d.loc[mask, Y], scores[mask.to_numpy(dtype=bool)], meta["threshold"])
        rows.append(dict(sample=name, split="validation", **m))
    val = pd.DataFrame(rows)
    val.to_csv(folder / "sensitivity_validation.csv", index=False)
    long = val.melt(
        id_vars=["sample", "split", "n", "positive"], var_name="unit", value_name="estimate"
    )
    pd.concat([pd.read_csv(folder / "sensitivity_train.csv"), long]).to_csv(
        folder / "sensitivity.csv", index=False
    )
    stamp(
        folder,
        "sensitivity_run",
        dict(validation=len(d)),
        model_hash=meta["hash"],
        subset="is_complete_case",
    )


if __name__ == "__main__":
    main()
