"""Explain the frozen model on a validation sample, preserving signed sums."""

import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from src.common import OUT, FEATURES, Y, load, locked, stamp, save_json

DIR = OUT / "explain"


def main():
    pipe, meta = locked()
    d = load("validation").sample(n=500, random_state=42)
    x = pipe[0].transform(d[FEATURES])
    scores = pipe.predict_proba(d[FEATURES])[:, 1]
    if meta["model"].startswith("M3"):
        explainer = shap.TreeExplainer(pipe[-1], feature_perturbation="tree_path_dependent")
        values = explainer.shap_values(x, check_additivity=True)[:, :, 1]
        base = float(explainer.expected_value[1])
        target = scores
        unit = "score"
    else:
        bg = pipe[0].transform(load("train").sample(100, random_state=42)[FEATURES])
        explainer = shap.LinearExplainer(pipe[-1], bg)
        values = explainer.shap_values(x)
        base = float(explainer.expected_value)
        target = pipe.decision_function(d[FEATURES])
        assert np.allclose(expit(target), scores)
        unit = "log-odds"
    groups = pd.DataFrame(values, columns=meta["mapping"]).T.groupby(level=0).sum().T[FEATURES]
    assert np.allclose(values.sum(axis=1), groups.sum(axis=1))
    error = np.abs(base + groups.sum(axis=1).values - target)
    assert error.max() <= 1e-5
    ranking = (
        groups.abs()
        .mean()
        .sort_values(ascending=False)
        .rename_axis("feature")
        .reset_index(name="mean_abs_shap")
    )
    ranking.assign(
        rank=range(1, 9), n=len(d), split="validation", unit=unit, model_hash=meta["hash"]
    ).to_csv(DIR / "global.csv", index=False)
    d.assign(phi=groups.SmokerStatus.values).groupby(
        ["AgeCategory", "SmokerStatus"], dropna=False
    ).phi.agg(["size", "mean"]).to_csv(DIR / "smoking_shap.csv")
    examples = []
    for side, q in [(False, 0.25), (True, 0.75)]:
        eligible = np.flatnonzero(
            ((scores >= meta["threshold"]) == side) & d[FEATURES].notna().all(axis=1).values
        )
        i = eligible[np.argmin(abs(scores[eligible] - np.quantile(scores, q)))]
        examples.append(
            dict(
                features=d.iloc[i][FEATURES].to_dict(),
                base=base,
                unit=unit,
                values=groups.iloc[i].to_dict(),
                total=float(target[i]),
                score=float(scores[i]),
                threshold=meta["threshold"],
                prediction=int(side),
                model_hash=meta["hash"],
            )
        )
    save_json(DIR / "examples.json", examples)
    print(ranking, error.max())
    stamp(
        DIR,
        "run",
        dict(validation=len(d)),
        model_hash=meta["hash"],
        unit=unit,
        base=base,
        method=type(explainer).__name__,
        positive=int(d[Y].sum()),
        missing=d[FEATURES].isna().mean().to_dict(),
        max_error=float(error.max()),
        failed=int((error > 1e-5).sum()),
        selection="complete 8 inputs each side nearest Q25/Q75",
    )


if __name__ == "__main__":
    main()
